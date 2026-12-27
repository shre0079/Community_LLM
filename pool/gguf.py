"""Reads a model file's header: layers, sizes, chat memory."""
import os
import struct
from dataclasses import dataclass, replace
from pathlib import Path

# ggml tensor type -> (elements per block, bytes per block)
TYPES = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 40),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
    22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36), 41: (128, 18),
}
# GGUF value type -> struct format
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
MAX_HEADER = 256_000_000


@dataclass(frozen=True)
class ModelInfo:
    arch: str
    name: str
    layers: int
    hidden: int
    context: int
    vocab: int
    layer_bytes: tuple[int, ...]
    expert_bytes: tuple[int, ...]
    input_bytes: int
    output_bytes: int
    kv_per_token: tuple[int, ...]
    experts: int
    experts_used: int
    file_bytes: int
    chat_template: bool

    @property
    def mixture(self) -> bool:
        return self.experts > 0 and any(self.expert_bytes)

    @property
    def active_bytes(self) -> float:
        """Weight bytes read to produce one token."""
        dense = sum(self.layer_bytes) - sum(self.expert_bytes) + self.output_bytes
        share = self.experts_used / self.experts if self.experts else 0
        return dense + sum(self.expert_bytes) * share


class NeedMore(Exception):
    """The prefix is too short; `bytes` is how much of the file is needed at least."""

    def __init__(self, size: int):
        super().__init__(f"need the first {size} bytes")
        self.bytes = size


class _Reader:
    def __init__(self, data: bytes, file_bytes: int):
        self.data, self.pos = data, 0
        self.limit = min(file_bytes, MAX_HEADER)

    def skip(self, size: int) -> int:
        """Moves past `size` bytes and returns where they start."""
        start, end = self.pos, self.pos + size
        if end > self.limit:
            raise ValueError("damaged model file: the header runs past its end")
        if end > len(self.data):
            raise NeedMore(end)
        self.pos = end
        return start

    def fits(self, count: int, smallest: int) -> int:
        """Refuses a count of items that the file has no room for, before looping over it."""
        if count * smallest > self.limit - self.pos:
            raise ValueError("damaged model file: impossible item count")
        return count

    def number(self, fmt: str):
        return struct.unpack_from(fmt, self.data, self.skip(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        size = self.number("<Q")
        start = self.skip(size)
        return bytes(self.data[start:self.pos]).decode("utf-8", "replace")


def _value(r: _Reader, kind: int):
    """A scalar or string value; for an array only its length, so nothing large is built."""
    if kind == STRING:
        return r.string()
    if kind in SCALARS:
        return r.number(SCALARS[kind])
    if kind != ARRAY:
        raise ValueError(f"damaged model file: unknown value type {kind}")
    item, count = r.number("<I"), r.number("<Q")
    if item == STRING:
        for _ in range(r.fits(count, 8)):
            r.skip(r.number("<Q"))
    elif item in SCALARS:
        r.skip(count * struct.calcsize(SCALARS[item]))
    else:
        raise ValueError("damaged model file: unsupported array type")
    return _Array(count)


@dataclass(frozen=True)
class _Array:
    count: int


@dataclass(frozen=True)
class _Tensor:
    dims: tuple[int, ...]
    size: int


def _tensor(r: _Reader, file_bytes: int) -> tuple[str, _Tensor]:
    name, n_dims = r.string(), r.number("<I")
    if not 1 <= n_dims <= 4:
        raise ValueError("damaged model file: bad tensor shape")
    dims = tuple(r.number("<Q") for _ in range(n_dims))
    kind, offset = r.number("<I"), r.number("<Q")
    if kind not in TYPES:
        raise ValueError(f"this model uses a weight format ({kind}) that is not known here")
    per_block, block_bytes = TYPES[kind]
    elements = 1
    for d in dims:
        elements *= d
        if elements > file_bytes * 256:
            raise ValueError("damaged model file: a tensor is larger than the file")
    size = elements // per_block * block_bytes
    if offset + size > file_bytes:
        raise ValueError("damaged model file: a tensor is larger than the file")
    return name, _Tensor(dims, size)


def _header(r: _Reader, file_bytes: int) -> tuple[dict, dict[str, _Tensor]]:
    if bytes(r.data[:4]) != b"GGUF"[: len(r.data[:4])]:
        raise ValueError("not a GGUF model file")
    r.skip(4)
    if r.number("<I") not in (2, 3):
        raise ValueError("unsupported GGUF version")
    n_tensors, n_values = r.number("<Q"), r.number("<Q")
    r.fits(n_values, 13)
    r.fits(n_tensors, 32)
    values = {}
    for _ in range(n_values):
        key = r.string()
        values[key] = _value(r, r.number("<I"))
    return values, dict(_tensor(r, file_bytes) for _ in range(n_tensors))


def _integer(values: dict, key: str, default: int | None = None) -> int:
    value = values.get(key, default)
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"damaged model file: {key} is missing or wrong")
    return value


def _chat_memory(values: dict, arch: str, tensors: dict, layer: int) -> int:
    """Bytes of chat memory one token needs in this layer, at 16-bit precision."""
    prefix = f"blk.{layer}."
    keys, vals = tensors.get(prefix + "attn_k.weight"), tensors.get(prefix + "attn_v.weight")
    if keys and vals:
        return (keys.dims[-1] + vals.dims[-1]) * 2
    if not any(name.startswith(prefix + "attn_") for name in tensors):
        return 0
    # Attention stored another way (fused or compressed): size it from the header.
    heads = _integer(values, f"{arch}.attention.head_count", 0)
    kv_heads = _integer(values, f"{arch}.attention.head_count_kv", heads)
    per_head = _integer(values, f"{arch}.embedding_length") // max(heads, 1)
    key = _integer(values, f"{arch}.attention.key_length", per_head)
    value = _integer(values, f"{arch}.attention.value_length", per_head)
    return kv_heads * (key + value) * 2


def read_info(data: bytes, file_bytes: int) -> ModelInfo:
    """Parses the start of a model file. Raises NeedMore if it is too short, ValueError if damaged."""
    values, tensors = _header(_Reader(data, file_bytes), file_bytes)
    arch = values.get("general.architecture")
    if not isinstance(arch, str):
        raise ValueError("damaged model file: no architecture")
    layers = _integer(values, f"{arch}.block_count")
    if not 1 <= layers <= 1000:
        raise ValueError("damaged model file: impossible number of layers")
    layer_bytes, expert_bytes = [0] * layers, [0] * layers
    input_bytes = output_bytes = 0
    for name, tensor in tensors.items():
        parts = name.split(".")
        if parts[0] == "blk" and len(parts) > 2 and parts[1].isdigit() and int(parts[1]) < layers:
            layer_bytes[int(parts[1])] += tensor.size
            if "_exps" in name:
                expert_bytes[int(parts[1])] += tensor.size
        elif parts[0] == "token_embd":
            input_bytes += tensor.size
        else:
            output_bytes += tensor.size
    if "output.weight" not in tensors:
        output_bytes += input_bytes
    tokens = values.get("tokenizer.ggml.tokens")
    name = values.get("general.name")
    return ModelInfo(
        arch=arch,
        name=name if isinstance(name, str) else arch,
        layers=layers,
        hidden=_integer(values, f"{arch}.embedding_length"),
        context=_integer(values, f"{arch}.context_length", 0),
        vocab=tokens.count if isinstance(tokens, _Array) else _integer(values, f"{arch}.vocab_size", 0),
        layer_bytes=tuple(layer_bytes),
        expert_bytes=tuple(expert_bytes),
        input_bytes=input_bytes,
        output_bytes=output_bytes,
        kv_per_token=tuple(_chat_memory(values, arch, tensors, i) for i in range(layers)),
        experts=_integer(values, f"{arch}.expert_count", 0),
        experts_used=_integer(values, f"{arch}.expert_used_count", 0),
        file_bytes=file_bytes,
        chat_template="tokenizer.chat_template" in values,
    )


def read_file(path: str | Path) -> ModelInfo:
    """Reads a local model file's header, however long it is."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        data = f.read(1 << 20)
        while True:
            try:
                return read_info(data, size)
            except NeedMore as more:
                extra = f.read(max(more.bytes, 2 * len(data)) - len(data))
                if not extra:
                    raise ValueError("damaged model file: it ends inside its header") from None
                data += extra


def scale_info(info: ModelInfo, file_bytes: int) -> ModelInfo:
    """The same model in another quantization: weights grow or shrink with the file."""
    ratio = file_bytes / info.file_bytes

    def scaled(sizes: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(round(s * ratio) for s in sizes)

    return replace(
        info,
        file_bytes=file_bytes,
        layer_bytes=scaled(info.layer_bytes),
        expert_bytes=scaled(info.expert_bytes),
        input_bytes=round(info.input_bytes * ratio),
        output_bytes=round(info.output_bytes * ratio),
    )
