import struct
import time
import tracemalloc

import pytest

from pool.gguf import NeedMore, read_file, read_info, scale_info

BIG = 10**9
F32, F16, Q4_K = 0, 1, 12


def text(s: str) -> bytes:
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def u32(key: str, value: int) -> bytes:
    return text(key) + struct.pack("<II", 4, value)


def string(key: str, value: str) -> bytes:
    return text(key) + struct.pack("<I", 8) + text(value)


def tensor(name: str, dims: tuple, kind: int = F16, offset: int = 0) -> bytes:
    return text(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, offset)


def header(values: list[bytes], tensors: list[bytes], version: int = 3) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(values)) + b"".join(values + tensors)


def basics(arch: str = "llama", layers: int = 2) -> list[bytes]:
    return [
        string("general.architecture", arch),
        u32(f"{arch}.block_count", layers),
        u32(f"{arch}.embedding_length", 64),
    ]


@pytest.fixture(scope="module")
def tiny(tiny_model):
    return tiny_model.read_bytes()


def test_reads_the_tiny_model(tiny):
    info = read_info(tiny, len(tiny))
    assert (info.arch, info.name, info.layers, info.hidden) == ("qwen3moe", "Tiny pool test model", 12, 256)
    assert (info.context, info.vocab, info.experts, info.experts_used) == (32768, 265, 8, 2)
    assert info.chat_template and info.file_bytes == len(tiny)
    assert info.expert_bytes == (3 * 8 * 256 * 256 * 2,) * 12
    attention, norms, router = 4 * 256 * 256 * 2, 2 * 256 * 4 + 2 * 64 * 4, 8 * 256 * 2
    assert info.layer_bytes[0] - info.expert_bytes[0] == attention + norms + router
    assert info.input_bytes == 265 * 256 * 2
    assert info.output_bytes == 265 * 256 * 2 + 256 * 4


def test_block_quantized_sizes():
    data = header(basics(), [tensor("blk.0.ffn_up.weight", (256, 4), Q4_K), tensor("blk.1.x", (32,), F32)])
    assert read_info(data, BIG).layer_bytes == (4 * 144, 128)


def test_tied_output_counts_the_embedding_again():
    data = header(basics(), [tensor("token_embd.weight", (64, 100)), tensor("output_norm.weight", (64,), F32)])
    info = read_info(data, BIG)
    assert (info.input_bytes, info.output_bytes) == (12800, 12800 + 256)


@pytest.mark.parametrize("cut", [0, 1, 3, 4, 7, 12, 23, 24, 30, 60, 200, 1000, 5000, 9000, -1])
def test_short_prefix_asks_for_more(tiny, cut):
    end = 14048 - 40
    prefix = tiny[: end if cut == -1 else cut]
    with pytest.raises(NeedMore) as e:
        read_info(prefix, len(tiny))
    assert len(prefix) < e.value.bytes <= 14048


def test_chat_memory_of_the_tiny_model(tiny):
    assert read_info(tiny, len(tiny)).kv_per_token == (1024,) * 12


def test_hybrid_model_has_no_chat_memory_where_there_is_no_attention():
    tensors = [
        tensor("blk.0.attn_k.weight", (64, 32)),
        tensor("blk.0.attn_v.weight", (64, 48)),
        tensor("blk.1.ssm_in.weight", (64, 64)),
        tensor("blk.2.attn_k.weight", (64, 32)),
        tensor("blk.2.attn_v.weight", (64, 48)),
    ]
    assert read_info(header(basics(layers=3), tensors), BIG).kv_per_token == (160, 0, 160)


def test_fused_attention_is_sized_from_the_header():
    values = basics() + [
        u32("llama.attention.head_count", 8),
        u32("llama.attention.head_count_kv", 2),
        u32("llama.attention.key_length", 16),
        u32("llama.attention.value_length", 24),
    ]
    data = header(values, [tensor("blk.0.attn_qkv.weight", (64, 64))])
    assert read_info(data, BIG).kv_per_token == (2 * (16 + 24) * 2, 0)


def test_head_sizes_default_from_the_width():
    values = basics() + [u32("llama.attention.head_count", 8)]
    data = header(values, [tensor("blk.1.attn_qkv.weight", (64, 64))])
    assert read_info(data, BIG).kv_per_token == (0, 8 * (8 + 8) * 2)


def refuses(data: bytes, file_bytes: int = BIG) -> None:
    tracemalloc.start()
    started = time.perf_counter()
    try:
        with pytest.raises(ValueError):
            read_info(data, file_bytes)
    finally:
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert time.perf_counter() - started < 1
    assert peak < 5_000_000


def raw(n_tensors: int, n_values: int, rest: bytes = b"") -> bytes:
    return b"GGUF" + struct.pack("<IQQ", 3, n_tensors, n_values) + rest


HUGE = 2**63
ARRAY_KEY = text("k") + struct.pack("<I", 9)


@pytest.mark.parametrize(
    "data",
    [
        b"GGML" + bytes(100),
        b"\x7fELF" + bytes(100),
        header(basics(), [], version=1),
        header(basics(), [], version=99),
        raw(0, HUGE, bytes(64)),
        raw(HUGE, 0, bytes(64)),
        raw(0, 1, struct.pack("<Q", HUGE)),
        raw(0, 1, text("k") + struct.pack("<IQ", 8, HUGE)),
        raw(0, 1, ARRAY_KEY + struct.pack("<IQ", 4, HUGE)),
        raw(0, 1, ARRAY_KEY + struct.pack("<IQ", 8, HUGE)),
        raw(0, 1, ARRAY_KEY + struct.pack("<IQ", 9, 1) * 50),
        raw(0, 1, text("k") + struct.pack("<I", 77)),
        raw(0, 1, ARRAY_KEY + struct.pack("<IQ", 77, 1)),
        header(basics(), [text("t") + struct.pack("<I", 9)]),
        header(basics(), [tensor("t", (HUGE, HUGE, HUGE, HUGE))]),
        header(basics(), [tensor("t", (10**6, 10**6))]),
        header(basics(), [tensor("t", (8,), offset=HUGE)]),
        header(basics(), [tensor("t", (8,), kind=4000)]),
        header(basics(layers=10**9), []),
        header(basics(layers=0), []),
        header([], []),
        header([u32("general.architecture", 3)], []),
        header([string("general.architecture", "llama")], []),
        header(basics()[:2] + [string("llama.embedding_length", "wide")], []),
    ],
)
def test_hostile_files_are_refused_quickly(data):
    refuses(data)


def test_a_count_that_cannot_fit_is_refused_even_from_a_short_prefix():
    refuses(raw(0, 1, ARRAY_KEY + struct.pack("<IQ", 8, 10**8)), file_bytes=10**6)
    refuses(raw(0, 10**7), file_bytes=10**6)


def test_header_may_not_run_past_the_file(tiny):
    refuses(tiny[:5000], file_bytes=5000)


def test_reads_a_file(tiny_model, tiny):
    assert read_file(tiny_model) == read_info(tiny, len(tiny))


def test_reads_a_header_longer_than_the_first_prefix(tmp_path):
    path = tmp_path / "long.gguf"
    path.write_bytes(header(basics() + [string("general.description", "x" * 3_000_000)], []))
    assert read_file(path).layers == 2


def test_truncated_file_is_refused(tmp_path, tiny):
    path = tmp_path / "cut.gguf"
    path.write_bytes(tiny[:5000])
    with pytest.raises(ValueError):
        read_file(path)


def test_only_experts_in_use_are_read_per_token(tiny):
    info = read_info(tiny, len(tiny))
    experts = sum(info.expert_bytes)
    assert info.mixture
    assert info.active_bytes == sum(info.layer_bytes) + info.output_bytes - experts + experts * 2 / 8
    dense = read_info(header(basics(), [tensor("blk.0.x", (8,))]), BIG)
    assert not dense.mixture and dense.active_bytes == 16


def test_another_quantization_scales_weights_but_not_chat_memory(tiny):
    info = read_info(tiny, len(tiny))
    half = scale_info(info, info.file_bytes // 2)
    assert half.file_bytes == info.file_bytes // 2
    assert half.layer_bytes[0] == pytest.approx(info.layer_bytes[0] / 2, abs=2)
    assert half.expert_bytes[0] == pytest.approx(info.expert_bytes[0] / 2, abs=2)
    assert half.output_bytes == pytest.approx(info.output_bytes / 2, abs=2)
    assert half.kv_per_token == info.kv_per_token
