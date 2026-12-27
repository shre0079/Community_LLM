import struct

import pytest

from pool.gguf import NeedMore, read_info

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
