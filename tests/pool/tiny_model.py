"""Builds a tiny random mixture model. Its text is nonsense, but it loads, splits and saves state like a real one."""
import sys
from pathlib import Path

import gguf
import numpy as np

LAYERS, WIDTH, HEADS, HEAD_DIM, FF, EXPERTS, USED = 12, 256, 4, 64, 256, 8, 2
TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def byte_alphabet() -> list[str]:
    """GPT-2's printable stand-in for each of the 256 bytes."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table, extra = {b: chr(b) for b in keep}, 0
    for b in range(256):
        if b not in table:
            table[b] = chr(256 + extra)
            extra += 1
    return [table[b] for b in range(256)]


def build(path: Path, hindi: bool = False) -> Path:
    """With hindi=True it always writes "न👋न👋…", letters that take three and four tokens each."""
    alphabet = byte_alphabet()
    words = ["Ġpool", "Ġthe", "Ġgpu", "Ġfast", "Ġchat", "Ġline"]
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    tokens = alphabet + words + special
    w = gguf.GGUFWriter(str(path), "qwen3moe")
    w.add_name("Tiny pool test model")
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(tokens)
    w.add_token_types([1] * (len(tokens) - 3) + [3] * 3)
    w.add_token_merges(["Ġ p"])
    w.add_eos_token_id(len(tokens) - 1)
    w.add_pad_token_id(len(tokens) - 3)
    w.add_chat_template(TEMPLATE)
    w.add_block_count(LAYERS)
    w.add_context_length(32768)
    w.add_embedding_length(WIDTH)
    w.add_feed_forward_length(FF)
    w.add_head_count(HEADS)
    w.add_head_count_kv(HEADS)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(1e6)
    w.add_expert_count(EXPERTS)
    w.add_expert_used_count(USED)
    w.add_expert_feed_forward_length(FF)
    w.add_file_type(1)

    rng = np.random.default_rng(0)

    def rand(*shape):
        return (rng.standard_normal(shape) * 0.06).astype(np.float16)

    head = rand(len(tokens), WIDTH) * 3
    # Only plain letters, spaces and whole words may be chosen freely, so replies are always readable text.
    allowed = {alphabet[b] for b in range(97, 123)} | {alphabet[32]} | set(words)
    for i, t in enumerate(tokens):
        if t not in allowed:
            head[i] = 0
    embed, mix = rand(len(tokens), WIDTH) * 8, 1.0
    if hindi:  # the layers do nothing, and each byte leads to the next
        mix, chain = 0.0, "\nन👋न".encode()[:-2]
        embed[:], head[:] = 0, 0
        for i, (byte, following) in enumerate(zip(chain, chain[1:])):
            embed[byte, i] = 1
            head[following, i] = 1
    w.add_tensor("token_embd.weight", embed)
    w.add_tensor("output_norm.weight", np.ones(WIDTH, np.float32))
    w.add_tensor("output.weight", head)
    for i in range(LAYERS):
        b = f"blk.{i}."
        for n in ("attn_norm", "ffn_norm"):
            w.add_tensor(b + n + ".weight", np.ones(WIDTH, np.float32))
        for n in ("attn_q_norm", "attn_k_norm"):
            w.add_tensor(b + n + ".weight", np.ones(HEAD_DIM, np.float32))
        for n in ("attn_q", "attn_k", "attn_v"):
            w.add_tensor(b + n + ".weight", rand(WIDTH, WIDTH))
        w.add_tensor(b + "attn_output.weight", rand(WIDTH, WIDTH) * np.float16(mix))
        w.add_tensor(b + "ffn_gate_inp.weight", rand(EXPERTS, WIDTH))
        for n in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            w.add_tensor(b + n + ".weight", rand(EXPERTS, FF, WIDTH) * np.float16(mix))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
