from pool.gguf import ModelInfo
from pool.planner import Device, Line, Machine, Placement, token_ms

GB = 10**9
CTX, SLOTS = 8192, 2
VOCAB = 151936


def moe(file_gb: float, layers: int = 40, kv: int = 700) -> ModelInfo:
    """Like Qwen3.6 35B-A3B: 8 of 256 experts run, so 8.6% of the weights are read per token."""
    each = int(file_gb * GB / layers)
    return ModelInfo(
        arch="qwen3moe", name="35B", layers=layers, hidden=2048, context=32768, vocab=VOCAB,
        layer_bytes=(each,) * layers, expert_bytes=(int(each * 0.944),) * layers,
        input_bytes=0, output_bytes=0, kv_per_token=(kv,) * layers,
        experts=256, experts_used=8, file_bytes=int(file_gb * GB), chat_template=True,
    )


Q4, IQ4 = moe(22.29), moe(19.7)


def machine(id, gb, bandwidth=300, ram=0, kind="cuda", shared=False, **kw) -> Machine:
    size = int(gb * GB)
    return Machine(id, id, (Device("gpu0", kind, size, size, bandwidth),), int(ram * GB), 80, shared=shared, **kw)


def near(name: str, ms: float, measured: float) -> None:
    got = 1000 / ms
    print(f"{name:36} model {got:6.1f}  measured {measured}")
    assert abs(got - measured) / measured < 0.2, name


def alone(m: Machine, info: ModelInfo) -> float:
    return token_ms(Line((Placement(m.id, (info.layers,)),), 0, 0), [m], info)


def test_speed_of_one_machine_matches_published_measurements():
    near("RTX 3090, all in GPU memory", alone(machine("a", 24, 936), Q4), 157.7)
    near("Integrated graphics, 32 GB", alone(machine("b", 32, 90, shared=True), Q4), 24)


def test_speed_of_two_machines_matches_published_measurements():
    """Measured with llama.cpp defaults, which also send every word's score back to the first machine."""
    for name, rtt, mbps, measured in (("cable", 1.2, 1000, 39.4), ("Wi-Fi", 8.2, 600, 28.3)):
        arc = machine("arc", 12, 456, rtt_ms=rtt, mbps=mbps)
        mac = machine("mac", 12, 120, rtt_ms=rtt, mbps=mbps, shared=True)
        line = Line((Placement("mac", (20,)), Placement("arc", (20,))), 0, 0)
        scores = VOCAB * 4 * 8 / (mbps * 1000)
        near(f"Mac mini + Intel Arc, {name}", token_ms(line, [arc, mac], IQ4) + scores, measured)
