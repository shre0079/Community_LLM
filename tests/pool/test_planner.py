from pool.gguf import ModelInfo
from pool.planner import Device, Line, Machine, Placement, line_bytes, plan, read_ms, token_ms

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


def small(layers: int = 10, weight: int = GB, **kw) -> ModelInfo:
    """A dense model with 1 GB per layer and no chat memory: easy sums."""
    fields = dict(
        arch="llama", name="dense", layers=layers, hidden=4096, context=32768, vocab=VOCAB,
        layer_bytes=(weight,) * layers, expert_bytes=(0,) * layers, input_bytes=0, output_bytes=0,
        kv_per_token=(0,) * layers, experts=0, experts_used=0, file_bytes=layers * weight, chat_template=True,
    )
    return ModelInfo(**(fields | kw))


def test_one_copy_needs_weights_chat_memory_and_working_room():
    info = small(kv_per_token=(1000,) * 10, input_bytes=GB, output_bytes=GB)
    assert line_bytes(info, 1000, 2) == 12 * GB + 10 * 2_000_000 + 500_000_000


def test_headroom_is_left_on_every_device():
    info = small()
    assert plan([machine("a", 11.7)], info).lines  # 90% of 11.7 GB less 0.5 GB holds 10 GB
    assert not plan([machine("a", 11.6)], info).lines
    assert plan([machine("a", 14.6, shared=True)], info).lines  # shared memory: 72%
    assert not plan([machine("a", 14.5, shared=True)], info).lines
    busy = Machine("a", "a", (Device("g", "cuda", 24 * GB, 10 * GB, 300),), 0, 80)
    assert not plan([busy], info).lines


def test_working_room_shrinks_for_tiny_models():
    info = small(weight=1_000_000)  # 10 MB model: 1 MB + 64 MB of room
    assert line_bytes(info, 100, 1) == 10_000_000 + 65_000_000


def test_two_copies_when_two_machines_can_each_hold_one():
    a, b, c = machine("a", 16, 200), machine("b", 16, 400), machine("c", 16, 300)
    result = plan([a, b, c], small())
    assert [line.machines for line in result.lines] == [("b",), ("c",)]
    assert result.lines[0].layers_of("b") == 10 and result.lines[0].lead == "b"
    assert result.spare == ("a",)
    assert len(plan([a, b, c], small(), copies=1).lines) == 1


def test_a_machine_that_cannot_lead_never_works_alone():
    result = plan([machine("a", 16, can_lead=False)], small())
    assert result.lines == () and result.spare == ("a",)


def test_two_gpus_in_one_machine_share_a_copy_and_the_faster_is_used_first():
    cards = (Device("slow", "cuda", 16 * GB, 16 * GB, 100), Device("fast", "cuda", 16 * GB, 16 * GB, 900))
    both = Machine("a", "a", cards, 0, 80)
    assert plan([both], small()).lines[0].placements[0].layers == (0, 10)
    assert plan([both], small(layers=20)).lines[0].placements[0].layers == (7, 13)


def test_cabled_machines_hold_a_copy_together_with_the_fastest_leading():
    pool = [machine("slow", 8, 100), machine("fast", 8, 900)]
    (line,) = plan(pool, small()).lines
    assert line.machines == ("slow", "fast") and line.lead == "fast"
    assert (line.layers_of("fast"), line.layers_of("slow")) == (6, 4)
    assert line.ms == token_ms(line, pool, small())


def test_the_lead_is_the_fastest_machine_that_can_lead():
    pool = [machine("gpu", 8, 900, can_lead=False), machine("slow", 8, 100), machine("mid", 8, 300)]
    (line,) = plan(pool, small()).lines
    assert line.lead == "mid" and line.machines == ("gpu", "mid")


def test_a_lead_that_cannot_take_much_still_holds_the_last_layer():
    pool = [machine("gpu", 24, 900, can_lead=False), machine("small", 3, 100)]
    (line,) = plan(pool, small()).lines
    assert line.machines == ("gpu", "small") and line.placements[1].layers == (1,)


def test_wifi_machines_only_work_alone():
    assert not plan([machine("a", 8, link="wifi"), machine("b", 8)], small()).lines
    assert plan([machine("a", 16, link="wifi")], small()).lines


def test_at_most_four_machines_form_a_line():
    info = small()
    assert len(plan([machine(f"m{i}", 3.9) for i in range(4)], info).lines[0].machines) == 4
    assert not plan([machine(f"m{i}", 3.3) for i in range(5)], info).lines


def test_an_extra_machine_must_earn_its_place():
    pool = [machine("big", 16, 300), machine("other", 16, 300)]
    assert plan(pool, small(), copies=1).lines[0].machines == ("big",)


def test_two_copies_win_over_the_single_fastest_group():
    # The two fast cards are the quickest pair, but the rest could not hold a second copy between them.
    pool = [machine("f1", 8, 900), machine("f2", 8, 900), machine("s1", 5.2, 100), machine("s2", 5.2, 100)]
    lines = plan(pool, small()).lines
    assert [set(line.machines) for line in lines] in ([{"f1", "s1"}, {"f2", "s2"}], [{"f1", "s2"}, {"f2", "s1"}])
    assert set(plan(pool, small(), copies=1).lines[0].machines) == {"f1", "f2"}


def test_a_machine_working_alone_may_use_system_memory():
    pc = machine("pc", 8, ram=32)  # 6.7 GB of 10 fits the GPU
    (line,) = plan([pc], small()).lines
    assert line.spill == 4 and line.layers_of("pc") == 10
    assert line.ms > 1.5 * alone(machine("big", 24), small())


def test_a_mixture_moves_only_experts_so_more_layers_spill():
    info = small(experts=256, experts_used=8, expert_bytes=(GB // 2,) * 10)
    (line,) = plan([machine("pc", 8, ram=32)], info).lines
    assert line.spill == 7  # 10 GB - 7 x 0.5 GB fits in 6.7 GB


def test_no_spill_without_enough_system_memory_or_on_shared_memory():
    assert not plan([machine("pc", 8, ram=3)], small()).lines
    assert not plan([machine("mac", 8, ram=32, shared=True)], small()).lines
    assert not plan([machine("cpu", 8, ram=32, kind="cpu")], small()).lines


def test_a_group_never_spills():
    lines = plan([machine("a", 5, ram=64), machine("b", 8, ram=64)], small(), copies=1).lines
    assert lines[0].spill == 0 and len(lines[0].machines) == 2


def test_laptop_with_spill_matches_published_measurement():
    laptop = machine("laptop", 8, 300, ram=32)
    (line,) = plan([laptop], Q4, CTX, SLOTS).lines
    assert line.spill > 0
    near("8 GB RTX laptop + 32 GB RAM", line.ms, 32.8)


def test_running_lines_are_never_changed():
    old = plan([machine("a", 8, 100), machine("b", 8, 100)], small()).lines
    better = [machine("c", 24, 900), machine("d", 24, 900)]
    pool = [machine("a", 8, 100), machine("b", 8, 100), *better]
    result = plan(pool, small(), keep=old)
    assert result.lines[0] is old[0] and [line.machines for line in result.lines[1:]] == [("c",)]
    assert result.spare == ("d",)
    full = plan(pool, small(), keep=result.lines)
    assert full.lines == result.lines


def test_reading_a_prompt_is_quicker_per_token_than_writing_and_pays_the_network():
    pool = [machine("a", 8, 100), machine("b", 8, 100)]
    (line,) = plan(pool, small()).lines
    assert read_ms(line, pool, small(), 0) == 0
    assert read_ms(line, pool, small(), 4000) < 4000 * line.ms
    slow = [machine("a", 8, 100, mbps=100), machine("b", 8, 100, mbps=100)]
    assert read_ms(line, slow, small(), 4000) > read_ms(line, pool, small(), 4000)
