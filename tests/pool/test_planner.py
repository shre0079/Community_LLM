import random
import time
from dataclasses import replace
from itertools import combinations

from pool import planner
from pool.gguf import ModelInfo, read_file
from pool.planner import Device, Line, Machine, Placement, Plan, line_bytes, plan, read_ms, token_ms
from rig import hardware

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
    pool = [machine("f1", 8, 900), machine("f2", 8, 900), machine("s1", 5.2, 500), machine("s2", 5.2, 500)]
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


def random_model(r: random.Random, uniform: bool = False) -> ModelInfo:
    layers = r.randint(2, 64)
    mixture = r.random() < 0.4
    each = r.randint(50, 900) * 1_000_000
    weights = [each if uniform else r.randint(each // 4, each) for _ in range(layers)]
    hybrid = [0 if not uniform and r.random() < 0.3 else r.randint(1, 4000) for _ in range(layers)]
    return small(
        layers=layers, layer_bytes=tuple(weights),
        expert_bytes=tuple(int(w * 0.9) if mixture else 0 for w in weights),
        experts=64 if mixture else 0, experts_used=8 if mixture else 0,
        kv_per_token=(1000,) * layers if uniform else tuple(hybrid),
        input_bytes=r.randint(0, 1) * GB, output_bytes=r.randint(0, 1) * GB,
        file_bytes=sum(weights),
    )


def random_machine(r: random.Random, id: str) -> Machine:
    kind = r.choice(["cuda", "cuda", "metal", "vulkan", "cpu"])
    cards = []
    for i in range(r.choice([1, 1, 1, 2])):
        total = r.randint(2, 48) * GB
        cards.append(Device(f"g{i}", kind, total, int(total * r.uniform(0.3, 1)), r.choice([60, 120, 300, 900])))
    return Machine(
        id, id, tuple(cards), r.randint(0, 64) * GB, 60, link=r.choice(["wired"] * 4 + ["wifi"]),
        can_lead=r.random() < 0.85, shared=kind in ("metal", "cpu"),
    )


def ceiling(m: Machine, d: Device) -> float:
    return 0.95 if d.kind == "metal" else 0.72 if m.shared or d.kind == "cpu" else 0.9


def check(result: Plan, machines: list[Machine], info: ModelInfo, ctx: int, slots: int) -> None:
    by_id = {m.id: m for m in machines}
    used = [id for line in result.lines for id in line.machines]
    assert len(used) == len(set(used)) and sorted(used + list(result.spare)) == sorted(by_id)
    assert len(result.lines) <= 2
    room = min(500_000_000, info.file_bytes // 10 + 64_000_000)
    for line in result.lines:
        group = [by_id[id] for id in line.machines]
        assert len(group) <= 4 and by_id[line.lead].can_lead
        assert len(group) == 1 or all(m.link == "wired" for m in group)
        assert not line.spill or (len(group) == 1 and not group[0].shared and group[0].devices[0].kind != "cpu")
        assert sum(line.layers_of(id) for id in line.machines) == info.layers
        at, in_ram = 0, 0
        laid_out = list(zip(line.placements, group))
        if all(d.kind == "cpu" for d in group[-1].devices):
            laid_out.insert(0, laid_out.pop())  # llama.cpp gives a lead without a GPU the first layers
        for p, m in laid_out:
            assert len(p.layers) == len(m.devices) and sum(p.layers) >= 1
            for i, (d, count) in enumerate(zip(m.devices, p.layers)):
                need = info.input_bytes + info.output_bytes if m.id == line.lead and i == len(p.layers) - 1 else 0
                for n in range(at, at + count):
                    cost = info.layer_bytes[n] + info.kv_per_token[n] * ctx * slots
                    moved = (info.expert_bytes[n] if info.mixture else cost) if n < line.spill else 0
                    need, in_ram = need + cost - moved, in_ram + moved
                at += count
                assert not need or need <= min(d.free, int(d.total * ceiling(m, d))) - room
        assert at == info.layers
        assert in_ram <= group[0].ram_free


def test_every_plan_keeps_the_rules_on_random_pools():
    r, two, spilled, grouped = random.Random(1), 0, 0, 0
    for _ in range(300):
        info = random_model(r)
        machines = [random_machine(r, f"m{i}") for i in range(r.randint(1, 7))]
        ctx = r.choice([4096, 32768])
        first = plan(machines, info, ctx)
        check(first, machines, info, ctx, 2)
        keep = first.lines[: r.randint(0, len(first.lines))]
        again = plan(machines + [random_machine(r, "new")], info, ctx, keep=keep)
        assert again.lines[: len(keep)] == keep
        two += len(first.lines) == 2
        spilled += any(line.spill for line in first.lines)
        grouped += any(len(line.machines) > 1 for line in first.lines)
    assert min(two, spilled, grouped) > 10, "the random pools are too easy or too hard"


def holds(group: tuple[Machine, ...], info: ModelInfo) -> bool:
    """Brute force for equal layers and one device each: whole layers per machine, added up."""
    if len(group) > 4 or (len(group) > 1 and any(m.link == "wifi" for m in group)):
        return False
    room = min(500_000_000, info.file_bytes // 10 + 64_000_000)
    cost = info.layer_bytes[0] + info.kv_per_token[0] * 8192 * 2
    for lead in group:
        fits = []
        for m in group:
            d = m.devices[0]
            space = min(d.free, int(d.total * ceiling(m, d))) - room
            space -= info.input_bytes + info.output_bytes if m is lead else 0
            fits.append(max(0, space) // cost if space >= 0 else -1)
        if lead.can_lead and min(fits) >= 0 and fits[group.index(lead)] >= 1 and sum(fits) >= info.layers:
            return True
    return False


def test_two_lines_whenever_two_separate_groups_fit(monkeypatch):
    monkeypatch.setattr(planner, "SLOWER_FOR_A_COPY", float("inf"))
    r, seen = random.Random(2), [0, 0, 0]
    for _ in range(300):
        info = random_model(r, uniform=True)
        machines = []
        for i in range(r.randint(2, 6)):
            m = random_machine(r, f"m{i}")
            machines.append(replace(m, devices=m.devices[:1], ram_free=0))
        fitting = [set(g) for n in range(1, len(machines) + 1) for g in combinations([m.id for m in machines], n)
                   if holds(tuple(m for m in machines if m.id in g), info)]
        possible = 2 if any(a.isdisjoint(b) for a in fitting for b in fitting) else int(bool(fitting))
        assert len(plan(machines, info, 8192).lines) == possible
        seen[possible] += 1
    assert min(seen) > 20, seen


def test_twelve_machines_are_planned_within_a_second():
    info = moe(22.29, layers=64)
    machines = [machine(f"m{i}", 8 + i % 3, 100 + 50 * i, ram=32) for i in range(12)]
    started = time.perf_counter()
    assert len(plan(machines, info).lines) == 2
    took = time.perf_counter() - started
    print(f"12 machines: {took:.3f} s")
    assert took < 1


def pretend(id: str, gb: float, bandwidth: float = 50) -> Machine:
    """The made-up machines of the end-to-end tests."""
    spec = hardware(gb, bandwidth)
    return Machine(
        id, id, tuple(Device(**d) for d in spec["devices"]), spec["ram_free"], spec["ram_bandwidth"],
        link=spec["link"], mbps=spec["mbps"], shared=spec["shared"],
    )


def tiny_lines(tiny_model, *machines: Machine) -> list[set[str]]:
    result = plan(list(machines), read_file(tiny_model), ctx=8192, slots=2)
    return [set(line.machines) for line in result.lines]


def test_tiny_model_chat_memory_is_far_bigger_than_its_weights(tiny_model):
    info = read_file(tiny_model)
    assert sum(info.kv_per_token) * 8192 * 2 > 200_000_000  # so two 0.055 GB machines cannot hold it
    assert tiny_lines(tiny_model, pretend("a", 0.055), pretend("b", 0.055)) == []


def test_two_small_machines_hold_the_tiny_model_only_together(tiny_model):
    assert tiny_lines(tiny_model, pretend("a", 0.3)) == []
    assert tiny_lines(tiny_model, pretend("a", 0.3), pretend("b", 0.3)) == [{"a", "b"}]


def test_tiny_model_on_a_big_and_a_useless_machine(tiny_model):
    assert tiny_lines(tiny_model, pretend("big", 4), pretend("none", 0.001)) == [{"big"}]


def test_tiny_model_gets_a_split_line_and_a_single_one(tiny_model):
    pool = [pretend("a", 0.3), pretend("b", 0.3), pretend("big", 4, 10), pretend("client", 0.001)]
    lines = tiny_lines(tiny_model, *pool)
    assert sorted(lines, key=len) == [{"big"}, {"a", "b"}]


def test_a_lead_without_a_gpu_holds_the_first_layers():
    # The first layers are the big ones: only a plan that knows the CPU lead gets them stays within memory.
    info = small(layers=4, layer_bytes=(4 * GB, 4 * GB, GB, GB))
    cpus = [machine("a", 7, 100, kind="cpu", shared=True), machine("b", 14, 50, kind="cpu", shared=True)]
    result = plan(cpus, info, copies=1)
    assert result.lines[0].lead == "a" and result.lines[0].machines == ("b", "a")
    check(result, cpus, info, 32768, 2)
    assert result.lines[0].layers_of("a") == 1


def test_a_mac_may_use_nearly_all_that_macos_allows():
    info = small()
    need = line_bytes(info, 32768, 2) / GB
    assert plan([machine("mac", need / 0.95 + 0.1, 270, kind="metal", shared=True)], info).lines


def test_a_second_copy_is_not_worth_very_slow_replies():
    def pool(slow):
        return [machine("a", 8, 1000), machine("b", 8, 1000), machine("c", 5.2, slow), machine("d", 5.2, slow)]

    (only,) = plan(pool(60), small()).lines
    assert set(only.machines) == {"a", "b"}
    assert len(plan(pool(500), small()).lines) == 2


def test_a_big_office_is_planned_quickly():
    pool = [machine(f"m{n:02}", 6 + n % 5, 200 + n) for n in range(40)]
    started = time.perf_counter()
    assert len(plan(pool, small()).lines) == 2
    assert time.perf_counter() - started < 2
