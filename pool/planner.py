"""Decides which machines hold which layers."""
from bisect import bisect_left
from dataclasses import dataclass
from itertools import combinations

from pool.gguf import ModelInfo

# Calibrated against published llama.cpp speeds, see the tests.
EFFICIENCY = 0.6  # share of a device's memory bandwidth that a reply really gets
BASE_MS = 2.5  # fixed work per token
HOP_MS = 2.0  # software cost of each extra machine, on top of its network round trip
READ_BATCH = 512
READ_SPEEDUP = 8  # prompt tokens are read together, far faster than replies are written (not calibrated)
MAX_SPLIT = 4
BIG_GROUPS_FROM = 12  # groups of three and more are formed from this many of the best machines
SLOWER_FOR_A_COPY = 2.0  # replies may take this many times longer so that a second copy fits
EXTRA_MACHINE_COST = 0.05  # each extra machine must make replies this much faster: it can fail too
WORKING_ROOM = 500_000_000  # kept free on every GPU for scratch buffers


@dataclass(frozen=True)
class Device:
    name: str
    kind: str  # "cuda", "metal", "vulkan" or "cpu"
    total: int
    free: int
    bandwidth: float  # GB/s


@dataclass(frozen=True)
class Machine:
    id: str
    name: str
    devices: tuple[Device, ...]
    ram_free: int
    ram_bandwidth: float
    link: str = "wired"  # or "wifi"
    rtt_ms: float = 0.4
    mbps: float = 1000
    can_lead: bool = True
    shared: bool = False  # the GPU uses system memory, so there is nothing to spill to


@dataclass(frozen=True)
class Placement:
    machine: str
    layers: tuple[int, ...]  # one count per device of that machine


@dataclass(frozen=True)
class Line:
    """One whole copy of the model. Layers run in placement order and the lead is last.

    Two exceptions, both as llama.cpp does it: a lead without a GPU takes the first layers,
    and the first `spill` layers are counted in the lead's placement but sit in system memory
    (only their experts for a mixture).
    """

    placements: tuple[Placement, ...]
    spill: int
    ms: float

    @property
    def machines(self) -> tuple[str, ...]:
        return tuple(p.machine for p in self.placements)

    @property
    def lead(self) -> str:
        return self.placements[-1].machine

    def layers_of(self, machine_id: str) -> int:
        return sum(sum(p.layers) for p in self.placements if p.machine == machine_id)


@dataclass(frozen=True)
class Plan:
    lines: tuple[Line, ...]
    spare: tuple[str, ...]


def _room(info: ModelInfo) -> int:
    return min(WORKING_ROOM, info.file_bytes // 10 + 64_000_000)


def _usable(device: Device, shared: bool, info: ModelInfo) -> int:
    """Memory of one device that the model may fill."""
    if device.kind == "metal":
        ceiling = 0.95  # its total is already the share macOS allows
    else:
        ceiling = 0.72 if shared or device.kind == "cpu" else 0.9
    return max(0, min(device.free, int(device.total * ceiling)) - _room(info))


def _layer_costs(info: ModelInfo, ctx: int, slots: int) -> list[int]:
    """GPU bytes of each layer: its weights and the chat memory that lives with it."""
    return [w + kv * ctx * slots for w, kv in zip(info.layer_bytes, info.kv_per_token)]


def line_bytes(info: ModelInfo, ctx: int, slots: int) -> int:
    """GPU memory for one whole copy, with chat memory and one device's working room."""
    return sum(_layer_costs(info, ctx, slots)) + info.input_bytes + info.output_bytes + _room(info)


def _pack(costs: list[int], rooms: list[int]) -> list[int]:
    """Fills devices in order with consecutive layers; returns the count on each."""
    counts, at = [], 0
    for room in rooms:
        start = at
        while at < len(costs) and costs[at] <= room:
            room -= costs[at]
            at += 1
        counts.append(at - start)
    return counts


def _cpu_only(machine: Machine) -> bool:
    return all(d.kind == "cpu" for d in machine.devices)


def _fill_machine(
    machine: Machine, costs: list[int], info: ModelInfo, is_lead: bool, backwards: bool
) -> list[int] | None:
    """Layers per device, using no more of the faster devices than needed.

    `backwards` takes the last layers of `costs`, not the first.
    A lead's last device also holds the input and output weights.
    """
    rooms = [_usable(d, machine.shared, info) for d in machine.devices]
    if is_lead:
        rooms[-1] -= info.input_bytes + info.output_bytes
        if rooms[-1] < 0:
            return None
    step = -1 if backwards else 1
    fastest = sorted(range(len(rooms)), key=lambda i: -machine.devices[i].bandwidth)
    for used in range(1, len(rooms) + 1):
        chosen = set(fastest[:used])
        offered = [room if i in chosen else -1 for i, room in enumerate(rooms)]
        counts = _pack(costs[::step], offered[::step])[::step]
        if sum(counts) == len(costs):
            break
    return counts


def _build(layers: list[tuple[str, list[int]]], spill: int, machines: list[Machine], info: ModelInfo) -> Line:
    placements = tuple(Placement(id, tuple(counts)) for id, counts in layers)
    ms = token_ms(Line(placements, spill, 0), machines, info)
    return Line(placements, spill, ms)


def _priority(machine: Machine, info: ModelInfo) -> tuple:
    """Fastest memory first, then the roomiest."""
    room = sum(_usable(d, machine.shared, info) for d in machine.devices)
    return -max(d.bandwidth for d in machine.devices), -room, machine.id


def _split(ordered: list[Machine], lead: Machine, costs: list[int], info: ModelInfo) -> dict | None:
    """Layers per machine when `ordered` take as many as they can in turn, or None.

    Helpers fill from one end and the lead from the other; everyone gets at least one.
    """
    lead_first = len(ordered) > 1 and _cpu_only(lead)
    low, high, counts = 0, len(costs), {}
    for machine in ordered:
        leads = machine is lead
        backwards = leads != lead_first
        kept_for_lead = 0 if leads or lead.id in counts else 1
        start, end = (low + kept_for_lead, high) if lead_first else (low, high - kept_for_lead)
        share = _fill_machine(machine, costs[start:end], info, leads, backwards)
        if share is None or not sum(share):
            return None
        counts[machine.id] = share
        if backwards:
            high -= sum(share)
        else:
            low += sum(share)
    return counts if low == high else None


def _can_spill(machine: Machine) -> bool:
    return not machine.shared and all(d.kind != "cpu" for d in machine.devices)


def _spilled(machine: Machine, info: ModelInfo, ctx: int, slots: int) -> Line | None:
    """One machine that keeps as few of the first layers as possible in system memory.

    A mixture moves only their experts; a dense model moves the whole layer and its chat memory.
    """
    costs = _layer_costs(info, ctx, slots)
    moved = list(info.expert_bytes) if info.mixture else costs
    most = info.layers if info.mixture else info.layers - 1

    def fill(spill: int) -> list[int] | None:
        left = [c - moved[i] if i < spill else c for i, c in enumerate(costs)]
        counts = _fill_machine(machine, left, info, is_lead=True, backwards=True)
        return counts if counts is not None and sum(counts) == len(left) else None

    if fill(most) is None:
        return None
    spill = bisect_left(range(most), True, lo=1, key=lambda s: fill(s) is not None)
    if sum(moved[:spill]) > max(0, int(machine.ram_free * 0.9) - _room(info)):
        return None
    return _build([(machine.id, fill(spill))], spill, [machine], info)


def _line(group: tuple[Machine, ...], info: ModelInfo, ctx: int, slots: int) -> Line | None:
    """The line these machines form, led by the fastest one that can, or None."""
    if len(group) > 1 and any(m.link == "wifi" for m in group):
        return None
    costs = _layer_costs(info, ctx, slots)
    ordered = sorted(group, key=lambda m: _priority(m, info))
    for lead in ordered:
        if lead.can_lead and (counts := _split(ordered, lead, costs, info)):
            helpers = [(m.id, counts[m.id]) for m in ordered if m is not lead]
            if _cpu_only(lead):
                helpers.reverse()  # they filled from the last layer down
            return _build([*helpers, (lead.id, counts[lead.id])], 0, list(group), info)
    if len(group) == 1 and group[0].can_lead and _can_spill(group[0]):
        return _spilled(group[0], info, ctx, slots)
    return None


def plan(
    machines: list[Machine], info: ModelInfo, ctx: int = 32768, slots: int = 2, copies: int = 2,
    keep: tuple[Line, ...] = (),
) -> Plan:
    """Up to `copies` lines on separate machines: as many as fit, each as fast as possible.

    Lines in `keep` are already running: they are returned as they are and their machines are not reused.
    """
    busy = {id for line in keep for id in line.machines}
    free = [m for m in machines if m.devices and m.id not in busy]
    best = sorted(free, key=lambda m: _priority(m, info))[:BIG_GROUPS_FROM]
    candidates = [
        line
        for size in range(1, MAX_SPLIT + 1)
        for group in combinations(free if size < 3 else best, size)
        if (line := _line(group, info, ctx, slots))
    ]
    lines = [*keep, *_choose(candidates, copies - len(keep))]
    used = {id for line in lines for id in line.machines}
    return Plan(tuple(lines), tuple(m.id for m in machines if m.id not in used))


def _choose(candidates: list[Line], wanted: int) -> list[Line]:
    """Best lines first. One that leaves no room for the next copy is passed over, unless it is far faster."""
    def score(c: Line) -> tuple:
        return c.ms * (1 + EXTRA_MACHINE_COST * (len(c.machines) - 1)), c.machines

    left = sorted(candidates, key=score)
    chosen: list[Line] = []
    while left and len(chosen) < wanted:
        pick = left[0]
        if len(chosen) + 1 < wanted:
            sets = [set(c.machines) for c in left]
            roomy = next((c for c, s in zip(left, sets) if any(s.isdisjoint(o) for o in sets)), pick)
            if roomy.ms <= pick.ms * SLOWER_FOR_A_COPY:
                pick = roomy
        chosen.append(pick)
        left = [c for c in left if set(c.machines).isdisjoint(pick.machines)]
    return chosen


def _device_ms(line: Line, by_id: dict[str, Machine], info: ModelInfo) -> float:
    """Time all devices together spend reading weights for one token."""
    share = info.experts_used / info.experts if info.experts else 0
    total, start = 0.0, 0
    placements = list(line.placements)
    if _cpu_only(by_id[line.lead]):
        placements.insert(0, placements.pop())
    for p in placements:
        machine = by_id[p.machine]
        for i, (device, count) in enumerate(zip(machine.devices, p.layers)):
            layers = range(start, start + count)
            start += count
            weights = sum(info.layer_bytes[n] for n in layers)
            active = weights - sum(info.expert_bytes[n] * (1 - share) for n in layers)
            if p.machine == line.lead and i == len(p.layers) - 1:
                weights += info.output_bytes
                active += info.output_bytes
            if not weights:
                continue
            spilled = info.expert_bytes if info.mixture else info.layer_bytes
            slow = sum(spilled[n] for n in layers if n < line.spill) / weights
            seconds = active * ((1 - slow) / device.bandwidth + slow / machine.ram_bandwidth) / 1e9
            total += seconds / EFFICIENCY * 1000
    return total


def _transfer_ms(bytes_sent: float, helper: Machine, lead: Machine) -> float:
    return bytes_sent * 8 / (min(helper.mbps, lead.mbps) * 1000)


def token_ms(line: Line, machines: list[Machine], info: ModelInfo) -> float:
    """Estimated time for one token of a reply."""
    by_id = {m.id: m for m in machines}
    hops = sum(
        HOP_MS + by_id[h].rtt_ms + _transfer_ms(info.hidden * 4, by_id[h], by_id[line.lead])
        for h in line.machines[:-1]
    )
    return BASE_MS + _device_ms(line, by_id, info) + hops


def read_ms(line: Line, machines: list[Machine], info: ModelInfo, tokens: int) -> float:
    """Rough time to read a prompt: batches are far quicker per token than writing."""
    by_id = {m.id: m for m in machines}
    weights = tokens * _device_ms(line, by_id, info) / READ_SPEEDUP
    batches = -(-tokens // READ_BATCH)
    hops = sum(
        batches * (HOP_MS + by_id[h].rtt_ms) + _transfer_ms(tokens * info.hidden * 4, by_id[h], by_id[line.lead])
        for h in line.machines[:-1]
    )
    return weights + hops
