"""Decides which machines hold which layers."""
from dataclasses import dataclass
from itertools import combinations

from pool.gguf import ModelInfo

# Calibrated against published llama.cpp speeds, see the tests.
EFFICIENCY = 0.6  # share of a device's memory bandwidth that a reply really gets
BASE_MS = 2.5  # fixed work per token
HOP_MS = 2.0  # software cost of each extra machine, on top of its network round trip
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

    The first `spill` layers are counted in the lead's placement but sit in system memory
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


def _fill_machine(machine: Machine, costs: list[int], info: ModelInfo, is_lead: bool) -> list[int] | None:
    """Layers per device, using no more of the faster devices than needed.

    A lead takes the last layers, and its last device also holds the input and output weights.
    """
    rooms = [_usable(d, machine.shared, info) for d in machine.devices]
    if is_lead:
        rooms[-1] -= info.input_bytes + info.output_bytes
        if rooms[-1] < 0:
            return None
    step = -1 if is_lead else 1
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


def _alone(machine: Machine, info: ModelInfo, ctx: int, slots: int) -> Line | None:
    costs = _layer_costs(info, ctx, slots)
    counts = _fill_machine(machine, costs, info, is_lead=True)
    if counts is None or sum(counts) < len(costs):
        return None
    return _build([(machine.id, counts)], 0, [machine], info)


def plan(
    machines: list[Machine], info: ModelInfo, ctx: int = 32768, slots: int = 2, copies: int = 2,
) -> Plan:
    """Up to `copies` lines on separate machines: as many as fit, each as fast as possible."""
    free = [m for m in machines if m.devices]
    candidates = [line for m in free if m.can_lead and (line := _alone(m, info, ctx, slots))]
    lines = _choose(candidates, copies)
    used = {id for line in lines for id in line.machines}
    return Plan(tuple(lines), tuple(m.id for m in machines if m.id not in used))


def _choose(candidates: list[Line], wanted: int) -> list[Line]:
    """Best lines first, but never one that would leave no room for the next copy."""
    left = sorted(candidates, key=lambda c: (c.ms, c.machines))
    chosen: list[Line] = []
    while left and len(chosen) < wanted:
        pick = left[0]
        if len(chosen) + 1 < wanted:
            sets = [set(c.machines) for c in left]
            pick = next((c for c, s in zip(left, sets) if any(s.isdisjoint(o) for o in sets)), pick)
        chosen.append(pick)
        left = [c for c in left if set(c.machines).isdisjoint(pick.machines)]
    return chosen


def _device_ms(line: Line, by_id: dict[str, Machine], info: ModelInfo) -> float:
    """Time all devices together spend reading weights for one token."""
    share = info.experts_used / info.experts if info.experts else 0
    total, start = 0.0, 0
    for p in line.placements:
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
