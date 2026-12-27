"""Decides which machines hold which layers."""
from dataclasses import dataclass

from pool.gguf import ModelInfo

# Calibrated against published llama.cpp speeds, see the tests.
EFFICIENCY = 0.6  # share of a device's memory bandwidth that a reply really gets
BASE_MS = 2.5  # fixed work per token
HOP_MS = 2.0  # software cost of each extra machine, on top of its network round trip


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
