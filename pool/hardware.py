"""What this machine has: GPUs, memory, cable or Wi-Fi, power."""
import asyncio
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import psutil

from pool import engine
from pool.planner import Device, Machine

# Memory bandwidth in GB/s from the makers' specifications: (desktop, laptop).
_GEFORCE = {
    "5090": (1792, 896), "5080": (960, 896), "5070 ti": (896, 672), "5070": (672, 384), "5060 ti": (448, 448),
    "5060": (448, 384), "5050": (320, 384), "4090": (1008, 576), "4080 super": (736, 432), "4080": (717, 432),
    "4070 ti super": (672, 672), "4070 ti": (504, 504), "4070 super": (504, 504), "4070": (504, 256),
    "4060 ti": (288, 288), "4060": (272, 256), "4050": (192, 192), "3090 ti": (1008, 1008), "3090": (936, 936),
    "3080 ti": (912, 512), "3080": (760, 448), "3070 ti": (608, 448), "3070": (448, 384), "3060 ti": (448, 448),
    "3060": (360, 336), "3050 ti": (224, 192), "3050": (224, 192), "2080 ti": (616, 384), "2080 super": (496, 352),
    "2080": (448, 384), "2070 super": (448, 352), "2070": (448, 352), "2060 super": (448, 352), "2060": (336, 336),
    "1660 ti": (288, 288), "1660 super": (336, 336), "1660": (192, 192), "1650 super": (192, 160),
    "1650 ti": (192, 192), "1650": (128, 128), "1630": (96, 96),
}
_APPLE = {
    "1": (68, 200, 400, 800), "2": (100, 200, 400, 800), "3": (100, 150, 400, 819),
    "4": (120, 273, 546, 1092), "5": (153, 307, 614, 1228),
}
_OTHERS = {
    "a770": 560, "a750": 512, "a580": 512, "a380": 186, "b580": 456, "b570": 380,
    "rx 9070 xt": 645, "rx 9070 gre": 432, "rx 9070": 645, "rx 9060 xt": 322, "rx 9060": 288,
    "rx 7900 xtx": 960, "rx 7900 xt": 800, "rx 7900 gre": 576, "rx 7800 xt": 624, "rx 7700 xt": 432,
    "rx 7600": 288, "rx 6950 xt": 576, "rx 6900 xt": 512, "rx 6800": 512, "rx 6750 xt": 432,
    "rx 6700 xt": 384, "rx 6650 xt": 280, "rx 6600 xt": 256, "rx 6600": 224, "rx 6500 xt": 144,
    "8060s": 256, "890m": 120, "780m": 90, "680m": 90, "iris": 70, "uhd": 50,
    "arc(tm) graphics": 90, "arc graphics": 90, "radeon graphics": 60, "radeon(tm) graphics": 60,
}
_KINDS = {"cuda": "cuda", "mtl": "metal", "metal": "metal", "vulkan": "vulkan"}
_SOFTWARE = ("llvmpipe", "swiftshader", "softpipe", "microsoft basic render")
_SEPARATE_AMD = re.compile(r"\brx\b|\bpro w?\d|\bvega (56|64|frontier)|radeon vii|instinct|\br[579] \d|\bhd \d{4}\b")
_SEPARATE_INTEL = re.compile(r"\barc (pro )?[ab]\d{2,3}m?\b|flex|\bmax \d")
_DEFAULT = {"cuda": 300, "metal": 100, "vulkan": 100, "cpu": 50}


def bandwidth_of(description: str, kind: str = "vulkan") -> float:
    """GB/s of a device's memory, going by its name."""
    text = description.lower()
    if found := re.search(r"[rg]tx\s*(\d{4}(?:\s*ti)?(?:\s*super)?)\b", text):
        model = " ".join(re.findall(r"\d{4}|ti|super", found[1]))
        if model in _GEFORCE:
            return _GEFORCE[model]["laptop" in text]
    if found := re.search(r"apple m([1-5])( pro| max| ultra)?\b", text):
        return _APPLE[found[1]][[None, " pro", " max", " ultra"].index(found[2])]
    for name in sorted(_OTHERS, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text):
            return _OTHERS[name]
    return _DEFAULT[kind]


def is_integrated(about: str, kind: str) -> bool:
    """Whether a GPU uses the computer's own memory. In doubt it does, which is the careful answer."""
    text = re.sub(r"\((r|tm)\)", "", about.lower())
    if kind == "cuda" or "geforce" in text or "nvidia" in text:
        return False
    if kind == "metal":
        return True
    return not (_SEPARATE_INTEL if "intel" in text else _SEPARATE_AMD).search(text)


def devices_from(listed: list[tuple[str, str, int, int]]) -> list[tuple[Device, str]]:
    """The GPUs worth using, each with its description, from llama.cpp's list.

    Software renderers are ignored, a card offered by two backends is kept once, and a built-in
    GPU is left out when there is a real card.
    """
    seen: dict[str, dict[str, list[tuple[Device, str]]]] = {}
    for name, about, total, free in listed:
        kind = _KINDS.get(name.rstrip("0123456789").lower())
        if kind and not any(word in about.lower() for word in _SOFTWARE):
            card = re.sub(r"\([^)]*\)|nvidia|\s", "", about.lower())
            entry = (Device(name, kind, total, free, bandwidth_of(about, kind)), about)
            seen.setdefault(card, {}).setdefault(kind, []).append(entry)
    found = []
    for backends in seen.values():
        kept: list[tuple[Device, str]] = []
        for kind in ("cuda", "metal", "vulkan"):
            kept += backends.get(kind, [])[len(kept):]
        found += kept
    found.sort(key=lambda e: [n for n, *_ in listed].index(e[0].name))
    cards = [e for e in found if not is_integrated(e[1], e[0].kind) or e[0].kind == "metal"]
    return cards or found


def _gigabytes(size: int) -> int:
    """Memory as it is sold: a card that reports a little under 12 GiB is a 12 GB card."""
    return math.ceil(size / (1 << 30) - 0.05)


def _short(about: str) -> str:
    about = re.sub(r"\([^)]*\)|NVIDIA |GeForce |AMD (?=Radeon RX)| GPU$", "", about)
    return " ".join(about.split())


@dataclass
class Hardware:
    """One computer, as the pool sees it. Sizes are bytes, bandwidth GB/s."""

    os: str
    cpu: str
    ram_total: int
    ram_free: int
    ram_bandwidth: float
    shared: bool
    devices: list[Device]
    link: str
    mbps: float
    plugged: bool | None
    disk_free: int
    names: list[str] = field(default_factory=list)  # the GPUs' descriptions, in the order of devices

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Hardware":
        return cls(**{**data, "devices": [Device(**d) for d in data["devices"]]})

    def summary(self) -> str:
        """Like "RTX 3060, 12 GB"."""
        if not self.names:
            return f"CPU only, {_gigabytes(self.ram_total)} GB"
        names = [_short(n) for n in self.names]
        if len(set(names)) == 1:
            what = names[0] if len(names) == 1 else f"{len(names)}x {names[0]}"
        else:
            what = " + ".join(names)
        if self.shared:
            return f"{what}, {_gigabytes(self.ram_total)} GB shared"
        return f"{what}, {sum(_gigabytes(d.total) for d in self.devices)} GB"

    def to_machine(self, id: str, name: str, rtt_ms: float) -> Machine:
        return Machine(
            id, name, tuple(self.devices), self.ram_free, self.ram_bandwidth,
            link=self.link, rtt_ms=rtt_ms, mbps=self.mbps, shared=self.shared,
        )


def load_override(path: Path) -> Hardware:
    """Hardware read from a JSON file instead of looked up."""
    return Hardware.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _run(*argv: str, timeout: float = 10) -> str | None:
    """A program's output, or None if it is missing or fails."""
    try:
        done = subprocess.run(
            argv, capture_output=True, text=True, errors="replace", timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def parse_nvidia_smi(text: str) -> list[tuple[str, int, int | None, float]]:
    """(name, total bytes, free bytes, driver) per card, from _NVIDIA_QUERY."""
    cards = []
    for line in text.splitlines():
        found = re.match(r"(.+?), (\d+), (\d+|\[[^\]]*\]), (\d+\.\d+)", line.strip())
        if found:
            name, total, free, driver = found.groups()
            cards.append((name, int(total) << 20, int(free) << 20 if free.isdigit() else None, float(driver)))
    return cards


_NVIDIA_QUERY = ("--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits")


def _nvidia_cards() -> list[tuple[str, int, int | None, float]]:
    return parse_nvidia_smi(_run("nvidia-smi", *_NVIDIA_QUERY) or "")


def nvidia_driver() -> float | None:
    """The NVIDIA driver's version, or None without a working one."""
    cards = _nvidia_cards()
    return cards[0][3] if cards else None


def linux_link(interface: str, sys_net: Path = Path("/sys/class/net")) -> tuple[str, int | None]:
    """("wired" or "wifi", Mbit/s if the system says)."""
    folder = sys_net / interface
    link = "wifi" if (folder / "wireless").exists() or (folder / "phy80211").exists() else "wired"
    try:
        speed = int((folder / "speed").read_text())
    except (OSError, ValueError):
        speed = 0
    return link, speed if speed > 0 else None


def parse_networksetup(text: str) -> set[str]:
    """The Wi-Fi devices in `networksetup -listallhardwareports`."""
    return set(re.findall(r"Hardware Port: (?:Wi-Fi|AirPort)\s*\nDevice: (\S+)", text))


def parse_net_adapters(text: str) -> set[str]:
    """The Wi-Fi adapters, from lines of "name|PhysicalMediaType"."""
    rows = (line.split("|", 1) for line in text.splitlines() if "|" in line)
    return {name for name, media in rows if "802.11" in media or "wireless" in media.lower()}


def _interface(local_ip: str) -> str | None:
    for name, addresses in psutil.net_if_addrs().items():
        if any(a.address.split("%")[0] == local_ip for a in addresses):
            return name
    return None


def link_type(local_ip: str) -> tuple[str, float]:
    """("wired" or "wifi", Mbit/s) of the connection that has this address. Unknown ones count as wired."""
    interface = _interface(local_ip)
    if interface is None:
        return "wired", 1000
    link, speed, system = "wired", None, platform.system()
    if system == "Linux":
        link, speed = linux_link(interface)
    elif system == "Darwin":
        wifi = parse_networksetup(_run("networksetup", "-listallhardwareports") or "")
        link = "wifi" if interface in wifi else "wired"
    elif system == "Windows":
        command = 'Get-NetAdapter | ForEach-Object { "$($_.Name)|$($_.PhysicalMediaType)" }'
        wifi = parse_net_adapters(_run("powershell", "-NoProfile", "-Command", command, timeout=30) or "")
        link = "wifi" if interface in wifi else "wired"
    if not speed:
        stats = psutil.net_if_stats().get(interface)
        speed = stats.speed if stats else 0
    usual = 400 if link == "wifi" else 1000
    return link, speed if speed > 0 else usual


def _cpu_name() -> str:
    system = platform.system()
    if system == "Linux":
        try:
            found = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text(errors="replace"))
        except OSError:
            found = None
        if found:
            return found[1].strip()
    if system == "Darwin":
        if name := (_run("sysctl", "-n", "machdep.cpu.brand_string") or "").strip():
            return name
    return platform.processor() or platform.machine()


def local_address() -> str:
    """The address of the connection this computer uses to reach others. Nothing is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def _plugged() -> bool | None:
    """Whether a laptop is on mains power; None for a computer without a battery."""
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    return None if battery is None else battery.power_plugged


def _for_the_pool(ram_free: int, ram_total: int) -> int:
    """System memory the pool may count on. The rest stays for the person's own programs."""
    return max(0, ram_free - min(3_000_000_000, ram_total // 10))


def _look(bin_dir: Path, gpus: list[tuple[Device, str]], local_ip: str | None) -> Hardware:
    memory = psutil.virtual_memory()
    devices = [device for device, _ in gpus] or [Device("CPU", "cpu", memory.total, memory.available, _DEFAULT["cpu"])]
    shared = all(is_integrated(about, device.kind) for device, about in gpus)
    if shared:
        most = _for_the_pool(memory.available, memory.total)
        devices = [replace(d, free=min(d.free, most)) for d in devices]
    apple = next((d.bandwidth for d in devices if d.kind == "metal"), None)
    link, mbps = link_type(local_ip or local_address())
    system = platform.system()
    return Hardware(
        {"Darwin": "macOS"}.get(system, system), _cpu_name(), memory.total, memory.available,
        apple or _DEFAULT["cpu"], shared, devices, link, mbps, _plugged(),
        shutil.disk_usage(bin_dir).free, [about for _, about in gpus],
    )


async def detect(bin_dir: Path, local_ip: str | None = None) -> Hardware:
    """Looks at this computer. `local_ip` is the address it reaches the pool from, if known."""
    gpus = devices_from(await engine.list_devices(bin_dir))
    return await asyncio.to_thread(_look, Path(bin_dir), gpus, local_ip)


def quick_status(hw: Hardware) -> dict:
    """Free memory and power now, cheaply enough to ask every couple of seconds."""
    ram = psutil.virtual_memory().available
    most = _for_the_pool(ram, hw.ram_total)
    free = {d.name: min(most, d.total) if hw.shared else d.free for d in hw.devices}
    cuda = [d for d in hw.devices if d.kind == "cuda"]
    if cuda:
        cards = _nvidia_cards()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        order = [int(v) for v in visible.split(",") if v.strip().isdigit()] or range(len(cards))
        for device in cuda:
            index = int(device.name.removeprefix("CUDA"))
            if index < len(order) and order[index] < len(cards) and cards[order[index]][2] is not None:
                free[device.name] = cards[order[index]][2]
    return {"free": free, "ram_free": ram, "plugged": _plugged()}
