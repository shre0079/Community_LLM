import json
import platform
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from pool import engine, hardware
from pool.hardware import Hardware
from pool.planner import Device, Machine

GB = 10**9


@pytest.mark.parametrize(
    "description, speed",
    [
        ("NVIDIA GeForce RTX 5090", 1792),
        ("NVIDIA GeForce RTX 4090 Laptop GPU", 576),
        ("NVIDIA GeForce RTX 4070 Ti SUPER", 672),
        ("NVIDIA GeForce RTX 3060", 360),
        ("NVIDIA GeForce RTX 3060 Ti", 448),
        ("NVIDIA GeForce RTX 2060 SUPER", 448),
        ("NVIDIA GeForce GTX 1650", 128),
        ("Apple M1", 68),
        ("Apple M3 Pro", 150),
        ("Apple M4 Max", 546),
        ("Apple M2 Ultra", 800),
        ("Apple M5", 153),
        ("Intel(R) Arc(TM) B580 Graphics (BMG G21)", 456),
        ("Intel(R) Arc(TM) Graphics (MTL)", 90),
        ("Intel(R) Iris(R) Xe Graphics (ADL GT2)", 70),
        ("AMD Radeon RX 7900 XTX (RADV NAVI31)", 960),
        ("AMD Radeon RX 9070 XT", 645),
        ("AMD Radeon RX 6600", 224),
        ("AMD Radeon Graphics (RADV RENOIR)", 60),
        ("AMD Radeon 780M", 90),
    ],
)
def test_bandwidth_of_common_gpus(description, speed):
    assert hardware.bandwidth_of(description) == speed


@pytest.mark.parametrize("kind", ["cuda", "metal", "vulkan", "cpu"])
def test_unknown_devices_get_a_cautious_default_by_kind(kind):
    assert 30 <= hardware.bandwidth_of("Mystery Accelerator 9000", kind) <= 300


GiB = 1 << 30


def listed(text: str):
    return [d for d, _ in hardware.devices_from(engine.parse_devices("Available devices:\n" + text))]


def test_devices_from_cuda():
    found = listed("""  CUDA0: NVIDIA GeForce RTX 5090 (32109 MiB, 31588 MiB free)
  CUDA1: NVIDIA GeForce RTX 3060 (12288 MiB, 12000 MiB free)
""")
    assert found == [
        Device("CUDA0", "cuda", 32109 << 20, 31588 << 20, 1792),
        Device("CUDA1", "cuda", 12288 << 20, 12000 << 20, 360),
    ]


def test_devices_from_metal():
    assert listed("  MTL0: Apple M3 Pro (27648 MiB, 27647 MiB free)\n") == [
        Device("MTL0", "metal", 27648 << 20, 27647 << 20, 150)
    ]


def test_software_devices_are_ignored():
    assert listed("  Vulkan0: llvmpipe (LLVM 19.1.1, 256 bits) (16000 MiB, 15000 MiB free)\n") == []


def test_a_built_in_gpu_alone_is_used():
    found = listed("  Vulkan0: Intel(R) Iris(R) Xe Graphics (ADL GT2) (15919 MiB, 14000 MiB free)\n")
    assert [d.name for d in found] == ["Vulkan0"]
    assert hardware.is_integrated("Intel(R) Iris(R) Xe Graphics (ADL GT2)", "vulkan")


def test_a_built_in_gpu_is_left_out_beside_a_real_card():
    found = listed("""  Vulkan0: AMD Radeon Graphics (RADV RENOIR) (15000 MiB, 14000 MiB free)
  Vulkan1: AMD Radeon RX 6700 XT (RADV NAVI22) (12272 MiB, 12000 MiB free)
  Vulkan2: AMD Radeon RX 6700 XT (RADV NAVI22) (12272 MiB, 12000 MiB free)
""")
    assert [d.name for d in found] == ["Vulkan1", "Vulkan2"]


def test_a_card_seen_twice_is_kept_once():
    found = listed("""  Vulkan0: NVIDIA GeForce RTX 3090 (24576 MiB, 20000 MiB free)
  CUDA0: NVIDIA GeForce RTX 3090 (24564 MiB, 23000 MiB free)
  Vulkan1: Intel(R) Arc(TM) A770 Graphics (DG2) (16288 MiB, 16000 MiB free)
""")
    assert [d.name for d in found] == ["CUDA0", "Vulkan1"]


def computer(*gpus: tuple[str, str, int], shared: bool = False, ram: int = 32 * GiB - (500 << 20)) -> hardware.Hardware:
    """gpus: (description, kind, MiB of memory)."""
    devices = [Device(f"{'MTL' if kind == 'metal' else kind.upper()}{i}", kind, mib << 20, mib << 20, 100) for i, (_, kind, mib) in enumerate(gpus)]
    return hardware.Hardware("Linux", "test cpu", ram, ram // 2, 50, shared, devices or [Device("CPU", "cpu", ram, ram // 2, 50)],
                             "wired", 1000, None, 10**11, [about for about, _, _ in gpus])


@pytest.mark.parametrize(
    "machine, words",
    [
        (computer(("NVIDIA GeForce RTX 3060", "cuda", 12288)), "RTX 3060, 12 GB"),
        (computer(("NVIDIA GeForce RTX 4090 Laptop GPU", "cuda", 16376)), "RTX 4090 Laptop, 16 GB"),
        (computer(*[("NVIDIA GeForce RTX 3090", "cuda", 24564)] * 2), "2x RTX 3090, 48 GB"),
        (computer(("NVIDIA GeForce RTX 3090", "cuda", 24564), ("NVIDIA GeForce RTX 3060", "cuda", 12288)),
         "RTX 3090 + RTX 3060, 36 GB"),
        (computer(("Apple M3 Pro", "metal", 27648), shared=True, ram=36 * GiB), "Apple M3 Pro, 36 GB shared"),
        (computer(("Intel(R) Iris(R) Xe Graphics (ADL GT2)", "vulkan", 16000), shared=True), "Intel Iris Xe Graphics, 32 GB shared"),
        (computer(shared=True), "CPU only, 32 GB"),
    ],
)
def test_summary(machine, words):
    assert machine.summary() == words


def test_hardware_survives_being_written_down(tmp_path):
    machine = computer(("Apple M3 Pro", "metal", 27648), shared=True)
    assert hardware.Hardware.from_dict(json.loads(json.dumps(machine.to_dict()))) == machine
    (tmp_path / "hw.json").write_text(json.dumps(machine.to_dict()))
    assert hardware.load_override(tmp_path / "hw.json") == machine


def test_an_override_without_gpu_names_still_loads(tmp_path):
    data = computer(shared=True).to_dict()
    del data["names"]
    (tmp_path / "hw.json").write_text(json.dumps(data))
    assert hardware.load_override(tmp_path / "hw.json").summary() == "CPU only, 32 GB"


def test_to_machine():
    hw = computer(("NVIDIA GeForce RTX 3060", "cuda", 12288))
    machine = hw.to_machine("abc", "Asha's laptop", 0.7)
    assert machine == Machine("abc", "Asha's laptop", tuple(hw.devices), hw.ram_free, 50, "wired", 0.7, 1000, True, False)


def test_parse_nvidia_smi():
    text = "NVIDIA GeForce RTX 5090, 32607, 31000, 580.95.05\nNVIDIA GeForce RTX 3060, 12288, [N/A], 580.95.05\n"
    assert hardware.parse_nvidia_smi(text) == [
        ("NVIDIA GeForce RTX 5090", 32607 << 20, 31000 << 20, 580.95),
        ("NVIDIA GeForce RTX 3060", 12288 << 20, None, 580.95),
    ]


@pytest.mark.parametrize("text", ["", "NVIDIA-SMI has failed because it couldn't talk to the NVIDIA driver.\n"])
def test_parse_nvidia_smi_without_a_working_driver(text):
    assert hardware.parse_nvidia_smi(text) == []


def fake_program(monkeypatch, outputs: dict[str, str | None]):
    """Makes hardware._run answer from a table keyed by program name."""
    asked = []

    def run(*argv, timeout=10):
        asked.append(argv)
        return outputs.get(Path(argv[0]).name)

    monkeypatch.setattr(hardware, "_run", run)
    return asked


@pytest.mark.parametrize(
    "output, version",
    [("NVIDIA GeForce RTX 3060, 12288, 100, 591.44\n", 591.44), (None, None), ("garbage", None)],
)
def test_nvidia_driver(monkeypatch, output, version):
    fake_program(monkeypatch, {"nvidia-smi": output})
    assert hardware.nvidia_driver() == version


def test_running_a_missing_program_gives_nothing():
    assert hardware._run("no-such-program-anywhere") is None


def sys_net(tmp_path, **interfaces: dict[str, str]) -> Path:
    """A pretend /sys/class/net; each interface is a dict of file or folder names."""
    for iface, files in interfaces.items():
        (tmp_path / iface).mkdir()
        for name, text in files.items():
            (tmp_path / iface / name).mkdir() if text is None else (tmp_path / iface / name).write_text(text)
    return tmp_path


def test_linux_link(tmp_path):
    net = sys_net(tmp_path, eth0={"speed": "2500\n"}, wlan0={"wireless": None}, wlp2s0={"phy80211": None},
                  tun0={"speed": "-1\n"}, br0={})
    assert hardware.linux_link("eth0", net) == ("wired", 2500)
    assert hardware.linux_link("wlan0", net) == ("wifi", None)
    assert hardware.linux_link("wlp2s0", net) == ("wifi", None)
    assert hardware.linux_link("tun0", net) == ("wired", None)
    assert hardware.linux_link("br0", net) == ("wired", None)


PORTS = """
Hardware Port: Ethernet Adapter (en4)
Device: en4
Ethernet Address: 00:11:22:33:44:55

Hardware Port: Wi-Fi
Device: en0
Ethernet Address: aa:bb:cc:dd:ee:ff

Hardware Port: Thunderbolt Bridge
Device: bridge0
"""


def test_parse_networksetup():
    assert hardware.parse_networksetup(PORTS) == {"en0"}


ADAPTERS = "Ethernet|802.3\r\nWi-Fi|Native 802.11\r\nWLAN 2|Wireless LAN\r\nvEthernet (WSL)|Unspecified\r\n"


def test_parse_net_adapters():
    assert hardware.parse_net_adapters(ADAPTERS) == {"Wi-Fi", "WLAN 2"}


def address(ip: str):
    return SimpleNamespace(address=ip)


@pytest.fixture
def interfaces(monkeypatch):
    monkeypatch.setattr(psutil, "net_if_addrs", lambda: {
        "en0": [address("192.168.1.20"), address("fe80::1%en0")], "en4": [address("10.0.0.5")], "Wi-Fi": [address("10.0.0.9")],
    })
    monkeypatch.setattr(psutil, "net_if_stats", lambda: {
        "en0": SimpleNamespace(speed=0), "en4": SimpleNamespace(speed=10000), "Wi-Fi": SimpleNamespace(speed=866),
    })


@pytest.mark.parametrize(
    "system, output, ip, link",
    [
        ("Darwin", PORTS, "192.168.1.20", ("wifi", 400)),
        ("Darwin", PORTS, "fe80::1", ("wifi", 400)),
        ("Darwin", PORTS, "10.0.0.5", ("wired", 10000)),
        ("Windows", ADAPTERS, "10.0.0.9", ("wifi", 866)),
        ("Windows", ADAPTERS, "10.0.0.5", ("wired", 10000)),
        ("Darwin", None, "10.0.0.5", ("wired", 10000)),
        ("Darwin", PORTS, "203.0.113.1", ("wired", 1000)),
    ],
)
def test_link_type(monkeypatch, interfaces, system, output, ip, link):
    monkeypatch.setattr(platform, "system", lambda: system)
    fake_program(monkeypatch, {"networksetup": output, "powershell": output})
    assert hardware.link_type(ip) == link


@pytest.mark.skipif(platform.system() != "Linux", reason="Linux only")
def test_link_type_of_this_computer():
    assert hardware.link_type("127.0.0.1") == ("wired", 1000)


def fake_engine(monkeypatch, text: str):
    async def list_devices(bin_dir):
        return engine.parse_devices(text)

    monkeypatch.setattr(engine, "list_devices", list_devices)


async def test_detect_on_this_computer(engine_dir):
    hw = await hardware.detect(engine_dir)
    assert [(d.name, d.kind) for d in hw.devices] == [("CPU", "cpu")] and hw.names == [] and hw.shared
    assert 0 < hw.devices[0].free <= hw.devices[0].total == hw.ram_total
    assert hw.ram_free <= hw.ram_total and hw.disk_free > 0 and hw.cpu
    assert hw.os == {"Darwin": "macOS"}.get(platform.system(), platform.system())
    assert hw.link in ("wired", "wifi") and hw.mbps > 0
    assert hw.summary().startswith("CPU only, ")


async def test_detect_with_a_graphics_card(monkeypatch, tmp_path):
    fake_engine(monkeypatch, "  CUDA0: NVIDIA GeForce RTX 3060 (12288 MiB, 11000 MiB free)\n")
    hw = await hardware.detect(tmp_path, "127.0.0.1")
    assert hw.devices == [Device("CUDA0", "cuda", 12288 << 20, 11000 << 20, 360)]
    assert not hw.shared and hw.summary() == "RTX 3060, 12 GB" and hw.ram_bandwidth == 50


async def test_detect_on_a_mac(monkeypatch, tmp_path):
    fake_engine(monkeypatch, "  MTL0: Apple M3 Pro (27648 MiB, 27647 MiB free)\n")
    hw = await hardware.detect(tmp_path, "127.0.0.1")
    assert hw.shared and hw.ram_bandwidth == 150


def test_quick_status_reads_nvidia_cards_from_nvidia_smi(monkeypatch):
    hw = computer(("NVIDIA GeForce RTX 3090", "cuda", 24564), ("NVIDIA GeForce RTX 3060", "cuda", 12288))
    fake_program(monkeypatch, {"nvidia-smi": "A, 24564, 1000, 580.1\nB, 12288, 2000, 580.1\n"})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert hardware.quick_status(hw)["free"] == {"CUDA0": 1000 << 20, "CUDA1": 2000 << 20}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    assert hardware.quick_status(hw)["free"] == {"CUDA0": 2000 << 20, "CUDA1": 1000 << 20}


def test_quick_status_keeps_what_was_known_if_nvidia_smi_fails(monkeypatch):
    hw = computer(("NVIDIA GeForce RTX 3090", "cuda", 24564))
    fake_program(monkeypatch, {})
    assert hardware.quick_status(hw)["free"] == {"CUDA0": hw.devices[0].free}


def test_quick_status_of_shared_memory_follows_free_memory(monkeypatch):
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=8 * GiB))
    monkeypatch.setattr(psutil, "sensors_battery", lambda: SimpleNamespace(power_plugged=False), raising=False)
    status = hardware.quick_status(computer(("Apple M3 Pro", "metal", 27648), shared=True))
    assert status == {"free": {"MTL0": 8 * GiB - 3 * GB}, "ram_free": 8 * GiB, "plugged": False}


@pytest.mark.parametrize("name, built_in", [
    ("AMD Radeon(TM) 780M", True), ("Radeon(TM) 890M Graphics", True), ("AMD Radeon(TM) 8060S Graphics", True),
    ("AMD Radeon(TM) Graphics", True), ("AMD Radeon Graphics (RADV RENOIR)", True), ("Intel(R) Arc(TM) 140V GPU (16GB)", True),
    ("Intel(R) Arc(TM) Graphics", True), ("Intel(R) Graphics", True), ("Intel(R) UHD Graphics 770", True),
    ("AMD Radeon RX 7600", False), ("AMD Radeon RX 9070 XT (RADV GFX1201)", False), ("AMD Radeon Pro W7900", False),
    ("Intel(R) Arc(TM) A770 Graphics (DG2)", False), ("Intel(R) Arc(TM) B580 Graphics", False),
    ("Intel(R) Arc(TM) Pro B50 Graphics", False), ("NVIDIA GeForce RTX 4060 Laptop GPU", False),
    ("Some GPU nobody has heard of", True),
])
def test_built_in_graphics_are_told_from_cards(name, built_in):
    assert hardware.is_integrated(name, "vulkan") is built_in


def test_shared_memory_leaves_room_for_the_persons_own_programs(monkeypatch):
    monkeypatch.setattr(hardware.psutil, "virtual_memory", lambda: SimpleNamespace(available=20 * GB, total=24 * GB))
    mac = Hardware("macOS", "M4", 24 * GB, 20 * GB, 120, True, [Device("MTL0", "metal", 18 * GB, 18 * GB, 120)], "wired", 1000, True, 0)
    assert hardware.quick_status(mac)["free"]["MTL0"] == 20 * GB - 2.4 * GB
    card = Hardware("Linux", "x", 24 * GB, 20 * GB, 80, False, [Device("Vulkan0", "vulkan", 8 * GB, 7 * GB, 200)], "wired", 1000, True, 0)
    assert hardware.quick_status(card)["free"]["Vulkan0"] == 7 * GB
