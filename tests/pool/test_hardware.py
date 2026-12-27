import pytest

from pool import engine, hardware
from pool.planner import Device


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
