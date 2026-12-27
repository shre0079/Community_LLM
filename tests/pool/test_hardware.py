import pytest

from pool import hardware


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
