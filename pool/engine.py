"""Fetches the pinned llama.cpp build and runs it."""
from dataclasses import dataclass

TAG = "b13729"
BASE_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/"

_ARCHIVES: dict[str, tuple[tuple[str, str], ...]] = {
    "macos-arm64": (
        ("llama-b13729-bin-macos-arm64.tar.gz",
         "3b8458cfc42f940fd9d13c442674900f20f5c143701e153ab706698689225bbf"),
    ),
    "linux-cpu": (
        ("llama-b13729-bin-ubuntu-x64.tar.gz",
         "13beb4f4e63e957da0488131eaf19358097f2870ecb690e42eac845575c65d9e"),
    ),
    "linux-vulkan": (
        ("llama-b13729-bin-ubuntu-vulkan-x64.tar.gz",
         "5d42555c3cb8ca9094cde56b158dd30bad2e4f192a163d0b479c6bb621465817"),
    ),
    "linux-cuda-12.8": (
        ("llama-b13729-bin-ubuntu-cuda-12.8-x64.tar.gz",
         "9051915e45dde7258272131c896548670a91446954d74317fa64336bec9398f5"),
        ("cudart-llama-b13729-bin-ubuntu-cuda-12.8-x64.tar.gz",
         "59f4ef4c65378beeb4264d16f1bbadff3fd0d22da1a475bf94ea3128a044acf2"),
    ),
    "linux-cuda-13.5": (
        ("llama-b13729-bin-ubuntu-cuda-13.5-x64.tar.gz",
         "f7bc23f6a0ad0b199dfad6083aea86a133dd2c929181fbf45220bf454abb9c74"),
        ("cudart-llama-b13729-bin-ubuntu-cuda-13.5-x64.tar.gz",
         "2851a6ad3a4574edd3572cd13889e1f089e0c558112c49f029b7c12aa782553c"),
    ),
    "windows-cpu": (
        ("llama-b13729-bin-win-cpu-x64.zip",
         "3b6294cce190079e62d8d331557991d0ce88108451f1d34b4b187679eb6e1f4a"),
    ),
    "windows-vulkan": (
        ("llama-b13729-bin-win-vulkan-x64.zip",
         "7d44fb73f38344cdcf69d92e1617586d34074e32ac7ec53c9c27d924f772edb2"),
    ),
    "windows-cuda-12.4": (
        ("llama-b13729-bin-win-cuda-12.4-x64.zip",
         "26377c007dbbbff7406965080f86945ebed141435567a11467a517468c1f29f3"),
        ("cudart-llama-bin-win-cuda-12.4-x64.zip",
         "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"),
    ),
    "windows-cuda-13.5": (
        ("llama-b13729-bin-win-cuda-13.5-x64.zip",
         "bcad9b1d3b06ce9bdd490c50f86adc8472035a480cb2d4d342e025524c2276ca"),
        ("cudart-llama-bin-win-cuda-13.5-x64.zip",
         "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba"),
    ),
}


@dataclass(frozen=True)
class Build:
    """One official engine build: its archives and their SHA-256."""

    key: str
    archives: tuple[tuple[str, str], ...]


def _build(key: str) -> Build:
    return Build(key, _ARCHIVES[key])


def pick_build(system: str, machine: str, nvidia_driver: float | None, has_gpu: bool) -> Build:
    """The build that suits a computer, from platform.system(), platform.machine() and its GPU."""
    system, machine = system.lower(), machine.lower()
    if system == "darwin" and machine == "arm64":
        return _build("macos-arm64")
    if system not in ("linux", "windows") or machine not in ("x86_64", "amd64"):
        raise ValueError(f"There is no engine for this computer ({system} {machine}).")
    driver = nvidia_driver or 0
    if driver >= 580:
        return _build(f"{system}-cuda-13.5")
    if driver >= (527 if system == "windows" else 525):
        return _build(f"{system}-cuda-{'12.4' if system == 'windows' else '12.8'}")
    return _build(f"{system}-{'vulkan' if has_gpu else 'cpu'}")
