import pytest

from pool import engine


@pytest.mark.parametrize(
    "system, machine, driver, gpu, key",
    [
        ("Darwin", "arm64", None, True, "macos-arm64"),
        ("Linux", "x86_64", 580.95, True, "linux-cuda-13.5"),
        ("Windows", "AMD64", 591.0, True, "windows-cuda-13.5"),
        ("Linux", "x86_64", 550.1, True, "linux-cuda-12.8"),
        ("Linux", "x86_64", 525.0, True, "linux-cuda-12.8"),
        ("Windows", "AMD64", 527.0, True, "windows-cuda-12.4"),
        ("Windows", "AMD64", 526.0, True, "windows-vulkan"),
        ("Linux", "x86_64", 470.0, True, "linux-vulkan"),
        ("Linux", "x86_64", None, True, "linux-vulkan"),
        ("Linux", "x86_64", None, False, "linux-cpu"),
        ("Windows", "AMD64", None, False, "windows-cpu"),
    ],
)
def test_pick_build(system, machine, driver, gpu, key):
    assert engine.pick_build(system, machine, driver, gpu).key == key


@pytest.mark.parametrize("system, machine", [("Darwin", "x86_64"), ("Linux", "aarch64"), ("FreeBSD", "amd64")])
def test_pick_build_refuses_unknown_computers(system, machine):
    with pytest.raises(ValueError, match="no engine"):
        engine.pick_build(system, machine, None, False)


def test_every_archive_is_pinned():
    builds = [
        engine.pick_build(*args)
        for args in [("Darwin", "arm64", None, True)]
        + [(s, "x86_64", d, g) for s in ("Linux", "Windows") for d, g in ((590, True), (550, True), (None, True), (None, False))]
    ]
    archives = [a for b in builds for a in b.archives]
    assert len({name for name, _ in archives}) == 13
    assert all(len(digest) == 64 and int(digest, 16) for _, digest in archives)
    for b in builds:
        assert len(b.archives) == (2 if "cuda" in b.key else 1)
