import asyncio
import hashlib
import io
import os
import platform
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import aiohttp
import psutil
import pytest
from aiohttp import web

from pool import engine

ROOT = Path(__file__).parents[2]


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


def tar_archive(*entries) -> bytes:
    """entries: (name, content) for a file, (name, ("link", target)) for a symlink."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, content in entries:
            info = tarfile.TarInfo(name)
            if isinstance(content, tuple):
                info.type, info.linkname = {"link": tarfile.SYMTYPE, "hard": tarfile.LNKTYPE, "fifo": tarfile.FIFOTYPE}[content[0]], content[1]
                tar.addfile(info)
            else:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    return out.getvalue()


def zip_archive(*entries) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, content in entries:
            z.writestr(name, content)
    return out.getvalue()


SUFFIX = ".exe" if os.name == "nt" else ""
PROGRAMS = [(f"llama-b13729/llama-server{SUFFIX}", b"server"), (f"llama-b13729/ggml-rpc-server{SUFFIX}", b"rpc")]


class Releases:
    """A pretend download site."""

    def __init__(self):
        self.files, self.asked, self.cut = {}, [], set()

    def build(self, *archives: tuple[str, bytes], digest: str | None = None) -> engine.Build:
        self.files.update(archives)
        return engine.Build("test", tuple((n, digest or hashlib.sha256(b).hexdigest()) for n, b in archives))

    async def serve(self, request):
        name = request.match_info["name"]
        self.asked.append(name)
        body = self.files[name]
        if name not in self.cut:
            return web.Response(body=body)
        response = web.StreamResponse()
        response.content_length = len(body)
        await response.prepare(request)
        await response.write(body[: len(body) // 2])
        request.transport.close()
        return response


@pytest.fixture
async def releases(monkeypatch):
    site = Releases()
    app = web.Application()
    app.router.add_get("/{name}", site.serve)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    monkeypatch.setattr(engine, "BASE_URL", f"http://127.0.0.1:{runner.addresses[0][1]}/")
    monkeypatch.delenv("POOL_ENGINE_DIR", raising=False)
    async with aiohttp.ClientSession() as session:
        site.session = session
        yield site
    await runner.cleanup()


def leftovers(root):
    return sorted(p.name for p in root.iterdir()) if root.exists() else []


async def test_install_unpacks_programs_and_library_links(releases, tmp_path):
    build = releases.build(
        ("a.tar.gz", tar_archive(*PROGRAMS, ("llama-b13729/libx.so.1.0", b"lib"), ("llama-b13729/libx.so.1", ("link", "libx.so.1.0")),
                                 ("llama-b13729/libx.so", ("link", "libx.so.1")))),
        ("cudart.zip", zip_archive(("cudart.dll", b"cuda"))),
    )
    seen = []
    folder = await engine.install(releases.session, build, tmp_path / "engines", seen.append)
    assert (folder / f"llama-server{SUFFIX}").read_bytes() == b"server"
    assert (folder / "libx.so").read_bytes() == b"lib"
    assert (folder / "cudart.dll").read_bytes() == b"cuda"
    if os.name != "nt":
        assert os.access(folder / "llama-server", os.X_OK) and os.access(folder / "ggml-rpc-server", os.X_OK)
    assert seen == sorted(seen) and seen[-1] == 1.0
    assert leftovers(tmp_path / "engines") == [folder.name]


async def test_second_install_asks_for_nothing(releases, tmp_path):
    build = releases.build(("a.tar.gz", tar_archive(*PROGRAMS)))
    first = await engine.install(releases.session, build, tmp_path)
    assert await engine.install(releases.session, build, tmp_path) == first
    assert releases.asked == ["a.tar.gz"]


async def test_override_folder_is_returned_as_is(releases, tmp_path, monkeypatch):
    monkeypatch.setenv("POOL_ENGINE_DIR", str(tmp_path / "mine"))
    build = releases.build(("a.tar.gz", tar_archive(*PROGRAMS)))
    assert await engine.install(releases.session, build, tmp_path) == tmp_path / "mine"
    assert releases.asked == []


async def test_wrong_hash_is_refused_before_unpacking(releases, tmp_path, monkeypatch):
    def never(*args):
        raise AssertionError("unpacked an unchecked file")

    monkeypatch.setattr(engine, "_extract", never)
    build = releases.build(("a.tar.gz", tar_archive(*PROGRAMS)), digest="0" * 64)
    with pytest.raises(engine.EngineError, match="does not match"):
        await engine.install(releases.session, build, tmp_path)
    assert leftovers(tmp_path) == []


@pytest.mark.parametrize(
    "bad",
    [
        ("../evil", b"x"),
        ("llama-b13729/../../evil", b"x"),
        ("/tmp/evil", b"x"),
        ("llama-b13729/out", ("link", "../../evil")),
        ("llama-b13729/out", ("link", "/etc/passwd")),
        ("llama-b13729/out", ("hard", "llama-b13729/llama-server")),
        ("llama-b13729/pipe", ("fifo", "")),
    ],
)
async def test_unsafe_tar_entries_are_refused(releases, tmp_path, bad):
    build = releases.build(("a.tar.gz", tar_archive(*PROGRAMS, bad)))
    with pytest.raises(engine.EngineError, match="unsafe"):
        await engine.install(releases.session, build, tmp_path / "engines")
    assert leftovers(tmp_path / "engines") == []
    assert leftovers(tmp_path) == ["engines"]


async def test_links_that_only_escape_together_are_refused(releases, tmp_path):
    chain = [("llama-b13729/here", ("link", ".")), ("llama-b13729/out", ("link", "here/.."))]
    build = releases.build(("a.tar.gz", tar_archive(*PROGRAMS, *chain)))
    with pytest.raises(engine.EngineError, match="unsafe"):
        await engine.install(releases.session, build, tmp_path / "engines")
    assert leftovers(tmp_path / "engines") == []


@pytest.mark.parametrize("name", ["../evil", "/tmp/evil", "..\\evil", "C:/evil"])
async def test_unsafe_zip_entries_are_refused(releases, tmp_path, name):
    build = releases.build(("a.zip", zip_archive((f"llama-server{SUFFIX}", b"s"), (name, b"x"))))
    with pytest.raises(engine.EngineError, match="unsafe"):
        await engine.install(releases.session, build, tmp_path / "engines")
    assert leftovers(tmp_path / "engines") == []


async def test_interrupted_download_leaves_nothing_usable(releases, tmp_path):
    build = releases.build(("a.tar.gz", tar_archive(*PROGRAMS)), ("b.zip", zip_archive(("cudart.dll", b"c" * 100000))))
    releases.cut.add("b.zip")
    with pytest.raises(engine.EngineError, match="download"):
        await engine.install(releases.session, build, tmp_path)
    assert leftovers(tmp_path) == []
    releases.cut.clear()
    folder = await engine.install(releases.session, build, tmp_path)
    assert (folder / "cudart.dll").exists()


async def test_half_finished_install_from_a_killed_program_is_redone(releases, tmp_path):
    (tmp_path / ".test-b13729.partial" / "out").mkdir(parents=True)
    (tmp_path / ".test-b13729.partial" / "out" / f"llama-server{SUFFIX}").write_bytes(b"half")
    build = releases.build(("a.tar.gz", tar_archive(*PROGRAMS)))
    folder = await engine.install(releases.session, build, tmp_path)
    assert (folder / f"llama-server{SUFFIX}").read_bytes() == b"server"
    assert leftovers(tmp_path) == [folder.name]


async def test_archive_without_the_programs_is_refused(releases, tmp_path):
    build = releases.build(("a.tar.gz", tar_archive(PROGRAMS[0])))
    with pytest.raises(engine.EngineError, match="ggml-rpc-server"):
        await engine.install(releases.session, build, tmp_path)
    assert leftovers(tmp_path) == []


REAL = Path("/tmp/eng/dl")


@pytest.mark.skipif(
    not (platform.system() == "Linux" and (REAL / "llama-b13729-bin-ubuntu-x64.tar.gz").exists()),
    reason="needs the official Linux archive in /tmp/eng/dl",
)
async def test_install_of_the_official_archive_runs(releases, tmp_path):
    build = engine.pick_build("Linux", "x86_64", None, False)
    releases.files.update({name: (REAL / name).read_bytes() for name, _ in build.archives})
    folder = await engine.install(releases.session, build, tmp_path)
    assert any(p.is_symlink() for p in folder.iterdir())
    out = subprocess.run([folder / "llama-server", "--version"], capture_output=True, text=True, timeout=30, env={})
    assert out.returncode == 0 and "13729" in out.stdout + out.stderr


def test_parse_devices():
    text = """load_backend: loaded CUDA backend from /x/libggml-cuda.so
Available devices:
  CUDA0: NVIDIA GeForce RTX 5090 (32109 MiB, 31588 MiB free)
  MTL0: Apple M3 Pro (27648 MiB, 27647 MiB free)
  Vulkan1: AMD Radeon Graphics (RADV RENOIR) (15000 MiB, 14000 MiB free)
"""
    assert engine.parse_devices(text) == [
        ("CUDA0", "NVIDIA GeForce RTX 5090", 32109 << 20, 31588 << 20),
        ("MTL0", "Apple M3 Pro", 27648 << 20, 27647 << 20),
        ("Vulkan1", "AMD Radeon Graphics (RADV RENOIR)", 15000 << 20, 14000 << 20),
    ]
    assert engine.parse_devices("Available devices:\n  (none)\n") == []


async def test_list_devices_of_the_real_program(engine_dir):
    assert await engine.list_devices(engine_dir) == []


async def test_list_devices_says_what_is_missing(tmp_path):
    with pytest.raises(engine.EngineError, match="llama-server"):
        await engine.list_devices(tmp_path)


def python_child(tmp_path, code: str, cap: int = engine.LOG_CAP) -> engine._Child:
    return engine._Child([sys.executable, "-u", "-c", code], dict(os.environ), tmp_path / "child.log", cap)


async def test_child_output_goes_to_a_capped_log(tmp_path):
    child = python_child(tmp_path, "for i in range(20000): print('line', i)", cap=10_000)
    await child.start()
    assert await child.wait() == 0
    assert not child.alive
    assert child.lines[-1] == "line 19999"
    kept = sorted(tmp_path.iterdir())
    assert [p.name for p in kept] == ["child.log", "child.log.old"]
    assert all(p.stat().st_size <= 10_000 for p in kept)
    assert "line 19999" in kept[0].read_text()


async def test_child_stop_kills_one_that_will_not_leave(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "STOP_WAIT", 0.3)
    code = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('deaf'); time.sleep(60)"
    child = python_child(tmp_path, code)
    await child.start()
    while "deaf" not in child.lines:
        await asyncio.sleep(0.02)
    await asyncio.wait_for(child.stop(), 10)
    assert not child.alive


def test_children_do_not_get_our_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_SECRET", "x")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    env = engine._environment(tmp_path, {"A": "b"})
    assert "MY_SECRET" not in env and env["CUDA_VISIBLE_DEVICES"] == "1" and env["A"] == "b"


def gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


async def until(check, timeout: float = 10) -> None:
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "gave up waiting"
        await asyncio.sleep(0.05)


async def test_children_die_when_their_parent_is_killed(tmp_path):
    script = f"""
import asyncio, os, sys
from pool import engine
async def main():
    child = engine._Child([sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ), r"{tmp_path / 'c.log'}")
    await child.start()
    print(child.pid, flush=True)
    await asyncio.sleep(60)
asyncio.run(main())
"""
    parent = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True, cwd=ROOT)
    try:
        pid = int(parent.stdout.readline())
        assert not gone(pid)
        parent.kill()
        parent.wait()
        await until(lambda: gone(pid))
    finally:
        parent.kill()


@pytest.mark.skipif(os.name == "nt", reason="the watchdog is used on macOS")
async def test_watchdog_kills_the_child_when_its_owner_goes_away():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        watchdog = engine._watchdog(child.pid)
        await asyncio.sleep(0.2)
        assert child.poll() is None
        watchdog.stdin.close()
        await until(lambda: child.poll() is not None)
        watchdog.wait(5)
    finally:
        child.kill()


def listening(process: psutil.Process) -> set[tuple[str, int]]:
    return {(c.laddr.ip, c.laddr.port) for c in process.net_connections("tcp") if c.status == psutil.CONN_LISTEN}


async def test_helper_listens_only_on_this_computer(engine_dir, tmp_path):
    helper = engine.Helper(engine_dir, tmp_path)
    port = await helper.start()
    try:
        assert helper.alive
        assert listening(psutil.Process(helper.pid)) == {("127.0.0.1", port)}
    finally:
        await helper.stop()
    assert not helper.alive


async def test_helper_says_why_it_did_not_start(engine_dir, tmp_path):
    helper = engine.Helper(engine_dir, tmp_path, devices=["CUDA7"])
    with pytest.raises(engine.EngineError, match="unknown device: CUDA7"):
        await helper.start()
    assert not helper.alive


def plain_args(model, *more):
    return lambda port: ["-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", "512", "-np", "1",
                         "-dev", "none", "--no-ui", "--offline", *more]


async def get(port: int, path: str, key: str | None = None) -> int:
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with aiohttp.ClientSession() as session:
        async with session.get(f"http://127.0.0.1:{port}{path}", headers=headers) as r:
            return r.status


async def test_lead_serves_only_this_computer_and_only_with_its_key(engine_dir, tiny_model, tmp_path):
    lead = engine.Lead(engine_dir, tmp_path)
    seen = []
    try:
        port = await lead.start(plain_args(tiny_model))
        await lead.wait_ready(60, seen.append)
        assert seen == sorted(seen) and seen[-1] == 1.0
        process = psutil.Process(lead.pid)
        assert listening(process) == {("127.0.0.1", port)}
        assert await get(port, "/props") == 401
        assert await get(port, "/props", "wrong") == 401
        assert await get(port, "/props", lead.api_key) == 200
        assert len(lead.api_key) >= 32
        assert lead.api_key not in " ".join(process.cmdline())
        assert lead.api_key not in (tmp_path / "lead.log").read_text()
    finally:
        await lead.stop()
    assert not lead.alive


def test_each_lead_has_its_own_key(tmp_path):
    assert engine.Lead(tmp_path, tmp_path).api_key != engine.Lead(tmp_path, tmp_path).api_key


@pytest.mark.parametrize("content", [b"not a model at all", b"GGUF\x03\x00\x00\x00" + b"\x00" * 20])
async def test_bad_model_file_gives_a_readable_error(engine_dir, tmp_path, content):
    model = tmp_path / "bad.gguf"
    model.write_bytes(content)
    lead = engine.Lead(engine_dir, tmp_path)
    try:
        await lead.start(plain_args(model))
        with pytest.raises(engine.EngineError) as caught:
            await lead.wait_ready(60)
    finally:
        await lead.stop()
    message = str(caught.value)
    assert "llama-server stopped" in message and "model" in message and len(message) < 2000


async def test_waiting_for_a_lead_can_time_out(engine_dir, tiny_model, tmp_path):
    lead = engine.Lead(engine_dir, tmp_path)
    try:
        await lead.start(plain_args(tiny_model))
        with pytest.raises(engine.EngineError, match="not ready"):
            await lead.wait_ready(0)
    finally:
        await lead.stop()
