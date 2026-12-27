import asyncio
import bisect
import hashlib
import io
import os
import platform
import random
import re
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import aiohttp
import numpy as np
import psutil
import pytest
from aiohttp import web

from pool import engine
from pool.gguf import ModelInfo
from pool.planner import Line, Placement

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
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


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
from pool.gguf import ModelInfo
from pool.planner import Line, Placement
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


def model_info(layers: int = 12, mixture: bool = True) -> ModelInfo:
    experts = 8 if mixture else 0
    return ModelInfo("qwen3moe", "test", layers, 256, 32768, 265, (1000,) * layers, (500 if mixture else 0,) * layers,
                     100, 100, (10,) * layers, experts, 2 if mixture else 0, 100_000, True)


def options(args: list[str]) -> dict[str, str]:
    flags = {"--no-ui", "--offline", "--no-context-shift"}
    out, rest = {}, iter(args)
    for a in rest:
        assert a.startswith("-"), args
        out[a] = "" if a in flags else next(rest)
    return out


def placed(args: list[str], layers: int) -> list[str]:
    """Where llama.cpp puts each layer, the output layer last: load_tensors() in src/llama-model.cpp."""
    o = options(args)
    if o.get("-dev") == "none":
        return ["CPU"] * (layers + 1)
    devices = o["-dev"].split(",")
    ngl = int(o["-ngl"])
    splits = np.cumsum(np.array(o["-ts"].split(","), dtype=np.float32), dtype=np.float32)
    splits = splits / splits[-1]
    assert len(splits) == len(devices)
    start, offloaded = max(layers + 1 - ngl, 0), min(ngl, layers + 1)
    where = []
    for il in range(layers + 1):
        if il < start or il - start >= offloaded:
            where.append("CPU")
        else:
            where.append(devices[bisect.bisect_right(splits.tolist(), float(np.float32(il - start) / np.float32(offloaded)))])
    if o.get("-ot") == "^output.*=CPU":
        where[-1] = "CPU"
    return where


def line_of(helpers: list[list[int]], lead: list[int], spill: int = 0) -> Line:
    placements = [Placement(f"h{i}", tuple(c)) for i, c in enumerate(helpers)] + [Placement("lead", tuple(lead))]
    return Line(tuple(placements), spill, 1.0)


def args_for(line: Line, lead_devices: list[str], info: ModelInfo, ctx=4096, slots=2) -> list[str]:
    helpers = line.placements[:-1]
    return engine.lead_args(Path("m.gguf"), line, lead_devices, [len(p.layers) for p in helpers],
                            [7000 + i for i in range(len(helpers))], info, ctx, slots, 1234, Path("slots"))


def shares(rng: random.Random, total: int, parts: int) -> list[int]:
    cuts = sorted(rng.randint(0, total) for _ in range(parts - 1))
    return [b - a for a, b in zip([0, *cuts], [*cuts, total])]


def test_lead_args_with_two_helpers():
    o = options(args_for(line_of([[4], [5]], [3]), ["CUDA0"], model_info()))
    assert o["--rpc"] == "127.0.0.1:7000,127.0.0.1:7001"
    assert (o["-dev"], o["-ts"], o["-ngl"]) == ("RPC0,RPC1,CUDA0", "4,5,4", "13")
    assert "-ot" not in o and "--n-cpu-moe" not in o
    assert (o["-m"], o["--host"], o["--port"]) == ("m.gguf", "127.0.0.1", "1234")
    assert (o["-c"], o["-np"], o["-fit"], o["--slot-save-path"]) == ("8192", "2", "off", "slots")
    assert (o["-cram"], o["-b"], o["-ub"]) == ("4096", "2048", "2048")
    assert {"--no-ui", "--offline", "--no-context-shift"} <= set(o)


def test_lead_args_for_a_machine_alone():
    o = options(args_for(line_of([], [7, 5]), ["CUDA0", "CUDA1"], model_info()))
    assert "--rpc" not in o and (o["-dev"], o["-ts"], o["-ngl"]) == ("CUDA0,CUDA1", "7,6", "13")
    o = options(args_for(line_of([], [12]), ["CPU"], model_info()))
    assert o["-dev"] == "none" and "-ts" not in o and o["-ub"] == "512"


def test_every_plan_puts_every_layer_where_it_says():
    rng = random.Random(1)
    for _ in range(3000):
        layers, cpu_lead = rng.randint(1, 130), rng.random() < 0.25
        sizes = [rng.randint(1, 3) for _ in range(rng.randint(0, 3))]
        lead_size = 1 if cpu_lead else rng.randint(1, 4)
        counts = shares(rng, layers, sum(sizes) + lead_size)
        rest = iter(counts)
        helpers = [[next(rest) for _ in range(n)] for n in sizes]
        lead = list(rest)
        mixture = rng.random() < 0.5
        spill = rng.randint(0, layers - 1) if not helpers and not cpu_lead and rng.random() < 0.5 else 0
        devices = ["CPU"] if cpu_lead else [f"CUDA{i}" for i in range(lead_size)]
        args = args_for(line_of(helpers, lead, spill), devices, model_info(layers, mixture))
        rpc = iter(range(sum(sizes)))
        on_helpers = [name for h in helpers for count in h for name in [f"RPC{next(rpc)}"] * count]
        on_lead = [name for name, count in zip(devices, lead) for _ in range(count)]
        if cpu_lead:
            want = on_lead + on_helpers + ["CPU"]
        else:
            want = on_helpers + on_lead + [devices[-1]]
            if spill and not mixture:
                want = ["CPU"] * spill + want[spill:]
        assert placed(args, layers) == want, (helpers, lead, spill, mixture, args)
        assert options(args).get("--n-cpu-moe") == (str(spill) if spill and mixture else None)


def test_lead_args_refuse_a_line_that_does_not_match():
    with pytest.raises(ValueError, match="layers"):
        args_for(line_of([[4]], [4]), ["CUDA0"], model_info())
    with pytest.raises(ValueError, match="device"):
        engine.lead_args(Path("m"), line_of([[6]], [6]), ["CUDA0"], [2], [7000], model_info(), 512, 1, 1, Path("s"))
    with pytest.raises(ValueError, match="device"):
        args_for(line_of([], [6, 6]), ["CUDA0"], model_info())


def test_every_flag_exists_in_llama_server(engine_dir):
    text = subprocess.run([engine_dir / "llama-server", "--help"], capture_output=True, text=True, timeout=30).stdout
    known = set(re.findall(r"(?<![\w-])--?[a-zA-Z][\w-]*", text))
    used = set(options(args_for(line_of([[6]], [6]), ["CPU"], model_info())))
    used |= set(options(args_for(line_of([], [12], spill=3), ["CUDA0"], model_info())))
    assert used <= known, used - known


PROMPT = [(i * 37) % 250 + 1 for i in range(100)]


class Running:
    """A real lead with its real helpers, the way an agent starts them."""

    def __init__(self, engine_dir, folder, model, helpers=(), lead=12, via=None, extra=()):
        self.engine_dir, self.folder, self.model, self.via, self.extra = engine_dir, folder, model, via, list(extra)
        self.line = line_of([[n] for n in helpers], [lead])
        self.helpers = [engine.Helper(engine_dir, folder / f"helper{i}") for i in range(len(helpers))]
        self.lead = engine.Lead(engine_dir, folder / "lead")

    async def __aenter__(self):
        try:
            ports = [await h.start() for h in self.helpers]
            if self.via:
                ports = [await self.via(p) for p in ports]
            counts = [1] * len(ports)
            self.port = await self.lead.start(lambda port: engine.lead_args(
                self.model, self.line, ["CPU"], counts, ports, model_info(), 512, 1, port, self.folder / "slots"
            ) + self.extra)
            await self.lead.wait_ready(60)
        except BaseException:
            await self.__aexit__()
            raise
        return self

    async def __aexit__(self, *error):
        await self.lead.stop()
        for helper in self.helpers:
            await helper.stop()

    async def post(self, path: str, body: dict) -> dict:
        headers = {"Authorization": f"Bearer {self.lead.api_key}"}
        async with aiohttp.ClientSession() as session:
            async with session.post(f"http://127.0.0.1:{self.port}{path}", json=body, headers=headers) as r:
                r.raise_for_status()
                return await r.json()

    async def words(self, prompt: list[int], count: int, reuse: bool = True) -> list[int]:
        reply = await self.post("/completion", {"prompt": prompt, "n_predict": count, "temperature": 0, "id_slot": 0,
                                                "cache_prompt": reuse, "return_tokens": True, "ignore_eos": True})
        return reply["tokens"]


@pytest.fixture
async def whole(engine_dir, tiny_model, tmp_path):
    """Greedy words of the model on one machine."""
    async with Running(engine_dir, tmp_path, tiny_model) as run:
        yield await run.words(PROMPT, 32)


async def test_split_over_two_helpers_writes_the_same_words(engine_dir, tiny_model, tmp_path, whole):
    async with Running(engine_dir, tmp_path, tiny_model, helpers=(5, 3), lead=4, extra=["-lv", "5"]) as run:
        assert await run.words(PROMPT, 32) == whole
    log = "".join(p.read_text() for p in (tmp_path / "lead").glob("lead.log*"))
    found = dict(re.findall(r"load_tensors: layer +(\d+) assigned to device ([A-Za-z]+\d*)", log))
    layers = [found[str(i)] for i in range(12)]
    assert layers == ["CPU"] * 4 + ["RPC0"] * 5 + ["RPC1"] * 3


async def test_a_chat_on_a_split_line_can_be_saved_and_continued_elsewhere(engine_dir, tiny_model, tmp_path, whole):
    async with Running(engine_dir, tmp_path, tiny_model, helpers=(5, 3), lead=4) as run:
        first = await run.words(PROMPT, 16)
        saved = await run.post("/slots/0?action=save", {"filename": "chat.bin"})
    assert first == whole[:16] and saved["n_saved"] == len(PROMPT) + 15
    assert (tmp_path / "slots" / "chat.bin").stat().st_size == saved["n_written"]
    async with Running(engine_dir, tmp_path, tiny_model) as run:
        restored = await run.post("/slots/0?action=restore", {"filename": "chat.bin"})
        assert restored["n_restored"] == saved["n_saved"]
        assert await run.words(PROMPT + first, 16) == whole[16:]


@pytest.mark.parametrize("dies", [0, 1])
async def test_a_dead_helper_fails_the_line_promptly(engine_dir, tiny_model, tmp_path, dies):
    async with Running(engine_dir, tmp_path, tiny_model, helpers=(5, 3), lead=4) as run:
        await run.words(PROMPT, 4)
        psutil.Process(run.helpers[dies].pid).kill()
        await asyncio.wait_for(run.helpers[dies].wait_exit(), 10)
        with pytest.raises(aiohttp.ClientError):
            await asyncio.wait_for(run.words(PROMPT, 8, reuse=False), 20)
        await asyncio.wait_for(run.lead.wait_exit(), 20)
        assert not run.lead.alive


class Counter:
    """A TCP proxy between a lead and a helper that counts bytes and request-answer turns."""

    def __init__(self):
        self.sent = self.received = self.turns = 0
        self.last, self.servers = None, []

    async def __call__(self, target: int) -> int:
        async def pump(reader, writer, to_helper: bool):
            while data := await reader.read(1 << 20):
                if to_helper:
                    self.sent += len(data)
                else:
                    self.received += len(data)
                    self.turns += self.last is True
                self.last = to_helper
                writer.write(data)
                await writer.drain()
            writer.close()

        async def handle(reader, writer):
            there = await asyncio.open_connection("127.0.0.1", target)
            await asyncio.gather(pump(reader, there[1], True), pump(there[0], writer, False), return_exceptions=True)

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        self.servers.append(server)
        return server.sockets[0].getsockname()[1]


VOCAB_EXTRA = 50_000


@pytest.fixture(scope="module")
def wide_model(tmp_path_factory) -> Path:
    """The tiny model with a big vocabulary, so scores for every word would stand out in the traffic."""
    import tiny_model

    with pytest.MonkeyPatch.context() as patch:
        short = tiny_model.byte_alphabet()
        patch.setattr(tiny_model, "byte_alphabet", lambda: short + [f"w{i}" for i in range(VOCAB_EXTRA)])
        return tiny_model.build(tmp_path_factory.mktemp("wide") / "wide.gguf")


async def test_each_token_crosses_to_a_helper_without_the_whole_vocabulary(engine_dir, wide_model, tmp_path):
    counters = [Counter(), Counter()]
    ahead = iter(counters)
    async with Running(engine_dir, tmp_path, wide_model, helpers=(5, 3), lead=4, via=lambda p: next(ahead)(p)) as run:

        async def cost(count: int) -> list[tuple[int, int]]:
            before = [(c.received, c.turns) for c in counters]
            await run.words(PROMPT, count, reuse=False)
            return [(c.received - r, c.turns - t) for c, (r, t) in zip(counters, before)]

        await cost(8)
        short, long = await cost(8), await cost(72)
    per_token = [((b1 - b0) / 64, (t1 - t0) / 64) for (b0, t0), (b1, t1) in zip(short, long)]
    print("bytes and round trips per token from each helper:", per_token)
    hidden, vocab = 256, 265 + VOCAB_EXTRA
    for received, turns in per_token:
        assert hidden * 4 <= received < hidden * 4 * 1.2 < vocab * 4 / 100
        assert 0.9 <= turns <= 1.1
    for server in counters[0].servers + counters[1].servers:
        server.close()


async def test_real_engines_die_when_the_app_is_killed(engine_dir, tiny_model, tmp_path):
    script = f"""
import asyncio
from pool import engine
async def main():
    helper = engine.Helper(r"{engine_dir}", r"{tmp_path / 'h'}")
    lead = engine.Lead(r"{engine_dir}", r"{tmp_path / 'l'}")
    await helper.start()
    await lead.start(lambda port: ["-m", r"{tiny_model}", "--port", str(port), "-c", "512", "-dev", "none"])
    await lead.wait_ready(60)
    print(helper.pid, lead.pid, flush=True)
    await asyncio.sleep(60)
asyncio.run(main())
"""
    app = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True, cwd=ROOT)
    try:
        pids = [int(p) for p in app.stdout.readline().split()]
        assert len(pids) == 2 and not any(map(gone, pids))
        app.kill()
        app.wait()
        await until(lambda: all(map(gone, pids)))
    finally:
        app.kill()


async def test_leaving_without_stopping_neither_hangs_nor_leaves_a_child(tmp_path):
    script = f"""
import asyncio, os, sys
from pool import engine
async def main():
    child = engine._Child([sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ), r"{tmp_path / 'c.log'}")
    await child.start()
    print(child.pid, flush=True)
    await asyncio.sleep(0.2)
asyncio.run(main())
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=ROOT, timeout=20)
    assert done.returncode == 0, done.stderr
    await until(lambda: gone(int(done.stdout)))


async def test_a_full_disk_is_said_in_plain_words(releases, tmp_path, monkeypatch):
    def full(*args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(engine, "_extract", full)
    build = releases.build(("a.tar.gz", tar_archive(*PROGRAMS)))
    with pytest.raises(engine.EngineError, match="No space left"):
        await engine.install(releases.session, build, tmp_path)
    assert leftovers(tmp_path) == []
