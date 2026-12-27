"""Fetches the pinned llama.cpp build and runs it."""
import asyncio
import ctypes
import hashlib
import os
import posixpath
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import zipfile
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import aiohttp
import psutil

from pool.gguf import ModelInfo
from pool.planner import Line

TAG = "b13729"
BASE_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/"
LOG_CAP = 5_000_000
STOP_WAIT = 5.0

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


class EngineError(Exception):
    """Something went wrong with the engine, said in plain words."""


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


def _program(name: str) -> str:
    return f"{name}.exe" if os.name == "nt" else name


async def install(
    session: aiohttp.ClientSession, build: Build, root: Path, progress: Callable[[float], None] | None = None
) -> Path:
    """The folder with llama-server and ggml-rpc-server, downloading and checking it the first time."""
    override = os.environ.get("POOL_ENGINE_DIR")
    if override:
        return Path(override)
    final = Path(root) / f"{build.key}-{TAG}"
    if final.is_dir():
        return final
    partial = final.with_name(f".{final.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    out = partial / "out"
    out.mkdir(parents=True)
    try:
        for i, (name, digest) in enumerate(build.archives):

            def step(share: float, done: int = i) -> None:
                if progress:
                    progress((done + share) / len(build.archives))

            await _download(session, name, digest, partial / name, step)
            await asyncio.to_thread(_extract, partial / name, out)
        for program in ("llama-server", "ggml-rpc-server"):
            if not (out / _program(program)).is_file():
                raise EngineError(f"The engine download has no {program}.")
        out.rename(final)
    except OSError as e:
        raise EngineError(f"The engine could not be installed: {e}") from e
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    return final


async def _download(
    session: aiohttp.ClientSession, name: str, digest: str, dest: Path, step: Callable[[float], None]
) -> None:
    sha, got = hashlib.sha256(), 0
    try:
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=60)
        async with session.get(BASE_URL + name, timeout=timeout) as response:
            response.raise_for_status()
            with open(dest, "wb") as f:
                async for chunk in response.content.iter_chunked(1 << 20):
                    f.write(chunk)
                    sha.update(chunk)
                    got += len(chunk)
                    step(got / max(response.content_length or 0, got))
    except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError) as e:
        raise EngineError(f"The engine download failed ({name}): {e}") from e
    if sha.hexdigest() != digest:
        raise EngineError(f"The download of {name} does not match its expected SHA-256, so it was not used.")


def _extract(archive: Path, out: Path) -> None:
    """Unpacks an archive into out, refusing anything that could land outside it."""
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            members = [m for m in z.infolist() if not m.is_dir()]
            for member, path in zip(members, _places([m.filename for m in members], out)):
                with z.open(member) as source:
                    _write(source, path)
        return
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if not m.isdir()]
        links = []
        for member, path in zip(members, _places([m.name for m in members], out)):
            if member.isfile():
                with tar.extractfile(member) as source:
                    _write(source, path)
            elif member.issym():
                links.append((path, member.linkname))
            else:
                raise _unsafe(member.name)
    _link(links, out)


def _unsafe(name: str) -> EngineError:
    return EngineError(f"The engine archive has an unsafe entry: {name}")


def _places(names: list[str], out: Path) -> list[Path]:
    """Where each entry goes, without the archive's single top folder."""
    parts = []
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
            raise _unsafe(name)
        parts.append(path.parts)
    nested = all(len(p) > 1 for p in parts) and len({p[0] for p in parts}) == 1
    return [out.joinpath(*(p[1:] if nested else p)) for p in parts]


def _write(source, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        shutil.copyfileobj(source, f)
    path.chmod(0o755)


def _link(links: list[tuple[Path, str]], out: Path) -> None:
    """Makes symlinks after all files, so nothing is ever written through one."""
    for path, target in links:
        inside = posixpath.normpath(posixpath.join(path.parent.relative_to(out).as_posix(), target))
        if posixpath.isabs(target) or inside == ".." or inside.startswith("../"):
            raise _unsafe(f"{path.name} -> {target}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target)
    real = out.resolve()
    for path, target in links:
        if not path.resolve().is_relative_to(real):
            raise _unsafe(f"{path.name} -> {target}")


# Passed on to the engine programs; everything else in our environment stays with us.
_KEEP_ENV = (
    "PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "TMPDIR",
    "LOCALAPPDATA", "APPDATA", "PROGRAMDATA", "LANG", "XDG_RUNTIME_DIR",
    "CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES", "VK_DRIVER_FILES", "VK_ICD_FILENAMES",
    "LLAMA_ARG_THREADS",  # llama.cpp's own setting, for a computer that must keep some cores free
)


def _environment(bin_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: os.environ[k] for k in _KEEP_ENV if k in os.environ}
    if os.name == "nt":
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    else:
        env["LD_LIBRARY_PATH"] = str(bin_dir)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # so CUDA0 is nvidia-smi's first card
    return env | (extra or {})


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _exit_reason(code: int) -> str:
    if code >= 0:
        return f"exit code {code}"
    try:
        return f"crashed with {signal.Signals(-code).name}"
    except ValueError:
        return f"crashed with signal {-code}"


def parse_devices(text: str) -> list[tuple[str, str, int, int]]:
    """(name, description, total bytes, free bytes) from `llama-server --list-devices`."""
    found = re.findall(r"^\s+(\S+): (.*) \((\d+) MiB, (\d+) MiB free\)\s*$", text, re.MULTILINE)
    return [(name, about, int(total) << 20, int(free) << 20) for name, about, total, free in found]


async def list_devices(bin_dir: Path) -> list[tuple[str, str, int, int]]:
    """The GPUs llama.cpp can use on this computer."""
    program = Path(bin_dir) / _program("llama-server")
    try:
        process = await asyncio.create_subprocess_exec(
            str(program), "--list-devices", env=_environment(bin_dir),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError as e:
        raise EngineError(f"Could not run llama-server: {e}") from e
    try:
        out, _ = await asyncio.wait_for(process.communicate(), 60)
    except asyncio.TimeoutError:
        process.kill()
        await process.wait()
        raise EngineError("llama-server took too long to list the GPUs.") from None
    if process.returncode:
        raise EngineError(f"llama-server could not list the GPUs (exit code {process.returncode}).")
    return parse_devices(out.decode(errors="replace"))


_libc = ctypes.CDLL(None, use_errno=True) if sys.platform == "linux" else None


def _die_with_parent(parent: int) -> None:
    """Runs in a new Linux child before it becomes the engine."""
    _libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    if os.getppid() != parent:
        os._exit(1)


def _watchdog(pid: int) -> subprocess.Popen:
    """A tiny shell that kills `pid` once its input closes, which also happens if we are killed."""
    return subprocess.Popen(
        ["/bin/sh", "-c", f"read -r _; kill -9 {int(pid)}"], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL
    )


def _windows_job(pid: int) -> int:
    """A job that Windows empties when our handle to it closes, holding process `pid`."""
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    limits = Extended()
    limits.BasicLimitInformation.LimitFlags = 0x2000  # kill on job close
    process = kernel.OpenProcess(0x0101, False, pid)  # set quota, terminate
    ok = (
        job
        and process
        and kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
        and kernel.AssignProcessToJobObject(job, process)
    )
    if process:
        kernel.CloseHandle(process)
    if not ok:
        raise EngineError(f"Windows would not tie the engine to this app (error {ctypes.get_last_error()}).")
    return job


class _Child:
    """A program that dies with us, with its output kept in a capped log."""

    def __init__(self, argv: list[str], env: dict[str, str], log: Path, cap: int = LOG_CAP):
        self.argv, self.env, self.log, self.cap = argv, env, Path(log), cap
        self.lines: deque[str] = deque(maxlen=200)
        self.process: asyncio.subprocess.Process | None = None
        self._done: asyncio.Task | None = None

    @property
    def pid(self) -> int:
        return self.process.pid

    @property
    def alive(self) -> bool:
        return self.process is not None and self.process.returncode is None

    async def start(self) -> None:
        options = {}
        if sys.platform == "linux":
            parent = os.getpid()
            options["preexec_fn"] = lambda: _die_with_parent(parent)
        elif os.name == "nt":
            options["creationflags"] = subprocess.CREATE_NO_WINDOW
        self.log.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.process = await asyncio.create_subprocess_exec(
                *self.argv, env=self.env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **options,
            )
        except OSError as e:
            raise EngineError(f"Could not start {Path(self.argv[0]).name}: {e}") from e
        guard = None
        try:
            if sys.platform == "darwin":
                guard = _watchdog(self.pid)
            elif os.name == "nt":
                guard = _windows_job(self.pid)
        except BaseException:
            self.process.kill()
            raise
        self._done = asyncio.create_task(self._follow(guard))

    async def _follow(self, guard) -> None:
        def open_log():
            return open(os.open(self.log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb", buffering=0)

        out, written, rest = open_log(), 0, b""
        try:
            while chunk := await self.process.stdout.read(65536):
                *lines, rest = (rest + chunk).split(b"\n")
                rest = rest[-self.cap // 2 :]
                for line in lines:
                    data = line[-self.cap // 2 :] + b"\n"
                    if written + len(data) > self.cap:
                        out.close()
                        os.replace(self.log, self.log.with_name(self.log.name + ".old"))
                        out, written = open_log(), 0
                    written += out.write(data)
                    self.lines.append(data.decode(errors="replace").rstrip())
            if rest:
                out.write(rest[: self.cap - written])
                self.lines.append(rest.decode(errors="replace").rstrip())
            await self.process.wait()
        except asyncio.CancelledError:  # the app is shutting down without having stopped us
            if self.alive:
                self.process.kill()
            raise
        finally:
            out.close()
            if isinstance(guard, subprocess.Popen):
                guard.kill()
                guard.wait()
            elif guard:
                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(guard))

    async def wait(self) -> int:
        """The exit code, once the program has ended and its output is saved."""
        await asyncio.shield(self._done)
        return self.process.returncode

    async def stop(self) -> None:
        if not self._done:
            return
        if self.alive:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.wait(), STOP_WAIT)
            except asyncio.TimeoutError:
                self.process.kill()
        await self.wait()


def _failure(name: str, child: _Child) -> EngineError:
    """Why a program ended, with the log lines that say most."""
    telling = re.compile(r"error|fail|unable|unknown|cannot|abort|assert|out of memory", re.IGNORECASE)
    lines = [re.sub(r"^\d+\.\d+\.\d+\.\d+ \w ", "", line) for line in child.lines if line.strip()]
    useful = [line for line in lines if telling.search(line)] or lines
    return EngineError(f"{name} stopped ({_exit_reason(child.process.returncode)}):\n" + "\n".join(useful[-6:]))


class Helper:
    """ggml-rpc-server, lending this computer's devices to a lead. Only reachable on 127.0.0.1."""

    def __init__(self, bin_dir: Path, workdir: Path, devices: list[str] | None = None):
        self.bin_dir, self.workdir, self.devices = Path(bin_dir), Path(workdir), devices
        self._child: _Child | None = None

    @property
    def alive(self) -> bool:
        return self._child is not None and self._child.alive

    @property
    def pid(self) -> int:
        return self._child.pid

    async def start(self) -> int:
        port = _free_port()
        # Not with -c, its cache of weights: a load that is cut short leaves damaged files there, which it later trusts.
        argv = [str(self.bin_dir / _program("ggml-rpc-server")), "--host", "127.0.0.1", "--port", str(port)]
        if self.devices:
            argv += ["-d", ",".join(self.devices)]
        extra = {"GGML_RPC_NO_RDMA": "1", "GGML_NO_BACKTRACE": "1"}
        self._child = _Child(argv, _environment(self.bin_dir, extra), self.workdir / "helper.log")
        await self._child.start()
        try:
            await asyncio.wait_for(self._listening(port), 60)
        except asyncio.TimeoutError:
            await self.stop()
            raise EngineError("ggml-rpc-server did not start within a minute.") from None
        except BaseException:
            await self.stop()
            raise
        return port

    async def _listening(self, port: int) -> None:
        """Waits for our own process to open the port. Connecting to try it would take up the server."""
        process = psutil.Process(self._child.pid)
        while True:
            if not self._child.alive:
                await self._child.wait()
                raise _failure("ggml-rpc-server", self._child)
            try:
                if any(c.status == psutil.CONN_LISTEN and c.laddr.port == port for c in process.net_connections("tcp")):
                    return
            except psutil.NoSuchProcess:
                pass
            await asyncio.sleep(0.05)

    async def wait_exit(self) -> int:
        return await self._child.wait()

    async def stop(self) -> None:
        if self._child:
            await self._child.stop()


# llama-server does not report how far loading is, so progress follows the stages in its log.
_STAGES = (("loading model", 0.1), ("llama threadpool init", 0.9))


class Lead:
    """llama-server, answering on 127.0.0.1 to whoever has its API key."""

    def __init__(self, bin_dir: Path, workdir: Path):
        self.bin_dir, self.workdir = Path(bin_dir), Path(workdir)
        self.api_key = secrets.token_urlsafe(32)
        self.port: int | None = None
        self._child: _Child | None = None

    @property
    def alive(self) -> bool:
        return self._child is not None and self._child.alive

    @property
    def pid(self) -> int:
        return self._child.pid

    async def start(self, args_for_port: Callable[[int], list[str]]) -> int:
        self.port = _free_port()
        argv = [str(self.bin_dir / _program("llama-server")), *args_for_port(self.port)]
        if "--slot-save-path" in argv:  # llama-server refuses a folder that is not there
            Path(argv[argv.index("--slot-save-path") + 1]).mkdir(mode=0o700, parents=True, exist_ok=True)
        extra = {"LLAMA_API_KEY": self.api_key, "GGML_RPC_NO_RDMA": "1", "GGML_NO_BACKTRACE": "1",
                 "LLAMA_CACHE": str(self.workdir / "cache")}
        self._child = _Child(argv, _environment(self.bin_dir, extra), self.workdir / "lead.log")
        await self._child.start()
        return self.port

    async def wait_ready(self, timeout: float, progress: Callable[[float], None] | None = None) -> None:
        """Returns once the model is loaded; raises EngineError if it will not be."""
        url, done = f"http://127.0.0.1:{self.port}/health", 0.0
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        async with aiohttp.ClientSession() as session:
            while loop.time() < end:
                if not self.alive:
                    await self._child.wait()
                    raise _failure("llama-server", self._child)
                try:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as response:
                        ready = response.status == 200
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    ready = False
                if ready and self.alive:
                    if progress:
                        progress(1.0)
                    return
                reached = max((at for text, at in _STAGES if any(text in line for line in self._child.lines)), default=0.0)
                if progress and reached > done:
                    done = reached
                    progress(done)
                await asyncio.sleep(0.1)
        raise EngineError(f"llama-server was not ready after {timeout:.0f} seconds.")

    async def wait_exit(self) -> int:
        return await self._child.wait()

    async def stop(self) -> None:
        if self._child:
            await self._child.stop()


def lead_args(
    model_path: Path, line: Line, machine_devices: list[str], helper_device_counts: list[int], rpc_ports: list[int],
    info: ModelInfo, ctx: int, slots: int, port: int, slot_dir: Path,
) -> list[str]:
    """llama-server arguments that put each layer where the line says.

    `machine_devices` are the lead's, in the order of its placement. Helpers, their device counts
    and their local ports are in the order of the line.
    """
    helpers, lead = line.placements[:-1], line.placements[-1]
    on_cpu = all(name.startswith("CPU") for name in machine_devices)
    if [len(p.layers) for p in helpers] != helper_device_counts or len(rpc_ports) != len(helpers):
        raise ValueError("The helpers and their devices do not match the line.")
    if not on_cpu and len(lead.layers) != len(machine_devices):
        raise ValueError("The lead's devices do not match the line.")
    if sum(sum(p.layers) for p in line.placements) != info.layers:
        raise ValueError("The line's layers do not add up to the model's.")

    # While one chat is being read, the others get a word after each batch, so a batch must not take long.
    batch = "512" if on_cpu else "1024"
    args = ["-m", str(model_path), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx * slots), "-np", str(slots),
            "-fit", "off", "--no-ui", "--offline", "--no-context-shift", "--slot-save-path", str(slot_dir),
            "-cram", "0",  # its store of old prompts takes memory the plan does not know of, and mixes up members
            "-b", batch, "-ub", batch]
    if rpc_ports:
        args += ["--rpc", ",".join(f"127.0.0.1:{p}" for p in rpc_ports)]  # must come before -dev
    devices = [f"RPC{i}" for i in range(sum(helper_device_counts))]
    counts = [n for p in helpers for n in p.layers]
    if on_cpu and not devices:
        return [*args, "-dev", "none"]
    if not on_cpu:
        devices += machine_devices
        counts += lead.layers
        if line.spill and info.mixture:
            args += ["--n-cpu-moe", str(line.spill)]
        elif line.spill:
            counts = _without_first(counts, line.spill)
    offloaded = sum(counts) + 1  # llama.cpp counts the output layer as one more, and offloads from the end
    counts[-1] += 1
    args += ["-dev", ",".join(devices), "-ts", ",".join(map(str, counts)), "-ngl", str(offloaded)]
    if on_cpu:
        args += ["-ot", "^output.*=CPU"]  # without the ^ it would move every attn_output too
    return args


def _without_first(counts: list[int], layers: int) -> list[int]:
    """Device counts once the first `layers` layers stay in system memory."""
    left = []
    for count in counts:
        moved = min(count, layers)
        layers -= moved
        left.append(count - moved)
    return left
