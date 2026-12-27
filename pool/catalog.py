"""Suggested models, and which file of a model suits this pool."""
import asyncio
import hashlib
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import quote

import aiohttp

from pool.gguf import ModelInfo, NeedMore, read_info
from pool.planner import Machine, line_bytes, plan

HF = "https://huggingface.co"
FIRST_PREFIX = 2_000_000
MAX_PREFIX = 64_000_000  # no model header is longer than this
LOWEST_BITS = 4  # below this the loss shows, so it is never recommended
COMFORTABLE_MS = 1000 / 15  # 15 tokens a second


@dataclass(frozen=True)
class Suggestion:
    repo: str
    name: str
    kind: str  # "mixture" or "dense"
    note: str


SUGGESTED = [
    Suggestion("bartowski/Qwen_Qwen3.6-35B-A3B-GGUF", "Qwen3.6 35B-A3B", "mixture",
               "Fast for its size: only a small part is read for each word."),
    Suggestion("bartowski/Qwen_Qwen3.6-27B-GGUF", "Qwen3.6 27B", "dense",
               "Reads all of its weights for every word, so it needs faster graphics memory."),
    Suggestion("bartowski/Qwen_Qwen3.5-9B-GGUF", "Qwen3.5 9B", "dense", "Small enough for modest machines."),
]


@dataclass(frozen=True)
class ModelFile:
    repo: str
    revision: str
    path: str
    size: int
    sha256: str
    quant: str
    bits: float
    quality: str


@dataclass(frozen=True)
class Option:
    """What running one file on this pool would be like."""

    file: ModelFile
    need: int  # bytes of GPU memory for one copy
    copies: int
    ms: float | None
    machines: tuple[str, ...]  # those of the first line
    recommended: bool = False
    fastest: bool = False
    warning: str | None = None


def _base(base: str) -> str:
    return (os.environ.get("POOL_HF_BASE", HF) if base == HF else base).rstrip("/")


QUANT = re.compile(r"(?<![A-Za-z0-9])(IQ[1-4]|Q[1-8]|BF16|F16|F32)((?:_(?:XXS|XS|NL|[0-9KSML]+))*)(?![A-Za-z0-9])", re.I)
NOT_A_MODEL = re.compile(r"mmproj|imatrix|(?<![a-z])(mtp|draft)(?![a-z])|-\d{5}-of-\d{5}", re.I)
QUALITY = ((8, "Near original"), (6, "Excellent"), (5, "Very good"), (4, "Good"), (3, "Visible loss"), (0, "Poor"))


def _model_file(repo: str, revision: str, entry: dict) -> ModelFile | None:
    """A downloadable single-file model, or None for anything else in the repository."""
    path, lfs = entry.get("path", ""), entry.get("lfs") or {}
    found = QUANT.findall(path.rsplit("/", 1)[-1])
    sha, size = lfs.get("oid", ""), lfs.get("size", entry.get("size"))
    if entry.get("type") != "file" or not path.lower().endswith(".gguf") or NOT_A_MODEL.search(path):
        return None
    if not found or not re.fullmatch(r"[0-9a-f]{64}", sha) or not isinstance(size, int) or size <= 0:
        return None
    family, suffix = found[-1]
    quant = (family + suffix).upper()
    bits = float(re.search(r"\d+", family).group())
    quality = next(words for least, words in QUALITY if bits >= least)
    return ModelFile(repo, revision, path, size, sha, quant, bits, quality)


async def _get_json(session: aiohttp.ClientSession, url: str) -> tuple[object, str | None]:
    """The answer and the next page's address."""
    async with session.get(url) as response:
        if response.status != 200:
            raise ValueError(f"Hugging Face answered {response.status} for {url}")
        following = response.links.get("next", {}).get("url")
        return await response.json(content_type=None), str(following) if following else None


async def list_files(session: aiohttp.ClientSession, repo: str, base: str = HF) -> list[ModelFile]:
    """The model files of a repository, biggest first."""
    if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", repo):
        raise ValueError("a model is named like owner/name")
    api = f"{_base(base)}/api/models/{repo}"
    info, _ = await _get_json(session, api)
    revision = str(info.get("sha", ""))
    if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
        raise ValueError(f"Hugging Face gave no version for {repo}")
    url, files = f"{api}/tree/{revision}?recursive=true", []
    for _ in range(100):
        entries, url = await _get_json(session, url)
        files += [f for e in entries if (f := _model_file(repo, revision, e))]
        if not url:
            break
    return sorted(files, key=lambda f: (-f.size, f.path))


def _url(file: ModelFile, base: str) -> str:
    return f"{_base(base)}/{file.repo}/resolve/{file.revision}/{quote(file.path)}"


async def _read_range(session: aiohttp.ClientSession, url: str, start: int, end: int) -> bytes:
    """Bytes start to end of a remote file, also from a server that ignores Range."""
    headers = {"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"}
    async with session.get(url, headers=headers) as response:
        if response.status not in (200, 206):
            raise ValueError(f"Hugging Face answered {response.status} for {url}")
        skip = start if response.status == 200 else 0
        data = bytearray()
        async for chunk in response.content.iter_chunked(1 << 16):
            data += chunk
            if len(data) >= skip + end - start:
                break
        return bytes(data[skip : skip + end - start])


async def fetch_info(session: aiohttp.ClientSession, file: ModelFile, base: str = HF) -> ModelInfo:
    """Reads a remote file's header without downloading the model."""
    url, most = _url(file, base), min(file.size, MAX_PREFIX)
    data, wanted = bytearray(), FIRST_PREFIX
    while True:
        more = await _read_range(session, url, len(data), min(wanted, most))
        data += more
        try:
            return await asyncio.to_thread(read_info, data, file.size)
        except NeedMore as need:
            if not more or len(data) >= most:
                raise ValueError(f"could not read the header of {file.path}") from None
            wanted = max(need.bytes, 2 * len(data))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def mark_used(path: Path) -> None:
    """Notes that a model is in use, for deciding which one to delete first. Its time of change stays."""
    os.utime(path, ns=(time.time_ns(), path.stat().st_mtime_ns))


async def _matches(path: Path, file: ModelFile) -> bool:
    return path.stat().st_size == file.size and await asyncio.to_thread(sha256_file, path) == file.sha256


async def _fetch_rest(
    session: aiohttp.ClientSession, file: ModelFile, url: str, part: Path,
    progress: Callable[[float], None] | None,
) -> None:
    """Appends what is missing to the .part file, or starts over if the server cannot resume."""
    have = part.stat().st_size if part.exists() else 0
    if have == file.size:
        return
    headers = {"Accept-Encoding": "identity"} | ({"Range": f"bytes={have}-"} if have else {})
    patient = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=60)
    async with session.get(url, headers=headers, timeout=patient) as response:
        if response.status == 429 or response.status >= 500:
            raise ConnectionError(f"the download server is busy (error {response.status})")
        if response.status not in (200, 206):
            raise ValueError(f"The download failed with error {response.status} for {file.path}")
        resumed = response.status == 206 and response.headers.get("Content-Range", "").startswith(f"bytes {have}-")
        if response.status == 206 and not resumed:
            raise ValueError("The download server sent the wrong part of the file")
        have = have if resumed else 0
        with open(part, "ab" if resumed else "wb") as out:
            async for chunk in response.content.iter_chunked(1 << 20):
                have += len(chunk)
                if have > file.size:
                    break
                out.write(chunk)
                if progress:
                    progress(have / file.size)
    if have > file.size:
        part.unlink()
        raise ValueError(f"{file.path} is longer than it should be")


async def download(
    session: aiohttp.ClientSession, file: ModelFile, dest: Path,
    progress: Callable[[float], None] | None = None, base: str = HF,
) -> Path:
    """Fetches a model file and checks it. An interrupted download carries on from where it stopped.

    Raises ConnectionError if cut off (call again to resume) and ValueError if the file is wrong.
    """
    if dest.exists() and await _matches(dest, file):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if part.exists() and part.stat().st_size > file.size:
        part.unlink()
    try:
        await _fetch_rest(session, file, _url(file, base), part, progress)
    except (aiohttp.ClientError, asyncio.TimeoutError) as error:
        raise ConnectionError(f"the download of {file.path} was cut off") from error
    if part.stat().st_size < file.size:
        raise ConnectionError(f"the download of {file.path} was cut off")
    if not await _matches(part, file):
        part.unlink()
        raise ValueError(f"{file.path} did not match its checksum and was deleted")
    os.replace(part, dest)
    return dest


def _warning(file: ModelFile, copies: int, ms: float | None, spills: bool) -> str | None:
    """The one thing most worth knowing before choosing this file."""
    if not copies:
        return "Too big for this pool"
    if copies == 1:
        return "Only one copy fits: chats pause if a machine leaves"
    if spills:
        return "Uses system memory, so replies are slower"
    if ms > COMFORTABLE_MS:
        return "Replies will be slow"
    if file.bits < LOWEST_BITS:
        return "Answers are noticeably worse at this size"
    return None


def _option(machines: list[Machine], file: ModelFile, info: ModelInfo, ctx: int, slots: int) -> Option:
    lines = plan(machines, info, ctx, slots).lines
    ms = lines[0].ms if lines else None
    return Option(
        file, line_bytes(info, ctx, slots), len(lines), ms, lines[0].machines if lines else (),
        warning=_warning(file, len(lines), ms, any(line.spill for line in lines)),
    )


def rate(
    machines: list[Machine], files_with_info: list[tuple[ModelFile, ModelInfo]], ctx: int, slots: int
) -> list[Option]:
    """Each file on this pool, marking the recommended and the fastest one."""
    options = [_option(machines, file, info, ctx, slots) for file, info in files_with_info]
    usable = [o for o in options if o.copies and o.file.bits >= LOWEST_BITS]
    if not usable:
        return options
    best_first = sorted(usable, key=lambda o: (-o.file.bits, -o.file.size))
    recommended = next(
        (o for o in best_first if o.copies >= 2 and o.ms <= COMFORTABLE_MS),
        next((o for o in best_first if o.copies >= 2), best_first[0]),
    )
    fastest = min(usable, key=lambda o: o.ms)
    return [replace(o, recommended=o is recommended, fastest=o is fastest) for o in options]
