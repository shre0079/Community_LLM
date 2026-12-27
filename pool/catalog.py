"""Suggested models, and which file of a model suits this pool."""
import asyncio
import os
import re
from dataclasses import dataclass
from urllib.parse import quote

import aiohttp

from pool.gguf import ModelInfo, NeedMore, read_info

HF = "https://huggingface.co"
FIRST_PREFIX = 2_000_000
MAX_PREFIX = 64_000_000  # no model header is longer than this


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
