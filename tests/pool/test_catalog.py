import hashlib

import aiohttp
import pytest
from aiohttp import web

from pool.catalog import SUGGESTED, list_files

REPO = "someone/Model-GGUF"
SHA = "a" * 40


class Hub:
    """A local stand-in for Hugging Face."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.listed: list[dict] = []
        self.ranges: list[str | None] = []
        self.ignore_range = False
        self.cut_after: int | None = None
        self.page = 2

    def add(self, path: str, data: bytes) -> str:
        self.files[path] = data
        sha = hashlib.sha256(data).hexdigest()
        self.listed.append({"type": "file", "path": path, "size": len(data), "lfs": {"oid": sha, "size": len(data)}})
        return sha

    async def model(self, request):
        return web.json_response({"sha": SHA})

    async def tree(self, request):
        start = int(request.query.get("cursor", 0))
        headers = {}
        if start + self.page < len(self.listed):
            url = request.url.update_query(cursor=start + self.page)
            headers["Link"] = f'<{url}>; rel="next"'
        return web.json_response(self.listed[start : start + self.page], headers=headers)

    async def resolve(self, request):
        data = self.files[request.match_info["path"]]
        wanted = request.headers.get("Range")
        self.ranges.append(wanted)
        status, headers, start = 200, {}, 0
        if wanted and not self.ignore_range:
            first, last = wanted.removeprefix("bytes=").split("-")
            start = int(first)
            if start >= len(data):
                return web.Response(status=416)
            end = min(int(last) if last else len(data) - 1, len(data) - 1)
            status, headers = 206, {"Content-Range": f"bytes {start}-{end}/{len(data)}"}
            data = data[: end + 1]
        body = data[start:]
        response = web.StreamResponse(status=status, headers=headers)
        response.content_length = len(body)
        await response.prepare(request)
        if self.cut_after is not None:
            await response.write(body[: self.cut_after])
            self.cut_after = None
            request.transport.close()
            return response
        try:
            await response.write(body)
        except ConnectionError:
            pass  # the client stopped reading once it had what it wanted
        return response


@pytest.fixture
async def hub():
    hub = Hub()
    app = web.Application()
    app.router.add_get(f"/api/models/{REPO}", hub.model)
    app.router.add_get(f"/api/models/{REPO}/tree/{SHA}", hub.tree)
    app.router.add_get(f"/{REPO}/resolve/{SHA}/{{path:.+}}", hub.resolve)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    hub.base = f"http://127.0.0.1:{runner.addresses[0][1]}"
    yield hub
    await runner.cleanup()


@pytest.fixture
async def session():
    async with aiohttp.ClientSession() as s:
        yield s


def test_suggestions():
    assert [s.repo.split("/")[1] for s in SUGGESTED] == [
        "Qwen_Qwen3.6-35B-A3B-GGUF", "Qwen_Qwen3.6-27B-GGUF", "Qwen_Qwen3.5-9B-GGUF"
    ]
    assert {s.kind for s in SUGGESTED} == {"mixture", "dense"}


async def test_lists_model_files_biggest_first_across_pages(hub, session):
    hub.add("M-Q4_K_M.gguf", bytes(400))
    sha = hub.add("big/M-Q8_0.gguf", bytes(800))
    hub.add("M-IQ4_XS.gguf", bytes(390))
    hub.add("M-Q6_K_L.gguf", bytes(600))
    hub.add("M-bf16.gguf", bytes(1600))
    hub.add("M-Q3_K_S.gguf", bytes(300))
    hub.add("M-IQ2_XXS.gguf", bytes(200))
    files = await list_files(session, REPO, hub.base)
    assert [(f.quant, f.bits, f.quality) for f in files] == [
        ("BF16", 16, "Near original"), ("Q8_0", 8, "Near original"), ("Q6_K_L", 6, "Excellent"),
        ("Q4_K_M", 4, "Good"), ("IQ4_XS", 4, "Good"), ("Q3_K_S", 3, "Visible loss"), ("IQ2_XXS", 2, "Poor"),
    ]
    q8 = files[1]
    assert (q8.repo, q8.revision, q8.path, q8.size, q8.sha256) == (REPO, SHA, "big/M-Q8_0.gguf", 800, sha)


async def test_skips_files_that_are_not_a_whole_model(hub, session):
    for name in ("README.md", "mmproj-M-f16.gguf", "M-imatrix.gguf", "M-Q8_0-00001-of-00002.gguf",
                 "mtp-M-Q4_0.gguf", "M-draft-Q4_0.gguf", "MTP/M-Q4_0.gguf", "M-unknown.gguf"):
        hub.add(name, b"x")
    hub.listed.append({"type": "file", "path": "M-Q5_K.gguf", "size": 5})
    hub.listed.append({"type": "directory", "path": "Q5_K.gguf", "size": 0})
    assert await list_files(session, REPO, hub.base) == []


async def test_base_address_can_come_from_the_environment(hub, session, monkeypatch):
    hub.add("M-Q4_K_M.gguf", bytes(4))
    monkeypatch.setenv("POOL_HF_BASE", hub.base)
    assert len(await list_files(session, REPO)) == 1


async def test_unknown_or_malformed_repository(hub, session):
    for repo in ("nobody/nothing", "../etc", "a/b?c", "justaname"):
        with pytest.raises(ValueError):
            await list_files(session, repo, hub.base)
