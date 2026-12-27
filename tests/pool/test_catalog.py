import hashlib
import os

import aiohttp
import pytest
from aiohttp import web

from pool import catalog
from pool.catalog import SUGGESTED, ModelFile, download, fetch_info, list_files, rate, sha256_file
from pool.gguf import ModelInfo, read_file
from pool.planner import Device, Machine, line_bytes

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
        self.busy: list[int] = []  # statuses to answer with before the real answer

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
        if self.busy:
            return web.Response(status=self.busy.pop(0))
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


def remote(hub: Hub, path: str, data: bytes) -> ModelFile:
    sha = hub.add(path, data)
    return ModelFile(REPO, SHA, path, len(data), sha, "Q8_0", 8, "Near original")


@pytest.fixture(scope="module")
def tiny(tiny_model):
    return tiny_model.read_bytes()


@pytest.mark.parametrize("ignore_range", [False, True])
@pytest.mark.parametrize("first", [100, 2_000_000])
async def test_reads_a_header_without_the_whole_file(hub, session, monkeypatch, tiny_model, tiny, ignore_range, first):
    monkeypatch.setattr(catalog, "FIRST_PREFIX", first)
    hub.ignore_range = ignore_range
    file = remote(hub, "my models/M-Q8_0.gguf", tiny)
    assert await fetch_info(session, file, hub.base) == read_file(tiny_model)
    assert all(r and r.startswith("bytes=") for r in hub.ranges)
    assert len(hub.ranges) == 1 if first > 100 else len(hub.ranges) > 1
    assert max(int(r.split("-")[1]) for r in hub.ranges) < 3_000_000


async def test_header_that_is_too_long_or_damaged_is_refused(hub, session, monkeypatch, tiny):
    with pytest.raises(ValueError):
        await fetch_info(session, remote(hub, "junk.gguf", b"not a model" * 100), hub.base)
    with pytest.raises(ValueError):
        await fetch_info(session, remote(hub, "cut.gguf", tiny[:5000]), hub.base)
    monkeypatch.setattr(catalog, "MAX_PREFIX", 4000)
    with pytest.raises(ValueError):
        await fetch_info(session, remote(hub, "long.gguf", tiny[:100_000]), hub.base)


DATA = bytes(range(256)) * 20_000  # 5 MB


async def test_downloads_and_checks_a_file(hub, session, tmp_path):
    file = remote(hub, "M-Q8_0.gguf", DATA)
    seen, dest = [], tmp_path / "models" / "m.gguf"
    assert await download(session, file, dest, seen.append, hub.base) == dest
    assert dest.read_bytes() == DATA and sha256_file(dest) == file.sha256
    assert seen == sorted(seen) and seen[-1] == 1
    assert list(dest.parent.iterdir()) == [dest]
    await download(session, file, dest, base=hub.base)
    assert len(hub.ranges) == 1  # already there: nothing is fetched again


@pytest.mark.parametrize("ignore_range", [False, True])
async def test_an_interrupted_download_resumes(hub, session, tmp_path, ignore_range):
    file = remote(hub, "M-Q8_0.gguf", DATA)
    dest = tmp_path / "m.gguf"
    hub.cut_after = 2_000_000
    with pytest.raises(ConnectionError):
        await download(session, file, dest, base=hub.base)
    have = (tmp_path / "m.gguf.part").stat().st_size
    assert 0 < have <= 2_000_000 and not dest.exists()
    hub.ignore_range = ignore_range
    await download(session, file, dest, base=hub.base)
    assert dest.read_bytes() == DATA and hub.ranges[-1] == f"bytes={have}-"


@pytest.mark.parametrize("served", [DATA[:-1] + b"!", DATA + b"extra"])
async def test_a_wrong_file_is_deleted(hub, session, tmp_path, served):
    file = remote(hub, "M-Q8_0.gguf", DATA)
    hub.files[file.path] = served
    with pytest.raises(ValueError):
        await download(session, file, tmp_path / "m.gguf", base=hub.base)
    assert list(tmp_path.iterdir()) == []


async def test_a_busy_server_is_worth_another_try_and_a_missing_file_is_not(hub, session, tmp_path):
    sha = hub.add("M-Q8_0.gguf", b"x" * 1000)
    file, dest = ModelFile(REPO, SHA, "M-Q8_0.gguf", 1000, sha, "Q8_0", 8.0, ""), tmp_path / "m.gguf"
    for status in (429, 500, 503):
        hub.busy = [status]
        with pytest.raises(ConnectionError):
            await download(session, file, dest, base=hub.base)
    hub.busy = [404]
    with pytest.raises(Exception) as caught:
        await download(session, file, dest, base=hub.base)
    assert not isinstance(caught.value, ConnectionError)
    assert await download(session, file, dest, base=hub.base) == dest


def test_using_a_model_does_not_make_it_look_changed(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(b"x")
    os.utime(path, (1000, 2000))
    catalog.mark_used(path)
    assert path.stat().st_atime > 10**9 and path.stat().st_mtime == 2000


async def test_a_stale_file_is_replaced(hub, session, tmp_path):
    file = remote(hub, "M-Q8_0.gguf", DATA)
    (tmp_path / "m.gguf").write_bytes(b"old")
    (tmp_path / "m.gguf.part").write_bytes(DATA + b"too long")
    await download(session, file, tmp_path / "m.gguf", base=hub.base)
    assert (tmp_path / "m.gguf").read_bytes() == DATA


GB = 10**9


def quant(bits: int, gb: float) -> tuple[ModelFile, ModelInfo]:
    size = int(gb * GB)
    info = ModelInfo(
        arch="llama", name="m", layers=40, hidden=4096, context=32768, vocab=1000,
        layer_bytes=(size // 40,) * 40, expert_bytes=(0,) * 40, input_bytes=0, output_bytes=0,
        kv_per_token=(0,) * 40, experts=0, experts_used=0, file_bytes=size, chat_template=True,
    )
    return ModelFile(REPO, SHA, f"Q{bits}.gguf", size, "0" * 64, f"Q{bits}", bits, ""), info


def cards(*gb: float, bandwidth: float = 500) -> list[Machine]:
    return [
        Machine(f"m{i}", f"m{i}", (Device("g", "cuda", int(g * GB), int(g * GB), bandwidth),), 0, 60)
        for i, g in enumerate(gb)
    ]


FILES = [quant(8, 20), quant(6, 14), quant(4, 10), quant(3, 7)]


def marked(options, mark: str) -> list[str]:
    return [o.file.quant for o in options if getattr(o, mark)]


def test_recommends_the_best_quality_that_fits_twice():
    options = rate(cards(17, 17), FILES, 8192, 2)
    assert [o.file.quant for o in options] == ["Q8", "Q6", "Q4", "Q3"]
    assert [o.copies for o in options] == [1, 2, 2, 2]
    assert marked(options, "recommended") == ["Q6"] and marked(options, "fastest") == ["Q4"]
    q6 = options[1]
    assert q6.need == line_bytes(FILES[1][1], 8192, 2) and len(q6.machines) == 1 and q6.ms > 0
    assert options[0].warning.startswith("Only one copy fits") and len(options[0].machines) == 2
    assert q6.warning is None and "worse" in options[3].warning


def test_prefers_a_comfortable_speed_over_quality():
    options = rate(cards(28, 28, bandwidth=300), FILES, 8192, 2)
    assert [o.copies for o in options] == [2, 2, 2, 2]
    assert marked(options, "recommended") == ["Q4"]  # Q6 and Q8 would be under 15 tokens a second
    assert options[0].warning == "Replies will be slow"


def test_settles_for_slow_or_for_one_copy():
    assert marked(rate(cards(28, 28, bandwidth=20), FILES, 8192, 2), "recommended") == ["Q8"]
    assert marked(rate(cards(17), FILES, 8192, 2), "recommended") == ["Q6"]


def test_files_that_do_not_fit_and_never_below_four_bits():
    options = rate(cards(9), FILES, 8192, 2)
    assert [(o.copies, o.ms is None, o.machines) for o in options[:3]] == [(0, True, ())] * 3
    assert options[0].warning == "Too big for this pool"
    assert not marked(options, "recommended") and not marked(options, "fastest")
    assert rate([], [], 8192, 2) == []
