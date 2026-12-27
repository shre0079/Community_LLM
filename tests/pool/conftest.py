import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def engine_dir() -> Path:
    """Folder with the real llama.cpp programs. Set POOL_ENGINE_DIR to run the tests that need them."""
    folder = os.environ.get("POOL_ENGINE_DIR")
    if not folder or not any(Path(folder).glob("llama-server*")):
        pytest.skip("set POOL_ENGINE_DIR to a llama.cpp folder to run this test")
    return Path(folder)


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory) -> Path:
    from tiny_model import build

    return build(tmp_path_factory.mktemp("model") / "tiny.gguf")
