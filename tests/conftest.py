import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from fake_server import FakeServer


@pytest.fixture(autouse=True)
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeServer]:
    """Autouse, so that no test can reach a real provider, key or home."""
    home, project, temp = (tmp_path / name for name in ("home", "project", "temp"))
    home.mkdir()
    project.mkdir()
    temp.mkdir()
    # Python remembers its answer, and a `ppi` process looks it up again.
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    monkeypatch.setenv("TMPDIR", str(temp))
    monkeypatch.chdir(project)
    fake = FakeServer()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", fake.url)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    yield fake
    fake.close()
