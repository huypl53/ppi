import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from fake_server import FakeServer
from real_pi import VERSION, find_pi, run_pi


@pytest.fixture(autouse=True)
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeServer]:
    """Autouse, so that no test can reach a real provider, key, home or browser."""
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
    # `/trace` opens one. A `ppi` process fails to, without a word.
    monkeypatch.setenv("BROWSER", "/nonexistent %s &")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", fake.url)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("ppi._session.RETRY_SECONDS", 0.001)
    yield fake
    fake.close()


@pytest.fixture
def no_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ppi._session.MAX_RETRIES", 0)


@pytest.fixture
def pi(server: FakeServer, tmp_path: Path) -> tuple[Path, Path]:
    found = find_pi()
    if not found:
        pytest.skip(f"no pi {VERSION}: set PPI_TEST_PI to its dist/bundle/cli.js")
    home = tmp_path / "pi"
    home.mkdir()
    assert run_pi(found, home, home, server, "--version").strip() == VERSION
    return found, home
