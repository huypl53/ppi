import subprocess
import sysconfig
from importlib.metadata import version
from pathlib import Path


def test_version(tmp_path: Path) -> None:
    ppi = Path(sysconfig.get_path("scripts"), "ppi")
    result = subprocess.run(
        [ppi, "--version"],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={"HOME": str(tmp_path)},
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"ppi {version('py-pi-agent')}\n"
