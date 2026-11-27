"""Google Drive artifact sync helper (`gdrive-cli` wrapper with graceful fallback on Colab)."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess


def gdrive_available() -> bool:
    cli = Path.home() / ".local" / "bin" / "gdrive-cli"
    return cli.exists() or shutil.which("gdrive-cli") is not None


def gdrive_push(local_path: Path, remote_subpath: str, delete_local: bool = False) -> bool:
    cli = str(Path.home() / ".local" / "bin" / "gdrive-cli")
    if not Path(cli).exists():
        found = shutil.which("gdrive-cli")
        if not found:
            return False
        cli = found
    cmd = [cli, "push", str(local_path), remote_subpath]
    if delete_local:
        cmd.append("--delete-local")
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return res.returncode == 0
