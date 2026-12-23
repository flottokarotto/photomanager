"""Hilfsfunktionen zum Auffinden externer CLI-Tools (inkl. Windows-WinGet-Fallback)."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

_ALIASES: dict[str, tuple[str, ...]] = {
    "czkawka_cli": ("czkawka_cli", "windows_czkawka_cli"),
    "exiftool": ("exiftool", "ExifTool"),
    "ffprobe": ("ffprobe",),
}


def find_executable(name: str, custom_path: str | None = None) -> str | None:
    """Sucht eine ausführbare Datei über Custom-Pfad, PATH und übliche WinGet-Ordner."""
    if custom_path:
        found = shutil.which(custom_path)
        if found:
            return found
        candidate = Path(custom_path)
        if candidate.is_file():
            return str(candidate)
        return None

    candidates = _ALIASES.get(name, (name,))
    for cand in candidates:
        found = shutil.which(cand)
        if found:
            return found

    if os.name == "nt":
        search_dirs: list[Path] = []
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            lad = Path(local_app_data)
            search_dirs.append(lad / "Microsoft" / "WinGet" / "Links")
            if name == "exiftool":
                search_dirs.append(lad / "Programs" / "ExifTool")
        program_files = os.environ.get("ProgramFiles")
        if program_files and name == "exiftool":
            search_dirs.append(Path(program_files) / "ExifTool")

        for directory in search_dirs:
            if not directory.is_dir():
                continue
            for cand in candidates:
                exe = directory / f"{cand}.exe"
                if exe.is_file():
                    return str(exe)
    elif sys.platform == "darwin":
        for directory in (Path("/opt/homebrew/bin"), Path("/usr/local/bin")):
            if not directory.is_dir():
                continue
            for cand in candidates:
                exe = directory / cand
                if exe.is_file() and os.access(exe, os.X_OK):
                    return str(exe)

    return None
