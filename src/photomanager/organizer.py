"""Pfad-Vorlagen, Dateinamen-Bereinigung, Kollisionsschutz und atomarer Dateitransfer."""

from __future__ import annotations

import errno
import os
import re
import shutil
from collections.abc import Sequence
from pathlib import Path

from photomanager.hashing import CHUNK_SIZE, compute_sha256
from photomanager.models import CollisionStyle, MediaFile, TransferMode

STRUCTURE_PRESETS: dict[str, str] = {
    "YYYY/MM": "{year}/{month}",
    "YYYY/MM/DD": "{year}/{month}/{day}",
    "YYYY/MM/type": "{year}/{month}/{type}",
    "type/YYYY/MM": "{type}/{year}/{month}",
    "type/YYYY/MM/DD": "{type}/{year}/{month}/{day}",
}

_INVALID_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def sanitize_component(name: str, fallback: str = "unnamed") -> str:
    """Bereinigt eine einzelne Pfadkomponente für Windows, macOS und Linux."""
    cleaned = _INVALID_CHARS_RE.sub("_", name)
    cleaned = cleaned.strip().rstrip(".")
    if not cleaned:
        return fallback

    stem_upper = cleaned.split(".", 1)[0].upper()
    if stem_upper in _WINDOWS_RESERVED:
        cleaned = "_" + cleaned

    return cleaned


def resolve_structure_template(structure: str) -> str:
    return STRUCTURE_PRESETS.get(structure, structure)


def render_target_dir(
    dest: Path,
    media: MediaFile,
    structure: str,
    type_override: str | None = None,
) -> Path:
    """Erzeugt den Ziel-Unterordner basierend auf Struktur-Preset oder Template."""
    template = resolve_structure_template(structure)
    ext_clean = media.source_path.suffix.lstrip(".").lower() or "noext"
    camera_clean = sanitize_component(media.camera, fallback="Unknown_Camera") if media.camera else "Unknown_Camera"
    safe_type = sanitize_component(type_override, fallback=media.media_type.value) if type_override else media.media_type.value

    if media.taken_at is None:
        if type_override or "{type}" in template:
            return dest / safe_type / "Unknown_Date"
        return dest / "Unknown_Date"

    tokens = {
        "year": f"{media.taken_at.year:04d}",
        "month": f"{media.taken_at.month:02d}",
        "day": f"{media.taken_at.day:02d}",
        "type": safe_type,
        "camera": camera_clean,
        "ext": sanitize_component(ext_clean, fallback="noext"),
    }
    try:
        rendered = template.format(**tokens)
    except KeyError as exc:
        raise ValueError(
            f"Unknown placeholder in --structure '{structure}': {exc}"
        ) from exc

    parts = [
        sanitize_component(part)
        for part in re.split(r"[/\\]+", rendered)
        if part and part not in (".", "..")
    ]
    result = dest / safe_type if (type_override and "{type}" not in template) else dest
    for part in parts:
        result = result / part
    return result


def build_filename(
    media: MediaFile,
    rename_pattern: str | None = None,
    lowercase_ext: bool = False,
) -> str:
    """Erzeugt den bereinigten Zieldateinamen (optional nach Umbenennungs-Muster)."""
    raw_ext = media.source_path.suffix
    ext = raw_ext.lower() if lowercase_ext else raw_ext
    stem_clean = sanitize_component(media.source_path.stem, fallback="file")

    if not rename_pattern:
        return f"{stem_clean}{ext}"

    if media.taken_at is not None:
        date_tok = media.taken_at.strftime("%Y%m%d")
        time_tok = media.taken_at.strftime("%H%M%S")
    else:
        date_tok = "unknown"
        time_tok = "000000"

    camera_tok = sanitize_component(media.camera, fallback="Unknown") if media.camera else "Unknown"
    try:
        new_stem = rename_pattern.format(
            date=date_tok,
            time=time_tok,
            stem=stem_clean,
            camera=camera_tok,
        )
    except KeyError as exc:
        raise ValueError(
            f"Unknown placeholder in --rename-pattern '{rename_pattern}': {exc}"
        ) from exc

    return f"{sanitize_component(new_stem, fallback=stem_clean)}{ext}"


def _ensure_sha256(media: MediaFile) -> str:
    if media.sha256 is None:
        media.sha256 = compute_sha256(media.source_path)
    return media.sha256


class CollisionRegistry:
    """Case-insensitive Reservierungstabelle zum strikten Kollisionsschutz."""

    def __init__(self) -> None:
        self._reserved: set[str] = set()
        self._sha_cache: dict[str, str] = {}

    @staticmethod
    def key(path: Path) -> str:
        """Case-insensitiver Schlüssel, auch für Dateien die noch nicht existieren."""
        return os.path.normcase(str(path.resolve())).lower()

    def _is_identical_existing(self, media: MediaFile, existing: Path) -> bool:
        try:
            st = existing.stat()
        except OSError:
            return False
        if not existing.is_file() or st.st_size != media.size:
            return False
        ekey = self.key(existing)
        existing_sha = self._sha_cache.get(ekey)
        if existing_sha is None:
            try:
                existing_sha = compute_sha256(existing)
            except OSError:
                return False
            self._sha_cache[ekey] = existing_sha
        return _ensure_sha256(media) == existing_sha

    def _candidate_exists_on_disk(self, candidate: Path) -> bool:
        try:
            return candidate.exists()
        except OSError:
            return False

    def resolve_target(
        self,
        media: MediaFile,
        desired_path: Path,
        style: CollisionStyle = CollisionStyle.COUNTER,
        force_rename: bool = False,
        allow_duplicate_skip: bool = True,
    ) -> tuple[Path | None, bool, Path | None]:
        """Reserviert einen freien Zielpfad.

        Rückgabe: `(final_path, was_collision_renamed, duplicate_of_existing_path)`.
        Existiert am gewünschten Pfad bereits eine byte-identische Datei und ist
        `allow_duplicate_skip=True`, wird `(None, False, existing_path)` zurückgegeben.
        """
        parent = desired_path.parent
        stem = desired_path.stem
        ext = desired_path.suffix

        if not force_rename:
            dkey = self.key(desired_path)
            exists_disk = self._candidate_exists_on_disk(desired_path)
            if allow_duplicate_skip and exists_disk and self._is_identical_existing(media, desired_path):
                return None, False, desired_path
            if dkey not in self._reserved and not exists_disk:
                self._reserved.add(dkey)
                return desired_path, False, None

        if style == CollisionStyle.HASH:
            sha8 = _ensure_sha256(media)[:8]
            first = parent / f"{stem}_{sha8}{ext}"
            fkey = self.key(first)
            exists_disk = self._candidate_exists_on_disk(first)
            if allow_duplicate_skip and exists_disk and self._is_identical_existing(media, first):
                return None, False, first
            if fkey not in self._reserved and not exists_disk:
                self._reserved.add(fkey)
                return first, True, None

            counter = 1
            while True:
                cand = parent / f"{stem}_{sha8}_{counter}{ext}"
                ckey = self.key(cand)
                exists_disk = self._candidate_exists_on_disk(cand)
                if allow_duplicate_skip and exists_disk and self._is_identical_existing(media, cand):
                    return None, False, cand
                if ckey not in self._reserved and not exists_disk:
                    self._reserved.add(ckey)
                    return cand, True, None
                counter += 1

        counter = 1
        while True:
            cand = parent / f"{stem}_{counter}{ext}"
            ckey = self.key(cand)
            exists_disk = self._candidate_exists_on_disk(cand)
            if allow_duplicate_skip and exists_disk and self._is_identical_existing(media, cand):
                return None, False, cand
            if ckey not in self._reserved and not exists_disk:
                self._reserved.add(ckey)
                return cand, True, None
            counter += 1


def _atomic_copy(src: Path, dest: Path) -> None:
    """Kopiert `src` atomar nach `dest` mit `O_CREAT | O_EXCL` (überschreibt nie)."""
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    fd = os.open(dest, flags, 0o666)
    created = True
    try:
        with os.fdopen(fd, "wb") as dst_fh, src.open("rb") as src_fh:
            created = True
            while True:
                chunk = src_fh.read(CHUNK_SIZE)
                if not chunk:
                    break
                dst_fh.write(chunk)
    except Exception:
        if created:
            try:
                dest.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    try:
        shutil.copystat(src, dest)
    except OSError:
        pass


def transfer_file(
    src: Path,
    dest: Path,
    mode: TransferMode,
    registry: CollisionRegistry,
    media: MediaFile,
    style: CollisionStyle = CollisionStyle.COUNTER,
    allow_duplicate_skip: bool = True,
) -> tuple[Path | None, bool, Path | None]:
    """Überträgt `src` atomar und ohne jemals eine bestehende Datei zu überschreiben.

    Rückgabe: `(final_path, was_collision_renamed, duplicate_of_existing)`.
    """
    current_dest = dest
    collision_renamed = False
    max_retries = 1000

    for _attempt in range(max_retries):
        current_dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            if mode == TransferMode.COPY:
                _atomic_copy(src, current_dest)
                return current_dest, collision_renamed, None

            if mode == TransferMode.HARDLINK:
                os.link(src, current_dest)
                return current_dest, collision_renamed, None

            if mode == TransferMode.MOVE:
                try:
                    os.link(src, current_dest)
                except FileExistsError:
                    raise
                except OSError as exc:
                    # Cross-Device oder FS ohne Hardlink-Support -> atomare Kopie + Größenprüfung + Unlink
                    if exc.errno in (errno.EXDEV, errno.EPERM, errno.ENOTSUP, getattr(errno, "EACCES", -1)) or True:
                        _atomic_copy(src, current_dest)
                        if current_dest.stat().st_size != src.stat().st_size:
                            try:
                                current_dest.unlink(missing_ok=True)
                            except OSError:
                                pass
                            raise OSError(
                                f"Post-copy size verification failed for {current_dest}"
                            ) from exc
                os.unlink(src)
                return current_dest, collision_renamed, None

            raise ValueError(f"Unknown transfer mode: {mode}")
        except FileExistsError:
            # Race Condition: Pfad wurde inzwischen von außen angelegt -> neu auflösen
            resolved, renamed, dup_of = registry.resolve_target(
                media,
                dest,
                style=style,
                force_rename=True,
                allow_duplicate_skip=allow_duplicate_skip,
            )
            if dup_of is not None or resolved is None:
                return None, False, dup_of
            current_dest = resolved
            collision_renamed = collision_renamed or renamed

    raise RuntimeError(f"Could not find a free destination path for {src} after {max_retries} attempts.")


def _is_same_or_under(path_norm: str, base_norm: str) -> bool:
    if path_norm == base_norm:
        return True
    prefix = base_norm.rstrip(os.sep) + os.sep
    return path_norm.startswith(prefix)


def remove_empty_directories(
    roots: Sequence[Path],
    dest: Path | None = None,
    exclude_dest: bool = True,
    excluded_dir_names: set[str] | None = None,
    dry_run: bool = False,
    planned_removed_files: set[str] | None = None,
) -> list[Path]:
    """Entfernt leere Unterverzeichnisse (bottom-up).

    Schützt Quell-Wurzelordner, den Zielordner sowie optionale Ausschlussnamen.
    Im `dry_run` werden Ordner gemeldet, die nach den geplanten Moves/Löschungen leer wären.
    """
    excluded_lower = {n.strip().lower() for n in (excluded_dir_names or set()) if n.strip()}
    planned_files = planned_removed_files or set()
    root_keys: set[str] = set()
    resolved_roots: list[Path] = []
    for r in roots:
        try:
            rr = Path(r).resolve()
        except OSError:
            continue
        if not rr.is_dir():
            continue
        key = os.path.normcase(os.path.realpath(rr))
        if key not in root_keys:
            root_keys.add(key)
            resolved_roots.append(rr)

    dest_norm: str | None = None
    if dest is not None:
        try:
            dest_norm = os.path.normcase(os.path.realpath(dest.resolve()))
        except OSError:
            dest_norm = None

    removed: list[Path] = []
    removed_keys: set[str] = set()

    for root in resolved_roots:
        for dirpath, _dirnames, _filenames in os.walk(root, topdown=False):
            current = Path(dirpath)
            try:
                cur_key = os.path.normcase(os.path.realpath(current))
            except OSError:
                continue

            if cur_key in root_keys or cur_key in removed_keys:
                continue
            if dest_norm is not None:
                if cur_key == dest_norm:
                    continue
                if exclude_dest and _is_same_or_under(cur_key, dest_norm):
                    continue

            if excluded_lower:
                try:
                    rel_parts = current.relative_to(root).parts
                except ValueError:
                    rel_parts = current.parts
                if any(part.lower() in excluded_lower for part in rel_parts):
                    continue

            if dry_run:
                try:
                    entries = list(current.iterdir())
                except OSError:
                    continue
                all_gone = True
                for entry in entries:
                    try:
                        ekey = os.path.normcase(os.path.realpath(entry))
                    except OSError:
                        all_gone = False
                        break
                    if entry.is_dir():
                        if ekey not in removed_keys:
                            all_gone = False
                            break
                    else:
                        if ekey not in planned_files:
                            all_gone = False
                            break
                if all_gone:
                    removed_keys.add(cur_key)
                    removed.append(current)
            else:
                try:
                    if not any(current.iterdir()):
                        current.rmdir()
                        removed_keys.add(cur_key)
                        removed.append(current)
                except OSError:
                    continue

    return removed
