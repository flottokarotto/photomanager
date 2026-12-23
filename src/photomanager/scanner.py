"""Rekursiver Multi-Ordner-Scanner für Bilder und Videos."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from pathlib import Path

from photomanager.models import MediaFile, MediaType

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".jpe",
        ".jfif",
        ".jxl",
        ".png",
        ".gif",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp",
        ".heic",
        ".heif",
        ".avif",
        ".dng",
        ".cr2",
        ".cr3",
        ".nef",
        ".arw",
        ".orf",
        ".rw2",
        ".raf",
        ".pef",
        ".srw",
    }
)

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".mp4",
        ".mov",
        ".qt",
        ".m4v",
        ".avi",
        ".mkv",
        ".wmv",
        ".flv",
        ".webm",
        ".3gp",
        ".3g2",
        ".mts",
        ".m2t",
        ".m2ts",
        ".mpg",
        ".mpeg",
        ".ogv",
        ".vob",
        ".ts",
    }
)

IGNORED_FILENAMES: frozenset[str] = frozenset(
    {
        ".ds_store",
        "thumbs.db",
        "desktop.ini",
    }
)

LIVE_PHOTO_DOUBLE_SUFFIXES: tuple[str, ...] = (
    ".heic.qt",
    ".heif.qt",
    ".jpg.qt",
    ".jpeg.qt",
    ".heic.mov",
    ".heif.mov",
)


def is_live_photo_clip(path: Path, sibling_image_stems: set[str] | None = None) -> bool:
    """Return True for Apple/iOS Live Photo motion clips (double suffix or companion .mov/.qt)."""
    name_lower = path.name.lower()
    if name_lower.endswith(LIVE_PHOTO_DOUBLE_SUFFIXES):
        return True
    if sibling_image_stems and path.suffix.lower() in {".mov", ".qt"}:
        if path.stem.lower() in sibling_image_stems:
            return True
    return False


def _normalize_ext_set(exts: Iterable[str] | None) -> set[str] | None:
    if exts is None:
        return None
    normalized: set[str] = set()
    for ext in exts:
        cleaned = ext.strip().lower()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = "." + cleaned
        normalized.add(cleaned)
    return normalized


def _is_junk_file(filename: str) -> bool:
    if filename.startswith("._"):
        return True
    return filename.lower() in IGNORED_FILENAMES


def _is_same_or_inside(candidate: Path, root: Path) -> bool:
    cand_norm = os.path.normcase(str(candidate))
    root_norm = os.path.normcase(str(root))
    if cand_norm == root_norm:
        return True
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return cand_norm.startswith(root_norm.rstrip(os.sep) + os.sep)


def classify_media_type(path: Path) -> MediaType | None:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return MediaType.IMAGE
    if ext in VIDEO_EXTENSIONS:
        return MediaType.VIDEO
    return None


def scan_sources(
    sources: Sequence[Path],
    dest: Path,
    include_ext: Iterable[str] | None = None,
    exclude_ext: Iterable[str] | None = None,
    follow_symlinks: bool = False,
    exclude_dest: bool = True,
    exclude_dir_names: Iterable[str] | None = None,
    skip_live_photos: bool = True,
) -> tuple[list[MediaFile], int]:
    """Scannt mehrere Quellordner rekursiv nach Bildern und Videos.

    Gibt `(media_files, ignored_count)` in deterministischer Reihenfolge zurück.
    Früher angegebene Quellordner behalten Priorität bei Duplikaten.
    """
    include_set = _normalize_ext_set(include_ext)
    exclude_set = _normalize_ext_set(exclude_ext) or set()
    excluded_names = {n.strip().lower() for n in (exclude_dir_names or ()) if n.strip()}

    dest_resolved = dest.resolve()
    visited_files: set[str] = set()
    media_files: list[MediaFile] = []
    ignored_count = 0

    for raw_source in sources:
        source_path = Path(raw_source)
        if not source_path.exists():
            raise ValueError(f"Source directory does not exist: {source_path}")
        if not source_path.is_dir():
            raise ValueError(f"Source path is not a directory: {source_path}")

        source_resolved = source_path.resolve()
        visited_dirs: set[tuple[int, int]] = set()
        if follow_symlinks:
            try:
                st = os.stat(source_resolved)
                visited_dirs.add((st.st_dev, st.st_ino))
            except OSError:
                pass

        for dirpath, dirnames, filenames in os.walk(
            source_resolved, topdown=True, followlinks=follow_symlinks
        ):
            current_dir = Path(dirpath)
            if exclude_dest and _is_same_or_inside(current_dir.resolve(), dest_resolved):
                dirnames[:] = []
                continue

            # Deterministische Reihenfolge und Schutz vor Zielordner-Selbstimport / Symlink-Zyklen
            filtered_dirs: list[str] = []
            for dname in sorted(dirnames, key=lambda s: s.lower()):
                if dname.lower() in excluded_names:
                    continue
                sub_path = current_dir / dname
                try:
                    sub_resolved = sub_path.resolve()
                except OSError:
                    continue
                if exclude_dest and _is_same_or_inside(sub_resolved, dest_resolved):
                    continue
                if follow_symlinks:
                    try:
                        st = os.stat(sub_resolved)
                        dir_key = (st.st_dev, st.st_ino)
                    except OSError:
                        continue
                    if dir_key in visited_dirs:
                        continue
                    visited_dirs.add(dir_key)
                filtered_dirs.append(dname)
            dirnames[:] = filtered_dirs

            sibling_image_stems: set[str] = set()
            if skip_live_photos:
                sibling_image_stems = {
                    Path(fn).stem.lower()
                    for fn in filenames
                    if not _is_junk_file(fn) and Path(fn).suffix.lower() in IMAGE_EXTENSIONS
                }

            for fname in sorted(filenames, key=lambda s: s.lower()):
                if _is_junk_file(fname):
                    ignored_count += 1
                    continue

                fpath = current_dir / fname
                if skip_live_photos and is_live_photo_clip(fpath, sibling_image_stems):
                    ignored_count += 1
                    continue
                try:
                    real_key = os.path.normcase(os.path.realpath(fpath))
                except OSError:
                    ignored_count += 1
                    continue

                if real_key in visited_files:
                    continue

                ext = fpath.suffix.lower()
                if include_set is not None and ext not in include_set:
                    ignored_count += 1
                    continue
                if ext in exclude_set:
                    ignored_count += 1
                    continue

                media_type = classify_media_type(fpath)
                if media_type is None:
                    ignored_count += 1
                    continue

                try:
                    st = fpath.stat()
                except OSError:
                    ignored_count += 1
                    continue

                if not fpath.is_file():
                    ignored_count += 1
                    continue

                visited_files.add(real_key)
                media_files.append(
                    MediaFile(
                        source_path=fpath,
                        media_type=media_type,
                        size=st.st_size,
                        mtime=st.st_mtime,
                    )
                )

    return media_files, ignored_count
