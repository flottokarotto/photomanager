"""Zweistufige exakte Duplikaterkennung (czkawka_cli dup oder multithreaded SHA-256)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import warnings
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from photomanager.models import ActionType, MediaFile, PlanItem
from photomanager.tools import find_executable

CHUNK_SIZE = 1024 * 1024  # 1 MiB
PARTIAL_SIZE = 64 * 1024  # 64 KiB
_HASH_WORKERS = min(8, max(2, os.cpu_count() or 4))


def compute_partial_hash(path: Path, size: int | None = None) -> str:
    """Berechnet einen schnellen SHA-256 aus Größe sowie den ersten und letzten 64 KiB."""
    if size is None:
        size = path.stat().st_size

    hasher = hashlib.sha256()
    hasher.update(size.to_bytes(8, "big", signed=False))

    with path.open("rb") as fh:
        if size <= PARTIAL_SIZE * 2:
            while True:
                chunk = fh.read(CHUNK_SIZE)
                if not chunk:
                    break
                hasher.update(chunk)
        else:
            hasher.update(fh.read(PARTIAL_SIZE))
            fh.seek(size - PARTIAL_SIZE)
            hasher.update(fh.read(PARTIAL_SIZE))

    return hasher.hexdigest()


def compute_sha256(path: Path) -> str:
    """Berechnet den vollständigen SHA-256-Hash einer Datei per Streaming."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


class DestinationIndex:
    """Index bereits im Zielordner vorhandener Dateien für Idempotenz-Checks."""

    def __init__(self) -> None:
        self._by_size: dict[int, list[Path]] = defaultdict(list)
        self._partial_cache: dict[str, str] = {}
        self._sha256_cache: dict[str, str] = {}

    @staticmethod
    def _key(path: Path) -> str:
        return os.path.normcase(os.path.realpath(path))

    @classmethod
    def build(cls, dest: Path) -> DestinationIndex:
        index = cls()
        if not dest.exists() or not dest.is_dir():
            return index

        for dirpath, _dirnames, filenames in os.walk(dest):
            current = Path(dirpath)
            for fname in sorted(filenames, key=lambda s: s.lower()):
                fpath = current / fname
                try:
                    st = fpath.stat()
                except OSError:
                    continue
                if fpath.is_file():
                    index._by_size[st.st_size].append(fpath)
        return index

    def _get_partial(self, path: Path, size: int) -> str:
        key = self._key(path)
        cached = self._partial_cache.get(key)
        if cached is None:
            cached = compute_partial_hash(path, size)
            self._partial_cache[key] = cached
        return cached

    def _get_sha256(self, path: Path) -> str:
        key = self._key(path)
        cached = self._sha256_cache.get(key)
        if cached is None:
            cached = compute_sha256(path)
            self._sha256_cache[key] = cached
        return cached

    def has_candidates(self, size: int) -> bool:
        return bool(self._by_size.get(size))

    def find_duplicate(
        self,
        size: int,
        partial_hash_cb: Callable[[], str],
        sha256_cb: Callable[[], str],
    ) -> Path | None:
        candidates = self._by_size.get(size)
        if not candidates:
            return None

        src_partial = partial_hash_cb()
        matching_partial: list[Path] = []
        for cand in candidates:
            try:
                if self._get_partial(cand, size) == src_partial:
                    matching_partial.append(cand)
            except OSError:
                continue

        if not matching_partial:
            return None

        src_sha = sha256_cb()
        for cand in matching_partial:
            try:
                if self._get_sha256(cand) == src_sha:
                    return cand
            except OSError:
                continue

        return None


def _ensure_partial(media: MediaFile) -> str:
    if media.partial_hash is None:
        media.partial_hash = compute_partial_hash(media.source_path, media.size)
    return media.partial_hash


def _ensure_sha256(media: MediaFile) -> str:
    if media.sha256 is None:
        media.sha256 = compute_sha256(media.source_path)
    return media.sha256


def _norm_key(path: Path | str) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _is_inside_dir(path_norm: str, dir_norm: str | None) -> bool:
    if not dir_norm:
        return False
    prefix = dir_norm.rstrip(os.sep) + os.sep
    return path_norm == dir_norm or path_norm.startswith(prefix)


def _flatten_czkawka_group(group: Any) -> list[dict[str, Any]]:
    """Entpackt sowohl flache Listen als auch Referenz-Tupel `[ref, [dups...]]`."""
    entries: list[dict[str, Any]] = []
    if isinstance(group, dict):
        if "path" in group:
            entries.append(group)
    elif isinstance(group, list):
        for item in group:
            entries.extend(_flatten_czkawka_group(item))
    return entries


def _deduplicate_with_czkawka(
    files: list[MediaFile],
    czkawka_exe: str,
    sources: Sequence[Path],
    dest: Path | None,
    check_dest: bool,
    compute_all_hashes: bool,
) -> tuple[list[MediaFile], list[PlanItem]]:
    media_by_norm: dict[str, tuple[int, MediaFile]] = {
        _norm_key(m.source_path): (i, m) for i, m in enumerate(files)
    }

    dest_norm: str | None = None
    scan_dirs: list[str] = []
    seen_dirs: set[str] = set()

    for src in sources:
        resolved = str(Path(src).resolve())
        key = os.path.normcase(resolved)
        if key not in seen_dirs:
            seen_dirs.add(key)
            scan_dirs.append(resolved)

    if check_dest and dest is not None and dest.exists() and dest.is_dir():
        dest_resolved = str(dest.resolve())
        dest_norm = os.path.normcase(dest_resolved)
        if dest_norm not in seen_dirs and not any(_is_inside_dir(dest_norm, d) for d in seen_dirs):
            scan_dirs.append(dest_resolved)

    if not scan_dirs:
        scan_dirs = sorted({str(m.source_path.parent.resolve()) for m in files})

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        dir_args: list[str] = []
        for d in scan_dirs:
            dir_args.extend(["-d", d])

        cmd = [
            czkawka_exe,
            "dup",
            *dir_args,
            "-m",
            "1",
            "-s",
            "hash",
            "-t",
            "BLAKE3",
            "-N",
            "-M",
            "-W",
            "-C",
            str(tmp_path),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            check=False,
        )
        if proc.returncode not in (0, 11):
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"czkawka_cli dup Exit-Code {proc.returncode}: {err}")

        raw_text = ""
        if tmp_path.exists() and tmp_path.stat().st_size > 0:
            raw_text = tmp_path.read_text(encoding="utf-8", errors="replace").strip()
        data = json.loads(raw_text) if raw_text else {}
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    duplicate_map: dict[int, Path] = {}
    if isinstance(data, dict):
        for groups_for_size in data.values():
            if not isinstance(groups_for_size, list):
                continue
            for raw_group in groups_for_size:
                entries = _flatten_czkawka_group(raw_group)
                dest_matches: list[Path] = []
                source_matches: list[tuple[int, MediaFile]] = []
                seen_in_group: set[str] = set()

                for entry in entries:
                    raw_path = entry.get("path")
                    if not raw_path:
                        continue
                    pkey = _norm_key(raw_path)
                    if pkey in seen_in_group:
                        continue
                    seen_in_group.add(pkey)

                    info = media_by_norm.get(pkey)
                    if info is not None:
                        source_matches.append(info)
                    elif dest_norm and _is_inside_dir(pkey, dest_norm):
                        dest_matches.append(Path(raw_path))

                if not source_matches:
                    continue

                if dest_matches:
                    dest_matches.sort(
                        key=lambda p: (
                            "_duplicates" in [part.lower() for part in p.parts],
                            str(p).lower(),
                        )
                    )
                    ref_path = dest_matches[0]
                    for _idx, media in source_matches:
                        duplicate_map[id(media)] = ref_path
                elif len(source_matches) >= 2:
                    source_matches.sort(key=lambda t: t[0])
                    keeper = source_matches[0][1]
                    for _idx, media in source_matches[1:]:
                        duplicate_map[id(media)] = keeper.source_path

    # Leere Dateien (0 Byte) werden von czkawka -m 1 übersprungen -> separat exakt abgleichen
    empty_files = [m for m in files if m.size == 0]
    if empty_files:
        empty_dest: Path | None = None
        if check_dest and dest is not None and dest.exists():
            for dp, _dn, fns in os.walk(dest):
                for fn in sorted(fns, key=lambda s: s.lower()):
                    fp = Path(dp) / fn
                    try:
                        if fp.stat().st_size == 0 and fp.is_file():
                            empty_dest = fp
                            break
                    except OSError:
                        continue
                if empty_dest is not None:
                    break
        if empty_dest is not None:
            for m in empty_files:
                duplicate_map[id(m)] = empty_dest
        elif len(empty_files) >= 2:
            keeper = empty_files[0]
            for m in empty_files[1:]:
                duplicate_map[id(m)] = keeper.source_path

    unique_files: list[MediaFile] = []
    skipped_items: list[PlanItem] = []
    for media in files:
        dup_of = duplicate_map.get(id(media))
        if dup_of is not None:
            skipped_items.append(
                PlanItem(
                    media=media,
                    action=ActionType.SKIP_DUPLICATE,
                    duplicate_of=dup_of,
                )
            )
        else:
            unique_files.append(media)

    if compute_all_hashes and unique_files:
        with ThreadPoolExecutor(max_workers=_HASH_WORKERS) as pool:
            list(pool.map(_ensure_sha256, unique_files))

    return unique_files, skipped_items


def _deduplicate_builtin(
    files: list[MediaFile],
    dest_index: DestinationIndex | None,
    compute_all_hashes: bool,
    progress: Callable[[int, str], None] | None,
) -> tuple[list[MediaFile], list[PlanItem]]:
    unique_after_dest: list[MediaFile] = []
    skipped_items: list[PlanItem] = []

    # Stufe 1: Abgleich gegen bereits vorhandene Dateien im Zielordner
    for media in files:
        if progress:
            progress(1, "Prüfe Zielordner")
        if dest_index is not None and dest_index.has_candidates(media.size):
            try:
                existing = dest_index.find_duplicate(
                    media.size,
                    lambda m=media: _ensure_partial(m),
                    lambda m=media: _ensure_sha256(m),
                )
            except OSError as exc:
                skipped_items.append(
                    PlanItem(
                        media=media,
                        action=ActionType.ERROR,
                        error=f"Lesefehler beim Hashing: {exc}",
                    )
                )
                continue
            if existing is not None:
                skipped_items.append(
                    PlanItem(
                        media=media,
                        action=ActionType.SKIP_DUPLICATE,
                        duplicate_of=existing,
                    )
                )
                continue
        unique_after_dest.append(media)

    # Stufe 2: Gruppierung nach Größe -> Teil-Hash -> vollständiger SHA-256 (parallel)
    size_buckets: dict[int, list[MediaFile]] = defaultdict(list)
    for media in unique_after_dest:
        size_buckets[media.size].append(media)

    multi_partial_candidates: list[MediaFile] = [
        m for bucket in size_buckets.values() if len(bucket) > 1 for m in bucket
    ]
    error_map: dict[int, str] = {}

    if len(multi_partial_candidates) > 1:
        def _safe_partial(m: MediaFile) -> tuple[int, str | None]:
            try:
                return id(m), _ensure_partial(m)
            except OSError as exc:
                return id(m), f"__ERR__:{exc}"

        with ThreadPoolExecutor(max_workers=_HASH_WORKERS) as pool:
            for mid, res in pool.map(_safe_partial, multi_partial_candidates):
                if res and res.startswith("__ERR__:"):
                    error_map[mid] = f"Lesefehler beim Hashing: {res[8:]}"

    sha_candidates: list[MediaFile] = []
    partial_groups_to_check: list[list[MediaFile]] = []
    for bucket in size_buckets.values():
        if len(bucket) == 1:
            if compute_all_hashes:
                sha_candidates.append(bucket[0])
            continue
        p_buckets: dict[str, list[MediaFile]] = defaultdict(list)
        for media in bucket:
            if id(media) in error_map or media.partial_hash is None:
                continue
            p_buckets[media.partial_hash].append(media)
        for p_bucket in p_buckets.values():
            if len(p_bucket) == 1:
                if compute_all_hashes:
                    sha_candidates.append(p_bucket[0])
            else:
                partial_groups_to_check.append(p_bucket)
                sha_candidates.extend(p_bucket)

    if sha_candidates:
        def _safe_sha(m: MediaFile) -> tuple[int, str | None]:
            try:
                return id(m), _ensure_sha256(m)
            except OSError as exc:
                return id(m), f"__ERR__:{exc}"

        with ThreadPoolExecutor(max_workers=_HASH_WORKERS) as pool:
            for mid, res in pool.map(_safe_sha, sha_candidates):
                if res and res.startswith("__ERR__:"):
                    error_map[mid] = f"Lesefehler beim Hashing: {res[8:]}"

    duplicate_map: dict[int, Path] = {}
    for p_bucket in partial_groups_to_check:
        seen_sha: dict[str, MediaFile] = {}
        for media in p_bucket:
            if id(media) in error_map or media.sha256 is None:
                continue
            keeper = seen_sha.get(media.sha256)
            if keeper is None:
                seen_sha[media.sha256] = media
            else:
                duplicate_map[id(media)] = keeper.source_path

    # Deterministische Reihenfolge beibehalten
    unique_files: list[MediaFile] = []
    for media in unique_after_dest:
        mid = id(media)
        if mid in error_map:
            skipped_items.append(
                PlanItem(media=media, action=ActionType.ERROR, error=error_map[mid])
            )
        elif mid in duplicate_map:
            skipped_items.append(
                PlanItem(
                    media=media,
                    action=ActionType.SKIP_DUPLICATE,
                    duplicate_of=duplicate_map[mid],
                )
            )
        else:
            unique_files.append(media)

    return unique_files, skipped_items


def deduplicate_exact(
    files: list[MediaFile],
    dest_index: DestinationIndex | None = None,
    compute_all_hashes: bool = False,
    backend: str = "auto",
    czkawka_path: str | None = None,
    sources: Sequence[Path] | None = None,
    dest: Path | None = None,
    check_dest: bool = True,
    progress: Callable[[int, str], None] | None = None,
) -> tuple[list[MediaFile], list[PlanItem], str]:
    """Entfernt exakte Duplikate und gibt `(unique_files, skipped_items, backend_used)` zurück."""
    if not files:
        return [], [], "none"

    czkawka_exe = find_executable("czkawka_cli", czkawka_path)
    if backend == "czkawka" and not czkawka_exe:
        target = czkawka_path or "czkawka_cli"
        raise RuntimeError(
            f"czkawka_cli wurde nicht gefunden: '{target}'. "
            "Installiere Czkawka (z.B. winget install qarmin.czkawka.cli) oder nutze --dedup-backend auto."
        )

    if backend in ("auto", "czkawka") and czkawka_exe and sources is not None:
        try:
            unique_files, skipped = _deduplicate_with_czkawka(
                files=files,
                czkawka_exe=czkawka_exe,
                sources=sources,
                dest=dest,
                check_dest=check_dest,
                compute_all_hashes=compute_all_hashes,
            )
            if progress:
                progress(len(files), "Dedupliziert (Czkawka)")
            return unique_files, skipped, "czkawka"
        except Exception as exc:
            if backend == "czkawka":
                raise
            warnings.warn(
                f"czkawka_cli dup fehlgeschlagen ({exc}); falle auf integriertes SHA-256 zurück.",
                RuntimeWarning,
                stacklevel=2,
            )

    if dest_index is None and check_dest and dest is not None and dest.exists():
        dest_index = DestinationIndex.build(dest)

    unique_files, skipped = _deduplicate_builtin(
        files=files,
        dest_index=dest_index,
        compute_all_hashes=compute_all_hashes,
        progress=progress,
    )
    return unique_files, skipped, "builtin"
