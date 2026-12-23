"""Localhost Web GUI server for photomanager (stdlib only, no extra dependencies)."""

from __future__ import annotations

import argparse
import io
import json
import os
import secrets
import subprocess
import sys
import threading
import webbrowser
from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageOps

try:  # Optional HEIC/HEIF thumbnail support
    import pillow_heif  # type: ignore[import-not-found]

    pillow_heif.register_heif_opener()
except ImportError:
    pass

from photomanager import __version__
from photomanager.cli import load_sources_from_file
from photomanager.memes import DEFAULT_MEME_CATEGORIES, VALID_MEME_CATEGORIES, _clip_available
from photomanager.metadata import extract_metadata_batch
from photomanager.models import (
    CollisionStyle,
    DuplicateAction,
    MediaFile,
    MediaType,
    SimilarAction,
    SortConfig,
    TransferMode,
)
from photomanager.organizer import (
    CollisionRegistry,
    build_filename,
    render_target_dir,
    transfer_file,
)
from photomanager.people import _people_gpu_name
from photomanager.pipeline import PipelineCancelled, run_pipeline
from photomanager.scanner import classify_media_type
from photomanager.tools import find_executable

_UI_HTML_PATH = Path(__file__).with_name("web_ui.html")
_THUMB_CACHE_MAX = 512
_LOG_LIMIT = 200


def _norm_real(path: Path | str) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _is_strictly_inside(candidate: Path, root: Path) -> bool:
    cand_norm = _norm_real(candidate)
    root_norm = _norm_real(root).rstrip(os.sep)
    if cand_norm == root_norm:
        return False
    return cand_norm.startswith(root_norm + os.sep)


def _ensure_inside(candidate: Path, allowed_roots: Sequence[Path]) -> Path:
    resolved = candidate.resolve()
    for root in allowed_roots:
        if _is_strictly_inside(resolved, root.resolve()):
            return resolved
    raise PermissionError(f"Access denied outside allowed directories: {candidate}")


def _cleanup_empty_group_dir(path: Path, stop_root: Path) -> None:
    parent = path.parent
    try:
        while _is_strictly_inside(parent, stop_root):
            if any(parent.iterdir()):
                break
            parent.rmdir()
            parent = parent.parent
    except OSError:
        pass


class _ThumbnailCache:
    """Thread-safe bounded LRU cache for JPEG thumbnails."""

    def __init__(self, max_items: int = _THUMB_CACHE_MAX) -> None:
        self._max_items = max_items
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, float, int], bytes] = OrderedDict()

    def get_jpeg(self, path: Path, size: int) -> bytes:
        size = max(64, min(1200, int(size)))
        st = path.stat()
        key = (_norm_real(path), st.st_mtime, size)

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached

        with Image.open(path) as img:
            im = ImageOps.exif_transpose(img)
            if im.mode not in ("RGB", "L"):
                if im.mode in ("RGBA", "LA", "P"):
                    bg = Image.new("RGB", im.size, (24, 24, 28))
                    rgba = im.convert("RGBA")
                    bg.paste(rgba, mask=rgba.split()[-1])
                    im = bg
                else:
                    im = im.convert("RGB")
            elif im.mode == "L":
                im = im.convert("RGB")
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=82, optimize=True)
            data = buf.getvalue()

        with self._lock:
            self._cache[key] = data
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_items:
                self._cache.popitem(last=False)
        return data


class JobManager:
    """Coordinates a single background sorting/quarantine pipeline job."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = "idle"  # idle | running | done | cancelled | error
        self._stage = "idle"
        self._current = 0
        self._total = 0
        self._message = ""
        self._logs: list[str] = []
        self._summary: dict[str, Any] | None = None
        self._error: str | None = None
        self._dest: str | None = None
        self._cancel_event: threading.Event | None = None
        self._thread: threading.Thread | None = None

    def start(self, config: SortConfig) -> None:
        with self._lock:
            if self._state == "running":
                raise RuntimeError("A job is already running.")
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            self._state = "running"
            self._stage = "scan"
            self._current = 0
            self._total = 0
            self._message = "Starting..."
            self._logs = []
            self._summary = None
            self._error = None
            self._dest = str(config.dest)

        def _on_progress(stage: str, current: int, total: int, detail: str) -> None:
            with self._lock:
                prev_stage = self._stage
                self._stage = stage
                self._current = current
                self._total = total
                self._message = detail
                if stage != prev_stage and detail:
                    self._append_log(f"[{stage}] {detail}")

        def _worker() -> None:
            try:
                summary = run_pipeline(
                    config,
                    on_progress=_on_progress,
                    cancel_event=cancel_event,
                )
                with self._lock:
                    self._state = "done"
                    self._stage = "done"
                    self._summary = summary.to_dict()
                    self._message = "Completed."
                    self._append_log(
                        f"[done] scanned={summary.scanned_total} transferred={summary.transferred} "
                        f"dups={summary.exact_duplicates} memes={summary.memes_detected} "
                        f"similar_groups={summary.similar_groups} errors={summary.errors}"
                    )
            except PipelineCancelled as exc:
                with self._lock:
                    self._state = "cancelled"
                    self._stage = "cancelled"
                    self._message = str(exc)
                    self._append_log(f"[cancelled] {exc}")
            except Exception as exc:
                with self._lock:
                    self._state = "error"
                    self._stage = "error"
                    self._error = str(exc)
                    self._message = f"Error: {exc}"
                    self._append_log(f"[error] {exc}")

        thread = threading.Thread(target=_worker, name="photomanager-job", daemon=True)
        self._thread = thread
        thread.start()

    def _append_log(self, line: str) -> None:
        self._logs.append(line)
        if len(self._logs) > _LOG_LIMIT:
            del self._logs[: len(self._logs) - _LOG_LIMIT]

    def cancel(self) -> bool:
        with self._lock:
            if self._state == "running" and self._cancel_event is not None:
                self._cancel_event.set()
                self._message = "Cancelling..."
                self._append_log("[cancel] Cancellation requested.")
                return True
            return False

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "stage": self._stage,
                "current": self._current,
                "total": self._total,
                "message": self._message,
                "dest": self._dest,
                "logs": list(self._logs),
                "summary": self._summary,
                "error": self._error,
            }


def _pick_folder_dialog() -> str | None:
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["osascript", "-e", 'POSIX path of (choose folder with prompt "Select Folder")'],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                return None
            selected = proc.stdout.strip()
            if not selected:
                return None
            if selected != "/" and selected.endswith("/"):
                selected = selected.rstrip("/")
            return selected or None
        except Exception:
            return None

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            selected = filedialog.askdirectory(parent=root, title="Select Folder")
        finally:
            root.destroy()
        return selected or None
    except Exception:
        return None


def _pick_sources_file_dialog() -> tuple[str | None, list[str]]:
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["osascript", "-e", 'POSIX path of (choose file with prompt "Select sources.txt")'],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                return None, []
            selected = proc.stdout.strip()
            if not selected:
                return None, []
            paths = [str(p) for p in load_sources_from_file(Path(selected))]
            return selected, paths
        except Exception as exc:
            raise ValueError(f"Failed to read sources file: {exc}") from exc

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            selected = filedialog.askopenfilename(
                parent=root,
                title="Select sources.txt",
                filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            )
        finally:
            root.destroy()
        if not selected:
            return None, []
        paths = [str(p) for p in load_sources_from_file(Path(selected))]
        return selected, paths
    except Exception as exc:
        raise ValueError(f"Failed to read sources file: {exc}") from exc


def _build_config_from_payload(payload: dict[str, Any]) -> SortConfig:
    raw_sources = payload.get("sources") or []
    sources = [Path(str(s).strip()) for s in raw_sources if str(s).strip()]
    if not sources:
        raise ValueError("Please add at least one source directory.")

    quarantine_only = bool(payload.get("quarantine_only", False))
    split_people_only = bool(payload.get("split_people_only", False))
    dest_raw = str(payload.get("dest") or "").strip()
    if not dest_raw:
        if quarantine_only or split_people_only:
            dest = sources[0]
        else:
            raise ValueError("Please select a destination directory.")
    else:
        dest = Path(dest_raw)

    raw_cats = payload.get("meme_categories")
    if isinstance(raw_cats, list):
        cats = {str(c).strip().lower() for c in raw_cats if str(c).strip().lower() in VALID_MEME_CATEGORIES}
    else:
        cats = set(DEFAULT_MEME_CATEGORIES)
    if not cats:
        cats = set(DEFAULT_MEME_CATEGORIES)

    report_path = dest / "report.json" if payload.get("write_report", True) else None
    threshold_sim = max(0, min(64, int(payload.get("similarity_threshold", 5))))
    threshold_meme = max(0.0, min(1.0, float(payload.get("meme_threshold", 0.65))))

    return SortConfig(
        sources=sources,
        dest=dest,
        mode=TransferMode(str(payload.get("mode", "copy"))),
        structure=str(payload.get("structure", "type/YYYY/MM")),
        rename_pattern=(str(payload.get("rename_pattern")).strip() or None)
        if payload.get("rename_pattern")
        else None,
        lowercase_ext=bool(payload.get("lowercase_ext", False)),
        collision_style=CollisionStyle(str(payload.get("collision_style", "counter"))),
        date_fallback=str(payload.get("date_fallback", "mtime")),
        dedup_backend=str(payload.get("dedup_backend", "auto")),
        metadata_backend=str(payload.get("metadata_backend", "auto")),
        check_dest=not bool(payload.get("no_check_dest", False)),
        duplicate_action=DuplicateAction(str(payload.get("duplicate_action", "skip"))),
        detect_similar=bool(payload.get("detect_similar", False)),
        similar_backend=str(payload.get("similar_backend", "auto")),
        hash_algo=str(payload.get("hash_algo", "phash")),
        similarity_threshold=threshold_sim,
        similar_action=SimilarAction(str(payload.get("similar_action", "quarantine"))),
        quarantine_memes=bool(payload.get("quarantine_memes", False)) or quarantine_only,
        quarantine_only=quarantine_only,
        meme_backend=str(payload.get("meme_backend", "auto")),
        meme_threshold=threshold_meme,
        meme_categories=cats,
        meme_action=SimilarAction(str(payload.get("meme_action", "quarantine"))),
        split_people=bool(payload.get("split_people", False)) or split_people_only,
        split_people_only=split_people_only,
        people_backend=str(payload.get("people_backend", "auto")),
        people_threshold=max(0.0, min(1.0, float(payload.get("people_threshold", 0.42)))),
        people_dir=str(payload.get("people_dir") or "people").strip() or "people",
        include_animals=bool(payload.get("include_animals", False)),
        skip_live_photos=bool(payload.get("skip_live_photos", True)),
        remove_empty_dirs=bool(payload.get("remove_empty_dirs", False)),
        dry_run=bool(payload.get("dry_run", False)),
        report_path=report_path,
        no_progress=True,
        quiet=True,
    )


def _list_quarantine(dest: Path, category_filter: str | None = None) -> dict[str, Any]:
    q_root = dest / "_quarantine"
    if not q_root.exists():
        return {"dest": str(dest), "counts": {}, "items": []}

    report_lookup: dict[str, dict[str, Any]] = {}
    report_by_name: dict[str, dict[str, Any]] = {}
    q_report = dest / "quarantine_report.json"
    if q_report.exists():
        try:
            rdata = json.loads(q_report.read_text(encoding="utf-8"))
            for entry in rdata.get("results", []):
                dp = entry.get("dest_path")
                if dp:
                    report_lookup[_norm_real(dp)] = entry
                    report_by_name[Path(dp).name.lower()] = entry
        except (OSError, json.JSONDecodeError):
            pass

    counts: dict[str, int] = defaultdict(int)
    items: list[dict[str, Any]] = []
    for cat_dir in sorted(q_root.iterdir(), key=lambda p: p.name.lower()):
        if not cat_dir.is_dir():
            continue
        cat_name = cat_dir.name
        for fpath in sorted(cat_dir.iterdir(), key=lambda p: p.name.lower()):
            if not fpath.is_file() or classify_media_type(fpath) is None:
                continue
            counts[cat_name] += 1
            if category_filter and category_filter != "all" and cat_name.lower() != category_filter.lower():
                continue
            meta = report_lookup.get(_norm_real(fpath)) or report_by_name.get(fpath.name.lower()) or {}
            try:
                size = fpath.stat().st_size
            except OSError:
                size = 0
            items.append(
                {
                    "path": str(fpath),
                    "name": fpath.name,
                    "category": cat_name,
                    "size": size,
                    "confidence": meta.get("confidence"),
                    "reason": meta.get("reason", ""),
                    "backend": meta.get("backend", ""),
                    "scores": meta.get("scores", {}),
                }
            )

    # Show lowest confidence first (most likely false positives right at the top)
    items.sort(
        key=lambda it: (
            it["confidence"] is None,
            float(it["confidence"]) if it["confidence"] is not None else 2.0,
            it["name"].lower(),
        )
    )
    return {"dest": str(dest), "counts": dict(sorted(counts.items())), "items": items}


def _list_similar(dest: Path) -> dict[str, Any]:
    s_root = dest / "_similar"
    rp = dest / "similar_images_report.json"
    if not rp.exists() or not s_root.exists():
        return {"dest": str(dest), "group_count": 0, "variant_count": 0, "groups": []}

    try:
        rdata = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"dest": str(dest), "group_count": 0, "variant_count": 0, "groups": []}

    # Build quick lookup index for keepers inside images/ and _quarantine/
    by_name_size: dict[tuple[str, int], Path] = {}
    by_size: dict[int, list[Path]] = defaultdict(list)
    for sub in ("images", "_quarantine"):
        base = dest / sub
        if not base.exists():
            continue
        for dp, _dn, fns in os.walk(base):
            for fn in fns:
                p = Path(dp) / fn
                try:
                    sz = p.stat().st_size
                except OSError:
                    continue
                by_name_size[(fn.lower(), sz)] = p
                by_size[sz].append(p)

    def _find_keeper(entry: dict[str, Any]) -> Path | None:
        raw_name = Path(entry.get("path", "")).name.lower()
        sz = int(entry.get("size") or 0)
        found = by_name_size.get((raw_name, sz))
        if found is not None:
            return found
        cands = by_size.get(sz, [])
        if len(cands) == 1:
            return cands[0]
        stem = Path(raw_name).stem
        for c in cands:
            if c.stem.lower().startswith(stem):
                return c
        return None

    groups_out: list[dict[str, Any]] = []
    total_variants = 0
    for grp in rdata.get("groups", []):
        gid = int(grp.get("group_id", 0))
        g_dir = s_root / f"group_{gid:04d}"
        if not g_dir.exists() or not g_dir.is_dir():
            continue

        members = grp.get("members", [])
        keeper_entry = next((m for m in members if m.get("is_keeper")), None)
        non_keepers = [m for m in members if not m.get("is_keeper")]

        existing_files = [p for p in g_dir.iterdir() if p.is_file()]
        if not existing_files:
            continue

        used_files: set[str] = set()
        variants: list[dict[str, Any]] = []
        for m in non_keepers:
            m_name = Path(m.get("path", "")).name
            cand = g_dir / m_name
            if not cand.exists():
                m_sz = m.get("size")
                matches = [
                    p for p in existing_files
                    if _norm_real(p) not in used_files and p.stat().st_size == m_sz
                ]
                cand = matches[0] if matches else None  # type: ignore[assignment]
            if cand is None or not cand.exists():
                continue
            used_files.add(_norm_real(cand))
            try:
                sz = cand.stat().st_size
            except OSError:
                sz = int(m.get("size") or 0)
            variants.append(
                {
                    "path": str(cand),
                    "name": cand.name,
                    "distance": int(m.get("distance", 0)),
                    "width": m.get("width"),
                    "height": m.get("height"),
                    "size": sz,
                }
            )

        if not variants:
            continue

        keeper_path = _find_keeper(keeper_entry) if keeper_entry else None
        keeper_obj = {
            "path": str(keeper_path) if keeper_path else None,
            "name": keeper_path.name if keeper_path else Path(keeper_entry["path"]).name if keeper_entry else "unknown",
            "width": keeper_entry.get("width") if keeper_entry else None,
            "height": keeper_entry.get("height") if keeper_entry else None,
            "size": keeper_entry.get("size") if keeper_entry else 0,
            "exists": bool(keeper_path and keeper_path.exists()),
        }
        max_dist = max(v["distance"] for v in variants)
        total_variants += len(variants)
        groups_out.append(
            {
                "group_id": gid,
                "backend": grp.get("backend", ""),
                "max_distance": max_dist,
                "keeper": keeper_obj,
                "variants": variants,
            }
        )

    # Riskiest pairs first (highest distance at the top)
    groups_out.sort(key=lambda g: (-g["max_distance"], g["group_id"]))
    return {
        "dest": str(dest),
        "group_count": len(groups_out),
        "variant_count": total_variants,
        "groups": groups_out,
    }


def _restore_files(dest: Path, raw_paths: list[str], structure: str = "type/YYYY/MM") -> dict[str, Any]:
    allowed_roots = [dest / "_quarantine", dest / "_similar"]
    targets: list[tuple[Path, MediaFile]] = []
    errors: list[dict[str, str]] = []

    for raw in raw_paths:
        src = Path(raw)
        try:
            resolved = _ensure_inside(src, allowed_roots)
        except PermissionError as exc:
            errors.append({"path": raw, "error": str(exc)})
            continue
        if not resolved.exists() or not resolved.is_file():
            errors.append({"path": raw, "error": "File does not exist."})
            continue
        mtype = classify_media_type(resolved)
        if mtype is None:
            errors.append({"path": raw, "error": "Unsupported media type."})
            continue
        st = resolved.stat()
        targets.append(
            (
                resolved,
                MediaFile(source_path=resolved, media_type=mtype, size=st.st_size, mtime=st.st_mtime),
            )
        )

    if targets:
        extract_metadata_batch([mf for _, mf in targets], backend="auto", date_fallback="mtime")

    registry = CollisionRegistry()
    restored: list[dict[str, str]] = []
    for src_path, mf in targets:
        try:
            target_dir = render_target_dir(dest, mf, structure)
            filename = build_filename(mf, rename_pattern=None, lowercase_ext=False)
            desired = target_dir / filename
            final_path, _renamed, _dup = registry.resolve_target(
                mf,
                desired,
                style=CollisionStyle.COUNTER,
                allow_duplicate_skip=False,
            )
            assert final_path is not None
            moved_to, _tx_renamed, _tx_dup = transfer_file(
                src_path,
                final_path,
                mode=TransferMode.MOVE,
                registry=registry,
                media=mf,
                style=CollisionStyle.COUNTER,
                allow_duplicate_skip=False,
            )
            assert moved_to is not None
            _cleanup_empty_group_dir(src_path, dest / "_similar")
            restored.append({"from": str(src_path), "to": str(moved_to)})
        except Exception as exc:
            errors.append({"path": str(src_path), "error": str(exc)})

    return {"restored": restored, "errors": errors}


def _delete_review_files(dest: Path, raw_paths: list[str]) -> dict[str, Any]:
    # Strictly forbid deleting anything outside quarantine/similar/duplicates folders
    allowed_roots = [dest / "_quarantine", dest / "_similar", dest / "_duplicates"]
    deleted: list[str] = []
    errors: list[dict[str, str]] = []

    for raw in raw_paths:
        src = Path(raw)
        try:
            resolved = _ensure_inside(src, allowed_roots)
        except PermissionError as exc:
            return {"_forbidden": True, "error": str(exc)}
        if not resolved.exists() or not resolved.is_file():
            errors.append({"path": raw, "error": "File does not exist."})
            continue
        try:
            resolved.unlink()
            _cleanup_empty_group_dir(resolved, dest / "_similar")
            deleted.append(str(resolved))
        except OSError as exc:
            errors.append({"path": raw, "error": str(exc)})

    return {"deleted": deleted, "errors": errors}


class _PhotoManagerServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        initial_dest: str | None = None,
    ) -> None:
        super().__init__(server_address, _RequestHandler)
        self.csrf_token = secrets.token_hex(24)
        self.initial_dest = initial_dest or ""
        self.jobs = JobManager()
        self.thumbs = _ThumbnailCache()


class _RequestHandler(BaseHTTPRequestHandler):
    server: _PhotoManagerServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return {}
        body = self.rfile.read(length)
        return json.loads(body.decode("utf-8"))

    def _verify_csrf(self) -> bool:
        token = self.headers.get("X-PM-Token", "")
        if not token or not secrets.compare_digest(token, self.server.csrf_token):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid or missing CSRF token."})
            return False
        return True

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path
        qs = parse_qs(parsed.query)

        if route == "/":
            html = _UI_HTML_PATH.read_text(encoding="utf-8")
            html = html.replace("{{CSRF_TOKEN}}", json.dumps(self.server.csrf_token))
            html = html.replace("{{INITIAL_DEST}}", json.dumps(self.server.initial_dest))
            raw = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return

        if route == "/api/env":
            self._send_json(
                HTTPStatus.OK,
                {
                    "version": __version__,
                    "tools": {
                        "exiftool": bool(find_executable("exiftool")),
                        "czkawka": bool(find_executable("czkawka_cli")),
                        "ffprobe": bool(find_executable("ffprobe")),
                        "open_clip": _clip_available(),
                        "people_gpu": _people_gpu_name(),
                    },
                },
            )
            return

        if route == "/api/job/status":
            self._send_json(HTTPStatus.OK, self.server.jobs.status())
            return

        if route == "/api/review/quarantine":
            dest_raw = (qs.get("dest") or [""])[0].strip()
            if not dest_raw:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing 'dest' parameter."})
                return
            category = (qs.get("category") or ["all"])[0].strip()
            self._send_json(HTTPStatus.OK, _list_quarantine(Path(dest_raw), category))
            return

        if route == "/api/review/similar":
            dest_raw = (qs.get("dest") or [""])[0].strip()
            if not dest_raw:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing 'dest' parameter."})
                return
            self._send_json(HTTPStatus.OK, _list_similar(Path(dest_raw)))
            return

        if route == "/api/thumb":
            dest_raw = (qs.get("dest") or [""])[0].strip()
            path_raw = (qs.get("path") or [""])[0].strip()
            size_raw = (qs.get("size") or ["360"])[0].strip()
            if not dest_raw or not path_raw:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing 'dest' or 'path'."})
                return
            try:
                size = int(size_raw)
            except ValueError:
                size = 360
            try:
                target = _ensure_inside(Path(path_raw), [Path(dest_raw)])
            except PermissionError as exc:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                return
            if not target.exists() or not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Image not found."})
                return
            try:
                jpeg = self.server.thumbs.get_jpeg(target, size)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Thumbnail error: {exc}"})
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "private, max-age=300")
            self.end_headers()
            self.wfile.write(jpeg)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_POST(self) -> None:  # noqa: N802
        if not self._verify_csrf():
            return

        parsed = urlparse(self.path)
        route = parsed.path
        try:
            payload = self._read_json()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        if route == "/api/pick-folder":
            selected = _pick_folder_dialog()
            self._send_json(HTTPStatus.OK, {"path": selected})
            return

        if route == "/api/pick-file":
            try:
                file_path, paths = _pick_sources_file_dialog()
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, {"file": file_path, "paths": paths})
            return

        if route == "/api/run":
            try:
                config = _build_config_from_payload(payload)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            try:
                self.server.jobs.start(config)
            except RuntimeError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.ACCEPTED, {"status": "started", "dest": str(config.dest)})
            return

        if route == "/api/job/cancel":
            cancelled = self.server.jobs.cancel()
            self._send_json(HTTPStatus.OK, {"cancelled": cancelled})
            return

        if route == "/api/review/restore":
            dest_raw = str(payload.get("dest") or "").strip()
            paths = payload.get("paths") or []
            structure = str(payload.get("structure") or "type/YYYY/MM")
            if not dest_raw or not isinstance(paths, list):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid 'dest' or 'paths'."})
                return
            result = _restore_files(Path(dest_raw), [str(p) for p in paths], structure=structure)
            self._send_json(HTTPStatus.OK, result)
            return

        if route == "/api/review/delete":
            dest_raw = str(payload.get("dest") or "").strip()
            paths = payload.get("paths") or []
            if not dest_raw or not isinstance(paths, list):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid 'dest' or 'paths'."})
                return
            result = _delete_review_files(Path(dest_raw), [str(p) for p in paths])
            if result.get("_forbidden"):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": result["error"]})
                return
            self._send_json(HTTPStatus.OK, result)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    initial_dest: str | None = None,
) -> _PhotoManagerServer:
    return _PhotoManagerServer((host, port), initial_dest=initial_dest)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photomanager-gui",
        description="Start the local photomanager Web GUI (binds to 127.0.0.1).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host address to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port to listen on (default: 8765).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Optional sorted folder to pre-select for Quarantine / Similar review.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the browser automatically.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    initial_dest = str(args.dest) if args.dest else None

    server = create_server(host=args.host, port=args.port, initial_dest=initial_dest)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    print(f"photomanager Web GUI running at {url} (Ctrl+C to stop)")

    if not args.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Web GUI.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
