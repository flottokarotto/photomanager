"""Metadaten- und Aufnahmedatum-Extraktion (ExifTool, Pillow EXIF, ffprobe, Dateiname)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from photomanager.models import MediaFile, MediaType
from photomanager.tools import find_executable

try:  # Optionale HEIC/HEIF-Unterstützung
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

try:
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]

EXIFTOOL_BATCH_SIZE = 500
PILLOW_FAST_IMAGE_EXTS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp", ".gif"}
)
EXIF_SUBIFD_TAG = 0x8769
EXIF_DATE_TIME_ORIGINAL = 36867
EXIF_DATE_TIME_DIGITIZED = 36868
EXIF_DATE_TIME = 306
EXIF_SOFTWARE = 305
EXIF_MAKE = 271
EXIF_MODEL = 272
EXIF_ORIENTATION = 274
EXIF_EXPOSURE_TIME = 33434
EXIF_FNUMBER = 33437
EXIF_ISO = 34855
EXIF_SHUTTER_SPEED = 37377
EXIF_FOCAL_LENGTH = 37386
_CAMERA_CAPTURE_TAGS = (
    EXIF_EXPOSURE_TIME,
    EXIF_FNUMBER,
    EXIF_ISO,
    EXIF_SHUTTER_SPEED,
    EXIF_FOCAL_LENGTH,
)

EXIFTOOL_DATE_FIELDS = (
    "DateTimeOriginal",
    "CreateDate",
    "MediaCreateDate",
    "TrackCreateDate",
    "ModifyDate",
)

# Dateinamen-Muster für Fallback-Erkennung
_FILENAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?<!\d)(?P<y>(?:19|20)\d{2})(?P<m>\d{2})(?P<d>\d{2})[_-]"
        r"(?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})(?!\d)"
    ),
    re.compile(
        r"(?<!\d)(?P<y>(?:19|20)\d{2})-(?P<m>\d{2})-(?P<d>\d{2})[ _-]"
        r"(?P<H>\d{2})[.:-](?P<M>\d{2})[.:-](?P<S>\d{2})(?!\d)"
    ),
    re.compile(r"(?<!\d)(?P<y>(?:19|20)\d{2})(?P<m>\d{2})(?P<d>\d{2})(?!\d)"),
)


def _max_valid_year() -> int:
    return datetime.now().year + 1


def _is_valid_datetime(dt: datetime, reject_epoch_sentinel: bool = False) -> bool:
    if dt.year < 1970 or dt.year > _max_valid_year():
        return False
    if dt.year == 1904 and dt.month == 1 and dt.day == 1:
        return False
    if reject_epoch_sentinel and dt.year == 1970 and dt.month == 1 and dt.day == 1:
        return False
    return True


def _parse_date_string(raw: Any, reject_epoch_sentinel: bool = False) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or text.startswith("0000:00:00") or text.startswith("0000-00-00"):
        return None

    # Zeitzonen-Suffix bei EXIF-Strings oder trailing Z normalisieren
    cleaned = text
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"

    # Standard-EXIF-Format "YYYY:MM:DD HH:MM:SS"
    exif_match = re.match(
        r"^(\d{4}):(\d{2}):(\d{2})[ T](\d{2}):(\d{2}):(\d{2})", cleaned
    )
    if exif_match:
        try:
            y, m, d, hh, mm, ss = (int(g) for g in exif_match.groups())
            dt = datetime(y, m, d, hh, mm, ss)
            return dt if _is_valid_datetime(dt, reject_epoch_sentinel) else None
        except ValueError:
            return None

    # ISO-8601 (inkl. fractional seconds & offset)
    try:
        dt = datetime.fromisoformat(cleaned)
        if not _is_valid_datetime(dt, reject_epoch_sentinel):
            return None
        if dt.tzinfo is not None:
            try:
                dt = dt.astimezone().replace(tzinfo=None)
            except (OSError, OverflowError, ValueError):
                dt = dt.replace(tzinfo=None)
        return dt if _is_valid_datetime(dt, reject_epoch_sentinel) else None
    except ValueError:
        pass

    return None


def parse_date_from_filename(stem: str) -> datetime | None:
    """Extrahiert ein plausibles Datum (und optional Uhrzeit) aus einem Dateinamen."""
    for pattern in _FILENAME_PATTERNS:
        match = pattern.search(stem)
        if not match:
            continue
        groups = match.groupdict()
        try:
            y = int(groups["y"])
            m = int(groups["m"])
            d = int(groups["d"])
            hh = int(groups.get("H") or 0)
            mm = int(groups.get("M") or 0)
            ss = int(groups.get("S") or 0)
            dt = datetime(y, m, d, hh, mm, ss)
        except ValueError:
            continue
        if _is_valid_datetime(dt):
            return dt
    return None


def _clean_camera(make: Any, model: Any) -> str | None:
    make_s = str(make).strip() if make else ""
    model_s = str(model).strip() if model else ""
    if not make_s and not model_s:
        return None
    if model_s and make_s and model_s.lower().startswith(make_s.lower()):
        return model_s
    return " ".join(part for part in (make_s, model_s) if part) or None


def _apply_fallback_date(media: MediaFile, date_fallback: str) -> None:
    if media.taken_at is not None:
        return
    fn_dt = parse_date_from_filename(media.source_path.stem)
    if fn_dt is not None:
        media.taken_at = fn_dt
        media.date_source = "filename"
        return
    if date_fallback == "mtime":
        media.taken_at = datetime.fromtimestamp(media.mtime)
        media.date_source = "mtime"
    else:
        media.taken_at = None
        media.date_source = "unknown"


def _extract_image_pillow(media: MediaFile) -> None:
    if Image is None:
        return
    try:
        with Image.open(media.source_path) as img:
            w, h = img.size
            exif = img.getexif()
            orientation = exif.get(EXIF_ORIENTATION) if exif else None
            if orientation in (5, 6, 7, 8):
                w, h = h, w
            media.width = w
            media.height = h

            if not exif:
                return

            try:
                sub_ifd = exif.get_ifd(EXIF_SUBIFD_TAG)
            except Exception:
                sub_ifd = {}

            raw_dt = (
                sub_ifd.get(EXIF_DATE_TIME_ORIGINAL)
                or exif.get(EXIF_DATE_TIME_ORIGINAL)
                or sub_ifd.get(EXIF_DATE_TIME_DIGITIZED)
                or exif.get(EXIF_DATE_TIME_DIGITIZED)
                or exif.get(EXIF_DATE_TIME)
            )
            dt = _parse_date_string(raw_dt)
            if dt is not None:
                media.taken_at = dt
                media.date_source = "exif"

            media.camera = _clean_camera(exif.get(EXIF_MAKE), exif.get(EXIF_MODEL))
            software = exif.get(EXIF_SOFTWARE)
            if software:
                media.exif_software = str(software).strip() or None
            has_capture_tag = any(
                (sub_ifd.get(tag) is not None or exif.get(tag) is not None)
                for tag in _CAMERA_CAPTURE_TAGS
            )
            media.has_camera_exif = bool(media.camera and has_capture_tag)
    except Exception:
        return


def _extract_video_ffprobe(media: MediaFile, ffprobe_exe: str) -> None:
    cmd = [
        ffprobe_exe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media.source_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return
        data = json.loads(proc.stdout)
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError):
        return

    fmt_tags = (data.get("format") or {}).get("tags") or {}
    streams = data.get("streams") or []

    # Video-Abmessungen aus erstem Videostream
    for stream in streams:
        if stream.get("codec_type") == "video":
            w = stream.get("width")
            h = stream.get("height")
            if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
                media.width = w
                media.height = h
                break

    tag_sources = [fmt_tags] + [s.get("tags") or {} for s in streams]
    date_keys = ("com.apple.quicktime.creationdate", "creation_time", "date")
    for tags in tag_sources:
        lower_tags = {str(k).lower(): v for k, v in tags.items()}
        for key in date_keys:
            if key in lower_tags:
                dt = _parse_date_string(lower_tags[key], reject_epoch_sentinel=True)
                if dt is not None:
                    media.taken_at = dt
                    media.date_source = "ffprobe"
                    return


def _norm_path(path: Path | str) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _extract_with_exiftool(
    files: list[MediaFile],
    exiftool_exe: str,
    progress: Callable[[int, str], None] | None = None,
) -> None:
    path_map: dict[str, list[MediaFile]] = {}
    for media in files:
        key = _norm_path(media.source_path)
        path_map.setdefault(key, []).append(media)

    for start in range(0, len(files), EXIFTOOL_BATCH_SIZE):
        batch = files[start : start + EXIFTOOL_BATCH_SIZE]
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", suffix=".txt", delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
                for media in batch:
                    tmp.write(str(media.source_path) + "\n")

            cmd = [
                exiftool_exe,
                "-charset",
                "filename=utf8",
                "-json",
                "-d",
                "%Y-%m-%dT%H:%M:%S",
                "-DateTimeOriginal",
                "-CreateDate",
                "-MediaCreateDate",
                "-TrackCreateDate",
                "-ModifyDate",
                "-Make",
                "-Model",
                "-Software",
                "-ExposureTime",
                "-FNumber",
                "-ISO",
                "-FocalLength",
                "-ImageWidth",
                "-ImageHeight",
                "-@",
                str(tmp_path),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=False,
            )
            if proc.stdout.strip():
                entries = json.loads(proc.stdout)
                for entry in entries:
                    src = entry.get("SourceFile")
                    if not src:
                        continue
                    targets = path_map.get(_norm_path(src))
                    if not targets:
                        continue

                    parsed_dt: datetime | None = None
                    for field in EXIFTOOL_DATE_FIELDS:
                        raw = entry.get(field)
                        if raw:
                            dt = _parse_date_string(
                                str(raw),
                                reject_epoch_sentinel=field
                                in ("MediaCreateDate", "TrackCreateDate", "CreateDate"),
                            )
                            if dt is not None:
                                parsed_dt = dt
                                break

                    camera = _clean_camera(entry.get("Make"), entry.get("Model"))
                    software = entry.get("Software")
                    software_str = str(software).strip() if software else None
                    has_capture = any(
                        entry.get(k) is not None
                        for k in ("ExposureTime", "FNumber", "ISO", "FocalLength")
                    )
                    w = entry.get("ImageWidth")
                    h = entry.get("ImageHeight")

                    for media in targets:
                        if parsed_dt is not None:
                            media.taken_at = parsed_dt
                            media.date_source = "exiftool"
                        if camera:
                            media.camera = camera
                        if software_str:
                            media.exif_software = software_str
                        if camera and has_capture:
                            media.has_camera_exif = True
                        if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
                            media.width = w
                            media.height = h
        except (subprocess.SubprocessError, OSError, json.JSONDecodeError):
            # Für fehlgeschlagene Batches greift anschließend Fallback
            pass
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            if progress:
                progress(len(batch), "Lese Metadaten (ExifTool)")


def extract_metadata_batch(
    files: list[MediaFile],
    backend: str = "auto",
    exiftool_path: str | None = None,
    date_fallback: str = "mtime",
    progress: Callable[[int, str], None] | None = None,
) -> str:
    """Extrahiert Metadaten für alle Mediendateien und gibt das genutzte Backend zurück.

    Im Modus `auto` wird bei vorhandenem ExifTool der Sweet-Spot (`hybrid`) genutzt:
    Standard-Bilder direkt in-process via Pillow, alle Videos, RAW/HEIC-Bilder sowie
    Bilder ohne Pillow-EXIF gebündelt in einem ExifTool-Batch.
    """
    if not files:
        return "none"

    exiftool_exe = find_executable("exiftool", exiftool_path)
    if backend in ("exiftool", "hybrid") and not exiftool_exe:
        target = exiftool_path or "exiftool"
        raise RuntimeError(
            f"ExifTool wurde nicht gefunden: '{target}'. "
            "Installiere ExifTool (z.B. winget install OliverBetz.ExifTool) oder nutze --metadata-backend auto."
        )

    effective = backend
    if effective == "auto":
        effective = "hybrid" if exiftool_exe else "builtin"

    if effective == "hybrid" and exiftool_exe:
        exiftool_queue: list[MediaFile] = []
        used_pillow = False
        for media in files:
            if (
                media.media_type == MediaType.IMAGE
                and media.source_path.suffix.lower() in PILLOW_FAST_IMAGE_EXTS
            ):
                _extract_image_pillow(media)
                used_pillow = True
                if media.taken_at is None:
                    exiftool_queue.append(media)
                elif progress:
                    progress(1, "Lese Metadaten (Pillow)")
            else:
                exiftool_queue.append(media)

        if exiftool_queue:
            _extract_with_exiftool(exiftool_queue, exiftool_exe, progress=progress)

        for media in files:
            _apply_fallback_date(media, date_fallback)

        if used_pillow and exiftool_queue:
            return "hybrid (pillow+exiftool)"
        if used_pillow:
            return "hybrid (pillow)"
        return "exiftool"

    if effective == "exiftool" and exiftool_exe:
        _extract_with_exiftool(files, exiftool_exe, progress=progress)
        for media in files:
            _apply_fallback_date(media, date_fallback)
        return "exiftool"

    ffprobe_exe = find_executable("ffprobe")
    for media in files:
        if media.media_type == MediaType.IMAGE:
            _extract_image_pillow(media)
        elif media.media_type == MediaType.VIDEO and ffprobe_exe:
            _extract_video_ffprobe(media, ffprobe_exe)
        _apply_fallback_date(media, date_fallback)
        if progress:
            progress(1, "Lese Metadaten")

    return "builtin"
