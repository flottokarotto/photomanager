"""Optionale Erkennung ähnlicher Bilder (Czkawka v12 CLI oder paralleles Pillow pHash/dHash)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import warnings
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from photomanager.models import MediaFile, MediaType, SimilarGroup
from photomanager.tools import find_executable

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

_RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS
_SIM_WORKERS = min(8, max(2, os.cpu_count() or 4))


def _build_dct_matrix(n: int = 32, k: int = 8) -> list[list[float]]:
    scale = math.sqrt(2.0 / n)
    matrix: list[list[float]] = []
    for u in range(k):
        row = []
        factor = math.sqrt(1.0 / n) if u == 0 else scale
        for x in range(n):
            row.append(factor * math.cos(((2 * x + 1) * u * math.pi) / (2.0 * n)))
        matrix.append(row)
    return matrix


_DCT_MATRIX_PY = _build_dct_matrix(32, 8)
_DCT_MATRIX_NP = np.array(_DCT_MATRIX_PY, dtype=np.float64) if np is not None else None


def hamming_distance(a: int, b: int) -> int:
    """Hamming-Distanz zweier 64-Bit-Hashes."""
    return (a ^ b).bit_count()


def _gray_pixels(img: Image.Image) -> list[int]:
    if hasattr(img, "get_flattened_data"):
        return list(img.get_flattened_data())
    return list(img.getdata())


def compute_dhash(img: Image.Image) -> int:
    """Berechnet einen 64-Bit-Difference-Hash (dHash) eines Bildes."""
    gray = ImageOps.exif_transpose(img).convert("L").resize((9, 8), _RESAMPLE)
    pixels = _gray_pixels(gray)
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return bits


def compute_phash(img: Image.Image) -> int:
    """Berechnet einen 64-Bit-Perceptual-Hash (pHash) per 2D-DCT-II."""
    gray = ImageOps.exif_transpose(img).convert("L").resize((32, 32), _RESAMPLE)
    if np is not None and _DCT_MATRIX_NP is not None:
        arr = np.asarray(gray, dtype=np.float64)
        dct_top = _DCT_MATRIX_NP @ arr @ _DCT_MATRIX_NP.T
        coeffs = [float(dct_top[r, c]) for r in range(8) for c in range(8)]
    else:
        raw = _gray_pixels(gray)
        rows = [raw[i * 32 : (i + 1) * 32] for i in range(32)]
        tmp: list[list[float]] = []
        for r in range(32):
            row = rows[r]
            tmp.append([sum(_DCT_MATRIX_PY[u][x] * row[x] for x in range(32)) for u in range(8)])
        coeffs = []
        for u in range(8):
            for v in range(8):
                val = sum(_DCT_MATRIX_PY[u][r] * tmp[r][v] for r in range(32))
                coeffs.append(val)

    ac_coeffs = sorted(coeffs[1:])
    median = ac_coeffs[len(ac_coeffs) // 2]

    bits = 0
    for val in coeffs:
        bits = (bits << 1) | (1 if val > median else 0)
    return bits


def compute_image_hash(path: Path, hash_algo: str = "phash") -> int | None:
    """Öffnet ein Bild und berechnet seinen pHash oder dHash."""
    try:
        with Image.open(path) as img:
            if hash_algo == "dhash":
                return compute_dhash(img)
            return compute_phash(img)
    except Exception:
        return None


class _BKNode:
    __slots__ = ("value", "payloads", "children")

    def __init__(self, value: int, payload: int) -> None:
        self.value = value
        self.payloads: list[int] = [payload]
        self.children: dict[int, _BKNode] = {}


class BKTree:
    """Burkhard-Keller-Baum für exakte Hamming-Ähnlichkeitssuche über 64-Bit-Hashes."""

    def __init__(self) -> None:
        self._root: _BKNode | None = None

    def add(self, value: int, payload: int) -> None:
        if self._root is None:
            self._root = _BKNode(value, payload)
            return
        node = self._root
        while True:
            dist = hamming_distance(value, node.value)
            if dist == 0:
                node.payloads.append(payload)
                return
            child = node.children.get(dist)
            if child is None:
                node.children[dist] = _BKNode(value, payload)
                return
            node = child

    def search(self, value: int, max_dist: int) -> list[tuple[int, int]]:
        """Gibt Liste von `(payload, distance)` mit `distance <= max_dist` zurück."""
        if self._root is None:
            return []
        results: list[tuple[int, int]] = []
        stack = [self._root]
        while stack:
            node = stack.pop()
            dist = hamming_distance(value, node.value)
            if dist <= max_dist:
                for p in node.payloads:
                    results.append((p, dist))
            low = dist - max_dist
            high = dist + max_dist
            for edge_dist, child in node.children.items():
                if low <= edge_dist <= high:
                    stack.append(child)
        return results


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _aspect_ratios_compatible(a: MediaFile, b: MediaFile, max_ratio: float = 1.35) -> bool:
    if not (a.width and a.height and b.width and b.height):
        return True
    if a.width <= 0 or a.height <= 0 or b.width <= 0 or b.height <= 0:
        return True
    ar_a = a.width / a.height
    ar_b = b.width / b.height
    return max(ar_a / ar_b, ar_b / ar_a) <= max_ratio


def _quality_key(media: MediaFile, order_idx: int) -> tuple[int, int, int, int]:
    pixels = (media.width or 0) * (media.height or 0)
    has_true_date = 1 if media.date_source in ("exiftool", "exif") else 0
    return (pixels, media.size, has_true_date, -order_idx)


def _norm_path(path: Path | str) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _parse_czkawka_json(
    data: Any,
    media_by_norm: dict[str, tuple[int, MediaFile]],
    backend_name: str,
) -> list[SimilarGroup]:
    raw_groups: list[list[dict[str, Any]]] = []
    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, list):
                raw_groups.append(entry)
    elif isinstance(data, dict):
        for val in data.values():
            if isinstance(val, list):
                for entry in val:
                    if isinstance(entry, list):
                        raw_groups.append(entry)

    groups: list[SimilarGroup] = []
    for raw_group in raw_groups:
        matched: list[tuple[int, MediaFile, int]] = []
        seen_paths: set[str] = set()
        for item in raw_group:
            if not isinstance(item, dict):
                continue
            raw_path = item.get("path")
            if not raw_path:
                continue
            norm = _norm_path(raw_path)
            if norm in seen_paths:
                continue
            info = media_by_norm.get(norm)
            if info is None:
                continue
            seen_paths.add(norm)
            idx, media = info
            # Czkawka liefert Pixel-Abmessungen direkt mit, falls lokal noch unbekannt
            if not media.width and isinstance(item.get("width"), int):
                media.width = item["width"]
            if not media.height and isinstance(item.get("height"), int):
                media.height = item["height"]
            dist = int(
                item.get("difference")
                if item.get("difference") is not None
                else (item.get("similarity") or item.get("distance") or 0)
            )
            matched.append((idx, media, dist))

        if len(matched) < 2:
            continue

        matched.sort(key=lambda t: _quality_key(t[1], t[0]), reverse=True)
        keeper_media = matched[0][1]
        matched = [t for t in matched if _aspect_ratios_compatible(keeper_media, t[1])]
        if len(matched) < 2:
            continue
        members = [
            {
                "path": m.source_path,
                "distance": dist,
                "width": m.width,
                "height": m.height,
                "size": m.size,
                "is_keeper": (i == 0),
            }
            for i, (_idx, m, dist) in enumerate(matched)
        ]
        groups.append(
            SimilarGroup(
                group_id=0,
                keeper=keeper_media.source_path,
                members=members,
                backend=backend_name,
            )
        )

    groups.sort(key=lambda g: str(g.keeper).lower())
    for new_id, grp in enumerate(groups, start=1):
        grp.group_id = new_id
    return groups


def _detect_with_czkawka(
    images: list[MediaFile],
    czkawka_exe: str,
    threshold: int,
    sources: Sequence[Path],
) -> list[SimilarGroup]:
    # Czkawka v12 `image`: -c 8 (64-Bit-Hash) und -s 0..40 (max_difference)
    max_diff = max(0, min(40, int(threshold)))
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        dirs = [str(Path(s).resolve()) for s in sources] if sources else []
        if not dirs:
            dirs = sorted({str(m.source_path.parent.resolve()) for m in images})

        dir_args: list[str] = []
        for d in dirs:
            dir_args.extend(["-d", d])

        cmd = [
            czkawka_exe,
            "image",
            *dir_args,
            "-m",
            "1",
            "-c",
            "16",
            "-s",
            str(max_diff),
            "-g",
            "Gradient",
            "-z",
            "Lanczos3",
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
            raise RuntimeError(f"czkawka_cli image failed with exit code {proc.returncode}: {err}")

        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            return []
        text = tmp_path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return []
        data = json.loads(text)
        media_by_norm = {_norm_path(m.source_path): (i, m) for i, m in enumerate(images)}
        return _parse_czkawka_json(data, media_by_norm, "czkawka")
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _detect_builtin(
    images: list[MediaFile],
    hash_algo: str,
    threshold: int,
    progress: Callable[[int, str], None] | None = None,
) -> list[SimilarGroup]:
    def _hash_one(item: tuple[int, MediaFile]) -> tuple[int, MediaFile, int | None]:
        idx, media = item
        return idx, media, compute_image_hash(media.source_path, hash_algo=hash_algo)

    hashed: list[tuple[int, MediaFile, int]] = []
    with ThreadPoolExecutor(max_workers=_SIM_WORKERS) as pool:
        for idx, media, h in pool.map(_hash_one, enumerate(images)):
            if progress:
                progress(1, f"Similarity hash ({hash_algo})")
            if h is not None:
                media.phash = h
                hashed.append((idx, media, h))

    if len(hashed) < 2:
        return []

    tree = BKTree()
    uf = _UnionFind(len(hashed))
    for local_i, (_orig_idx, media_i, h) in enumerate(hashed):
        matches = tree.search(h, threshold)
        for other_i, _dist in matches:
            if _aspect_ratios_compatible(media_i, hashed[other_i][1]):
                uf.union(local_i, other_i)
        tree.add(h, local_i)

    clusters: dict[int, list[int]] = defaultdict(list)
    for local_i in range(len(hashed)):
        clusters[uf.find(local_i)].append(local_i)

    groups: list[SimilarGroup] = []
    for member_indices in clusters.values():
        if len(member_indices) < 2:
            continue

        ranked = sorted(
            member_indices,
            key=lambda li: _quality_key(hashed[li][1], hashed[li][0]),
            reverse=True,
        )
        keeper_local = ranked[0]
        keeper_media = hashed[keeper_local][1]
        keeper_hash = hashed[keeper_local][2]

        members = [
            {
                "path": hashed[li][1].source_path,
                "distance": hamming_distance(keeper_hash, hashed[li][2]),
                "width": hashed[li][1].width,
                "height": hashed[li][1].height,
                "size": hashed[li][1].size,
                "is_keeper": (li == keeper_local),
            }
            for li in ranked
        ]
        groups.append(
            SimilarGroup(
                group_id=0,
                keeper=keeper_media.source_path,
                members=members,
                backend=f"builtin-{hash_algo}",
            )
        )

    groups.sort(key=lambda g: str(g.keeper).lower())
    for new_id, grp in enumerate(groups, start=1):
        grp.group_id = new_id

    return groups


def detect_similar_images(
    files: list[MediaFile],
    backend: str = "auto",
    czkawka_path: str | None = None,
    hash_algo: str = "phash",
    threshold: int = 5,
    sources: Sequence[Path] | None = None,
    progress: Callable[[int, str], None] | None = None,
) -> tuple[list[SimilarGroup], str]:
    """Erkennt ähnliche Bilder und gibt `(groups, backend_used)` zurück."""
    images = [f for f in files if f.media_type == MediaType.IMAGE]
    if len(images) < 2:
        return [], "none"

    czkawka_exe = find_executable("czkawka_cli", czkawka_path)
    if backend == "czkawka" and not czkawka_exe:
        target = czkawka_path or "czkawka_cli"
        raise RuntimeError(
            f"czkawka_cli not found: '{target}'. "
            "Install Czkawka (e.g. winget install qarmin.czkawka.cli) or use --similar-backend auto."
        )

    if backend in ("auto", "czkawka") and czkawka_exe:
        try:
            groups = _detect_with_czkawka(
                images=images,
                czkawka_exe=czkawka_exe,
                threshold=threshold,
                sources=sources or [],
            )
            if progress:
                progress(len(images), "Similarity detection (Czkawka)")
            return groups, "czkawka"
        except Exception as exc:
            if backend == "czkawka":
                raise
            warnings.warn(
                f"czkawka_cli image failed ({exc}); falling back to built-in perceptual hashing.",
                RuntimeWarning,
                stacklevel=2,
            )

    groups = _detect_builtin(
        images=images,
        hash_algo=hash_algo,
        threshold=threshold,
        progress=progress,
    )
    return groups, f"builtin-{hash_algo}"
