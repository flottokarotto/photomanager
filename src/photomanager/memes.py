"""Hybride Erkennung von Memes, Screenshots, Stickern und Nicht-Fotos.

Stufen:
1. Kamera-EXIF-Fast-Pass (echte Kamerafotos werden sofort durchgewunken)
2. Eindeutige Heuristiken (Screenshot-/Meme-Dateinamen, animierte GIF/WebP, kleine Sticker)
3. Ambigue Bilder (z.B. WhatsApp ohne EXIF): lokales OpenCLIP-Zero-Shot-Modell
   oder schneller Pillow+NumPy-Heuristik-Fallback.
"""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path

from PIL import Image, ImageOps

try:  # Optional HEIC/HEIF support
    import pillow_heif  # type: ignore[import-not-found]

    pillow_heif.register_heif_opener()
except ImportError:
    pass

from photomanager.models import MediaFile, MediaType, MemeResult

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

VALID_MEME_CATEGORIES: frozenset[str] = frozenset(
    {"memes", "screenshots", "stickers", "documents"}
)
DEFAULT_MEME_CATEGORIES: frozenset[str] = frozenset(
    {"memes", "screenshots", "stickers"}
)

DEFAULT_CLIP_MODEL = "MobileCLIP-S1"
DEFAULT_CLIP_PRETRAINED = "datacompdr"
CLIP_FALLBACK_MODEL = "ViT-B-32"
CLIP_FALLBACK_PRETRAINED = "laion2b_s34b_b79k"
CLIP_BATCH_SIZE = 32

_SCREENSHOT_NAME_RE = re.compile(
    r"^(screenshot|bildschirmfoto|screen[ _-]?shot|snip|screengrab|capture)(?:[_\-\s\d]|$)",
    re.IGNORECASE,
)
_MEME_NAME_RE = re.compile(
    r"(?:^|[_\-\s])(meme|shitpost|reaction)(?:[_\-\s\d]|$)",
    re.IGNORECASE,
)

NON_PHOTO_ORDER: tuple[str, ...] = ("memes", "screenshots", "stickers", "documents")

PHOTO_SUB_PROMPTS: dict[str, tuple[str, ...]] = {
    "photo_portrait": (
        "a real portrait, headshot, or selfie photograph of a man, woman, baby, or child",
        "a candid smartphone photo of friends or family smiling indoors or at a party",
        "a real personal photograph of people taken with a phone camera",
    ),
    "photo_pet": (
        "a real photograph of a cat, dog, or pet indoors or outdoors",
        "a candid photo of a pet sitting on furniture, a desk, or the floor",
    ),
    "photo_scene": (
        "a real photograph of nature, landscape, buildings, street, or vacation",
        "a real camera photograph of cars, food, rooms, or everyday objects",
        "a real unedited indoor or outdoor photograph without added caption bars",
    ),
}

NON_PHOTO_PROMPTS: dict[str, tuple[str, ...]] = {
    "memes": (
        "an internet image macro meme with bold white Impact font text added at top and bottom",
        "a meme graphic with a solid white header bar and black digital caption text above an image",
        "a digitally edited funny meme with large superimposed text overlay",
    ),
    "screenshots": (
        "a smartphone screenshot of a chat conversation, WhatsApp messages, or app interface",
        "a screenshot of a social media post, tweet, reddit thread, or website page",
        "a computer or phone screen capture showing user interface buttons, menus, or text",
    ),
    "stickers": (
        "a cartoon drawing, comic strip, clipart, or vector illustration",
        "a chat sticker, emoji graphic, logo, or flat graphic design",
    ),
    "documents": (
        "a flat scanned document, printed invoice, receipt, or form with only text and no people or pets",
        "a digital QR code, barcode, chart, infographic, or presentation slide",
    ),
}


def _norm_key(path: Path) -> str:
    return os.path.normcase(os.path.realpath(path))


def _fast_classify(
    media: MediaFile,
    categories: set[str],
) -> MemeResult | str | None:
    """Gibt `'photo'` (Skip), ein `MemeResult` (sofort markiert) oder `None` (unklar) zurück."""
    stem = media.source_path.stem
    suffix = media.source_path.suffix.lower()

    # Eindeutige Screenshot-Dateinamen auch bei gesetztem Software-Tag erkennen
    if "screenshots" in categories and _SCREENSHOT_NAME_RE.search(stem):
        return MemeResult(
            path=media.source_path,
            category="screenshots",
            confidence=0.95,
            reason="screenshot_filename",
            backend="fast-rule",
            scores={"screenshots": 0.95},
        )

    # Stufe 1: Echtes Kamera-EXIF -> sicheres Foto, sofort überspringen
    if media.has_camera_exif:
        return "photo"

    # Stufe 2: Animierte Bilder & kleine transparente Sticker-Assets
    if "stickers" in categories:
        try:
            with Image.open(media.source_path) as img:
                is_anim = bool(getattr(img, "is_animated", False)) or int(
                    getattr(img, "n_frames", 1)
                ) > 1
                if is_anim:
                    return MemeResult(
                        path=media.source_path,
                        category="stickers",
                        confidence=0.98,
                        reason="animated_image",
                        backend="fast-rule",
                        scores={"stickers": 0.98},
                    )
                w, h = img.size
                if (
                    max(w, h) <= 512
                    and suffix in {".webp", ".png", ".gif"}
                    and (media.size <= 80_000 or img.mode in ("RGBA", "LA", "P"))
                ):
                    return MemeResult(
                        path=media.source_path,
                        category="stickers",
                        confidence=0.90,
                        reason="small_sticker_asset",
                        backend="fast-rule",
                        scores={"stickers": 0.90},
                    )
        except Exception:
            pass

    if "memes" in categories and _MEME_NAME_RE.search(stem):
        return MemeResult(
            path=media.source_path,
            category="memes",
            confidence=0.90,
            reason="meme_filename",
            backend="fast-rule",
            scores={"memes": 0.90},
        )

    return None


def _classify_heuristic_visual(
    media: MediaFile,
    threshold: float,
    categories: set[str],
) -> MemeResult | None:
    """Schnelle visuelle Heuristik (Flächenanteil, Balkenränder, harte S/W-Textkanten)."""
    try:
        with Image.open(media.source_path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB").resize((128, 128))
            w_orig, h_orig = img.size
    except Exception:
        return None

    if np is None:
        return None

    arr = np.asarray(rgb, dtype=np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # 1) Anteil der Top-3-Farbbins (grobe 16-Stufen-Quantisierung)
    quant = (arr.astype(np.int32) // 16)
    keys = (quant[:, :, 0] << 8) | (quant[:, :, 1] << 4) | quant[:, :, 2]
    _vals, counts = np.unique(keys, return_counts=True)
    counts_sorted = np.sort(counts)[::-1]
    flat_ratio = float(counts_sorted[:3].sum()) / float(keys.size)

    # 2) Gleichmäßige weiße/schwarze Meme-Balken oder Statusleisten oben/unten
    band = max(4, int(128 * 0.12))
    top_std = float(gray[:band, :].std())
    bot_std = float(gray[-band:, :].std())
    top_mean = float(gray[:band, :].mean())
    bot_mean = float(gray[-band:, :].mean())
    is_solid_top = top_std < 12.0 and (top_mean > 220.0 or top_mean < 35.0)
    is_solid_bot = bot_std < 12.0 and (bot_mean > 220.0 or bot_mean < 35.0)

    # 3) Harte Schwarz/Weiß-Textkanten
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    extreme = (gray < 40.0) | (gray > 215.0)
    sharp_x = (dx > 80.0) & (extreme[:, :-1] | extreme[:, 1:])
    sharp_y = (dy > 80.0) & (extreme[:-1, :] | extreme[1:, :])
    sharp_bw_ratio = 0.5 * (float(sharp_x.mean()) + float(sharp_y.mean()))

    # 4) Format-/Seitenverhältnis-Signale
    suffix = media.source_path.suffix.lower()
    is_ui_format = suffix in {".png", ".webp"}
    aspect = (h_orig / w_orig) if w_orig > 0 else 1.0
    is_phone_tall = 1.75 <= aspect <= 2.35

    score = 0.0
    reasons: list[str] = []

    if flat_ratio >= 0.70:
        score += 0.45
        reasons.append(f"flat={flat_ratio:.2f}")
    elif flat_ratio >= 0.52:
        score += 0.25
        reasons.append(f"flat={flat_ratio:.2f}")

    if is_solid_top and is_solid_bot:
        score += 0.35
        reasons.append("solid_top_bot_bars")
    elif is_solid_top or is_solid_bot:
        score += 0.30
        reasons.append("solid_caption_bar")

    if sharp_bw_ratio >= 0.05:
        score += 0.35
        reasons.append(f"bw_edges={sharp_bw_ratio:.3f}")
    elif sharp_bw_ratio >= 0.025:
        score += 0.20
        reasons.append(f"bw_edges={sharp_bw_ratio:.3f}")

    if is_ui_format:
        score += 0.15
        reasons.append(f"fmt={suffix}")

    if is_phone_tall and flat_ratio >= 0.45:
        score += 0.20
        reasons.append("tall_ui_aspect")

    score = min(1.0, score)
    if score < threshold:
        return None

    # Kategorisierung anhand der dominanten Hinweise
    if (is_solid_top or is_solid_bot) and sharp_bw_ratio >= 0.015 and "memes" in categories:
        category = "memes"
    elif (is_ui_format or is_phone_tall) and flat_ratio >= 0.55 and "screenshots" in categories:
        category = "screenshots"
    elif "memes" in categories:
        category = "memes"
    elif "screenshots" in categories:
        category = "screenshots"
    elif "stickers" in categories:
        category = "stickers"
    else:
        category = sorted(categories)[0]

    return MemeResult(
        path=media.source_path,
        category=category,
        confidence=round(score, 4),
        reason="heuristic:" + ",".join(reasons),
        backend="heuristic",
        scores={category: round(score, 4)},
    )


def _parse_clip_spec(spec: str | None) -> tuple[str, str]:
    if not spec:
        return DEFAULT_CLIP_MODEL, DEFAULT_CLIP_PRETRAINED
    if ":" in spec:
        model_name, pretrained = spec.split(":", 1)
        return model_name.strip(), pretrained.strip()
    return spec.strip(), DEFAULT_CLIP_PRETRAINED


def _load_clip(clip_model: str | None):
    import open_clip  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name, pretrained = _parse_clip_spec(clip_model)

    candidates = [(model_name, pretrained)]
    if not clip_model and (CLIP_FALLBACK_MODEL, CLIP_FALLBACK_PRETRAINED) not in candidates:
        candidates.append((CLIP_FALLBACK_MODEL, CLIP_FALLBACK_PRETRAINED))

    last_exc: Exception | None = None
    for m_name, p_tag in candidates:
        try:
            model, _train_tf, preprocess = open_clip.create_model_and_transforms(
                m_name, pretrained=p_tag
            )
            model = model.to(device)
            model.eval()
            tokenizer = open_clip.get_tokenizer(m_name)
            return model, preprocess, tokenizer, device, m_name
        except Exception as exc:
            last_exc = exc

    raise RuntimeError(f"Failed to load OpenCLIP model: {last_exc}")


def _classify_with_clip(
    ambiguous: list[MediaFile],
    threshold: float,
    categories: set[str],
    clip_model: str | None = None,
    progress: Callable[[int, str], None] | None = None,
) -> tuple[list[MemeResult], str]:
    import torch  # type: ignore[import-not-found]

    model, preprocess, tokenizer, device, active_model_name = _load_clip(clip_model)

    # Normalisierte Text-Prototypen für Foto-Subklassen & Nicht-Foto-Kategorien
    def _encode_prototypes(prompt_dict: dict[str, tuple[str, ...]], order: tuple[str, ...]):
        protos = []
        with torch.inference_mode():
            for key in order:
                tokens = tokenizer(list(prompt_dict[key])).to(device)
                feats = model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                proto = feats.mean(dim=0)
                proto = proto / proto.norm()
                protos.append(proto)
        return torch.stack(protos, dim=0)

    photo_features = _encode_prototypes(PHOTO_SUB_PROMPTS, tuple(PHOTO_SUB_PROMPTS.keys()))
    non_photo_features = _encode_prototypes(NON_PHOTO_PROMPTS, NON_PHOTO_ORDER)
    logit_scale = model.logit_scale.exp().clamp(max=100.0)

    results: list[MemeResult] = []
    for start in range(0, len(ambiguous), CLIP_BATCH_SIZE):
        batch_media = ambiguous[start : start + CLIP_BATCH_SIZE]
        tensors = []
        valid_media: list[MediaFile] = []

        for media in batch_media:
            try:
                with Image.open(media.source_path) as img:
                    rgb = ImageOps.exif_transpose(img).convert("RGB")
                    tensors.append(preprocess(rgb))
                    valid_media.append(media)
            except Exception:
                continue

        if tensors:
            batch_tensor = torch.stack(tensors, dim=0).to(device)
            with torch.inference_mode():
                img_features = model.encode_image(batch_tensor)
                img_features = img_features / img_features.norm(dim=-1, keepdim=True)
                photo_logits = logit_scale * (img_features @ photo_features.T)
                best_photo_logits = photo_logits.max(dim=-1).values
                np_logits = logit_scale * (img_features @ non_photo_features.T)
                pair_probs = torch.sigmoid(np_logits - best_photo_logits.unsqueeze(-1)).cpu().tolist()
                np_logits_list = np_logits.cpu().tolist()

            for media, p_row, l_row in zip(valid_media, pair_probs, np_logits_list):
                pair_scores = {cat: float(p) for cat, p in zip(NON_PHOTO_ORDER, p_row)}
                cat_logits = {cat: float(lv) for cat, lv in zip(NON_PHOTO_ORDER, l_row)}

                enabled_scores = {cat: pair_scores[cat] for cat in categories if cat in pair_scores}
                if not enabled_scores:
                    continue

                overall_best_cat = max(cat_logits.items(), key=lambda kv: kv[1])[0]
                best_cat, confidence = max(enabled_scores.items(), key=lambda kv: kv[1])

                # Verhindert Fehlzuordnung (z.B. klares Dokument als Meme), falls beste Kategorie deaktiviert ist
                if (
                    overall_best_cat not in categories
                    and (cat_logits[overall_best_cat] - cat_logits[best_cat]) > 1.0
                ):
                    continue

                if confidence >= threshold:
                    score_map = {
                        "photo": round(1.0 - confidence, 4),
                        **{cat: round(pair_scores[cat], 4) for cat in NON_PHOTO_ORDER},
                    }
                    results.append(
                        MemeResult(
                            path=media.source_path,
                            category=best_cat,
                            confidence=round(confidence, 4),
                            reason=f"clip:{best_cat}",
                            backend=f"clip:{active_model_name}",
                            scores=score_map,
                        )
                    )

        if progress:
            progress(len(batch_media), f"Meme detection ({active_model_name})")

    return results, f"clip:{active_model_name}"


def _clip_available() -> bool:
    try:
        import open_clip  # noqa: F401
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def detect_non_photos(
    files: list[MediaFile],
    backend: str = "auto",
    threshold: float = 0.65,
    categories: Iterable[str] | None = None,
    clip_model: str | None = None,
    progress: Callable[[int, str], None] | None = None,
) -> tuple[dict[str, MemeResult], str]:
    """Erkennt Memes, Screenshots, Sticker (und optional Dokumente) hybrid.

    Rückgabe: `(flagged_by_norm_path, backend_used)`.
    """
    images = [f for f in files if f.media_type == MediaType.IMAGE]
    if not images:
        return {}, "none"

    cat_set = {c.strip().lower() for c in (categories or DEFAULT_MEME_CATEGORIES) if c.strip()}
    cat_set = {c for c in cat_set if c in VALID_MEME_CATEGORIES}
    if not cat_set:
        raise ValueError(
            f"No valid --meme-categories specified. Allowed: {sorted(VALID_MEME_CATEGORIES)}"
        )

    flagged: dict[str, MemeResult] = {}
    ambiguous: list[MediaFile] = []

    # Stage 1 & 2: EXIF fast-pass & deterministic rules
    for media in images:
        fast = _fast_classify(media, cat_set)
        if isinstance(fast, MemeResult):
            flagged[_norm_key(media.source_path)] = fast
            if progress:
                progress(1, "Meme pre-filter")
        elif fast == "photo":
            if progress:
                progress(1, "Camera EXIF (photo)")
        else:
            ambiguous.append(media)

    if not ambiguous:
        return flagged, "hybrid (exif+rules)"

    # Stage 3: CLIP (if available/requested) or visual heuristic fallback
    has_clip = _clip_available()
    if backend == "clip" and not has_clip:
        raise RuntimeError(
            "open_clip / torch is not installed. "
            "Install with: pip install open-clip-torch or use --meme-backend heuristic."
        )

    use_clip = backend == "clip" or (backend == "auto" and has_clip)
    if use_clip:
        try:
            clip_results, clip_label = _classify_with_clip(
                ambiguous=ambiguous,
                threshold=threshold,
                categories=cat_set,
                clip_model=clip_model,
                progress=progress,
            )
            for res in clip_results:
                flagged[_norm_key(res.path)] = res
            return flagged, f"hybrid (exif+{clip_label})"
        except Exception as exc:
            if backend == "clip":
                raise
            warnings.warn(
                f"CLIP detection failed ({exc}); falling back to heuristic.",
                RuntimeWarning,
                stacklevel=2,
            )

    for media in ambiguous:
        res = _classify_heuristic_visual(media, threshold=threshold, categories=cat_set)
        if res is not None:
            flagged[_norm_key(res.path)] = res
        if progress:
            progress(1, "Meme heuristic")
    return flagged, "hybrid (exif+heuristic)"
