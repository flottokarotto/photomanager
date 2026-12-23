"""Optional person detection to move photos containing people into a parallel folder tree."""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from pathlib import Path

from PIL import Image, ImageOps

from photomanager.models import MediaFile, MediaType, PeopleResult

try:  # Optional HEIC/HEIF support
    import pillow_heif  # type: ignore[import-not-found]

    pillow_heif.register_heif_opener()
except ImportError:
    pass

COCO_PERSON_LABEL = 1
DETECTOR_BATCH_SIZE = 16
CLIP_BATCH_SIZE = 32
DEFAULT_MIN_BOX_AREA = 0.004

_PEOPLE_PROMPTS = (
    "a photograph showing one or more people, faces, portraits, friends, or family",
    "a candid photo containing a human person, child, baby, or crowd",
)
_NO_PEOPLE_PROMPTS = (
    "a photograph with no people and no humans, showing only cars, vehicles, landscapes, or buildings",
    "a photo without any person, showing only objects, food, nature, streets, or empty rooms",
)


def _norm_key(path: Path) -> str:
    return os.path.normcase(os.path.realpath(path))


def _detector_available() -> bool:
    try:
        import torch  # noqa: F401
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large  # noqa: F401

        return True
    except ImportError:
        return False


def _clip_available() -> bool:
    try:
        import open_clip  # noqa: F401
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def _detect_with_torchvision(
    images: list[MediaFile],
    threshold: float,
    min_area: float,
    progress: Callable[[int, str], None] | None = None,
) -> tuple[dict[str, PeopleResult], str]:
    import torch  # type: ignore[import-not-found]
    from torchvision.models.detection import (  # type: ignore[import-not-found]
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )
    from torchvision.transforms.functional import to_tensor  # type: ignore[import-not-found]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device)
    model.eval()

    found: dict[str, PeopleResult] = {}
    for start in range(0, len(images), DETECTOR_BATCH_SIZE):
        batch_media = images[start : start + DETECTOR_BATCH_SIZE]
        tensors = []
        meta: list[tuple[MediaFile, int, int]] = []

        for media in batch_media:
            try:
                with Image.open(media.source_path) as img:
                    rgb = ImageOps.exif_transpose(img).convert("RGB")
                    rgb.thumbnail((480, 480))
                    w, h = rgb.size
                    tensors.append(to_tensor(rgb).to(device))
                    meta.append((media, w, h))
            except Exception:
                continue

        if tensors:
            with torch.inference_mode():
                outputs = model(tensors)

            for (media, w, h), out in zip(meta, outputs):
                labels = out["labels"]
                scores = out["scores"]
                boxes = out["boxes"]
                img_area = float(max(1, w * h))

                valid_scores: list[float] = []
                max_area = 0.0
                for lbl, sc, box in zip(labels.tolist(), scores.tolist(), boxes.tolist()):
                    if int(lbl) != COCO_PERSON_LABEL or float(sc) < threshold:
                        continue
                    x1, y1, x2, y2 = box
                    area = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1)) / img_area
                    if area < min_area:
                        continue
                    valid_scores.append(float(sc))
                    if area > max_area:
                        max_area = area

                if valid_scores:
                    found[_norm_key(media.source_path)] = PeopleResult(
                        path=media.source_path,
                        confidence=round(max(valid_scores), 4),
                        person_count=len(valid_scores),
                        max_box_area=round(max_area, 4),
                        backend="detector:ssdlite320",
                    )

        if progress:
            progress(len(batch_media), "People detection (ssdlite320)")

    return found, "detector:ssdlite320"


def _detect_with_clip(
    images: list[MediaFile],
    threshold: float,
    clip_model: str | None = None,
    progress: Callable[[int, str], None] | None = None,
) -> tuple[dict[str, PeopleResult], str]:
    import torch  # type: ignore[import-not-found]
    from photomanager.memes import _load_clip

    model, preprocess, tokenizer, device, model_name = _load_clip(clip_model)

    def _encode(prompts: tuple[str, ...]):
        with torch.inference_mode():
            toks = tokenizer(list(prompts)).to(device)
            feats = model.encode_text(toks)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            proto = feats.mean(dim=0)
            return proto / proto.norm()

    yes_feat = _encode(_PEOPLE_PROMPTS)
    no_feat = _encode(_NO_PEOPLE_PROMPTS)
    logit_scale = model.logit_scale.exp().clamp(max=100.0)

    found: dict[str, PeopleResult] = {}
    for start in range(0, len(images), CLIP_BATCH_SIZE):
        batch_media = images[start : start + CLIP_BATCH_SIZE]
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
            bt = torch.stack(tensors, dim=0).to(device)
            with torch.inference_mode():
                imf = model.encode_image(bt)
                imf = imf / imf.norm(dim=-1, keepdim=True)
                yes_l = logit_scale * (imf @ yes_feat)
                no_l = logit_scale * (imf @ no_feat)
                probs = torch.sigmoid(yes_l - no_l).cpu().tolist()

            for media, prob in zip(valid_media, probs):
                if float(prob) >= threshold:
                    found[_norm_key(media.source_path)] = PeopleResult(
                        path=media.source_path,
                        confidence=round(float(prob), 4),
                        person_count=1,
                        max_box_area=0.0,
                        backend=f"clip:{model_name}",
                    )

        if progress:
            progress(len(batch_media), f"People detection ({model_name})")

    return found, f"clip:{model_name}"


def detect_people(
    files: list[MediaFile],
    backend: str = "auto",
    threshold: float = 0.50,
    min_area: float = DEFAULT_MIN_BOX_AREA,
    clip_model: str | None = None,
    progress: Callable[[int, str], None] | None = None,
) -> tuple[dict[str, PeopleResult], str]:
    """Detect images containing people and return `(people_by_norm_path, backend_used)`."""
    images = [f for f in files if f.media_type == MediaType.IMAGE]
    if not images:
        return {}, "none"

    has_det = _detector_available()
    has_clip = _clip_available()

    if backend == "detector":
        if not has_det:
            raise RuntimeError(
                "torchvision is not installed. Install with: pip install 'photomanager[ai]'."
            )
        return _detect_with_torchvision(images, threshold, min_area, progress=progress)

    if backend == "clip":
        if not has_clip:
            raise RuntimeError(
                "open_clip / torch is not installed. Install with: pip install 'photomanager[ai]'."
            )
        return _detect_with_clip(images, threshold, clip_model=clip_model, progress=progress)

    if has_det:
        try:
            return _detect_with_torchvision(images, threshold, min_area, progress=progress)
        except Exception as exc:
            if not has_clip:
                raise
            warnings.warn(
                f"Person detector failed ({exc}); falling back to OpenCLIP.",
                RuntimeWarning,
                stacklevel=2,
            )

    if has_clip:
        return _detect_with_clip(images, threshold, clip_model=clip_model, progress=progress)

    raise RuntimeError(
        "No person detection backend available. Install with: pip install 'photomanager[ai]'."
    )
