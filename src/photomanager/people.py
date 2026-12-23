"""Optional person (and animal) detection to move photos into a parallel folder tree."""

from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from photomanager.models import MediaFile, MediaType, PeopleResult

try:  # Optional HEIC/HEIF support
    import pillow_heif  # type: ignore[import-not-found]

    pillow_heif.register_heif_opener()
except ImportError:
    pass

COCO_PERSON_LABEL = 1
COCO_ANIMAL_LABELS: frozenset[int] = frozenset(range(16, 26))
DETECTOR_BATCH_SIZE = 16
CLIP_BATCH_SIZE = 32
DEFAULT_MIN_BOX_AREA = 0.002

ONNX_INPUT_SIZE = 320
ONNX_BATCH_SIZE = 16
ONNX_NMS_IOU = 0.55
ONNX_MAX_DETECTIONS = 100
ONNX_MODEL_FILENAME = "ssdlite320_living_v2.onnx"
DECODE_WORKERS = min(8, os.cpu_count() or 4)

_PEOPLE_PROMPTS = (
    "a photograph showing a person's face, portrait, selfie, friends, family, or children",
    "a candid photo of a human person, baby, couple, or people with visible face or full body",
)
_ANIMAL_PROMPTS = (
    "a photograph of a cat, dog, pet, bird, horse, wildlife, or animal",
    "a photo featuring an animal, pet, or zoo creature",
)
_NO_PEOPLE_PROMPTS = (
    "a photograph with no people and no humans, showing only cars, vehicles, landscapes, or buildings",
    "a photo without any person, showing only objects, food, nature, streets, or empty rooms",
)
_NO_LIVING_PROMPTS = (
    "a photograph with no people and no animals, showing only cars, vehicles, landscapes, or buildings",
    "a photo without any person or animal, showing only objects, food, flowers, streets, architecture, or empty rooms",
)
_HAND_ONLY_PROMPTS = (
    "a close-up photo of a hand or fingers holding an object, phone, food, drink, tool, or item with no face visible",
    "a first-person point-of-view photo showing only a hand or arm holding something and no person's face",
)

BORDERLINE_HAND_VETO_MAX_CONF = 0.55
HAND_VETO_MIN_PERSON_PROB = 0.35


def _norm_key(path: Path) -> str:
    return os.path.normcase(os.path.realpath(path))


def _onnx_cache_path() -> Path:
    custom = os.environ.get("PHOTOMANAGER_CACHE_DIR", "").strip()
    cache_dir = Path(custom) if custom else Path.home() / ".cache" / "photomanager"
    return cache_dir / ONNX_MODEL_FILENAME


def _detector_available() -> bool:
    try:
        import torch  # noqa: F401
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large  # noqa: F401

        return True
    except ImportError:
        return False


def _onnx_available() -> bool:
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401

        return True
    except ImportError:
        return False


def _onnx_gpu_providers() -> list[str]:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        available = set(ort.get_available_providers())
    except Exception:
        return []
    return [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in available]


def _onnx_gpu_available() -> bool:
    return _onnx_available() and bool(_onnx_gpu_providers())


def _people_gpu_name() -> str | None:
    providers = _onnx_gpu_providers()
    if "DmlExecutionProvider" in providers:
        return "DirectML"
    if "CUDAExecutionProvider" in providers:
        return "CUDA"
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return "CUDA"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "MPS"
    except Exception:
        pass
    return None


def _clip_available() -> bool:
    try:
        import open_clip  # noqa: F401
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def _nms_boxes(
    boxes: "object",
    scores: "object",
    iou_threshold: float = ONNX_NMS_IOU,
    max_det: int = ONNX_MAX_DETECTIONS,
) -> list[int]:
    import numpy as np  # type: ignore[import-not-found]

    b = np.asarray(boxes, dtype=np.float32)
    s = np.asarray(scores, dtype=np.float32)
    if b.shape[0] == 0:
        return []

    x1 = b[:, 0]
    y1 = b[:, 1]
    x2 = b[:, 2]
    y2 = b[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = s.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]

    return keep


def _ensure_ssdlite320_onnx(cache_path: Path | None = None) -> Path:
    target = cache_path or _onnx_cache_path()
    if target.exists() and target.stat().st_size > 1_000_000:
        return target

    import torch  # type: ignore[import-not-found]
    from torchvision.models.detection import (  # type: ignore[import-not-found]
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )
    from torchvision.models.detection.image_list import ImageList  # type: ignore[import-not-found]

    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    base = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    bbox_clip = float(math.log(1000.0 / 16.0))
    wx, wy, ww, wh = (float(v) for v in base.box_coder.weights)
    size_f = float(ONNX_INPUT_SIZE)

    dummy = torch.zeros(1, 3, ONNX_INPUT_SIZE, ONNX_INPUT_SIZE)
    with torch.inference_mode():
        feats = list(base.backbone(dummy).values())
        anchors = base.anchor_generator(
            ImageList(dummy, [(ONNX_INPUT_SIZE, ONNX_INPUT_SIZE)]), feats
        )[0].detach()

    class _SSDLitePersonCore(torch.nn.Module):
        def __init__(self, det_model: torch.nn.Module, anch: torch.Tensor) -> None:
            super().__init__()
            self.backbone = det_model.backbone
            self.head = det_model.head
            widths = anch[:, 2] - anch[:, 0]
            heights = anch[:, 3] - anch[:, 1]
            self.register_buffer("widths", widths)
            self.register_buffer("heights", heights)
            self.register_buffer("ctr_x", anch[:, 0] + 0.5 * widths)
            self.register_buffer("ctr_y", anch[:, 1] + 0.5 * heights)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            feats_out = list(self.backbone(x).values())
            head_out = self.head(feats_out)
            probs = torch.softmax(head_out["cls_logits"], dim=-1)
            person_scores = probs[:, :, COCO_PERSON_LABEL]
            animal_scores = probs[:, :, 16:26].max(dim=-1).values

            rel = head_out["bbox_regression"]
            dx = rel[..., 0] / wx
            dy = rel[..., 1] / wy
            dw = torch.clamp(rel[..., 2] / ww, max=bbox_clip)
            dh = torch.clamp(rel[..., 3] / wh, max=bbox_clip)

            pred_cx = dx * self.widths + self.ctr_x
            pred_cy = dy * self.heights + self.ctr_y
            half_w = 0.5 * torch.exp(dw) * self.widths
            half_h = 0.5 * torch.exp(dh) * self.heights

            x1 = torch.clamp(pred_cx - half_w, 0.0, size_f)
            y1 = torch.clamp(pred_cy - half_h, 0.0, size_f)
            x2 = torch.clamp(pred_cx + half_w, 0.0, size_f)
            y2 = torch.clamp(pred_cy + half_h, 0.0, size_f)
            person_boxes = torch.stack((x1, y1, x2, y2), dim=-1)
            return person_scores, animal_scores, person_boxes

    core = _SSDLitePersonCore(base, anchors).eval()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".onnx.tmp")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            torch.onnx.export(
                core,
                (dummy,),
                str(tmp_path),
                input_names=["images"],
                output_names=["person_scores", "animal_scores", "person_boxes"],
                dynamic_axes={
                    "images": {0: "batch"},
                    "person_scores": {0: "batch"},
                    "animal_scores": {0: "batch"},
                    "person_boxes": {0: "batch"},
                },
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def _decode_for_onnx(media: MediaFile) -> tuple[MediaFile, "object"] | None:
    import numpy as np  # type: ignore[import-not-found]

    try:
        with Image.open(media.source_path) as img:
            if getattr(img, "format", None) == "JPEG":
                img.draft("RGB", (480, 480))
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            rgb = rgb.resize((ONNX_INPUT_SIZE, ONNX_INPUT_SIZE), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32)
            chw = np.ascontiguousarray((arr * (1.0 / 127.5) - 1.0).transpose(2, 0, 1))
            return media, chw
    except Exception:
        return None


def _decode_batch_onnx(pool: ThreadPoolExecutor, batch_media: list[MediaFile]) -> list[tuple[MediaFile, "object"]]:
    items = list(pool.map(_decode_for_onnx, batch_media))
    return [it for it in items if it is not None]


def _extract_onnx_hits(
    scores_row: Any,
    boxes_row: Any,
    threshold: float,
    min_area: float,
    img_area: float,
) -> tuple[list[float], float]:
    import numpy as np  # type: ignore[import-not-found]

    scores_np = np.asarray(scores_row, dtype=np.float32)
    boxes_np = np.asarray(boxes_row, dtype=np.float32)
    mask = scores_np >= threshold
    if not np.any(mask):
        return [], 0.0
    cand_scores = scores_np[mask]
    cand_boxes = boxes_np[mask]
    keep = _nms_boxes(cand_boxes, cand_scores)

    valid_scores: list[float] = []
    max_area = 0.0
    for k in keep:
        x1, y1, x2, y2 = cand_boxes[k]
        area = float(max(0.0, x2 - x1) * max(0.0, y2 - y1)) / img_area
        if area < min_area:
            continue
        valid_scores.append(float(cand_scores[k]))
        if area > max_area:
            max_area = area
    return valid_scores, max_area


def _detect_with_onnx(
    images: list[MediaFile],
    threshold: float,
    min_area: float,
    include_animals: bool = False,
    progress: Callable[[int, str], None] | None = None,
) -> tuple[dict[str, PeopleResult], str]:
    import numpy as np  # type: ignore[import-not-found]
    import onnxruntime as ort  # type: ignore[import-not-found]

    model_path = _ensure_ssdlite320_onnx()
    gpu_providers = _onnx_gpu_providers()
    providers = [*gpu_providers, "CPUExecutionProvider"]

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if "DmlExecutionProvider" in gpu_providers:
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    session = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    active_provider = session.get_providers()[0]
    if active_provider == "DmlExecutionProvider":
        backend_label = "onnx:ssdlite320 (DirectML GPU)"
    elif active_provider == "CUDAExecutionProvider":
        backend_label = "onnx:ssdlite320 (CUDA GPU)"
    else:
        backend_label = "onnx:ssdlite320 (CPU)"

    chunks = [images[i : i + ONNX_BATCH_SIZE] for i in range(0, len(images), ONNX_BATCH_SIZE)]
    img_area = float(ONNX_INPUT_SIZE * ONNX_INPUT_SIZE)
    found: dict[str, PeopleResult] = {}

    with ThreadPoolExecutor(max_workers=DECODE_WORKERS) as pool:
        pending = pool.submit(_decode_batch_onnx, pool, chunks[0]) if chunks else None
        for idx, batch_media in enumerate(chunks):
            decoded = pending.result() if pending is not None else []
            if idx + 1 < len(chunks):
                pending = pool.submit(_decode_batch_onnx, pool, chunks[idx + 1])
            else:
                pending = None

            if decoded:
                valid_media = [m for m, _ in decoded]
                batch_arr = np.stack([a for _, a in decoded], axis=0)
                outputs = session.run(None, {"images": batch_arr})
                if len(outputs) == 3:
                    person_scores_b, animal_scores_b, boxes_b = outputs
                else:
                    person_scores_b, boxes_b = outputs
                    animal_scores_b = None

                for i, (media, p_row, b_row) in enumerate(
                    zip(valid_media, person_scores_b, boxes_b)
                ):
                    p_scores, p_area = _extract_onnx_hits(p_row, b_row, threshold, min_area, img_area)
                    if p_scores:
                        found[_norm_key(media.source_path)] = PeopleResult(
                            path=media.source_path,
                            confidence=round(max(p_scores), 4),
                            person_count=len(p_scores),
                            max_box_area=round(p_area, 4),
                            category="person",
                            backend=backend_label,
                        )
                    elif include_animals and animal_scores_b is not None:
                        a_scores, a_area = _extract_onnx_hits(
                            animal_scores_b[i], b_row, threshold, min_area, img_area
                        )
                        if a_scores:
                            found[_norm_key(media.source_path)] = PeopleResult(
                                path=media.source_path,
                                confidence=round(max(a_scores), 4),
                                person_count=len(a_scores),
                                max_box_area=round(a_area, 4),
                                category="animal",
                                backend=backend_label,
                            )

            if progress:
                progress(len(batch_media), f"People detection ({backend_label})")

    return found, backend_label


def _decode_for_torchvision(media: MediaFile) -> tuple[MediaFile, Image.Image, int, int] | None:
    try:
        with Image.open(media.source_path) as img:
            if getattr(img, "format", None) == "JPEG":
                img.draft("RGB", (480, 480))
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            rgb.thumbnail((480, 480))
            w, h = rgb.size
            return media, rgb, w, h
    except Exception:
        return None


def _detect_with_torchvision(
    images: list[MediaFile],
    threshold: float,
    min_area: float,
    include_animals: bool = False,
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
    with ThreadPoolExecutor(max_workers=DECODE_WORKERS) as pool:
        for start in range(0, len(images), DETECTOR_BATCH_SIZE):
            batch_media = images[start : start + DETECTOR_BATCH_SIZE]
            tensors = []
            meta: list[tuple[MediaFile, int, int]] = []

            for item in pool.map(_decode_for_torchvision, batch_media):
                if item is None:
                    continue
                media, rgb, w, h = item
                tensors.append(to_tensor(rgb).to(device))
                meta.append((media, w, h))

            if tensors:
                with torch.inference_mode():
                    outputs = model(tensors)

                for (media, w, h), out in zip(meta, outputs):
                    labels = out["labels"]
                    scores = out["scores"]
                    boxes = out["boxes"]
                    img_area = float(max(1, w * h))

                    p_scores: list[float] = []
                    p_max_area = 0.0
                    a_scores: list[float] = []
                    a_max_area = 0.0
                    for lbl, sc, box in zip(labels.tolist(), scores.tolist(), boxes.tolist()):
                        lbl_i = int(lbl)
                        sc_f = float(sc)
                        if sc_f < threshold:
                            continue
                        is_person = lbl_i == COCO_PERSON_LABEL
                        is_animal = include_animals and lbl_i in COCO_ANIMAL_LABELS
                        if not is_person and not is_animal:
                            continue
                        x1, y1, x2, y2 = box
                        area = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1)) / img_area
                        if area < min_area:
                            continue
                        if is_person:
                            p_scores.append(sc_f)
                            if area > p_max_area:
                                p_max_area = area
                        else:
                            a_scores.append(sc_f)
                            if area > a_max_area:
                                a_max_area = area

                    if p_scores:
                        found[_norm_key(media.source_path)] = PeopleResult(
                            path=media.source_path,
                            confidence=round(max(p_scores), 4),
                            person_count=len(p_scores),
                            max_box_area=round(p_max_area, 4),
                            category="person",
                            backend="detector:ssdlite320",
                        )
                    elif a_scores:
                        found[_norm_key(media.source_path)] = PeopleResult(
                            path=media.source_path,
                            confidence=round(max(a_scores), 4),
                            person_count=len(a_scores),
                            max_box_area=round(a_max_area, 4),
                            category="animal",
                            backend="detector:ssdlite320",
                        )

            if progress:
                progress(len(batch_media), "People detection (ssdlite320)")

    return found, "detector:ssdlite320"


def _people_prompt_hash() -> str:
    payload = json.dumps(
        {
            "yes_people": _PEOPLE_PROMPTS,
            "yes_animal": _ANIMAL_PROMPTS,
            "no_people": _NO_PEOPLE_PROMPTS,
            "no_living": _NO_LIVING_PROMPTS,
            "no_hand": _HAND_ONLY_PROMPTS,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _ensure_people_clip_onnx_assets(clip_model: str | None) -> tuple[Path, dict[str, Any], str]:
    import numpy as np  # type: ignore[import-not-found]
    from photomanager.memes import (
        _clip_cache_dir,
        _clip_cache_paths,
        _ensure_clip_onnx_assets,
        _load_clip_full,
        _parse_clip_spec,
        _sanitize_cache_part,
    )

    req_model, req_pretrained = _parse_clip_spec(clip_model)
    onnx_path, _meme_proto = _clip_cache_paths(req_model, req_pretrained)
    proto_path = _clip_cache_dir() / (
        f"clip_people_proto_{_sanitize_cache_part(req_model)}_"
        f"{_sanitize_cache_part(req_pretrained)}_{_people_prompt_hash()}.npz"
    )

    if onnx_path.exists() and onnx_path.stat().st_size > 1_000_000 and proto_path.exists():
        with np.load(proto_path, allow_pickle=False) as data:
            meta: dict[str, Any] = {
                "yes_people": np.asarray(data["yes_people"], dtype=np.float32),
                "yes_animal": np.asarray(data["yes_animal"], dtype=np.float32),
                "no_people": np.asarray(data["no_people"], dtype=np.float32),
                "no_living": np.asarray(data["no_living"], dtype=np.float32),
                "no_hand": np.asarray(data["no_hand"], dtype=np.float32),
                "logit_scale": float(data["logit_scale"]),
                "input_size": int(data["input_size"]),
                "mean": tuple(float(v) for v in data["mean"]),
                "std": tuple(float(v) for v in data["std"]),
                "interpolation": str(data["interpolation"].item()),
            }
        return onnx_path, meta, req_model

    # Reuse the shared CLIP visual ONNX encoder from memes.py
    onnx_path, meme_meta, active_model_name = _ensure_clip_onnx_assets(clip_model)
    active_model, active_pretrained = _parse_clip_spec(clip_model)
    if active_model_name != active_model:
        active_model = active_model_name
    proto_path = _clip_cache_dir() / (
        f"clip_people_proto_{_sanitize_cache_part(active_model)}_"
        f"{_sanitize_cache_part(active_pretrained)}_{_people_prompt_hash()}.npz"
    )

    if not proto_path.exists():
        import torch  # type: ignore[import-not-found]

        model, _preprocess, tokenizer, device, _m_name, _p_tag = _load_clip_full(clip_model)

        def _enc(prompts: tuple[str, ...]):
            with torch.inference_mode():
                toks = tokenizer(list(prompts)).to(device)
                feats = model.encode_text(toks)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                proto = feats.mean(dim=0)
                return (proto / proto.norm()).cpu().numpy().astype(np.float32)

        yes_people = _enc(_PEOPLE_PROMPTS)
        yes_animal = _enc(_ANIMAL_PROMPTS)
        no_people = _enc(_NO_PEOPLE_PROMPTS)
        no_living = _enc(_NO_LIVING_PROMPTS)
        no_hand = _enc(_HAND_ONLY_PROMPTS)
        logit_scale = float(model.logit_scale.exp().clamp(max=100.0).item())
        input_size = int(meme_meta["input_size"])
        mean = tuple(float(v) for v in meme_meta["mean"])
        std = tuple(float(v) for v in meme_meta["std"])
        interpolation = str(meme_meta["interpolation"])

        proto_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_proto = proto_path.with_suffix(".npz.tmp")
        try:
            with open(tmp_proto, "wb") as fh:
                np.savez(
                    fh,
                    yes_people=yes_people,
                    yes_animal=yes_animal,
                    no_people=no_people,
                    no_living=no_living,
                    no_hand=no_hand,
                    logit_scale=np.float32(logit_scale),
                    input_size=np.int32(input_size),
                    mean=np.asarray(mean, dtype=np.float32),
                    std=np.asarray(std, dtype=np.float32),
                    interpolation=np.asarray(interpolation),
                )
            os.replace(tmp_proto, proto_path)
        except Exception:
            if tmp_proto.exists():
                try:
                    tmp_proto.unlink()
                except OSError:
                    pass
            raise

    with np.load(proto_path, allow_pickle=False) as data:
        meta = {
            "yes_people": np.asarray(data["yes_people"], dtype=np.float32),
            "yes_animal": np.asarray(data["yes_animal"], dtype=np.float32),
            "no_people": np.asarray(data["no_people"], dtype=np.float32),
            "no_living": np.asarray(data["no_living"], dtype=np.float32),
            "no_hand": np.asarray(data["no_hand"], dtype=np.float32),
            "logit_scale": float(data["logit_scale"]),
            "input_size": int(data["input_size"]),
            "mean": tuple(float(v) for v in data["mean"]),
            "std": tuple(float(v) for v in data["std"]),
            "interpolation": str(data["interpolation"].item()),
        }
    return onnx_path, meta, active_model_name


def _veto_hand_only_clip(
    images: list[MediaFile],
    clip_model: str | None = None,
) -> set[str]:
    """Return normalized paths of borderline detections that look like hand-only close-ups."""
    if not images:
        return set()

    import numpy as np  # type: ignore[import-not-found]

    vetoed: set[str] = set()
    if _onnx_gpu_available():
        import onnxruntime as ort  # type: ignore[import-not-found]
        from photomanager.memes import _decode_batch_clip_onnx

        onnx_path, meta, _active_model = _ensure_people_clip_onnx_assets(clip_model)
        gpu_providers = _onnx_gpu_providers()
        providers = [*gpu_providers, "CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if "DmlExecutionProvider" in gpu_providers:
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        yes_people = meta["yes_people"]
        no_hand = meta["no_hand"]
        logit_scale = float(meta["logit_scale"])
        input_size = int(meta["input_size"])
        mean = meta["mean"]
        std = meta["std"]
        interpolation = str(meta["interpolation"])

        chunks = [images[i : i + CLIP_BATCH_SIZE] for i in range(0, len(images), CLIP_BATCH_SIZE)]
        with ThreadPoolExecutor(max_workers=DECODE_WORKERS) as pool:
            for batch_media in chunks:
                decoded = _decode_batch_clip_onnx(pool, batch_media, input_size, mean, std, interpolation)
                if not decoded:
                    continue
                valid_media = [m for m, _ in decoded]
                batch_arr = np.stack([a for _, a in decoded], axis=0)
                imf = np.asarray(session.run(None, {"images": batch_arr})[0], dtype=np.float32)
                p_l = logit_scale * (imf @ yes_people)
                h_l = logit_scale * (imf @ no_hand)
                p_vs_hand = (1.0 / (1.0 + np.exp(-np.clip(p_l - h_l, -60.0, 60.0)))).tolist()
                for media, ph in zip(valid_media, p_vs_hand):
                    if float(ph) < HAND_VETO_MIN_PERSON_PROB:
                        vetoed.add(_norm_key(media.source_path))
        return vetoed

    import torch  # type: ignore[import-not-found]
    from photomanager.memes import _load_clip

    model, preprocess, tokenizer, device, _model_name = _load_clip(clip_model)

    def _encode(prompts: tuple[str, ...]):
        with torch.inference_mode():
            toks = tokenizer(list(prompts)).to(device)
            feats = model.encode_text(toks)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            proto = feats.mean(dim=0)
            return proto / proto.norm()

    def _decode_clip(media: MediaFile):
        try:
            with Image.open(media.source_path) as img:
                if getattr(img, "format", None) == "JPEG":
                    img.draft("RGB", (480, 480))
                rgb = ImageOps.exif_transpose(img).convert("RGB")
                return media, preprocess(rgb)
        except Exception:
            return None

    yes_feat = _encode(_PEOPLE_PROMPTS)
    hand_feat = _encode(_HAND_ONLY_PROMPTS)
    logit_scale = model.logit_scale.exp().clamp(max=100.0)

    with ThreadPoolExecutor(max_workers=DECODE_WORKERS) as pool:
        for start in range(0, len(images), CLIP_BATCH_SIZE):
            batch_media = images[start : start + CLIP_BATCH_SIZE]
            tensors = []
            valid_media: list[MediaFile] = []
            for item in pool.map(_decode_clip, batch_media):
                if item is None:
                    continue
                media, tensor = item
                tensors.append(tensor)
                valid_media.append(media)
            if not tensors:
                continue
            bt = torch.stack(tensors, dim=0).to(device)
            with torch.inference_mode():
                imf = model.encode_image(bt)
                imf = imf / imf.norm(dim=-1, keepdim=True)
                p_l = logit_scale * (imf @ yes_feat)
                h_l = logit_scale * (imf @ hand_feat)
                p_vs_hand = torch.sigmoid(p_l - h_l).cpu().tolist()
            for media, ph in zip(valid_media, p_vs_hand):
                if float(ph) < HAND_VETO_MIN_PERSON_PROB:
                    vetoed.add(_norm_key(media.source_path))
    return vetoed


def _detect_with_clip_onnx(
    images: list[MediaFile],
    threshold: float,
    clip_model: str | None = None,
    include_animals: bool = False,
    progress: Callable[[int, str], None] | None = None,
) -> tuple[dict[str, PeopleResult], str]:
    import numpy as np  # type: ignore[import-not-found]
    import onnxruntime as ort  # type: ignore[import-not-found]
    from photomanager.memes import _decode_batch_clip_onnx

    onnx_path, meta, active_model_name = _ensure_people_clip_onnx_assets(clip_model)
    gpu_providers = _onnx_gpu_providers()
    providers = [*gpu_providers, "CPUExecutionProvider"]

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if "DmlExecutionProvider" in gpu_providers:
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    active_provider = session.get_providers()[0]
    if active_provider == "DmlExecutionProvider":
        backend_label = f"clip:{active_model_name} (DirectML GPU)"
    elif active_provider == "CUDAExecutionProvider":
        backend_label = f"clip:{active_model_name} (CUDA GPU)"
    else:
        backend_label = f"clip:{active_model_name} (ONNX CPU)"

    yes_people = meta["yes_people"]
    yes_animal = meta["yes_animal"]
    no_feat = meta["no_living"] if include_animals else meta["no_people"]
    no_hand = meta.get("no_hand")
    logit_scale = float(meta["logit_scale"])
    input_size = int(meta["input_size"])
    mean = meta["mean"]
    std = meta["std"]
    interpolation = str(meta["interpolation"])

    chunks = [images[i : i + CLIP_BATCH_SIZE] for i in range(0, len(images), CLIP_BATCH_SIZE)]
    found: dict[str, PeopleResult] = {}

    with ThreadPoolExecutor(max_workers=DECODE_WORKERS) as pool:
        pending = (
            pool.submit(
                _decode_batch_clip_onnx, pool, chunks[0], input_size, mean, std, interpolation
            )
            if chunks
            else None
        )
        for idx, batch_media in enumerate(chunks):
            decoded = pending.result() if pending is not None else []
            if idx + 1 < len(chunks):
                pending = pool.submit(
                    _decode_batch_clip_onnx,
                    pool,
                    chunks[idx + 1],
                    input_size,
                    mean,
                    std,
                    interpolation,
                )
            else:
                pending = None

            if decoded:
                valid_media = [m for m, _ in decoded]
                batch_arr = np.stack([a for _, a in decoded], axis=0)
                imf = np.asarray(session.run(None, {"images": batch_arr})[0], dtype=np.float32)
                no_l = logit_scale * (imf @ no_feat)
                best_no_p = np.maximum(no_l, logit_scale * (imf @ no_hand)) if no_hand is not None else no_l
                p_l = logit_scale * (imf @ yes_people)
                p_probs = (1.0 / (1.0 + np.exp(-np.clip(p_l - best_no_p, -60.0, 60.0)))).tolist()
                if include_animals:
                    a_l = logit_scale * (imf @ yes_animal)
                    a_probs = (1.0 / (1.0 + np.exp(-np.clip(a_l - no_l, -60.0, 60.0)))).tolist()
                else:
                    a_probs = [0.0] * len(valid_media)

                for media, p_prob, a_prob in zip(valid_media, p_probs, a_probs):
                    if float(p_prob) >= threshold:
                        found[_norm_key(media.source_path)] = PeopleResult(
                            path=media.source_path,
                            confidence=round(float(p_prob), 4),
                            person_count=1,
                            max_box_area=0.0,
                            category="person",
                            backend=backend_label,
                        )
                    elif include_animals and float(a_prob) >= threshold:
                        found[_norm_key(media.source_path)] = PeopleResult(
                            path=media.source_path,
                            confidence=round(float(a_prob), 4),
                            person_count=1,
                            max_box_area=0.0,
                            category="animal",
                            backend=backend_label,
                        )

            if progress:
                progress(len(batch_media), f"People rescue ({backend_label})")

    return found, backend_label


def _detect_with_clip(
    images: list[MediaFile],
    threshold: float,
    clip_model: str | None = None,
    include_animals: bool = False,
    progress: Callable[[int, str], None] | None = None,
) -> tuple[dict[str, PeopleResult], str]:
    if _onnx_gpu_available():
        try:
            return _detect_with_clip_onnx(
                images=images,
                threshold=threshold,
                clip_model=clip_model,
                include_animals=include_animals,
                progress=progress,
            )
        except Exception as exc:
            warnings.warn(
                f"ONNX GPU CLIP people detection failed ({exc}); falling back to PyTorch.",
                RuntimeWarning,
                stacklevel=2,
            )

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

    def _decode_clip(media: MediaFile):
        try:
            with Image.open(media.source_path) as img:
                if getattr(img, "format", None) == "JPEG":
                    img.draft("RGB", (480, 480))
                rgb = ImageOps.exif_transpose(img).convert("RGB")
                return media, preprocess(rgb)
        except Exception:
            return None

    yes_feat = _encode(_PEOPLE_PROMPTS)
    yes_animal_feat = _encode(_ANIMAL_PROMPTS) if include_animals else None
    no_feat = _encode(_NO_LIVING_PROMPTS if include_animals else _NO_PEOPLE_PROMPTS)
    no_hand_feat = _encode(_HAND_ONLY_PROMPTS)
    logit_scale = model.logit_scale.exp().clamp(max=100.0)

    found: dict[str, PeopleResult] = {}
    with ThreadPoolExecutor(max_workers=DECODE_WORKERS) as pool:
        for start in range(0, len(images), CLIP_BATCH_SIZE):
            batch_media = images[start : start + CLIP_BATCH_SIZE]
            tensors = []
            valid_media: list[MediaFile] = []

            for item in pool.map(_decode_clip, batch_media):
                if item is None:
                    continue
                media, tensor = item
                tensors.append(tensor)
                valid_media.append(media)

            if tensors:
                bt = torch.stack(tensors, dim=0).to(device)
                with torch.inference_mode():
                    imf = model.encode_image(bt)
                    imf = imf / imf.norm(dim=-1, keepdim=True)
                    no_l = logit_scale * (imf @ no_feat)
                    best_no_p = torch.maximum(no_l, logit_scale * (imf @ no_hand_feat))
                    p_l = logit_scale * (imf @ yes_feat)
                    p_probs = torch.sigmoid(p_l - best_no_p).cpu().tolist()
                    if yes_animal_feat is not None:
                        a_l = logit_scale * (imf @ yes_animal_feat)
                        a_probs = torch.sigmoid(a_l - no_l).cpu().tolist()
                    else:
                        a_probs = [0.0] * len(valid_media)

                for media, p_prob, a_prob in zip(valid_media, p_probs, a_probs):
                    if float(p_prob) >= threshold:
                        found[_norm_key(media.source_path)] = PeopleResult(
                            path=media.source_path,
                            confidence=round(float(p_prob), 4),
                            person_count=1,
                            max_box_area=0.0,
                            category="person",
                            backend=f"clip:{model_name}",
                        )
                    elif include_animals and float(a_prob) >= threshold:
                        found[_norm_key(media.source_path)] = PeopleResult(
                            path=media.source_path,
                            confidence=round(float(a_prob), 4),
                            person_count=1,
                            max_box_area=0.0,
                            category="animal",
                            backend=f"clip:{model_name}",
                        )

            if progress:
                progress(len(batch_media), f"People detection ({model_name})")

    return found, f"clip:{model_name}"


def _run_hybrid(
    images: list[MediaFile],
    threshold: float,
    min_area: float,
    clip_model: str | None = None,
    include_animals: bool = False,
    progress: Callable[[int, str], None] | None = None,
) -> tuple[dict[str, PeopleResult], str]:
    has_onnx_gpu = _onnx_gpu_available()
    has_det = _detector_available()
    has_clip = _clip_available()

    if has_onnx_gpu and (_onnx_cache_path().exists() or has_det):
        found, det_used = _detect_with_onnx(
            images, threshold, min_area, include_animals=include_animals, progress=None
        )
    elif has_det:
        found, det_used = _detect_with_torchvision(
            images, threshold, min_area, include_animals=include_animals, progress=None
        )
    else:
        return _detect_with_clip(
            images,
            threshold=threshold,
            clip_model=clip_model,
            include_animals=include_animals,
            progress=progress,
        )

    vetoed_keys: set[str] = set()
    borderline = [
        m
        for m in images
        if (r := found.get(_norm_key(m.source_path))) is not None
        and r.category == "person"
        and r.confidence < BORDERLINE_HAND_VETO_MAX_CONF
    ]
    if borderline and (has_clip or has_onnx_gpu):
        try:
            vetoed_keys = _veto_hand_only_clip(borderline, clip_model=clip_model)
            for key in vetoed_keys:
                found.pop(key, None)
        except Exception as exc:
            warnings.warn(
                f"Hand-only veto failed ({exc}); keeping Stage 1 detections.",
                RuntimeWarning,
                stacklevel=2,
            )

    stage1_done = len(found) + len(vetoed_keys)
    if progress and stage1_done:
        progress(stage1_done, f"Stage 1 ({det_used})")

    unmatched = [
        m
        for m in images
        if _norm_key(m.source_path) not in found and _norm_key(m.source_path) not in vetoed_keys
    ]
    if not unmatched or (not has_clip and not has_onnx_gpu):
        if progress and unmatched:
            progress(len(unmatched), f"People detection ({det_used})")
        return found, det_used

    clip_rescue_thr = min(0.85, max(0.78, threshold + 0.36))
    try:
        rescued, clip_used = _detect_with_clip(
            unmatched,
            threshold=clip_rescue_thr,
            clip_model=clip_model,
            include_animals=include_animals,
            progress=progress,
        )
        found.update(rescued)
        return found, f"hybrid ({det_used} + {clip_used})"
    except Exception as exc:
        warnings.warn(
            f"CLIP rescue stage failed ({exc}); keeping detector results.",
            RuntimeWarning,
            stacklevel=2,
        )
        if progress and unmatched:
            progress(len(unmatched), f"People detection ({det_used})")
        return found, det_used


def detect_people(
    files: list[MediaFile],
    backend: str = "auto",
    threshold: float = 0.42,
    min_area: float = DEFAULT_MIN_BOX_AREA,
    clip_model: str | None = None,
    include_animals: bool = False,
    progress: Callable[[int, str], None] | None = None,
) -> tuple[dict[str, PeopleResult], str]:
    """Detect images containing people (and optionally animals) and return `(by_norm_path, backend_used)`."""
    images = [f for f in files if f.media_type == MediaType.IMAGE]
    if not images:
        return {}, "none"

    has_onnx = _onnx_available()
    has_onnx_gpu = _onnx_gpu_available()
    has_det = _detector_available()
    has_clip = _clip_available()

    if backend == "hybrid":
        return _run_hybrid(
            images,
            threshold=threshold,
            min_area=min_area,
            clip_model=clip_model,
            include_animals=include_animals,
            progress=progress,
        )

    if backend == "onnx":
        if not has_onnx:
            raise RuntimeError(
                "onnxruntime is not installed. Install with: pip install 'photomanager[directml]'."
            )
        return _detect_with_onnx(
            images, threshold, min_area, include_animals=include_animals, progress=progress
        )

    if backend == "detector":
        if not has_det:
            raise RuntimeError(
                "torchvision is not installed. Install with: pip install 'photomanager[ai]'."
            )
        return _detect_with_torchvision(
            images, threshold, min_area, include_animals=include_animals, progress=progress
        )

    if backend == "clip":
        if not has_clip and not has_onnx_gpu:
            raise RuntimeError(
                "open_clip / torch is not installed. Install with: pip install 'photomanager[ai]'."
            )
        return _detect_with_clip(
            images,
            threshold,
            clip_model=clip_model,
            include_animals=include_animals,
            progress=progress,
        )

    if (has_onnx_gpu or has_det) and has_clip:
        try:
            return _run_hybrid(
                images,
                threshold=threshold,
                min_area=min_area,
                clip_model=clip_model,
                include_animals=include_animals,
                progress=progress,
            )
        except Exception as exc:
            warnings.warn(
                f"Hybrid person detector failed ({exc}); falling back.",
                RuntimeWarning,
                stacklevel=2,
            )

    if has_onnx_gpu and (_onnx_cache_path().exists() or has_det):
        try:
            return _detect_with_onnx(
                images, threshold, min_area, include_animals=include_animals, progress=progress
            )
        except Exception as exc:
            if not has_det and not has_clip:
                raise
            warnings.warn(
                f"ONNX GPU person detector failed ({exc}); falling back.",
                RuntimeWarning,
                stacklevel=2,
            )

    if has_det:
        try:
            return _detect_with_torchvision(
                images, threshold, min_area, include_animals=include_animals, progress=progress
            )
        except Exception as exc:
            if not has_clip:
                raise
            warnings.warn(
                f"Person detector failed ({exc}); falling back to OpenCLIP.",
                RuntimeWarning,
                stacklevel=2,
            )

    if has_onnx and _onnx_cache_path().exists():
        return _detect_with_onnx(
            images, threshold, min_area, include_animals=include_animals, progress=progress
        )

    if has_clip:
        return _detect_with_clip(
            images,
            threshold,
            clip_model=clip_model,
            include_animals=include_animals,
            progress=progress,
        )

    raise RuntimeError(
        "No person detection backend available. Install with: pip install 'photomanager[ai]'."
    )
