"""Tests für die hybride Meme-/Screenshot-/Sticker-Erkennung (memes.py)."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from photomanager.memes import (
    _classify_with_clip_onnx,
    _clip_available,
    _decode_for_clip_onnx,
    _onnx_available,
    detect_non_photos,
)
from photomanager.metadata import (
    EXIF_DATE_TIME_ORIGINAL,
    EXIF_EXPOSURE_TIME,
    EXIF_FNUMBER,
    EXIF_ISO,
    EXIF_MAKE,
    EXIF_MODEL,
    EXIF_SUBIFD_TAG,
    extract_metadata_batch,
)
from photomanager.models import MediaFile, MediaType, MemeResult


def _mf(path: Path, has_camera_exif: bool = False) -> MediaFile:
    st = path.stat()
    return MediaFile(
        source_path=path,
        media_type=MediaType.IMAGE,
        size=st.st_size,
        mtime=st.st_mtime,
        has_camera_exif=has_camera_exif,
    )


def _make_meme_image(path: Path, fmt: str = "JPEG") -> None:
    """Erzeugt ein klassisches Meme mit großem weißem Textbalken oben."""
    img = Image.new("RGB", (600, 600), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Unten ein kontrastierendes "Bild"
    rng = random.Random(42)
    for _ in range(12):
        x0 = rng.randint(0, 520)
        y0 = rng.randint(200, 520)
        draw.rectangle(
            [x0, y0, x0 + rng.randint(40, 120), y0 + rng.randint(40, 120)],
            fill=(rng.randint(30, 220), rng.randint(30, 220), rng.randint(30, 220)),
        )
    # Oben weißer Balken mit fettem schwarzem Meme-Text
    draw.rectangle([0, 0, 600, 180], fill=(255, 255, 255))
    font = None
    for font_candidate in (
        "arial.ttf",
        "arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            font = ImageFont.truetype(font_candidate, 40)
            break
        except OSError:
            continue
    if font is None:
        try:
            font = ImageFont.load_default(size=40)
        except TypeError:
            font = ImageFont.load_default()
    draw.text((24, 30), "WHEN THE CODE", fill=(0, 0, 0), font=font)
    draw.text((24, 95), "WORKS FIRST TRY", fill=(0, 0, 0), font=font)
    img.save(path, format=fmt, quality=92)


def _make_natural_like_image(path: Path) -> None:
    """Erzeugt ein farbreiches Bild ohne Balkenränder und ohne harte S/W-Textkanten."""
    rng = random.Random(7)
    img = Image.new("RGB", (400, 300), (90, 120, 80))
    draw = ImageDraw.Draw(img)
    for _ in range(120):
        x0 = rng.randint(0, 360)
        y0 = rng.randint(0, 260)
        w = rng.randint(20, 90)
        h = rng.randint(20, 90)
        color = (rng.randint(40, 190), rng.randint(45, 195), rng.randint(40, 185))
        draw.ellipse([x0, y0, x0 + w, y0 + h], fill=color)
    img.save(path, format="JPEG", quality=92)


class TestMemes(unittest.TestCase):
    def test_camera_exif_extracted_and_fast_passed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "IMG_1234.jpg"
            img = Image.new("RGB", (200, 150), (100, 140, 180))
            exif = Image.Exif()
            exif[EXIF_MAKE] = "Canon"
            exif[EXIF_MODEL] = "EOS R6"
            sub = exif.get_ifd(EXIF_SUBIFD_TAG)
            sub[EXIF_DATE_TIME_ORIGINAL] = "2024:05:10 12:30:00"
            sub[EXIF_EXPOSURE_TIME] = 0.004
            sub[EXIF_FNUMBER] = 2.8
            sub[EXIF_ISO] = 200
            img.save(path, format="JPEG", exif=exif)

            mf = _mf(path)
            extract_metadata_batch([mf], backend="builtin")
            self.assertTrue(mf.has_camera_exif)

            flagged, used = detect_non_photos([mf], backend="heuristic")
            self.assertEqual(flagged, {})
            self.assertEqual(used, "hybrid (exif+rules)")

    def test_screenshot_filename_and_animated_gif(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shot = root / "Screenshot_20240501_120000.png"
            Image.new("RGB", (400, 800), (255, 255, 255)).save(shot, format="PNG")

            anim = root / "funny.gif"
            frames = [
                Image.new("RGB", (120, 120), (255, 0, 0)),
                Image.new("RGB", (120, 120), (0, 255, 0)),
            ]
            frames[0].save(anim, save_all=True, append_images=frames[1:], duration=100, loop=0)

            flagged, _ = detect_non_photos([_mf(shot), _mf(anim)], backend="heuristic")
            self.assertEqual(len(flagged), 2)
            cats = {r.category for r in flagged.values()}
            self.assertEqual(cats, {"screenshots", "stickers"})

    def test_heuristic_flags_white_bar_meme_and_keeps_natural_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meme = root / "WA0001.jpg"
            natural = root / "WA0002.jpg"
            _make_meme_image(meme, fmt="JPEG")
            _make_natural_like_image(natural)

            flagged, used = detect_non_photos(
                [_mf(meme), _mf(natural)],
                backend="heuristic",
                threshold=0.55,
            )
            self.assertEqual(used, "hybrid (exif+heuristic)")
            flagged_names = {r.path.name for r in flagged.values()}
            self.assertIn("WA0001.jpg", flagged_names)
            self.assertNotIn("WA0002.jpg", flagged_names)

    def test_mocked_clip_respects_categories_and_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "receipt.jpg"
            _make_natural_like_image(doc)
            mf = _mf(doc)

            fake_res = MemeResult(
                path=doc,
                category="documents",
                confidence=0.88,
                reason="clip:documents",
                backend="clip:mock",
                scores={"photo": 0.1, "documents": 0.88},
            )
            with (
                patch("photomanager.memes._clip_available", return_value=True),
                patch("photomanager.memes._classify_with_clip", return_value=([fake_res], "clip:mock")),
            ):
                flagged, used = detect_non_photos(
                    [mf],
                    backend="clip",
                    categories={"memes", "screenshots", "documents"},
                )
            self.assertEqual(used, "hybrid (exif+clip:mock)")
            self.assertEqual(len(flagged), 1)
            self.assertEqual(next(iter(flagged.values())).category, "documents")

    @unittest.skipUnless(_clip_available(), "open_clip nicht installiert")
    def test_real_clip_detects_meme_on_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meme = root / "wa_item.jpg"
            _make_meme_image(meme, fmt="JPEG")

            flagged, used = detect_non_photos(
                [_mf(meme)],
                backend="clip",
                threshold=0.50,
                categories={"memes", "screenshots", "stickers", "documents"},
            )
            self.assertTrue(used.startswith("hybrid (exif+clip:"))
            self.assertEqual(len(flagged), 1)
            res = next(iter(flagged.values()))
            self.assertLess(res.scores["photo"], 0.50)
            self.assertGreater(res.scores["memes"], 0.50)
            self.assertIn(res.category, {"memes", "screenshots", "stickers", "documents"})
            self.assertGreaterEqual(res.confidence, 0.50)

    @unittest.skipUnless(_onnx_available(), "onnxruntime/numpy not installed")
    def test_decode_for_clip_onnx_preserves_exif_orientation(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rotated.jpg"
            # Left half red, right half blue in raw pixels
            img = Image.new("RGB", (400, 200), (0, 0, 255))
            img.paste(Image.new("RGB", (200, 200), (255, 0, 0)), (0, 0))
            exif = img.getexif()
            exif[274] = 6  # Rotate 90 CW -> red moves to top, blue to bottom
            img.save(p, format="JPEG", exif=exif, quality=95)

            decoded = _decode_for_clip_onnx(_mf(p), 256, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), "bilinear")
            self.assertIsNotNone(decoded)
            _media, chw = decoded
            arr = np.asarray(chw)
            top_r, top_b = float(arr[0, 30, 128]), float(arr[2, 30, 128])
            bot_r, bot_b = float(arr[0, 220, 128]), float(arr[2, 220, 128])
            self.assertGreater(top_r, top_b)
            self.assertGreater(bot_b, bot_r)

    def test_mocked_clip_onnx_gpu_scoring_and_category_guard(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meme = root / "meme.jpg"
            doc = root / "doc.jpg"
            photo = root / "photo.jpg"
            for p in (meme, doc, photo):
                Image.new("RGB", (256, 256), (120, 120, 120)).save(p, format="JPEG")

            # Orthogonal 5D basis: [photo_dim, memes_dim, screenshots_dim, stickers_dim, documents_dim]
            photo_features = np.array([[1.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
            non_photo_features = np.array(
                [
                    [0.0, 1.0, 0.0, 0.0, 0.0],  # memes
                    [0.0, 0.0, 1.0, 0.0, 0.0],  # screenshots
                    [0.0, 0.0, 0.0, 1.0, 0.0],  # stickers
                    [0.0, 0.0, 0.0, 0.0, 1.0],  # documents
                ],
                dtype=np.float32,
            )
            fake_meta = {
                "photo_features": photo_features,
                "non_photo_features": non_photo_features,
                "logit_scale": 10.0,
                "input_size": 256,
                "mean": (0.0, 0.0, 0.0),
                "std": (1.0, 1.0, 1.0),
                "interpolation": "bilinear",
            }
            # 0: clear meme, 1: clear document (must NOT be misclassified as meme), 2: real photo
            fake_img_feats = np.array(
                [
                    [0.1, 0.99, 0.0, 0.0, 0.0],
                    [0.05, 0.25, 0.0, 0.0, 0.96],
                    [0.99, 0.05, 0.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            )

            class _FakeSession:
                def __init__(self, *_args, **_kwargs) -> None:
                    pass

                def get_providers(self) -> list[str]:
                    return ["DmlExecutionProvider", "CPUExecutionProvider"]

                def run(self, _outputs, _inputs):
                    return [fake_img_feats]

            import sys
            from types import SimpleNamespace

            fake_ort = SimpleNamespace(
                SessionOptions=lambda: SimpleNamespace(),
                GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99),
                ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0),
                InferenceSession=_FakeSession,
            )

            with (
                patch(
                    "photomanager.memes._ensure_clip_onnx_assets",
                    return_value=(root / "dummy.onnx", fake_meta, "MobileCLIP-S1"),
                ),
                patch(
                    "photomanager.memes._onnx_gpu_providers",
                    return_value=["DmlExecutionProvider"],
                ),
                patch.dict(sys.modules, {"onnxruntime": fake_ort}),
            ):
                results, used = _classify_with_clip_onnx(
                    [_mf(meme), _mf(doc), _mf(photo)],
                    threshold=0.65,
                    categories={"memes", "screenshots", "stickers"},
                )

            self.assertEqual(used, "clip:MobileCLIP-S1 (DirectML GPU)")
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].path, meme)
            self.assertEqual(results[0].category, "memes")
            self.assertEqual(results[0].backend, "clip:MobileCLIP-S1 (DirectML GPU)")
            self.assertGreater(results[0].confidence, 0.99)


if __name__ == "__main__":
    unittest.main()
