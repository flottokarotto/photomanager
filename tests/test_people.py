"""Tests for optional people detection and parallel people/ folder routing."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from photomanager.models import MediaFile, MediaType, PeopleResult
from photomanager.organizer import render_target_dir
from photomanager.people import (
    _decode_for_onnx,
    _detector_available,
    _nms_boxes,
    _onnx_available,
    _onnx_gpu_available,
    detect_people,
)


def _mf(path: Path, taken_at: datetime | None = None) -> MediaFile:
    st = path.stat() if path.exists() else None
    return MediaFile(
        source_path=path,
        media_type=MediaType.IMAGE,
        size=st.st_size if st else 0,
        mtime=st.st_mtime if st else 0.0,
        taken_at=taken_at,
    )


def _fake_ort_module(session_cls):
    from types import SimpleNamespace

    return SimpleNamespace(
        SessionOptions=lambda: SimpleNamespace(),
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99),
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0),
        InferenceSession=session_cls,
    )


class TestPeople(unittest.TestCase):
    def test_render_target_dir_type_override(self) -> None:
        dest = Path("D:/Out")
        mf = _mf(Path("C:/In/pic.jpg"), taken_at=datetime(2023, 5, 14, 10, 0, 0))
        self.assertEqual(
            render_target_dir(dest, mf, "type/YYYY/MM", type_override="people"),
            dest / "people" / "2023" / "05",
        )
        self.assertEqual(
            render_target_dir(dest, mf, "YYYY/MM", type_override="people"),
            dest / "people" / "2023" / "05",
        )
        mf_unk = _mf(Path("C:/In/pic.jpg"), taken_at=None)
        self.assertEqual(
            render_target_dir(dest, mf_unk, "type/YYYY/MM", type_override="people"),
            dest / "people" / "Unknown_Date",
        )

    def test_mocked_detector_filters_label_threshold_and_min_area(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            car = root / "car.jpg"
            tiny = root / "tiny_bg.jpg"
            person = root / "friend.jpg"
            for p in (car, tiny, person):
                Image.new("RGB", (400, 300), (100, 100, 100)).save(p, format="JPEG")

            fake_outputs = [
                # car only (COCO label 3)
                {
                    "labels": torch.tensor([3]),
                    "scores": torch.tensor([0.95]),
                    "boxes": torch.tensor([[20.0, 20.0, 300.0, 250.0]]),
                },
                # tiny background person (area < 0.004)
                {
                    "labels": torch.tensor([1]),
                    "scores": torch.tensor([0.90]),
                    "boxes": torch.tensor([[10.0, 10.0, 20.0, 20.0]]),
                },
                # real foreground person (label 1, score 0.92, large area)
                {
                    "labels": torch.tensor([1]),
                    "scores": torch.tensor([0.92]),
                    "boxes": torch.tensor([[80.0, 40.0, 300.0, 280.0]]),
                },
            ]

            class _FakeModel:
                def to(self, _d):
                    return self

                def eval(self):
                    return self

                def __call__(self, _tensors):
                    return fake_outputs

            with patch(
                "torchvision.models.detection.ssdlite320_mobilenet_v3_large",
                return_value=_FakeModel(),
            ):
                found, used = detect_people(
                    [_mf(car), _mf(tiny), _mf(person)],
                    backend="detector",
                    threshold=0.50,
                    min_area=0.004,
                )

            self.assertEqual(used, "detector:ssdlite320")
            self.assertEqual(len(found), 1)
            res = next(iter(found.values()))
            self.assertEqual(res.path, person)
            self.assertIsInstance(res, PeopleResult)
            self.assertGreaterEqual(res.confidence, 0.9)

    @unittest.skipUnless(_detector_available(), "torchvision not installed")
    def test_real_ssdlite320_blank_image_has_no_people(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blank = Path(tmp) / "blank.jpg"
            Image.new("RGB", (320, 240), (60, 120, 180)).save(blank, format="JPEG")
            found, used = detect_people([_mf(blank)], backend="detector", threshold=0.50)
            self.assertEqual(used, "detector:ssdlite320")
            self.assertEqual(found, {})

    def test_nms_boxes_suppresses_overlap_and_keeps_distinct(self) -> None:
        boxes = [
            [10.0, 10.0, 100.0, 100.0],  # best
            [12.0, 12.0, 98.0, 98.0],    # high overlap with best -> suppressed
            [200.0, 200.0, 300.0, 300.0],  # distinct -> kept
            [50.0, 50.0, 50.0, 50.0],    # zero-area edge case
        ]
        scores = [0.95, 0.90, 0.85, 0.50]
        keep = _nms_boxes(boxes, scores, iou_threshold=0.55)
        self.assertEqual(keep, [0, 2, 3])

    def test_mocked_onnx_backend_filters_threshold_nms_and_min_area(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            below = root / "below.jpg"
            tiny = root / "tiny.jpg"
            person = root / "person.jpg"
            for p in (below, tiny, person):
                Image.new("RGB", (320, 320), (100, 100, 100)).save(p, format="JPEG")

            scores = np.zeros((3, 10), dtype=np.float32)
            boxes = np.zeros((3, 10, 4), dtype=np.float32)

            # Image 0: below threshold
            scores[0, 0] = 0.40
            boxes[0, 0] = [10, 10, 200, 200]

            # Image 1: high score, tiny box (< 0.004 of 320*320=102400 -> 409.6 px^2)
            scores[1, 0] = 0.92
            boxes[1, 0] = [10, 10, 20, 20]  # area = 100

            # Image 2: two overlapping boxes for same person + one distinct smaller person
            scores[2, 0] = 0.95
            boxes[2, 0] = [20, 20, 180, 260]
            scores[2, 1] = 0.88
            boxes[2, 1] = [24, 24, 178, 256]  # overlaps box 0 -> suppressed by NMS
            scores[2, 2] = 0.72
            boxes[2, 2] = [220, 80, 300, 260]  # distinct -> kept

            class _FakeSession:
                def __init__(self, *_args, **_kwargs) -> None:
                    pass

                def get_providers(self) -> list[str]:
                    return ["DmlExecutionProvider", "CPUExecutionProvider"]

                def run(self, _outputs, inputs):
                    self.last_shape = inputs["images"].shape
                    return scores, boxes

            import sys

            with (
                patch("photomanager.people._ensure_ssdlite320_onnx", return_value=root / "dummy.onnx"),
                patch("photomanager.people._onnx_available", return_value=True),
                patch.dict(sys.modules, {"onnxruntime": _fake_ort_module(_FakeSession)}),
            ):
                found, used = detect_people(
                    [_mf(below), _mf(tiny), _mf(person)],
                    backend="onnx",
                    threshold=0.50,
                    min_area=0.004,
                )

            self.assertEqual(used, "onnx:ssdlite320 (DirectML GPU)")
            self.assertEqual(len(found), 1)
            res = next(iter(found.values()))
            self.assertEqual(res.path, person)
            self.assertEqual(res.person_count, 2)
            self.assertAlmostEqual(res.confidence, 0.95, places=3)

    @unittest.skipUnless(_onnx_available(), "onnxruntime/numpy not installed")
    def test_decode_for_onnx_preserves_exif_orientation(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rotated.jpg"
            # Left half red, right half blue in raw pixel space
            img = Image.new("RGB", (400, 200), (0, 0, 255))
            img.paste(Image.new("RGB", (200, 200), (255, 0, 0)), (0, 0))
            exif = img.getexif()
            exif[274] = 6  # Rotate 90 CW -> red moves to top, blue to bottom
            img.save(p, format="JPEG", exif=exif, quality=95)

            decoded = _decode_for_onnx(_mf(p))
            self.assertIsNotNone(decoded)
            _media, chw = decoded
            arr = np.asarray(chw)
            # Top center should be red (channel 0 > channel 2); bottom center should be blue
            top_r, top_b = float(arr[0, 40, 160]), float(arr[2, 40, 160])
            bot_r, bot_b = float(arr[0, 280, 160]), float(arr[2, 280, 160])
            self.assertGreater(top_r, top_b)
            self.assertGreater(bot_b, bot_r)

    @unittest.skipUnless(_onnx_available() and _detector_available(), "onnxruntime/torchvision not installed")
    def test_real_onnx_blank_image_has_no_people(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blank = Path(tmp) / "blank.jpg"
            Image.new("RGB", (320, 240), (60, 120, 180)).save(blank, format="JPEG")
            found, used = detect_people([_mf(blank)], backend="onnx", threshold=0.50)
            self.assertEqual(found, {})
            if _onnx_gpu_available():
                self.assertIn("GPU", used)
            else:
                self.assertEqual(used, "onnx:ssdlite320 (CPU)")

    def test_mocked_onnx_backend_include_animals(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            person = root / "person.jpg"
            cat = root / "cat.jpg"
            car = root / "car.jpg"
            for p in (person, cat, car):
                Image.new("RGB", (320, 320), (100, 100, 100)).save(p, format="JPEG")

            p_scores = np.zeros((3, 4), dtype=np.float32)
            a_scores = np.zeros((3, 4), dtype=np.float32)
            boxes = np.zeros((3, 4, 4), dtype=np.float32)

            p_scores[0, 0] = 0.80
            boxes[0, 0] = [20, 20, 200, 280]
            a_scores[1, 0] = 0.75
            boxes[1, 0] = [40, 60, 220, 240]

            class _FakeSession3:
                def __init__(self, *_args, **_kwargs) -> None:
                    pass

                def get_providers(self) -> list[str]:
                    return ["DmlExecutionProvider", "CPUExecutionProvider"]

                def run(self, _outputs, _inputs):
                    return p_scores, a_scores, boxes

            import sys

            with (
                patch("photomanager.people._ensure_ssdlite320_onnx", return_value=root / "dummy.onnx"),
                patch("photomanager.people._onnx_available", return_value=True),
                patch.dict(sys.modules, {"onnxruntime": _fake_ort_module(_FakeSession3)}),
            ):
                found_only_p, _ = detect_people(
                    [_mf(person), _mf(cat), _mf(car)],
                    backend="onnx",
                    threshold=0.35,
                    include_animals=False,
                )
                found_both, _ = detect_people(
                    [_mf(person), _mf(cat), _mf(car)],
                    backend="onnx",
                    threshold=0.35,
                    include_animals=True,
                )

            self.assertEqual(len(found_only_p), 1)
            self.assertEqual(next(iter(found_only_p.values())).category, "person")

            self.assertEqual(len(found_both), 2)
            cats = {r.path.name: r.category for r in found_both.values()}
            self.assertEqual(cats, {"person.jpg": "person", "cat.jpg": "animal"})

    def test_mocked_torchvision_include_animals(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat = root / "cat.jpg"
            car = root / "car.jpg"
            for p in (cat, car):
                Image.new("RGB", (400, 300), (100, 100, 100)).save(p, format="JPEG")

            fake_outputs = [
                {
                    "labels": torch.tensor([17]),  # COCO cat
                    "scores": torch.tensor([0.82]),
                    "boxes": torch.tensor([[60.0, 40.0, 260.0, 250.0]]),
                },
                {
                    "labels": torch.tensor([3]),  # COCO car
                    "scores": torch.tensor([0.95]),
                    "boxes": torch.tensor([[20.0, 20.0, 300.0, 260.0]]),
                },
            ]

            class _FakeModel:
                def to(self, _d):
                    return self

                def eval(self):
                    return self

                def __call__(self, _tensors):
                    return fake_outputs

            with patch(
                "torchvision.models.detection.ssdlite320_mobilenet_v3_large",
                return_value=_FakeModel(),
            ):
                found_off, _ = detect_people([_mf(cat), _mf(car)], backend="detector", include_animals=False)
                found_on, _ = detect_people([_mf(cat), _mf(car)], backend="detector", include_animals=True)

            self.assertEqual(found_off, {})
            self.assertEqual(len(found_on), 1)
            res = next(iter(found_on.values()))
            self.assertEqual(res.path, cat)
            self.assertEqual(res.category, "animal")

    def test_clip_hand_only_negative_prototype_rejects_hands(self) -> None:
        import numpy as np
        from photomanager.people import _detect_with_clip_onnx

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            face = root / "face.jpg"
            hand_obj = root / "hand_obj.jpg"
            hand_cat = root / "hand_cat.jpg"
            for p in (face, hand_obj, hand_cat):
                Image.new("RGB", (256, 256), (120, 120, 120)).save(p, format="JPEG")

            # Orthogonal 4D basis: [people, animal, scene, hand]
            fake_meta = {
                "yes_people": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                "yes_animal": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
                "no_people": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
                "no_living": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
                "no_hand": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                "logit_scale": 10.0,
                "input_size": 256,
                "mean": (0.0, 0.0, 0.0),
                "std": (1.0, 1.0, 1.0),
                "interpolation": "bilinear",
            }
            fake_imf = np.array(
                [
                    [0.95, 0.0, 0.05, 0.05],  # clear face -> keep as person
                    [0.55, 0.0, 0.05, 0.90],  # hand holding object -> reject!
                    [0.10, 0.90, 0.05, 0.85], # hand holding kitten -> keep as animal!
                ],
                dtype=np.float32,
            )

            class _FakeClipSess:
                def __init__(self, *_args, **_kwargs) -> None:
                    pass

                def get_providers(self) -> list[str]:
                    return ["DmlExecutionProvider", "CPUExecutionProvider"]

                def run(self, _outputs, _inputs):
                    return [fake_imf]

            import sys

            with (
                patch(
                    "photomanager.people._ensure_people_clip_onnx_assets",
                    return_value=(root / "clip.onnx", fake_meta, "MobileCLIP-S1"),
                ),
                patch(
                    "photomanager.people._onnx_gpu_providers",
                    return_value=["DmlExecutionProvider"],
                ),
                patch.dict(sys.modules, {"onnxruntime": _fake_ort_module(_FakeClipSess)}),
            ):
                found, used = _detect_with_clip_onnx(
                    [_mf(face), _mf(hand_obj), _mf(hand_cat)],
                    threshold=0.78,
                    include_animals=True,
                )

            self.assertEqual(used, "clip:MobileCLIP-S1 (DirectML GPU)")
            cats = {r.path.name: r.category for r in found.values()}
            self.assertEqual(cats, {"face.jpg": "person", "hand_cat.jpg": "animal"})

    def test_hybrid_backend_merges_detector_and_clip_rescue(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "det_person.jpg"
            p2 = root / "missed_person.jpg"
            p3 = root / "pet.jpg"
            p4 = root / "car.jpg"
            p5 = root / "borderline_hand.jpg"
            for p in (p1, p2, p3, p4, p5):
                Image.new("RGB", (200, 200), (100, 100, 100)).save(p, format="JPEG")

            def _key(path: Path) -> str:
                return os.path.normcase(os.path.realpath(path))

            def fake_det(images, *_args, **_kwargs):
                return (
                    {
                        _key(p1): PeopleResult(
                            path=p1,
                            confidence=0.88,
                            person_count=1,
                            max_box_area=0.3,
                            category="person",
                            backend="onnx:ssdlite320 (DirectML GPU)",
                        ),
                        _key(p5): PeopleResult(
                            path=p5,
                            confidence=0.45,
                            person_count=1,
                            max_box_area=0.15,
                            category="person",
                            backend="onnx:ssdlite320 (DirectML GPU)",
                        ),
                    },
                    "onnx:ssdlite320 (DirectML GPU)",
                )

            def fake_veto(borderline_imgs, clip_model=None):
                self.assertEqual([m.source_path.name for m in borderline_imgs], ["borderline_hand.jpg"])
                return {_key(p5)}

            def fake_clip(images, threshold, clip_model=None, include_animals=False, progress=None):
                names = {m.source_path.name for m in images}
                self.assertNotIn("det_person.jpg", names)
                self.assertNotIn("borderline_hand.jpg", names)
                self.assertAlmostEqual(threshold, 0.78, places=2)
                self.assertTrue(include_animals)
                if progress:
                    progress(len(images), "rescue")
                return (
                    {
                        _key(p2): PeopleResult(
                            path=p2,
                            confidence=0.81,
                            person_count=1,
                            max_box_area=0.0,
                            category="person",
                            backend="clip:MobileCLIP-S1 (DirectML GPU)",
                        ),
                        _key(p3): PeopleResult(
                            path=p3,
                            confidence=0.84,
                            person_count=1,
                            max_box_area=0.0,
                            category="animal",
                            backend="clip:MobileCLIP-S1 (DirectML GPU)",
                        ),
                    },
                    "clip:MobileCLIP-S1 (DirectML GPU)",
                )

            prog_total = 0

            def on_prog(n: int, _msg: str) -> None:
                nonlocal prog_total
                prog_total += n

            with (
                patch("photomanager.people._onnx_gpu_available", return_value=True),
                patch("photomanager.people._clip_available", return_value=True),
                patch("photomanager.people._detect_with_onnx", side_effect=fake_det),
                patch("photomanager.people._veto_hand_only_clip", side_effect=fake_veto),
                patch("photomanager.people._detect_with_clip", side_effect=fake_clip),
            ):
                found, used = detect_people(
                    [_mf(p1), _mf(p2), _mf(p3), _mf(p4), _mf(p5)],
                    backend="hybrid",
                    threshold=0.42,
                    include_animals=True,
                    progress=on_prog,
                )

            self.assertTrue(used.startswith("hybrid ("))
            self.assertEqual(prog_total, 5)
            cats = {r.path.name: r.category for r in found.values()}
            self.assertEqual(
                cats,
                {
                    "det_person.jpg": "person",
                    "missed_person.jpg": "person",
                    "pet.jpg": "animal",
                },
            )

    def test_people_gpu_name_reports_mps_when_available(self) -> None:
        from types import SimpleNamespace
        from photomanager.people import _people_gpu_name

        fake_mps = SimpleNamespace(is_available=lambda: True)
        with (
            patch("photomanager.people._onnx_gpu_providers", return_value=[]),
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps", fake_mps, create=True),
        ):
            self.assertEqual(_people_gpu_name(), "MPS")


if __name__ == "__main__":
    unittest.main()
