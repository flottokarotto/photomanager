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
from photomanager.people import _detector_available, detect_people


def _mf(path: Path, taken_at: datetime | None = None) -> MediaFile:
    st = path.stat() if path.exists() else None
    return MediaFile(
        source_path=path,
        media_type=MediaType.IMAGE,
        size=st.st_size if st else 0,
        mtime=st.st_mtime if st else 0.0,
        taken_at=taken_at,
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


if __name__ == "__main__":
    unittest.main()
