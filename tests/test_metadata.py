"""Tests für metadata.py."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from photomanager.metadata import (
    EXIF_DATE_TIME_ORIGINAL,
    EXIF_MAKE,
    EXIF_MODEL,
    EXIF_SUBIFD_TAG,
    extract_metadata_batch,
    parse_date_from_filename,
)
from photomanager.models import MediaFile, MediaType
from photomanager.tools import find_executable


def _save_jpeg_with_exif(path: Path, dt_str: str | None, make: str = "Canon", model: str = "EOS R6") -> None:
    img = Image.new("RGB", (120, 80), color=(40, 100, 160))
    exif = Image.Exif()
    exif[EXIF_MAKE] = make
    exif[EXIF_MODEL] = model
    if dt_str is not None:
        sub = exif.get_ifd(EXIF_SUBIFD_TAG)
        sub[EXIF_DATE_TIME_ORIGINAL] = dt_str
    img.save(path, format="JPEG", exif=exif)


class TestMetadata(unittest.TestCase):
    def test_pillow_exif_datetime_original_and_camera(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "photo.jpg"
            _save_jpeg_with_exif(path, "2023:07:19 14:25:36", make="Canon", model="Canon EOS R6")
            st = path.stat()
            mf = MediaFile(source_path=path, media_type=MediaType.IMAGE, size=st.st_size, mtime=st.st_mtime)

            backend = extract_metadata_batch([mf], backend="builtin")
            self.assertEqual(backend, "builtin")
            self.assertEqual(mf.taken_at, datetime(2023, 7, 19, 14, 25, 36))
            self.assertEqual(mf.date_source, "exif")
            self.assertEqual(mf.camera, "Canon EOS R6")
            self.assertEqual((mf.width, mf.height), (120, 80))

    def test_invalid_zero_exif_falls_back_to_filename_or_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "IMG_20220403_091500.jpg"
            p2 = root / "no_date_here.jpg"
            _save_jpeg_with_exif(p1, "0000:00:00 00:00:00")
            _save_jpeg_with_exif(p2, "0000:00:00 00:00:00")

            mf1 = MediaFile(p1, MediaType.IMAGE, p1.stat().st_size, p1.stat().st_mtime)
            mf2 = MediaFile(p2, MediaType.IMAGE, p2.stat().st_size, p2.stat().st_mtime)

            extract_metadata_batch([mf1, mf2], backend="builtin", date_fallback="unknown")
            self.assertEqual(mf1.taken_at, datetime(2022, 4, 3, 9, 15, 0))
            self.assertEqual(mf1.date_source, "filename")
            self.assertIsNone(mf2.taken_at)
            self.assertEqual(mf2.date_source, "unknown")

    def test_filename_date_patterns(self) -> None:
        self.assertEqual(
            parse_date_from_filename("IMG_20230514_153022"),
            datetime(2023, 5, 14, 15, 30, 22),
        )
        self.assertEqual(
            parse_date_from_filename("IMG-20230514-WA0001"),
            datetime(2023, 5, 14, 0, 0, 0),
        )
        self.assertEqual(
            parse_date_from_filename("Screenshot_2024-11-02_08.45.19"),
            datetime(2024, 11, 2, 8, 45, 19),
        )
        self.assertIsNone(parse_date_from_filename("random_12345678"))
        self.assertIsNone(parse_date_from_filename("bad_20231399_120000"))

    def test_mocked_exiftool_batch_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shot.jpg"
            path.write_bytes(b"fake-jpg")
            st = path.stat()
            mf = MediaFile(path, MediaType.IMAGE, st.st_size, st.st_mtime)

            fake_json = json.dumps(
                [
                    {
                        "SourceFile": str(path),
                        "DateTimeOriginal": "2021-08-12T17:04:05",
                        "Make": "Sony",
                        "Model": "ILCE-7M4",
                        "ImageWidth": 7008,
                        "ImageHeight": 4672,
                    }
                ]
            )
            mock_proc = MagicMock(returncode=0, stdout=fake_json, stderr="")
            with (
                patch("photomanager.metadata.find_executable", return_value="C:/fake/exiftool.exe"),
                patch("photomanager.metadata.subprocess.run", return_value=mock_proc),
            ):
                backend = extract_metadata_batch([mf], backend="exiftool")

            self.assertEqual(backend, "exiftool")
            self.assertEqual(mf.taken_at, datetime(2021, 8, 12, 17, 4, 5))
            self.assertEqual(mf.date_source, "exiftool")
            self.assertEqual(mf.camera, "Sony ILCE-7M4")
            self.assertEqual((mf.width, mf.height), (7008, 4672))

    def test_mocked_ffprobe_ignores_1904_sentinel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            path.write_bytes(b"fake-mp4")
            st = path.stat()
            mf = MediaFile(path, MediaType.VIDEO, st.st_size, st.st_mtime)

            fake_probe = json.dumps(
                {
                    "format": {"tags": {"creation_time": "1904-01-01T00:00:00.000000Z"}},
                    "streams": [
                        {
                            "codec_type": "video",
                            "width": 1920,
                            "height": 1080,
                            "tags": {"creation_time": "2024-06-15T10:20:30Z"},
                        }
                    ],
                }
            )
            mock_proc = MagicMock(returncode=0, stdout=fake_probe, stderr="")

            def which_side(name: str, _custom=None):
                return "C:/fake/ffprobe.exe" if name == "ffprobe" else None

            with (
                patch("photomanager.metadata.find_executable", side_effect=which_side),
                patch("photomanager.metadata.subprocess.run", return_value=mock_proc),
            ):
                extract_metadata_batch([mf], backend="builtin")

            self.assertEqual(mf.date_source, "ffprobe")
            self.assertEqual((mf.width, mf.height), (1920, 1080))
            self.assertEqual(mf.taken_at.year, 2024)
            self.assertEqual(mf.taken_at.month, 6)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe benötigt")
    def test_real_ffprobe_on_generated_mp4(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "sample.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=blue:s=64x64:d=0.2",
                    "-metadata",
                    "creation_time=2023-09-10T12:00:00Z",
                    "-pix_fmt",
                    "yuv420p",
                    str(mp4),
                ],
                capture_output=True,
                check=True,
            )
            st = mp4.stat()
            mf = MediaFile(mp4, MediaType.VIDEO, st.st_size, st.st_mtime)
            extract_metadata_batch([mf], backend="builtin")
            self.assertEqual(mf.date_source, "ffprobe")
            self.assertEqual((mf.width, mf.height), (64, 64))
            self.assertIsNotNone(mf.taken_at)
            self.assertEqual((mf.taken_at.year, mf.taken_at.month), (2023, 9))

    @unittest.skipUnless(
        find_executable("exiftool") and shutil.which("ffmpeg"),
        "exiftool und ffmpeg benötigt",
    )
    def test_real_hybrid_pillow_plus_exiftool(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jpg = root / "pic.jpg"
            mp4 = root / "clip.mp4"
            _save_jpeg_with_exif(jpg, "2022:11:04 08:15:30")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=green:s=64x64:d=0.2",
                    "-metadata",
                    "creation_time=2024-02-14T18:30:00Z",
                    "-pix_fmt",
                    "yuv420p",
                    str(mp4),
                ],
                capture_output=True,
                check=True,
            )
            mf_jpg = MediaFile(jpg, MediaType.IMAGE, jpg.stat().st_size, jpg.stat().st_mtime)
            mf_mp4 = MediaFile(mp4, MediaType.VIDEO, mp4.stat().st_size, mp4.stat().st_mtime)

            used = extract_metadata_batch([mf_jpg, mf_mp4], backend="auto")
            self.assertEqual(used, "hybrid (pillow+exiftool)")
            self.assertEqual(mf_jpg.date_source, "exif")
            self.assertEqual(mf_jpg.taken_at, datetime(2022, 11, 4, 8, 15, 30))
            self.assertEqual(mf_mp4.date_source, "exiftool")
            self.assertIsNotNone(mf_mp4.taken_at)
            self.assertEqual((mf_mp4.taken_at.year, mf_mp4.taken_at.month), (2024, 2))


if __name__ == "__main__":
    unittest.main()
