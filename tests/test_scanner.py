"""Tests für scanner.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from photomanager.models import MediaType
from photomanager.scanner import classify_media_type, scan_sources


class TestScanner(unittest.TestCase):
    def test_recursive_multi_source_and_junk_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src1 = root / "src1"
            src2 = root / "src2"
            dest = root / "dest"
            (src1 / "sub").mkdir(parents=True)
            src2.mkdir(parents=True)
            dest.mkdir(parents=True)

            (src1 / "a.jpg").write_bytes(b"img1")
            (src1 / "sub" / "b.MP4").write_bytes(b"vid1")
            (src1 / "Thumbs.db").write_bytes(b"junk")
            (src1 / "._a.jpg").write_bytes(b"appledouble")
            (src1 / ".DS_Store").write_bytes(b"junk")
            (src1 / "notes.txt").write_text("hello", encoding="utf-8")
            (src2 / "c.png").write_bytes(b"img2")
            (src2 / "desktop.ini").write_bytes(b"junk")

            files, ignored = scan_sources([src1, src2], dest)
            names = [f.source_path.name for f in files]
            self.assertEqual(names, ["a.jpg", "b.MP4", "c.png"])
            self.assertEqual(
                [f.media_type for f in files],
                [MediaType.IMAGE, MediaType.VIDEO, MediaType.IMAGE],
            )
            self.assertEqual(ignored, 5)

    def test_overlapping_sources_do_not_duplicate_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            sub = src / "sub"
            dest = root / "dest"
            sub.mkdir(parents=True)
            (src / "one.jpg").write_bytes(b"1")
            (sub / "two.jpg").write_bytes(b"2")

            files, _ = scan_sources([src, sub], dest)
            self.assertEqual(len(files), 2)
            self.assertEqual([f.source_path.name for f in files], ["one.jpg", "two.jpg"])

    def test_dest_inside_source_is_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            dest = src / "sorted_out"
            dest.mkdir(parents=True)
            (src / "keep.jpg").write_bytes(b"keep")
            (dest / "already.jpg").write_bytes(b"skip")

            files, _ = scan_sources([src], dest)
            self.assertEqual([f.source_path.name for f in files], ["keep.jpg"])

    def test_include_and_exclude_ext(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            dest = root / "dest"
            src.mkdir()
            (src / "a.jpg").write_bytes(b"1")
            (src / "b.png").write_bytes(b"2")
            (src / "c.gif").write_bytes(b"3")

            files, _ = scan_sources([src], dest, include_ext=["jpg", "png"], exclude_ext=["png"])
            self.assertEqual([f.source_path.name for f in files], ["a.jpg"])

    def test_invalid_source_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                scan_sources([root / "missing"], root / "dest")

    def test_qt_live_photo_and_extra_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            dest = root / "dest"
            src.mkdir()
            qt_live = src / "2021-10-08_15-28-40_062.heic.qt"
            still = src / "IMG_1000.HEIC"
            mov_live = src / "IMG_1000.MOV"
            standalone_qt = src / "holiday.qt"
            standalone_mov = src / "clip.mov"

            for p in (qt_live, still, mov_live, standalone_qt, standalone_mov):
                p.write_bytes(b"fake-media")

            self.assertEqual(classify_media_type(qt_live), MediaType.VIDEO)
            self.assertEqual(classify_media_type(Path("a.jfif")), MediaType.IMAGE)
            self.assertEqual(classify_media_type(Path("a.jxl")), MediaType.IMAGE)

            # Default skip_live_photos=True skips *.heic.qt and companion IMG_1000.MOV
            files_default, ignored_default = scan_sources([src], dest)
            self.assertEqual(
                [f.source_path.name for f in files_default],
                ["clip.mov", "holiday.qt", "IMG_1000.HEIC"],
            )
            self.assertEqual(ignored_default, 2)

            # With skip_live_photos=False all clips are included as videos
            files_all, ignored_all = scan_sources([src], dest, skip_live_photos=False)
            self.assertEqual(len(files_all), 5)
            self.assertEqual(ignored_all, 0)
            qt_entry = next(f for f in files_all if f.source_path.name == qt_live.name)
            self.assertEqual(qt_entry.media_type, MediaType.VIDEO)


if __name__ == "__main__":
    unittest.main()
