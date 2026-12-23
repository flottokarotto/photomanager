"""Tests für organizer.py."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from photomanager.models import CollisionStyle, MediaFile, MediaType, TransferMode
from photomanager.organizer import (
    CollisionRegistry,
    build_filename,
    render_target_dir,
    sanitize_component,
    transfer_file,
)


def _mf(path: Path, taken_at: datetime | None = None, camera: str | None = None) -> MediaFile:
    st = path.stat() if path.exists() else None
    return MediaFile(
        source_path=path,
        media_type=MediaType.IMAGE,
        size=st.st_size if st else 0,
        mtime=st.st_mtime if st else 0.0,
        taken_at=taken_at,
        camera=camera,
    )


class TestOrganizer(unittest.TestCase):
    def test_sanitize_windows_reserved_and_forbidden_chars(self) -> None:
        self.assertEqual(sanitize_component("CON"), "_CON")
        self.assertEqual(sanitize_component("nul.txt"), "_nul.txt")
        self.assertEqual(sanitize_component('a<b>c:d"e/f\\g|h?i*'), "a_b_c_d_e_f_g_h_i_")
        self.assertEqual(sanitize_component("trailing... "), "trailing")
        self.assertEqual(sanitize_component("   "), "unnamed")

    def test_render_structure_presets_and_custom_template(self) -> None:
        dest = Path("D:/Out")
        dt = datetime(2024, 3, 9, 10, 20, 30)
        mf = _mf(Path("C:/In/pic.jpg"), taken_at=dt, camera="Sony A7")

        self.assertEqual(render_target_dir(dest, mf, "YYYY/MM"), dest / "2024" / "03")
        self.assertEqual(render_target_dir(dest, mf, "YYYY/MM/DD"), dest / "2024" / "03" / "09")
        self.assertEqual(render_target_dir(dest, mf, "type/YYYY/MM"), dest / "images" / "2024" / "03")
        self.assertEqual(
            render_target_dir(dest, mf, "{year}/{camera}/{ext}"),
            dest / "2024" / "Sony A7" / "jpg",
        )

        mf_unknown = _mf(Path("C:/In/pic.jpg"), taken_at=None)
        self.assertEqual(render_target_dir(dest, mf_unknown, "YYYY/MM"), dest / "Unknown_Date")
        self.assertEqual(
            render_target_dir(dest, mf_unknown, "type/YYYY/MM"),
            dest / "images" / "Unknown_Date",
        )

    def test_build_filename_with_rename_and_lowercase_ext(self) -> None:
        mf = _mf(Path("C:/In/IMG_01.JPG"), taken_at=datetime(2024, 5, 1, 8, 9, 10), camera="Nikon Z8")
        self.assertEqual(
            build_filename(mf, rename_pattern="{date}_{time}_{stem}", lowercase_ext=True),
            "20240501_080910_IMG_01.jpg",
        )

    def test_case_insensitive_collision_counter_and_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "IMG.JPG"
            b = root / "img.jpg"
            c = root / "Img.jpg"
            a.write_bytes(b"content-AAA")
            b.write_bytes(b"content-BBB")
            c.write_bytes(b"content-CCC")

            dest_dir = root / "out"
            reg = CollisionRegistry()

            p1, r1, d1 = reg.resolve_target(_mf(a), dest_dir / "IMG.JPG", CollisionStyle.COUNTER)
            p2, r2, d2 = reg.resolve_target(_mf(b), dest_dir / "img.jpg", CollisionStyle.COUNTER)
            p3, r3, d3 = reg.resolve_target(_mf(c), dest_dir / "Img.jpg", CollisionStyle.HASH)

            self.assertEqual((p1.name, r1, d1), ("IMG.JPG", False, None))
            self.assertEqual((p2.name, r2, d2), ("img_1.jpg", True, None))
            self.assertTrue(r3)
            self.assertIsNone(d3)
            self.assertTrue(p3.name.startswith("Img_") and p3.name.endswith(".jpg"))

    def test_identical_existing_file_treated_as_duplicate_not_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing = root / "out" / "same.jpg"
            existing.parent.mkdir()
            existing.write_bytes(b"exact-same-bytes")
            src = root / "same.jpg"
            src.write_bytes(b"exact-same-bytes")

            reg = CollisionRegistry()
            final, renamed, dup_of = reg.resolve_target(_mf(src), existing, CollisionStyle.COUNTER)
            self.assertIsNone(final)
            self.assertFalse(renamed)
            self.assertEqual(dup_of, existing)

    def test_atomic_copy_move_hardlink_never_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest_dir = root / "out"
            dest_dir.mkdir()
            preexisting = dest_dir / "photo.jpg"
            preexisting.write_bytes(b"ORIGINAL")

            src_copy = root / "s1.jpg"
            src_copy.write_bytes(b"NEW_COPY")
            reg = CollisionRegistry()
            p_copy, renamed, _ = transfer_file(
                src_copy, preexisting, TransferMode.COPY, reg, _mf(src_copy), CollisionStyle.COUNTER
            )
            self.assertTrue(renamed)
            self.assertEqual(preexisting.read_bytes(), b"ORIGINAL")
            self.assertEqual(p_copy.read_bytes(), b"NEW_COPY")

            src_link = root / "s2.jpg"
            src_link.write_bytes(b"NEW_LINK")
            p_link, renamed_l, _ = transfer_file(
                src_link, preexisting, TransferMode.HARDLINK, reg, _mf(src_link), CollisionStyle.COUNTER
            )
            self.assertTrue(renamed_l)
            self.assertEqual(preexisting.read_bytes(), b"ORIGINAL")
            self.assertEqual(p_link.read_bytes(), b"NEW_LINK")

            src_move = root / "s3.jpg"
            src_move.write_bytes(b"NEW_MOVE")
            p_move, renamed_m, _ = transfer_file(
                src_move, preexisting, TransferMode.MOVE, reg, _mf(src_move), CollisionStyle.COUNTER
            )
            self.assertTrue(renamed_m)
            self.assertFalse(src_move.exists())
            self.assertEqual(preexisting.read_bytes(), b"ORIGINAL")
            self.assertEqual(p_move.read_bytes(), b"NEW_MOVE")


if __name__ == "__main__":
    unittest.main()
