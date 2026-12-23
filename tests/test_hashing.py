"""Tests für hashing.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from photomanager.hashing import DestinationIndex, compute_partial_hash, deduplicate_exact
from photomanager.models import ActionType, MediaFile, MediaType
from photomanager.tools import find_executable


def _mf(path: Path) -> MediaFile:
    st = path.stat()
    return MediaFile(source_path=path, media_type=MediaType.IMAGE, size=st.st_size, mtime=st.st_mtime)


class TestHashing(unittest.TestCase):
    def test_exact_duplicates_and_same_size_different_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "a.jpg"
            b = root / "b.jpg"
            c = root / "c.jpg"
            a.write_bytes(b"0123456789" * 10)
            b.write_bytes(b"0123456789" * 10)  # exaktes Duplikat von a
            c.write_bytes(b"9876543210" * 10)  # gleiche Größe, anderer Inhalt

            unique, skipped, used = deduplicate_exact([_mf(a), _mf(b), _mf(c)], backend="builtin")
            self.assertEqual(used, "builtin")
            self.assertEqual([u.source_path.name for u in unique], ["a.jpg", "c.jpg"])
            self.assertEqual(len(skipped), 1)
            self.assertEqual(skipped[0].action, ActionType.SKIP_DUPLICATE)
            self.assertEqual(skipped[0].media.source_path, b)
            self.assertEqual(skipped[0].duplicate_of, a)

    def test_large_file_same_edges_different_middle_not_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            head = b"H" * (70 * 1024)
            tail = b"T" * (70 * 1024)
            a = root / "a.bin"
            b = root / "b.bin"
            a.write_bytes(head + b"A" * 1024 + tail)
            b.write_bytes(head + b"B" * 1024 + tail)

            # Teil-Hash ist identisch, aber vollständiger SHA-256 trennt sie
            self.assertEqual(compute_partial_hash(a), compute_partial_hash(b))
            unique, skipped, _used = deduplicate_exact([_mf(a), _mf(b)], backend="builtin")
            self.assertEqual(len(unique), 2)
            self.assertEqual(len(skipped), 0)

    def test_destination_index_deduplicates_existing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            dest = root / "dest"
            src.mkdir()
            (dest / "2024" / "05").mkdir(parents=True)

            existing = dest / "2024" / "05" / "old.jpg"
            existing.write_bytes(b"same-content")

            dup_src = src / "renamed.jpg"
            new_src = src / "brand_new.jpg"
            dup_src.write_bytes(b"same-content")
            new_src.write_bytes(b"different-content")

            idx = DestinationIndex.build(dest)
            unique, skipped, _used = deduplicate_exact(
                [_mf(dup_src), _mf(new_src)], dest_index=idx, backend="builtin"
            )
            self.assertEqual([u.source_path.name for u in unique], ["brand_new.jpg"])
            self.assertEqual(len(skipped), 1)
            self.assertEqual(skipped[0].duplicate_of, existing)

    @unittest.skipUnless(find_executable("czkawka_cli"), "czkawka_cli benötigt")
    def test_real_czkawka_dup_sources_and_dest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src1 = root / "src1"
            src2 = root / "src2"
            dest = root / "dest"
            src1.mkdir()
            src2.mkdir()
            dest.mkdir()

            existing = dest / "already.jpg"
            existing.write_bytes(b"already-in-dest-123456")

            a = src1 / "a.jpg"
            a_dup = src2 / "a_dup.jpg"
            in_dest = src1 / "copied_already.jpg"
            empty1 = src1 / "e1.jpg"
            empty2 = src2 / "e2.jpg"
            uniq = src2 / "unique.jpg"

            a.write_bytes(b"unique-content-A" * 20)
            a_dup.write_bytes(a.read_bytes())
            in_dest.write_bytes(existing.read_bytes())
            empty1.write_bytes(b"")
            empty2.write_bytes(b"")
            uniq.write_bytes(b"completely-different-content-Z" * 20)

            files = [_mf(a), _mf(in_dest), _mf(empty1), _mf(a_dup), _mf(empty2), _mf(uniq)]
            unique, skipped, used = deduplicate_exact(
                files,
                backend="czkawka",
                sources=[src1, src2],
                dest=dest,
                check_dest=True,
            )
            self.assertEqual(used, "czkawka")
            self.assertEqual([u.source_path.name for u in unique], ["a.jpg", "e1.jpg", "unique.jpg"])
            self.assertEqual(len(skipped), 3)
            skipped_names = {s.media.source_path.name for s in skipped}
            self.assertEqual(skipped_names, {"a_dup.jpg", "copied_already.jpg", "e2.jpg"})


if __name__ == "__main__":
    unittest.main()
