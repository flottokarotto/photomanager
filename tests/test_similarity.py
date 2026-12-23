"""Tests für similarity.py."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image, ImageDraw, ImageEnhance

from photomanager.models import MediaFile, MediaType
from photomanager.tools import find_executable
from photomanager.similarity import (
    BKTree,
    compute_dhash,
    compute_phash,
    detect_similar_images,
    hamming_distance,
)


def _make_rich_image(seed: int, size: tuple[int, int] = (256, 256)) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", size, (rng.randint(0, 60), rng.randint(0, 60), rng.randint(0, 60)))
    draw = ImageDraw.Draw(img)
    for _ in range(18):
        x0 = rng.randint(0, size[0] - 20)
        y0 = rng.randint(0, size[1] - 20)
        x1 = rng.randint(x0 + 10, size[0])
        y1 = rng.randint(y0 + 10, size[1])
        color = (rng.randint(20, 255), rng.randint(20, 255), rng.randint(20, 255))
        if rng.random() < 0.5:
            draw.rectangle([x0, y0, x1, y1], fill=color)
        else:
            draw.ellipse([x0, y0, x1, y1], fill=color)
    return img


class TestSimilarity(unittest.TestCase):
    def test_phash_and_dhash_match_variant_and_separate_distinct(self) -> None:
        base = _make_rich_image(seed=42, size=(320, 240))
        variant = base.resize((160, 120))
        variant = ImageEnhance.Brightness(variant).enhance(1.12)
        other = _make_rich_image(seed=999, size=(320, 240))

        self.assertLessEqual(hamming_distance(compute_phash(base), compute_phash(variant)), 8)
        self.assertLessEqual(hamming_distance(compute_dhash(base), compute_dhash(variant)), 8)
        self.assertGreater(hamming_distance(compute_phash(base), compute_phash(other)), 12)
        self.assertGreater(hamming_distance(compute_dhash(base), compute_dhash(other)), 12)

    def test_bktree_matches_bruteforce(self) -> None:
        rng = random.Random(123)
        hashes = [rng.getrandbits(64) for _ in range(80)]
        tree = BKTree()
        for i, h in enumerate(hashes):
            tree.add(h, i)

        for max_dist in (0, 8, 24, 32):
            query = hashes[0] ^ 0x0F0F  # garantierter Nachbar in Distanz 8
            got = sorted(tree.search(query, max_dist))
            expected = sorted(
                (i, hamming_distance(query, h))
                for i, h in enumerate(hashes)
                if hamming_distance(query, h) <= max_dist
            )
            self.assertEqual(got, expected)

    def test_detect_similar_picks_highest_resolution_keeper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            small_path = root / "small.jpg"
            large_path = root / "large.jpg"
            other_path = root / "other.jpg"

            base = _make_rich_image(seed=7, size=(400, 300))
            base.save(large_path, format="JPEG", quality=92)
            base.resize((200, 150)).save(small_path, format="JPEG", quality=75)
            _make_rich_image(seed=500, size=(300, 300)).save(other_path, format="JPEG", quality=90)

            small_mf = MediaFile(small_path, MediaType.IMAGE, small_path.stat().st_size, small_path.stat().st_mtime, width=200, height=150)
            large_mf = MediaFile(large_path, MediaType.IMAGE, large_path.stat().st_size, large_path.stat().st_mtime, width=400, height=300)
            other_mf = MediaFile(other_path, MediaType.IMAGE, other_path.stat().st_size, other_path.stat().st_mtime, width=300, height=300)

            groups, used = detect_similar_images(
                [small_mf, large_mf, other_mf],
                backend="builtin",
                hash_algo="phash",
                threshold=8,
            )
            self.assertEqual(used, "builtin-phash")
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].keeper, large_path)
            self.assertEqual(len(groups[0].members), 2)

    def test_exif_orientation_normalization(self) -> None:
        base = _make_rich_image(seed=19, size=(240, 160))
        rotated = base.rotate(90, expand=True)
        exif = rotated.getexif()
        exif[274] = 6  # Rotate 90 CW -> exif_transpose dreht zurück auf base

        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "orig.jpg"
            p2 = Path(tmp) / "rot.jpg"
            base.save(p1, format="JPEG", quality=95)
            rotated.save(p2, format="JPEG", quality=95, exif=exif)
            with Image.open(p1) as i1, Image.open(p2) as i2:
                dist = hamming_distance(compute_phash(i1), compute_phash(i2))
            self.assertLessEqual(dist, 4)

    def test_mocked_czkawka_json_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "a.jpg"
            b = root / "b.jpg"
            a.write_bytes(b"a" * 50)
            b.write_bytes(b"b" * 200)

            mf_a = MediaFile(a, MediaType.IMAGE, 50, a.stat().st_mtime, width=100, height=100)
            mf_b = MediaFile(b, MediaType.IMAGE, 200, b.stat().st_mtime, width=800, height=600)

            def fake_run(cmd, **_kwargs):
                out_idx = cmd.index("-C") + 1
                out_file = Path(cmd[out_idx])
                payload = [
                    [
                        {"path": str(a), "difference": 2},
                        {"path": str(b), "difference": 0},
                    ]
                ]
                out_file.write_text(json.dumps(payload), encoding="utf-8")
                return MagicMock(returncode=0, stdout="", stderr="")

            with (
                patch("photomanager.similarity.find_executable", return_value="C:/fake/czkawka_cli.exe"),
                patch("photomanager.similarity.subprocess.run", side_effect=fake_run),
            ):
                groups, used = detect_similar_images(
                    [mf_a, mf_b],
                    backend="czkawka",
                    threshold=8,
                    sources=[root],
                )

            self.assertEqual(used, "czkawka")
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].backend, "czkawka")
            self.assertEqual(groups[0].keeper, b)

    @unittest.skipUnless(find_executable("czkawka_cli"), "czkawka_cli benötigt")
    def test_real_czkawka_similar_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            large_path = root / "large.jpg"
            small_path = root / "small.jpg"
            other_path = root / "other.jpg"

            base = _make_rich_image(seed=17, size=(400, 300))
            base.save(large_path, format="JPEG", quality=92)
            ImageEnhance.Brightness(base.resize((200, 150))).enhance(1.08).save(
                small_path, format="JPEG", quality=75
            )
            _make_rich_image(seed=911, size=(300, 300)).save(other_path, format="JPEG", quality=90)

            large_mf = MediaFile(large_path, MediaType.IMAGE, large_path.stat().st_size, large_path.stat().st_mtime)
            small_mf = MediaFile(small_path, MediaType.IMAGE, small_path.stat().st_size, small_path.stat().st_mtime)
            other_mf = MediaFile(other_path, MediaType.IMAGE, other_path.stat().st_size, other_path.stat().st_mtime)

            groups, used = detect_similar_images(
                [small_mf, large_mf, other_mf],
                backend="czkawka",
                threshold=8,
                sources=[root],
            )
            self.assertEqual(used, "czkawka")
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].keeper, large_path)
            self.assertEqual(len(groups[0].members), 2)

    def test_landscape_vs_portrait_not_grouped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            land = root / "landscape.jpg"
            port = root / "portrait.jpg"
            Image.new("RGB", (320, 240), (120, 140, 160)).save(land, format="JPEG")
            Image.new("RGB", (240, 320), (120, 140, 160)).save(port, format="JPEG")

            land_mf = MediaFile(land, MediaType.IMAGE, land.stat().st_size, land.stat().st_mtime, width=320, height=240)
            port_mf = MediaFile(port, MediaType.IMAGE, port.stat().st_size, port.stat().st_mtime, width=240, height=320)

            groups, _ = detect_similar_images([land_mf, port_mf], backend="builtin", threshold=10)
            self.assertEqual(groups, [])


if __name__ == "__main__":
    unittest.main()
