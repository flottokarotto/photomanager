"""End-to-End-Tests für die photomanager CLI."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

from photomanager.metadata import EXIF_DATE_TIME_ORIGINAL, EXIF_SUBIFD_TAG
from photomanager.tools import find_executable

EXE = Path(__file__).resolve().parent.parent / ".venv" / "Scripts" / "photomanager.exe"


def _create_image(path: Path, seed: int, size: tuple[int, int], dt_str: str | None = None, quality: int = 92) -> None:
    rng = random.Random(seed)
    img = Image.new("RGB", size, (rng.randint(0, 80), rng.randint(0, 80), rng.randint(0, 80)))
    draw = ImageDraw.Draw(img)
    for _ in range(15):
        x0 = rng.randint(0, size[0] - 20)
        y0 = rng.randint(0, size[1] - 20)
        x1 = rng.randint(x0 + 10, size[0])
        y1 = rng.randint(y0 + 10, size[1])
        color = (rng.randint(20, 255), rng.randint(20, 255), rng.randint(20, 255))
        draw.rectangle([x0, y0, x1, y1], fill=color)
    if dt_str:
        exif = Image.Exif()
        exif.get_ifd(EXIF_SUBIFD_TAG)[EXIF_DATE_TIME_ORIGINAL] = dt_str
        img.save(path, format="JPEG", quality=quality, exif=exif)
    else:
        img.save(path, format="JPEG", quality=quality)


def _cli_cmd(*args: str) -> list[str]:
    if EXE.exists():
        return [str(EXE), *args]
    return [sys.executable, "-m", "photomanager", *args]


class TestCLIEndToEnd(unittest.TestCase):
    def test_help_flag(self) -> None:
        proc = subprocess.run(
            _cli_cmd("--help"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("photomanager", proc.stdout)
        self.assertIn("--detect-similar", proc.stdout)

    def test_full_pipeline_dry_run_execute_and_idempotent_rerun(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src1 = root / "src1"
            src2 = root / "src2"
            dest = root / "dest"
            (src1 / "sub").mkdir(parents=True)
            src2.mkdir(parents=True)

            # 1) Foto mit EXIF-Datum
            f1 = src1 / "vacation.jpg"
            _create_image(f1, seed=101, size=(320, 240), dt_str="2023:06:15 10:20:30")

            # 2) Exaktes Duplikat in src2 mit anderem Namen
            f1_dup = src2 / "vacation_copy.jpg"
            f1_dup.write_bytes(f1.read_bytes())

            # 3) Namenskollision (gleicher Dateiname & Monat, anderer Inhalt, Case-Variante)
            f2 = src2 / "VACATION.JPG"
            _create_image(f2, seed=202, size=(300, 200), dt_str="2023:06:20 12:00:00")

            # 4) Ähnliches Bild zu f1 (kleiner + leicht heller)
            f1_sim = src1 / "sub" / "vacation_small.jpg"
            with Image.open(f1) as im:
                sim_img = ImageEnhance.Brightness(im.resize((160, 120))).enhance(1.08)
                exif = Image.Exif()
                exif.get_ifd(EXIF_SUBIFD_TAG)[EXIF_DATE_TIME_ORIGINAL] = "2023:06:15 10:20:31"
                sim_img.save(f1_sim, format="JPEG", quality=75, exif=exif)

            # 5) Video mit Datum im Dateinamen
            vid = src1 / "VID_20240105_180000.mp4"
            vid.write_bytes(b"fake-video-content-0123456789")

            report_path = root / "report.json"

            # Dry-Run: Zielordner darf nicht angelegt werden
            dry = subprocess.run(
                _cli_cmd(
                    str(src1),
                    str(src2),
                    "-o",
                    str(dest),
                    "--structure",
                    "YYYY/MM",
                    "--detect-similar",
                    "--similar-action",
                    "quarantine",
                    "--dedup-backend",
                    "builtin",
                    "--metadata-backend",
                    "builtin",
                    "--similar-backend",
                    "builtin",
                    "--no-progress",
                    "--dry-run",
                ),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(dry.returncode, 0, msg=dry.stderr)
            self.assertFalse(dest.exists())

            # Echter Lauf
            run1 = subprocess.run(
                _cli_cmd(
                    str(src1),
                    str(src2),
                    "-o",
                    str(dest),
                    "--structure",
                    "YYYY/MM",
                    "--detect-similar",
                    "--similar-action",
                    "quarantine",
                    "--dedup-backend",
                    "builtin",
                    "--metadata-backend",
                    "builtin",
                    "--similar-backend",
                    "builtin",
                    "--report",
                    str(report_path),
                    "--no-progress",
                ),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(run1.returncode, 0, msg=run1.stderr)
            self.assertTrue(report_path.exists())

            report = json.loads(report_path.read_text(encoding="utf-8"))
            counts = report["counts"]
            self.assertEqual(counts["scanned_total"], 5)
            self.assertEqual(counts["exact_duplicates"], 1)
            self.assertEqual(counts["collisions_resolved"], 1)
            self.assertEqual(counts["similar_groups"], 1)
            self.assertEqual(counts["similar_quarantined"], 1)
            self.assertEqual(counts["transferred"], 4)
            self.assertEqual(counts["errors"], 0)

            # Prüfe erwartete Zielstruktur
            self.assertTrue((dest / "2023" / "06" / "vacation.jpg").exists())
            self.assertTrue((dest / "2023" / "06" / "VACATION_1.JPG").exists())
            self.assertTrue((dest / "2024" / "01" / "VID_20240105_180000.mp4").exists())
            self.assertTrue((dest / "_similar" / "group_0001" / "vacation_small.jpg").exists())
            self.assertTrue((dest / "similar_images_report.json").exists())

            # Zweiter Lauf (Idempotenz): 0 neue Dateien übertragen, alle 5 als Duplikat erkannt
            report2_path = root / "report2.json"
            run2 = subprocess.run(
                _cli_cmd(
                    str(src1),
                    str(src2),
                    "-o",
                    str(dest),
                    "--structure",
                    "YYYY/MM",
                    "--dedup-backend",
                    "builtin",
                    "--metadata-backend",
                    "builtin",
                    "--report",
                    str(report2_path),
                    "--no-progress",
                ),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(run2.returncode, 0, msg=run2.stderr)
            report2 = json.loads(report2_path.read_text(encoding="utf-8"))
            self.assertEqual(report2["counts"]["transferred"], 0)
            self.assertEqual(report2["counts"]["exact_duplicates"], 5)

    @unittest.skipUnless(
        find_executable("czkawka_cli") and find_executable("exiftool"),
        "czkawka_cli und exiftool benötigt",
    )
    def test_sweet_spot_auto_mode_uses_real_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src1 = root / "src1"
            src2 = root / "src2"
            dest = root / "dest"
            src1.mkdir()
            src2.mkdir()

            f1 = src1 / "hero.jpg"
            _create_image(f1, seed=77, size=(360, 270), dt_str="2023:04:10 11:22:33")
            f1_dup = src2 / "hero_dup.jpg"
            f1_dup.write_bytes(f1.read_bytes())
            f1_sim = src2 / "hero_small.jpg"
            with Image.open(f1) as im:
                ImageEnhance.Brightness(im.resize((180, 135))).enhance(1.06).save(
                    f1_sim, format="JPEG", quality=78
                )

            # Kleines Video (falls ffmpeg vorhanden, echtes MP4; sonst Fake-Video)
            vid = src1 / "VID_20240506_120000.mp4"
            if subprocess.run(["where", "ffmpeg"], capture_output=True).returncode == 0:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=red:s=64x64:d=0.2",
                        "-metadata",
                        "creation_time=2024-05-06T12:00:00Z",
                        "-pix_fmt",
                        "yuv420p",
                        str(vid),
                    ],
                    capture_output=True,
                    check=True,
                )
            else:
                vid.write_bytes(b"fake-video-987654321")

            report_path = root / "sweet_report.json"
            proc = subprocess.run(
                _cli_cmd(
                    str(src1),
                    str(src2),
                    "-o",
                    str(dest),
                    "--detect-similar",
                    "--similar-action",
                    "quarantine",
                    "--report",
                    str(report_path),
                    "--no-progress",
                ),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["backends"]["dedup"], "czkawka")
            self.assertEqual(report["backends"]["metadata"], "hybrid (pillow+exiftool)")
            self.assertEqual(report["backends"]["similar"], "czkawka")
            self.assertEqual(report["counts"]["exact_duplicates"], 1)
            self.assertEqual(report["counts"]["similar_groups"], 1)
            self.assertEqual(report["counts"]["similar_quarantined"], 1)
            self.assertEqual(report["counts"]["transferred"], 3)
            self.assertTrue((dest / "2023" / "04" / "hero.jpg").exists())
            self.assertTrue((dest / "2024" / "05" / "VID_20240506_120000.mp4").exists())
            self.assertTrue((dest / "_similar" / "group_0001" / "hero_small.jpg").exists())

    def test_quarantine_memes_normal_and_inplace_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sorted_dir = root / "sorted"
            month_dir = sorted_dir / "2023" / "06"
            month_dir.mkdir(parents=True)
            existing_q = sorted_dir / "_quarantine" / "memes"
            existing_q.mkdir(parents=True)
            existing_s = sorted_dir / "_similar" / "group_0001"
            existing_s.mkdir(parents=True)

            # Echtes Kamerafoto mit EXIF-Belichtungszeit
            photo = month_dir / "family.jpg"
            _create_image(photo, seed=33, size=(320, 240), dt_str="2023:06:01 10:00:00")
            with Image.open(photo) as im:
                ex = Image.Exif()
                ex[271] = "Apple"
                ex[272] = "iPhone 15"
                sub = ex.get_ifd(EXIF_SUBIFD_TAG)
                sub[EXIF_DATE_TIME_ORIGINAL] = "2023:06:01 10:00:00"
                sub[33434] = 0.01  # ExposureTime
                im.save(photo, format="JPEG", quality=92, exif=ex)

            # Screenshot & animiertes GIF (sollen in Quarantäne wandern)
            shot = month_dir / "Screenshot_20230602_090000.png"
            Image.new("RGB", (400, 800), (245, 245, 245)).save(shot, format="PNG")
            anim = month_dir / "reaction.gif"
            g1 = Image.new("RGB", (100, 100), (255, 0, 0))
            g2 = Image.new("RGB", (100, 100), (0, 0, 255))
            g1.save(anim, save_all=True, append_images=[g2], duration=100, loop=0)

            # Bereits vorhandene Dateien in _quarantine und _similar müssen ignoriert werden
            old_q = existing_q / "old_meme.gif"
            g1.save(old_q, save_all=True, append_images=[g2], duration=100, loop=0)
            old_s = existing_s / "Screenshot_old.png"
            Image.new("RGB", (200, 200), (255, 255, 255)).save(old_s, format="PNG")

            report_path = root / "q_run.json"
            proc = subprocess.run(
                _cli_cmd(
                    str(sorted_dir),
                    "--quarantine-only",
                    "--mode",
                    "move",
                    "--meme-backend",
                    "heuristic",
                    "--metadata-backend",
                    "builtin",
                    "--report",
                    str(report_path),
                    "--no-progress",
                ),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["counts"]["memes_detected"], 2)
            self.assertEqual(report["counts"]["memes_quarantined"], 2)
            self.assertEqual(report["counts"]["errors"], 0)
            self.assertTrue(photo.exists())
            self.assertFalse(shot.exists())
            self.assertFalse(anim.exists())
            self.assertTrue((sorted_dir / "_quarantine" / "screenshots" / "Screenshot_20230602_090000.png").exists())
            self.assertTrue((sorted_dir / "_quarantine" / "stickers" / "reaction.gif").exists())
            self.assertTrue((sorted_dir / "quarantine_report.json").exists())
            self.assertTrue(old_q.exists())
            self.assertTrue(old_s.exists())

    def test_sources_file_with_comments_bom_and_quotes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src1 = root / "Mein Urlaub"
            src2 = root / "Backup"
            dest = root / "dest"
            src1.mkdir()
            src2.mkdir()

            _create_image(src1 / "beach.jpg", seed=11, size=(200, 150), dt_str="2022:08:01 12:00:00")
            _create_image(src2 / "mountain.jpg", seed=22, size=(200, 150), dt_str="2022:09:02 14:00:00")

            sources_txt = root / "quellen.txt"
            content = "\n".join(
                [
                    "# Kommentarzeile",
                    "",
                    f'"{src1}"',
                    f"  {src2}  ",
                    "   # eingerückter Kommentar",
                ]
            )
            sources_txt.write_text(content, encoding="utf-8-sig")

            proc = subprocess.run(
                _cli_cmd(
                    "--sources-file",
                    str(sources_txt),
                    "-o",
                    str(dest),
                    "--dedup-backend",
                    "builtin",
                    "--metadata-backend",
                    "builtin",
                    "--no-progress",
                ),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((dest / "2022" / "08" / "beach.jpg").exists())
            self.assertTrue((dest / "2022" / "09" / "mountain.jpg").exists())

            # Ohne Quellen und ohne --sources-file muss Exit-Code 2 kommen
            missing = subprocess.run(
                _cli_cmd("-o", str(dest)),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(missing.returncode, 2)


if __name__ == "__main__":
    unittest.main()
