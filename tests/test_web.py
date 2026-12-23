"""Tests for the local Web GUI server (web.py)."""

from __future__ import annotations

import json
import re
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image

from photomanager.metadata import EXIF_DATE_TIME_ORIGINAL, EXIF_SUBIFD_TAG
from photomanager.web import create_server


def _save_jpg(path: Path, color: tuple[int, int, int], size=(240, 180), dt_str: str | None = None) -> None:
    im = Image.new("RGB", size, color)
    if dt_str:
        ex = Image.Exif()
        ex[271] = "Canon"
        ex[272] = "EOS R6"
        sub = ex.get_ifd(EXIF_SUBIFD_TAG)
        sub[EXIF_DATE_TIME_ORIGINAL] = dt_str
        sub[33434] = 0.01  # ExposureTime -> camera fast-pass
        im.save(path, format="JPEG", quality=92, exif=ex)
    else:
        im.save(path, format="JPEG", quality=92)


class TestWebGUI(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_server(host="127.0.0.1", port=0)
        self.host, self.port = self.server.server_address[:2]
        self.base = f"http://{self.host}:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

        with urlopen(f"{self.base}/") as resp:
            self.html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
        m = re.search(r'const CSRF_TOKEN = "([^"]+)";', self.html)
        self.assertIsNotNone(m)
        self.token = m.group(1)  # type: ignore[union-attr]

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _get_json(self, path: str) -> dict:
        with urlopen(f"{self.base}{path}") as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, body: dict, token: str | None = None) -> tuple[int, dict]:
        headers = {"Content-Type": "application/json"}
        if token is not None:
            headers["X-PM-Token"] = token
        req = Request(
            f"{self.base}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(req) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_env_endpoint_and_security_guards(self) -> None:
        env = self._get_json("/api/env")
        self.assertIn("version", env)
        self.assertIn("tools", env)

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "dest"
            outside = Path(tmp) / "outside.jpg"
            protected = dest / "images" / "2023" / "05" / "keep.jpg"
            protected.parent.mkdir(parents=True)
            _save_jpg(outside, (10, 20, 30))
            _save_jpg(protected, (40, 50, 60))

            # Missing CSRF token -> 403
            code, _ = self._post_json("/api/review/delete", {"dest": str(dest), "paths": [str(protected)]}, token=None)
            self.assertEqual(code, 403)

            # Thumbnail outside dest -> 403
            qs = urlencode({"dest": str(dest), "path": str(outside), "size": "120"})
            with self.assertRaises(HTTPError) as ctx:
                urlopen(f"{self.base}/api/thumb?{qs}")
            self.assertEqual(ctx.exception.code, 403)

            # Deleting from images/ -> 403 and file remains intact
            code2, _ = self._post_json(
                "/api/review/delete",
                {"dest": str(dest), "paths": [str(protected)]},
                token=self.token,
            )
            self.assertEqual(code2, 403)
            self.assertTrue(protected.exists())

    def test_run_job_and_review_quarantine_and_similar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            dest = root / "dest"
            src.mkdir()

            _save_jpg(src / "family.jpg", (80, 120, 160), dt_str="2023:05:10 11:00:00")
            Image.new("RGB", (400, 800), (245, 245, 245)).save(src / "Screenshot_20230511_120000.png", format="PNG")

            anim = src / "sticker.gif"
            g1 = Image.new("RGB", (100, 100), (255, 0, 0))
            g2 = Image.new("RGB", (100, 100), (0, 255, 0))
            g1.save(anim, save_all=True, append_images=[g2], duration=100, loop=0)

            code, _ = self._post_json(
                "/api/run",
                {
                    "sources": [str(src)],
                    "dest": str(dest),
                    "mode": "copy",
                    "structure": "type/YYYY/MM",
                    "dedup_backend": "builtin",
                    "metadata_backend": "builtin",
                    "quarantine_memes": True,
                    "meme_backend": "heuristic",
                    "meme_action": "quarantine",
                    "detect_similar": False,
                },
                token=self.token,
            )
            self.assertEqual(code, 202)

            status = {}
            for _ in range(50):
                status = self._get_json("/api/job/status")
                if status["state"] in ("done", "error", "cancelled"):
                    break
                time.sleep(0.1)
            self.assertEqual(status["state"], "done", msg=status)
            self.assertEqual(status["summary"]["counts"]["memes_quarantined"], 2)
            self.assertTrue((dest / "images" / "2023" / "05" / "family.jpg").exists())

            # Quarantine list & thumbnail
            q_data = self._get_json(f"/api/review/quarantine?{urlencode({'dest': str(dest)})}")
            self.assertEqual(len(q_data["items"]), 2)
            shot_item = next(i for i in q_data["items"] if i["category"] == "screenshots")
            sticker_item = next(i for i in q_data["items"] if i["category"] == "stickers")

            qs = urlencode({"dest": str(dest), "path": shot_item["path"], "size": "160"})
            with urlopen(f"{self.base}/api/thumb?{qs}") as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("Content-Type"), "image/jpeg")
                self.assertGreater(len(resp.read()), 100)

            # Restore screenshot -> moved into images/
            rc, rdata = self._post_json(
                "/api/review/restore",
                {"dest": str(dest), "paths": [shot_item["path"]], "structure": "type/YYYY/MM"},
                token=self.token,
            )
            self.assertEqual(rc, 200)
            self.assertEqual(len(rdata["restored"]), 1)
            self.assertFalse(Path(shot_item["path"]).exists())
            self.assertTrue(Path(rdata["restored"][0]["to"]).exists())

            # Delete sticker -> removed from _quarantine/stickers/
            dc, ddata = self._post_json(
                "/api/review/delete",
                {"dest": str(dest), "paths": [sticker_item["path"]]},
                token=self.token,
            )
            self.assertEqual(dc, 200)
            self.assertEqual(len(ddata["deleted"]), 1)
            self.assertFalse(Path(sticker_item["path"]).exists())

            # Similar review endpoint sorted by descending distance
            keeper = dest / "images" / "2023" / "05" / "family.jpg"
            g_dir = dest / "_similar" / "group_0001"
            g_dir.mkdir(parents=True)
            variant = g_dir / "family_var.jpg"
            _save_jpg(variant, (80, 120, 160), size=(120, 90))
            (dest / "similar_images_report.json").write_text(
                json.dumps(
                    {
                        "groups": [
                            {
                                "group_id": 1,
                                "backend": "czkawka",
                                "members": [
                                    {"path": str(keeper), "is_keeper": True, "distance": 0, "width": 240, "height": 180, "size": keeper.stat().st_size},
                                    {"path": str(variant), "is_keeper": False, "distance": 4, "width": 120, "height": 90, "size": variant.stat().st_size},
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            sim = self._get_json(f"/api/review/similar?{urlencode({'dest': str(dest)})}")
            self.assertEqual(sim["group_count"], 1)
            self.assertEqual(sim["groups"][0]["max_distance"], 4)
            self.assertTrue(sim["groups"][0]["keeper"]["exists"])

    def test_macos_osascript_folder_and_file_pickers(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from photomanager.web import _pick_folder_dialog, _pick_sources_file_dialog

        with patch("photomanager.web.sys.platform", "darwin"):
            with patch(
                "photomanager.web.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout="/Users/demo/Pictures/\n"),
            ):
                self.assertEqual(_pick_folder_dialog(), "/Users/demo/Pictures")

            with patch(
                "photomanager.web.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout="/\n"),
            ):
                self.assertEqual(_pick_folder_dialog(), "/")

            with patch(
                "photomanager.web.subprocess.run",
                return_value=SimpleNamespace(returncode=1, stdout=""),
            ):
                self.assertIsNone(_pick_folder_dialog())

            with tempfile.TemporaryDirectory() as tmp:
                src_dir = Path(tmp) / "photos"
                src_dir.mkdir()
                sf = Path(tmp) / "sources.txt"
                sf.write_text(f"{src_dir}\n", encoding="utf-8")
                with patch(
                    "photomanager.web.subprocess.run",
                    return_value=SimpleNamespace(returncode=0, stdout=f"{sf}\n"),
                ):
                    picked, paths = _pick_sources_file_dialog()
                self.assertEqual(picked, str(sf))
                self.assertEqual(paths, [str(src_dir)])


if __name__ == "__main__":
    unittest.main()
