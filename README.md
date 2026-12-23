# photomanager

Ein robustes Python-CLI-Tool, das mehrere Ordner rekursiv einliest, **exakte Duplikate** zuverlässig entfernt, **ähnliche Bilder optional erkennt** und alle Bilder und Videos mit **striktem, atomarem Kollisionsschutz** in eine neue Ordnerstruktur sortiert.

Funktioniert sofort ohne externe Zusatztools (Pillow EXIF + `ffprobe` + integriertes pHash/dHash + BK-Tree), bindet aber **ExifTool** und **Czkawka (`czkawka_cli`)** automatisch ein, sobald sie installiert sind.

## Features

- **Multi-Ordner-Scan**: Rekursives Einlesen beliebig vieler Quellordner; überlappende Quellen und ein Zielordner innerhalb einer Quelle werden automatisch ausgeschlossen. OS-Dateimüll (`._*`, `Thumbs.db`, `desktop.ini`, `.DS_Store`) wird ignoriert.
- **Zweistufige exakte Deduplizierung**: Dateigröße → Teil-Hash (erste + letzte 64 KiB) → vollständiger SHA-256. Prüft optional auch bereits vorhandene Dateien im Zielordner (idempotente Wiederholungsruns).
- **Flexible Metadaten-Extraktion**:
  - `exiftool` (Batch-Modus über UTF-8-Argfile, falls vorhanden)
  - `builtin` (Pillow EXIF inkl. SubIFD & Orientation + `ffprobe` für Videos)
  - Fallback über Dateinamen-Datum (`IMG_20230514_153022`, `IMG-20230514-WA0001`, …) → `mtime` oder `Unknown_Date`
- **Strikter Kollisionsschutz**:
  - Case-insensitive Reservierungstabelle (`IMG.JPG` vs. `img.jpg` werden sicher erkannt)
  - Automatische Suffixe (`counter`: `_1`, `_2`, … oder `hash`: `_<sha8>`)
  - Atomare Dateioperationen ohne Überschreiben (`O_CREAT | O_EXCL` bei Copy, `os.link` bei Hardlink/Move)
  - Byte-identische Kollisionen werden als Duplikat übersprungen statt als `_1` kopiert
- **Optionale Ähnlichkeitserkennung für Bilder**:
  - Integrierter 64-Bit-`phash` (2D-DCT) oder `dhash` mit exakter BK-Tree-Hamming-Suche (optional beschleunigt durch `numpy`)
  - Optionales `czkawka_cli`-Backend
  - Automatische Keeper-Auswahl (höchste Auflösung → Dateigröße → echtes EXIF-Datum → Quellpriorität)
  - Aktionen: `report` (nur JSON-Bericht), `quarantine` (in `_similar/group_XXXX/`), `skip` (überspringen)

## Sweet-Spot-Architektur

Im Standardmodus (`auto`) kombiniert `photomanager` automatisch die schnellsten Werkzeuge:

1. **Exakte Duplikate (`czkawka_cli dup`)**: Rust, Multithreading, BLAKE3 + Disk-Cache (Fallback: paralleles Python-SHA-256).
2. **Metadaten (`hybrid`)**: Blitzschnelles In-Process-Pillow-EXIF für Standard-JPEGs/PNGs/TIFFs/WebPs + gebündeltes `exiftool` (`-@ argfile`) für alle Videos, RAW/HEIC-Dateien und Bilder ohne Pillow-EXIF (Fallback: Pillow + `ffprobe`).
3. **Ähnliche Bilder (`czkawka_cli image`)**: Rust, Multithreading, 64-Bit-Perceptual-Hash + Disk-Cache (Fallback: paralleles Pillow-`pHash`/`dHash` + BK-Tree).
4. **Sortierung & Kollisionsschutz (Python)**: Atomares Kopieren/Verschieben ohne Überschreiben, Windows-sichere case-insensitive Kollisionsauflösung, Dry-Run und JSON-Berichte.
5. **Optionale Meme-/Screenshot-/Sticker-Quarantäne (`--quarantine-memes` / `--quarantine-only`)**:
   - **Stufe 1**: Echtes Kamera-EXIF (`Make`/`Model` + Belichtungszeit/Blende/ISO/Brennweite) wird sofort als Foto durchgewunken.
   - **Stufe 2**: Eindeutige Regeln (`Screenshot_*`, `Bildschirmfoto*`, animierte GIF/WebP, kleine transparente Sticker).
   - **Stufe 3**: Lokales, offline laufendes **OpenCLIP**-Modell (`--meme-backend auto|clip`) für unklare Bilder (z. B. WhatsApp ohne EXIF), mit schnellem Pillow+NumPy-Heuristik-Fallback (`--meme-backend heuristic`).

Die jeweils genutzten Backends werden am Ende jedes Laufs sowie im JSON-Bericht unter `"backends"` ausgegeben.

## Installation

```powershell
# Empfohlene externe Tools unter Windows (Sweet-Spot)
winget install --id OliverBetz.ExifTool --source winget
winget install --id qarmin.czkawka.cli --source winget

# Im Projektverzeichnis
python -m pip install -e .

# Mit optionalen Extras (Fortschrittsbalken, HEIC, schnellerer DCT via NumPy, lokale CLIP-Meme-Erkennung)
python -m pip install -e ".[progress,heif,fast,ai]"
```

### Optionale externe Tools

| Tool | Nutzen | Verhalten ohne Installation |
| --- | --- | --- |
| **ExifTool** (`OliverBetz.ExifTool`) | Umfassendste EXIF/XMP/QuickTime-Metadaten (inkl. RAW & Videos im Batch) | Automatischer Fallback auf Pillow EXIF + `ffprobe` |
| **Czkawka** (`qarmin.czkawka.cli` / `windows_czkawka_cli`) | Sehr schnelle exakte & visuelle Duplikatsuche in Rust (Multithreading + Cache) | Automatischer Fallback auf paralleles SHA-256 / pHash |
| **FFmpeg / ffprobe** | Video-Metadaten im `builtin`-Modus | Fallback auf Dateinamen-Datum / `mtime` |

## Beispiele

### 1. Probelauf (Dry-Run)
```powershell
photomanager "D:\Fotos_Alt" "D:\Handy_Backup" -o "D:\Sortiert" --dry-run
```

### 2. Sicher kopieren nach Jahr/Monat/Tag
```powershell
photomanager "D:\Fotos_Alt" "D:\Handy_Backup" -o "D:\Sortiert" --structure YYYY/MM/DD
```

### 3. Nach Medientyp und Datum trennen + Dateien umbenennen
```powershell
photomanager "D:\Import" -o "D:\Sortiert" --structure type/YYYY/MM --rename-pattern "{date}_{time}_{stem}" --lowercase-ext
```

### 4. Ähnliche Bilder erkennen & Nicht-Keeper in Quarantäne verschieben
```powershell
photomanager "D:\Fotos" -o "D:\Sortiert" --detect-similar --similar-action quarantine --similarity-threshold 8
```

### 5. Hash-basierter Kollisionsschutz + JSON-Bericht
```powershell
photomanager "D:\Quelle1" "D:\Quelle2" -o "D:\Sortiert" --collision-style hash --report "D:\Sortiert\sort_report.json"
```

### 6. Verschieben statt kopieren (inkl. Umgang mit exakten Duplikaten)
```powershell
# Duplikate sicher in D:\Sortiert\_duplicates\ sammeln
photomanager "D:\Eingang" -o "D:\Sortiert" --mode move --duplicate-action quarantine

# Oder nach erfolgreicher Referenzprüfung sicher aus den Quellen löschen (inkl. leerer Unterordner)
photomanager "D:\Eingang" -o "D:\Sortiert" --mode move --duplicate-action delete --remove-empty-dirs
```

### 7. Memes, Screenshots & Sticker direkt beim Sortieren in Quarantäne legen
```powershell
photomanager "D:\Import" -o "D:\Sortiert" --quarantine-memes --detect-similar --similar-action quarantine
```

### 8. Bereits sortierten Ordner nachträglich aufräumen (`--quarantine-only`)
```powershell
# Erst simulieren (Dry-Run)
photomanager "D:\sortiert" --quarantine-only --mode move --dry-run

# Danach echte Memes/Screenshots/Sticker nach D:\sortiert\_quarantine\<kategorie>\ verschieben
photomanager "D:\sortiert" --quarantine-only --mode move
```

### 9. Quellordner aus einer Textdatei lesen (`--sources-file`)
Inhalt von `quellen.txt`:
```text
# Alte Foto-Archive (Leerzeilen, # Kommentare und Anführungszeichen sind erlaubt)
"D:\Mein Urlaub\2022"
D:\Handy_Backup
```
Aufruf:
```powershell
photomanager --sources-file quellen.txt -o "D:\Sortiert" --detect-similar --similar-action quarantine --quarantine-memes
```

## Wichtige CLI-Optionen

| Option | Beschreibung | Standard |
| --- | --- | --- |
| `sources...` | Ein oder mehrere Quellordner (rekursiv) | *(optional mit `-i`)* |
| `-i, --sources-file` | Textdatei mit Quellpfaden (ein Pfad pro Zeile, `#` Kommentare, Anführungszeichen erlaubt; mehrfach angebbar) | *(keine)* |
| `-o, --dest` | Zielordner | *(Pflicht)* |
| `--mode` | `copy`, `move` oder `hardlink` | `copy` |
| `--structure` | Preset (`type/YYYY/MM` → `images/` & `videos/`, `type/YYYY/MM/DD`, `YYYY/MM`, `YYYY/MM/DD`, `YYYY/MM/type`) oder Template (`{year}`, `{month}`, `{day}`, `{type}`, `{camera}`, `{ext}`) | `type/YYYY/MM` |
| `--rename-pattern` | Muster ohne Endung (`{date}`, `{time}`, `{stem}`, `{camera}`) | *(Originalname)* |
| `--lowercase-ext` | Dateiendungen auf Kleinbuchstaben setzen | `aus` |
| `--collision-style` | `counter` (`_1`, `_2`) oder `hash` (`_<sha8>`) | `counter` |
| `--date-fallback` | `mtime` oder `unknown` (`Unknown_Date`) | `mtime` |
| `--dedup-backend` | `auto`, `czkawka` (Rust/BLAKE3) oder `builtin` (SHA-256) | `auto` |
| `--metadata-backend` | `auto`, `hybrid` (Pillow+ExifTool), `exiftool` oder `builtin` | `auto` |
| `--exiftool-path` | Eigener Pfad zu `exiftool` | `PATH` |
| `--no-check-dest` | Bestehende Zieldateien nicht auf Duplikate prüfen | `aus` |
| `--duplicate-action` | `skip` (bleiben in Quelle), `quarantine` (`_duplicates/`) oder `delete` (nach Referenzprüfung) | `skip` |
| `--detect-similar` | Optionale Ähnlichkeitserkennung aktivieren | `aus` |
| `--similar-backend` | `auto`, `czkawka` oder `builtin` | `auto` |
| `--czkawka-path` | Eigener Pfad zu `czkawka_cli` | `PATH` |
| `--hash-algo` | `phash` oder `dhash` | `phash` |
| `--similarity-threshold` | Max. Hamming-Distanz (`0–64`) | `8` |
| `--similar-action` | `report`, `quarantine` oder `skip` | `report` |
| `--quarantine-memes` | Hybride Meme-/Screenshot-/Sticker-Quarantäne aktivieren | `aus` |
| `--quarantine-only` | Bereits sortierten Ordner nachträglich bereinigen (ohne neu zu sortieren) | `aus` |
| `--meme-backend` | `auto` (CLIP falls installiert), `clip` oder `heuristic` | `auto` |
| `--meme-threshold` | Wahrscheinlichkeitsschwelle (`0.0–1.0`) | `0.65` |
| `--meme-categories` | Kategorien: `memes,screenshots,stickers,documents` | `memes,screenshots,stickers` |
| `--meme-action` | `quarantine`, `report` oder `skip` | `quarantine` |
| `--clip-model` | Eigenes OpenCLIP-Modell (`Name:Pretrained`) | `auto` |
| `--quarantine-report` | Eigenen Pfad für Quarantäne-JSON | `<dest>/quarantine_report.json` |
| `--include-ext` / `--exclude-ext` | Endungs-Filter (kommagetrennt) | *(alle Medien)* |
| `--follow-symlinks` | Symlinks mit Zyklen-Schutz folgen | `aus` |
| `--remove-empty-dirs` | Leere Unterverzeichnisse in den Quellen entfernen | `aus` |
| `-n, --dry-run` | Nur simulieren | `aus` |
| `--report` | Vollständigen JSON-Bericht schreiben | *(kein)* |
| `--similar-report` | Eigenen Pfad für Ähnlichkeits-JSON | `<dest>/similar_images_report.json` |
| `--no-progress`, `-v`, `-q` | Fortschritt / ausführliche Ausgabe / leise | `normal` |

## Tests ausführen

```powershell
python -m unittest discover -s tests -v
```
