# photomanager

A robust Python CLI tool that recursively scans multiple folders, reliably removes **exact duplicates**, optionally detects **similar images** and **non-photos (memes, screenshots, stickers, documents)**, and sorts all images and videos into a clean folder structure with **strict, atomic collision protection**.

Works out of the box without any external dependencies (Pillow EXIF + `ffprobe` + built-in pHash/dHash + BK-Tree), and automatically leverages **ExifTool** and **Czkawka (`czkawka_cli`)** when installed.

## Output Layout

By default (`--structure type/YYYY/MM`), sorted media is cleanly separated from quarantine and duplicate folders so you can easily process `images/` or `videos/` recursively afterwards:

```text
dest/
├── images/
│   ├── 2023/04/...
│   └── Unknown_Date/...
├── videos/
│   ├── 2024/05/...
│   └── Unknown_Date/...
├── _quarantine/      (memes, screenshots, stickers, documents)
├── _similar/         (group_0001, group_0002, ...)
└── _duplicates/      (when using --duplicate-action quarantine)
```

## Features

- **Multi-folder recursive scanning**: Accepts any number of source directories (or reads them from text files via `--sources-file`). Automatically excludes overlapping sources, destination folders placed inside a source, and OS junk files (`._*`, `Thumbs.db`, `desktop.ini`, `.DS_Store`). Includes `.heic`/`.heif`, RAW formats, and Apple Live Photo `.qt` clips.
- **Exact deduplication**: Two-stage detection via file size → partial hash (first + last 64 KiB) → full SHA-256 (or BLAKE3 via `czkawka_cli dup`). Optionally checks against existing files in the destination folder for idempotent re-runs. Supports `skip`, `quarantine` (`_duplicates/`), or safe reference-verified `delete`.
- **Flexible metadata extraction**:
  - `hybrid` (default when ExifTool is installed): fast in-process Pillow EXIF for standard image formats + batched `exiftool` (`-@ argfile`) for videos, RAW/HEIC files, and images missing Pillow EXIF.
  - `exiftool`: full ExifTool batch extraction.
  - `builtin`: Pillow EXIF (including SubIFD & orientation) + `ffprobe` for videos.
  - Filename date fallback (`IMG_20230514_153022`, `IMG-20230514-WA0001`, …) → `mtime` or `Unknown_Date`.
- **Strict collision protection**:
  - Case-insensitive reservation registry (safely catches `IMG.JPG` vs. `img.jpg` on Windows/macOS).
  - Automatic suffixes (`counter`: `_1`, `_2`, … or `hash`: `_<sha8>`).
  - Atomic, non-overwriting file operations (`O_CREAT | O_EXCL` on copy, `os.link` on hardlink/move with safe cross-device fallback).
  - Byte-identical collisions are treated as exact duplicates rather than renamed to `_1`.
- **Optional similar image detection (`--detect-similar`)**:
  - Uses `czkawka_cli image` (Rust, multithreaded, disk-cached) when installed, or built-in 64-bit `phash` (2D-DCT) / `dhash` with exact BK-Tree Hamming search (optionally accelerated with `numpy`).
  - Automatic keeper selection (highest resolution → largest file size → true EXIF date → source order priority).
  - Actions: `report` (JSON report only), `quarantine` (`_similar/group_XXXX/`), or `skip`.
- **Optional hybrid meme/screenshot/sticker quarantine (`--quarantine-memes` / `--quarantine-only`)**:
  - **Stage 1**: Real camera EXIF (`Make`/`Model` + exposure/aperture/ISO/focal length) fast-passes genuine camera photos.
  - **Stage 2**: Fast deterministic rules (`Screenshot_*`, `Bildschirmfoto*`, animated GIF/WebP, small transparent sticker assets, explicit meme filenames).
  - **Stage 3**: Local offline **OpenCLIP** (`MobileCLIP-S1`) zero-shot classification using pairwise 2-way scoring against portrait, pet, and scene photo sub-prototypes, with a fast Pillow + NumPy visual heuristic fallback (`--meme-backend heuristic`).
- **Safe empty-directory cleanup (`--remove-empty-dirs`)**: Bottom-up pruning via `rmdir()` that protects source roots, the destination folder, and quarantine folders.

## Sweet-Spot Hybrid Architecture

In default `auto` mode, `photomanager` automatically combines the fastest available backends:

1. **Exact duplicates (`czkawka_cli dup`)**: Rust, multithreaded, BLAKE3 + disk cache (fallback: multithreaded Python SHA-256).
2. **Metadata (`hybrid`)**: In-process Pillow EXIF for standard JPEGs/PNGs/TIFFs/WebPs + batched `exiftool` for videos, RAW/HEIC, and missing EXIF (fallback: Pillow + `ffprobe`).
3. **Similar images (`czkawka_cli image`)**: Rust, multithreaded, 64-bit perceptual hash + `Lanczos3` + disk cache (fallback: multithreaded Pillow `pHash`/`dHash` + BK-Tree).
4. **Non-photo quarantine (`hybrid`)**: Camera-EXIF fast-pass + deterministic rules + local OpenCLIP (`MobileCLIP-S1`) accelerated via DirectML/CUDA ONNX GPU when available (fallback: batched PyTorch CLIP or Pillow + NumPy visual heuristic).
5. **Sorting & collision protection (Python)**: Atomic non-overwriting transfers, case-insensitive collision handling, dry-run simulation, and structured JSON reports.

The active backends are printed at the end of every run and recorded under `"backends"` in the JSON report.

## Installation

### Prerequisites: Python 3.10+

Make sure **Python 3.10 or newer** is installed before continuing (`3.12–3.14` recommended for AI/GPU extras).

> **Windows note:** Windows includes a placeholder `python.exe` that redirects to the Microsoft Store if Python is not installed. Install Python via `winget install --id Python.Python.3.14 --source winget` (or from [python.org](https://www.python.org/downloads/) with **"Add python.exe to PATH"** checked), then open a new terminal. If `python` still opens the Microsoft Store, use `py -3.14` instead or disable `python.exe` / `python3.exe` under *Settings → Apps → Advanced app settings → App execution aliases*.

On **Windows**:

```powershell
# Install Python & recommended external tools (Sweet-Spot backends)
winget install --id Python.Python.3.14 --source winget
winget install --id OliverBetz.ExifTool --source winget
winget install --id qarmin.czkawka.cli --source winget

# Create & activate virtual environment from the repository directory
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install package
python -m pip install -e .

# With optional extras (progress bars, HEIC decoding, NumPy DCT speedup, local CLIP classifier)
python -m pip install -e ".[progress,heif,fast,ai]"

# Optional Windows GPU acceleration for people detection & CLIP meme detection (DirectML for AMD/Intel/NVIDIA)
python -m pip install -e ".[progress,heif,fast,ai,directml]"
```

On **macOS** (Apple Silicon & Intel):

```bash
# Recommended external tools & Python on macOS (Homebrew)
brew install python exiftool czkawka ffmpeg

# Create & activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install without the Windows-only "directml" extra
python3 -m pip install -e ".[progress,heif,fast,ai]"
```

On Apple Silicon Macs, OpenCLIP (`MobileCLIP-S1`) automatically uses PyTorch **MPS (Metal)** GPU acceleration when available.

> **Tip:** Once the virtual environment is activated, `photomanager` and `photomanager-gui` work directly. If your `Scripts/` or `bin/` folder is not on `PATH` (or the venv is not activated), you can always run them via `python -m photomanager ...` and `python -m photomanager.web ...` (e.g. `.\.venv\Scripts\python.exe -m photomanager ...`).

### Optional External Tools

| Tool                                                                 | Purpose                                                                      | Fallback when not installed                         |
| -------------------------------------------------------------------- | ---------------------------------------------------------------------------- | --------------------------------------------------- |
| **ExifTool** (`OliverBetz.ExifTool`)                         | Comprehensive EXIF/XMP/QuickTime metadata (incl. RAW & videos in batch mode) | Automatic fallback to Pillow EXIF + `ffprobe`     |
| **Czkawka** (`qarmin.czkawka.cli` / `windows_czkawka_cli`) | Very fast exact & visual duplicate detection in Rust (multithreaded + cache) | Automatic fallback to multithreaded SHA-256 / pHash |
| **FFmpeg / ffprobe**                                           | Video metadata in `builtin` mode                                           | Fallback to filename date / `mtime`               |

## Web GUI

Start the built-in local web interface (no extra dependencies, binds strictly to `127.0.0.1`):

```powershell
# Launch Web GUI and open it in your default browser
photomanager-gui
# (or without PATH / activated venv: python -m photomanager.web)

# Or pre-select an existing sorted folder for instant Quarantine / Similar review
photomanager-gui --dest "D:\Sorted"
```

The Web GUI provides:

- **Sort & Organize**: native folder picker & `sources.txt` loader, all sorting/dedup/similarity/meme options, Dry-Run, live progress bar, and cancel button.
- **Quarantine Review**: filterable gallery of `_quarantine/` (`memes`, `screenshots`, `stickers`, `documents`) sorted by lowest confidence first, lightbox preview (`←`/`→`/`Esc`), bulk select, 1-click **Restore to Photos**, and safe **Delete**.
- **Similar Review**: side-by-side comparison of `_similar/` pairs (highest distance first), 1-click **Keep Both (Restore)**, **Delete**, and bulk delete for exact `dist = 0` duplicates.

## Usage Examples

### 1. Dry-run preview

```powershell
photomanager "D:\Photos_Old" "D:\Phone_Backup" -o "D:\Sorted" --dry-run
```

### 2. Copy into year/month/day structure

```powershell
photomanager "D:\Photos_Old" "D:\Phone_Backup" -o "D:\Sorted" --structure YYYY/MM/DD
```

### 3. Rename files while sorting

```powershell
photomanager "D:\Import" -o "D:\Sorted" --structure type/YYYY/MM --rename-pattern "{date}_{time}_{stem}" --lowercase-ext
```

### 4. Detect similar images and quarantine non-keepers

```powershell
photomanager "D:\Photos" -o "D:\Sorted" --detect-similar --similar-action quarantine --similarity-threshold 5
```

### 5. Hash-based collision suffixes + full JSON report

```powershell
photomanager "D:\Source1" "D:\Source2" -o "D:\Sorted" --collision-style hash --report "D:\Sorted\report.json"
```

### 6. Move files, handle exact duplicates, and remove empty directories

```powershell
# Move duplicates into D:\Sorted\_duplicates\
photomanager "D:\Inbox" -o "D:\Sorted" --mode move --duplicate-action quarantine --remove-empty-dirs

# Or safely delete exact duplicates after verifying the surviving keeper on disk
photomanager "D:\Inbox" -o "D:\Sorted" --mode move --duplicate-action delete --remove-empty-dirs
```

### 7. Quarantine memes, screenshots, stickers (and optionally documents/QR codes) during sorting

```powershell
photomanager "D:\Import" -o "D:\Sorted" --mode move --detect-similar --similar-action quarantine --quarantine-memes
```

Add `--meme-categories memes,screenshots,stickers,documents` to also quarantine scanned documents, receipts, slides, and QR codes.

### 8. Clean up an already sorted folder in place (`--quarantine-only`)

```powershell
# Preview first (dry-run)
photomanager "D:\Sorted" --quarantine-only --mode move --dry-run

# Move detected non-photos into D:\Sorted\_quarantine\<category>\
photomanager "D:\Sorted" --quarantine-only --mode move
```

### 9. Separate photos with people (and optionally animals) into a parallel `people/YYYY/MM/` folder

```powershell
# During sorting (non-people photos like cars/landscapes stay in images/YYYY/MM/)
photomanager "D:\Import" -o "D:\Sorted" --mode move --split-people --include-animals

# Or on an already sorted folder in place
photomanager "D:\Sorted" --split-people-only --include-animals --mode move --remove-empty-dirs
```

### 10. Read source paths from a text file (`--sources-file`)

Example `sources.txt`:

```text
# Blank lines, # comments, and surrounding quotes are supported
"D:\My Vacation\2022"
D:\Phone_Backup
```

Run:

```powershell
photomanager --sources-file sources.txt -o "D:\Sorted" --mode move --detect-similar --similar-action quarantine --quarantine-memes
```

## CLI Options

| Option                                             | Description                                                                                                                                                                                | Default                                     |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------- |
| `sources...`                                     | One or more source directories (scanned recursively)                                                                                                                                       | *(optional with `-i`)*                  |
| `-i, --sources-file`                             | Text file with source paths (one per line; `#` comments & quotes allowed; repeatable)                                                                                                    | *(none)*                                  |
| `-o, --dest`                                     | Destination directory                                                                                                                                                                      | *(required except `--quarantine-only`)* |
| `--mode`                                         | `copy`, `move`, or `hardlink`                                                                                                                                                        | `copy`                                    |
| `--structure`                                    | Preset (`type/YYYY/MM`, `type/YYYY/MM/DD`, `YYYY/MM`, `YYYY/MM/DD`, `YYYY/MM/type`) or custom template (`{year}`, `{month}`, `{day}`, `{type}`, `{camera}`, `{ext}`) | `type/YYYY/MM`                            |
| `--rename-pattern`                               | Filename template without extension (`{date}`, `{time}`, `{stem}`, `{camera}`)                                                                                                     | *(original name)*                         |
| `--lowercase-ext`                                | Normalize destination file extensions to lowercase                                                                                                                                         | `off`                                     |
| `--collision-style`                              | `counter` (`_1`, `_2`, …) or `hash` (`_<sha8>`)                                                                                                                                 | `counter`                                 |
| `--date-fallback`                                | Fallback when no EXIF/video/filename date exists: `mtime` or `unknown` (`Unknown_Date`)                                                                                              | `mtime`                                   |
| `--dedup-backend`                                | `auto`, `czkawka` (Rust/BLAKE3), or `builtin` (SHA-256)                                                                                                                              | `auto`                                    |
| `--metadata-backend`                             | `auto`, `hybrid` (Pillow + ExifTool), `exiftool`, or `builtin`                                                                                                                     | `auto`                                    |
| `--exiftool-path`                                | Custom path to `exiftool`                                                                                                                                                                | `PATH`                                    |
| `--no-check-dest`                                | Skip checking existing destination files for duplicates                                                                                                                                    | `off`                                     |
| `--duplicate-action`                             | `skip` (leave in source), `quarantine` (`_duplicates/`), or `delete` (after reference check)                                                                                       | `skip`                                    |
| `--detect-similar`                               | Enable similar image detection                                                                                                                                                             | `off`                                     |
| `--similar-backend`                              | `auto`, `czkawka`, or `builtin`                                                                                                                                                      | `auto`                                    |
| `--czkawka-path`                                 | Custom path to `czkawka_cli` / `windows_czkawka_cli`                                                                                                                                   | `PATH`                                    |
| `--hash-algo`                                    | Built-in perceptual hash: `phash` or `dhash`                                                                                                                                           | `phash`                                   |
| `--similarity-threshold`                         | Maximum Hamming distance (`0–64`)                                                                                                                                                       | `5`                                       |
| `--similar-action`                               | `report`, `quarantine`, or `skip`                                                                                                                                                    | `report`                                  |
| `--quarantine-memes`                             | Enable hybrid meme/screenshot/sticker quarantine                                                                                                                                           | `off`                                     |
| `--quarantine-only`                              | Clean up an already sorted folder without re-sorting real photos/videos                                                                                                                    | `off`                                     |
| `--meme-backend`                                 | `auto` (CLIP if installed), `clip`, or `heuristic`                                                                                                                                   | `auto`                                    |
| `--meme-threshold`                               | Probability threshold (`0.0–1.0`)                                                                                                                                                       | `0.65`                                    |
| `--meme-categories`                              | Comma-separated categories: `memes,screenshots,stickers,documents`                                                                                                                       | `memes,screenshots,stickers`              |
| `--meme-action`                                  | `quarantine`, `report`, or `skip`                                                                                                                                                    | `quarantine`                              |
| `--clip-model`                                   | Custom OpenCLIP model (`Name:Pretrained`)                                                                                                                                                | `MobileCLIP-S1:datacompdr`                |
| `--quarantine-report`                            | Custom path for quarantine JSON report                                                                                                                                                     | `<dest>/quarantine_report.json`           |
| `--split-people`                                 | Move photos containing people into `<dest>/<people-dir>/YYYY/MM/`                                                                                                                        | `off`                                     |
| `--split-people-only`                            | Split photos with people in an already sorted folder in place                                                                                                                              | `off`                                     |
| `--people-backend`                               | `auto` (hybrid SSDLite320 + CLIP on GPU when available), `hybrid`, `onnx`, `detector`, or `clip`                                                                                 | `auto`                                    |
| `--people-threshold`                             | Person/animal detection confidence threshold (`0.0–1.0`)                                                                                                                                | `0.42`                                    |
| `--people-dir`                                   | Target folder name for photos with people                                                                                                                                                  | `people`                                  |
| `--include-animals`                              | Also move photos containing animals/pets into `<people-dir>/`                                                                                                                            | `off`                                     |
| `--people-report`                                | Custom path for people detection JSON report                                                                                                                                               | `<dest>/people_report.json`               |
| `--include-ext` / `--exclude-ext`              | Comma-separated extension whitelist / blacklist                                                                                                                                            | *(all media)*                             |
| `--skip-live-photos` / `--no-skip-live-photos` | Skip Apple/iOS Live Photo motion clips (`*.heic.qt`, companion `.mov`/`.qt`)                                                                                                         | `on`                                      |
| `--follow-symlinks`                              | Follow symbolic links (with cycle protection)                                                                                                                                              | `off`                                     |
| `--remove-empty-dirs`                            | Remove empty subdirectories from sources after the run                                                                                                                                     | `off`                                     |
| `-n, --dry-run`                                  | Simulate only — do not modify files                                                                                                                                                       | `off`                                     |
| `--report`                                       | Write full JSON execution report                                                                                                                                                           | *(none)*                                  |
| `--similar-report`                               | Custom path for similar-images JSON report                                                                                                                                                 | `<dest>/similar_images_report.json`       |
| `--no-progress`, `-v`, `-q`                  | Disable progress bar / verbose output / quiet mode                                                                                                                                         | `normal`                                  |

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

## License

This project is licensed under the [MIT License](LICENSE).
