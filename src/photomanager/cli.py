"""Kommandozeilen-Schnittstelle (CLI) für photomanager."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from photomanager import __version__
from photomanager.memes import DEFAULT_MEME_CATEGORIES, VALID_MEME_CATEGORIES
from photomanager.models import (
    ActionType,
    CollisionStyle,
    DuplicateAction,
    RunSummary,
    SimilarAction,
    SortConfig,
    TransferMode,
)
from photomanager.pipeline import run_pipeline


def load_sources_from_file(file_path: Path) -> list[Path]:
    """Read source directory paths line by line from a text file (UTF-8, incl. BOM)."""
    if not file_path.exists():
        raise ValueError(f"Sources file does not exist: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Sources file is not a regular file: {file_path}")

    paths: list[Path] = []
    for raw_line in file_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if len(line) >= 2 and line[0] == line[-1] and line[0] in ('"', "'"):
            line = line[1:-1].strip()
        if not line:
            continue
        paths.append(Path(line).expanduser())
    return paths


def _parse_ext_list(raw: str | None) -> set[str] | None:
    if not raw:
        return None
    exts = {item.strip().lower() for item in raw.split(",") if item.strip()}
    return {e if e.startswith(".") else f".{e}" for e in exts} or None


def _validate_threshold(value: str) -> int:
    try:
        num = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Must be an integer between 0 and 64.") from exc
    if num < 0 or num > 64:
        raise argparse.ArgumentTypeError("Must be between 0 and 64.")
    return num


def _validate_probability(value: str) -> float:
    try:
        num = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Must be a number between 0.0 and 1.0.") from exc
    if num < 0.0 or num > 1.0:
        raise argparse.ArgumentTypeError("Must be between 0.0 and 1.0.")
    return num


def _parse_meme_categories(raw: str | None) -> set[str]:
    if not raw:
        return set(DEFAULT_MEME_CATEGORIES)
    cats = {item.strip().lower() for item in raw.split(",") if item.strip()}
    invalid = cats - VALID_MEME_CATEGORIES
    if invalid:
        raise ValueError(
            f"Unknown --meme-categories: {sorted(invalid)}. "
            f"Allowed: {sorted(VALID_MEME_CATEGORIES)}"
        )
    return cats or set(DEFAULT_MEME_CATEGORIES)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photomanager",
        description=(
            "Recursively scans multiple folders, removes exact duplicates, optionally detects "
            "similar images and non-photos (memes/screenshots/stickers), and sorts all images "
            "and videos into a clean folder structure with strict collision protection."
        ),
    )
    parser.add_argument(
        "sources",
        nargs="*",
        type=Path,
        default=[],
        help="One or more source directories (scanned recursively).",
    )
    parser.add_argument(
        "-i",
        "--sources-file",
        action="append",
        type=Path,
        default=[],
        help=(
            "Text file containing source directories (one path per line; # comments, "
            "blank lines, and surrounding quotes allowed; repeatable)."
        ),
    )
    parser.add_argument(
        "-o",
        "--dest",
        required=False,
        default=None,
        type=Path,
        help=(
            "Destination directory for the sorted folder structure "
            "(optional with --quarantine-only; defaults to the source directory)."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in TransferMode],
        default=TransferMode.COPY.value,
        help="Transfer mode: copy (default), move, or hardlink.",
    )
    parser.add_argument(
        "--structure",
        default="type/YYYY/MM",
        help=(
            "Destination layout preset (default: type/YYYY/MM -> images/YYYY/MM and videos/YYYY/MM; "
            "others: YYYY/MM, YYYY/MM/DD, YYYY/MM/type, type/YYYY/MM/DD) or a custom template "
            "using {year}, {month}, {day}, {type}, {camera}, {ext}."
        ),
    )
    parser.add_argument(
        "--rename-pattern",
        default=None,
        help="Optional rename template (without extension), e.g. '{date}_{time}_{stem}'.",
    )
    parser.add_argument(
        "--lowercase-ext",
        action="store_true",
        help="Normalize destination file extensions to lowercase.",
    )
    parser.add_argument(
        "--collision-style",
        choices=[c.value for c in CollisionStyle],
        default=CollisionStyle.COUNTER.value,
        help="Collision suffix style: counter (_1, _2, ...) or hash (_<sha8>).",
    )
    parser.add_argument(
        "--date-fallback",
        choices=["mtime", "unknown"],
        default="mtime",
        help="Fallback when no EXIF/video/filename date is found: mtime (default) or unknown.",
    )
    parser.add_argument(
        "--dedup-backend",
        choices=["auto", "czkawka", "builtin"],
        default="auto",
        help="Deduplication backend: auto (default), czkawka (Rust/BLAKE3), or builtin (SHA-256).",
    )
    parser.add_argument(
        "--metadata-backend",
        choices=["auto", "hybrid", "exiftool", "builtin"],
        default="auto",
        help=(
            "Metadata backend: auto (default: hybrid when ExifTool is installed), "
            "hybrid (Pillow + ExifTool batch), exiftool, or builtin (Pillow + ffprobe)."
        ),
    )
    parser.add_argument(
        "--exiftool-path",
        default=None,
        help="Optional path to the exiftool executable.",
    )
    parser.add_argument(
        "--no-check-dest",
        action="store_true",
        help="Do not check existing files in the destination folder for duplicates.",
    )
    parser.add_argument(
        "--duplicate-action",
        choices=[a.value for a in DuplicateAction],
        default=DuplicateAction.SKIP.value,
        help=(
            "Action for exact duplicates: skip (default, keep in source), "
            "quarantine (move/copy to <dest>/_duplicates/), or delete (after reference check)."
        ),
    )
    parser.add_argument(
        "--detect-similar",
        action="store_true",
        help="Enable similar image detection.",
    )
    parser.add_argument(
        "--similar-backend",
        choices=["auto", "czkawka", "builtin"],
        default="auto",
        help="Similarity backend: auto (default), czkawka, or builtin (pHash/dHash).",
    )
    parser.add_argument(
        "--czkawka-path",
        default=None,
        help="Optional path to the czkawka_cli executable.",
    )
    parser.add_argument(
        "--hash-algo",
        choices=["phash", "dhash"],
        default="phash",
        help="Perceptual hash algorithm for built-in detection (default: phash).",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=_validate_threshold,
        default=5,
        help="Maximum Hamming distance for similarity (0-64, default: 5).",
    )
    parser.add_argument(
        "--similar-action",
        choices=[a.value for a in SimilarAction],
        default=SimilarAction.REPORT.value,
        help="Action for similar non-keeper images: report (default), quarantine, or skip.",
    )
    parser.add_argument(
        "--quarantine-memes",
        action="store_true",
        help="Enable hybrid detection of memes, screenshots, and stickers.",
    )
    parser.add_argument(
        "--quarantine-only",
        action="store_true",
        help=(
            "Scan an already sorted folder for memes/screenshots/stickers in place "
            "(implies --quarantine-memes; real photos and videos are left untouched)."
        ),
    )
    parser.add_argument(
        "--meme-backend",
        choices=["auto", "clip", "heuristic"],
        default="auto",
        help="Meme backend: auto (default: CLIP if installed), clip, or heuristic.",
    )
    parser.add_argument(
        "--meme-threshold",
        type=_validate_probability,
        default=0.65,
        help="Probability threshold for meme quarantine (0.0-1.0, default: 0.65).",
    )
    parser.add_argument(
        "--meme-categories",
        default="memes,screenshots,stickers",
        help="Comma-separated categories: memes,screenshots,stickers,documents (default omits documents).",
    )
    parser.add_argument(
        "--meme-action",
        choices=[a.value for a in SimilarAction],
        default=SimilarAction.QUARANTINE.value,
        help="Action for detected memes/screenshots/stickers: quarantine (default), report, or skip.",
    )
    parser.add_argument(
        "--clip-model",
        default=None,
        help="Optional OpenCLIP model spec (e.g. 'MobileCLIP-S1:datacompdr' or 'ViT-B-32:laion2b_s34b_b79k').",
    )
    parser.add_argument(
        "--quarantine-report",
        type=Path,
        default=None,
        help="Optional path for the meme quarantine JSON report.",
    )
    parser.add_argument(
        "--split-people",
        action="store_true",
        help="Move photos containing people into a parallel <dest>/<people-dir>/YYYY/MM/ structure.",
    )
    parser.add_argument(
        "--split-people-only",
        action="store_true",
        help=(
            "Scan an already sorted folder and move photos with people into <dest>/<people-dir>/YYYY/MM/ "
            "(implies --split-people; skips videos, _quarantine, and _similar)."
        ),
    )
    parser.add_argument(
        "--people-backend",
        choices=["auto", "hybrid", "onnx", "detector", "clip"],
        default="auto",
        help="People detection backend: auto (default: hybrid SSDLite320 + CLIP on GPU when available), hybrid, onnx, detector, or clip.",
    )
    parser.add_argument(
        "--people-threshold",
        type=_validate_probability,
        default=0.42,
        help="Confidence threshold for person/animal detection (0.0-1.0, default: 0.42).",
    )
    parser.add_argument(
        "--people-dir",
        default="people",
        help="Target folder name for photos with people (default: people).",
    )
    parser.add_argument(
        "--include-animals",
        action="store_true",
        help="Also move photos containing animals/pets into the <people-dir>/ folder.",
    )
    parser.add_argument(
        "--people-report",
        type=Path,
        default=None,
        help="Optional path for the people detection JSON report.",
    )
    parser.add_argument(
        "--include-ext",
        default=None,
        help="Comma-separated whitelist of file extensions (e.g. 'jpg,png,mp4').",
    )
    parser.add_argument(
        "--exclude-ext",
        default=None,
        help="Comma-separated blacklist of file extensions (e.g. 'gif,bmp').",
    )
    parser.add_argument(
        "--skip-live-photos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip Live Photo motion clips (e.g. *.heic.qt or *.mov paired with a still photo; enabled by default).",
    )
    parser.add_argument(
        "--follow-symlinks",
        action="store_true",
        help="Follow symbolic links (with cycle protection).",
    )
    parser.add_argument(
        "--remove-empty-dirs",
        action="store_true",
        help="Remove empty subdirectories from source folders after the run (protects source roots and destination).",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Simulate only — no files will be copied, moved, deleted, or written.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional path for the full JSON execution report.",
    )
    parser.add_argument(
        "--similar-report",
        type=Path,
        default=None,
        help="Optional path for the similar-images JSON report.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bars.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show detailed per-file output.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Reduce output to errors and a compact summary.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _print_summary(summary: RunSummary, config: SortConfig) -> None:
    if config.verbose or (config.dry_run and not config.quiet):
        limit = None if config.verbose else 25
        shown = 0
        for item in summary.items:
            if limit is not None and shown >= limit:
                remaining = len(summary.items) - shown
                print(f"  ... ({remaining} more entries; use -v to show all)")
                break
            if item.action == ActionType.SKIP_DUPLICATE:
                print(f"  [DUPLICATE] {item.media.source_path} == {item.duplicate_of}")
            elif item.action == ActionType.QUARANTINE_DUPLICATE:
                suffix = " [COLLISION]" if item.collision_renamed else ""
                print(f"  [DUP-QUARANTINE]{suffix} {item.media.source_path} -> {item.dest_path}")
            elif item.action == ActionType.DELETE_DUPLICATE:
                verb = "DUP-DELETE-PLAN" if config.dry_run else "DUP-DELETED"
                print(f"  [{verb}] {item.media.source_path} (ref: {item.duplicate_of})")
            elif item.action == ActionType.SKIP_SIMILAR:
                print(f"  [SIMILAR-SKIP G{item.similar_group_id}] {item.media.source_path}")
            elif item.action == ActionType.QUARANTINE_SIMILAR:
                suffix = " [COLLISION]" if item.collision_renamed else ""
                print(f"  [QUARANTINE G{item.similar_group_id}]{suffix} {item.media.source_path} -> {item.dest_path}")
            elif item.action == ActionType.QUARANTINE_MEME:
                suffix = " [COLLISION]" if item.collision_renamed else ""
                print(f"  [MEME-QUARANTINE]{suffix} {item.media.source_path} -> {item.dest_path}")
            elif item.action == ActionType.SKIP_MEME:
                print(f"  [MEME-SKIP] {item.media.source_path}")
            elif item.action == ActionType.ERROR:
                print(f"  [ERROR]     {item.media.source_path}: {item.error}")
            else:
                suffix = " [COLLISION]" if item.collision_renamed else ""
                verb = "PLAN" if config.dry_run else item.action.value.upper()
                print(f"  [{verb}]{suffix} {item.media.source_path} -> {item.dest_path}")
            shown += 1

    if config.verbose or (config.dry_run and not config.quiet):
        if summary.removed_empty_dirs:
            verb = "EMPTY-DIR-PLAN" if config.dry_run else "EMPTY-DIR-REMOVED"
            for rdir in summary.removed_empty_dirs[:25]:
                print(f"  [{verb}] {rdir}")
            if len(summary.removed_empty_dirs) > 25:
                print(f"  ... ({len(summary.removed_empty_dirs) - 25} more empty directories)")

    error_items = [i for i in summary.items if i.action == ActionType.ERROR]
    if error_items and not config.verbose:
        print("--- Errors ---")
        for err_item in error_items[:50]:
            print(f"  [ERROR]     {err_item.media.source_path}: {err_item.error}")
        if len(error_items) > 50:
            print(f"  ... ({len(error_items) - 50} more errors; use -v to show all)")

    header = "=== Summary (DRY-RUN) ===" if config.dry_run else "=== Summary ==="
    print(header)
    print(
        f"Scanned:            {summary.scanned_total} "
        f"(Images: {summary.images_found}, Videos: {summary.videos_found}, ignored: {summary.ignored_files})"
    )
    transfer_label = "Planned:" if config.dry_run else "Transferred:"
    print(f"{transfer_label:<20}{summary.transferred} (mode: {config.mode.value})")
    if config.duplicate_action != DuplicateAction.SKIP:
        print(
            f"Exact duplicates:   {summary.exact_duplicates} "
            f"(quarantined: {summary.duplicates_quarantined}, deleted: {summary.duplicates_deleted})"
        )
    else:
        print(f"Exact duplicates:   {summary.exact_duplicates}")
    print(f"Collisions resolved: {summary.collisions_resolved}")
    if config.detect_similar:
        print(
            f"Similar groups:     {summary.similar_groups} "
            f"(quarantined: {summary.similar_quarantined}, skipped: {summary.similar_skipped})"
        )
    if config.quarantine_memes:
        print(
            f"Memes/Non-photos:   {summary.memes_detected} "
            f"(quarantined: {summary.memes_quarantined}, skipped: {summary.memes_skipped})"
        )
    if config.split_people:
        print(
            f"Photos with people: {summary.people_detected} "
            f"(transferred: {summary.people_transferred})"
        )
    if config.remove_empty_dirs:
        print(f"Empty directories:  {summary.empty_dirs_removed}")
    print(f"Errors:             {summary.errors}")
    print(
        f"Backends:           Dedup={summary.dedup_backend_used} | "
        f"Metadata={summary.metadata_backend_used} | "
        f"Similarity={summary.similar_backend_used} | "
        f"Memes={summary.meme_backend_used} | "
        f"People={summary.people_backend_used}"
    )


def _configure_safe_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except Exception:
                pass


def main(argv: Sequence[str] | None = None) -> int:
    _configure_safe_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    all_sources: list[Path] = list(args.sources)
    try:
        for sf in args.sources_file:
            all_sources.extend(load_sources_from_file(sf))
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if not all_sources:
        parser.error("At least one source directory (positional or via --sources-file) is required.")

    if args.dest is None:
        if args.quarantine_only or args.split_people_only:
            args.dest = all_sources[0]
        else:
            parser.error("Argument -o/--dest is required (except with --quarantine-only or --split-people-only).")

    try:
        meme_cats = _parse_meme_categories(args.meme_categories)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    config = SortConfig(
        sources=all_sources,
        dest=args.dest,
        mode=TransferMode(args.mode),
        structure=args.structure,
        rename_pattern=args.rename_pattern,
        lowercase_ext=args.lowercase_ext,
        collision_style=CollisionStyle(args.collision_style),
        date_fallback=args.date_fallback,
        dedup_backend=args.dedup_backend,
        metadata_backend=args.metadata_backend,
        exiftool_path=args.exiftool_path,
        check_dest=not args.no_check_dest,
        duplicate_action=DuplicateAction(args.duplicate_action),
        detect_similar=args.detect_similar,
        similar_backend=args.similar_backend,
        czkawka_path=args.czkawka_path,
        hash_algo=args.hash_algo,
        similarity_threshold=args.similarity_threshold,
        similar_action=SimilarAction(args.similar_action),
        quarantine_memes=(args.quarantine_memes or args.quarantine_only),
        quarantine_only=args.quarantine_only,
        meme_backend=args.meme_backend,
        meme_threshold=args.meme_threshold,
        meme_categories=meme_cats,
        meme_action=SimilarAction(args.meme_action),
        clip_model=args.clip_model,
        quarantine_report_path=args.quarantine_report,
        split_people=(args.split_people or args.split_people_only),
        split_people_only=args.split_people_only,
        people_backend=args.people_backend,
        people_threshold=args.people_threshold,
        people_dir=args.people_dir,
        include_animals=args.include_animals,
        people_report_path=args.people_report,
        include_ext=_parse_ext_list(args.include_ext),
        exclude_ext=_parse_ext_list(args.exclude_ext),
        skip_live_photos=args.skip_live_photos,
        follow_symlinks=args.follow_symlinks,
        remove_empty_dirs=args.remove_empty_dirs,
        dry_run=args.dry_run,
        report_path=args.report,
        similar_report_path=args.similar_report,
        no_progress=args.no_progress,
        verbose=args.verbose,
        quiet=args.quiet,
    )

    try:
        summary = run_pipeline(config)
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nAborted by user.", file=sys.stderr)
        return 130

    _print_summary(summary, config)
    return 1 if summary.errors > 0 else 0
