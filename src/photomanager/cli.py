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
    """Liest Quellordner-Pfade zeilenweise aus einer Textdatei (UTF-8, inkl. BOM)."""
    if not file_path.exists():
        raise ValueError(f"Quell-Datei existiert nicht: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Quell-Datei ist kein gültiger Dateipfad: {file_path}")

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
        raise argparse.ArgumentTypeError("Muss eine ganze Zahl zwischen 0 und 64 sein.") from exc
    if num < 0 or num > 64:
        raise argparse.ArgumentTypeError("Muss zwischen 0 und 64 liegen.")
    return num


def _validate_probability(value: str) -> float:
    try:
        num = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Muss eine Zahl zwischen 0.0 und 1.0 sein.") from exc
    if num < 0.0 or num > 1.0:
        raise argparse.ArgumentTypeError("Muss zwischen 0.0 und 1.0 liegen.")
    return num


def _parse_meme_categories(raw: str | None) -> set[str]:
    if not raw:
        return set(DEFAULT_MEME_CATEGORIES)
    cats = {item.strip().lower() for item in raw.split(",") if item.strip()}
    invalid = cats - VALID_MEME_CATEGORIES
    if invalid:
        raise ValueError(
            f"Unbekannte --meme-categories: {sorted(invalid)}. "
            f"Erlaubt: {sorted(VALID_MEME_CATEGORIES)}"
        )
    return cats or set(DEFAULT_MEME_CATEGORIES)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photomanager",
        description=(
            "Liest mehrere Ordner rekursiv ein, entfernt exakte Duplikate, erkennt optional "
            "ähnliche Bilder und sortiert alle Bilder und Videos mit striktem Kollisionsschutz "
            "in eine neue Ordnerstruktur."
        ),
    )
    parser.add_argument(
        "sources",
        nargs="*",
        type=Path,
        default=[],
        help="Ein oder mehrere Quellordner (werden rekursiv durchsucht).",
    )
    parser.add_argument(
        "-i",
        "--sources-file",
        action="append",
        type=Path,
        default=[],
        help=(
            "Textdatei mit Quellordnern (ein Pfad pro Zeile; # Kommentare, "
            "Leerzeilen und Anführungszeichen erlaubt; mehrfach angebbar)."
        ),
    )
    parser.add_argument(
        "-o",
        "--dest",
        required=False,
        default=None,
        type=Path,
        help=(
            "Zielordner für die sortierte Ordnerstruktur "
            "(bei --quarantine-only optional, sonst gleich dem Quellordner)."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in TransferMode],
        default=TransferMode.COPY.value,
        help="Transfermodus: copy (Standard), move oder hardlink.",
    )
    parser.add_argument(
        "--structure",
        default="type/YYYY/MM",
        help=(
            "Zielstruktur-Preset (Standard: type/YYYY/MM -> images/YYYY/MM und videos/YYYY/MM; "
            "weitere: YYYY/MM, YYYY/MM/DD, YYYY/MM/type, type/YYYY/MM/DD) oder "
            "eigenes Template mit {year}, {month}, {day}, {type}, {camera}, {ext}."
        ),
    )
    parser.add_argument(
        "--rename-pattern",
        default=None,
        help="Optionales Umbenennungsmuster (ohne Endung), z.B. '{date}_{time}_{stem}'.",
    )
    parser.add_argument(
        "--lowercase-ext",
        action="store_true",
        help="Dateiendungen im Ziel auf Kleinbuchstaben normalisieren.",
    )
    parser.add_argument(
        "--collision-style",
        choices=[c.value for c in CollisionStyle],
        default=CollisionStyle.COUNTER.value,
        help="Kollisionssuffix: counter (_1, _2, ...) oder hash (_<sha8>).",
    )
    parser.add_argument(
        "--date-fallback",
        choices=["mtime", "unknown"],
        default="mtime",
        help="Fallback ohne EXIF/Video-/Dateinamen-Datum: mtime (Standard) oder unknown.",
    )
    parser.add_argument(
        "--dedup-backend",
        choices=["auto", "czkawka", "builtin"],
        default="auto",
        help="Duplikat-Backend: auto (Standard), czkawka (Rust/BLAKE3) oder builtin (SHA-256).",
    )
    parser.add_argument(
        "--metadata-backend",
        choices=["auto", "hybrid", "exiftool", "builtin"],
        default="auto",
        help=(
            "Metadaten-Backend: auto (Standard: hybrid bei installiertem ExifTool), "
            "hybrid (Pillow + ExifTool-Batch), exiftool oder builtin (Pillow + ffprobe)."
        ),
    )
    parser.add_argument(
        "--exiftool-path",
        default=None,
        help="Optionaler Pfad zur exiftool-Binärdatei.",
    )
    parser.add_argument(
        "--no-check-dest",
        action="store_true",
        help="Vorhandene Dateien im Zielordner nicht vorab auf Duplikate prüfen.",
    )
    parser.add_argument(
        "--duplicate-action",
        choices=[a.value for a in DuplicateAction],
        default=DuplicateAction.SKIP.value,
        help=(
            "Aktion für exakte Duplikate: skip (Standard, bleiben in Quelle), "
            "quarantine (in <dest>/_duplicates/) oder delete (sicheres Löschen nach Referenzprüfung)."
        ),
    )
    parser.add_argument(
        "--detect-similar",
        action="store_true",
        help="Optionale Erkennung ähnlicher Bilder aktivieren.",
    )
    parser.add_argument(
        "--similar-backend",
        choices=["auto", "czkawka", "builtin"],
        default="auto",
        help="Ähnlichkeits-Backend: auto (Standard), czkawka oder builtin (pHash/dHash).",
    )
    parser.add_argument(
        "--czkawka-path",
        default=None,
        help="Optionaler Pfad zur czkawka_cli-Binärdatei.",
    )
    parser.add_argument(
        "--hash-algo",
        choices=["phash", "dhash"],
        default="phash",
        help="Perceptual-Hash-Algorithmus für integrierte Erkennung (Standard: phash).",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=_validate_threshold,
        default=8,
        help="Maximale Hamming-Distanz für Ähnlichkeit (0-64, Standard: 8).",
    )
    parser.add_argument(
        "--similar-action",
        choices=[a.value for a in SimilarAction],
        default=SimilarAction.REPORT.value,
        help="Aktion für ähnliche Nicht-Keeper-Bilder: report (Standard), quarantine oder skip.",
    )
    parser.add_argument(
        "--quarantine-memes",
        action="store_true",
        help="Hybride Erkennung von Memes, Screenshots und Stickern aktivieren.",
    )
    parser.add_argument(
        "--quarantine-only",
        action="store_true",
        help=(
            "Bereits sortierten Ordner nachträglich nach Memes/Screenshots/Stickern durchsuchen "
            "(impliziert --quarantine-memes; echte Fotos bleiben unverändert)."
        ),
    )
    parser.add_argument(
        "--meme-backend",
        choices=["auto", "clip", "heuristic"],
        default="auto",
        help="Meme-Backend: auto (Standard: CLIP falls installiert), clip oder heuristic.",
    )
    parser.add_argument(
        "--meme-threshold",
        type=_validate_probability,
        default=0.65,
        help="Wahrscheinlichkeitsschwelle für Meme-Quarantäne (0.0-1.0, Standard: 0.65).",
    )
    parser.add_argument(
        "--meme-categories",
        default="memes,screenshots,stickers",
        help="Kommagetrennte Kategorien: memes,screenshots,stickers,documents (Standard ohne documents).",
    )
    parser.add_argument(
        "--meme-action",
        choices=[a.value for a in SimilarAction],
        default=SimilarAction.QUARANTINE.value,
        help="Aktion für erkannte Memes/Screenshots/Sticker: quarantine (Standard), report oder skip.",
    )
    parser.add_argument(
        "--clip-model",
        default=None,
        help="Optionales OpenCLIP-Modell (z.B. 'MobileCLIP-S1:datacompdr' oder 'ViT-B-32:laion2b_s34b_b79k').",
    )
    parser.add_argument(
        "--quarantine-report",
        type=Path,
        default=None,
        help="Optionaler Pfad für den JSON-Bericht der Meme-Quarantäne.",
    )
    parser.add_argument(
        "--include-ext",
        default=None,
        help="Kommagetrennte Whitelist von Dateiendungen (z.B. 'jpg,png,mp4').",
    )
    parser.add_argument(
        "--exclude-ext",
        default=None,
        help="Kommagetrennte Blacklist von Dateiendungen (z.B. 'gif,bmp').",
    )
    parser.add_argument(
        "--follow-symlinks",
        action="store_true",
        help="Symbolischen Verknüpfungen folgen (mit Zyklen-Schutz).",
    )
    parser.add_argument(
        "--remove-empty-dirs",
        action="store_true",
        help="Leere Unterverzeichnisse in den Quellordnern nach dem Lauf entfernen (schützt Quell-Wurzelordner und Zielordner).",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Nur simulieren – es werden keine Dateien kopiert, verschoben oder geschrieben.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optionaler Pfad für vollständigen JSON-Ausführungsbericht.",
    )
    parser.add_argument(
        "--similar-report",
        type=Path,
        default=None,
        help="Optionaler Pfad für den JSON-Bericht ähnlicher Bilder.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Fortschrittsbalken deaktivieren.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Ausführliche Einzelausgabe für alle Dateien.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Ausgabe auf Fehler und kompakte Zusammenfassung reduzieren.",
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
                print(f"  ... ({remaining} weitere Einträge; nutze -v für alle)")
                break
            if item.action == ActionType.SKIP_DUPLICATE:
                print(f"  [DUPLIKAT]  {item.media.source_path} == {item.duplicate_of}")
            elif item.action == ActionType.QUARANTINE_DUPLICATE:
                suffix = " [KOLLISION]" if item.collision_renamed else ""
                print(f"  [DUP-QUARANTÄNE]{suffix} {item.media.source_path} -> {item.dest_path}")
            elif item.action == ActionType.DELETE_DUPLICATE:
                verb = "DUP-DELETE-PLAN" if config.dry_run else "DUP-GELÖSCHT"
                print(f"  [{verb}] {item.media.source_path} (Referenz: {item.duplicate_of})")
            elif item.action == ActionType.SKIP_SIMILAR:
                print(f"  [ÄHNLICH-SKIP G{item.similar_group_id}] {item.media.source_path}")
            elif item.action == ActionType.QUARANTINE_SIMILAR:
                suffix = " [KOLLISION]" if item.collision_renamed else ""
                print(f"  [QUARANTÄNE G{item.similar_group_id}]{suffix} {item.media.source_path} -> {item.dest_path}")
            elif item.action == ActionType.QUARANTINE_MEME:
                suffix = " [KOLLISION]" if item.collision_renamed else ""
                print(f"  [MEME-QUARANTÄNE]{suffix} {item.media.source_path} -> {item.dest_path}")
            elif item.action == ActionType.SKIP_MEME:
                print(f"  [MEME-SKIP] {item.media.source_path}")
            elif item.action == ActionType.ERROR:
                print(f"  [FEHLER]    {item.media.source_path}: {item.error}")
            else:
                suffix = " [KOLLISION]" if item.collision_renamed else ""
                verb = "PLAN" if config.dry_run else item.action.value.upper()
                print(f"  [{verb}]{suffix} {item.media.source_path} -> {item.dest_path}")
            shown += 1

    if config.verbose or (config.dry_run and not config.quiet):
        if summary.removed_empty_dirs:
            verb = "LEER-ORDNER-PLAN" if config.dry_run else "LEER-ORDNER-GELÖSCHT"
            for rdir in summary.removed_empty_dirs[:25]:
                print(f"  [{verb}] {rdir}")
            if len(summary.removed_empty_dirs) > 25:
                print(f"  ... ({len(summary.removed_empty_dirs) - 25} weitere leere Ordner)")

    error_items = [i for i in summary.items if i.action == ActionType.ERROR]
    if error_items and not config.verbose:
        print("--- Fehler ---")
        for err_item in error_items[:50]:
            print(f"  [FEHLER]    {err_item.media.source_path}: {err_item.error}")
        if len(error_items) > 50:
            print(f"  ... ({len(error_items) - 50} weitere Fehler; nutze -v für alle)")

    header = "=== Zusammenfassung (DRY-RUN) ===" if config.dry_run else "=== Zusammenfassung ==="
    print(header)
    print(
        f"Gescannt:           {summary.scanned_total} "
        f"(Bilder: {summary.images_found}, Videos: {summary.videos_found}, ignoriert: {summary.ignored_files})"
    )
    transfer_label = "Geplant" if config.dry_run else "Übertragen"
    print(f"{transfer_label}:         {summary.transferred} (Modus: {config.mode.value})")
    if config.duplicate_action != DuplicateAction.SKIP:
        print(
            f"Exakte Duplikate:   {summary.exact_duplicates} "
            f"(Quarantäne: {summary.duplicates_quarantined}, gelöscht: {summary.duplicates_deleted})"
        )
    else:
        print(f"Exakte Duplikate:   {summary.exact_duplicates}")
    print(f"Kollisionen gelöst: {summary.collisions_resolved}")
    if config.detect_similar:
        print(
            f"Ähnliche Gruppen:   {summary.similar_groups} "
            f"(Quarantäne: {summary.similar_quarantined}, übersprungen: {summary.similar_skipped})"
        )
    if config.quarantine_memes:
        print(
            f"Memes/Nicht-Fotos:  {summary.memes_detected} "
            f"(Quarantäne: {summary.memes_quarantined}, übersprungen: {summary.memes_skipped})"
        )
    if config.remove_empty_dirs:
        print(f"Leere Ordner:       {summary.empty_dirs_removed}")
    print(f"Fehler:             {summary.errors}")
    print(
        f"Backends:           Dedup={summary.dedup_backend_used} | "
        f"Metadaten={summary.metadata_backend_used} | "
        f"Ähnlichkeit={summary.similar_backend_used} | "
        f"Memes={summary.meme_backend_used}"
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
        print(f"Fehler: {exc}", file=sys.stderr)
        return 2

    if not all_sources:
        parser.error("Mindestens ein Quellordner (als Argument oder via --sources-file) ist erforderlich.")

    if args.dest is None:
        if args.quarantine_only:
            args.dest = all_sources[0]
        else:
            parser.error("Das Argument -o/--dest ist erforderlich (außer bei --quarantine-only).")

    try:
        meme_cats = _parse_meme_categories(args.meme_categories)
    except ValueError as exc:
        print(f"Fehler: {exc}", file=sys.stderr)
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
        include_ext=_parse_ext_list(args.include_ext),
        exclude_ext=_parse_ext_list(args.exclude_ext),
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
        print(f"Fehler: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nAbbruch durch Benutzer.", file=sys.stderr)
        return 130

    _print_summary(summary, config)
    return 1 if summary.errors > 0 else 0
