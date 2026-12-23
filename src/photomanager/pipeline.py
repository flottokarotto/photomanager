"""Orchestrierung der gesamten photomanager-Pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path

from photomanager.hashing import deduplicate_exact
from photomanager.memes import detect_non_photos
from photomanager.metadata import extract_metadata_batch
from photomanager.models import (
    ActionType,
    CollisionStyle,
    DuplicateAction,
    MediaType,
    MemeResult,
    PlanItem,
    RunSummary,
    SimilarAction,
    SortConfig,
    TransferMode,
)
from photomanager.organizer import (
    CollisionRegistry,
    build_filename,
    remove_empty_directories,
    render_target_dir,
    transfer_file,
)
from photomanager.scanner import scan_sources
from photomanager.similarity import detect_similar_images


def _make_progress(total: int, desc: str, enabled: bool):
    if not enabled or total <= 0:
        return None
    try:
        from tqdm import tqdm  # type: ignore[import-not-found]

        return tqdm(total=total, desc=desc, unit="Datei", leave=False)
    except ImportError:
        return None


def _close_progress(bar) -> None:
    if bar is not None:
        bar.close()


def _mode_to_action(mode: TransferMode) -> ActionType:
    if mode == TransferMode.MOVE:
        return ActionType.MOVE
    if mode == TransferMode.HARDLINK:
        return ActionType.HARDLINK
    return ActionType.COPY


def _norm_key(path: Path) -> str:
    return os.path.normcase(os.path.realpath(path))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _collect_planned_removed_files(summary: RunSummary, mode: TransferMode) -> set[str]:
    """Liefert normalisierte Quellpfade, die beim Dry-Run entfernt/verschoben würden."""
    removed: set[str] = set()
    for item in summary.items:
        if item.action in (ActionType.MOVE, ActionType.DELETE_DUPLICATE):
            removed.add(_norm_key(item.media.source_path))
        elif mode == TransferMode.MOVE and item.action in (
            ActionType.QUARANTINE_SIMILAR,
            ActionType.QUARANTINE_MEME,
            ActionType.QUARANTINE_DUPLICATE,
        ):
            removed.add(_norm_key(item.media.source_path))
    return removed


def _run_quarantine_only(config: SortConfig, summary: RunSummary, show_progress: bool) -> RunSummary:
    """Räumt Memes/Screenshots/Sticker nachträglich in einem bereits sortierten Ordner auf."""
    scanned, ignored_count = scan_sources(
        sources=config.sources,
        dest=config.dest,
        include_ext=config.include_ext,
        exclude_ext=config.exclude_ext,
        follow_symlinks=config.follow_symlinks,
        exclude_dest=False,
        exclude_dir_names={"_quarantine", "_similar"},
    )
    summary.scanned_total = len(scanned)
    summary.ignored_files = ignored_count
    summary.images_found = sum(1 for m in scanned if m.media_type == MediaType.IMAGE)
    summary.videos_found = sum(1 for m in scanned if m.media_type == MediaType.VIDEO)

    images = [m for m in scanned if m.media_type == MediaType.IMAGE]
    if not images:
        return summary

    # Metadaten für Kamera-EXIF-Fast-Pass
    pbar = _make_progress(len(images), "Metadaten", show_progress)
    try:
        meta_used = extract_metadata_batch(
            files=images,
            backend=config.metadata_backend,
            exiftool_path=config.exiftool_path,
            date_fallback=config.date_fallback,
            progress=(lambda n, _d: pbar.update(n)) if pbar else None,
        )
    finally:
        _close_progress(pbar)
    summary.metadata_backend_used = meta_used

    pbar = _make_progress(len(images), "Meme-Prüfung", show_progress)
    try:
        flagged, meme_used = detect_non_photos(
            files=images,
            backend=config.meme_backend,
            threshold=config.meme_threshold,
            categories=config.meme_categories,
            clip_model=config.clip_model,
            progress=(lambda n, _d: pbar.update(n)) if pbar else None,
        )
    finally:
        _close_progress(pbar)
    summary.meme_backend_used = meme_used
    summary.memes_detected = len(flagged)

    registry = CollisionRegistry()
    planned_transfers: list[tuple[PlanItem, MemeResult]] = []

    for media in images:
        res = flagged.get(_norm_key(media.source_path))
        if res is None:
            continue
        summary.meme_results.append(res)

        if config.meme_action == SimilarAction.REPORT:
            continue

        if config.meme_action == SimilarAction.SKIP:
            summary.items.append(
                PlanItem(media=media, action=ActionType.SKIP_MEME)
            )
            summary.memes_skipped += 1
            continue

        try:
            filename = build_filename(
                media,
                rename_pattern=None,
                lowercase_ext=config.lowercase_ext,
            )
            desired_path = config.dest / "_quarantine" / res.category / filename
            final_path, was_renamed, dup_of = registry.resolve_target(
                media=media,
                desired_path=desired_path,
                style=config.collision_style,
            )
        except Exception as exc:
            summary.items.append(
                PlanItem(
                    media=media,
                    action=ActionType.ERROR,
                    error=f"Fehler bei Quarantäne-Zielpfad: {exc}",
                )
            )
            summary.errors += 1
            continue

        if dup_of is not None or final_path is None:
            summary.items.append(
                PlanItem(
                    media=media,
                    action=ActionType.SKIP_DUPLICATE,
                    duplicate_of=dup_of,
                )
            )
            summary.exact_duplicates += 1
            continue

        item = PlanItem(
            media=media,
            action=ActionType.QUARANTINE_MEME,
            dest_path=final_path,
            collision_renamed=was_renamed,
        )
        planned_transfers.append((item, res))
        summary.items.append(item)

    if config.dry_run:
        for item, res in planned_transfers:
            res.dest_path = item.dest_path
            if item.collision_renamed:
                summary.collisions_resolved += 1
            summary.memes_quarantined += 1
            summary.transferred += 1
    else:
        pbar = _make_progress(len(planned_transfers), "Quarantäne", show_progress)
        try:
            for item, res in planned_transfers:
                assert item.dest_path is not None
                try:
                    final_path, was_renamed, dup_of = transfer_file(
                        src=item.media.source_path,
                        dest=item.dest_path,
                        mode=config.mode,
                        registry=registry,
                        media=item.media,
                        style=config.collision_style,
                    )
                    if dup_of is not None or final_path is None:
                        item.action = ActionType.SKIP_DUPLICATE
                        item.dest_path = None
                        item.duplicate_of = dup_of
                        summary.exact_duplicates += 1
                    else:
                        item.dest_path = final_path
                        res.dest_path = final_path
                        item.collision_renamed = item.collision_renamed or was_renamed
                        if item.collision_renamed:
                            summary.collisions_resolved += 1
                        summary.memes_quarantined += 1
                        summary.transferred += 1
                except Exception as exc:
                    item.action = ActionType.ERROR
                    item.error = f"Transferfehler: {exc}"
                    summary.errors += 1
                finally:
                    if pbar:
                        pbar.update(1)
        finally:
            _close_progress(pbar)

        if config.quarantine_report_path or summary.meme_results:
            q_path = config.quarantine_report_path or (config.dest / "quarantine_report.json")
            _write_json(
                q_path,
                {
                    "backend": summary.meme_backend_used,
                    "action": config.meme_action.value,
                    "threshold": config.meme_threshold,
                    "categories": sorted(config.meme_categories),
                    "detected_count": summary.memes_detected,
                    "results": [r.to_dict() for r in summary.meme_results],
                },
            )

    if config.remove_empty_dirs:
        planned_removed = (
            _collect_planned_removed_files(summary, config.mode) if config.dry_run else None
        )
        removed_dirs = remove_empty_directories(
            roots=config.sources,
            dest=config.dest,
            exclude_dest=False,
            excluded_dir_names={"_quarantine", "_similar", "_duplicates"},
            dry_run=config.dry_run,
            planned_removed_files=planned_removed,
        )
        summary.removed_empty_dirs = removed_dirs
        summary.empty_dirs_removed = len(removed_dirs)

    if config.report_path is not None:
        _write_json(config.report_path, summary.to_dict())

    return summary


def run_pipeline(config: SortConfig) -> RunSummary:
    """Führt Scan, Deduplizierung, Metadaten, optionale Meme-/Ähnlichkeitsprüfung und Sortierung aus."""
    show_progress = not config.no_progress and not config.quiet
    summary = RunSummary(dry_run=config.dry_run)

    if config.quarantine_only:
        return _run_quarantine_only(config, summary, show_progress)

    # 1. Rekursiver Scan aller Quellordner
    scanned, ignored_count = scan_sources(
        sources=config.sources,
        dest=config.dest,
        include_ext=config.include_ext,
        exclude_ext=config.exclude_ext,
        follow_symlinks=config.follow_symlinks,
    )
    summary.scanned_total = len(scanned)
    summary.ignored_files = ignored_count
    summary.images_found = sum(1 for m in scanned if m.media_type == MediaType.IMAGE)
    summary.videos_found = sum(1 for m in scanned if m.media_type == MediaType.VIDEO)

    if not scanned:
        if config.remove_empty_dirs:
            removed_dirs = remove_empty_directories(
                roots=config.sources,
                dest=config.dest,
                exclude_dest=True,
                dry_run=config.dry_run,
            )
            summary.removed_empty_dirs = removed_dirs
            summary.empty_dirs_removed = len(removed_dirs)
        if config.report_path is not None:
            _write_json(config.report_path, summary.to_dict())
        return summary

    # 2. Exakte Duplikaterkennung (Czkawka dup oder multithreaded SHA-256)
    pbar = _make_progress(len(scanned), "Dedupliziere", show_progress)
    try:
        unique_files, dup_items, dedup_used = deduplicate_exact(
            files=scanned,
            dest_index=None,
            compute_all_hashes=(config.collision_style == CollisionStyle.HASH),
            backend=config.dedup_backend,
            czkawka_path=config.czkawka_path,
            sources=config.sources,
            dest=config.dest,
            check_dest=config.check_dest,
            progress=(lambda n, _d: pbar.update(n)) if pbar else None,
        )
    finally:
        _close_progress(pbar)
    summary.dedup_backend_used = dedup_used

    summary.items.extend(dup_items)
    for item in dup_items:
        if item.action == ActionType.SKIP_DUPLICATE:
            summary.exact_duplicates += 1
        elif item.action == ActionType.ERROR:
            summary.errors += 1

    # 3. Metadaten- und Datums-Extraktion (hybrid: Pillow + ExifTool-Batch)
    pbar = _make_progress(len(unique_files), "Metadaten", show_progress)
    try:
        meta_used = extract_metadata_batch(
            files=unique_files,
            backend=config.metadata_backend,
            exiftool_path=config.exiftool_path,
            date_fallback=config.date_fallback,
            progress=(lambda n, _d: pbar.update(n)) if pbar else None,
        )
    finally:
        _close_progress(pbar)
    summary.metadata_backend_used = meta_used

    # 3b. Optionale hybride Meme-/Screenshot-/Sticker-Erkennung (vor Ähnlichkeitserkennung)
    meme_flagged: dict[str, MemeResult] = {}
    if config.quarantine_memes:
        img_count = sum(1 for m in unique_files if m.media_type == MediaType.IMAGE)
        pbar = _make_progress(img_count, "Meme-Prüfung", show_progress)
        try:
            meme_flagged, meme_used = detect_non_photos(
                files=unique_files,
                backend=config.meme_backend,
                threshold=config.meme_threshold,
                categories=config.meme_categories,
                clip_model=config.clip_model,
                progress=(lambda n, _d: pbar.update(n)) if pbar else None,
            )
        finally:
            _close_progress(pbar)
        summary.meme_backend_used = meme_used
        summary.memes_detected = len(meme_flagged)
        summary.meme_results = list(meme_flagged.values())

    # 4. Optionale Ähnlichkeitserkennung für Bilder (Czkawka image oder paralleles pHash/dHash)
    non_keeper_map: dict[str, int] = {}
    if config.detect_similar:
        sim_candidates = [
            m
            for m in unique_files
            if not (
                config.quarantine_memes
                and config.meme_action != SimilarAction.REPORT
                and _norm_key(m.source_path) in meme_flagged
            )
        ]
        img_count = sum(1 for m in sim_candidates if m.media_type == MediaType.IMAGE)
        pbar = _make_progress(img_count, "Ähnlichkeit", show_progress)
        try:
            groups, sim_used = detect_similar_images(
                files=sim_candidates,
                backend=config.similar_backend,
                czkawka_path=config.czkawka_path,
                hash_algo=config.hash_algo,
                threshold=config.similarity_threshold,
                sources=config.sources,
                progress=(lambda n, _d: pbar.update(n)) if pbar else None,
            )
        finally:
            _close_progress(pbar)
        summary.similar_backend_used = sim_used

        summary.similar_group_list = groups
        summary.similar_groups = len(groups)
        for group in groups:
            for member in group.members:
                if not member.get("is_keeper"):
                    non_keeper_map[_norm_key(Path(member["path"]))] = group.group_id

    # 6. Zielpfade planen (inkl. case-insensitivem Kollisionsschutz)
    registry = CollisionRegistry()
    planned_transfers: list[PlanItem] = []

    for media in unique_files:
        mkey = _norm_key(media.source_path)
        meme_res = meme_flagged.get(mkey)
        group_id = non_keeper_map.get(mkey)

        if meme_res is not None and config.meme_action == SimilarAction.SKIP:
            summary.items.append(
                PlanItem(media=media, action=ActionType.SKIP_MEME)
            )
            summary.memes_skipped += 1
            continue

        if group_id is not None and config.similar_action == SimilarAction.SKIP:
            summary.items.append(
                PlanItem(
                    media=media,
                    action=ActionType.SKIP_SIMILAR,
                    similar_group_id=group_id,
                )
            )
            summary.similar_skipped += 1
            continue

        try:
            filename = build_filename(
                media,
                rename_pattern=config.rename_pattern,
                lowercase_ext=config.lowercase_ext,
            )
            if meme_res is not None and config.meme_action == SimilarAction.QUARANTINE:
                target_dir = config.dest / "_quarantine" / meme_res.category
                action = ActionType.QUARANTINE_MEME
            elif group_id is not None and config.similar_action == SimilarAction.QUARANTINE:
                target_dir = config.dest / "_similar" / f"group_{group_id:04d}"
                action = ActionType.QUARANTINE_SIMILAR
            else:
                target_dir = render_target_dir(config.dest, media, config.structure)
                action = _mode_to_action(config.mode)

            desired_path = target_dir / filename
            final_path, was_renamed, dup_of = registry.resolve_target(
                media=media,
                desired_path=desired_path,
                style=config.collision_style,
            )
        except Exception as exc:
            summary.items.append(
                PlanItem(
                    media=media,
                    action=ActionType.ERROR,
                    similar_group_id=group_id,
                    error=f"Fehler bei Zielpfad-Berechnung: {exc}",
                )
            )
            summary.errors += 1
            continue

        if dup_of is not None or final_path is None:
            summary.items.append(
                PlanItem(
                    media=media,
                    action=ActionType.SKIP_DUPLICATE,
                    duplicate_of=dup_of,
                    similar_group_id=group_id,
                )
            )
            summary.exact_duplicates += 1
            continue

        item = PlanItem(
            media=media,
            action=action,
            dest_path=final_path,
            collision_renamed=was_renamed,
            similar_group_id=group_id,
        )
        planned_transfers.append(item)
        summary.items.append(item)

    # 7. Atomaren Transfer ausführen (außer bei Dry-Run)
    transferred_dest_map: dict[str, Path] = {}
    planned_key_set: set[str] = {_norm_key(i.media.source_path) for i in planned_transfers}
    failed_transfer_keys: set[str] = set()

    if config.dry_run:
        for item in planned_transfers:
            assert item.dest_path is not None
            transferred_dest_map[_norm_key(item.media.source_path)] = item.dest_path
            if item.collision_renamed:
                summary.collisions_resolved += 1
            if item.action == ActionType.QUARANTINE_SIMILAR:
                summary.similar_quarantined += 1
            elif item.action == ActionType.QUARANTINE_MEME:
                summary.memes_quarantined += 1
                mr = meme_flagged.get(_norm_key(item.media.source_path))
                if mr is not None:
                    mr.dest_path = item.dest_path
            summary.transferred += 1
    else:
        pbar = _make_progress(len(planned_transfers), "Sortiere", show_progress)
        try:
            for item in planned_transfers:
                assert item.dest_path is not None
                src_key = _norm_key(item.media.source_path)
                try:
                    final_path, was_renamed, dup_of = transfer_file(
                        src=item.media.source_path,
                        dest=item.dest_path,
                        mode=config.mode,
                        registry=registry,
                        media=item.media,
                        style=config.collision_style,
                    )
                    if dup_of is not None or final_path is None:
                        item.action = ActionType.SKIP_DUPLICATE
                        item.dest_path = None
                        item.duplicate_of = dup_of
                        item.collision_renamed = False
                        summary.exact_duplicates += 1
                        if dup_of is not None:
                            transferred_dest_map[src_key] = dup_of
                    else:
                        item.dest_path = final_path
                        item.collision_renamed = item.collision_renamed or was_renamed
                        transferred_dest_map[src_key] = final_path
                        if item.collision_renamed:
                            summary.collisions_resolved += 1
                        if item.action == ActionType.QUARANTINE_SIMILAR:
                            summary.similar_quarantined += 1
                        elif item.action == ActionType.QUARANTINE_MEME:
                            summary.memes_quarantined += 1
                            mr = meme_flagged.get(src_key)
                            if mr is not None:
                                mr.dest_path = final_path
                        summary.transferred += 1
                except Exception as exc:
                    item.action = ActionType.ERROR
                    item.error = f"Transferfehler: {exc}"
                    failed_transfer_keys.add(src_key)
                    summary.errors += 1
                finally:
                    if pbar:
                        pbar.update(1)
        finally:
            _close_progress(pbar)

    # 7b. Nachbearbeitung exakter Duplikate (erst NACH erfolgreichem Keeper-Transfer!)
    if config.duplicate_action != DuplicateAction.SKIP:
        dup_candidates = [i for i in summary.items if i.action == ActionType.SKIP_DUPLICATE]
        if config.duplicate_action == DuplicateAction.QUARANTINE:
            pbar = _make_progress(len(dup_candidates), "Duplikate", show_progress)
            try:
                for item in dup_candidates:
                    try:
                        filename = build_filename(
                            item.media,
                            rename_pattern=None,
                            lowercase_ext=config.lowercase_ext,
                        )
                        desired = config.dest / "_duplicates" / filename
                        final_path, was_renamed, _dup_of = registry.resolve_target(
                            media=item.media,
                            desired_path=desired,
                            style=config.collision_style,
                            allow_duplicate_skip=False,
                        )
                        assert final_path is not None
                        if config.dry_run:
                            item.action = ActionType.QUARANTINE_DUPLICATE
                            item.dest_path = final_path
                            item.collision_renamed = was_renamed
                            if was_renamed:
                                summary.collisions_resolved += 1
                            summary.duplicates_quarantined += 1
                            summary.transferred += 1
                        else:
                            actual_path, tx_renamed, _ = transfer_file(
                                src=item.media.source_path,
                                dest=final_path,
                                mode=config.mode,
                                registry=registry,
                                media=item.media,
                                style=config.collision_style,
                                allow_duplicate_skip=False,
                            )
                            assert actual_path is not None
                            item.action = ActionType.QUARANTINE_DUPLICATE
                            item.dest_path = actual_path
                            item.collision_renamed = was_renamed or tx_renamed
                            if item.collision_renamed:
                                summary.collisions_resolved += 1
                            summary.duplicates_quarantined += 1
                            summary.transferred += 1
                    except Exception as exc:
                        item.action = ActionType.ERROR
                        item.error = f"Fehler bei Duplikat-Quarantäne: {exc}"
                        summary.errors += 1
                    finally:
                        if pbar:
                            pbar.update(1)
            finally:
                _close_progress(pbar)
        elif config.duplicate_action == DuplicateAction.DELETE:
            for item in dup_candidates:
                orig_ref = item.duplicate_of
                orig_ref_key = _norm_key(orig_ref) if orig_ref is not None else None
                if orig_ref_key and orig_ref_key in failed_transfer_keys:
                    item.action = ActionType.ERROR
                    item.error = (
                        f"Duplikat nicht gelöscht: Transfer des Originals fehlgeschlagen ({orig_ref})."
                    )
                    summary.errors += 1
                    continue

                ref = transferred_dest_map.get(orig_ref_key) if orig_ref_key else None
                if ref is None:
                    ref = orig_ref

                if ref is None or _norm_key(ref) == _norm_key(item.media.source_path):
                    item.action = ActionType.ERROR
                    item.error = "Duplikat nicht gelöscht: keine gültige Referenzdatei vorhanden."
                    summary.errors += 1
                    continue

                if config.dry_run:
                    check_target = orig_ref if (orig_ref_key in planned_key_set) else ref
                    try:
                        valid = (
                            check_target is not None
                            and check_target.exists()
                            and check_target.is_file()
                            and check_target.stat().st_size == item.media.size
                        )
                    except OSError:
                        valid = False
                    if not valid:
                        item.action = ActionType.ERROR
                        item.error = (
                            f"Duplikat würde nicht gelöscht: Referenzprüfung fehlgeschlagen ({check_target})."
                        )
                        summary.errors += 1
                        continue
                    item.action = ActionType.DELETE_DUPLICATE
                    item.duplicate_of = ref
                    summary.duplicates_deleted += 1
                else:
                    try:
                        ref_ok = (
                            ref.exists()
                            and ref.is_file()
                            and ref.stat().st_size == item.media.size
                        )
                    except OSError:
                        ref_ok = False
                    if not ref_ok:
                        item.action = ActionType.ERROR
                        item.error = (
                            f"Duplikat nicht gelöscht: Referenzdatei fehlt oder Größe weicht ab ({ref})."
                        )
                        summary.errors += 1
                        continue
                    try:
                        item.media.source_path.unlink()
                        item.action = ActionType.DELETE_DUPLICATE
                        item.duplicate_of = ref
                        summary.duplicates_deleted += 1
                    except OSError as exc:
                        item.action = ActionType.ERROR
                        item.error = f"Löschfehler für Duplikat: {exc}"
                        summary.errors += 1

    if not config.dry_run:
        # Bericht über ähnliche Bilder schreiben
        if config.detect_similar and (config.similar_report_path or summary.similar_group_list):
            sim_path = config.similar_report_path or (config.dest / "similar_images_report.json")
            _write_json(
                sim_path,
                {
                    "groups_count": summary.similar_groups,
                    "action": config.similar_action.value,
                    "threshold": config.similarity_threshold,
                    "hash_algo": config.hash_algo,
                    "groups": [g.to_dict() for g in summary.similar_group_list],
                },
            )

        # Bericht über erkannte Memes/Screenshots/Sticker schreiben
        if config.quarantine_memes and (config.quarantine_report_path or summary.meme_results):
            q_path = config.quarantine_report_path or (config.dest / "quarantine_report.json")
            _write_json(
                q_path,
                {
                    "backend": summary.meme_backend_used,
                    "action": config.meme_action.value,
                    "threshold": config.meme_threshold,
                    "categories": sorted(config.meme_categories),
                    "detected_count": summary.memes_detected,
                    "results": [r.to_dict() for r in summary.meme_results],
                },
            )

    # 8. Optional leere Unterverzeichnisse entfernen
    if config.remove_empty_dirs:
        planned_removed = (
            _collect_planned_removed_files(summary, config.mode) if config.dry_run else None
        )
        removed_dirs = remove_empty_directories(
            roots=config.sources,
            dest=config.dest,
            exclude_dest=True,
            excluded_dir_names=None,
            dry_run=config.dry_run,
            planned_removed_files=planned_removed,
        )
        summary.removed_empty_dirs = removed_dirs
        summary.empty_dirs_removed = len(removed_dirs)

    # 9. Optionalen vollständigen JSON-Bericht schreiben
    if config.report_path is not None:
        _write_json(config.report_path, summary.to_dict())

    return summary
