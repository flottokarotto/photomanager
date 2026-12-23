"""Datenmodelle und Konfiguration für photomanager."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any


class MediaType(Enum):
    IMAGE = "images"
    VIDEO = "videos"


class TransferMode(Enum):
    COPY = "copy"
    MOVE = "move"
    HARDLINK = "hardlink"


class CollisionStyle(Enum):
    COUNTER = "counter"
    HASH = "hash"


class SimilarAction(Enum):
    REPORT = "report"
    QUARANTINE = "quarantine"
    SKIP = "skip"


class DuplicateAction(Enum):
    SKIP = "skip"
    QUARANTINE = "quarantine"
    DELETE = "delete"


class ActionType(Enum):
    COPY = "copy"
    MOVE = "move"
    HARDLINK = "hardlink"
    SKIP_DUPLICATE = "skip_duplicate"
    QUARANTINE_DUPLICATE = "quarantine_duplicate"
    DELETE_DUPLICATE = "delete_duplicate"
    SKIP_SIMILAR = "skip_similar"
    QUARANTINE_SIMILAR = "quarantine_similar"
    SKIP_MEME = "skip_meme"
    QUARANTINE_MEME = "quarantine_meme"
    ERROR = "error"


@dataclass
class MediaFile:
    source_path: Path
    media_type: MediaType
    size: int
    mtime: float
    sha256: str | None = None
    partial_hash: str | None = None
    taken_at: datetime | None = None
    date_source: str = "unknown"
    camera: str | None = None
    width: int | None = None
    height: int | None = None
    phash: int | None = None
    has_camera_exif: bool = False
    exif_software: str | None = None


@dataclass
class MemeResult:
    path: Path
    category: str
    confidence: float
    reason: str
    backend: str
    scores: dict[str, float] = field(default_factory=dict)
    dest_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "dest_path": str(self.dest_path) if self.dest_path else None,
            "category": self.category,
            "confidence": self.confidence,
            "reason": self.reason,
            "backend": self.backend,
            "scores": self.scores,
        }


@dataclass
class PeopleResult:
    path: Path
    confidence: float
    person_count: int
    max_box_area: float
    backend: str
    category: str = "person"
    dest_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "dest_path": str(self.dest_path) if self.dest_path else None,
            "confidence": self.confidence,
            "person_count": self.person_count,
            "max_box_area": self.max_box_area,
            "category": self.category,
            "backend": self.backend,
        }


@dataclass
class SimilarGroup:
    group_id: int
    keeper: Path
    members: list[dict[str, Any]]
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "backend": self.backend,
            "keeper": str(self.keeper),
            "members": [
                {
                    **member,
                    "path": str(member["path"]),
                }
                for member in self.members
            ],
        }


@dataclass
class PlanItem:
    media: MediaFile
    action: ActionType
    dest_path: Path | None = None
    collision_renamed: bool = False
    duplicate_of: Path | None = None
    similar_group_id: int | None = None
    is_people: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": str(self.media.source_path),
            "media_type": self.media.media_type.value,
            "size": self.media.size,
            "sha256": self.media.sha256,
            "taken_at": self.media.taken_at.isoformat() if self.media.taken_at else None,
            "date_source": self.media.date_source,
            "camera": self.media.camera,
            "width": self.media.width,
            "height": self.media.height,
            "action": self.action.value,
            "dest_path": str(self.dest_path) if self.dest_path else None,
            "collision_renamed": self.collision_renamed,
            "duplicate_of": str(self.duplicate_of) if self.duplicate_of else None,
            "similar_group_id": self.similar_group_id,
            "is_people": self.is_people,
            "error": self.error,
        }


@dataclass
class SortConfig:
    sources: list[Path]
    dest: Path
    mode: TransferMode = TransferMode.COPY
    structure: str = "type/YYYY/MM"
    rename_pattern: str | None = None
    lowercase_ext: bool = False
    collision_style: CollisionStyle = CollisionStyle.COUNTER
    date_fallback: str = "mtime"
    dedup_backend: str = "auto"
    metadata_backend: str = "auto"
    exiftool_path: str | None = None
    check_dest: bool = True
    duplicate_action: DuplicateAction = DuplicateAction.SKIP
    detect_similar: bool = False
    similar_backend: str = "auto"
    czkawka_path: str | None = None
    hash_algo: str = "phash"
    similarity_threshold: int = 5
    similar_action: SimilarAction = SimilarAction.REPORT
    quarantine_memes: bool = False
    quarantine_only: bool = False
    meme_backend: str = "auto"
    meme_threshold: float = 0.65
    meme_categories: set[str] = field(default_factory=lambda: {"memes", "screenshots", "stickers"})
    meme_action: SimilarAction = SimilarAction.QUARANTINE
    clip_model: str | None = None
    quarantine_report_path: Path | None = None
    split_people: bool = False
    split_people_only: bool = False
    people_backend: str = "auto"
    people_threshold: float = 0.42
    people_dir: str = "people"
    include_animals: bool = False
    people_report_path: Path | None = None
    include_ext: set[str] | None = None
    exclude_ext: set[str] | None = None
    skip_live_photos: bool = True
    follow_symlinks: bool = False
    remove_empty_dirs: bool = False
    dry_run: bool = False
    report_path: Path | None = None
    similar_report_path: Path | None = None
    no_progress: bool = False
    verbose: bool = False
    quiet: bool = False


@dataclass
class RunSummary:
    scanned_total: int = 0
    images_found: int = 0
    videos_found: int = 0
    ignored_files: int = 0
    exact_duplicates: int = 0
    duplicates_quarantined: int = 0
    duplicates_deleted: int = 0
    empty_dirs_removed: int = 0
    collisions_resolved: int = 0
    similar_groups: int = 0
    similar_quarantined: int = 0
    similar_skipped: int = 0
    memes_detected: int = 0
    memes_quarantined: int = 0
    memes_skipped: int = 0
    people_detected: int = 0
    people_transferred: int = 0
    transferred: int = 0
    errors: int = 0
    dry_run: bool = False
    dedup_backend_used: str = "none"
    metadata_backend_used: str = "none"
    similar_backend_used: str = "none"
    meme_backend_used: str = "none"
    people_backend_used: str = "none"
    items: list[PlanItem] = field(default_factory=list)
    similar_group_list: list[SimilarGroup] = field(default_factory=list)
    meme_results: list[MemeResult] = field(default_factory=list)
    people_results: list[PeopleResult] = field(default_factory=list)
    removed_empty_dirs: list[Path] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "backends": {
                "dedup": self.dedup_backend_used,
                "metadata": self.metadata_backend_used,
                "similar": self.similar_backend_used,
                "memes": self.meme_backend_used,
                "people": self.people_backend_used,
            },
            "counts": {
                "scanned_total": self.scanned_total,
                "images_found": self.images_found,
                "videos_found": self.videos_found,
                "ignored_files": self.ignored_files,
                "exact_duplicates": self.exact_duplicates,
                "duplicates_quarantined": self.duplicates_quarantined,
                "duplicates_deleted": self.duplicates_deleted,
                "empty_dirs_removed": self.empty_dirs_removed,
                "collisions_resolved": self.collisions_resolved,
                "similar_groups": self.similar_groups,
                "similar_quarantined": self.similar_quarantined,
                "similar_skipped": self.similar_skipped,
                "memes_detected": self.memes_detected,
                "memes_quarantined": self.memes_quarantined,
                "memes_skipped": self.memes_skipped,
                "people_detected": self.people_detected,
                "people_transferred": self.people_transferred,
                "transferred": self.transferred,
                "errors": self.errors,
            },
            "similar_groups": [g.to_dict() for g in self.similar_group_list],
            "meme_results": [r.to_dict() for r in self.meme_results],
            "people_results": [r.to_dict() for r in self.people_results],
            "removed_empty_dirs": [str(p) for p in self.removed_empty_dirs],
            "items": [i.to_dict() for i in self.items],
        }
