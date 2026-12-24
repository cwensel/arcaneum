"""
Collection verification (fsck-like) for detecting incomplete indexing.

This module provides verification functionality to detect and report items
(repositories, files) that have incomplete chunk sets in Qdrant collections.

Key checks:
- Code collections: Verify chunk_index coverage matches chunk_count for each file
- PDF/Markdown collections: Verify all chunks exist for each file

Usage:
    from arcaneum.indexing.verify import CollectionVerifier
    verifier = CollectionVerifier(qdrant_client)
    result = verifier.verify_collection("MyCollection")
"""

import hashlib
import logging
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from arcaneum.indexing.collection_metadata import (
    file_manifests_ready,
    get_collection_metadata,
    get_collection_type,
    metadata_exclusion_filter,
    persisted_schema_issues,
    user_point_count,
)
from arcaneum.indexing.common.sync import MetadataBasedSync, repair_command_for
from arcaneum.indexing.policy import build_indexing_policy, policy_is_current

logger = logging.getLogger(__name__)

# Collection types whose indexing persists a quality manifest (PDF extraction
# evidence; code chunking method). Markdown is read as-is with nothing to
# describe, so only these types count a missing manifest as a defect.
QUALITY_MANIFEST_TYPES = frozenset({"pdf", "code"})

# Selects the files `extraction_predates_column_fix` flags. Kept beside the
# rule so the command doctor prints re-extracts exactly what verify reports.
STALE_EXTRACTION_SELECTOR = "method=pymupdf_normalized,!fallback"


def extraction_predates_column_fix(manifest: Optional[dict]) -> bool:
    """Return whether a PDF manifest came from the pre-fix normalized extractor.

    Normalized extraction used to sort text by vertical position, merging
    side-by-side columns. Every manifest written since the fix records
    fallback_reason (possibly null), so a normalized extraction without that
    key predates it.
    """
    if not isinstance(manifest, dict) or "fallback_reason" in manifest:
        return False
    method = manifest.get("extraction_method")
    return isinstance(method, str) and "pymupdf_normalized" in re.split(r"[+:]", method)


def _manifest_fidelity_state(
    manifest: Optional[dict], chunk_count: int
) -> tuple[bool, bool, bool, bool]:
    """Return observed, degraded, recovery-exhausted, and repair flags."""
    if not isinstance(manifest, dict):
        return False, False, False, False
    legacy_count = manifest.get("dropped_chunk_count", 0)
    if isinstance(legacy_count, (int, float)) and legacy_count > 0:
        return True, True, False, True
    replacement_omissions = manifest.get("replacement_omissions")
    if isinstance(replacement_omissions, dict):
        count = replacement_omissions.get("character_count", 0)
        if isinstance(count, (int, float)) and count > 0:
            ratio = replacement_omissions.get("replacement_ratio")
            if not isinstance(ratio, (int, float)):
                source_count = replacement_omissions.get("source_character_count", 0)
                ratio = (
                    count / source_count
                    if isinstance(source_count, (int, float)) and source_count > 0
                    else 0.0
                )
            degraded = ratio > 0.05 or chunk_count == 0
            ocr = manifest.get("ocr")
            recovery_exhausted = degraded and isinstance(ocr, dict) and bool(ocr.get("triggered"))
            return True, degraded, recovery_exhausted, degraded and not recovery_exhausted
    return False, False, False, False


def _source_hash_matches_disk(file_path: str, source_hash: str) -> bool:
    """Return True when a stored source hash matches a known indexer format."""
    sha256 = hashlib.sha256()
    try:
        import xxhash

        xxh64 = xxhash.xxh64()
    except ImportError:
        xxh64 = None

    try:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(256 * 1024), b""):
                sha256.update(chunk)
                if xxh64 is not None:
                    xxh64.update(chunk)
    except OSError:
        return True

    candidates = {sha256.hexdigest()[: len(source_hash)]}
    if xxh64 is not None:
        candidates.add(xxh64.hexdigest())

    if len(source_hash) == 32:
        from arcaneum.indexing.common.sync import compute_text_file_hash

        candidates.add(compute_text_file_hash(Path(file_path)))

    return source_hash in candidates


def _page_count_from_disk(file_path: str) -> Optional[int]:
    """Read PDF page count from disk without extracting text.

    Used by dropout detection when page_count wasn't stored in the chunk
    payload (older indexed data). Returns None if the file is missing or
    unreadable — caller falls back to skipping the dropout check.
    """
    if not file_path or not os.path.exists(file_path):
        return None
    try:
        import pymupdf

        with pymupdf.open(file_path) as doc:
            return doc.page_count
    except Exception as e:
        logger.debug(f"Could not read page count from {file_path}: {e}")
        return None


@dataclass
class FileVerificationResult:
    """Verification result for a single file."""

    file_path: str
    expected_chunks: int  # chunk_count from metadata
    actual_chunks: int  # number of chunks found
    missing_indices: List[int] = field(default_factory=list)  # which chunk_indices are missing
    is_complete: bool = True
    has_garbled_text: bool = False  # chunks contain unreadable garbage text
    avg_quality_score: float = 1.0  # average text quality score (0.0-1.0)
    suspected_dropout: bool = False  # extracted text implausibly small for page count
    has_duplicate_chunks: bool = False  # same chunk_index stored more than once
    duplicate_chunk_count: int = 0  # surplus points beyond one per chunk_index
    has_duplicate_source: bool = False  # another primary path has identical content
    duplicate_source_paths: List[str] = field(default_factory=list)
    total_text_chars: int = 0  # sum of chunk text lengths (for dropout detection)
    page_count: Optional[int] = None  # authoritative page count from PDF
    quality_manifest: Optional[dict] = None  # per-file extraction quality summary
    has_omitted_text: bool = False  # source text was omitted or normalized before indexing
    fidelity_degraded: bool = False  # replacements exceed the fidelity threshold
    recovery_exhausted: bool = False  # degraded after OCR already ran
    repair_recommended: bool = False  # safe to enqueue for automatic repair
    stale_policy: bool = False  # source is unchanged but indexing policy is obsolete
    policy_only_repair: bool = False  # repair is recommended only to migrate indexing policy
    stale_extraction: bool = False  # extracted by the pre-fix normalized extractor
    stale_extraction_only: bool = False  # stale extraction is the only content defect
    dropped_chunk_count: int = 0  # chunks intentionally omitted during extraction cleanup
    sub_floor_chunk_count: int = 0  # chunks below the fragment floor that should have merged
    kept_sub_floor_chunk_count: int = 0  # chunks below the floor the chunker keeps; no defect
    quality_manifest_missing: bool = False

    @property
    def completion_percentage(self) -> float:
        """Return completion percentage."""
        if self.expected_chunks == 0:
            return 100.0
        return (self.actual_chunks / self.expected_chunks) * 100


def _count_sub_floor_chunks(
    chunks: List[Tuple[int, Any, Any, Any, int]], floor: int
) -> Tuple[int, int]:
    """Count one file's chunks below the floor, as (defects, kept by the chunker).

    Each chunk is ``(chunk_index, section_type, section_title, section_offset,
    length)``. This mirrors ``PDFChunker._merge_lone_section_spans``: a short
    chunk is kept when it is all of a references section, or when no chunk
    beside it is outside references. Any other should have been merged.
    """
    types_at: Dict[int, Set[Any]] = defaultdict(set)
    sections: Dict[Tuple[Any, ...], int] = Counter()
    for index, section_type, title, offset, _length in chunks:
        types_at[index].add(section_type)
        sections[(section_type, title, offset)] += 1

    defects = kept = 0
    for index, section_type, title, offset, length in chunks:
        if length >= floor:
            continue
        if section_type == "references":
            is_kept = sections[(section_type, title, offset)] == 1
        else:
            neighbours = types_at.get(index - 1, set()) | types_at.get(index + 1, set())
            is_kept = neighbours <= {"references"}
        if is_kept:
            kept += 1
        else:
            defects += 1
    return defects, kept


@dataclass
class ProjectVerificationResult:
    """Verification result for a code project (repo)."""

    identifier: str  # git_project_identifier
    project_name: str
    branch: str
    commit_hash: str
    total_files: int
    complete_files: int
    incomplete_files: List[FileVerificationResult] = field(default_factory=list)
    total_expected_chunks: int = 0
    total_actual_chunks: int = 0

    @property
    def is_complete(self) -> bool:
        return len(self.incomplete_files) == 0

    @property
    def completion_percentage(self) -> float:
        if self.total_expected_chunks == 0:
            return 100.0
        return (self.total_actual_chunks / self.total_expected_chunks) * 100


@dataclass
class CollectionVerificationResult:
    """Overall verification result for a collection."""

    collection_name: str
    collection_type: Optional[str]
    total_points: int
    total_items: int  # projects for code, files for pdf/markdown
    complete_items: int
    incomplete_items: int
    garbled_items: int = 0
    dropout_items: int = 0  # files with suspected extraction dropout
    dropout_at_floor: int = 0  # dropout files already marked extraction_floor (skipped)
    duplicate_items: int = 0  # files holding more than one point per chunk_index
    duplicate_source_groups: int = 0  # content hashes with multiple searchable documents
    stale_policy_items: int = 0
    stale_extraction_items: int = 0
    dropped_chunks: int = 0  # legacy v1 manifests that omitted whole chunks
    sub_floor_chunks: int = 0
    kept_sub_floor_chunks: int = 0  # informational; never makes the collection unhealthy
    quality_manifest_gaps: int = 0
    is_healthy: bool = True
    schema_version: Optional[int] = None
    app_version: Optional[str] = None
    # Detailed results by item
    projects: List[ProjectVerificationResult] = field(default_factory=list)  # for code
    files: List[FileVerificationResult] = field(default_factory=list)  # for pdf/markdown
    errors: List[str] = field(default_factory=list)

    def get_items_needing_repair(self, include_stale_policy: bool = True) -> List[str]:
        """Return items for which an automatic re-index attempt is recommended.

        Verification keeps policy-only findings actionable for callers that
        explicitly perform migrations. Integrity repair callers can exclude
        those findings without hiding files that are both stale and damaged.
        """
        if self.collection_type == "code":
            return [p.identifier for p in self.projects if not p.is_complete]
        else:
            return [
                f.file_path
                for f in self.files
                if f.repair_recommended and (include_stale_policy or not f.policy_only_repair)
            ]


def file_verification_breakdown(
    verification_result: CollectionVerificationResult,
    include_stale_policy: bool = True,
) -> dict:
    """Group file verification outcomes into actionable and deferred states."""
    files = getattr(verification_result, "files", [])
    repairable = verification_result.get_items_needing_repair(
        include_stale_policy=include_stale_policy
    )
    policy_only = [file.file_path for file in files if getattr(file, "policy_only_repair", False)]
    degraded = [file.file_path for file in files if getattr(file, "fidelity_degraded", False)]
    recovery_exhausted = [
        file.file_path for file in files if getattr(file, "recovery_exhausted", False)
    ]
    stale_extraction_only = [
        file.file_path for file in files if getattr(file, "stale_extraction_only", False)
    ]
    return {
        "repairable_paths": repairable,
        "policy_only_paths": policy_only,
        "degraded_paths": degraded,
        "recovery_exhausted_paths": recovery_exhausted,
        "stale_extraction_only_paths": stale_extraction_only,
        "repairable_files": len(repairable),
        "policy_only_files": len(policy_only),
        "degraded_files": len(degraded),
        "recovery_exhausted_files": len(recovery_exhausted),
        "stale_extraction_only_files": len(stale_extraction_only),
    }


class CollectionVerifier:
    """Verify collection integrity by checking chunk completeness.

    This class performs fsck-like verification of Qdrant collections,
    detecting items with incomplete chunk sets that may need re-indexing.
    """

    def __init__(self, qdrant_client: QdrantClient):
        """Initialize verifier.

        Args:
            qdrant_client: Initialized Qdrant client
        """
        self.qdrant = qdrant_client

    def verify_collection(
        self,
        collection_name: str,
        project_filter: Optional[str] = None,
        verbose: bool = False,
        check_quality: bool = False,
        quality_threshold: float = 0.9,
        deep: bool = False,
    ) -> CollectionVerificationResult:
        """Verify a collection's integrity.

        Scans all chunks in the collection and verifies that each file
        has a complete set of chunks (chunk_index 0 to chunk_count-1).

        When check_quality is True, also scores text content of PDF/markdown
        chunks to detect garbled extractions (replacement characters, encoding
        garbage) that need re-extraction with updated pymupdf4llm auto-OCR.

        Args:
            collection_name: Name of the Qdrant collection
            project_filter: Optional filter for specific project identifier (code only)
            verbose: Log verbose output
            check_quality: Score text quality and flag garbled files
            quality_threshold: Minimum quality score (default 0.9, matches CLI/docs)
            deep: Compare persisted metadata with source files on disk

        Returns:
            CollectionVerificationResult with detailed verification data
        """
        collection_metadata = get_collection_metadata(self.qdrant, collection_name)
        collection_type = collection_metadata.get("collection_type")
        if collection_type is None:
            collection_type = get_collection_type(self.qdrant, collection_name)
        schema_errors = persisted_schema_issues(collection_metadata)

        # Get total point count
        collection_info = self.qdrant.get_collection(collection_name)
        total_points = user_point_count(self.qdrant, collection_name, collection_info)

        if collection_type == "code":
            result = self._verify_code_collection(
                collection_name, total_points, project_filter, verbose
            )
        else:
            check_quality = check_quality or collection_type == "pdf"
            from arcaneum.config import DEFAULT_MODELS
            from arcaneum.embeddings.client import prompt_policy_model_key_for_name

            configured_models = collection_metadata.get("model") or ""
            first_model = configured_models.split(",", 1)[0].strip()
            first_model = prompt_policy_model_key_for_name(first_model) or first_model
            policy_config = (
                DEFAULT_MODELS[first_model].__dict__ if first_model in DEFAULT_MODELS else {}
            )
            active_policy = build_indexing_policy(collection_type or "file", policy_config)
            result = self._verify_file_collection(
                collection_name,
                collection_type,
                total_points,
                verbose,
                check_quality=check_quality,
                quality_threshold=quality_threshold,
                deep=deep,
                active_policy=active_policy,
            )
        result.schema_version = collection_metadata.get("schema_version")
        result.app_version = collection_metadata.get("app_version")
        if schema_errors:
            result.errors.extend(schema_errors)
            result.is_healthy = False
        return result

    def _verify_code_collection(
        self,
        collection_name: str,
        total_points: int,
        project_filter: Optional[str] = None,
        verbose: bool = False,
    ) -> CollectionVerificationResult:
        """Verify a source code collection.

        For each file in each project, verifies that all chunk_indices exist.
        """
        logger.debug(f"Verifying code collection: {collection_name}")

        # Collect chunk info: {project_id: {file_path: {chunk_index: chunk_count}}}
        project_files: Dict[str, Dict[str, Dict[str, any]]] = defaultdict(
            lambda: defaultdict(lambda: {"indices": set(), "chunk_count": 0, "project_info": {}})
        )

        # Build filter if project specified
        scroll_filter = None
        if project_filter:
            scroll_filter = Filter(
                must=[
                    FieldCondition(
                        key="git_project_identifier",
                        match=MatchValue(value=project_filter),
                    )
                ]
            )

        # Scroll through user points
        scroll_filter = metadata_exclusion_filter(scroll_filter)
        offset = None
        batch_count = 0
        payload_fields = [
            "git_project_identifier",
            "git_project_name",
            "git_branch",
            "git_commit_hash",
            "file_path",
            "chunk_index",
            "chunk_count",
        ]

        while True:
            points, offset = self.qdrant.scroll(
                collection_name=collection_name,
                scroll_filter=scroll_filter,
                with_payload=payload_fields,
                with_vectors=False,
                limit=500,
                offset=offset,
            )

            batch_count += 1
            if verbose and batch_count % 10 == 0:
                logger.debug(f"Processed {batch_count} batches...")

            if not points:
                break

            for point in points:
                payload = point.payload
                if not payload:
                    continue

                project_id = payload.get("git_project_identifier")
                file_path = payload.get("file_path")
                chunk_index = payload.get("chunk_index")
                chunk_count = payload.get("chunk_count")

                if not all([project_id, file_path, chunk_index is not None, chunk_count]):
                    continue

                file_data = project_files[project_id][file_path]
                file_data["indices"].add(chunk_index)
                file_data["chunk_count"] = chunk_count
                file_data["project_info"] = {
                    "project_name": payload.get("git_project_name", ""),
                    "branch": payload.get("git_branch", ""),
                    "commit_hash": payload.get("git_commit_hash", ""),
                }

            if offset is None:
                break

        # Analyze results
        project_results: List[ProjectVerificationResult] = []
        total_complete = 0
        total_incomplete = 0

        for project_id, files in project_files.items():
            project_info = None
            incomplete_files = []
            complete_count = 0
            total_expected = 0
            total_actual = 0

            for file_path, file_data in files.items():
                if project_info is None:
                    project_info = file_data["project_info"]

                indices = file_data["indices"]
                chunk_count = file_data["chunk_count"]
                expected_indices = set(range(chunk_count))
                missing = expected_indices - indices

                total_expected += chunk_count
                total_actual += len(indices)

                if missing:
                    incomplete_files.append(
                        FileVerificationResult(
                            file_path=file_path,
                            expected_chunks=chunk_count,
                            actual_chunks=len(indices),
                            missing_indices=sorted(missing),
                            is_complete=False,
                        )
                    )
                else:
                    complete_count += 1

            project_result = ProjectVerificationResult(
                identifier=project_id,
                project_name=project_info.get("project_name", "") if project_info else "",
                branch=project_info.get("branch", "") if project_info else "",
                commit_hash=project_info.get("commit_hash", "") if project_info else "",
                total_files=len(files),
                complete_files=complete_count,
                incomplete_files=incomplete_files,
                total_expected_chunks=total_expected,
                total_actual_chunks=total_actual,
            )
            project_results.append(project_result)

            if project_result.is_complete:
                total_complete += 1
            else:
                total_incomplete += 1

        return CollectionVerificationResult(
            collection_name=collection_name,
            collection_type="code",
            total_points=sum(project.total_actual_chunks for project in project_results),
            total_items=len(project_results),
            complete_items=total_complete,
            incomplete_items=total_incomplete,
            is_healthy=total_incomplete == 0,
            projects=project_results,
        )

    def _verify_file_collection(
        self,
        collection_name: str,
        collection_type: Optional[str],
        total_points: int,
        verbose: bool = False,
        check_quality: bool = False,
        quality_threshold: float = 0.9,
        deep: bool = False,
        active_policy: Optional[Dict] = None,
    ) -> CollectionVerificationResult:
        """Verify a PDF or markdown collection.

        For each file, verifies that all chunk_indices exist.
        When check_quality is True, also scores text content to detect
        garbled extractions that need re-indexing.
        """
        logger.debug(f"Verifying {collection_type or 'file'} collection: {collection_name}")

        check_dropout = collection_type == "pdf"
        if check_quality:
            from .pdf.quality import score_text
        if check_dropout:
            from .pdf.quality import looks_like_dropout

        # Collect chunk info per file. Text is always accumulated for dropout
        # detection on PDF corpora (even when check_quality is False) since
        # dropout uses total length / page_count, not per-chunk quality scoring.
        file_chunks: Dict[str, Dict[str, any]] = defaultdict(
            lambda: {
                "indices": set(),
                # Points seen per chunk_index. `indices` is a set, so a file
                # indexed twice collapses to one entry and reads as complete;
                # only a count exposes the surplus copies.
                "index_counts": Counter(),
                "chunk_count": 0,
                "explicit_chunk_counts": set(),
                "inferred_chunk_count": False,
                "legacy_max_chunk_count": 0,
                "quality_scores": [],
                "quality_chunks": [],
                "total_text_chars": 0,
                "page_count": None,
                "extraction_floor": False,
                "quality_floor": False,
                "quality_manifest": None,
                "source_hash": None,
                "indexing_policy": None,
                "has_persisted_quality_manifest": False,
            }
        )

        manifests_authoritative = file_manifests_ready(self.qdrant, collection_name)
        if manifests_authoritative:
            manifests = MetadataBasedSync(self.qdrant).get_file_manifest_snapshot(collection_name)
            for file_path, payload in manifests.items():
                canonical_path = payload.get("canonical_path")
                if canonical_path and canonical_path != file_path:
                    # Alias manifests preserve physical-path auditability but
                    # do not represent a second searchable chunk set.
                    continue
                file_data = file_chunks[file_path]
                file_data["chunk_count"] = payload.get("chunk_count", 0)
                file_data["source_hash"] = payload.get("file_hash")
                file_data["indexing_policy"] = payload.get("indexing_policy")
                quality_manifest = payload.get("quality_manifest")
                if isinstance(quality_manifest, dict):
                    file_data["quality_manifest"] = quality_manifest
                    file_data["has_persisted_quality_manifest"] = True
                    page_coverage = quality_manifest.get("page_coverage") or {}
                    file_data["page_count"] = page_coverage.get("page_count")

        # Scroll through all points
        offset = None
        batch_count = 0
        payload_fields = [
            "file_path",
            "chunk_index",
            "chunk_count",
            "source_hash",
            "extraction_method",
            "ocr_confidence",
            "ocr_pages_failed",
            "ocr_pages_processed",
            "ocr_triggered_by",
            "quality_manifest",
            "section_type",
            "section_title",
            "section_offset",
        ]
        if check_dropout:
            payload_fields.extend(["page_count", "extraction_floor"])
        if check_quality:
            payload_fields.append("quality_floor")
        if check_quality or check_dropout:
            payload_fields.append("text")

        while True:
            points, offset = self.qdrant.scroll(
                collection_name=collection_name,
                scroll_filter=metadata_exclusion_filter(),
                with_payload=payload_fields,
                with_vectors=False,
                limit=500,
                offset=offset,
            )

            batch_count += 1
            if verbose and batch_count % 10 == 0:
                logger.debug(f"Processed {batch_count} batches...")

            if not points:
                break

            for point in points:
                payload = point.payload
                if not payload:
                    continue

                file_path = payload.get("file_path")
                chunk_index = payload.get("chunk_index")
                chunk_count = payload.get("chunk_count")

                if not file_path:
                    continue
                if payload.get("source_hash") and file_chunks[file_path]["source_hash"] is None:
                    file_chunks[file_path]["source_hash"] = payload.get("source_hash")

                # Track chunk indices for this file
                if chunk_index is not None:
                    file_chunks[file_path]["indices"].add(chunk_index)
                    file_chunks[file_path]["index_counts"][chunk_index] += 1
                    # Use explicit chunk_count if available, otherwise infer from max index
                    if chunk_count:
                        file_chunks[file_path]["explicit_chunk_counts"].add(chunk_count)
                        file_chunks[file_path]["chunk_count"] = max(
                            file_chunks[file_path]["chunk_count"],
                            chunk_count,
                        )
                    else:
                        # Infer expected count from max index seen (0-based, so +1)
                        file_chunks[file_path]["inferred_chunk_count"] = True
                        file_chunks[file_path]["legacy_max_chunk_count"] = max(
                            file_chunks[file_path]["legacy_max_chunk_count"],
                            chunk_index + 1,
                        )
                else:
                    # No chunk_index at all - just count occurrences
                    file_chunks[file_path]["indices"].add(len(file_chunks[file_path]["indices"]))
                    file_chunks[file_path]["inferred_chunk_count"] = True
                    file_chunks[file_path]["chunk_count"] = len(file_chunks[file_path]["indices"])

                text = payload.get("text", "") if (check_quality or check_dropout) else ""

                # Score text quality if requested
                if check_quality:
                    text_length = len(text)
                    file_chunks[file_path]["quality_chunks"].append(
                        (
                            (
                                chunk_index
                                if chunk_index is not None
                                else len(file_chunks[file_path]["indices"])
                            ),
                            payload.get("section_type"),
                            payload.get("section_title"),
                            payload.get("section_offset"),
                            text_length,
                        )
                    )
                    if text:
                        file_chunks[file_path]["quality_scores"].append(score_text(text))
                    if payload.get("quality_floor"):
                        file_chunks[file_path]["quality_floor"] = True

                # Accumulate dropout signal (total text, page_count, floor marker)
                if check_dropout:
                    if text:
                        file_chunks[file_path]["total_text_chars"] += len(text)
                    payload_page_count = payload.get("page_count")
                    if payload_page_count and file_chunks[file_path]["page_count"] is None:
                        file_chunks[file_path]["page_count"] = payload_page_count
                    if payload.get("extraction_floor"):
                        file_chunks[file_path]["extraction_floor"] = True
                manifest = payload.get("quality_manifest")
                if (
                    isinstance(manifest, dict)
                    and file_chunks[file_path]["quality_manifest"] is None
                ):
                    file_chunks[file_path]["quality_manifest"] = manifest
                    file_chunks[file_path]["has_persisted_quality_manifest"] = True
                elif file_chunks[file_path]["quality_manifest"] is None:
                    file_chunks[file_path]["quality_manifest"] = {
                        "schema_version": 1,
                        "file_path": file_path,
                        "source_hash": payload.get("source_hash"),
                        "extractor": collection_type or "file",
                        "extractor_version": "legacy_payload",
                        "extraction_method": payload.get("extraction_method"),
                        "fallback_method": None,
                        "chunk_count": chunk_count,
                        "page_coverage": {
                            "page_count": payload.get("page_count"),
                            "covered_pages": [],
                            "empty_pages": [],
                            "low_text_pages": [],
                        },
                        "ocr": {
                            "triggered": bool(payload.get("ocr_triggered_by")),
                            "reason": payload.get("ocr_triggered_by"),
                            "pages_processed": payload.get("ocr_pages_processed"),
                            "confidence": payload.get("ocr_confidence"),
                            "failures": payload.get("ocr_pages_failed"),
                        },
                        "quality_warnings": [],
                        "repair_command": repair_command_for(file_path),
                        "verify_command": "arc corpus verify <corpus> --json",
                    }

            if offset is None:
                break

        # Analyze results
        file_results: List[FileVerificationResult] = []
        complete_count = 0
        incomplete_count = 0
        garbled_count = 0
        dropout_count = 0
        dropout_at_floor = 0
        duplicate_count = 0
        stale_policy_count = 0
        stale_extraction_count = 0
        dropped_chunk_count = 0
        sub_floor_chunk_count = 0
        kept_sub_floor_chunk_count = 0
        quality_manifest_gap_count = 0

        paths_by_source_hash: Dict[str, List[str]] = defaultdict(list)
        if collection_type == "pdf":
            for file_path, file_data in file_chunks.items():
                if file_data["indices"] and file_data["source_hash"]:
                    paths_by_source_hash[file_data["source_hash"]].append(file_path)
        duplicate_source_groups = [
            sorted(paths) for paths in paths_by_source_hash.values() if len(paths) > 1
        ]
        duplicate_source_paths = {
            path: paths for paths in duplicate_source_groups for path in paths
        }

        for file_path, file_data in file_chunks.items():
            indices = file_data["indices"]
            explicit_chunk_counts = file_data["explicit_chunk_counts"]
            if explicit_chunk_counts:
                chunk_count = max(explicit_chunk_counts)
            else:
                chunk_count = max(file_data["chunk_count"], file_data["legacy_max_chunk_count"])
            quality_scores = file_data["quality_scores"]
            inferred_chunk_count = file_data["inferred_chunk_count"]
            conflicting_chunk_counts = len(explicit_chunk_counts) > 1
            stale_source = False
            source_hash = file_data["source_hash"]
            source_aliases = duplicate_source_paths.get(file_path, [])
            has_duplicate_source = bool(source_aliases)
            policy_current = bool(collection_type) and policy_is_current(
                file_data["indexing_policy"], collection_type, active_policy
            )
            stale_policy = bool(manifests_authoritative and collection_type and not policy_current)
            if stale_policy:
                stale_policy_count += 1
                manifest = file_data["quality_manifest"] or {}
                warnings = set(manifest.get("quality_warnings", []))
                warnings.add("stale_indexing_policy")
                manifest["quality_warnings"] = sorted(warnings)
                file_data["quality_manifest"] = manifest

            if inferred_chunk_count:
                logger.warning(
                    "Legacy chunk metadata missing chunk_count for %s; "
                    "verification inferred %s expected chunks and cannot prove tail completeness",
                    file_path,
                    chunk_count,
                )
            if conflicting_chunk_counts:
                logger.warning(
                    "Inconsistent chunk_count metadata for %s: %s",
                    file_path,
                    sorted(explicit_chunk_counts),
                )

            # Check chunk completeness
            if chunk_count == 0:
                is_complete = True
                missing = []
            else:
                expected_indices = set(range(chunk_count))
                missing = sorted(expected_indices - indices)
                unexpected = indices - expected_indices
                is_complete = (
                    len(missing) == 0 and len(unexpected) == 0 and not conflicting_chunk_counts
                )

            # Check text quality
            has_garbled = False
            avg_quality = 1.0
            if quality_scores:
                avg_quality = sum(quality_scores) / len(quality_scores)
                has_garbled = avg_quality < quality_threshold

            if has_garbled:
                garbled_count += 1
                manifest = file_data["quality_manifest"] or {}
                warnings = set(manifest.get("quality_warnings", []))
                warnings.add("garbled_text")
                manifest["quality_warnings"] = sorted(warnings)
                file_data["quality_manifest"] = manifest

            if deep and source_hash and os.path.exists(file_path):
                stale_source = not _source_hash_matches_disk(file_path, source_hash)
                if stale_source:
                    manifest = file_data["quality_manifest"] or {}
                    warnings = set(manifest.get("quality_warnings", []))
                    warnings.add("stale_source")
                    manifest["quality_warnings"] = sorted(warnings)
                    file_data["quality_manifest"] = manifest

            # Check extraction dropout.
            # page_count in payload is authoritative when present (newer indexes);
            # fall back to reading from disk so pre-existing corpora are checked too.
            suspected_dropout = False
            total_text_chars = file_data["total_text_chars"]
            page_count = file_data["page_count"]
            if check_dropout:
                if deep and page_count is None:
                    page_count = _page_count_from_disk(file_path)
                if page_count and total_text_chars:
                    if file_data["extraction_floor"]:
                        # Already tried the bypass; don't flag for re-indexing
                        if looks_like_dropout("x" * total_text_chars, page_count):
                            dropout_at_floor += 1
                    else:
                        # Use a sentinel string of matching length — looks_like_dropout
                        # only cares about char-count-per-page, not content.
                        if looks_like_dropout("x" * total_text_chars, page_count):
                            suspected_dropout = True
                            dropout_count += 1
                            manifest = file_data["quality_manifest"] or {}
                            warnings = set(manifest.get("quality_warnings", []))
                            warnings.add("suspected_dropout")
                            manifest["quality_warnings"] = sorted(warnings)
                            file_data["quality_manifest"] = manifest

            # Surplus points beyond one per chunk_index. A file re-indexed under
            # non-deterministic point IDs keeps both copies, so every chunk is
            # stored twice rather than overwritten.
            duplicate_chunk_count = sum(
                seen - 1 for seen in file_data["index_counts"].values() if seen > 1
            )
            has_duplicates = duplicate_chunk_count > 0
            if has_duplicates:
                duplicate_count += 1

            if has_duplicate_source:
                manifest = file_data["quality_manifest"] or {}
                warnings = set(manifest.get("quality_warnings", []))
                warnings.add("duplicate_source")
                manifest["quality_warnings"] = sorted(warnings)
                manifest["duplicate_source_paths"] = source_aliases
                file_data["quality_manifest"] = manifest

            manifest = file_data["quality_manifest"]
            quality_manifest_missing = bool(
                manifests_authoritative
                and collection_type in QUALITY_MANIFEST_TYPES
                and not file_data["has_persisted_quality_manifest"]
            )
            if quality_manifest_missing:
                quality_manifest_gap_count += 1
                manifest = manifest or {}
                warnings = set(manifest.get("quality_warnings", []))
                warnings.add("quality_manifest_missing")
                manifest["quality_warnings"] = sorted(warnings)
                file_data["quality_manifest"] = manifest

            stale_extraction = bool(
                collection_type == "pdf"
                and file_data["has_persisted_quality_manifest"]
                and extraction_predates_column_fix(manifest)
            )
            if stale_extraction:
                stale_extraction_count += 1
                warnings = set(manifest.get("quality_warnings", []))
                warnings.add("stale_extraction")
                manifest["quality_warnings"] = sorted(warnings)
                file_data["quality_manifest"] = manifest

            dropped_for_file = 0
            if isinstance(manifest, dict):
                value = manifest.get("dropped_chunk_count", 0)
                if isinstance(value, int) and value > 0:
                    dropped_for_file = value
                    dropped_chunk_count += value

            sub_floor_for_file = 0
            kept_sub_floor_for_file = 0
            sub_floor_repairable = False
            if check_quality:
                policy_config = ((file_data["indexing_policy"] or {}).get("chunking") or {}).get(
                    "config"
                ) or {}
                fragment_floor = policy_config.get("min_chunk_chars", 200)
                if isinstance(fragment_floor, int) and fragment_floor > 0:
                    sub_floor_for_file, kept_sub_floor_for_file = _count_sub_floor_chunks(
                        file_data["quality_chunks"], fragment_floor
                    )
                    kept_sub_floor_chunk_count += kept_sub_floor_for_file
                    sub_floor_chunk_count += sub_floor_for_file
                    if sub_floor_for_file:
                        # Chunking is deterministic: under the current policy a
                        # repair gives the same chunks (a replacement run can
                        # leave a short one), so only an older policy or a
                        # missing section offset makes the file worth repairing.
                        sub_floor_repairable = not policy_current or any(
                            title and section_offset is None
                            for _index, _type, title, section_offset, _length in file_data[
                                "quality_chunks"
                            ]
                        )
                        manifest = file_data["quality_manifest"] or {}
                        warnings = set(manifest.get("quality_warnings", []))
                        warnings.add("sub_floor_chunks")
                        if not sub_floor_repairable:
                            warnings.add("sub_floor_unrepairable")
                        manifest["quality_warnings"] = sorted(warnings)
                        file_data["quality_manifest"] = manifest

            (
                has_omitted_text,
                fidelity_degraded,
                recovery_exhausted,
                fidelity_repair_recommended,
            ) = _manifest_fidelity_state(manifest, chunk_count)
            if has_omitted_text:
                manifest = manifest or {}
                warnings = set(manifest.get("quality_warnings", []))
                if manifest.get("dropped_chunk_count", 0):
                    warnings.add("replacement_heavy_chunks_dropped")
                else:
                    warnings.add("replacement_characters_omitted")
                if fidelity_degraded:
                    warnings.add("replacement_fidelity_degraded")
                if recovery_exhausted:
                    warnings.add("replacement_recovery_exhausted")
                manifest["quality_warnings"] = sorted(warnings)
                file_data["quality_manifest"] = manifest

            # Repair already re-extracted this garbled file without improving
            # its score; re-queuing it would only repeat that extraction.
            if has_garbled and file_data["quality_floor"]:
                recovery_exhausted = True
                manifest = manifest or {}
                warnings = set(manifest.get("quality_warnings", []))
                warnings.add("garbled_recovery_exhausted")
                manifest["quality_warnings"] = sorted(warnings)
                file_data["quality_manifest"] = manifest

            other_content_repair = (
                not is_complete
                or (has_garbled and not recovery_exhausted)
                or suspected_dropout
                or stale_source
                or has_duplicates
                or has_duplicate_source
                or fidelity_repair_recommended
                or quality_manifest_missing
                or sub_floor_repairable
                or dropped_for_file > 0
            )
            non_policy_repair_recommended = other_content_repair or stale_extraction
            repair_recommended = non_policy_repair_recommended or stale_policy
            policy_only_repair = stale_policy and not non_policy_repair_recommended
            stale_extraction_only = stale_extraction and not other_content_repair

            file_is_healthy = (
                is_complete
                and not has_garbled
                and not suspected_dropout
                and not stale_source
                and not has_duplicates
                and not has_duplicate_source
                and not fidelity_degraded
                and not stale_policy
                and not quality_manifest_missing
                and not stale_extraction
                and sub_floor_for_file == 0
                and dropped_for_file == 0
            )

            if file_is_healthy:
                complete_count += 1
            else:
                incomplete_count += 1

            file_results.append(
                FileVerificationResult(
                    file_path=file_path,
                    expected_chunks=chunk_count if chunk_count else len(indices),
                    actual_chunks=len(indices),
                    missing_indices=missing,
                    is_complete=file_is_healthy,
                    has_garbled_text=has_garbled,
                    avg_quality_score=round(avg_quality, 3),
                    suspected_dropout=suspected_dropout,
                    has_duplicate_chunks=has_duplicates,
                    duplicate_chunk_count=duplicate_chunk_count,
                    has_duplicate_source=has_duplicate_source,
                    duplicate_source_paths=source_aliases,
                    total_text_chars=total_text_chars,
                    page_count=page_count,
                    quality_manifest=file_data["quality_manifest"],
                    has_omitted_text=has_omitted_text,
                    fidelity_degraded=fidelity_degraded,
                    recovery_exhausted=recovery_exhausted,
                    repair_recommended=repair_recommended,
                    stale_policy=stale_policy,
                    policy_only_repair=policy_only_repair,
                    stale_extraction=stale_extraction,
                    stale_extraction_only=stale_extraction_only,
                    dropped_chunk_count=dropped_for_file,
                    sub_floor_chunk_count=sub_floor_for_file,
                    kept_sub_floor_chunk_count=kept_sub_floor_for_file,
                    quality_manifest_missing=quality_manifest_missing,
                )
            )

        return CollectionVerificationResult(
            collection_name=collection_name,
            collection_type=collection_type,
            total_points=sum(len(file_data["indices"]) for file_data in file_chunks.values()),
            total_items=len(file_results),
            complete_items=complete_count,
            incomplete_items=incomplete_count,
            garbled_items=garbled_count,
            dropout_items=dropout_count,
            dropout_at_floor=dropout_at_floor,
            duplicate_items=duplicate_count,
            duplicate_source_groups=len(duplicate_source_groups),
            stale_policy_items=stale_policy_count,
            stale_extraction_items=stale_extraction_count,
            dropped_chunks=dropped_chunk_count,
            sub_floor_chunks=sub_floor_chunk_count,
            kept_sub_floor_chunks=kept_sub_floor_chunk_count,
            quality_manifest_gaps=quality_manifest_gap_count,
            is_healthy=(
                incomplete_count == 0
                and garbled_count == 0
                and dropout_count == 0
                and duplicate_count == 0
                and not duplicate_source_groups
                and stale_policy_count == 0
                and stale_extraction_count == 0
                and dropped_chunk_count == 0
                and sub_floor_chunk_count == 0
                and quality_manifest_gap_count == 0
            ),
            files=file_results,
        )
