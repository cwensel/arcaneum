"""Directory sync command for dual indexing (RDR-009).

This module implements the 'corpus sync' command that indexes documents
to both Qdrant and MeiliSearch in a single operation.
"""

# Environment variables must be set before importing modules that may load
# tokenizers or torch through the embedding stack. The legacy CLI output
# strings are intentionally exempted from line-length wrapping to preserve
# exact user-facing text while making the focused ruff gate pass.
# ruff: noqa: E402, E501

import fnmatch
import gc
import logging
import os

# Suppress tokenizers fork warning - must be set before any tokenizers import
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Cap MPS allocator to a fraction of recommended_max_memory(). Without this
# torch.mps grows the Metal driver allocation without bound until macOS
# jetsam SIGKILLs the process — which is invisible at the Python level
# (no exception, just sudden death). With a watermark, an over-budget
# allocation raises a Python-level OOM that our existing _encode_with_oom_recovery
# can catch and retry at smaller batches.
#
# Both LOW and HIGH must be set together with LOW <= HIGH (otherwise PyTorch
# rejects with "invalid low watermark ratio"). PyTorch defaults are
# LOW=1.4 / HIGH=1.7 relative to recommended_max_memory(); we scale both
# down to leave headroom for the rest of the system (window server, IDE,
# browsers) while preserving LOW < HIGH so the allocator can still cache.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.8")

import contextlib
import hashlib
import sys
from concurrent.futures import as_completed
from datetime import datetime, timezone
from enum import Enum
from math import ceil
from multiprocessing import cpu_count
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from uuid import uuid4

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.text import Text


class AdaptiveProgress(Progress):
    """Progress bar with adaptive ETA window that grows for longer-running tasks.

    Starts with a short smoothing window (120s) for responsive early estimates,
    then grows the window up to a maximum (300s) as elapsed time increases.
    This gives more stable and accurate ETAs for long-running processes.
    """

    def __init__(
        self, *args, min_estimate_period: float = 120, max_estimate_period: float = 300, **kwargs
    ):
        kwargs.setdefault("auto_refresh", False)
        # Rich permanently discards samples older than speed_estimate_period.
        # Retain the maximum history here so the display column can safely grow
        # its estimate window without losing early samples.
        kwargs.setdefault("speed_estimate_period", max_estimate_period)
        super().__init__(*args, **kwargs)
        self._min_estimate_period = min_estimate_period
        self._max_estimate_period = max_estimate_period

    def update(self, *args, **kwargs) -> None:
        super().update(*args, **kwargs)
        self.refresh()

    def advance(self, *args, **kwargs) -> None:
        super().advance(*args, **kwargs)
        self.refresh()

    def __enter__(self) -> "AdaptiveProgress":
        started = super().__enter__()
        # Rich's own redirect_stderr only wraps sys.stderr, so native runtimes
        # writing straight to fd 2 (PyTorch's C++ teardown diagnostics during PDF
        # layout analysis) print inside a rendered frame and mangle the bar.
        # Owning the relay here covers every call site. A disabled bar renders no
        # frames, so leave stderr untouched under --json.
        self._stderr_relay = None if self.disable else relay_native_stderr(self.console)
        if self._stderr_relay is not None:
            self._stderr_relay.__enter__()
        return started

    def __exit__(self, *exc_info) -> None:
        # Stop the display before restoring stderr so the final frame is flushed
        # while relayed diagnostics still print above it.
        try:
            super().__exit__(*exc_info)
        finally:
            relay, self._stderr_relay = getattr(self, "_stderr_relay", None), None
            if relay is not None:
                relay.__exit__(*exc_info)


class AdaptiveTimeRemainingColumn(TimeRemainingColumn):
    """ETA column that expands its sample window as a task matures."""

    def __init__(self, min_period: float = 120, max_period: float = 300, **kwargs):
        super().__init__(**kwargs)
        self.min_period = min_period
        self.max_period = max_period

    def _time_remaining(self, task) -> Optional[int]:
        if task.finished:
            return 0
        elapsed = task.elapsed or 0
        window = min(self.max_period, max(self.min_period, elapsed))
        cutoff = task.get_time() - window
        samples = [sample for sample in task._progress if sample.timestamp >= cutoff]
        if len(samples) < 2:
            return None
        sample_time = samples[-1].timestamp - samples[0].timestamp
        if sample_time <= 0:
            return None
        speed = sum(sample.completed for sample in samples[1:]) / sample_time
        if speed <= 0 or task.remaining is None:
            return None
        return ceil(task.remaining / speed)

    def render(self, task):
        if self.elapsed_when_finished and task.finished:
            task_time = task.finished_time
            style = "progress.elapsed"
        else:
            task_time = self._time_remaining(task)
            style = "progress.remaining"

        if task.total is None:
            return Text("", style=style)
        if task_time is None:
            return Text("--:--" if self.compact else "-:--:--", style=style)

        minutes, seconds = divmod(int(task_time), 60)
        hours, minutes = divmod(minutes, 60)
        if self.compact and not hours:
            formatted = f"{minutes:02d}:{seconds:02d}"
        else:
            formatted = f"{hours:d}:{minutes:02d}:{seconds:02d}"
        return Text(formatted, style=style)


def _file_progress_weight(path: Path) -> int:
    """Return a stable non-zero progress weight based on file size."""
    try:
        return max(path.stat().st_size, 1)
    except OSError:
        # Let the normal processing path report inaccessible files. Giving the
        # file a minimal weight still lets the progress task reach completion.
        return 1


def _metadata_scan_progress_callback(
    *, verbose: bool, output_json: bool, force: bool, parity: bool
) -> Optional[Callable[[int], None]]:
    """Build user-facing metadata scan progress for incremental sync."""
    if not verbose or output_json or force or parity:
        return None

    print_info("Checking existing Qdrant metadata for unchanged files...")

    def report(chunks_scanned: int) -> None:
        if chunks_scanned == 1000 or chunks_scanned % 10000 == 0:
            print_info(f"  Scanned {chunks_scanned:,} existing Qdrant chunks...")

    return report


from ..cli.corpus_lock import acquire_corpus_lock
from ..cli.errors import (
    CorpusLockUnavailable,
    InvalidArgumentError,
    ResourceNotFoundError,
)
from ..cli.interaction_logger import interaction_logger
from ..cli.native_stderr import relay_native_stderr
from ..cli.output import capture_json, print_error, print_info, print_json
from ..cli.utils import create_qdrant_client
from ..config import DEFAULT_MODELS
from ..embeddings.client import (
    EMBEDDING_MODELS,
    EmbeddingClient,
    prompt_policy_model_key_for_name,
)
from ..embeddings.remote.config import RemoteEmbeddingConfigError
from ..embeddings.remote.errors import RemoteEmbeddingUnavailable
from ..embeddings.remote.routing import configure_remote_embedding
from ..fulltext.backend import MeiliTextBackend
from ..fulltext.client import FullTextClient
from ..indexing.collection_metadata import (
    METADATA_PAYLOAD_KEY,
    backfill_embedding_prompt_policy,
    file_manifests_ready,
    get_collection_metadata,
    get_collection_type,
    metadata_exclusion_filter,
    prompt_policy_can_be_backfilled,
    prompt_policy_issues,
    text_backend_of,
    update_collection_metadata,
    user_point_count,
)
from ..indexing.common.multiprocessing import create_process_pool
from ..indexing.common.sync import (
    MetadataBasedSync,
    compute_quick_hash,
)
from ..indexing.common.sync import (
    build_quality_manifest as _build_quality_manifest,
)
from ..indexing.common.text_source import (
    MARKDOWN_EXTENSIONS,
    is_compressed,
    logical_suffix,
    read_text_source,
)
from ..indexing.dual_indexer import DualIndexer
from ..indexing.git_metadata_sync import GitMetadataSync
from ..indexing.qdrant_batching import upsert_in_batches
from ..indexing.git_operations import GitProjectDiscovery, apply_git_metadata
from ..retrieval.hits import SOURCE_ROOTS_FIELD
from ..schema.document import (
    DualIndexDocument,
    persisted_metadata_fields,
    qdrant_payload_to_meilisearch_doc,
)
from ..utils.formatting import format_size
from .corpus_defaults import DEFAULT_MODELS_BY_CORPUS_TYPE

console = Console()


def _report_embedding_backend(embedding_client, model_names, verbose, output_json):
    """Expose capability selection without changing machine-readable output."""
    if not verbose or output_json:
        return
    for model_name in model_names:
        state = embedding_client.get_backend_diagnostics(model_name)
        detail = (
            f"Embedding backend: model={model_name} backend={state['backend']} "
            f"state={state['state']} device={state['device']} "
            f"evidence={state['evidence_version']} "
            f"worker_restarts={state['worker_restart_count']}"
        )
        if state.get("fallback_reason"):
            detail += f" fallback={state['fallback_reason']}"
        console.print(f"[dim]{detail}[/dim]")


def _finalize_embedding_clients(clients, model_names, verbose, output_json):
    """Report and close every client; one diagnostic/close error cannot skip another."""
    first_error = None
    for client in clients:
        try:
            _report_embedding_backend(client, model_names, verbose, output_json)
        except BaseException as exc:
            first_error = first_error or exc
        try:
            client.close()
        except BaseException as exc:
            first_error = first_error or exc
    if first_error is not None:
        raise first_error


logger = logging.getLogger(__name__)
GIT_SYNC_HEADS_FIELD = "git_sync_heads"


def _ensure_file_manifests(
    sync_manager: MetadataBasedSync,
    corpus: str,
    corpus_type: str,
    *,
    dry_run: bool,
    verbose: bool,
    output_json: bool,
) -> int:
    """Backfill the authoritative file manifest before incremental sync."""
    if dry_run or file_manifests_ready(sync_manager.qdrant, corpus):
        return 0

    if verbose and not output_json:
        print_info(f"Migrating legacy {corpus_type} metadata to file manifests...")

    def report_progress(chunks_scanned: int) -> None:
        if verbose and not output_json and (chunks_scanned == 100 or chunks_scanned % 10000 == 0):
            print_info(f"  Manifest migration scanned {chunks_scanned:,} legacy chunks...")

    migrated = sync_manager.backfill_file_manifests(
        corpus,
        progress_callback=report_progress,
    )
    if verbose and not output_json:
        print_info(f"File manifest migration complete: {migrated:,} files")
    return migrated


def _upsert_file_manifest(
    sync_manager: MetadataBasedSync,
    corpus: str,
    corpus_type: str,
    file_path: Path,
    quick_hash: str,
    *,
    file_hash: str,
    chunk_count: int,
    quality_manifest: Optional[Dict[str, Any]] = None,
) -> None:
    """Publish a file manifest only after its chunks are durable."""
    metadata = {
        "file_hash": file_hash,
        "chunk_count": chunk_count,
        "file_size": file_path.stat().st_size,
        "store_type": corpus_type,
    }
    from ..indexing.policy import build_indexing_policy

    metadata["indexing_policy"] = (
        quality_manifest.get("indexing_policy") if isinstance(quality_manifest, dict) else None
    ) or build_indexing_policy(corpus_type)
    if quality_manifest is not None:
        metadata["quality_manifest"] = quality_manifest
    sync_manager.upsert_file_manifest(
        corpus,
        str(file_path.absolute()),
        quick_hash,
        **metadata,
    )


def _rename_file_manifests(
    sync_manager: MetadataBasedSync,
    corpus: str,
    corpus_type: str,
    renames: List[Tuple[str, str]],
) -> None:
    """Move deterministic manifests after both indexes confirm a rename."""
    snapshot = sync_manager.get_file_manifest_snapshot(corpus) if corpus_type == "pdf" else {}
    rename_map = dict(renames)
    for old_path, new_path in renames:
        new_file = Path(new_path)
        sync_manager.copy_file_manifest(
            corpus,
            old_path,
            new_path,
            compute_quick_hash(new_file),
            delete_source=True,
            file_size=new_file.stat().st_size,
            store_type=corpus_type,
        )

    # PDF aliases all point at one searchable canonical source. When that
    # canonical source moves, repoint only its PDF alias manifests; an alias-
    # only rename preserves the canonical pointer copied above.
    if corpus_type != "pdf":
        return
    for old_path, new_path in renames:
        old_absolute = str(Path(old_path).absolute())
        payload = snapshot.get(old_absolute, {})
        old_canonical = payload.get("canonical_path") or old_absolute
        if old_canonical != old_absolute:
            continue
        file_hash = payload.get("file_hash")
        for path, alias_payload in snapshot.items():
            if path == old_absolute or alias_payload.get("file_hash") != file_hash:
                continue
            live_path = rename_map.get(path, path)
            sync_manager.set_file_manifest_canonical_path(corpus, live_path, new_path)


def _delete_file_manifests(
    sync_manager: MetadataBasedSync,
    corpus: str,
    corpus_type: str,
    paths: List[str],
) -> None:
    """Remove manifests alongside their chunk lifecycle."""
    for path in paths:
        sync_manager.delete_file_manifest(corpus, path)


def _meili_has_documents_for_path(meili: FullTextClient, corpus: str, file_path: str) -> bool:
    """Read back whether MeiliSearch still exposes documents for ``file_path``."""
    return MeiliTextBackend(meili).has_file(corpus, file_path)


def _delete_text_documents(meili: Optional[FullTextClient], corpus: str, paths: List[str]) -> None:
    """Delete the files' documents from a meili corpus's text backend.

    A qdrant corpus (``meili`` None) keeps its text in the chunk points the
    caller deletes from Qdrant, so there is nothing more to delete (RDR-027 Q7).
    """
    if meili is not None:
        MeiliTextBackend(meili).delete_files(corpus, paths)


def _rollback_pdf_canonical_promotion(
    qdrant,
    meili,
    sync_manager: MetadataBasedSync,
    corpus: str,
    old_path: str,
    new_path: str,
    repointed_paths: List[str],
) -> None:
    """Best-effort rollback while the old canonical manifest still exists."""
    rollback_errors: List[str] = []
    for path in reversed(repointed_paths):
        try:
            sync_manager.set_file_manifest_canonical_path(corpus, path, old_path)
        except Exception as exc:
            rollback_errors.append(f"manifest {path}: {exc}")

    try:
        qdrant_restored = sync_manager.handle_renames(
            corpus, _rename_tuples_with_metadata([(new_path, old_path)])
        )
    except Exception as exc:
        qdrant_restored = 0
        rollback_errors.append(f"Qdrant: {exc}")
    # If Qdrant rolled back, look up the stable point IDs at old_path. If it
    # did not, the IDs are still discoverable at new_path.
    lookup_path = old_path if qdrant_restored == 1 else new_path
    try:
        _, confirmed = _handle_renames_meili(
            [(lookup_path, old_path)],
            qdrant,
            meili,
            corpus,
        )
    except Exception as exc:
        confirmed = []
        rollback_errors.append(f"MeiliSearch: {exc}")
    if qdrant_restored != 1:
        rollback_errors.append("Qdrant rename was not confirmed")
    if (lookup_path, old_path) not in confirmed:
        rollback_errors.append("MeiliSearch rename was not confirmed")
    if rollback_errors:
        raise RuntimeError(
            f"Failed to roll back canonical PDF promotion: {old_path} -> {new_path}; "
            + "; ".join(rollback_errors)
        )


def _promote_pdf_canonical(
    qdrant,
    meili,
    sync_manager: MetadataBasedSync,
    corpus: str,
    old_path: str,
    new_path: str,
    group_paths: List[str],
) -> None:
    """Promote a live PDF alias without deleting its shared searchable chunks."""
    _, confirmed = _handle_renames_meili([(old_path, new_path)], qdrant, meili, corpus)
    if (old_path, new_path) not in confirmed:
        raise RuntimeError(f"Failed to promote PDF alias in MeiliSearch: {old_path}")

    renamed = sync_manager.handle_renames(
        corpus, _rename_tuples_with_metadata([(old_path, new_path)])
    )
    if renamed != 1:
        # A failed response can be ambiguous after a server-side commit. Read
        # the actual path state before choosing the matching rollback route.
        if sync_manager.has_chunks_for_file_path(corpus, new_path):
            _rollback_pdf_canonical_promotion(
                qdrant, meili, sync_manager, corpus, old_path, new_path, []
            )
        else:
            _, rolled_back = _handle_renames_meili([(old_path, old_path)], qdrant, meili, corpus)
            if (old_path, old_path) not in rolled_back:
                raise RuntimeError(
                    f"Failed to promote or roll back canonical PDF alias: {old_path}"
                )
        raise RuntimeError(f"Failed to promote PDF alias in Qdrant: {old_path}")

    repointed_paths: List[str] = []
    try:
        if (
            sync_manager.has_chunks_for_file_path(corpus, old_path)
            or not sync_manager.has_chunks_for_file_path(corpus, new_path)
            or (
                meili is not None
                and (
                    _meili_has_documents_for_path(meili, corpus, old_path)
                    or not _meili_has_documents_for_path(meili, corpus, new_path)
                )
            )
        ):
            raise RuntimeError(
                f"Canonical PDF promotion read-back verification failed: {old_path} -> {new_path}"
            )

        for path in sorted(set(group_paths) - {old_path}):
            repointed_paths.append(path)
            sync_manager.set_file_manifest_canonical_path(corpus, path, new_path)

        manifests = sync_manager.get_file_manifest_snapshot(corpus)
        if any(
            manifests.get(path, {}).get("canonical_path") != new_path for path in repointed_paths
        ):
            raise RuntimeError(
                f"Canonical PDF manifest read-back verification failed: {old_path} -> {new_path}"
            )

    except Exception:
        _rollback_pdf_canonical_promotion(
            qdrant,
            meili,
            sync_manager,
            corpus,
            old_path,
            new_path,
            repointed_paths,
        )
        raise

    # The only destructive step is last, after both indexes and every live
    # alias manifest have been read back at the new canonical path. If the
    # delete response is ambiguous, inspect state before deciding to roll back.
    try:
        sync_manager.delete_file_manifest(corpus, old_path)
    except Exception:
        manifests = sync_manager.get_file_manifest_snapshot(corpus)
        if old_path not in manifests:
            return
        _rollback_pdf_canonical_promotion(
            qdrant,
            meili,
            sync_manager,
            corpus,
            old_path,
            new_path,
            repointed_paths,
        )
        raise

    manifests = sync_manager.get_file_manifest_snapshot(corpus)
    if old_path in manifests:
        _rollback_pdf_canonical_promotion(
            qdrant,
            meili,
            sync_manager,
            corpus,
            old_path,
            new_path,
            repointed_paths,
        )
        raise RuntimeError(f"Canonical PDF manifest deletion read-back failed: {old_path}")


def _remove_pdf_alias_paths(
    qdrant,
    meili,
    sync_manager: MetadataBasedSync,
    corpus: str,
    paths: List[str],
) -> Tuple[int, List[str]]:
    """Remove PDF aliases safely and return paths needing ordinary deletion."""
    manifests = sync_manager.get_file_manifest_snapshot(corpus)
    requested = set(paths)
    groups: Dict[str, Set[str]] = {}
    ordinary: Set[str] = set()

    for path in requested:
        file_hash = manifests.get(path, {}).get("file_hash")
        if not file_hash:
            ordinary.add(path)
            continue
        groups.setdefault(file_hash, set()).add(path)

    removed = 0
    for file_hash, requested_group in sorted(groups.items()):
        all_group_paths = {
            path for path, payload in manifests.items() if payload.get("file_hash") == file_hash
        }
        canonical_paths = {
            payload.get("canonical_path") or path
            for path, payload in manifests.items()
            if path in all_group_paths
        }
        canonical_path = sorted(canonical_paths)[0]
        live_paths = sorted(path for path in all_group_paths - requested if Path(path).exists())

        if canonical_path in requested_group and live_paths:
            _promote_pdf_canonical(
                qdrant,
                meili,
                sync_manager,
                corpus,
                canonical_path,
                live_paths[0],
                live_paths,
            )
            removed += 1

        for path in sorted(requested_group - {canonical_path}):
            if live_paths or (canonical_path not in requested and Path(canonical_path).exists()):
                sync_manager.remove_alternate_path(corpus, file_hash, path)
                sync_manager.delete_file_manifest(corpus, path)
                removed += 1
            else:
                remaining = sync_manager.remove_alternate_path(corpus, file_hash, path)
                if remaining is None:
                    ordinary.add(path)
                elif remaining == 0:
                    # Chunks still exist, but no physical alias remains. Remove
                    # the alias manifest now and route the searchable canonical
                    # path through ordinary dual-index deletion.
                    sync_manager.delete_file_manifest(corpus, path)
                    ordinary.add(canonical_path)
                else:
                    sync_manager.delete_file_manifest(corpus, path)
                    removed += 1

        if canonical_path in requested_group and not live_paths:
            ordinary.add(canonical_path)

    return removed, sorted(ordinary)


def _remove_indexed_paths(
    qdrant,
    meili,
    sync_manager: MetadataBasedSync,
    corpus: str,
    corpus_type: str,
    paths: List[str],
) -> int:
    """Drop `paths` from Qdrant, a meili corpus's MeiliSearch, and the manifest store.

    Shared by --parity stale cleanup and by --changed-since, which learns
    about deletions from git rather than by scanning for missing files.

    Returns the number of paths removed.
    """
    if not paths:
        return 0

    from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

    removed = 0
    if corpus_type == "pdf":
        removed, paths = _remove_pdf_alias_paths(qdrant, meili, sync_manager, corpus, paths)
        if not paths:
            return removed

    _delete_text_documents(meili, corpus, paths)
    for path in paths:
        qdrant.delete(
            collection_name=corpus,
            points_selector=FilterSelector(
                filter=Filter(must=[FieldCondition(key="file_path", match=MatchValue(value=path))])
            ),
        )
    _delete_file_manifests(sync_manager, corpus, corpus_type, paths)
    return removed + len(paths)


def _sync_source_roots(
    dir_paths: List[Path],
    corpus_type: Optional[str],
    *git_root_lists: List[str],
) -> List[str]:
    """The cite roots a sync records (RDR-026 Q4): each resolved directory
    argument, plus each git toplevel discovered for a code corpus."""
    roots = [str(path) for path in dir_paths]
    if corpus_type == "code":
        for git_roots in git_root_lists:
            roots.extend(str(root) for root in git_roots)
    return list(dict.fromkeys(roots))


def _stamp_last_sync_metadata(qdrant, corpus: str, source_roots: List[str] = ()) -> None:
    """Record that a non-dry-run corpus sync completed successfully.

    Also merges this sync's ``source_roots`` after the ones already recorded,
    so a corpus synced from several places keeps every root its cites strip.
    """
    try:
        updates: Dict[str, Any] = {"last_sync": datetime.now(timezone.utc).isoformat()}
        if source_roots:
            recorded = get_collection_metadata(qdrant, corpus).get(SOURCE_ROOTS_FIELD)
            recorded = (
                [r for r in recorded if isinstance(r, str)] if isinstance(recorded, list) else []
            )
            merged = list(dict.fromkeys([*recorded, *source_roots]))
            if merged != recorded:
                updates[SOURCE_ROOTS_FIELD] = merged
        update_collection_metadata(qdrant, corpus, **updates)
    except Exception as e:
        logger.warning("Failed to update last sync metadata for %s: %s", corpus, e)


def _repo_has_tracked_changes(git_root: str) -> bool:
    """Return true unless the repository is provably clean for tracked files."""
    try:
        import git

        return git.Repo(git_root).is_dirty(untracked_files=False)
    except Exception as e:
        logger.warning("Could not inspect git status for %s: %s", git_root, e)
        return True


def _automatic_git_skip_roots(
    git_roots: List[str], metadata: Dict[str, Any]
) -> Tuple[Set[str], Dict[str, str]]:
    """Select clean repositories whose last successful sync was at current HEAD.

    The returned HEAD map contains every clean repository inspected and can be
    persisted only after the surrounding full sync completes successfully.
    """
    stored_heads = metadata.get(GIT_SYNC_HEADS_FIELD, {})
    if not isinstance(stored_heads, dict):
        stored_heads = {}

    discovery = GitProjectDiscovery()
    skip_roots: Set[str] = set()
    clean_heads: Dict[str, str] = {}
    for git_root in git_roots:
        meta = discovery.extract_metadata(git_root)
        if meta is None or _repo_has_tracked_changes(git_root):
            continue
        clean_heads[meta.identifier] = meta.commit_hash
        if stored_heads.get(meta.identifier) == meta.commit_hash:
            skip_roots.add(git_root)
    return skip_roots, clean_heads


def _automatic_git_fast_path_enabled(
    *,
    corpus_type: str,
    dir_paths: List[Path],
    single_files: List[Path],
    from_file: Optional[str],
    file_types: Optional[str],
    force: bool,
    parity: bool,
    repair: bool,
    git_update: bool,
    git_version: bool,
    dry_run: bool,
) -> bool:
    """Return whether this invocation is a complete default code-directory sync."""
    return bool(
        corpus_type == "code"
        and dir_paths
        and not single_files
        and not from_file
        and not file_types
        and not force
        and not parity
        and not repair
        and not git_update
        and not git_version
        and not dry_run
    )


def _stamp_git_sync_heads(
    qdrant,
    corpus: str,
    original_metadata: Dict[str, Any],
    git_roots: List[str],
    clean_heads: Dict[str, str],
) -> None:
    """Record clean HEADs after a successful, complete directory sync."""
    stored_heads = original_metadata.get(GIT_SYNC_HEADS_FIELD, {})
    merged_heads = dict(stored_heads) if isinstance(stored_heads, dict) else {}

    # Remove stale stamps for every repository in this sync's scope, including
    # dirty repositories. A later clean run must process them before skipping.
    discovery = GitProjectDiscovery()
    for git_root in git_roots:
        meta = discovery.extract_metadata(git_root)
        if meta is not None:
            merged_heads.pop(meta.identifier, None)
    merged_heads.update(clean_heads)
    update_collection_metadata(qdrant, corpus, **{GIT_SYNC_HEADS_FIELD: merged_heads})


def _raise_if_sync_failures(
    files_failed: int,
    meili_backfill_failed: int,
    qdrant_backfill_failed: int,
) -> None:
    """Prevent failed per-file work from being reported as a successful sync."""
    failed_operations = files_failed + meili_backfill_failed + qdrant_backfill_failed
    if failed_operations:
        raise RuntimeError(
            "Sync failed: "
            f"{files_failed} file(s) failed, "
            f"{meili_backfill_failed} MeiliSearch backfill(s) failed, "
            f"{qdrant_backfill_failed} Qdrant backfill(s) failed. "
            "See the warnings above for the specific files and causes. "
            "This corpus is now partially indexed, and a partially indexed "
            "repo may be skipped by --git-update change detection until the "
            "underlying failures are resolved."
        )


def _stamp_full_directory_count_metadata(
    qdrant,
    corpus: str,
    corpus_type: str,
    all_discovered_paths: set[str],
    discovered_git_roots: list[str],
    files_failed: int,
) -> None:
    """Persist exact list-view counters when a full directory sync succeeded."""
    if files_failed:
        return
    if corpus_type not in {"code", "markdown", "pdf"}:
        return

    count_metadata: dict[str, Any] = {
        "item_count": len(all_discovered_paths),
        "item_unit": "files" if corpus_type == "markdown" else "documents",
        "count_source": "sync",
        "counts_updated_at": datetime.now(timezone.utc).isoformat(),
    }
    if corpus_type == "code":
        repo_roots = set(discovered_git_roots)
        if not repo_roots:
            repo_roots = {
                root
                for path in all_discovered_paths
                if (root := _find_git_root(Path(path))) is not None
            }
        count_metadata.update(
            {
                "item_count": len(repo_roots) if repo_roots else len(all_discovered_paths),
                "item_unit": "repositories",
                "file_count": len(all_discovered_paths),
                "file_unit": "source files",
            }
        )

    try:
        update_collection_metadata(qdrant, corpus, **count_metadata)
    except Exception as e:
        logger.warning("Failed to update count metadata for %s: %s", corpus, e)


def _stamp_repaired_count_metadata(corpus: str) -> None:
    """Persist list-view counters after a repair, counted from the index.

    Listing is read-only (RDR-026 Q10), so the commands that change a corpus
    stamp its counts: full directory sync from the files it walked, and
    repair, which walks no directory, from bounded Qdrant facets (an exact
    scroll when a facet caps), with paths counted from the file manifests
    when they are authoritative, so chunkless paths (duplicate-PDF aliases,
    empty files) count as sync counts them. The keys match the sync stamp, with
    ``count_source: repair``. A failure only logs: repair's work stands.
    """
    # Resolved at call time so a caller that patches the factory controls it.
    from ..cli.utils import create_qdrant_client as make_qdrant_client
    from ..retrieval.corpora import count_corpus_items

    try:
        qdrant = make_qdrant_client()
        corpus_type = get_collection_type(qdrant, corpus)
        # A path can have a manifest but no chunks (a duplicate PDF's alias,
        # an empty file), which chunk facets miss. Manifests hold one entry per
        # physical path, as full sync counts the paths it walked; code keeps
        # its repository count from the facets.
        path_count = None
        if file_manifests_ready(qdrant, corpus):
            path_count = len(MetadataBasedSync(qdrant).get_file_manifest_snapshot(corpus))
        if path_count is not None and corpus_type in {"pdf", "markdown"}:
            counts = {
                "item_count": path_count,
                "item_unit": "files" if corpus_type == "markdown" else "documents",
            }
        else:
            counts = count_corpus_items(qdrant, corpus, corpus_type)
            if path_count is not None and corpus_type == "code":
                counts["file_count"] = path_count
        if counts["item_count"] is None:
            return
        update_collection_metadata(
            qdrant,
            corpus,
            item_count=counts["item_count"],
            item_unit=counts["item_unit"],
            file_count=counts["file_count"] if corpus_type == "code" else None,
            file_unit=counts["file_unit"] if corpus_type == "code" else None,
            count_source="repair",
            counts_updated_at=datetime.now(timezone.utc).isoformat(),
        )
    except Exception as e:
        logger.warning("Failed to update count metadata for %s: %s", corpus, e)


def _stale_policy_error(policy_issues: list[str], action: str) -> str:
    return (
        f"Collection embedding policy is stale before {action}: "
        + "; ".join(policy_issues)
        + ". Run a full directory sync with --force to reindex and recertify "
        "the corpus before incremental sync or backfill."
    )


def _maybe_backfill_legacy_prompt_policy(
    qdrant,
    corpus: str,
    corpus_type: str,
    model_list: list[str],
    metadata: dict,
    output_json: bool,
) -> tuple[dict, list[str]]:
    """Stamp missing prompt-policy metadata for legacy valid corpora."""
    policy_issues = [
        issue for model_name in model_list for issue in prompt_policy_issues(metadata, model_name)
    ]
    if not policy_issues:
        return metadata, []
    if not prompt_policy_can_be_backfilled(metadata, model_list):
        return metadata, policy_issues

    metadata = backfill_embedding_prompt_policy(
        qdrant,
        corpus,
        corpus_type,
        ",".join(model_list),
    )
    if not output_json:
        print_info("Backfilled legacy embedding prompt-policy metadata (no documents reindexed)")
    return metadata, []


# Default patterns for files to exclude from indexing
# These are typically generated, minified, or machine-readable files
# that don't benefit from semantic search

# Filename patterns (matched against file name only)
DEFAULT_EXCLUDE_FILE_PATTERNS = {
    # Minified JavaScript (poor search quality, can cause memory issues)
    "*.min.js",
    "*.min.css",
    "*-min.js",
    "*-min.css",
    # Search index files (machine-generated JSON)
    "*-search-index.js",
    "*-search-index.json",
    "search-index.js",
    "search-index.json",
    # Bundle outputs
    "*.bundle.js",
    "*.bundle.css",
    "*-bundle.js",
    "*-bundle.css",
    # Source maps
    "*.map",
    "*.js.map",
    "*.css.map",
    # Generated code files (poor search quality, can cause memory issues)
    "*_generated.go",  # Kubernetes/OpenAPI generated Go
    "*.generated.go",  # Alternative Go generated pattern
    "zz_generated_*.go",  # Kubernetes controller-gen output (underscore)
    "zz_generated.*.go",  # Kubernetes controller-gen output (dot, e.g., zz_generated.deepcopy.go)
    "*_generated.py",  # Generated Python
    "*.pb.go",  # Protocol buffer generated Go
    "*_pb2.py",  # Protocol buffer generated Python
    "*_pb2_grpc.py",  # gRPC generated Python
    "*.gen.go",  # Code generators
    "*.gen.ts",  # TypeScript generated
    "generated.ts",  # Common generated filename
    "generated.js",  # Common generated filename
}


def _corpus_extension(path: Path) -> str:
    """Return the extension to validate a single file against.

    ``Path("a.md.zst").suffix`` is ``".zst"``, which no corpus allowlist
    contains.  Compressed sources are allowlisted by their full double
    extension (".md.zst"), so return that when the file carries a known
    compression suffix and falls back to the logical extension otherwise
    (kata t88p).
    """
    if is_compressed(path):
        inner = logical_suffix(path)
        # A bare `archive.zst` has no logical extension underneath, so
        # logical_suffix returns ".zst" itself.  Concatenating would report
        # ".zst.zst" in the rejection message - nonsense that obscures the
        # remedy.  The file is rejected either way; say why in real terms.
        if inner == path.suffix.lower():
            return inner
        return f"{inner}{path.suffix.lower()}"
    return path.suffix.lower()


def _split_unsupported_files(
    files: List[Path], corpus_type: str, skip_unsupported: bool
) -> Tuple[List[Path], List[Path]]:
    """Split explicit files into those the corpus type indexes and the rest.

    A file the user names is rejected outright. Git-derived paths (the hook
    spool, `--changed-since`) name every touched file, including extensionless
    ones and dotfiles, so those callers skip the rest instead: rejecting
    fails a batch that can never succeed, and the spool retries it forever
    (kata 7g0v).
    """
    valid_extensions = SUPPORTED_EXTENSIONS_BY_TYPE.get(corpus_type, set())
    kept: List[Path] = []
    skipped: List[Path] = []
    for path in files:
        # Match on the full compressed extension first (".md.zst"), then the
        # logical one, so `a.md.zst` validates as markdown even though
        # Path.suffix reports ".zst".
        ext = _corpus_extension(path)
        if ext in valid_extensions:
            kept.append(path)
        elif skip_unsupported:
            skipped.append(path)
        else:
            raise InvalidArgumentError(
                f"File type '{ext}' not supported for corpus type '{corpus_type}'. "
                f"Supported extensions: {', '.join(sorted(valid_extensions))}"
            )
    return kept, skipped


# Supported file extensions per corpus type.  Used both for discovery defaults
# (when the user passes no --file-types) and for validating any extensions the
# user does provide.  Single source of truth so the two paths can't drift —
# previously the discovery default was a narrower subset, which silently
# dropped tracked YAML/MD/shell files (e.g., .github/workflows/*.yml).
SUPPORTED_EXTENSIONS_BY_TYPE: Dict[str, Set[str]] = {
    "pdf": {".pdf"},
    # Shared constant, not a local copy: this set previously drifted from the
    # discovery default and silently dropped tracked files.  It now also
    # carries the compressed twins (.md.zst) (kata t88p).
    "markdown": set(MARKDOWN_EXTENSIONS),
    "code": {
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".java",
        ".go",
        ".rs",
        ".rb",
        ".cpp",
        ".c",
        ".h",
        ".hpp",
        ".cs",
        ".swift",
        ".kt",
        ".scala",
        ".php",
        ".pl",
        ".sh",
        ".bash",
        ".zsh",
        ".ps1",
        ".lua",
        ".r",
        ".sql",
        ".graphql",
        ".proto",
        ".thrift",
        ".yaml",
        ".yml",
        ".json",
        ".xml",
        ".html",
        ".css",
        ".scss",
        ".less",
        ".vue",
        ".svelte",
    },
}


# Directory names that should be excluded entirely
# Any file under these directories will be skipped
DEFAULT_EXCLUDE_DIRECTORIES = {
    # JavaDoc/JSDoc generated files
    "javadoc",
    "jsdoc",
    "apidocs",
    # Node modules (if not already gitignored)
    "node_modules",
    # Vendor directories
    "vendor",
    # Build outputs
    "dist",
    "build",
}


def _find_git_root(path: Path) -> Optional[str]:
    """Find git root containing path, or None if not in a git repo.

    Args:
        path: Path to file or directory

    Returns:
        Absolute path to git root, or None if not in a git repo
    """
    try:
        import git

        # If path is a file (or doesn't exist), search from parent directory
        search_path = path if path.is_dir() else path.parent

        repo = git.Repo(search_path, search_parent_directories=True)
        return repo.working_tree_dir
    except (git.InvalidGitRepositoryError, git.NoSuchPathError):
        return None


def _group_paths_by_git_root(paths: List[Path]) -> Dict[Optional[str], List[Path]]:
    """Group paths by git root. Non-git paths under None key.

    Args:
        paths: List of file or directory paths

    Returns:
        Dictionary mapping git root (or None) to list of paths
    """
    groups: Dict[Optional[str], List[Path]] = {}
    for path in paths:
        root = _find_git_root(path)
        groups.setdefault(root, []).append(path)
    return groups


def _chunk_code_file_worker(
    file_path: str,
    chunk_size: int,
    chunk_overlap: int,
    hard_max_chars: Optional[int] = None,
    max_ast_size: Optional[int] = None,
) -> Tuple[str, List[Dict[str, Any]], Optional[str]]:
    """Process a single code file: read and chunk using AST.

    Module-level function for ProcessPoolExecutor pickling.

    Args:
        file_path: Path to source code file
        chunk_size: Target chunk size in tokens
        chunk_overlap: Overlap between chunks in tokens
        hard_max_chars: Absolute max chars per chunk to prevent embedding OOM.
                       Based on embedding model's max_seq_length × 2.

    Returns:
        Tuple of (file_path, list of chunk dicts, error or None)
    """
    # Lower process priority to avoid starving main process
    if os.environ.get("ARCANEUM_DISABLE_WORKER_NICE") != "1":
        try:
            if hasattr(os, "nice"):
                os.nice(10)
        except Exception:
            pass

    try:
        from ..indexing.ast_chunker import ASTCodeChunker

        # Read file
        file_p = Path(file_path)
        if not file_p.is_file():
            return (file_path, [], f"Not a file: {file_path}")
        file_size = file_p.stat().st_size
        if file_size > _MAX_CODE_FILE_SIZE:
            return (file_path, [], f"File too large ({file_size} bytes > {_MAX_CODE_FILE_SIZE})")
        try:
            code = file_p.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            return (file_path, [], f"Read error: {e}")

        if not code.strip():
            return (file_path, [], None)

        # Determine language from extension
        ext_to_lang = {
            ".py": "python",
            ".js": "javascript",
            ".ts": "typescript",
            ".java": "java",
            ".go": "go",
            ".rs": "rust",
            ".rb": "ruby",
            ".cpp": "cpp",
            ".c": "c",
            ".h": "c",
            ".hpp": "cpp",
        }
        language = ext_to_lang.get(file_p.suffix.lower(), "unknown")

        # Large files skip tree-sitter to avoid OOM-killing the worker process;
        # generated/vendored headers routinely exceed 256 KB.
        ast_limit = max_ast_size if max_ast_size is not None else _MAX_AST_FILE_SIZE
        force_line_based = file_size > ast_limit

        # Chunk using AST with hard limit to prevent embedding OOM
        chunker = ASTCodeChunker(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap, hard_max_chars=hard_max_chars
        )
        chunks = chunker.chunk_code(file_path, code, force_line_based=force_line_based)

        # Convert to serializable dicts
        chunk_dicts = []
        for i, chunk in enumerate(chunks):
            chunk_dicts.append(
                {
                    "text": chunk.content,
                    "metadata": {
                        "file_path": file_path,
                        "filename": file_p.name,
                        "language": language,
                        "chunk_index": i,
                        "method": chunk.method,
                    },
                }
            )

        return (file_path, chunk_dicts, None)

    except Exception as e:
        return (file_path, [], str(e))


def get_meili_client() -> FullTextClient:
    """Get MeiliSearch client from environment or auto-generated key."""
    from ..paths import get_meilisearch_api_key

    url = os.environ.get("MEILISEARCH_URL", "http://localhost:7700")
    api_key = get_meilisearch_api_key()
    return FullTextClient(url, api_key)


def read_path_list(from_file: str) -> List[Path]:
    """Read paths (files or directories) from a file or stdin.

    Unlike read_file_list, this function accepts both files and directories.

    Args:
        from_file: Path to file containing list of paths (one per line),
                   or "-" to read from stdin

    Returns:
        List of Path objects (absolute paths) that exist

    Notes:
        - Empty lines and lines starting with '#' are skipped
        - Relative paths are resolved relative to current working directory
        - Non-existent paths are skipped with warning
    """
    paths = []

    # Read lines from stdin or file
    if from_file == "-":
        logger.debug("Reading path list from stdin")
        lines = sys.stdin.readlines()
    else:
        from_file_path = Path(from_file)
        if not from_file_path.exists():
            logger.error(f"Path list file not found: {from_file}")
            return []
        logger.debug(f"Reading path list from {from_file}")
        with open(from_file_path, "r") as f:
            lines = f.readlines()

    # Process each line
    for line_num, line in enumerate(lines, 1):
        line = line.strip()

        # Skip empty lines and comments
        if not line or line.startswith("#"):
            continue

        # Convert to Path and make absolute
        path = Path(line)
        if not path.is_absolute():
            path = path.absolute()

        # Check if path exists
        if not path.exists():
            logger.warning(f"Line {line_num}: Path not found, skipping: {line}")
            continue

        paths.append(path)

    logger.info(f"Read {len(paths)} valid paths from list")
    return paths


def _is_git_repo(directory: Path) -> bool:
    """Check if directory is inside a git repository."""
    try:
        import git

        git.Repo(directory, search_parent_directories=True)
        return True
    except Exception:
        return False


def _git_root_for_path(path: Path) -> Optional[str]:
    """Return the containing git root for a path, if any."""
    try:
        import git

        repo = git.Repo(str(path), search_parent_directories=True)
        return repo.working_tree_dir
    except (git.InvalidGitRepositoryError, git.NoSuchPathError):
        return None


# Extensions that may contain minified content
_MINIFIED_CHECK_EXTENSIONS = {".js", ".css"}

# Maximum line length before a file is considered minified
_MINIFIED_LINE_LENGTH_THRESHOLD = 5000

# How many bytes to read when checking for minification
_MINIFIED_CHECK_BYTES = 65536

# How many bytes to inspect when broad git-backed code discovery is enabled.
_TEXT_SNIFF_BYTES = 8192

# Maximum file size (bytes) for source code files before skipping.
# 1 MB of source code is extremely large — most real source files are <100 KB.
# Files exceeding this are almost certainly generated, vendored, or data files
# that escaped filename-pattern filtering.  Embedding them wastes GPU time and
# can trigger OOM / timeouts.  PDFs and markdown have their own size handling.
_MAX_CODE_FILE_SIZE = 1_000_000  # 1 MB

# Files exceeding this bypass tree-sitter AST parsing and use line-based
# chunking instead.  Large generated/vendored C headers can OOM-kill worker
# processes inside tree-sitter even when they are below _MAX_CODE_FILE_SIZE.
_MAX_AST_FILE_SIZE = 256_000  # 256 KB


def _is_probably_text_file(file_path: Path) -> bool:
    """Return True when a tracked file is likely useful text/code content."""
    try:
        with open(file_path, "rb") as fh:
            sample = fh.read(_TEXT_SNIFF_BYTES)
    except OSError:
        return False

    if not sample:
        return False
    if b"\x00" in sample:
        return False

    control_bytes = sum(1 for byte in sample if byte < 32 and byte not in (9, 10, 12, 13))
    return (control_bytes / len(sample)) < 0.10


def _filter_excluded_files(
    files: List[Path],
    skip_dir_prefixes: Tuple[str, ...] = ("_",),
    base_directory: Optional[Path] = None,
) -> List[Path]:
    """Filter out excluded files by name patterns, directory, and content-based minification.

    Args:
        files: List of file paths to filter
        skip_dir_prefixes: Tuple of prefixes; directories starting with any of these are skipped.
                          Empty tuple disables prefix-based skipping.
        base_directory: If provided, prefix filtering only applies to directories nested
                       within this base (i.e., the base directory itself is never filtered).

    Returns:
        Filtered list of file paths
    """
    filtered_files = []
    excluded_count = 0
    prefix_skip_count = 0
    prefix_dirs_seen: Set[str] = set()
    minified_count = 0

    for f in files:
        excluded = False

        # Check if file is in an excluded directory
        path_parts = set(f.parts)
        if path_parts & DEFAULT_EXCLUDE_DIRECTORIES:
            excluded = True
        elif skip_dir_prefixes:
            # Check if any directory component starts with a skipped prefix (not the filename itself).
            # Only check directories nested within the base_directory — the base itself
            # (which the user explicitly passed on the command line) is never filtered.
            if base_directory is not None:
                try:
                    check_parts = f.parent.relative_to(base_directory).parts
                except ValueError:
                    check_parts = f.parent.parts
            else:
                check_parts = f.parent.parts
            for part in check_parts:
                if any(part.startswith(prefix) for prefix in skip_dir_prefixes):
                    excluded = True
                    prefix_skip_count += 1
                    if part not in prefix_dirs_seen:
                        prefix_dirs_seen.add(part)
                        logger.info(f"Skipping directory with excluded prefix: {part}")
                    break
        if not excluded:
            # Check against filename patterns
            for pattern in DEFAULT_EXCLUDE_FILE_PATTERNS:
                if fnmatch.fnmatch(f.name, pattern):
                    excluded = True
                    break

        if excluded:
            excluded_count += 1
            continue

        # Content-based minification detection for JS/CSS files.
        # This reads up to _MINIFIED_CHECK_BYTES (64KB) from every .js/.css
        # file during discovery. For code corpora with thousands of JS/CSS
        # files this adds noticeable I/O before indexing starts; the check is
        # still worth it because minified files would otherwise waste far more
        # GPU time downstream. If this ever becomes a bottleneck, gate it
        # behind an opt-in flag rather than removing it.
        if f.suffix.lower() in _MINIFIED_CHECK_EXTENSIONS:
            try:
                with open(f, "r", encoding="utf-8", errors="replace") as fh:
                    head = fh.read(_MINIFIED_CHECK_BYTES)
                if head:
                    longest_line = max(len(line) for line in head.split("\n"))
                    if longest_line > _MINIFIED_LINE_LENGTH_THRESHOLD:
                        logger.info(
                            f"Skipping likely minified file {f.name} (longest line: {longest_line} chars)"
                        )
                        minified_count += 1
                        continue
            except OSError:
                pass  # If we can't read it, let downstream handle the error

        filtered_files.append(f)

    if excluded_count > 0:
        logger.info(f"Excluded {excluded_count} files matching exclusion patterns")
    if prefix_skip_count > 0:
        logger.info(
            f"Excluded {prefix_skip_count} files in {len(prefix_dirs_seen)} prefix-matched director{'y' if len(prefix_dirs_seen) == 1 else 'ies'}: {', '.join(sorted(prefix_dirs_seen))}"
        )
    if minified_count > 0:
        logger.info(
            f"Excluded {minified_count} files detected as minified (line > {_MINIFIED_LINE_LENGTH_THRESHOLD} chars)"
        )

    return filtered_files


#: Supported index orderings for ``--order`` / ``order_files``.
FILE_ORDERS = ("path", "newest", "oldest")


def order_files(files: List[Path], order: str = "path") -> List[Path]:
    """Return ``files`` in the requested index order.

    Ordering controls only *when* a file is indexed within a sync, never
    whether it is indexed or how it later ranks in search.  ``newest`` is
    useful when recent content matters most and a long sync may be
    interrupted: the valuable files land first.

    Every order is total and deterministic.  ``newest``/``oldest`` break
    mtime ties on path so repeated runs over an unchanged tree produce an
    identical sequence.  A file that disappears between discovery and
    ordering sorts last rather than aborting the sync.

    Args:
        files: Paths to order (not mutated)
        order: One of ``FILE_ORDERS`` — ``path`` (lexicographic, the
               default), ``newest`` (most recently modified first), or
               ``oldest`` (least recently modified first)

    Returns:
        A new list of Paths in the requested order

    Raises:
        ValueError: If ``order`` is not one of ``FILE_ORDERS``
    """
    if order not in FILE_ORDERS:
        raise ValueError(f"Unknown file order {order!r}; expected one of {', '.join(FILE_ORDERS)}")

    if order == "path":
        return sorted(files)

    def mtime_key(path: Path) -> float:
        """mtime, with vanished files sorted last in either direction."""
        try:
            return path.stat().st_mtime
        except OSError:
            return float("-inf") if order == "newest" else float("inf")

    # Sort on path first so the stable mtime sort leaves ties in path order.
    by_path = sorted(files)
    return sorted(by_path, key=mtime_key, reverse=(order == "newest"))


class PendingPhase(str, Enum):
    """Why a file is still pending when a ``--order newest`` sync resumes."""

    #: Written after the newest file the last run indexed — it appeared while
    #: that run was working, or in the time since it stopped.
    ARRIVED = "arrived"
    #: Inside the mtime range the last run already covered, but never indexed:
    #: written mid-run, or skipped when the run died partway through.
    COVERED = "covered"
    #: Below everything the last run reached — the true backlog.
    BACKLOG = "backlog"


class PendingSegment:
    """One contiguous run of pending files sharing a :class:`PendingPhase`."""

    __slots__ = ("files", "phase", "weight")

    def __init__(self, files: List[Path], phase: PendingPhase, weight: int):
        self.files = files
        self.phase = phase
        self.weight = weight

    def __repr__(self) -> str:
        return f"<PendingSegment {self.phase.value} files={len(self.files)} weight={self.weight}>"


def segment_pending_by_phase(
    pending: List[Path], already_indexed: List[Path]
) -> List[PendingSegment]:
    """Group pending files by why they are still pending.

    The already-indexed mtimes span a range: the oldest and newest files the
    previous run touched.  That range is the useful reference, not any single
    cutoff.  A pending file above it arrived after the run's newest file; one
    below it was never reached; one inside it was written or skipped while the
    run was in flight.

    Classifying against the range — rather than counting every indexed mtime as
    a stopping point — is what keeps the display honest on a corpus that is
    being appended to while it syncs.  Such a corpus leaves a heavily
    non-contiguous indexed set, which per-boundary gap counting shatters into
    dozens of meaningless segments.

    Segmentation classifies only.  It never reorders ``pending``, and a file
    that cannot be stat'd stays with the segment in progress rather than
    aborting the sync.

    Args:
        pending: Files this sync will index, in index order (not mutated)
        already_indexed: Files change detection resolved as already indexed

    Returns:
        Segments covering ``pending`` in order; empty when ``pending`` is empty
    """
    if not pending:
        return []

    def mtime_or_none(path: Path) -> Optional[float]:
        try:
            return path.stat().st_mtime
        except OSError:
            return None

    indexed_mtimes = [m for m in (mtime_or_none(p) for p in already_indexed) if m is not None]
    newest_indexed = max(indexed_mtimes) if indexed_mtimes else None
    oldest_indexed = min(indexed_mtimes) if indexed_mtimes else None

    def classify(mtime: float) -> PendingPhase:
        if newest_indexed is None:
            # Nothing indexed: there is no prior run to have missed anything.
            return PendingPhase.ARRIVED
        if mtime > newest_indexed:
            return PendingPhase.ARRIVED
        if mtime >= oldest_indexed:
            return PendingPhase.COVERED
        return PendingPhase.BACKLOG

    segments: List[PendingSegment] = []
    current: List[Path] = []
    current_weight = 0
    current_phase: Optional[PendingPhase] = None

    for path in pending:
        mtime = mtime_or_none(path)
        # A file with no mtime carries no phase information; keep it with the
        # run in progress instead of guessing where it belongs.
        if mtime is not None:
            phase = classify(mtime)
            if current_phase is None:
                current_phase = phase
            elif phase is not current_phase:
                segments.append(PendingSegment(current, current_phase, current_weight))
                current, current_weight = [], 0
                current_phase = phase

        current.append(path)
        current_weight += _file_progress_weight(path)

    if current:
        segments.append(
            PendingSegment(current, current_phase or PendingPhase.ARRIVED, current_weight)
        )
    return segments


#: Display wording per phase — states the reason a file is pending, not its age.
_PHASE_WORDING = {
    PendingPhase.ARRIVED: "New since last sync",
    PendingPhase.COVERED: "Missed by last sync",
    PendingPhase.BACKLOG: "Older backlog",
}


def phase_label(segment: PendingSegment) -> str:
    """Render a segment as a standalone phase label with its file count."""
    count = len(segment.files)
    noun = "file" if count == 1 else "files"
    return f"{_PHASE_WORDING[segment.phase]} ({count} {noun})"


def phase_progress_label(segment: PendingSegment, done: int) -> str:
    """Render the in-flight phase label, showing position within the phase.

    ``done`` is how many of the segment's files have been started, 1-based, so
    the reader can see the phase drain toward completion.
    """
    return f"{_PHASE_WORDING[segment.phase]} {done}/{len(segment.files)}"


def discover_files(
    directory: Path,
    file_types: Optional[str],
    corpus_type: str,
    skip_dir_prefixes: Tuple[str, ...] = ("_",),
    skip_git_roots: Optional[Set[str]] = None,
    order: str = "path",
) -> Tuple[List[Path], List[str]]:
    """Discover files to index based on corpus type and file filters.

    For code corpora, git repos are treated atomically:
    - If ``directory`` is itself a git repo, ``git ls-files`` is used for that
      repo (respects .gitignore).
    - If ``directory`` is a folder of repos (not itself a git repo), every
      sub-repo found via ``GitProjectDiscovery.find_git_projects`` is processed
      with ``git ls-files`` independently.
    Repos whose root appears in ``skip_git_roots`` are excluded entirely.

    For markdown and pdf corpora the filesystem is scanned directly (rglob) so
    untracked research notes and downloaded documents are still discovered.

    Note: ``skip_dir_prefixes`` (default ``('_',)``) is bypassed for files
    sourced from ``git ls-files``.  Git is the source of truth for what belongs
    to a repo, so tracked dotfiles and underscore-prefixed paths (e.g.,
    ``.github/workflows/*``) are always included in code corpora.

    Args:
        directory: Directory to scan
        file_types: Comma-separated file extensions (e.g., ".py,.js")
        corpus_type: Type of corpus (pdf, code, markdown)
        skip_dir_prefixes: Tuple of prefixes; directories starting with any are
                          skipped.  Empty tuple disables prefix-based skipping.
                          Ignored for git-tracked files in code corpora.
        skip_git_roots: Set of git-root paths (str) to exclude entirely (used
                       by --git-update / --git-version).  Only meaningful for
                       code corpora.
        order: Index order for the returned files — see ``order_files``.
               Defaults to ``path`` (lexicographic).

    Returns:
        Tuple of (files, git_roots) where:
        - files: list of Path objects to index, in ``order``
        - git_roots: list of git root paths (str) discovered; empty for non-code
    """
    # Determine extensions to look for. For git-backed code corpora, the
    # no-flag default is intentionally broad: git decides what belongs to the
    # repo, then we discard binary/generated/vendor files. Passing --file-types
    # still narrows discovery to the requested suffixes.
    broad_git_code_discovery = corpus_type == "code" and not file_types
    if file_types:
        extensions = set(ext.strip().lower() for ext in file_types.split(","))
        # Ensure extensions start with '.'
        extensions = set(e if e.startswith(".") else f".{e}" for e in extensions)
    else:
        extensions = set(SUPPORTED_EXTENSIONS_BY_TYPE.get(corpus_type, set()))

    if not extensions and not broad_git_code_discovery:
        logger.warning(f"No file extensions defined for corpus type: {corpus_type}")
        return [], []

    skip_roots = skip_git_roots or set()
    files: List[Path] = []
    git_tracked_files: List[Path] = []
    git_roots: List[str] = []

    if corpus_type == "code":
        git_discovery = GitProjectDiscovery()
        containing_git_root = _git_root_for_path(directory)
        directory_is_git_root = (
            containing_git_root is not None
            and Path(containing_git_root).resolve() == directory.resolve()
        )
        sub_repos = [] if directory_is_git_root else git_discovery.find_git_projects(str(directory))

        if directory_is_git_root:
            # The directory itself is a git repo — treat it as a single unit.
            root = containing_git_root or str(directory.absolute())

            if root not in skip_roots:
                git_roots.append(root)
                logger.info(f"Git repository detected, using git ls-files for {root}")
                tracked = git_discovery.get_tracked_files(
                    root, None if broad_git_code_discovery else list(extensions)
                )
                # Filter to files actually under the requested directory
                dir_abs = directory.absolute()
                for fp in tracked:
                    p = Path(fp)
                    try:
                        p.relative_to(dir_abs)
                        if p.is_file():
                            git_tracked_files.append(p)
                    except ValueError:
                        pass
            else:
                logger.info(f"Skipping git repo (in skip list): {root}")
        elif sub_repos:
            # Folder-of-repos: discover every sub-repo and process each atomically.
            for root in sub_repos:
                if root in skip_roots:
                    logger.info(f"Skipping git repo (in skip list): {root}")
                    continue
                git_roots.append(root)
                logger.info(f"Found sub-repo, using git ls-files for {root}")
                tracked = git_discovery.get_tracked_files(
                    root, None if broad_git_code_discovery else list(extensions)
                )
                git_tracked_files.extend(Path(fp) for fp in tracked if Path(fp).is_file())
        elif containing_git_root:
            # Git-tracked subdirectory with no nested repos: use the containing
            # repo but keep only tracked files under the requested directory.
            root = containing_git_root
            if root not in skip_roots:
                git_roots.append(root)
                logger.info(f"Git subdirectory detected, using git ls-files for {root}")
                tracked = git_discovery.get_tracked_files(
                    root, None if broad_git_code_discovery else list(extensions)
                )
                dir_abs = directory.absolute()
                for fp in tracked:
                    p = Path(fp)
                    try:
                        p.relative_to(dir_abs)
                        if p.is_file():
                            git_tracked_files.append(p)
                    except ValueError:
                        pass
            else:
                logger.info(f"Skipping git repo (in skip list): {root}")
        else:
            # No containing repo or sub-repos found — non-git directory, fall back to rglob.
            logger.info(f"No git repos found under {directory}, falling back to rglob")
            for ext in extensions:
                files.extend(f for f in directory.rglob(f"*{ext}") if f.is_file())
    else:
        # pdf / markdown: always use rglob; git tracking is not relevant.
        for ext in extensions:
            files.extend(f for f in directory.rglob(f"*{ext}") if f.is_file())

    # Filter out excluded files (minified, generated, etc.)
    # Pass the base directory so prefix filtering only applies to nested dirs,
    # not the directory the user explicitly provided on the command line.
    files = _filter_excluded_files(
        files, skip_dir_prefixes=skip_dir_prefixes, base_directory=directory.absolute()
    )

    # Git-tracked code files bypass the dot/underscore prefix filter:
    # `git ls-files` is the source of truth for what belongs to the repo, so
    # tracked dotfiles/underscore-prefixed files (e.g., .github/, _internal/)
    # must be indexed.  Other content filters (excluded dirs, generated/minified
    # patterns) still apply because git happily tracks generated artifacts too.
    if git_tracked_files:
        git_tracked_files = _filter_excluded_files(
            git_tracked_files,
            skip_dir_prefixes=(),
            base_directory=directory.absolute(),
        )
        if broad_git_code_discovery:
            git_tracked_files = [p for p in git_tracked_files if _is_probably_text_file(p)]
        files.extend(git_tracked_files)

    return order_files(files, order), git_roots


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA256 hash of file for change detection."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]  # First 16 chars is enough


def _detect_renames(
    new_file_paths: Set[str],
    sync_manager: MetadataBasedSync,
    corpus: str,
) -> List[Tuple[str, str]]:
    """Detect renamed/moved files by matching content hashes.

    For each "new" file (not in either index), computes its content hash
    and checks if existing indexed content matches. If the old path no
    longer exists on disk, it's a rename.

    Args:
        new_file_paths: Set of absolute path strings for files not in either index
        sync_manager: MetadataBasedSync instance for Qdrant queries
        corpus: Corpus/collection name

    Returns:
        List of (old_path, new_path) tuples for detected renames
    """
    if not new_file_paths:
        return []

    try:
        indexed_paths_by_hash = sync_manager.get_indexed_paths_by_content_hash(corpus)
    except Exception as e:
        logger.warning("Skipping rename detection after manifest lookup failed: %s", e)
        return []

    missing_paths_by_hash = {
        file_hash: sorted(path for path in paths if not Path(path).exists())
        for file_hash, paths in indexed_paths_by_hash.items()
    }
    missing_paths_by_hash = {
        file_hash: paths for file_hash, paths in missing_paths_by_hash.items() if paths
    }
    if not missing_paths_by_hash:
        return []

    renames = []

    for new_path in sorted(new_file_paths):
        file_path = Path(new_path)
        if not file_path.exists():
            continue

        file_hash = compute_file_hash(file_path)
        old_paths = missing_paths_by_hash.get(file_hash)
        if not old_paths:
            continue
        old_path = old_paths.pop(0)
        if not old_paths:
            missing_paths_by_hash.pop(file_hash, None)
        renames.append((old_path, new_path))

    return renames


def _filter_rename_candidate_paths(
    paths: Set[str],
    sync_manager: MetadataBasedSync,
    corpus: str,
) -> Set[str]:
    """Keep only paths that are not already indexed at the same location."""
    indexed_paths = sync_manager._get_indexed_file_paths_set(corpus)
    if not indexed_paths:
        return paths
    return paths - indexed_paths


class PDFChunkList(list):
    """List-compatible PDF chunks carrying a file manifest even when empty."""

    def __init__(self, chunks=(), *, quality_manifest=None):
        super().__init__(chunks)
        self.quality_manifest = quality_manifest


def _file_verification_breakdown(verification_result, include_stale_policy: bool = True):
    """Compatibility wrapper for the shared file verification breakdown."""
    from ..indexing.verify import file_verification_breakdown

    return file_verification_breakdown(
        verification_result,
        include_stale_policy=include_stale_policy,
    )


def _repair_quality_baselines(verification_result) -> Dict[str, float]:
    """Map garbled files to the score a repair re-extraction must beat.

    Files already at their quality floor are excluded: they are only being
    repaired for some other defect, which a score comparison would skip.
    """
    return {
        f.file_path: f.avg_quality_score
        for f in verification_result.files
        if f.has_garbled_text and not f.recovery_exhausted
    }


def _mark_quality_floor(qdrant, corpus: str, file_path: str) -> None:
    """Record that re-extraction could not improve a garbled file's chunks.

    The verifier then reports the file as recovery-exhausted instead of
    queuing the same extraction on every repair. Re-indexing the file
    replaces its chunks and drops the marker.
    """
    from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

    qdrant.set_payload(
        collection_name=corpus,
        payload={"quality_floor": True},
        points=FilterSelector(
            filter=metadata_exclusion_filter(
                Filter(must=[FieldCondition(key="file_path", match=MatchValue(value=file_path))])
            )
        ),
        wait=True,
    )


def _handle_renames_meili(
    renames: List[Tuple[str, str]],
    qdrant,
    meili: Optional[FullTextClient],
    corpus: str,
) -> Tuple[int, List[Tuple[str, str]]]:
    """Update file_path and filename in MeiliSearch documents for renames.

    Must run BEFORE Qdrant handle_renames() since it uses the old file_path
    to find point IDs in Qdrant, then updates the corresponding MeiliSearch docs.
    A qdrant corpus (``meili`` None) writes nothing here: Qdrant's
    handle_renames() moves its text with its chunks (RDR-027 Q7).

    Args:
        renames: List of (old_path, new_path) tuples
        qdrant: Qdrant client
        meili: FullTextClient instance, or None for a qdrant corpus
        corpus: Corpus/index name

    Returns:
        Tuple of (number of chunks moved, confirmed renames)
    """
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    if not renames:
        return 0, []

    ids_by_rename: Dict[Tuple[str, str], List[str]] = {}
    alias_renames: List[Tuple[str, str]] = []

    for old_path, new_path in renames:
        # Scroll Qdrant to find all point IDs with the old file_path
        point_ids = []
        offset = None

        while True:
            points, offset = qdrant.scroll(
                collection_name=corpus,
                scroll_filter=metadata_exclusion_filter(
                    Filter(must=[FieldCondition(key="file_path", match=MatchValue(value=old_path))])
                ),
                limit=100,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )

            if not points:
                break

            point_ids.extend(str(point.id) for point in points)

            if offset is None:
                break

        if point_ids:
            ids_by_rename[(old_path, new_path)] = point_ids
            continue

        # Deduplicated PDF aliases do not have independent MeiliSearch
        # documents. Confirm them from Qdrant provenance so their metadata can
        # still be renamed without moving the canonical documents.
        alias_points, _ = qdrant.scroll(
            collection_name=corpus,
            scroll_filter=metadata_exclusion_filter(
                Filter(must=[FieldCondition(key="file_paths", match=MatchValue(value=old_path))])
            ),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        if alias_points:
            alias_renames.append((old_path, new_path))

    if not ids_by_rename:
        return 0, alias_renames

    chunk_count = sum(len(ids) for ids in ids_by_rename.values())
    if meili is None:
        return chunk_count, list(ids_by_rename.keys()) + alias_renames
    try:
        MeiliTextBackend(meili).rename(corpus, ids_by_rename)
    except Exception as e:
        logger.error(
            f"Failed to update MeiliSearch for {len(ids_by_rename)} renames "
            f"({chunk_count} chunks): {e}"
        )
        return 0, []

    return chunk_count, list(ids_by_rename.keys()) + alias_renames


def _rename_tuples_with_metadata(renames: List[Tuple[str, str]]) -> List[Tuple[str, str, Dict]]:
    """Build Qdrant rename payloads with path metadata used by the fast sync gate."""
    rename_tuples = []
    for old_path, new_path in renames:
        metadata = {"filename": Path(new_path).name}
        new_file = Path(new_path)
        if new_file.exists():
            metadata["quick_hash"] = compute_quick_hash(new_file)
        rename_tuples.append((old_path, new_path, metadata))
    return rename_tuples


def _detect_stale_paths(
    all_indexed_paths: Set[str],
    synced_directories: List[Path],
    renamed_old_paths: Set[str],
) -> List[str]:
    """Find indexed paths that no longer exist on disk within synced directories.

    Args:
        all_indexed_paths: Set of all indexed file paths (from Qdrant + MeiliSearch)
        synced_directories: List of directories being synced (for scoping)
        renamed_old_paths: Set of old paths already handled by rename detection

    Returns:
        List of stale file paths to clean up
    """
    stale_paths = []
    synced_dir_strs = [str(d.absolute()) for d in synced_directories]

    for indexed_path in sorted(all_indexed_paths):
        # Skip paths already handled by rename detection
        if indexed_path in renamed_old_paths:
            continue

        # Only clean paths within the synced directories (don't touch other scopes)
        in_scope = any(indexed_path.startswith(d) for d in synced_dir_strs)
        if not in_scope:
            continue

        # Check if the file still exists on disk
        if not Path(indexed_path).exists():
            stale_paths.append(indexed_path)

    return stale_paths


def chunk_pdf_file(
    file_path: Path, model_config: Dict[str, Any], use_ocr: bool = False
) -> List[Dict[str, Any]]:
    """Chunk a PDF file using existing PDF chunking logic.

    Args:
        file_path: Path to PDF file
        model_config: Model configuration with chunk_size, etc.
        use_ocr: Enable pymupdf4llm auto-OCR for garbled text (default: False)

    Returns:
        List of chunk dicts with 'text' and 'metadata'
    """
    from ..indexing.pdf.chunker import PDFChunker
    from ..indexing.pdf.extractor import PDFExtractor
    from ..indexing.pdf.ocr import OCREngine, merge_extracted_text_with_ocr
    from ..indexing.pdf.quality import looks_like_dropout
    from ..indexing.policy import build_indexing_policy

    # Extract text from PDF using PDFExtractor class
    extractor = PDFExtractor(use_ocr=use_ocr)
    text, metadata = extractor.extract(file_path)

    # OCR fallback: triggered for near-empty extractions (scanned/image PDFs)
    # or garbled text (corrupt font mappings, encoding failures)
    run_ocr = not text or len(text.strip()) < 100
    ocr_triggered_by = "empty" if run_ocr else None
    if not run_ocr and not use_ocr:
        from ..indexing.pdf.quality import needs_ocr as check_needs_ocr
        from ..indexing.pdf.quality import score_text

        if check_needs_ocr(text):
            logger.info(f"Garbled text detected in {file_path.name}, re-extracting with OCR")
            run_ocr = True
            ocr_triggered_by = "garbled"
        else:
            # Conservative soft-quality gate: needs_ocr() only catches hard
            # garbage (U+FFFD, no stop words). Files scoring 0.5-0.9 on
            # score_text() — mis-mapped fonts that still yield *some* English
            # — slip past needs_ocr() and get indexed as low-quality text,
            # which repair later flags. Catch the worst of them here.
            score = score_text(text)
            if score < 0.7:
                logger.info(
                    f"Low text quality in {file_path.name} "
                    f"(score {score:.2f}), re-extracting with OCR"
                )
                run_ocr = True
                ocr_triggered_by = "quality"

    if run_ocr and not use_ocr:
        # Re-extract with pymupdf4llm auto-OCR (handles garbled spans)
        metadata["ocr_triggered_by"] = ocr_triggered_by or "quality"
        try:
            ocr_extractor = PDFExtractor(use_ocr=True)
            ocr_text, ocr_metadata = ocr_extractor.extract(file_path)
            text, metadata = merge_extracted_text_with_ocr(
                text,
                metadata,
                ocr_text,
                ocr_metadata,
            )
        except Exception as e:
            metadata["ocr_attempt_failed"] = True
            logger.warning(f"OCR re-extraction failed for {file_path}: {e}")

    # Dropout fallback: the default extractor delegates to pymupdf4llm which
    # can silently OCR scanned PDFs and return only the page watermark
    # (clean text, so needs_ocr() passes). Compare against plain page.get_text()
    # when the output is implausibly small for the page count.
    page_count = metadata.get("page_count", 0) or 0
    extraction_floor = False
    if text and looks_like_dropout(text, page_count):
        try:
            fallback = PDFExtractor(markdown_conversion=False)
            alt_text, alt_metadata = fallback.extract(file_path)
            if len(alt_text) > len(text) * 2:
                logger.info(
                    f"Dropout detected in {file_path.name} "
                    f"({len(text)} chars / {page_count}p); "
                    f"using normalized extraction ({len(alt_text)} chars)"
                )
                text = alt_text
                metadata.update(alt_metadata)
                metadata["dropout_recovered"] = True
            else:
                # Bypass didn't help — mark chunks so repair doesn't loop on this file
                extraction_floor = True
                logger.info(
                    f"Dropout suspected in {file_path.name} "
                    f"({len(text)} chars / {page_count}p) but bypass yielded "
                    f"{len(alt_text)} chars; marking extraction_floor"
                )
        except Exception as e:
            logger.warning(f"Dropout fallback failed for {file_path}: {e}")

    # Final fallback: Tesseract OCR for completely empty extractions
    if not text or len(text.strip()) < 100:
        metadata["ocr_triggered_by"] = "empty"
        try:
            ocr_engine = OCREngine(language="eng")
            ocr_text, ocr_metadata = ocr_engine.process_pdf(file_path)
            text, metadata = merge_extracted_text_with_ocr(
                text,
                metadata,
                ocr_text,
                ocr_metadata,
            )
        except Exception as e:
            metadata["ocr_attempt_failed"] = True
            logger.warning(f"OCR failed for {file_path}: {e}")

    if not text or not text.strip():
        logger.warning(f"No text extracted from {file_path}")
        return PDFChunkList()

    page_count = metadata.get("page_count", page_count)

    # Create chunker and chunk the text
    chunker = PDFChunker(model_config)
    base_metadata = {
        "file_path": str(file_path),
        "filename": file_path.name,
        "page_count": page_count,
        "page_boundaries": metadata.get("page_boundaries", []),
        "extraction_method": metadata.get("extraction_method"),
        "ocr_confidence": metadata.get("ocr_confidence"),
        "ocr_language": metadata.get("ocr_language"),
        "ocr_pages_processed": metadata.get("ocr_pages_processed", 0),
        "ocr_pages_failed": metadata.get("ocr_pages_failed", 0),
        "ocr_low_confidence_word_count": metadata.get("ocr_low_confidence_word_count", 0),
        "ocr_merge_strategy": metadata.get("ocr_merge_strategy"),
        "ocr_triggered_by": metadata.get("ocr_triggered_by"),
        "ocr_attempt_failed": metadata.get("ocr_attempt_failed", False),
        "indexing_policy": build_indexing_policy("pdf", model_config),
    }
    if extraction_floor:
        base_metadata["extraction_floor"] = True
        metadata["extraction_floor"] = True

    source_hash = compute_file_hash(file_path)
    chunks = chunker.chunk(text, base_metadata)
    quality_manifest = _build_quality_manifest(
        file_path=file_path,
        corpus_type="pdf",
        source_hash=source_hash,
        chunk_count=len(chunks),
        metadata={
            **metadata,
            **base_metadata,
            "replacement_omissions": getattr(chunks, "replacement_omissions", None),
        },
    )
    for chunk in chunks:
        chunk.metadata["quality_manifest"] = quality_manifest

    return PDFChunkList(
        ({"text": c.text, "metadata": c.metadata} for c in chunks),
        quality_manifest=quality_manifest,
    )


def chunk_markdown_file(
    file_path: Path,
    chunk_size: int,
    chunk_overlap: int,
    hard_max_chars: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Chunk a markdown file using semantic markdown chunking.

    Args:
        file_path: Path to markdown file
        chunk_size: Target chunk size in tokens
        chunk_overlap: Overlap between chunks in tokens
        hard_max_chars: Absolute max chars per emitted chunk to prevent
            embedding-time truncation.

    Returns:
        List of chunk dicts with 'text' and 'metadata'
    """
    from ..indexing.markdown.chunker import SemanticMarkdownChunker

    text = read_text_source(file_path, errors="replace")
    if not text.strip():
        return []

    chunker = SemanticMarkdownChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        hard_max_chars=hard_max_chars,
    )

    base_metadata = {
        "file_path": str(file_path),
        "filename": file_path.name,
    }

    chunks = chunker.chunk(text, base_metadata)
    return [{"text": c.text, "metadata": c.metadata} for c in chunks]


def chunk_code_file(
    file_path: Path, chunk_size: int, chunk_overlap: int, hard_max_chars: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Chunk a source code file using AST-aware chunking.

    Args:
        file_path: Path to source file
        chunk_size: Target chunk size in tokens
        chunk_overlap: Overlap between chunks in tokens
        hard_max_chars: Absolute max chars per chunk to prevent embedding OOM

    Returns:
        List of chunk dicts with 'text' and 'metadata'
    """
    from ..indexing.ast_chunker import ASTCodeChunker

    text = file_path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return []

    # Determine language from extension
    ext_to_lang = {
        ".py": "python",
        ".js": "javascript",
        ".ts": "typescript",
        ".java": "java",
        ".go": "go",
        ".rs": "rust",
        ".rb": "ruby",
        ".cpp": "cpp",
        ".c": "c",
        ".h": "c",
        ".hpp": "cpp",
    }
    language = ext_to_lang.get(file_path.suffix.lower(), "unknown")

    chunker = ASTCodeChunker(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, hard_max_chars=hard_max_chars
    )

    chunks = chunker.chunk_code(str(file_path), text)

    result = []
    for i, chunk in enumerate(chunks):
        result.append(
            {
                "text": chunk.content,
                "metadata": {
                    "file_path": str(file_path),
                    "filename": file_path.name,
                    "language": language,
                    "chunk_index": i,
                    "method": chunk.method,
                },
            }
        )

    return result


def _report_deferred_policy_hint(
    deferred_policy_paths: List[str],
    *,
    include_stale_policy: bool,
    output_json: bool,
    dry_run: bool,
) -> None:
    """Report deferred policy migration outside structured and dry-run summaries."""
    if deferred_policy_paths and not include_stale_policy and not output_json and not dry_run:
        noun = "file" if len(deferred_policy_paths) == 1 else "files"
        print_info(
            f"Deferred {len(deferred_policy_paths)} unchanged {noun} with stale indexing "
            "policy; pass --include-stale-policy to migrate them"
        )


def _force_scope(
    file_count: Optional[int],
    *,
    from_index: Optional[str],
    repair: bool,
    full_directory: bool,
) -> str:
    """Name the files a forced re-index covers.

    --from-index, repair, and explicit paths force only a selection, which must
    not read as a reindex of the whole corpus.
    """
    count = "" if file_count is None else f"{file_count} "
    noun = "file" if file_count == 1 else "files"
    if from_index:
        return f"the {count}{noun} matching {from_index}"
    if repair:
        return f"the {count}{noun} flagged for repair"
    if full_directory:
        return f"all {count}{noun}"
    return f"the {count}given {noun}"


def _index_banner_lines(corpus: str, text_backend: str) -> List[str]:
    """Name the stores a sync writes, by the corpus's text backend (RDR-027 Q7).

    A qdrant corpus keeps its text in its chunk points, so naming a
    MeiliSearch index it never writes would misstate where its text lives.
    """
    if text_backend == "qdrant":
        return [
            "Indexing to:",
            f"  - Qdrant collection: {corpus} (semantic and full-text search)",
        ]
    return [
        "Dual indexing to:",
        f"  - Qdrant collection: {corpus} (semantic search)",
        f"  - MeiliSearch index: {corpus} (full-text search)",
    ]


def _resolve_from_index(
    qdrant,
    corpus: str,
    selector: str,
    *,
    dry_run: bool,
    output_json: bool,
) -> Optional[List[Path]]:
    """Resolve `--from-index` to the on-disk files to re-index.

    Returns None when the sync should stop: nothing matched, nothing matched
    is still on disk, or this is a dry run (which lists the selection).
    Files gone from disk are reported and skipped, never deleted; removal
    stays with --parity and `repair --prune-orphans`.
    """
    from ..indexing.index_selector import IndexSelectorError, select_indexed_paths

    try:
        matched = select_indexed_paths(qdrant, corpus, selector)
    except IndexSelectorError as e:
        raise InvalidArgumentError(str(e)) from e

    existing = [str(Path(p).resolve()) for p in matched if Path(p).exists()]
    missing = [p for p in matched if not Path(p).exists()]

    if not output_json:
        if missing:
            noun = "file no longer exists" if len(missing) == 1 else "files no longer exist"
            console.print(f"[yellow]⚠ {len(missing)} {noun} on disk (skipped)[/yellow]")
            for p in missing[:5]:
                console.print(f"  [dim]{p}[/dim]")
            if len(missing) > 5:
                console.print(f"  [dim]... and {len(missing) - 5} more[/dim]")
        if existing:
            console.print(f"[blue]Found {len(existing)} files matching {selector}[/blue]")
            for p in existing:
                console.print(f"  [dim]{p}[/dim]")

    if not existing:
        message = (
            f"No indexed files match {selector}"
            if not matched
            else f"No on-disk files match {selector}"
        )
        if output_json:
            print_json(
                "success",
                message,
                data={
                    "selector": selector,
                    "matched": len(matched),
                    "missing_from_disk": missing,
                    "reindexed": 0,
                },
            )
        else:
            console.print(f"[yellow]{message}[/yellow]")
        return None

    if dry_run:
        if output_json:
            print_json(
                "success",
                "Dry run complete",
                data={
                    "selector": selector,
                    "would_reindex": len(existing),
                    "files": existing,
                    "missing_from_disk": missing,
                },
            )
        else:
            console.print("[dim]Dry run: would re-index the above files[/dim]")
        return None

    return sorted(Path(p) for p in existing)


def _configure_remote_embedding(
    embed_mode: str,
    output_json: bool,
    auto_deploy: Optional[bool] = None,
    *,
    dry_run: bool = False,
) -> None:
    """Install this invocation's remote embedding routing, or exit on bad configuration.

    ``auto_deploy`` False is --no-auto-deploy; None follows remote_embedding.auto_deploy.
    A dry run changes nothing, so it does not check (wake, or deploy to) the workers.
    """
    try:
        configure_remote_embedding(
            embed_mode, auto_deploy=auto_deploy, check_workers=not dry_run
        )
    except RemoteEmbeddingConfigError as e:
        print_error(f"Invalid remote_embedding configuration: {e}", output_json)
        sys.exit(1)


def sync_directory_command(
    corpus: str,
    paths: tuple,
    from_file: Optional[str],
    models: str,
    file_types: Optional[str],
    force: bool,
    verify: bool,
    text_workers: Optional[int],
    max_embedding_batch: Optional[int],
    no_gpu: bool,
    cpu_workers: Optional[int],
    verbose: bool,
    output_json: bool,
    git_update: bool = False,
    git_version: bool = False,
    skip_dir_prefixes: Tuple[str, ...] = ("_",),
    dry_run: bool = False,
    parity: bool = False,
    repair: bool = False,
    repair_stale_policy: bool = False,
    include_stale_policy: bool = False,
    quality_threshold: float = 0.9,
    qdrant_timeout: Optional[int] = None,
    mem_probe_interval: float = 0.0,
    mem_probe_log: Optional[str] = None,
    order: str = "path",
    lock_wait: bool = True,
    lock_timeout: Optional[float] = None,
    removed_paths: Optional[List[str]] = None,
    skip_unsupported: bool = False,
    from_index: Optional[str] = None,
    embed_mode: str = "default",
    auto_deploy: Optional[bool] = None,
):
    """Sync to a corpus while holding that corpus's write lock (kata htmw).

    Two concurrent syncs of one corpus interleave their reads of "what is
    indexed" with their Qdrant/MeiliSearch writes, which duplicates points and
    documents, loses deletes under --parity, and drifts the two systems apart.
    The lock serializes them per corpus (and per service endpoint), so
    different corpora still run in parallel.

    A dry run only reads, so it takes no lock and never queues behind a real
    sync the user is trying to inspect.

    See `_sync_directory_locked` for the full parameter documentation.
    `embed_mode` routes document embedding to the remote worker pool (RDR-025):
    "default" (configured `remote` models), "remote" (--remote-embed, adds
    `on-request` models) or "local" (--local-embed); `auto_deploy` False is
    --no-auto-deploy (arcaneum#187).
    """
    _configure_remote_embedding(embed_mode, output_json, auto_deploy, dry_run=dry_run)
    lock_ctx = (
        contextlib.nullcontext()
        if dry_run
        else acquire_corpus_lock(corpus, wait=lock_wait, timeout=lock_timeout, quiet=output_json)
    )
    try:
        with lock_ctx:
            return _sync_directory_locked(
                corpus,
                paths,
                from_file,
                models,
                file_types,
                force,
                verify,
                text_workers,
                max_embedding_batch,
                no_gpu,
                cpu_workers,
                verbose,
                output_json,
                git_update=git_update,
                git_version=git_version,
                skip_dir_prefixes=skip_dir_prefixes,
                dry_run=dry_run,
                parity=parity,
                repair=repair,
                repair_stale_policy=repair_stale_policy,
                include_stale_policy=include_stale_policy,
                quality_threshold=quality_threshold,
                qdrant_timeout=qdrant_timeout,
                mem_probe_interval=mem_probe_interval,
                mem_probe_log=mem_probe_log,
                order=order,
                removed_paths=removed_paths,
                skip_unsupported=skip_unsupported,
                from_index=from_index,
            )
    except CorpusLockUnavailable as e:
        print_error(str(e), output_json)
        sys.exit(e.exit_code)


def _sync_directory_locked(
    corpus: str,
    paths: tuple,
    from_file: Optional[str],
    models: str,
    file_types: Optional[str],
    force: bool,
    verify: bool,
    text_workers: Optional[int],
    max_embedding_batch: Optional[int],
    no_gpu: bool,
    cpu_workers: Optional[int],
    verbose: bool,
    output_json: bool,
    git_update: bool = False,
    git_version: bool = False,
    skip_dir_prefixes: Tuple[str, ...] = ("_",),
    dry_run: bool = False,
    parity: bool = False,
    repair: bool = False,
    repair_stale_policy: bool = False,
    include_stale_policy: bool = False,
    quality_threshold: float = 0.9,
    qdrant_timeout: Optional[int] = None,
    mem_probe_interval: float = 0.0,
    mem_probe_log: Optional[str] = None,
    order: str = "path",
    removed_paths: Optional[List[str]] = None,
    skip_unsupported: bool = False,
    from_index: Optional[str] = None,
):
    """Sync directories or files to both Qdrant and MeiliSearch.

    This implements the second command of the 2-command workflow:
    1. corpus create - creates both systems
    2. corpus sync (this command) - indexes documents to both systems

    Args:
        corpus: Corpus name (must exist)
        paths: Tuple of directories or files to sync
        from_file: Path to file containing paths (one per line), or "-" for stdin
        models: Comma-separated list of embedding models
        file_types: File extensions to index (e.g., ".py,.js")
        force: If True, reindex all files (bypass change detection)
        verify: If True, verify collection integrity after indexing
        text_workers: Number of parallel workers for code chunking (None=auto, 0/1=sequential)
        max_embedding_batch: Cap for embedding batch size (None=auto, use 8-16 for OOM recovery)
        no_gpu: If True, disable GPU acceleration (CPU only mode)
        cpu_workers: Number of parallel workers for CPU embedding (None=1, conservative default)
        verbose: If True, show detailed progress
        output_json: If True, output JSON format
        git_update: If True, skip repos with unchanged commit hash (git-aware fast path)
        git_version: If True, keep multiple versions indexed (different commits coexist)
        skip_dir_prefixes: Tuple of prefixes; directories starting with any are skipped.
                          Empty tuple disables prefix-based skipping. Default: ('_',)
        dry_run: If True, show what would be synced without making changes
        repair: If True, verify collection integrity and re-index only incomplete files
        repair_stale_policy: If True, include files whose only issue is stale policy
        include_stale_policy: If True, ordinary sync also re-indexes otherwise
                             unchanged files with stale or missing policy metadata
        order: Index order for discovered files ('path', 'newest', 'oldest').
               Affects only processing order within the sync, not what is
               indexed or how results later rank.
        removed_paths: Paths known to be deleted (from `--changed-since`, which
               learns them from git). Dropped from both systems without the
               full-corpus scan `--parity` needs to infer the same thing.
        skip_unsupported: Skip individual files the corpus type cannot index
               instead of rejecting the sync. For git-derived paths (the hook
               spool, `--changed-since`), which name every touched file.
        from_index: Selector over stored metadata (`--from-index`). The matching
               files are re-indexed unconditionally, since their source is
               unchanged and change detection would skip them.
    """
    # Calculate effective text workers
    if text_workers is None:
        effective_text_workers = max(1, cpu_count() // 2)
    elif text_workers <= 1:
        effective_text_workers = 1  # Sequential
    else:
        effective_text_workers = text_workers
    # Combine paths from command line and from-file
    all_input_paths = list(paths) if paths else []
    if from_file:
        file_paths = read_path_list(from_file)
        all_input_paths.extend(str(p) for p in file_paths)

    # Start interaction logging (RDR-018)
    interaction_logger.start(
        "corpus",
        "sync",
        corpus=corpus,
        paths=all_input_paths,
        models=models,
        file_types=file_types,
        from_file=from_file,
        from_index=from_index,
    )

    embedding_clients = []
    try:
        # Validate and resolve all paths (directories or files)
        dir_paths = []
        single_files = []
        for path in all_input_paths:
            resolved_path = Path(path).resolve()
            if not resolved_path.exists():
                raise InvalidArgumentError(f"Path not found: {path}")
            if resolved_path.is_dir():
                dir_paths.append(resolved_path)
            elif resolved_path.is_file():
                # Accept all files for now - validate extension after we know corpus type
                single_files.append(resolved_path)
            else:
                raise InvalidArgumentError(f"Not a file or directory: {path}")

        if not output_json:
            if repair and not all_input_paths:
                print_info(f"Repairing incomplete files in corpus '{corpus}'")
            elif from_index:
                print_info(f"Selecting files in corpus '{corpus}' matching {from_index}")
            elif all_input_paths:
                source_info = " (from file)" if from_file else ""
                if len(single_files) == 1 and not dir_paths:
                    print_info(
                        f"Syncing file '{all_input_paths[0]}' to corpus '{corpus}'{source_info}"
                    )
                elif len(dir_paths) == 1 and not single_files:
                    print_info(
                        f"Syncing directory '{all_input_paths[0]}' to corpus '{corpus}'{source_info}"
                    )
                else:
                    parts = []
                    if dir_paths:
                        parts.append(
                            f"{len(dir_paths)} director{'y' if len(dir_paths) == 1 else 'ies'}"
                        )
                    if single_files:
                        parts.append(
                            f"{len(single_files)} file{'s' if len(single_files) > 1 else ''}"
                        )
                    if parts:
                        print_info(
                            f"Syncing {' and '.join(parts)} to corpus '{corpus}'{source_info}"
                        )

        # Initialize clients
        qdrant = create_qdrant_client(timeout=qdrant_timeout)

        # Verify the corpus's collection exists
        try:
            qdrant.get_collection(corpus)
        except Exception:
            raise ResourceNotFoundError(
                f"Qdrant collection '{corpus}' not found. "
                f"Create it first with: arc corpus create {corpus} --type <type>"
            )

        # Get corpus type and configured models from collection metadata
        corpus_type = get_collection_type(qdrant, corpus)
        metadata = get_collection_metadata(qdrant, corpus)

        # Writes go only to the corpus's text backend (RDR-027 Q7). A qdrant
        # corpus's text lives in its chunk points, which the Qdrant writes
        # below already replace, move and delete, so it has no MeiliSearch
        # client: `meili` is None and every MeiliSearch write is skipped.
        text_backend = text_backend_of(metadata)
        meili: Optional[FullTextClient] = None
        if text_backend == "meili":
            meili = get_meili_client()
            if not meili.health_check():
                raise ResourceNotFoundError(
                    "MeiliSearch server not available. "
                    "Start with: docker compose -f deploy/docker-compose.yml up -d meilisearch"
                )

            if not meili.index_exists(corpus):
                raise ResourceNotFoundError(
                    f"MeiliSearch index '{corpus}' not found. "
                    f"Create it first with: arc corpus create {corpus} --type <type>"
                )

        if not corpus_type:
            corpus_type = "pdf"  # Default
            logger.warning(f"Collection type not set, defaulting to {corpus_type}")

        configured_models = (
            metadata.get("model") or models or DEFAULT_MODELS_BY_CORPUS_TYPE.get(corpus_type)
        )

        # Parse models before any repair/sync/backfill path can embed. If an
        # existing collection was indexed under an older prompt/backend policy
        # for the same alias, incremental sync would silently mix vector spaces.
        raw_model_list = [m.strip() for m in configured_models.split(",") if m.strip()]
        model_list = [
            prompt_policy_model_key_for_name(model_name) or model_name
            for model_name in raw_model_list
        ]
        from ..indexing.policy import build_indexing_policy

        policy_model_config = (
            DEFAULT_MODELS[model_list[0]].__dict__
            if model_list and model_list[0] in DEFAULT_MODELS
            else {}
        )
        active_indexing_policy = build_indexing_policy(corpus_type, policy_model_config)
        normalized_configured_models = ",".join(model_list)
        metadata, policy_issues = _maybe_backfill_legacy_prompt_policy(
            qdrant,
            corpus,
            corpus_type,
            model_list,
            metadata,
            output_json,
        )
        manifest_sync_manager = MetadataBasedSync(qdrant)
        if not dry_run:
            # The deletes, renames and change checks below filter on these.
            manifest_sync_manager.ensure_corpus_payload_indexes(corpus)
        _ensure_file_manifests(
            manifest_sync_manager,
            corpus,
            corpus_type,
            dry_run=dry_run,
            verbose=verbose,
            output_json=output_json,
        )
        # Paths git already told us are gone (--changed-since). Removing them
        # here — before change detection — means a commit that only deletes
        # files still drops them from both systems without a --parity scan.
        removed_count = 0
        if removed_paths:
            if dry_run:
                if not output_json:
                    print_info(f"Would remove {len(removed_paths)} deleted paths from both indexes")
            else:
                removed_count = _remove_indexed_paths(
                    qdrant,
                    meili,
                    manifest_sync_manager,
                    corpus,
                    corpus_type,
                    list(removed_paths),
                )
                if removed_count and not output_json:
                    print_info(f"Removed {removed_count} deleted paths from both indexes")

        # Old quality scores map: populated during repair for garbled file comparison
        old_quality_scores = {}
        policy_only_paths = []

        # Repair mode: verify collection and re-index incomplete or garbled files
        if repair:
            from ..indexing.verify import CollectionVerifier

            # Check text quality for PDF corpora to detect garbled extractions
            is_pdf_corpus = corpus_type == "pdf"

            if not output_json:
                if is_pdf_corpus:
                    console.print("[dim]Verifying collection integrity and text quality...[/dim]")
                else:
                    console.print("[dim]Verifying collection integrity...[/dim]")

            verifier = CollectionVerifier(qdrant)
            verification_result = verifier.verify_collection(
                corpus,
                verbose=verbose,
                check_quality=is_pdf_corpus,
                quality_threshold=quality_threshold,
                deep=True,
            )

            if verification_result.is_healthy:
                if not output_json:
                    console.print(
                        f"[green]✓ Collection is healthy - all {verification_result.complete_items} files complete, none need re-indexing[/green]"
                    )
                else:
                    print_json(
                        "success",
                        "Collection is healthy, no files need re-indexing",
                        data={
                            "total_files": verification_result.total_items,
                            "complete_files": verification_result.complete_items,
                            "repairable_files": 0,
                            "degraded_files": 0,
                            "recovery_exhausted_files": 0,
                            "repaired": 0,
                        },
                    )
                interaction_logger.finish(result_count=0)
                return

            verification_breakdown = _file_verification_breakdown(
                verification_result,
                include_stale_policy=repair_stale_policy,
            )
            degraded_paths = verification_breakdown["degraded_paths"]
            recovery_exhausted_paths = verification_breakdown["recovery_exhausted_paths"]
            policy_only_paths = verification_breakdown["policy_only_paths"]

            if policy_only_paths and not repair_stale_policy and not output_json:
                console.print(
                    f"[dim]Skipping {len(policy_only_paths)} files whose only issue is "
                    "stale indexing policy; pass --include-stale-policy to migrate them[/dim]"
                )

            # Report garbled files separately from incomplete files
            garbled_count = verification_result.garbled_items
            if garbled_count > 0 and not output_json:
                console.print(
                    f"[yellow]⚠ Found {garbled_count} files with garbled/unreadable text[/yellow]"
                )
                garbled_files = [f for f in verification_result.files if f.has_garbled_text]
                for f in garbled_files[:5]:
                    console.print(
                        f"  [dim]{f.file_path} (quality: {f.avg_quality_score:.2f})[/dim]"
                    )
                if len(garbled_files) > 5:
                    console.print(f"  [dim]... and {len(garbled_files) - 5} more[/dim]")

            # Report suspected dropout files (extraction produced clean text but far
            # too little of it for the page count — typically scanned PDFs where
            # pymupdf4llm's OCR only caught a recurring watermark)
            dropout_count = verification_result.dropout_items
            dropout_floor_count = verification_result.dropout_at_floor
            if dropout_count > 0 and not output_json:
                console.print(
                    f"[yellow]⚠ Found {dropout_count} files with suspected extraction dropout[/yellow]"
                )
                dropout_files = [f for f in verification_result.files if f.suspected_dropout]
                for f in dropout_files[:5]:
                    console.print(
                        f"  [dim]{f.file_path} ({f.total_text_chars} chars / {f.page_count}p)[/dim]"
                    )
                if len(dropout_files) > 5:
                    console.print(f"  [dim]... and {len(dropout_files) - 5} more[/dim]")
            if dropout_floor_count > 0 and not output_json:
                console.print(
                    f"[dim]ℹ {dropout_floor_count} dropout-suspect files already at "
                    f"extraction floor — skipped[/dim]"
                )

            stale_extraction_count = getattr(verification_result, "stale_extraction_items", 0)
            if stale_extraction_count > 0 and not output_json:
                console.print(
                    f"[yellow]⚠ Found {stale_extraction_count} PDFs extracted before the "
                    "column-order fix (two-column pages read as interleaved lines)[/yellow]"
                )

            # Report duplicated files: the same chunk stored more than once,
            # from a re-index that appended instead of overwriting.
            duplicate_count = verification_result.duplicate_items
            duplicate_source_groups = verification_result.duplicate_source_groups
            if duplicate_count > 0 and not output_json:
                console.print(
                    f"[yellow]⚠ Found {duplicate_count} files with duplicated chunks[/yellow]"
                )
                duplicate_files = [f for f in verification_result.files if f.has_duplicate_chunks]
                for f in duplicate_files[:5]:
                    console.print(
                        f"  [dim]{f.file_path} ({f.duplicate_chunk_count} surplus chunks)[/dim]"
                    )
                if len(duplicate_files) > 5:
                    console.print(f"  [dim]... and {len(duplicate_files) - 5} more[/dim]")
            if duplicate_source_groups > 0 and not output_json:
                console.print(
                    f"[yellow]⚠ Found {duplicate_source_groups} duplicate-content "
                    "source groups to consolidate[/yellow]"
                )

            if recovery_exhausted_paths and not output_json:
                console.print(
                    f"[yellow]⚠ Found {len(recovery_exhausted_paths)} degraded files "
                    "after OCR; automatic recovery is exhausted[/yellow]"
                )
                for path in recovery_exhausted_paths[:5]:
                    console.print(f"  [dim]{path}[/dim]")
                if len(recovery_exhausted_paths) > 5:
                    console.print(f"  [dim]... and {len(recovery_exhausted_paths) - 5} more[/dim]")

            repairable_paths = verification_breakdown["repairable_paths"]

            # Only actionable paths participate in disk checks. Recovery-exhausted
            # files remain indexed and must not be misreported as missing.
            existing_repairable = [p for p in repairable_paths if Path(p).exists()]
            missing_from_disk = [p for p in repairable_paths if not Path(p).exists()]

            if missing_from_disk and not output_json:
                console.print(
                    f"[yellow]⚠ {len(missing_from_disk)} files no longer exist on disk (skipped)[/yellow]"
                )
                for p in missing_from_disk[:5]:
                    console.print(f"  [dim]{p}[/dim]")
                if len(missing_from_disk) > 5:
                    console.print(f"  [dim]... and {len(missing_from_disk) - 5} more[/dim]")

            if not existing_repairable:
                if not output_json:
                    if recovery_exhausted_paths:
                        console.print(
                            "[yellow]No automatic repairs recommended; degraded files "
                            "have exhausted OCR recovery[/yellow]"
                        )
                    elif missing_from_disk:
                        console.print("[yellow]No on-disk repairable files found[/yellow]")
                    else:
                        console.print("[yellow]No repairable files found[/yellow]")
                else:
                    print_json(
                        "warning",
                        "No repairable files found",
                        data={
                            "incomplete_files": verification_result.incomplete_items,
                            "repairable_files": len(repairable_paths),
                            "policy_only_files": len(policy_only_paths),
                            "policy_migration_deferred": bool(
                                policy_only_paths and not repair_stale_policy
                            ),
                            "degraded_files": len(degraded_paths),
                            "recovery_exhausted_files": len(recovery_exhausted_paths),
                            "garbled_files": garbled_count,
                            "duplicate_files": duplicate_count,
                            "duplicate_source_groups": duplicate_source_groups,
                            "missing_from_disk": len(missing_from_disk),
                            "repaired": 0,
                        },
                    )
                interaction_logger.finish(result_count=0)
                return

            if not output_json:
                console.print(f"[blue]Found {len(existing_repairable)} files to repair[/blue]")
                for p in existing_repairable:
                    console.print(f"  [dim]{p}[/dim]")

            if dry_run:
                if not output_json:
                    console.print("[dim]Dry run: would re-index the above files[/dim]")
                else:
                    print_json(
                        "success",
                        "Dry run complete",
                        data={
                            "would_repair": len(existing_repairable),
                            "policy_only_files": len(policy_only_paths),
                            "policy_migration_deferred": bool(
                                policy_only_paths and not repair_stale_policy
                            ),
                            "degraded_files": len(degraded_paths),
                            "recovery_exhausted_files": len(recovery_exhausted_paths),
                            "garbled_files": garbled_count,
                            "duplicate_files": duplicate_count,
                            "duplicate_source_groups": duplicate_source_groups,
                            "files": existing_repairable,
                        },
                    )
                interaction_logger.finish(result_count=0)
                return

            # Scores a garbled file's re-extraction must beat to replace it
            old_quality_scores = _repair_quality_baselines(verification_result)

            # Set up for re-indexing: use incomplete files as single_files with force
            single_files = sorted(Path(p).resolve() for p in existing_repairable)
            dir_paths = []
            force = True

        if from_index:
            selected_files = _resolve_from_index(
                qdrant, corpus, from_index, dry_run=dry_run, output_json=output_json
            )
            if selected_files is None:
                interaction_logger.finish(result_count=0)
                return
            single_files = selected_files
            dir_paths = []
            force = True

        # Validate single file extensions against corpus type
        if single_files:
            single_files, skipped_files = _split_unsupported_files(
                single_files, corpus_type, skip_unsupported
            )
            if skipped_files and not output_json:
                print_info(
                    f"Skipping {len(skipped_files)} file"
                    f"{'s' if len(skipped_files) != 1 else ''} a {corpus_type} corpus "
                    f"does not index: {', '.join(p.name for p in skipped_files)}"
                )

        if not output_json:
            print_info(f"Corpus type: {corpus_type}")
            print_info(f"Models: {configured_models}")
            # Show sync mode for code corpora
            if corpus_type == "code":
                if repair:
                    print_info("Sync mode: repair (re-index incomplete files)")
                elif force:
                    scope = _force_scope(
                        None,
                        from_index=from_index,
                        repair=repair,
                        full_directory=not from_file and not single_files and bool(dir_paths),
                    )
                    print_info(f"Sync mode: force (reindex {scope})")
                elif git_update:
                    print_info("Sync mode: git commit-skip (--git-update)")
                    print_info("  - Repos with unchanged HEAD commits are skipped entirely")
                    print_info("  - Uncommitted changes are not checked in skipped repos")
                elif git_version:
                    print_info("Sync mode: --git-version (keep multiple versions indexed)")
                else:
                    print_info("Sync mode: git-tracked files (default)")
                    print_info("  - Git repos are discovered with git ls-files")
                    print_info("  - Changed files are checked by path, mtime, and size")
            for line in _index_banner_lines(corpus, text_backend):
                print_info(line)

        # Git-aware sync: skip repos based on commit hash
        # Track repos to skip and version identifiers to apply
        skip_git_roots: Set[str] = set()
        version_identifiers: Dict[str, str] = {}  # git_root -> version_identifier

        # For code corpora, discover all git repos from the input directories up
        # front.  This gives us the complete set of repo roots for both
        # --git-update / --git-version commit-hash checks AND for file discovery,
        # ensuring every repo is treated atomically regardless of whether the user
        # pointed at a single repo or a folder-of-repos.
        all_dir_git_roots: List[str] = []  # flattened, in dir_paths order
        if corpus_type == "code" and dir_paths:
            _git_disc = GitProjectDiscovery()
            for dp in dir_paths:
                containing_root = _git_root_for_path(dp)
                is_exact_git_root = (
                    containing_root is not None and Path(containing_root).resolve() == dp.resolve()
                )
                if is_exact_git_root:
                    all_dir_git_roots.append(containing_root)
                else:
                    sub_roots = _git_disc.find_git_projects(str(dp))
                    if sub_roots:
                        all_dir_git_roots.extend(sub_roots)
                    elif containing_root:
                        all_dir_git_roots.append(containing_root)

        # The default code sync may skip a repository only when a previous
        # successful full sync explicitly stamped this exact HEAD and tracked
        # files are still clean. Legacy corpora naturally take the normal path
        # once, then gain the stamp for subsequent runs.
        automatic_git_fast_path = _automatic_git_fast_path_enabled(
            corpus_type=corpus_type,
            dir_paths=dir_paths,
            single_files=single_files,
            from_file=from_file,
            file_types=file_types,
            force=force,
            parity=parity,
            repair=repair,
            git_update=git_update,
            git_version=git_version,
            dry_run=dry_run,
        )
        clean_git_heads: Dict[str, str] = {}
        if automatic_git_fast_path:
            automatic_skip_roots, clean_git_heads = _automatic_git_skip_roots(
                all_dir_git_roots, metadata
            )
            skip_git_roots.update(automatic_skip_roots)
            if not output_json:
                stored_heads = metadata.get(GIT_SYNC_HEADS_FIELD, {})
                for git_root in automatic_skip_roots:
                    meta = GitProjectDiscovery().extract_metadata(git_root)
                    if meta is not None:
                        print_info(
                            f"Skipping {meta.identifier}: clean repo unchanged "
                            f"({stored_heads[meta.identifier][:7]})"
                        )

        if (git_update or git_version) and not force:
            # For code corpora use the already-discovered repo roots so that
            # folder-of-repos directories are expanded to individual repos.
            # For non-code corpora fall back to the old group-by-git-root approach.
            git_sync = GitMetadataSync(qdrant)
            git_discovery = GitProjectDiscovery()

            non_code_path_groups: Optional[Dict[Optional[str], List[Path]]] = None
            if corpus_type == "code":
                repo_roots_to_check = all_dir_git_roots
                # Also include git roots of any explicit single files
                for sf in single_files:
                    sf_root = _find_git_root(sf)
                    if sf_root and sf_root not in repo_roots_to_check:
                        repo_roots_to_check = list(repo_roots_to_check) + [sf_root]
            else:
                non_code_path_groups = _group_paths_by_git_root(dir_paths + single_files)
                repo_roots_to_check = [r for r in non_code_path_groups if r is not None]

            if git_update:
                # --git-update mode: skip repos with unchanged commit hash
                indexed_projects = git_sync.get_indexed_projects(corpus)

                if non_code_path_groups is not None and None in non_code_path_groups:
                    if not output_json:
                        print_info(
                            "Warning: --git-update specified but some paths are not in git repos"
                        )

                for git_root in repo_roots_to_check:
                    meta = git_discovery.extract_metadata(git_root)
                    if meta and meta.identifier in indexed_projects:
                        if indexed_projects[meta.identifier].commit_hash == meta.commit_hash:
                            skip_git_roots.add(git_root)
                            if not output_json:
                                print_info(
                                    f"Skipping {meta.identifier}: commit unchanged ({meta.commit_hash[:7]})"
                                )
                        else:
                            if not output_json:
                                print_info(
                                    f"Commit changed for {meta.identifier}: {indexed_projects[meta.identifier].commit_hash[:7]} -> {meta.commit_hash[:7]}"
                                )
                    elif meta:
                        if not output_json:
                            print_info(f"New project detected: {meta.identifier}")

            elif git_version:
                # --git-version mode: keep multiple versions indexed
                if non_code_path_groups is not None and None in non_code_path_groups:
                    if not output_json:
                        print_error("--git-version requires git repos (non-git paths found)")

                for git_root in repo_roots_to_check:
                    meta = git_discovery.extract_metadata(git_root)
                    if meta:
                        version_id = meta.version_identifier
                        if git_sync.is_version_indexed(corpus, version_id):
                            skip_git_roots.add(git_root)
                            if not output_json:
                                print_info(f"Skipping {version_id}: already indexed")
                        else:
                            version_identifiers[git_root] = version_id
                            if not output_json:
                                print_info(f"Will index new version: {version_id}")

        # Discover files from all directories and include single files.
        # For code corpora, discover_files handles skip_git_roots internally so
        # each repo is excluded atomically.  For non-code corpora discover_files
        # ignores skip_git_roots, so apply it here at the directory level (the
        # only granularity that's meaningful for rglob-based discovery).
        files = []
        discovered_git_roots: List[str] = []
        for dir_path in dir_paths:
            if corpus_type != "code" and skip_git_roots:
                dir_git_root = _find_git_root(dir_path)
                if dir_git_root in skip_git_roots:
                    continue
            dir_files, dir_roots = discover_files(
                dir_path,
                file_types,
                corpus_type,
                skip_dir_prefixes=skip_dir_prefixes,
                skip_git_roots=skip_git_roots,
                # Discovery order is discarded by the global re-order below, so
                # sorting by mtime here would stat every file for nothing.
                order="path",
            )
            files.extend(dir_files)
            discovered_git_roots.extend(dir_roots)
        # Add single files directly (already validated for extension)
        single_file_git_roots: List[str] = []
        for single_file in single_files:
            file_git_root = _find_git_root(single_file)
            if file_git_root:
                single_file_git_roots.append(file_git_root)
            if file_git_root in skip_git_roots:
                continue
            files.append(single_file)
        source_roots = _sync_source_roots(
            dir_paths,
            corpus_type,
            all_dir_git_roots,
            discovered_git_roots,
            single_file_git_roots,
        )

        # Order the combined set once, here. Per-directory discovery cannot
        # produce this: multiple paths (and explicitly listed single files)
        # would otherwise stay grouped by source rather than interleaved into
        # one global order.
        files = order_files(files, order)

        if not files:
            if not dry_run:
                _stamp_last_sync_metadata(qdrant, corpus, source_roots)
            if output_json:
                print_json("success", "No files to index", data={"indexed": 0})
            else:
                print_info("No files found to index")
            interaction_logger.finish(result_count=0)
            return

        if not output_json:
            if single_files and not dir_paths:
                print_info(f"Found {len(files)} file{'s' if len(files) > 1 else ''} to index")
            elif dir_paths:
                total_from_dirs = len(files) - len(single_files)
                repo_count = len(discovered_git_roots)
                if repo_count > 0:
                    loc_word = f"{repo_count} repo{'s' if repo_count != 1 else ''}"
                else:
                    loc_word = (
                        f"{len(dir_paths)} {'directory' if len(dir_paths) == 1 else 'directories'}"
                    )
                if single_files:
                    print_info(
                        f"Found {total_from_dirs} files across {loc_word}, plus {len(single_files)} individual file{'s' if len(single_files) > 1 else ''}"
                    )
                else:
                    print_info(f"Found {len(files)} files across {loc_word}")

        # Snapshot the full discovered on-disk set before change detection
        # narrows `files`; used for orphan detection in the stamp gate.
        all_discovered_paths = {str(f.absolute()) for f in files}
        full_directory_count_sync = not from_file and not single_files and bool(dir_paths)

        # Apply change detection (skip already indexed files) unless --force
        already_indexed_count = 0
        already_indexed_bytes = 0
        # Files change detection resolved as already indexed. The mtime range
        # they span is what segment_pending_by_phase classifies against to name
        # the phase currently in progress.
        already_indexed_files: List[Path] = []
        total_corpus_files = len(files)  # Default: all discovered files
        total_corpus_bytes = sum(_file_progress_weight(path) for path in files)
        meili_backfill_paths = []  # Files in Qdrant but missing from MeiliSearch
        qdrant_backfill_paths = []  # Files in MeiliSearch but missing from Qdrant
        detected_renames = []  # Rename/move detections
        stale_paths = []  # Stale indexed paths to clean
        files_renamed = 0
        stale_cleaned = 0

        metadata_scan_progress = _metadata_scan_progress_callback(
            verbose=verbose,
            output_json=output_json,
            force=force,
            parity=parity,
        )
        sync_manager = manifest_sync_manager

        if force:
            if not output_json:
                scope = _force_scope(
                    len(files),
                    from_index=from_index,
                    repair=repair,
                    full_directory=full_directory_count_sync,
                )
                print_info(f"Force mode: reindexing {scope} (change detection bypassed)")
        elif parity:
            # Full parity check: scroll all paths from both systems (slower but thorough)
            # Detects renames, stale paths, and cross-system backfill needs
            if not output_json:
                if meili is None:
                    print_info(
                        f"Checking indexed paths of Qdrant collection '{corpus}' "
                        "against disk (renames, removals)..."
                    )
                else:
                    print_info("Checking index parity between Qdrant and MeiliSearch...")

            # Get file paths from both systems
            sync_manager = MetadataBasedSync(qdrant)
            qdrant_file_paths = sync_manager._get_indexed_file_paths_set(corpus)
            if meili is None:
                # One store: every indexed path is in it, and there is
                # nothing to compare or backfill (Q8).
                meili_file_paths = set()
                in_both_systems = set(qdrant_file_paths)
            else:
                meili_file_paths = meili.get_all_file_paths(corpus)

                # Calculate set operations; backfill only what the stored chunks
                # show is really missing from one system
                in_both_systems = qdrant_file_paths & meili_file_paths
                meili_backfill_paths, qdrant_backfill_paths = _plan_parity_backfill(
                    qdrant,
                    sync_manager,
                    corpus,
                    corpus_type,
                    qdrant_file_paths,
                    meili_file_paths,
                    dry_run=dry_run,
                    output_json=output_json,
                )
            if not output_json and meili_backfill_paths:
                print_info(
                    f"Found {len(meili_backfill_paths)} files in Qdrant missing from MeiliSearch"
                )
            if not output_json and qdrant_backfill_paths:
                print_info(
                    f"Found {len(qdrant_backfill_paths)} files in MeiliSearch missing from Qdrant"
                )

            # Check for new/modified files not in either system
            # Convert discovered files to absolute path strings for comparison
            discovered_file_paths = {str(f.absolute()) for f in files}
            all_indexed_paths = qdrant_file_paths | meili_file_paths
            new_file_paths = discovered_file_paths - all_indexed_paths

            if policy_issues and not dry_run:
                raise InvalidArgumentError(_stale_policy_error(policy_issues, "parity sync"))

            # Detect renames only when there is indexed content to compare
            # against. A brand-new empty corpus has every discovered file in
            # new_file_paths, and content-hash lookups just hammer Qdrant for
            # impossible matches.
            if all_indexed_paths:
                detected_renames = _detect_renames(
                    new_file_paths,
                    sync_manager,
                    corpus,
                )

            renamed_old_paths = set()
            renamed_new_paths = set()
            files_renamed = 0
            stale_cleaned = 0

            if detected_renames:
                renamed_old_paths = {old for old, new in detected_renames}
                renamed_new_paths = {new for old, new in detected_renames}

                if not output_json:
                    # Compute compact rename summary: find common directory prefix change
                    old_dirs = [str(Path(old).parent) for old, new in detected_renames]
                    new_dirs = [str(Path(new).parent) for old, new in detected_renames]
                    unique_old_dirs = set(old_dirs)
                    unique_new_dirs = set(new_dirs)

                    if len(unique_old_dirs) == 1 and len(unique_new_dirs) == 1:
                        # All renames share the same directory change — show compact form
                        old_dir = unique_old_dirs.pop()
                        new_dir = unique_new_dirs.pop()
                        # Find common ancestor to shorten the display
                        common = os.path.commonpath([old_dir, new_dir])
                        old_rel = os.path.relpath(old_dir, common) + "/"
                        new_rel = os.path.relpath(new_dir, common) + "/"
                        print_info(
                            f"Detected {len(detected_renames)} renames: {old_rel} -> {new_rel}"
                        )
                    else:
                        print_info(f"Detected {len(detected_renames)} renamed/moved files")

                    if verbose:
                        for old, new in detected_renames:
                            print_info(f"  {Path(new).name}")

                if not dry_run:
                    # Update MeiliSearch FIRST (needs old file_path to find docs via Qdrant)
                    meili_updated, confirmed_renames = _handle_renames_meili(
                        detected_renames,
                        qdrant,
                        meili,
                        corpus,
                    )

                    # Update Qdrant metadata
                    sync_manager.handle_renames(
                        corpus, _rename_tuples_with_metadata(confirmed_renames)
                    )
                    _rename_file_manifests(sync_manager, corpus, corpus_type, confirmed_renames)
                    files_renamed = len(confirmed_renames)
                    renamed_new_paths = {new for old, new in confirmed_renames}

                    if not output_json:
                        print_info(
                            f"Renamed {files_renamed} files ({meili_updated} chunks updated in both indexes)"
                        )

                # Remove renamed files from new_file_paths so they aren't re-indexed
                new_file_paths -= renamed_new_paths

            # Detect stale paths: indexed files that no longer exist on disk
            stale_paths = _detect_stale_paths(
                all_indexed_paths,
                dir_paths,
                renamed_old_paths,
            )

            if stale_paths:
                if not output_json:
                    print_info(f"Detected {len(stale_paths)} stale paths (no longer on disk)")
                    if verbose:
                        for sp in stale_paths:
                            print_info(f"  {Path(sp).name}")

                if not dry_run:
                    # Clean up stale entries from both indexes
                    stale_cleaned = _remove_indexed_paths(
                        qdrant, meili, sync_manager, corpus, corpus_type, stale_paths
                    )

                    if not output_json:
                        print_info(f"Cleaned {stale_cleaned} stale paths from both indexes")

            # Files in both systems that survived rename/stale handling still need a
            # mtime+size check so edited-but-not-renamed files don't silently get skipped.
            unchanged_candidate_paths = (
                (in_both_systems & discovered_file_paths) - renamed_new_paths - set(stale_paths)
            )
            unchanged_candidates = [
                f for f in files if str(f.absolute()) in unchanged_candidate_paths
            ]

            modified_files: List[Path] = []
            truly_unchanged: List[Path] = []
            if unchanged_candidates:
                modified_files, truly_unchanged = sync_manager.get_unindexed_files(
                    corpus,
                    unchanged_candidates,
                    progress_callback=metadata_scan_progress,
                    active_policy=active_indexing_policy,
                    include_stale_policy=include_stale_policy,
                )

            modified_file_set = {str(f.absolute()) for f in modified_files}

            # New files (not in either system) + modified files (mtime+size changed)
            files_to_process = [
                f
                for f in files
                if str(f.absolute()) in new_file_paths or str(f.absolute()) in modified_file_set
            ]

            already_indexed_files = truly_unchanged
            already_indexed_count = len(truly_unchanged)
            already_indexed_bytes = sum(_file_progress_weight(path) for path in truly_unchanged)

            # Calculate total corpus size for progress display
            total_corpus_files = already_indexed_count + len(files_to_process)
            total_corpus_bytes = already_indexed_bytes + sum(
                _file_progress_weight(path) for path in files_to_process
            )

            if not output_json:
                if already_indexed_count > 0:
                    print_info(
                        f"Corpus: {already_indexed_count}/{total_corpus_files} files indexed, processing {len(files_to_process)} new/modified files"
                    )
                elif len(files_to_process) > 0:
                    print_info(f"Processing {len(files_to_process)} new/modified files")

            files = files_to_process
        else:
            # Fast metadata-based change detection (mtime+size check against Qdrant)
            # For full parity checks and stale cleanup, use --parity or 'arc corpus parity'.
            # Rename detection still runs on Pass 1 misses so moved files avoid
            # expensive re-extraction and re-embedding.
            sync_manager = MetadataBasedSync(qdrant)
            files_to_process, already_indexed_files = sync_manager.get_unindexed_files(
                corpus,
                files,
                progress_callback=metadata_scan_progress,
                active_policy=active_indexing_policy,
                include_stale_policy=include_stale_policy,
            )

            candidate_new_paths = _filter_rename_candidate_paths(
                {str(f.absolute()) for f in files_to_process},
                sync_manager,
                corpus,
            )
            if already_indexed_files:
                detected_renames = _detect_renames(candidate_new_paths, sync_manager, corpus)
            else:
                detected_renames = []
            if detected_renames:
                renamed_new_paths = {new for old, new in detected_renames}

                if not output_json:
                    print_info(f"Detected {len(detected_renames)} renamed/moved files")
                    if verbose:
                        for old, new in detected_renames:
                            print_info(f"  {Path(new).name}")

                if not dry_run:
                    meili_updated, confirmed_renames = _handle_renames_meili(
                        detected_renames,
                        qdrant,
                        meili,
                        corpus,
                    )
                    sync_manager.handle_renames(
                        corpus, _rename_tuples_with_metadata(confirmed_renames)
                    )
                    _rename_file_manifests(sync_manager, corpus, corpus_type, confirmed_renames)
                    files_renamed = len(confirmed_renames)
                    renamed_new_paths = {new for old, new in confirmed_renames}

                    if not output_json:
                        print_info(
                            f"Renamed {files_renamed} files ({meili_updated} chunks updated in both indexes)"
                        )

                files_to_process = [
                    f for f in files_to_process if str(f.absolute()) not in renamed_new_paths
                ]

            already_indexed_count = len(already_indexed_files)
            already_indexed_bytes = sum(
                _file_progress_weight(path) for path in already_indexed_files
            )
            total_corpus_files = already_indexed_count + len(files_to_process)
            total_corpus_bytes = already_indexed_bytes + sum(
                _file_progress_weight(path) for path in files_to_process
            )

            if not output_json:
                if already_indexed_count > 0:
                    print_info(
                        f"Corpus: {already_indexed_count}/{total_corpus_files} files indexed, processing {len(files_to_process)} new/modified files"
                    )
                elif len(files_to_process) > 0:
                    print_info(f"Processing {len(files_to_process)} new/modified files")

            files = files_to_process

        stale_policy_paths = sorted(sync_manager.last_stale_policy_paths)
        deferred_policy_paths = sorted(
            set(stale_policy_paths) & {str(path.absolute()) for path in already_indexed_files}
        )
        _report_deferred_policy_hint(
            deferred_policy_paths,
            include_stale_policy=include_stale_policy,
            output_json=output_json,
            dry_run=dry_run,
        )

        # Segment the pending list into the phases a resumed sync works through.
        # Only --order newest guarantees the mtime-descending sequence that makes
        # phase boundaries meaningful; any other order interleaves ages by design.
        pending_segments: List[PendingSegment] = []
        if order == "newest" and files:
            pending_segments = segment_pending_by_phase(files, already_indexed_files)
            if not output_json and len(pending_segments) > 1:
                # Lead with what a resumed sync is usually asked: is the new
                # content in yet? Then how much was missed, then the backlog.
                totals: Dict[PendingPhase, int] = {}
                for segment in pending_segments:
                    totals[segment.phase] = totals.get(segment.phase, 0) + len(segment.files)
                parts = [
                    f"{totals[phase]} {_PHASE_WORDING[phase].lower()}"
                    for phase in (
                        PendingPhase.ARRIVED,
                        PendingPhase.COVERED,
                        PendingPhase.BACKLOG,
                    )
                    if phase in totals
                ]
                print_info(f"  ↳ {'; '.join(parts)}")

        # If no new files but there are files to backfill, continue
        # Also continue if renames or stale cleanup happened (to show summary)
        if not dry_run and not files and not meili_backfill_paths and not qdrant_backfill_paths:
            if files_renamed > 0 or stale_cleaned > 0:
                # Renames/cleanup happened but no new files — show summary and return
                data = {
                    "corpus": corpus,
                    "directories": [str(p) for p in dir_paths],
                    "files_indexed": 0,
                    "files_skipped": already_indexed_count,
                    "files_renamed": files_renamed,
                    "stale_cleaned": stale_cleaned,
                }
                if output_json:
                    print_json("success", "Sync complete (renames/cleanup only)", data=data)
                else:
                    console.print(f"\n[green]✅ Sync complete for corpus '{corpus}'[/green]")
                    if files_renamed > 0:
                        console.print(f"   Renamed (path updated):   {files_renamed} files")
                    if stale_cleaned > 0:
                        console.print(f"   Stale paths cleaned:      {stale_cleaned} paths")
                    if already_indexed_count > 0:
                        console.print(f"   Already synced:           {already_indexed_count} files")
                if not dry_run:
                    if full_directory_count_sync:
                        _stamp_full_directory_count_metadata(
                            qdrant,
                            corpus,
                            corpus_type,
                            all_discovered_paths,
                            discovered_git_roots,
                            files_failed=0,
                        )
                    if automatic_git_fast_path:
                        _stamp_git_sync_heads(
                            qdrant, corpus, metadata, all_dir_git_roots, clean_git_heads
                        )
                    _stamp_last_sync_metadata(qdrant, corpus, source_roots)
                interaction_logger.finish(result_count=files_renamed)
                return

            if not dry_run:
                if full_directory_count_sync:
                    _stamp_full_directory_count_metadata(
                        qdrant,
                        corpus,
                        corpus_type,
                        all_discovered_paths,
                        discovered_git_roots,
                        files_failed=0,
                    )
                if automatic_git_fast_path:
                    _stamp_git_sync_heads(
                        qdrant, corpus, metadata, all_dir_git_roots, clean_git_heads
                    )
                _stamp_last_sync_metadata(qdrant, corpus, source_roots)
            if output_json:
                print_json(
                    "success",
                    "All files already indexed",
                    data={"indexed": 0, "skipped": already_indexed_count},
                )
            else:
                print_info(
                    "All files are already indexed (use --force to reindex, or --parity for cross-system checks)"
                )
            interaction_logger.finish(result_count=0)
            return

        # Process files
        total_indexed = 0
        total_chunks = 0
        total_qdrant = 0
        total_meili = 0
        files_failed = 0  # Per-file processing failures (gates prompt-policy stamp)

        # Capture indexed paths BEFORE indexing so we can detect orphans
        # (indexed files no longer on disk) on a force, full-directory sync.
        full_directory_force = force and not from_file and not single_files and bool(dir_paths)
        sync_pre_run_paths = set()
        if full_directory_force:
            sync_pre_run_paths = MetadataBasedSync(qdrant)._get_indexed_file_paths_set(corpus)

        # Dry-run mode: report what would happen and exit
        if dry_run:
            if output_json:
                data = {
                    "dry_run": True,
                    "would_index": len(files),
                    "already_indexed": already_indexed_count,
                    "would_rename": len(detected_renames),
                    "would_cleanup": len(stale_paths),
                    "would_backfill_to_meili": len(meili_backfill_paths),
                    "would_backfill_to_qdrant": len(qdrant_backfill_paths),
                    "stale_policy_files": len(stale_policy_paths),
                    "deferred_stale_policy_files": len(deferred_policy_paths),
                    "policy_migration_deferred": bool(deferred_policy_paths),
                    "stale_reasons": {
                        "indexing_policy": len(stale_policy_paths),
                    },
                }
                if verbose:
                    data["files"] = [str(f) for f in files]
                    if detected_renames:
                        data["renames"] = [
                            {"old": old, "new": new} for old, new in detected_renames
                        ]
                    if stale_paths:
                        data["stale_paths"] = stale_paths
                    if meili_backfill_paths:
                        data["meili_backfill_files"] = meili_backfill_paths
                    if qdrant_backfill_paths:
                        data["qdrant_backfill_files"] = qdrant_backfill_paths
                    if stale_policy_paths:
                        data["stale_policy_paths"] = stale_policy_paths
                print_json("success", "Dry run complete", data=data)
            else:
                console.print("\n[bold yellow]DRY RUN - No changes will be made[/bold yellow]")
                console.print(f"\nWould index: {len(files)} new files")
                if already_indexed_count > 0:
                    console.print(f"Already indexed: {already_indexed_count} files (would skip)")
                if detected_renames:
                    console.print(f"Would rename: {len(detected_renames)} files (path update only)")
                if stale_paths:
                    console.print(f"Would clean up: {len(stale_paths)} stale paths")
                if meili_backfill_paths:
                    console.print(
                        f"Would backfill to MeiliSearch: {len(meili_backfill_paths)} files"
                    )
                if qdrant_backfill_paths:
                    console.print(f"Would backfill to Qdrant: {len(qdrant_backfill_paths)} files")
                if stale_policy_paths:
                    if include_stale_policy:
                        console.print(
                            f"Would re-index for stale policy: {len(stale_policy_paths)} files"
                        )
                    else:
                        console.print(
                            f"Stale policy migration deferred: {len(deferred_policy_paths)} files"
                        )
                if verbose:
                    if detected_renames:
                        console.print("\nRenames detected:")
                        for old, new in detected_renames:
                            console.print(f"  {Path(new).name}")
                    if stale_paths:
                        console.print("\nStale paths to clean:")
                        for sp in stale_paths:
                            console.print(f"  {Path(sp).name}")
                    if files:
                        console.print("\nFiles to index:")
                        for f in files:
                            console.print(f"  {f}")
                    if meili_backfill_paths:
                        console.print("\nFiles to backfill to MeiliSearch:")
                        for p in meili_backfill_paths:
                            console.print(f"  {p}")
                    if qdrant_backfill_paths:
                        console.print("\nFiles to backfill to Qdrant:")
                        for p in qdrant_backfill_paths:
                            console.print(f"  {p}")
            interaction_logger.finish(result_count=0)
            return

        if (
            policy_issues
            and not full_directory_force
            and (files or (qdrant_backfill_paths and not force))
        ):
            raise InvalidArgumentError(_stale_policy_error(policy_issues, "sync"))

        # Only initialize embedding infrastructure if there are new files to process
        if files:
            # Derive model config and chunk parameters first — these do not require
            # loading any embedding model weights, so they are safe to compute before
            # EmbeddingClient is initialized.
            first_model = model_list[0]
            if first_model in DEFAULT_MODELS:
                model_config = DEFAULT_MODELS[first_model].__dict__
            else:
                # Fallback config
                model_config = {
                    "chunk_size": 512,
                    "chunk_overlap": 50,
                    "char_to_token_ratio": 3.3,
                }

            # Calculate hard_max_chars from embedding model's max_seq_length
            # This prevents OOM during embedding for dense generated code (OpenAPI, protobuf)
            embedding_model_config = EMBEDDING_MODELS.get(first_model, {})
            max_seq_length = embedding_model_config.get("max_seq_length", 8192)
            hard_max_chars = max_seq_length * 2  # Conservative: assume 0.5 tokens/char worst case

            # Pre-chunk code files in parallel BEFORE initializing EmbeddingClient.
            # EmbeddingClient loads PyTorch/ONNX Runtime, and forking after those
            # libraries are loaded into the process corrupts their internal thread-pool
            # and allocator state in the child, causing tree-sitter's C extension to
            # crash with SIGSEGV or be killed by the OS memory manager.  By running
            # the fork pool here — before any GPU/ONNX state exists — the children
            # inherit a clean address space and tree-sitter runs safely.
            pre_chunked_code_files: Dict[str, List[Dict[str, Any]]] = {}
            if corpus_type == "code" and effective_text_workers > 1:
                if not output_json:
                    print_info(
                        f"Parallel chunking {len(files)} code files with {effective_text_workers} workers..."
                    )
                pre_chunked_code_files = _parallel_chunk_code_files(
                    [str(f) for f in files],
                    model_config.get("chunk_size", 400),
                    model_config.get("chunk_overlap", 20),
                    effective_text_workers,
                    verbose,
                    output_json,
                    console,
                    hard_max_chars=hard_max_chars,
                )
                if not output_json:
                    print_info(f"Pre-chunked {len(pre_chunked_code_files)} files")

            # Initialize embedding client after chunking so the fork pool above
            # never inherits PyTorch/ONNX allocator state.
            use_gpu = not no_gpu and os.environ.get("ARC_NO_GPU", "").lower() not in ("1", "true")
            # --gpu is an explicit opt-in, so it also authorizes experimental CoreML
            embedding_client = EmbeddingClient(
                use_gpu=use_gpu, cpu_workers=cpu_workers, allow_experimental_coreml=use_gpu
            )
            embedding_clients.append(embedding_client)
            _report_embedding_backend(embedding_client, model_list, verbose, output_json)

            # Initialize git discovery for code corpora
            git_discovery = GitProjectDiscovery() if corpus_type == "code" else None
            git_metadata_cache: Dict[str, Any] = {}  # Cache by git root path

            # Create dual indexer
            dual_indexer = DualIndexer(
                qdrant_client=qdrant,
                meili_client=meili,
                collection_name=corpus,
                index_name=corpus,
                corpus_type=corpus_type,
                text_backend=text_backend,
            )

            # A file already indexed at its path was edited since: its old chunks
            # must be replaced, not left beside the new ones. New files have none,
            # and --git-version keeps every version under the same path.
            previously_indexed_paths: Set[str] = (
                manifest_sync_manager._get_indexed_file_paths_set(corpus)
                & {str(f.absolute()) for f in files}
                if files and not force and not git_version
                else set()
            )

            # Install memory-diagnostic SIGUSR1 handler and take baseline snapshot.
            # kill -USR1 <pid> during a suspected hang dumps mem + thread stacks.
            from arcaneum.embeddings.memory_probe import (
                format_snapshot as _fmt_snap,
            )
            from arcaneum.embeddings.memory_probe import (
                format_snapshot_delta as _fmt_snap_delta,
            )
            from arcaneum.embeddings.memory_probe import (
                install_dump_handler as _install_mem_dump,
            )
            from arcaneum.embeddings.memory_probe import (
                resource_warnings as _resource_warnings,
            )
            from arcaneum.embeddings.memory_probe import (
                set_phase as _set_phase,
            )
            from arcaneum.embeddings.memory_probe import (
                snapshot as _mem_snapshot,
            )
            from arcaneum.embeddings.memory_probe import (
                start_probe_thread as _start_probe_thread,
            )

            _install_mem_dump(embedding_client)
            _set_phase("startup")
            _stop_mem_probe = _start_probe_thread(
                interval=mem_probe_interval,
                log_path=mem_probe_log,
                embedding_client=embedding_client,
            )
            _reported_resource_warnings: set[str] = set()

            def _report_resource_warnings(snap) -> None:
                warnings = _resource_warnings(snap)
                for key, message in warnings.items():
                    if key in _reported_resource_warnings:
                        continue
                    _reported_resource_warnings.add(key)
                    logger.warning(message)
                    if not output_json:
                        console.print(f"[yellow]  resource-warning: {message}[/yellow]")

            _mem_prev = _mem_snapshot(embedding_client)
            _report_resource_warnings(_mem_prev)
            if verbose and not output_json:
                console.print(f"[dim]  mem-baseline: {_fmt_snap(_mem_prev)}[/dim]")

            try:
                with AdaptiveProgress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    TaskProgressColumn(),
                    AdaptiveTimeRemainingColumn(),
                    console=console,
                    disable=output_json,
                ) as progress:
                    task = progress.add_task(
                        "Indexing...", total=total_corpus_bytes, completed=already_indexed_bytes
                    )

                    # Track repair results for quality comparison reporting
                    repair_results = []  # (filename, old_score, new_score, action)

                    # Phase tracking: which run of the pending list we are in.
                    # Keyed by position, since identical names can repeat
                    # across directories but a position never does.
                    segment_starts = {}
                    if len(pending_segments) > 1:
                        position = 0
                        for segment in pending_segments:
                            segment_starts[position] = segment
                            position += len(segment.files)
                    active_segment: Optional[PendingSegment] = None
                    phase_done = 0

                    for file_index, file_path in enumerate(files):
                        entering = segment_starts.get(file_index)
                        if entering is not None:
                            if not output_json and active_segment is not None:
                                # Announce the crossing above the bar so the
                                # completed phase stays visible in scrollback.
                                progress.console.print(
                                    f"[cyan]→ finished {phase_label(active_segment)}; "
                                    f"now {phase_label(entering)}[/cyan]"
                                )
                            active_segment = entering
                            phase_done = 0

                        file_progress_weight = _file_progress_weight(file_path)
                        if active_segment is not None:
                            # Position within the phase, so "are the new files
                            # done?" is answerable at a glance.
                            phase_done += 1
                            prefix = f"{phase_progress_label(active_segment, phase_done)} · "
                        else:
                            prefix = ""
                        progress.update(task, description=f"{prefix}Processing {file_path.name}...")
                        _set_phase(f"file:{file_path.name}")

                        try:
                            file_path_str = str(file_path.absolute())
                            pdf_file_hash = None
                            pdf_quick_hash = None
                            if corpus_type == "pdf":
                                pdf_file_hash = compute_file_hash(file_path)
                                pdf_quick_hash = compute_quick_hash(file_path)
                                indexed_content_paths = sorted(
                                    manifest_sync_manager.find_file_by_content_hash(
                                        corpus, pdf_file_hash, raise_on_error=True
                                    )
                                )
                                if indexed_content_paths:
                                    canonical_path = indexed_content_paths[0]
                                    if file_path_str != canonical_path:
                                        # Existing duplicate chunk sets are removed during
                                        # repair/force, as are the stale chunks of a file
                                        # edited into a copy of another. A newly discovered
                                        # alias has no chunks yet.
                                        if (
                                            repair
                                            or force
                                            or file_path_str in previously_indexed_paths
                                        ):
                                            dual_indexer.delete_by_file_path(file_path_str)
                                            _delete_text_documents(meili, corpus, [file_path_str])
                                            _delete_file_manifests(
                                                manifest_sync_manager,
                                                corpus,
                                                corpus_type,
                                                [file_path_str],
                                            )
                                        manifest_sync_manager.add_alternate_path(
                                            corpus,
                                            pdf_file_hash,
                                            file_path_str,
                                            pdf_quick_hash,
                                        )
                                        registered_paths = (
                                            manifest_sync_manager.find_file_by_content_hash(
                                                corpus,
                                                pdf_file_hash,
                                                raise_on_error=True,
                                            )
                                        )
                                        if file_path_str not in registered_paths:
                                            raise RuntimeError(
                                                f"Failed to register duplicate source alias: {file_path_str}"
                                            )
                                        manifest_sync_manager.copy_file_manifest(
                                            corpus,
                                            canonical_path,
                                            file_path_str,
                                            pdf_quick_hash,
                                            file_size=file_path.stat().st_size,
                                            store_type="pdf",
                                        )
                                        if verbose and not output_json:
                                            progress.console.print(
                                                f"[green]  ✓ {file_path.name} — alias of "
                                                f"{Path(canonical_path).name}; no duplicate chunks[/green]"
                                            )
                                        total_indexed += 1
                                        progress.advance(task, file_progress_weight)
                                        _set_phase("idle")
                                        continue

                            # Force, repair, and edited files replace the file's existing
                            # chunks, but only once the new ones are ready: deleting first
                            # left a file that failed or was interrupted mid-extraction
                            # with no chunks at all.
                            replace_path = (
                                file_path_str
                                if (force and not repair)
                                or file_path_str in previously_indexed_paths
                                else None
                            )

                            def _drop_replaced_chunks() -> None:
                                if replace_path is None:
                                    return
                                if verbose and not output_json:
                                    progress.console.print(
                                        f"[dim]  Replacing existing chunks for {file_path.name}...[/dim]"
                                    )
                                dual_indexer.delete_by_file_path(replace_path)
                                _delete_text_documents(meili, corpus, [replace_path])
                                _delete_file_manifests(
                                    manifest_sync_manager,
                                    corpus,
                                    corpus_type,
                                    [replace_path],
                                )

                            # Chunk file based on corpus type
                            if verbose and not output_json:
                                progress.console.print(
                                    f"[dim]Extracting text from {file_path.name}...[/dim]"
                                )

                            # Skip oversized code files before chunking — they are almost
                            # certainly generated/vendored and waste GPU time or cause OOM.
                            if corpus_type == "code":
                                file_size = file_path.stat().st_size
                                if file_size > _MAX_CODE_FILE_SIZE:
                                    logger.warning(
                                        f"Skipping {file_path.name}: {format_size(file_size)} exceeds "
                                        f"{format_size(_MAX_CODE_FILE_SIZE)} limit (likely generated/data file)"
                                    )
                                    if not output_json:
                                        progress.console.print(
                                            f"[yellow]  Skipping {file_path.name} — {format_size(file_size)} "
                                            f"exceeds {format_size(_MAX_CODE_FILE_SIZE)} limit "
                                            f"(likely generated/data file)[/yellow]"
                                        )
                                    _drop_replaced_chunks()
                                    progress.advance(task, file_progress_weight)
                                    continue

                            if corpus_type == "pdf":
                                # chunk_pdf_file handles OCR internally via needs_ocr() check:
                                # extracts without OCR first, then re-extracts with OCR only
                                # if garbled text (U+FFFD, encoding garbage) is detected.
                                # In repair mode, force OCR for files whose prior quality score
                                # is below the threshold so borderline garbled cases that slip
                                # past needs_ocr() still get re-extracted.
                                prior_score = old_quality_scores.get(str(file_path.absolute()))
                                force_ocr = bool(
                                    repair
                                    and prior_score is not None
                                    and prior_score < quality_threshold
                                )
                                chunks = chunk_pdf_file(file_path, model_config, use_ocr=force_ocr)
                            elif corpus_type == "markdown":
                                chunks = chunk_markdown_file(
                                    file_path,
                                    model_config.get("chunk_size", 512),
                                    model_config.get("chunk_overlap", 50),
                                    hard_max_chars=hard_max_chars,
                                )
                            elif corpus_type == "code":
                                # Use pre-chunked data if available. Pop (not get)
                                # so the dict shrinks as the run progresses — on
                                # large corpora this dict can hold GBs of chunk
                                # text and we never need a chunk twice.
                                file_path_str = str(file_path)
                                chunks = pre_chunked_code_files.pop(file_path_str, None)
                                if chunks is None:
                                    chunks = chunk_code_file(
                                        file_path,
                                        model_config.get("chunk_size", 400),
                                        model_config.get("chunk_overlap", 20),
                                        hard_max_chars=hard_max_chars,
                                    )
                            else:
                                logger.warning(
                                    f"Unknown corpus type: {corpus_type}, skipping {file_path}"
                                )
                                continue

                            if not chunks:
                                _drop_replaced_chunks()
                                _upsert_file_manifest(
                                    manifest_sync_manager,
                                    corpus,
                                    corpus_type,
                                    file_path,
                                    compute_quick_hash(file_path),
                                    file_hash=compute_file_hash(file_path),
                                    chunk_count=0,
                                    quality_manifest=getattr(chunks, "quality_manifest", None),
                                )
                                if verbose and not output_json:
                                    progress.console.print(
                                        f"[yellow]  No text extracted from {file_path.name}[/yellow]"
                                    )
                                if repair:
                                    repair_results.append((file_path.name, None, None, "no_text"))
                                progress.advance(task, file_progress_weight)
                                continue

                            # Repair mode: score new chunks, compare to old, then delete old data
                            if repair:
                                file_path_str = str(file_path.absolute())
                                old_score = old_quality_scores.get(file_path_str)

                                if old_score is not None:
                                    from ..indexing.pdf.quality import score_chunks

                                    new_score = score_chunks(chunks)

                                    if new_score > old_score:
                                        action = "improved"
                                        if not output_json:
                                            progress.console.print(
                                                f"[green]  {file_path.name}: {old_score:.2f} → {new_score:.2f} (improved)[/green]"
                                            )
                                    else:
                                        action = "skipped"
                                        if verbose and not output_json:
                                            progress.console.print(
                                                f"[yellow]  {file_path.name}: {old_score:.2f} → {new_score:.2f} (skipped, no improvement)[/yellow]"
                                            )
                                        repair_results.append(
                                            (file_path.name, old_score, new_score, action)
                                        )
                                        _mark_quality_floor(qdrant, corpus, file_path_str)
                                        progress.advance(task, file_progress_weight)
                                        continue

                                    repair_results.append(
                                        (file_path.name, old_score, new_score, action)
                                    )
                                else:
                                    # Incomplete file (not garbled) — always re-index
                                    repair_results.append(
                                        (file_path.name, None, None, "incomplete")
                                    )

                                # The new chunks win; replace the old ones once embedded
                                replace_path = file_path_str

                            if verbose and not output_json:
                                progress.console.print(
                                    f"[dim]  Created {len(chunks)} chunks, generating embeddings...[/dim]"
                                )

                            # Build dual index documents
                            documents = []
                            file_hash = pdf_file_hash or compute_file_hash(file_path)
                            quick_hash = pdf_quick_hash or compute_quick_hash(file_path)
                            chunking_version = (
                                "code-ast:v1" if corpus_type == "code" else f"{corpus_type}:v1"
                            )

                            # Batch embedding: collect all chunk texts and embed together
                            # This is much more efficient than embedding one chunk at a time,
                            # especially for CPU mode where batching reduces Python overhead
                            chunk_texts = [chunk["text"] for chunk in chunks]

                            # Log large chunks for OOM debugging (only in verbose mode)
                            chunk_sizes = [len(t) for t in chunk_texts]
                            max_chunk_size = max(chunk_sizes) if chunk_sizes else 0
                            if max_chunk_size > 10000 and verbose and not output_json:
                                if hard_max_chars and max_chunk_size <= hard_max_chars:
                                    progress.console.print(
                                        f"[dim]  Large chunks bounded: max={max_chunk_size} chars, "
                                        f"limit={hard_max_chars}; windowing/hard-limit checks preserved full text[/dim]"
                                    )
                                else:
                                    limit_text = (
                                        str(hard_max_chars) if hard_max_chars else "unconfigured"
                                    )
                                    progress.console.print(
                                        f"[yellow]  Oversized chunks remain: max={max_chunk_size} chars, "
                                        f"limit={limit_text}; embedding safety may clip text if upstream chunking did not split it[/yellow]"
                                    )

                            # Generate embeddings for all chunks at once, per model
                            model_embeddings = {}
                            for model in model_list:
                                _set_phase(f"encoding:{file_path.name}:{model}")
                                all_embeddings = embedding_client.embed(
                                    chunk_texts, model, max_internal_batch=max_embedding_batch
                                )
                                model_embeddings[model] = all_embeddings

                            # Now create documents with pre-computed embeddings
                            for i, chunk in enumerate(chunks):
                                # Get pre-computed embeddings for this chunk
                                vectors = {}
                                for model in model_list:
                                    embedding = model_embeddings[model][i]
                                    # Handle both list and numpy array returns
                                    if hasattr(embedding, "tolist"):
                                        vectors[model] = embedding.tolist()
                                    else:
                                        vectors[model] = list(embedding)

                                # Create document with shared metadata
                                doc = DualIndexDocument(
                                    id=str(uuid4()),
                                    content=chunk["text"],
                                    file_path=str(
                                        file_path.absolute()
                                    ),  # Use absolute path for change detection
                                    filename=file_path.name,
                                    file_extension=logical_suffix(file_path),
                                    chunk_index=i,
                                    chunk_count=len(chunks),
                                    file_hash=file_hash,
                                    source_hash=file_hash,
                                    chunking_version=chunking_version,
                                    file_size=file_path.stat().st_size,
                                    quick_hash=quick_hash,
                                    vectors=vectors,
                                )

                                # Add type-specific metadata
                                chunk_meta = chunk.get("metadata", {})
                                quality_manifest = chunk_meta.get("quality_manifest")

                                if corpus_type == "pdf":
                                    doc.page_number = chunk_meta.get("page_number")
                                    doc.page_count = chunk_meta.get("page_count")
                                    doc.section_type = chunk_meta.get("section_type")
                                    doc.section_title = chunk_meta.get("section_title")
                                    doc.section_offset = chunk_meta.get("section_offset")
                                    if chunk_meta.get("extraction_floor"):
                                        doc.extraction_floor = True
                                    doc.ocr_confidence = chunk_meta.get("ocr_confidence")
                                    doc.ocr_language = chunk_meta.get("ocr_language")
                                    doc.ocr_pages_processed = chunk_meta.get("ocr_pages_processed")
                                    doc.ocr_pages_failed = chunk_meta.get("ocr_pages_failed")
                                    doc.ocr_low_confidence_word_count = chunk_meta.get(
                                        "ocr_low_confidence_word_count"
                                    )
                                    doc.ocr_merge_strategy = chunk_meta.get("ocr_merge_strategy")
                                    doc.ocr_triggered_by = chunk_meta.get("ocr_triggered_by")
                                    doc.document_type = "pdf"

                                elif corpus_type == "markdown":
                                    doc.language = "markdown"
                                    doc.section = chunk_meta.get("header_path")
                                    if chunk_meta.get("has_code_blocks"):
                                        doc.tags = ["has-code"]

                                elif corpus_type == "code":
                                    doc.language = chunk_meta.get("language", "unknown")
                                    doc.line_number = chunk_meta.get("line_number")
                                    quality_manifest = _build_quality_manifest(
                                        file_path=file_path,
                                        corpus_type="code",
                                        source_hash=file_hash,
                                        chunk_count=len(chunks),
                                        metadata=chunk_meta,
                                        extraction_method=chunk_meta.get("method"),
                                    )

                                    # Extract git metadata for code files
                                    if git_discovery:
                                        # Find git root for this file
                                        git_root = None
                                        for parent in [file_path.absolute()] + list(
                                            file_path.absolute().parents
                                        ):
                                            if (parent / ".git").exists():
                                                git_root = str(parent)
                                                break

                                        if git_root:
                                            # Get cached metadata or extract it
                                            if git_root not in git_metadata_cache:
                                                git_meta = git_discovery.extract_metadata(git_root)
                                                git_metadata_cache[git_root] = git_meta
                                                if verbose and not output_json and git_meta:
                                                    progress.console.print(
                                                        f"[blue]Indexing repo: {git_meta.identifier} ({git_root})[/blue]"
                                                    )
                                            else:
                                                git_meta = git_metadata_cache[git_root]

                                            if git_meta:
                                                # Include version_identifier for --git-version mode
                                                include_version = (
                                                    git_version and git_root in version_identifiers
                                                )
                                                apply_git_metadata(
                                                    doc,
                                                    git_meta,
                                                    include_version_id=include_version,
                                                )

                                doc.quality_manifest = quality_manifest
                                documents.append(doc)

                            # Index to both systems
                            if documents:
                                if verbose and not output_json:
                                    stores = "Qdrant" if meili is None else "Qdrant + MeiliSearch"
                                    progress.console.print(
                                        f"[dim]  Indexing {len(documents)} chunks to {stores}...[/dim]"
                                    )

                                _set_phase(f"indexing:{file_path.name}")
                                _drop_replaced_chunks()
                                qdrant_count, meili_count = dual_indexer.index_batch(documents)
                                _upsert_file_manifest(
                                    manifest_sync_manager,
                                    corpus,
                                    corpus_type,
                                    file_path,
                                    quick_hash,
                                    file_hash=file_hash,
                                    chunk_count=len(documents),
                                    quality_manifest=getattr(chunks, "quality_manifest", None),
                                )
                                total_chunks += len(documents)
                                total_qdrant += qdrant_count
                                total_meili += meili_count

                                if verbose and not output_json:
                                    embedded_size = sum(
                                        len(c["text"].encode("utf-8")) for c in chunks
                                    )
                                    progress.console.print(
                                        f"[green]  ✓ {file_path.name} — {len(chunks)} chunks, {format_size(embedded_size)} embedded[/green]"
                                    )
                            total_indexed += 1

                            # Periodically collect parent-owned Python objects.
                            # Native allocator cleanup is child-owned.
                            if total_indexed % 50 == 0:
                                gc.collect()

                            # Per-file memory probe — opt-in via verbose. Also always
                            # warn on suspicious single-file growth so leaks on
                            # unattended runs surface before jetsam kicks in.
                            # On Apple Silicon, MPS driver allocations are wired
                            # memory not reflected in RSS — we must watch Δdrv
                            # separately or the leak is invisible until SIGKILL.
                            try:
                                _mem_now = _mem_snapshot(embedding_client)
                                _rss_delta = _mem_now.rss_bytes - _mem_prev.rss_bytes
                                _drv_delta = (
                                    _mem_now.mps_driver_bytes - _mem_prev.mps_driver_bytes
                                    if _mem_now.mps_driver_bytes is not None
                                    and _mem_prev.mps_driver_bytes is not None
                                    else 0
                                )
                                if verbose and not output_json:
                                    progress.console.print(
                                        f"[dim]    mem: {_fmt_snap(_mem_now)} "
                                        f"({_fmt_snap_delta(_mem_now, _mem_prev)})[/dim]"
                                    )
                                _report_resource_warnings(_mem_now)
                                # Skip warn on first file: model load + PyTorch/MPS
                                # context init always spikes memory, not a leak signal.
                                if total_indexed > 1 and not output_json:
                                    if _rss_delta > 500 * 1024 * 1024:
                                        progress.console.print(
                                            f"[yellow]    mem-warn: RSS grew by "
                                            f"{_rss_delta / (1024**2):.0f}MB on this file "
                                            f"(now {_mem_now.rss_bytes / (1024**3):.2f}GB). "
                                            f"Possible leak — kill -USR1 {os.getpid()} for "
                                            f"detailed dump.[/yellow]"
                                        )
                                    # Δdrv warn disabled now that
                                    # PYTORCH_MPS_HIGH_WATERMARK_RATIO bounds the
                                    # MPS allocator — single-file Δdrv spikes are
                                    # normal allocator cycles (allocate, peak,
                                    # release), not leaks. Re-enable if the
                                    # watermark stops doing its job:
                                    # if _drv_delta > 100 * 1024 * 1024:
                                    #     progress.console.print(
                                    #         f"[yellow]    mem-warn: MPS driver grew by "
                                    #         f"{_drv_delta / (1024**2):.0f}MB on this file "
                                    #         f"(now {_mem_now.mps_driver_bytes / (1024**3):.2f}GB). "
                                    #         f"Unified memory leak — kill -USR1 {os.getpid()} for "
                                    #         f"detailed dump.[/yellow]"
                                    #     )
                                # Collect parent-owned Python objects after a
                                # large worker-reported memory delta. Native
                                # allocator cleanup remains child-owned.
                                if _drv_delta > 500 * 1024 * 1024:
                                    gc.collect()
                                _mem_prev = _mem_now
                            except Exception:
                                logger.debug("memory probe failed", exc_info=True)

                        except RemoteEmbeddingUnavailable:
                            # The `fail` policy ends the run (RDR-025).
                            raise
                        except Exception as e:
                            files_failed += 1
                            logger.error(f"Failed to process {file_path}: {e}")
                            if not output_json:
                                progress.console.print(
                                    f"[yellow]Warning: Failed to process {file_path.name}: {e}[/yellow]"
                                )

                                # Check if this is a GPU OOM error and provide helpful re-index command
                                error_str = str(e).lower()
                                gpu_oom_patterns = [
                                    "gpu produced invalid embeddings",
                                    "mps gpu memory exhausted",
                                    "oom corruption",
                                    "out of memory",
                                    "invalid buffer size",
                                ]
                                if any(pattern in error_str for pattern in gpu_oom_patterns):
                                    abs_path = file_path.absolute()
                                    reindex_cmd = (
                                        f'arc corpus sync {corpus} "{abs_path}" --force --no-gpu'
                                    )
                                    progress.console.print(
                                        f"[dim]  To re-index with CPU: {reindex_cmd}[/dim]"
                                    )

                        progress.advance(task, file_progress_weight)
                        _set_phase("idle")

            finally:
                _stop_mem_probe()

        # Print repair summary if in repair mode
        if repair and repair_results and not output_json:
            improved = [(n, o, s) for n, o, s, a in repair_results if a == "improved"]
            skipped = [(n, o, s) for n, o, s, a in repair_results if a == "skipped"]
            incomplete = [n for n, _, _, a in repair_results if a == "incomplete"]
            no_text = [n for n, _, _, a in repair_results if a == "no_text"]

            console.print("\n[bold]Repair Summary[/bold]")
            if improved:
                console.print(f"  [green]{len(improved)} improved[/green]")
            if skipped:
                console.print(f"  [yellow]{len(skipped)} skipped (no improvement)[/yellow]")
            if incomplete:
                console.print(f"  [blue]{len(incomplete)} re-indexed (incomplete chunks)[/blue]")
            if no_text:
                console.print(f"  [yellow]{len(no_text)} no text extracted[/yellow]")

        # Backfill MeiliSearch for files already in Qdrant but missing from MeiliSearch
        meili_backfilled = 0
        meili_backfill_chunks = 0
        meili_backfill_failed = 0

        if meili_backfill_paths and not force:
            if not output_json:
                console.print(
                    f"\n[blue]Backfilling {len(meili_backfill_paths)} files to MeiliSearch...[/blue]"
                )

            with AdaptiveProgress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                AdaptiveTimeRemainingColumn(),
                console=console,
                disable=output_json,
            ) as progress:
                backfill_task = progress.add_task("Backfilling...", total=len(meili_backfill_paths))
                meili_backfilled, meili_backfill_chunks, meili_backfill_failed = (
                    _backfill_qdrant_to_meili(
                        qdrant,
                        meili,
                        corpus,
                        meili_backfill_paths,
                        verbose,
                        output_json,
                        progress,
                        backfill_task,
                    )
                )

            total_meili += meili_backfill_chunks

        # Backfill Qdrant for files in MeiliSearch but missing from Qdrant
        # This requires re-processing the files since we need embeddings
        qdrant_backfilled = 0
        qdrant_backfill_chunks = 0
        qdrant_backfill_failed = 0

        if qdrant_backfill_paths and not force:
            if not output_json:
                console.print(
                    f"\n[blue]Backfilling {len(qdrant_backfill_paths)} files to Qdrant (requires embedding)...[/blue]"
                )

            # Need embedding client for Qdrant backfill
            use_gpu = not no_gpu and os.environ.get("ARC_NO_GPU", "").lower() not in ("1", "true")
            # --gpu is an explicit opt-in, so it also authorizes experimental CoreML
            embedding_client = EmbeddingClient(use_gpu=use_gpu, allow_experimental_coreml=use_gpu)
            embedding_clients.append(embedding_client)
            _report_embedding_backend(embedding_client, model_list, verbose, output_json)

            # Get model config for chunking
            first_model = model_list[0]
            if first_model in DEFAULT_MODELS:
                model_config = DEFAULT_MODELS[first_model].__dict__
            else:
                model_config = {
                    "chunk_size": 512,
                    "chunk_overlap": 50,
                    "char_to_token_ratio": 3.3,
                }

            # Calculate hard_max_chars from embedding model's max_seq_length
            embedding_model_config = EMBEDDING_MODELS.get(first_model, {})
            max_seq_length = embedding_model_config.get("max_seq_length", 8192)
            hard_max_chars = max_seq_length * 2

            # Pre-chunk code files for backfill in parallel if workers > 1
            backfill_pre_chunked: Dict[str, List[Dict[str, Any]]] = {}
            if corpus_type == "code" and effective_text_workers > 1:
                if not output_json:
                    print_info(
                        f"Parallel chunking {len(qdrant_backfill_paths)} code files for backfill..."
                    )
                backfill_pre_chunked = _parallel_chunk_code_files(
                    qdrant_backfill_paths,
                    model_config.get("chunk_size", 400),
                    model_config.get("chunk_overlap", 20),
                    effective_text_workers,
                    verbose,
                    output_json,
                    console,
                    hard_max_chars=hard_max_chars,
                )

            with AdaptiveProgress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                AdaptiveTimeRemainingColumn(),
                console=console,
                disable=output_json,
            ) as progress:
                backfill_task = progress.add_task(
                    "Backfilling Qdrant...", total=len(qdrant_backfill_paths)
                )

                for file_path_str in qdrant_backfill_paths:
                    file_path = Path(file_path_str)
                    progress.update(backfill_task, description=f"Backfilling {file_path.name}...")

                    try:
                        # Chunk file based on corpus type
                        if corpus_type == "pdf":
                            chunks = chunk_pdf_file(file_path, model_config)
                        elif corpus_type == "markdown":
                            chunks = chunk_markdown_file(
                                file_path,
                                model_config.get("chunk_size", 512),
                                model_config.get("chunk_overlap", 50),
                                hard_max_chars=hard_max_chars,
                            )
                        elif corpus_type == "code":
                            # Use pre-chunked data if available
                            if file_path_str in backfill_pre_chunked:
                                chunks = backfill_pre_chunked[file_path_str]
                            else:
                                chunks = chunk_code_file(
                                    file_path,
                                    model_config.get("chunk_size", 400),
                                    model_config.get("chunk_overlap", 20),
                                    hard_max_chars=hard_max_chars,
                                )
                        else:
                            progress.advance(backfill_task)
                            continue

                        if not chunks:
                            _upsert_file_manifest(
                                manifest_sync_manager,
                                corpus,
                                corpus_type,
                                file_path,
                                compute_quick_hash(file_path),
                                file_hash=compute_file_hash(file_path),
                                chunk_count=0,
                                quality_manifest=getattr(chunks, "quality_manifest", None),
                            )
                            qdrant_backfilled += 1
                            progress.advance(backfill_task)
                            continue

                        # Build Qdrant documents with embeddings
                        from qdrant_client.models import PointStruct

                        points = []
                        file_hash = compute_file_hash(file_path)
                        quick_hash = compute_quick_hash(file_path)
                        chunking_version = (
                            "code-ast:v1" if corpus_type == "code" else f"{corpus_type}:v1"
                        )

                        chunk_texts = [chunk["text"] for chunk in chunks]
                        model_embeddings = {}
                        for model in model_list:
                            model_embeddings[model] = embedding_client.embed(
                                chunk_texts, model, max_internal_batch=max_embedding_batch
                            )

                        for i, chunk in enumerate(chunks):
                            vectors = {}
                            for model in model_list:
                                embedding = model_embeddings[model][i]
                                if hasattr(embedding, "tolist"):
                                    vectors[model] = embedding.tolist()
                                else:
                                    vectors[model] = list(embedding)

                            # Build payload
                            payload = {
                                **persisted_metadata_fields(),
                                "text": chunk["text"],
                                "file_path": str(file_path.absolute()),
                                "filename": file_path.name,
                                "file_extension": logical_suffix(file_path),
                                "chunk_index": i,
                                "chunk_count": len(chunks),
                                "file_hash": file_hash,
                                "source_hash": file_hash,
                                "chunking_version": chunking_version,
                                "file_size": file_path.stat().st_size,
                                "quick_hash": quick_hash,
                            }

                            # Add type-specific metadata
                            chunk_meta = chunk.get("metadata", {})
                            if chunk_meta.get("quality_manifest"):
                                payload["quality_manifest"] = chunk_meta["quality_manifest"]
                            if corpus_type == "pdf":
                                if chunk_meta.get("page_number"):
                                    payload["page_number"] = chunk_meta["page_number"]
                                if chunk_meta.get("page_count"):
                                    payload["page_count"] = chunk_meta["page_count"]
                                if chunk_meta.get("extraction_floor"):
                                    payload["extraction_floor"] = True
                                for key in ("section_type", "section_title", "section_offset"):
                                    if chunk_meta.get(key) is not None:
                                        payload[key] = chunk_meta[key]
                                for key in (
                                    "ocr_confidence",
                                    "ocr_language",
                                    "ocr_pages_processed",
                                    "ocr_pages_failed",
                                    "ocr_low_confidence_word_count",
                                    "ocr_merge_strategy",
                                    "ocr_triggered_by",
                                ):
                                    if chunk_meta.get(key) is not None:
                                        payload[key] = chunk_meta[key]
                                payload["document_type"] = "pdf"
                            elif corpus_type == "code" and "quality_manifest" not in payload:
                                payload["quality_manifest"] = _build_quality_manifest(
                                    file_path=file_path,
                                    corpus_type="code",
                                    source_hash=file_hash,
                                    chunk_count=len(chunks),
                                    metadata=chunk_meta,
                                    extraction_method=chunk_meta.get("method"),
                                )

                            points.append(
                                PointStruct(id=str(uuid4()), vector=vectors, payload=payload)
                            )

                        # Upload to Qdrant
                        if points:
                            upsert_in_batches(
                                qdrant,
                                corpus,
                                points,
                                wait=True,
                                max_count=DualIndexer.DEFAULT_BATCH_SIZE,
                                delete_sent_on_failure=True,
                            )
                            _upsert_file_manifest(
                                manifest_sync_manager,
                                corpus,
                                corpus_type,
                                file_path,
                                quick_hash,
                                file_hash=file_hash,
                                chunk_count=len(points),
                                quality_manifest=getattr(chunks, "quality_manifest", None),
                            )
                            qdrant_backfill_chunks += len(points)

                            if verbose and not output_json:
                                embedded_size = sum(
                                    len(p.payload["text"].encode("utf-8")) for p in points
                                )
                                progress.console.print(
                                    f"[green]  ✓ {file_path.name} — {len(points)} chunks, {format_size(embedded_size)} embedded (Qdrant backfill)[/green]"
                                )

                        qdrant_backfilled += 1

                    except RemoteEmbeddingUnavailable:
                        # The `fail` policy ends the run (RDR-025).
                        raise
                    except Exception as e:
                        qdrant_backfill_failed += 1
                        logger.error(f"Failed to backfill {file_path_str} to Qdrant: {e}")
                        if not output_json:
                            progress.console.print(
                                f"[yellow]Warning: Failed to backfill {file_path.name}: {e}[/yellow]"
                            )

                    progress.advance(backfill_task)

            total_qdrant += qdrant_backfill_chunks

        # Orphan-aware prompt-policy stamp gate (C4) for full-directory force sync.
        if full_directory_force and not dry_run:
            from ..indexing.collection_metadata import prune_orphans_and_stamp

            stamp_sync = MetadataBasedSync(qdrant)
            gate_stats = {"files": total_indexed, "errors": files_failed}
            prune_warn = (
                None if output_json else (lambda m: console.print(f"[yellow]⚠ {m}[/yellow]"))
            )
            certification = prune_orphans_and_stamp(
                qdrant=qdrant,
                sync=stamp_sync,
                collection_name=corpus,
                collection_type=corpus_type,
                model=model_list,
                force=force,
                file_list=None,
                stats=gate_stats,
                on_disk_paths=all_discovered_paths,
                pre_run_paths=sync_pre_run_paths,
                prune=False,  # corpus sync uses --parity for orphan cleanup
                warn=prune_warn,
            )
            if policy_issues and not certification.get("stamped"):
                raise InvalidArgumentError(
                    "Full force sync did not certify the updated embedding policy: "
                    + "; ".join(policy_issues)
                    + ". Remove stale/orphaned vectors and rerun --force before "
                    "incremental sync."
                )
            if certification.get("stamped") and configured_models != normalized_configured_models:
                update_collection_metadata(qdrant, corpus, model=normalized_configured_models)

        _raise_if_sync_failures(files_failed, meili_backfill_failed, qdrant_backfill_failed)

        if not dry_run:
            if full_directory_count_sync:
                _stamp_full_directory_count_metadata(
                    qdrant,
                    corpus,
                    corpus_type,
                    all_discovered_paths,
                    discovered_git_roots,
                    files_failed,
                )
            if automatic_git_fast_path:
                _stamp_git_sync_heads(qdrant, corpus, metadata, all_dir_git_roots, clean_git_heads)
            _stamp_last_sync_metadata(qdrant, corpus, source_roots)

        # Output results
        data = {
            "corpus": corpus,
            "directories": [str(p) for p in dir_paths],
            "files_indexed": total_indexed,
            "files_skipped": already_indexed_count,
            "files_renamed": files_renamed,
            "stale_cleaned": stale_cleaned,
            "meili_backfilled": meili_backfilled,
            "meili_backfill_failed": meili_backfill_failed,
            "qdrant_backfilled": qdrant_backfilled,
            "qdrant_backfill_failed": qdrant_backfill_failed,
            "total_chunks": total_chunks,
            "qdrant_indexed": total_qdrant,
            "meili_indexed": total_meili,
            "meili_backfilled_chunks": meili_backfill_chunks,
            "qdrant_backfilled_chunks": qdrant_backfill_chunks,
            "models": model_list,
        }

        # Add repair results to JSON output
        if repair and repair_results:
            data["repair"] = {
                "improved": len([r for r in repair_results if r[3] == "improved"]),
                "skipped": len([r for r in repair_results if r[3] == "skipped"]),
                "incomplete": len([r for r in repair_results if r[3] == "incomplete"]),
                "no_text": len([r for r in repair_results if r[3] == "no_text"]),
                "policy_only_files": len(policy_only_paths),
                "policy_migration_deferred": bool(policy_only_paths and not repair_stale_policy),
                "details": [
                    {"file": n, "old_score": o, "new_score": s, "action": a}
                    for n, o, s, a in repair_results
                ],
            }

        if output_json:
            print_json(
                "success", f"Indexed {total_indexed} files ({total_chunks} chunks)", data=data
            )
        else:
            console.print(f"\n[green]✅ Sync complete for corpus '{corpus}'[/green]")

            # Renamed files (path update only, no re-indexing)
            if files_renamed > 0:
                console.print(f"   Renamed (path updated):   {files_renamed} files")

            # Stale paths cleaned
            if stale_cleaned > 0:
                console.print(f"   Stale paths cleaned:      {stale_cleaned} paths")

            # New files (indexed to both systems, or to Qdrant alone)
            if total_indexed > 0:
                label = "New files:" if meili is None else "New files (both systems):"
                console.print(f"   {label:<26}{total_indexed} files ({total_chunks} chunks)")

            # Already in both systems
            if already_indexed_count > 0:
                console.print(f"   Already synced:           {already_indexed_count} files")

            # MeiliSearch backfill (from Qdrant)
            if meili_backfilled > 0 or meili_backfill_failed > 0:
                status = f"{meili_backfilled} files ({meili_backfill_chunks} chunks)"
                if meili_backfill_failed > 0:
                    status += f" [yellow]({meili_backfill_failed} failed)[/yellow]"
                console.print(f"   Backfilled to MeiliSearch: {status}")

            # Qdrant backfill (requires re-embedding)
            if qdrant_backfilled > 0 or qdrant_backfill_failed > 0:
                status = f"{qdrant_backfilled} files ({qdrant_backfill_chunks} chunks)"
                if qdrant_backfill_failed > 0:
                    status += f" [yellow]({qdrant_backfill_failed} failed)[/yellow]"
                console.print(f"   Backfilled to Qdrant:      {status}")

            # Totals
            console.print(f"\n   Total in Qdrant:      {total_qdrant} vectors")
            if meili is not None:
                console.print(f"   Total in MeiliSearch: {total_meili} documents")

            console.print("\n[dim]Search with:[/dim]")
            console.print(f'  arc search semantic "your query" --corpus {corpus}')
            console.print(f'  arc search text "your query" --corpus {corpus}')

        # Post-verify if requested (uses same verifier as index commands)
        verification_result = None
        if verify:
            from ..indexing.verify import CollectionVerifier

            if not output_json:
                console.print("\n[dim]Verifying collection integrity...[/dim]")

            verifier = CollectionVerifier(qdrant)
            verification_result = verifier.verify_collection(corpus, verbose=verbose)
            verification_breakdown = _file_verification_breakdown(verification_result)

            if verification_result.is_healthy:
                if not output_json:
                    console.print(
                        f"[green]✓ Collection verified - all {verification_result.complete_items} files complete[/green]"
                    )
            else:
                repairable_paths = verification_breakdown["repairable_paths"]
                recovery_exhausted_paths = verification_breakdown["recovery_exhausted_paths"]
                if not output_json:
                    console.print(
                        f"[yellow]⚠ Verification found {verification_result.incomplete_items} "
                        "unhealthy files[/yellow]"
                    )
                    if repairable_paths:
                        console.print(
                            f"[yellow]{len(repairable_paths)} files can be repaired[/yellow]"
                        )
                        for item in repairable_paths[:5]:
                            console.print(f"  [yellow]{item}[/yellow]")
                    if recovery_exhausted_paths:
                        console.print(
                            f"[yellow]{len(recovery_exhausted_paths)} degraded files remain "
                            "after OCR; automatic recovery is exhausted[/yellow]"
                        )
                    if repairable_paths:
                        console.print(
                            f"[dim]Run 'arc corpus repair {corpus}' to re-index eligible files[/dim]"
                        )

            data["verification"] = {
                "is_healthy": verification_result.is_healthy,
                "total_files": verification_result.total_items,
                "complete_files": verification_result.complete_items,
                "incomplete_files": verification_result.incomplete_items,
                "repairable_files": verification_breakdown["repairable_files"],
                "degraded_files": verification_breakdown["degraded_files"],
                "recovery_exhausted_files": verification_breakdown["recovery_exhausted_files"],
            }

        # Log successful operation (RDR-018)
        interaction_logger.finish(
            result_count=total_indexed,
            total_chunks=total_chunks,
        )

    except KeyboardInterrupt:
        # Handle Ctrl-C gracefully - this can happen during embedding which blocks in native code
        interaction_logger.finish(error="interrupted by user")
        if not output_json:
            console.print("\n[yellow]Interrupted - sync cancelled[/yellow]")
        else:
            print_json("error", "Sync interrupted by user", data={"interrupted": True})
        sys.exit(130)  # Standard exit code for SIGINT
    except (InvalidArgumentError, ResourceNotFoundError):
        interaction_logger.finish(error="invalid argument or resource not found")
        raise
    except Exception as e:
        interaction_logger.finish(error=str(e))
        print_error(f"Failed to sync directory: {e}", output_json)
        sys.exit(1)
    finally:
        _finalize_embedding_clients(
            embedding_clients, locals().get("model_list", []), verbose, output_json
        )


def _qdrant_paths_missing_from_meili(
    sync_manager,
    corpus: str,
    qdrant_file_paths: Set[str],
    meili_file_paths: Set[str],
) -> Set[str]:
    """Qdrant-indexed paths whose chunks are absent from MeiliSearch.

    PDF alias paths are excluded: their chunks live under the canonical path,
    so MeiliSearch never holds documents for them and backfill has nothing to copy.
    """
    return qdrant_file_paths - meili_file_paths - sync_manager.get_alias_file_paths(corpus)


def _qdrant_point_count(qdrant, corpus: str, path: str) -> int:
    """Exact number of chunk points stored under one file_path."""
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    return qdrant.count(
        collection_name=corpus,
        count_filter=metadata_exclusion_filter(
            Filter(must=[FieldCondition(key="file_path", match=MatchValue(value=path))])
        ),
        exact=True,
    ).count


def _reconcile_parity_paths(
    qdrant,
    sync_manager,
    corpus: str,
    qdrant_file_paths: Set[str],
    meili_file_paths: Set[str],
) -> Dict[str, Set[str]]:
    """Split the path differences between the systems by what Qdrant really stores.

    When manifests are authoritative, qdrant_file_paths holds manifest paths,
    which disagree with the stored chunks in two ways:

    - empty_files: a manifest with no chunks (an empty file). Neither system
      holds content for it, so there is nothing to backfill.
    - manifest_missing: chunks whose manifest was never written or was lost.
      The content is in Qdrant; it needs its manifest rebuilt, not a re-embed.

    The remaining differences are missing_from_meili and missing_from_qdrant.
    Only candidate paths are counted, so this stays cheap when in parity.
    """
    candidates_for_meili = _qdrant_paths_missing_from_meili(
        sync_manager, corpus, qdrant_file_paths, meili_file_paths
    )
    candidates_for_qdrant = meili_file_paths - qdrant_file_paths
    result: Dict[str, Set[str]] = {
        "missing_from_meili": set(),
        "missing_from_qdrant": set(),
        "empty_files": set(),
        "manifest_missing": set(),
    }
    for path in candidates_for_meili:
        has_chunks = _qdrant_point_count(qdrant, corpus, path) > 0
        result["missing_from_meili" if has_chunks else "empty_files"].add(path)
    for path in candidates_for_qdrant:
        has_chunks = _qdrant_point_count(qdrant, corpus, path) > 0
        result["manifest_missing" if has_chunks else "missing_from_qdrant"].add(path)
    return result


def _plan_parity_backfill(
    qdrant,
    sync_manager,
    corpus: str,
    corpus_type: str,
    qdrant_file_paths: Set[str],
    meili_file_paths: Set[str],
    *,
    dry_run: bool,
    output_json: bool,
) -> Tuple[List[str], List[str]]:
    """Choose the files `sync --parity` backfills in each direction.

    Reconciles manifests with stored chunks first: empty files need no
    backfill, and files whose chunks lost their manifest get the manifest
    rebuilt (skipped on dry runs) rather than being re-embedded. Only files
    still on disk are backfilled. Returns (to MeiliSearch, to Qdrant).
    """
    reconciled = _reconcile_parity_paths(
        qdrant, sync_manager, corpus, qdrant_file_paths, meili_file_paths
    )
    manifest_missing = sorted(reconciled["manifest_missing"])
    if manifest_missing:
        if dry_run:
            if not output_json:
                print_info(f"Would rebuild {len(manifest_missing)} file records from stored chunks")
        else:
            rebuilt = [
                path
                for path in manifest_missing
                if sync_manager.rebuild_file_manifest(corpus, path, store_type=corpus_type)
            ]
            if not output_json:
                print_info(f"Rebuilt {len(rebuilt)} file records from stored chunks")
    return (
        sorted(p for p in reconciled["missing_from_meili"] if Path(p).exists()),
        sorted(p for p in reconciled["missing_from_qdrant"] if Path(p).exists()),
    )


def _classify_meili_orphans(
    qdrant,
    sync_manager,
    corpus: str,
    paths: List[str],
    force_prune: bool = False,
) -> Dict[str, List[str]]:
    """Decide which MeiliSearch-only paths missing from disk are safe to prune.

    A path is "referenced" (never pruned) when Qdrant still holds chunks for
    it or a manifest names it as a duplicate PDF's canonical path; a missing
    manifest is not proof the content is gone. Otherwise it is "dir_missing"
    when its parent directory is also gone, which looks more like an
    unmounted volume than a deletion, unless force_prune is set. The rest
    are "prunable".
    """
    canonical_paths = set()
    if file_manifests_ready(qdrant, corpus):
        canonical_paths = {
            str(Path(payload["canonical_path"]).absolute())
            for payload in sync_manager.get_file_manifest_snapshot(corpus).values()
            if payload.get("canonical_path")
        }

    result: Dict[str, List[str]] = {"prunable": [], "dir_missing": [], "referenced": []}
    for path in sorted(paths):
        if path in canonical_paths or _qdrant_point_count(qdrant, corpus, path) > 0:
            result["referenced"].append(path)
        elif not force_prune and not Path(path).parent.exists():
            result["dir_missing"].append(path)
        else:
            result["prunable"].append(path)
    return result


def _fetch_chunks_for_files_bulk(
    qdrant,
    corpus: str,
    file_paths_needed: Set[str],
    verbose: bool,
    output_json: bool,
    console,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Optional[str]]:
    """Fetch chunks for multiple files with a single scroll through Qdrant.

    Instead of one filtered query per file (which causes O(files × total_chunks)
    filtering operations in Qdrant), this scrolls through the collection once
    and collects chunks for files in the needed set.

    This is O(total_chunks) but with far fewer requests than the per-file approach,
    dramatically reducing Qdrant CPU usage for large collections.

    Args:
        qdrant: Qdrant client
        corpus: Collection name
        file_paths_needed: Set of file paths that need chunks fetched
        verbose: Show verbose output
        output_json: JSON output mode (suppresses progress)
        console: Rich console for output

    Returns:
        Tuple of (dict mapping file_path -> list of MeiliSearch docs, error or None)
    """
    from collections import defaultdict

    chunks_by_file: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    offset = None
    points_scanned = 0
    files_found: Set[str] = set()

    try:
        while True:
            points, offset = qdrant.scroll(
                collection_name=corpus,
                # Manifest points carry a file_path but are bookkeeping, not
                # content. Including them uploads a phantom chunk per file and
                # leaves parity permanently mismatched.
                scroll_filter=metadata_exclusion_filter(),
                limit=1000,  # Large batches for efficiency
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            if not points:
                break

            for point in points:
                payload = point.payload or {}

                # Manifest points are bookkeeping that also carry a file_path.
                # The scroll filter excludes them server-side; this guard keeps
                # legacy points without the indexed flag out of MeiliSearch too.
                if payload.get(METADATA_PAYLOAD_KEY):
                    continue

                file_path = payload.get("file_path")

                # Only collect for files we need
                if file_path and file_path in file_paths_needed:
                    files_found.add(file_path)

                    # The same projection a Qdrant text hit takes, so the
                    # document carries to_meilisearch_doc's fields under its
                    # names (project, branch, language), not the payload's.
                    meili_doc = {
                        **persisted_metadata_fields(),
                        "content": "",
                        "filename": "",
                        "file_extension": "",
                        "chunk_index": 0,
                        **qdrant_payload_to_meilisearch_doc(point.id, payload),
                    }

                    chunks_by_file[file_path].append(meili_doc)

            points_scanned += len(points)

            # Progress indicator for long scrolls
            if verbose and not output_json and points_scanned % 50000 == 0:
                console.print(
                    f"[dim]  Scanned {points_scanned:,} Qdrant points, "
                    f"found {len(files_found)}/{len(file_paths_needed)} files...[/dim]"
                )

            if offset is None:
                break

        if verbose and not output_json:
            total_chunks = sum(len(docs) for docs in chunks_by_file.values())
            console.print(
                f"[dim]  Bulk fetch complete: scanned {points_scanned:,} points, "
                f"collected {total_chunks:,} chunks for {len(files_found)} files[/dim]"
            )

        return dict(chunks_by_file), None

    except Exception as e:
        return {}, str(e)


def _fetch_git_metadata_for_files(
    qdrant,
    corpus: str,
    file_paths_needed: Set[str],
    console,
    output_json: bool,
) -> Dict[str, Dict[str, Any]]:
    """Fetch git metadata by scrolling Qdrant once, bounded to needed files.

    Instead of making one request per file, this scrolls through all Qdrant
    points once and only stores metadata for files in the needed set.
    This is O(total_points) but with far fewer requests than O(files_needed).

    Args:
        qdrant: Qdrant client
        corpus: Corpus/collection name
        file_paths_needed: Set of file paths that need git metadata
        console: Rich console for output
        output_json: JSON output mode (suppresses progress)

    Returns:
        Dict mapping file_path -> git metadata dict
    """
    git_metadata_by_file: Dict[str, Dict[str, Any]] = {}
    offset = None
    points_scanned = 0

    while True:
        points, offset = qdrant.scroll(
            collection_name=corpus,
            scroll_filter=metadata_exclusion_filter(),
            limit=1000,
            offset=offset,
            with_payload=[
                "file_path",
                "git_project_identifier",
                "git_project_name",
                "git_branch",
                "git_commit_hash",
                "git_version_identifier",
            ],
            with_vectors=False,
        )
        if not points:
            break

        for point in points:
            file_path = point.payload.get("file_path")
            # Only store if file is in our needed set and has git metadata
            if file_path in file_paths_needed and point.payload.get("git_project_identifier"):
                if file_path not in git_metadata_by_file:
                    project_name = point.payload.get("git_project_name")
                    branch = point.payload.get("git_branch")
                    commit_hash = point.payload.get("git_commit_hash")

                    # Compute git_version_identifier if we have the required fields
                    version_id = point.payload.get("git_version_identifier")
                    if not version_id and project_name and branch and commit_hash:
                        version_id = f"{project_name}#{branch}@{commit_hash[:7]}"

                    git_metadata_by_file[file_path] = {
                        "git_project_identifier": point.payload.get("git_project_identifier"),
                        "git_project_name": project_name,
                        "git_branch": branch,
                        "git_commit_hash": commit_hash,
                        "git_version_identifier": version_id,
                    }

        points_scanned += len(points)
        if not output_json and points_scanned % 10000 == 0:
            console.print(f"[dim]  Scanned {points_scanned} Qdrant points...[/dim]")

        if offset is None:
            break

    return git_metadata_by_file


def _repair_meili_metadata(
    qdrant,
    meili: FullTextClient,
    corpus: str,
    output_json: bool,
    console,
) -> Tuple[int, int]:
    """Repair MeiliSearch documents with missing git metadata from Qdrant.

    For code corpora, finds MeiliSearch documents missing git_project_identifier
    and updates them with metadata from corresponding Qdrant points.

    Args:
        qdrant: Qdrant client
        meili: MeiliSearch client
        corpus: Corpus name
        output_json: JSON output mode
        console: Rich console for output

    Returns:
        Tuple of (documents_updated, documents_failed)
    """
    # Step 1: Find MeiliSearch documents missing git_project_identifier or git_version_identifier
    # Use get_documents API (not search) to iterate through ALL documents
    docs_to_repair = []
    docs_needing_version_id = []  # Docs that have git metadata but missing version_identifier
    batch_size = 1000

    if not output_json:
        console.print("[dim]Scanning MeiliSearch for documents missing git metadata...[/dim]")

    repair_fields = [
        "id",
        "file_path",
        "chunk_index",
        "git_project_identifier",
        "git_project_name",
        "git_branch",
        "git_commit_hash",
        "git_version_identifier",
    ]
    backend = MeiliTextBackend(meili)
    for doc in backend.iter_documents(corpus, repair_fields, batch_size=batch_size):
        has_git_id = bool(doc.get("git_project_identifier"))
        doc_id = doc.get("id")
        file_path = doc.get("file_path")
        chunk_index = doc.get("chunk_index", 0)
        project_name = doc.get("git_project_name")
        branch = doc.get("git_branch")
        commit_hash = doc.get("git_commit_hash")

        # Check if git_project_identifier is missing - needs full repair from Qdrant
        if not has_git_id:
            docs_to_repair.append(
                {
                    "id": doc_id,
                    "file_path": file_path,
                    "chunk_index": chunk_index,
                }
            )
        # Check if doc has git metadata but version_identifier is missing or incorrect
        elif project_name and branch and commit_hash:
            expected_version_id = f"{project_name}#{branch}@{commit_hash[:7]}"
            # Repair if missing OR if format doesn't match expected
            if doc.get("git_version_identifier") != expected_version_id:
                docs_needing_version_id.append(
                    {
                        "id": doc_id,
                        **persisted_metadata_fields(),
                        "git_version_identifier": expected_version_id,
                    }
                )

    if not docs_to_repair and not docs_needing_version_id:
        if not output_json:
            console.print("[green]✓ No documents need metadata repair[/green]")
        return 0, 0

    if not output_json:
        if docs_to_repair:
            console.print(
                f"[blue]Found {len(docs_to_repair)} documents missing git metadata[/blue]"
            )
        if docs_needing_version_id:
            console.print(
                f"[blue]Found {len(docs_needing_version_id)} documents needing git_version_identifier repair[/blue]"
            )

    # Step 2: Build a map of file_path -> git metadata from Qdrant (only if needed)
    updates = []
    if docs_to_repair:
        # Get unique file paths that need repair
        file_paths_needed = set(d["file_path"] for d in docs_to_repair if d["file_path"])

        if not output_json:
            console.print(
                f"[dim]Scanning Qdrant for git metadata ({len(file_paths_needed)} files needed)...[/dim]"
            )

        # Single scroll through Qdrant, bounded to needed files
        git_metadata_by_file = _fetch_git_metadata_for_files(
            qdrant, corpus, file_paths_needed, console, output_json
        )

        if git_metadata_by_file:
            if not output_json:
                console.print(
                    f"[dim]Found git metadata for {len(git_metadata_by_file)} files[/dim]"
                )

            # Step 3: Build update documents from Qdrant metadata
            for doc in docs_to_repair:
                file_path = doc.get("file_path")
                if file_path and file_path in git_metadata_by_file:
                    git_meta = git_metadata_by_file[file_path]
                    update_doc = {"id": doc["id"], **persisted_metadata_fields(), **git_meta}
                    updates.append(update_doc)
        elif not output_json:
            console.print("[yellow]No git metadata found in Qdrant to use for repair[/yellow]")

    # Add docs that just need git_version_identifier computed (no Qdrant lookup needed)
    updates.extend(docs_needing_version_id)

    if not updates:
        if not output_json:
            console.print("[yellow]No documents matched for update[/yellow]")
        return 0, 0

    # Step 4: Update MeiliSearch documents in batches
    if not output_json:
        console.print(f"[blue]Updating {len(updates)} documents in MeiliSearch...[/blue]")

    docs_updated = 0
    docs_failed = 0
    update_batch_size = 1000

    try:
        for i in range(0, len(updates), update_batch_size):
            batch = updates[i : i + update_batch_size]
            try:
                # Partial updates merge into the existing docs by id
                backend.update_documents(corpus, batch)
                docs_updated += len(batch)
            except Exception as e:
                logger.error(f"Failed to update batch: {e}")
                docs_failed += len(batch)

        if not output_json:
            console.print(f"[green]✓ Updated {docs_updated} documents with git metadata[/green]")
            if docs_failed > 0:
                console.print(f"[yellow]  {docs_failed} documents failed to update[/yellow]")

    except Exception as e:
        logger.error(f"Failed to repair metadata: {e}")
        if not output_json:
            console.print(f"[red]Failed to repair metadata: {e}[/red]")
        return docs_updated, len(updates) - docs_updated

    return docs_updated, docs_failed


def _backfill_qdrant_to_meili(
    qdrant,
    meili: FullTextClient,
    corpus: str,
    file_paths: List[str],
    verbose: bool,
    output_json: bool,
    progress,
    backfill_task,
    batch_size: int = 1000,
) -> tuple:
    """Backfill files from Qdrant to MeiliSearch.

    Copies chunk data from Qdrant to MeiliSearch without needing file access.
    Uses a single bulk scroll through Qdrant (much faster than per-file queries)
    then uploads to MeiliSearch.

    ATOMICITY: Each file is uploaded as a complete unit. If the process is
    interrupted, files are either fully indexed or not at all - no partial
    file indexing. Re-running parity will pick up any incomplete files.

    Args:
        qdrant: Qdrant client
        meili: MeiliSearch client
        corpus: Corpus name
        file_paths: List of file paths to backfill
        verbose: Show verbose output
        output_json: JSON output mode
        progress: Rich progress instance
        backfill_task: Progress task ID
        batch_size: Max documents per upload batch (default: 1000)

    Returns:
        Tuple of (files_success, chunks_success, files_failed)
    """
    files_success = 0
    files_failed = 0
    chunks_success = 0

    backend = MeiliTextBackend(meili)

    # Track completed file uploads (for atomicity)
    upload_tasks_by_file: Dict[str, List[int]] = {}  # file_path -> [task_uids]
    completed_files: Set[str] = set()

    def upload_file_chunks(file_path: str, docs: List[Dict[str, Any]]) -> bool:
        """Upload all chunks for a single file atomically.

        Returns True if upload was queued successfully.
        """
        if not docs:
            return True

        try:
            task_uids = []

            # Upload in batches, but track all tasks for this file
            for i in range(0, len(docs), batch_size):
                batch = docs[i : i + batch_size]
                task_uids.append(backend.enqueue_documents(corpus, batch))

            # Track tasks for this file
            upload_tasks_by_file[file_path] = task_uids

            if verbose and not output_json:
                progress.console.print(
                    f"[dim]  Queued {len(docs)} chunks for {Path(file_path).name} "
                    f"({len(task_uids)} batch{'es' if len(task_uids) > 1 else ''})[/dim]"
                )
            return True

        except Exception as e:
            logger.error(f"Failed to queue upload for {file_path}: {e}")
            return False

    # Phase 1: Bulk fetch all needed chunks with single Qdrant scroll
    # This is dramatically faster than per-file filtered queries
    progress.update(backfill_task, description="Fetching chunks from Qdrant (bulk scroll)...")

    file_paths_set = set(file_paths)
    chunks_by_file, fetch_error = _fetch_chunks_for_files_bulk(
        qdrant, corpus, file_paths_set, verbose, output_json, progress.console
    )

    if fetch_error:
        logger.error(f"Bulk fetch from Qdrant failed: {fetch_error}")
        if not output_json:
            progress.console.print(
                f"[red]Error: Failed to fetch chunks from Qdrant: {fetch_error}[/red]"
            )
        return 0, 0, len(file_paths)

    # Phase 2: Upload chunks to MeiliSearch
    progress.update(backfill_task, description="Uploading to MeiliSearch...")

    for file_path in file_paths:
        docs = chunks_by_file.get(file_path, [])
        if docs:
            # Upload all chunks for this file as a unit
            if upload_file_chunks(file_path, docs):
                files_success += 1
                chunks_success += len(docs)
            else:
                files_failed += 1
        else:
            # No chunks found in Qdrant for this file
            # This shouldn't happen if parity detected the file correctly
            files_success += 1
            if verbose and not output_json:
                progress.console.print(
                    f"[yellow]Warning: No chunks found for {Path(file_path).name}[/yellow]"
                )

        progress.advance(backfill_task)

    # Wait for all upload tasks to complete, tracking per-file success
    all_task_uids = []
    for task_uids in upload_tasks_by_file.values():
        all_task_uids.extend(task_uids)

    if all_task_uids:
        # Create a new progress task for waiting on uploads
        wait_task = progress.add_task("Waiting for uploads...", total=len(all_task_uids))

        # Wait for all tasks
        task_results: Dict[int, bool] = {}  # task_uid -> success
        for task_uid in all_task_uids:
            try:
                status, error = backend.wait_for_task(task_uid, timeout_ms=180000)
                task_results[task_uid] = status == "succeeded"
                if status == "failed":
                    logger.error(f"Upload task {task_uid} failed: {error}")
            except Exception as e:
                task_results[task_uid] = False
                logger.error(f"Upload task {task_uid} error: {e}")

            progress.advance(wait_task)

        # Check which files completed successfully (all their tasks succeeded)
        files_with_failed_uploads = []
        for file_path, task_uids in upload_tasks_by_file.items():
            all_succeeded = all(task_results.get(uid, False) for uid in task_uids)
            if all_succeeded:
                completed_files.add(file_path)
            else:
                files_with_failed_uploads.append(file_path)
                # Adjust counts - file upload failed
                files_success -= 1
                files_failed += 1

        if files_with_failed_uploads:
            if not output_json:
                progress.console.print(
                    f"[yellow]Warning: {len(files_with_failed_uploads)} files had upload failures[/yellow]"
                )
                if verbose:
                    for fp in files_with_failed_uploads[:5]:
                        progress.console.print(f"[yellow]  - {Path(fp).name}[/yellow]")
                    if len(files_with_failed_uploads) > 5:
                        progress.console.print(
                            f"[yellow]  ... and {len(files_with_failed_uploads) - 5} more[/yellow]"
                        )

            # Clean up partial uploads from MeiliSearch so they can be retried
            # This ensures failed files aren't seen as "synced" on the next parity run
            if not output_json:
                progress.console.print("[dim]Cleaning up partial uploads for failed files...[/dim]")
            try:
                backend.delete_files(corpus, files_with_failed_uploads)
                if not output_json:
                    progress.console.print(
                        f"[dim]  Cleaned up {len(files_with_failed_uploads)} partial file uploads[/dim]"
                    )
            except Exception as cleanup_error:
                logger.warning(f"Failed to clean up partial uploads: {cleanup_error}")
                if not output_json:
                    progress.console.print(
                        f"[yellow]Warning: Could not clean up partial uploads: {cleanup_error}[/yellow]"
                    )
                    progress.console.print(
                        "[yellow]These files may appear synced but have incomplete data. "
                        "Run parity again to retry.[/yellow]"
                    )

    if verbose and not output_json:
        progress.console.print(
            f"[green]  ✓ {len(completed_files)} files, {chunks_success} chunks uploaded to MeiliSearch[/green]"
        )

    return files_success, chunks_success, files_failed


def _parallel_chunk_code_files(
    file_paths: List[str],
    chunk_size: int,
    chunk_overlap: int,
    workers: int,
    verbose: bool,
    output_json: bool,
    console,
    hard_max_chars: Optional[int] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Pre-chunk code files in parallel using ProcessPoolExecutor.

    Args:
        file_paths: List of file paths to chunk
        chunk_size: Target chunk size in tokens
        chunk_overlap: Overlap between chunks in tokens
        workers: Number of parallel workers
        verbose: Show verbose output
        output_json: JSON output mode
        console: Rich console for output
        hard_max_chars: Absolute max chars per chunk to prevent embedding OOM.
                       Based on embedding model's max_seq_length × 2.

    Returns:
        Dict mapping file_path -> list of chunk dicts
    """
    chunked_files = {}
    errors = []

    if workers <= 1:
        # Sequential mode
        for file_path in file_paths:
            file_path_str, chunks, error = _chunk_code_file_worker(
                file_path, chunk_size, chunk_overlap, hard_max_chars
            )
            if error:
                errors.append((file_path_str, error))
            elif chunks:
                chunked_files[file_path_str] = chunks
        return chunked_files

    # Parallel mode - use shared utilities for consistent fork context and signal handling
    executor = None
    try:
        executor = create_process_pool(max_workers=workers)
        futures = {
            executor.submit(
                _chunk_code_file_worker, fp, chunk_size, chunk_overlap, hard_max_chars
            ): fp
            for fp in file_paths
        }

        for future in as_completed(futures):
            fp = futures[future]
            try:
                file_path_str, chunks, error = future.result()
                if error:
                    errors.append((file_path_str, error))
                    if verbose and not output_json:
                        console.print(
                            f"[yellow]  Chunking error for {Path(file_path_str).name}: {error}[/yellow]"
                        )
                elif chunks:
                    chunked_files[file_path_str] = chunks
            except Exception as e:
                # Worker process was killed (SIGSEGV/OOM in tree-sitter on macOS).
                # Recover by re-chunking in-process with line-based splitting so
                # the file is still indexed rather than silently dropped.
                logger.warning(f"Worker crash for {fp}: {e} — retrying with line-based chunking")
                try:
                    file_path_str, chunks, error = _chunk_code_file_worker(
                        fp,
                        chunk_size,
                        chunk_overlap,
                        hard_max_chars,
                        max_ast_size=0,  # force line-based for all files
                    )
                    if error:
                        errors.append((file_path_str, error))
                    elif chunks:
                        chunked_files[file_path_str] = chunks
                except Exception as retry_e:
                    errors.append((fp, str(retry_e)))
                    logger.error(f"Retry also failed for {fp}: {retry_e}")

        # Clean up
        del futures

    except KeyboardInterrupt:
        if not output_json:
            console.print("\n[yellow]Interrupted - shutting down workers...[/yellow]")
        raise
    finally:
        if executor:
            executor.shutdown(wait=False, cancel_futures=True)

    gc.collect()

    if verbose and not output_json and errors:
        console.print(f"[yellow]  {len(errors)} files had chunking errors[/yellow]")

    return chunked_files


def _backfill_meili_to_qdrant(
    qdrant,
    embedding_client: EmbeddingClient,
    corpus: str,
    corpus_type: str,
    model_list: List[str],
    model_config: Dict[str, Any],
    file_paths: List[str],
    verbose: bool,
    output_json: bool,
    progress,
    backfill_task,
    text_workers: int = 1,
    max_embedding_batch: Optional[int] = None,
) -> tuple:
    """Backfill files from MeiliSearch to Qdrant.

    Re-chunks files and generates embeddings. Requires file access.
    Files that don't exist on disk are skipped with a warning.

    Args:
        qdrant: Qdrant client
        embedding_client: Embedding client
        corpus: Corpus name
        corpus_type: Type of corpus (pdf, code, markdown)
        model_list: List of embedding model names
        model_config: Chunking configuration
        file_paths: List of file paths to backfill
        verbose: Show verbose output
        output_json: JSON output mode
        progress: Rich progress instance
        backfill_task: Progress task ID
        text_workers: Number of parallel workers for code chunking (1=sequential)
        max_embedding_batch: Optional cap passed to the embedding client

    Returns:
        Tuple of (files_success, chunks_success, files_failed, skipped_paths)
    """
    from qdrant_client.models import PointStruct

    manifest_sync_manager = MetadataBasedSync(qdrant)
    files_success = 0
    chunks_success = 0
    files_failed = 0
    skipped_paths = []

    # Calculate hard_max_chars from embedding model's max_seq_length
    first_model = model_list[0] if model_list else "jina-code"
    embedding_model_config = EMBEDDING_MODELS.get(first_model, {})
    max_seq_length = embedding_model_config.get("max_seq_length", 8192)
    hard_max_chars = max_seq_length * 2

    # For code corpora with parallel workers, pre-chunk all files in parallel
    pre_chunked_files: Dict[str, List[Dict[str, Any]]] = {}
    if corpus_type == "code" and text_workers > 1:
        # Filter to existing files first
        existing_files = []
        for fp in file_paths:
            if Path(fp).exists():
                existing_files.append(fp)
            else:
                skipped_paths.append(fp)

        if existing_files:
            progress.update(
                backfill_task, description=f"Parallel chunking {len(existing_files)} code files..."
            )
            pre_chunked_files = _parallel_chunk_code_files(
                existing_files,
                model_config.get("chunk_size", 400),
                model_config.get("chunk_overlap", 20),
                text_workers,
                verbose,
                output_json,
                progress.console,
                hard_max_chars=hard_max_chars,
            )
            if verbose and not output_json:
                progress.console.print(
                    f"[dim]  Pre-chunked {len(pre_chunked_files)} files in parallel[/dim]"
                )

    for file_path_str in file_paths:
        file_path = Path(file_path_str)
        progress.update(backfill_task, description=f"Backfilling {file_path.name}...")

        # Check if file exists on disk (already checked for pre-chunked code)
        if file_path_str in skipped_paths:
            if not output_json:
                progress.console.print(
                    f"[yellow]  ⚠ {file_path.name}: File not found, skipping[/yellow]"
                )
            progress.advance(backfill_task)
            continue

        if not file_path.exists():
            skipped_paths.append(file_path_str)
            if not output_json:
                progress.console.print(
                    f"[yellow]  ⚠ {file_path.name}: File not found, skipping[/yellow]"
                )
            progress.advance(backfill_task)
            continue

        try:
            # Skip oversized code files before chunking
            if corpus_type == "code":
                file_size = file_path.stat().st_size
                if file_size > _MAX_CODE_FILE_SIZE:
                    logger.warning(
                        f"Skipping {file_path.name}: {format_size(file_size)} exceeds "
                        f"{format_size(_MAX_CODE_FILE_SIZE)} limit (likely generated/data file)"
                    )
                    if not output_json:
                        progress.console.print(
                            f"[yellow]  Skipping {file_path.name} — {format_size(file_size)} "
                            f"exceeds {format_size(_MAX_CODE_FILE_SIZE)} limit "
                            f"(likely generated/data file)[/yellow]"
                        )
                    progress.advance(backfill_task)
                    continue

            # Chunk file based on corpus type
            chunks = None

            if corpus_type == "code" and file_path_str in pre_chunked_files:
                # Use pre-chunked results
                chunks = pre_chunked_files[file_path_str]
            elif corpus_type == "pdf":
                chunks = chunk_pdf_file(file_path, model_config)
            elif corpus_type == "markdown":
                chunks = chunk_markdown_file(
                    file_path,
                    model_config.get("chunk_size", 512),
                    model_config.get("chunk_overlap", 50),
                    hard_max_chars=hard_max_chars,
                )
            elif corpus_type == "code":
                # Sequential chunking for code (workers=1 or file not in pre-chunked)
                chunks = chunk_code_file(
                    file_path,
                    model_config.get("chunk_size", 400),
                    model_config.get("chunk_overlap", 20),
                    hard_max_chars=hard_max_chars,
                )
            else:
                progress.advance(backfill_task)
                continue

            if not chunks:
                _upsert_file_manifest(
                    manifest_sync_manager,
                    corpus,
                    corpus_type,
                    file_path,
                    compute_quick_hash(file_path),
                    file_hash=compute_file_hash(file_path),
                    chunk_count=0,
                    quality_manifest=getattr(chunks, "quality_manifest", None),
                )
                files_success += 1
                progress.advance(backfill_task)
                continue

            # Build Qdrant documents with embeddings
            points = []
            file_hash = compute_file_hash(file_path)
            quick_hash = compute_quick_hash(file_path)
            chunking_version = "code-ast:v1" if corpus_type == "code" else f"{corpus_type}:v1"

            chunk_texts = [
                chunk.get("text") if isinstance(chunk, dict) else chunk.content for chunk in chunks
            ]
            model_embeddings = {}
            for model in model_list:
                model_embeddings[model] = embedding_client.embed(
                    chunk_texts, model, max_internal_batch=max_embedding_batch
                )

            for i, chunk in enumerate(chunks):
                vectors = {}
                chunk_text = chunk_texts[i]
                for model in model_list:
                    embedding = model_embeddings[model][i]
                    if hasattr(embedding, "tolist"):
                        vectors[model] = embedding.tolist()
                    else:
                        vectors[model] = list(embedding)

                # Build payload
                payload = {
                    **persisted_metadata_fields(),
                    "text": chunk_text,
                    "file_path": str(file_path.absolute()),
                    "filename": file_path.name,
                    "file_extension": logical_suffix(file_path),
                    "chunk_index": i,
                    "chunk_count": len(chunks),
                    "file_hash": file_hash,
                    "source_hash": file_hash,
                    "chunking_version": chunking_version,
                    "file_size": file_path.stat().st_size,
                    "quick_hash": quick_hash,
                }

                # Add type-specific metadata
                chunk_meta = chunk.get("metadata", {}) if isinstance(chunk, dict) else {}
                if chunk_meta.get("quality_manifest"):
                    payload["quality_manifest"] = chunk_meta["quality_manifest"]
                if corpus_type == "pdf":
                    if chunk_meta.get("page_number"):
                        payload["page_number"] = chunk_meta["page_number"]
                    if chunk_meta.get("page_count"):
                        payload["page_count"] = chunk_meta["page_count"]
                    if chunk_meta.get("extraction_floor"):
                        payload["extraction_floor"] = True
                    for key in ("section_type", "section_title", "section_offset"):
                        if chunk_meta.get(key) is not None:
                            payload[key] = chunk_meta[key]
                    for key in (
                        "ocr_confidence",
                        "ocr_language",
                        "ocr_pages_processed",
                        "ocr_pages_failed",
                        "ocr_low_confidence_word_count",
                        "ocr_merge_strategy",
                        "ocr_triggered_by",
                    ):
                        if chunk_meta.get(key) is not None:
                            payload[key] = chunk_meta[key]
                    payload["document_type"] = "pdf"
                elif corpus_type == "code" and "quality_manifest" not in payload:
                    payload["quality_manifest"] = _build_quality_manifest(
                        file_path=file_path,
                        corpus_type="code",
                        source_hash=file_hash,
                        chunk_count=len(chunks),
                        metadata=chunk_meta,
                        extraction_method=chunk_meta.get("method"),
                    )

                points.append(PointStruct(id=str(uuid4()), vector=vectors, payload=payload))

            # Upload to Qdrant
            if points:
                upsert_in_batches(
                    qdrant,
                    corpus,
                    points,
                    wait=True,
                    max_count=DualIndexer.DEFAULT_BATCH_SIZE,
                    delete_sent_on_failure=True,
                )
                chunks_success += len(points)

                if verbose and not output_json:
                    embedded_size = sum(len(p.payload["text"].encode("utf-8")) for p in points)
                    progress.console.print(
                        f"[green]  ✓ {file_path.name} — {len(points)} chunks, {format_size(embedded_size)} embedded (Qdrant backfill)[/green]"
                    )

            _upsert_file_manifest(
                manifest_sync_manager,
                corpus,
                corpus_type,
                file_path,
                quick_hash,
                file_hash=file_hash,
                chunk_count=len(points),
                quality_manifest=getattr(chunks, "quality_manifest", None),
            )

            files_success += 1

        except RemoteEmbeddingUnavailable:
            # The `fail` policy ends the run (RDR-025).
            raise
        except Exception as e:
            files_failed += 1
            logger.error(f"Failed to backfill {file_path_str} to Qdrant: {e}")
            if not output_json:
                progress.console.print(
                    f"[yellow]Warning: Failed to backfill {file_path.name}: {e}[/yellow]"
                )

        progress.advance(backfill_task)

    return files_success, chunks_success, files_failed, skipped_paths


def _create_missing_meili_index(corpus_name: str, output_json: bool = False) -> bool:
    """Create MeiliSearch index for a qdrant_only corpus.

    Reads corpus type from Qdrant metadata and creates index with appropriate settings.

    Args:
        corpus_name: Name of the corpus to create index for
        output_json: If True, suppress console output

    Returns:
        True if created successfully, False otherwise
    """
    from ..fulltext.indexes import get_index_settings

    try:
        # Get Qdrant client and read metadata
        qdrant = create_qdrant_client()
        corpus_type = get_collection_type(qdrant, corpus_name)

        if not corpus_type:
            logger.warning(f"Cannot determine corpus type for '{corpus_name}'")
            if not output_json:
                console.print(
                    f"[yellow]Warning: Cannot determine corpus type for '{corpus_name}'[/yellow]"
                )
            return False

        # Map corpus type to index settings
        # corpus_type is 'pdf', 'code', or 'markdown'
        # get_index_settings accepts these as aliases
        settings = get_index_settings(corpus_type)

        # Create MeiliSearch index
        meili = get_meili_client()

        if not meili.health_check():
            logger.error("MeiliSearch server not available")
            if not output_json:
                console.print("[red]Error: MeiliSearch server not available[/red]")
            return False

        meili.create_index(corpus_name, primary_key="id", settings=settings)

        if not output_json:
            console.print(
                f"[green]Created MeiliSearch index '{corpus_name}' (type: {corpus_type})[/green]"
            )

        logger.info(f"Created MeiliSearch index '{corpus_name}' with type '{corpus_type}'")
        return True

    except Exception as e:
        logger.error(f"Failed to create MeiliSearch index for '{corpus_name}': {e}")
        if not output_json:
            console.print(f"[red]Error creating MeiliSearch index for '{corpus_name}': {e}[/red]")
        return False


def _discover_corpora_for_parity() -> List[Dict[str, Any]]:
    """Discover all corpora and their parity status.

    Returns a list of corpus info dicts with keys:
        - name: Corpus name
        - status: 'synced', 'qdrant_only', 'meili_only', or 'chunk_mismatch';
          for a Qdrant text corpus, 'synced', 'coverage_gap' or
          'text_index_missing' (RDR-027 Q8)
        - text_backend: 'meili' or 'qdrant'
        - qdrant_chunks: Number of chunks in Qdrant
        - meili_chunks: Number of chunks in MeiliSearch (MeiliSearch corpora only)
        - text_chunks: Chunks the corpus's text index holds
        - to_meili: Number of files to backfill to MeiliSearch
        - to_qdrant: Number of files to backfill to Qdrant
    """

    # Gather Qdrant collections
    qdrant_collections = {}
    try:
        qdrant = create_qdrant_client()
        collections = qdrant.get_collections()
        for col in collections.collections:
            metadata = get_collection_metadata(qdrant, col.name)
            col_info = qdrant.get_collection(col.name)
            chunk_count = user_point_count(qdrant, col.name, col_info)
            text_backend = text_backend_of(metadata)
            coverage = None
            if text_backend == "qdrant":
                from ..retrieval.qdrant_text import QdrantTextBackend

                # The exact count stays: status gates which corpora parity processes.
                coverage = QdrantTextBackend(
                    qdrant, {col.name: metadata.get("collection_type")}
                ).coverage(col.name, files=False)
            qdrant_collections[col.name] = {
                "type": metadata.get("collection_type"),
                "model": metadata.get("model"),
                "chunks": chunk_count,
                "text_backend": text_backend,
                "coverage": coverage,
            }
    except Exception as e:
        logger.warning(f"Could not connect to Qdrant: {e}")

    # Gather MeiliSearch indexes
    meili_indexes = {}
    try:
        meili = get_meili_client()
        if meili.health_check():
            indexes = meili.list_indexes()
            for idx in indexes:
                name = idx["uid"]
                try:
                    stats = meili.get_index_stats(name)
                    meili_indexes[name] = {
                        "chunks": stats.get("numberOfDocuments", 0),
                    }
                except Exception:
                    meili_indexes[name] = {"chunks": 0}
    except Exception as e:
        logger.warning(f"Could not connect to MeiliSearch: {e}")

    # Build unified corpus list
    all_names = set(qdrant_collections.keys()) | set(meili_indexes.keys())
    corpora = []

    for name in sorted(all_names):
        q_info = qdrant_collections.get(name)
        m_info = meili_indexes.get(name)

        coverage = q_info.get("coverage") if q_info else None
        if coverage is not None:
            # A Qdrant text corpus: its status is its coverage, and a
            # MeiliSearch index of its name is stale and ignored (RDR-027 Q8).
            corpora.append(
                {
                    "name": name,
                    "status": coverage.status,
                    "text_backend": "qdrant",
                    "qdrant_chunks": q_info.get("chunks", 0),
                    "text_chunks": coverage.indexed or 0,
                    "to_meili": 0,
                    "to_qdrant": 0,
                }
            )
            continue

        # Determine parity status
        if q_info and m_info:
            # Both exist - check if chunks match
            q_chunks = q_info.get("chunks", 0)
            m_chunks = m_info.get("chunks", 0)
            if q_chunks == m_chunks:
                status = "synced"
            else:
                status = "chunk_mismatch"
        elif q_info:
            status = "qdrant_only"
        else:
            status = "meili_only"

        q_chunks = q_info.get("chunks", 0) if q_info else 0
        m_chunks = m_info.get("chunks", 0) if m_info else 0

        # Calculate files to backfill
        to_meili = (
            max(0, q_chunks - m_chunks)
            if status == "chunk_mismatch"
            else (q_chunks if status == "qdrant_only" else 0)
        )
        to_qdrant = (
            max(0, m_chunks - q_chunks)
            if status == "chunk_mismatch"
            else (m_chunks if status == "meili_only" else 0)
        )

        corpora.append(
            {
                "name": name,
                "status": status,
                "text_backend": q_info.get("text_backend", "meili") if q_info else "meili",
                "qdrant_chunks": q_chunks,
                "meili_chunks": m_chunks,
                "text_chunks": m_chunks,
                "to_meili": to_meili,
                "to_qdrant": to_qdrant,
            }
        )

    return corpora


def _parity_all_corpora(
    dry_run: bool,
    verify: bool,
    repair_metadata: bool,
    qdrant_timeout: int,
    max_embedding_batch: Optional[int],
    create_missing: bool,
    confirm: bool,
    verbose: bool,
    output_json: bool,
    effective_text_workers: int,
    prune_orphans: bool = False,
    force_prune: bool = False,
):
    """Process parity for all discovered corpora.

    Shows a summary table and asks for confirmation before proceeding.
    If create_missing is True, creates MeiliSearch indexes for qdrant_only corpora.
    """
    import click
    from rich.table import Table

    interaction_logger.start("corpus", "parity_all", dry_run=dry_run)

    try:
        if not output_json:
            print_info("Discovering corpora...")

        corpora = _discover_corpora_for_parity()

        if not corpora:
            if output_json:
                print_json("success", "No corpora found", data={"corpora": []})
            else:
                print_info("No corpora found.")
            interaction_logger.finish(result_count=0)
            return

        # Separate corpora into categories:
        # - can_process: chunk_mismatch (both sides exist, just need sync)
        # - incomplete: qdrant_only or meili_only (need manual creation first)
        # - synced: already in parity
        # A Qdrant text corpus with a missing index or a gap is processed
        # too: its pass ensures the index and recounts coverage.
        can_process = [
            c
            for c in corpora
            if c["status"] in ("chunk_mismatch", "text_index_missing", "coverage_gap")
        ]
        incomplete = [c for c in corpora if c["status"] in ("qdrant_only", "meili_only")]

        # Handle --create-missing: create MeiliSearch indexes for qdrant_only corpora
        indexes_created = []
        if create_missing:
            qdrant_only = [c for c in incomplete if c["status"] == "qdrant_only"]
            meili_only = [c for c in incomplete if c["status"] == "meili_only"]

            if qdrant_only:
                if not output_json:
                    console.print(
                        f"\n[blue]Creating missing MeiliSearch indexes for {len(qdrant_only)} qdrant_only corpora...[/blue]"
                    )

                for c in qdrant_only:
                    if dry_run:
                        if not output_json:
                            console.print(
                                f"  [dim]Would create MeiliSearch index for '{c['name']}'[/dim]"
                            )
                        indexes_created.append(c["name"])
                    else:
                        if _create_missing_meili_index(c["name"], output_json):
                            indexes_created.append(c["name"])
                            # Update corpus status and move to can_process
                            c["status"] = "chunk_mismatch"
                            can_process.append(c)

                # Remove successfully created from incomplete
                incomplete = [c for c in incomplete if c["name"] not in indexes_created]

            if meili_only and not output_json:
                console.print(
                    f"\n[yellow]Warning: {len(meili_only)} meili_only corpora cannot be auto-created (require --type and --model)[/yellow]"
                )
                for c in meili_only:
                    console.print(
                        f"  [yellow]Skipping '{c['name']}' - create Qdrant collection first with: arc corpus create {c['name']} --type <type>[/yellow]"
                    )

        # Build summary table
        if not output_json:
            table = Table(title="Parity Summary")
            table.add_column("Corpus", style="cyan")
            table.add_column("Status", style="green")
            table.add_column("To MeiliSearch", style="yellow")
            table.add_column("To Qdrant", style="yellow")

            for c in corpora:
                status = c["status"]
                name = c["name"]
                # Check if index was created first (for dry-run display)
                if name in indexes_created:
                    if dry_run:
                        status_str = "[blue]would_create_index[/blue]"
                    else:
                        status_str = "[blue]index_created[/blue]"
                elif status == "synced":
                    status_str = "[green]synced[/green]"
                elif status == "qdrant_only":
                    status_str = "[dim yellow]qdrant_only (skipped)[/dim yellow]"
                elif status == "meili_only":
                    status_str = "[dim yellow]meili_only (skipped)[/dim yellow]"
                elif status in ("text_index_missing", "coverage_gap"):
                    status_str = f"[yellow]{status}[/yellow]"
                else:
                    status_str = "[yellow]chunk_mismatch[/yellow]"

                if c.get("text_backend") == "qdrant":
                    to_meili = "-"  # its text is in Qdrant; nothing goes to MeiliSearch
                else:
                    to_meili = f"{c['to_meili']} chunks" if c["to_meili"] > 0 else "0"
                to_qdrant = f"{c['to_qdrant']} chunks" if c["to_qdrant"] > 0 else "0"

                table.add_row(name, status_str, to_meili, to_qdrant)

            console.print()
            console.print(table)

            # Note about incomplete corpora
            if incomplete:
                console.print(
                    f"\n[dim]Note: {len(incomplete)} corpora exist only on one side and will be skipped.[/dim]"
                )
                console.print(
                    "[dim]Create the missing index/collection first with: arc corpus create <name> --type <type>[/dim]"
                )

        # Dry-run mode: show summary and exit
        if dry_run:
            if output_json:
                data = {
                    "dry_run": True,
                    "corpora": corpora,
                    "can_process": len(can_process),
                    "incomplete_skipped": len(incomplete),
                    "indexes_would_create": indexes_created,
                }
                print_json("success", "Dry run complete", data=data)
            else:
                console.print("\n[bold yellow]DRY RUN - No changes will be made[/bold yellow]")
                if indexes_created:
                    console.print(f"\nWould create {len(indexes_created)} MeiliSearch indexes")
                # Total to process = existing can_process + newly created indexes
                total_would_process = len(can_process) + len(indexes_created)
                if total_would_process > 0:
                    console.print(f"\nWould process parity for {total_would_process} corpora")
                elif not indexes_created:
                    console.print("\n[green]✓ All complete corpora are already in parity[/green]")
            interaction_logger.finish(result_count=0)
            return

        # If nothing to process, we're done
        if not can_process:
            if output_json:
                data = {
                    "corpora": corpora,
                    "incomplete_skipped": len(incomplete),
                }
                print_json("success", "All complete corpora are already in parity", data=data)
            else:
                console.print("\n[green]✓ All complete corpora are already in parity[/green]")
            interaction_logger.finish(result_count=0)
            return

        # Confirmation prompt (unless --confirm or --json)
        if not confirm:
            if output_json:
                raise InvalidArgumentError(
                    "--confirm flag required when processing all corpora with --json output"
                )
            console.print()
            if not click.confirm(f"Proceed with parity for {len(can_process)} corpora?"):
                print_info("Cancelled.")
                interaction_logger.finish(result_count=0)
                return

        # Process each corpus
        results = []
        for i, c in enumerate(can_process, 1):
            if not output_json:
                console.print(f"\n[bold]Processing {i}/{len(can_process)}: {c['name']}[/bold]")

            # Under --json, fold each corpus's response into its results entry
            # so the summary below is the only document on stdout.
            corpus_docs: List[Dict[str, Any]] = []
            try:
                with (
                    acquire_corpus_lock(c["name"], quiet=output_json),
                    capture_json(corpus_docs) if output_json else contextlib.nullcontext(),
                ):
                    _parity_single_corpus(
                        corpus=c["name"],
                        dry_run=False,  # Already handled dry_run above
                        verify=verify,
                        repair_metadata=repair_metadata,
                        effective_text_workers=effective_text_workers,
                        qdrant_timeout=qdrant_timeout,
                        max_embedding_batch=max_embedding_batch,
                        create_missing=False,  # Already handled create_missing above
                        verbose=verbose,
                        output_json=output_json,
                        all_corpora_mode=True,  # Suppress per-corpus logging
                        prune_orphans=prune_orphans,
                        force_prune=force_prune,
                    )
                entry = {"corpus": c["name"], "status": "success"}
                if corpus_docs:
                    entry["message"] = corpus_docs[-1]["message"]
                    entry.update(corpus_docs[-1]["data"])
                results.append(entry)
            except Exception as e:
                logger.error(f"Failed to process corpus {c['name']}: {e}")
                results.append({"corpus": c["name"], "status": "failed", "error": str(e)})
                if not output_json:
                    console.print(f"[red]Failed to process {c['name']}: {e}[/red]")

        # Final summary
        successes = sum(1 for r in results if r["status"] == "success")
        failures = sum(1 for r in results if r["status"] == "failed")

        if output_json:
            print_json(
                "success",
                f"Parity completed for {successes} corpora",
                data={
                    "processed": len(can_process),
                    "successes": successes,
                    "failures": failures,
                    "incomplete_skipped": len(incomplete),
                    "indexes_created": indexes_created,
                    "results": results,
                },
            )
        else:
            summary = (
                f"\n[green]✅ Parity completed: {successes} successful, {failures} failed[/green]"
            )
            if indexes_created:
                summary += f"\n[blue]   ({len(indexes_created)} MeiliSearch indexes created)[/blue]"
            if incomplete:
                summary += f"\n[dim]   ({len(incomplete)} incomplete corpora skipped)[/dim]"
            console.print(summary)

        interaction_logger.finish(result_count=successes)

    except InvalidArgumentError:
        interaction_logger.finish(error="invalid argument")
        raise
    except Exception as e:
        interaction_logger.finish(error=str(e))
        print_error(f"Failed to process all corpora: {e}", output_json)
        sys.exit(1)


def _qdrant_text_parity(qdrant, corpus: str, metadata, dry_run: bool, output_json: bool) -> bool:
    """Parity for a corpus whose text backend is qdrant: ensure its text index, report coverage.

    Makes no MeiliSearch read or write; a MeiliSearch index kept beside the
    corpus is stale and unused until ``--finalize`` (RDR-027 Q8, Failure
    Modes). Unless ``dry_run``, the text index is ensured, so repair
    recreates a missing one, and the collection is awaited to green before
    coverage is counted.

    Returns:
        Whether the index was created
    """
    from ..retrieval.qdrant_text import QdrantTextBackend

    corpus_type = metadata.get("collection_type") or get_collection_type(qdrant, corpus)
    text_index = QdrantTextBackend(qdrant, {corpus: corpus_type})
    before = text_index.coverage(corpus, files=False)
    missing = before.indexed is None
    green = None
    if dry_run:
        coverage = before
    else:
        text_index.ensure(corpus, corpus_type)
        green = text_index.wait_green(corpus)
        coverage = text_index.coverage(corpus, files=False)
    index_created = missing and not dry_run

    if coverage.complete:
        message = f"Text coverage complete for corpus '{corpus}'"
    else:
        message = f"Text coverage incomplete for corpus '{corpus}': {coverage.status}"
    if output_json:
        print_json(
            "success" if coverage.complete else "warning",
            "Dry run complete" if dry_run else message,
            data={
                "corpus": corpus,
                "text_backend": "qdrant",
                "dry_run": dry_run,
                "index_created": index_created,
                "would_create_index": missing and dry_run,
                "green": green,
                "text_chunks": coverage.indexed or 0,
                "coverage": coverage.to_data(),
            },
        )
        return index_created

    if dry_run:
        console.print("\n[bold yellow]DRY RUN - No changes will be made[/bold yellow]")
        if missing:
            console.print(f"\nWould create the text index for '{corpus}'")
    color = "green" if coverage.complete else "yellow"
    console.print(f"\n[{color}]{message}[/{color}]")
    if index_created:
        console.print("   [blue]Text index created[/blue]")
    if green is False:
        console.print("   [yellow]The collection is not green yet; counts may still grow[/yellow]")
    if coverage.indexed is not None:
        console.print(
            f"   Text index: {coverage.indexed} of {coverage.searchable_chunks} searchable chunks"
        )
    if coverage.zero_token_chunks:
        console.print(
            f"   Zero-token chunks: {coverage.zero_token_chunks} "
            "(yield no token; a chunking finding, not a gap)"
        )
    return index_created


def _parity_single_corpus(
    corpus: str,
    dry_run: bool,
    verify: bool,
    repair_metadata: bool,
    effective_text_workers: int,
    qdrant_timeout: int,
    max_embedding_batch: Optional[int],
    create_missing: bool,
    verbose: bool,
    output_json: bool,
    all_corpora_mode: bool = False,
    prune_orphans: bool = False,
    force_prune: bool = False,
):
    """Check and restore parity for a single corpus.

    Args:
        corpus: Corpus name
        dry_run: If True, show what would be backfilled without making changes
        verify: If True, verify chunk counts match for files in both systems
        repair_metadata: If True, update MeiliSearch docs with missing git metadata from Qdrant
        effective_text_workers: Number of parallel workers for code chunking
        qdrant_timeout: Timeout in seconds for Qdrant operations
        max_embedding_batch: Cap passed to embedding client during Qdrant backfill
        create_missing: If True, create missing MeiliSearch index for qdrant_only corpus
        verbose: If True, show detailed progress
        output_json: If True, output JSON format
        all_corpora_mode: If True, suppress interaction logging (called from _parity_all_corpora)
        prune_orphans: If True, delete MeiliSearch documents for files that are in
            neither Qdrant nor on disk (see _classify_meili_orphans)
        force_prune: If True, also prune orphans whose directory is missing
    """
    if not all_corpora_mode:
        interaction_logger.start(
            "corpus",
            "parity",
            corpus=corpus,
            dry_run=dry_run,
        )

    embedding_client = None
    try:
        if not output_json:
            print_info(f"Checking parity for corpus '{corpus}'...")

        # Initialize clients with extended timeout for batch operations
        qdrant = create_qdrant_client(timeout=qdrant_timeout)

        # Verify corpus exists in both systems
        try:
            qdrant.get_collection(corpus)
        except Exception:
            raise ResourceNotFoundError(
                f"Qdrant collection '{corpus}' not found. "
                f"Create it first with: arc corpus create {corpus} --type <type>"
            )

        # A Qdrant text corpus has no MeiliSearch side: its parity is its
        # text coverage (RDR-027 Q8).
        corpus_metadata = get_collection_metadata(qdrant, corpus)
        if text_backend_of(corpus_metadata) == "qdrant":
            covered = _qdrant_text_parity(qdrant, corpus, corpus_metadata, dry_run, output_json)
            if not all_corpora_mode:
                interaction_logger.finish(result_count=int(covered))
            return

        meili = get_meili_client()

        if not meili.health_check():
            raise ResourceNotFoundError(
                "MeiliSearch server not available. "
                "Start with: docker compose -f deploy/docker-compose.yml up -d meilisearch"
            )

        index_created = False
        meili_index_exists = meili.index_exists(corpus)
        if not meili_index_exists:
            if create_missing:
                # Attempt to create missing index
                if dry_run:
                    if not output_json:
                        console.print(f"[dim]Would create MeiliSearch index for '{corpus}'[/dim]")
                    index_created = True
                    # In dry-run mode with missing index, show what would happen and exit
                    corpus_type = get_collection_type(qdrant, corpus)
                    sync_manager = MetadataBasedSync(qdrant)
                    qdrant_file_paths = sync_manager._get_indexed_file_paths_set(corpus)
                    if output_json:
                        print_json(
                            "success",
                            "Dry run complete",
                            data={
                                "corpus": corpus,
                                "dry_run": True,
                                "would_create_index": True,
                                "corpus_type": corpus_type,
                                "would_backfill_to_meili": len(qdrant_file_paths),
                            },
                        )
                    else:
                        console.print(
                            "\n[bold yellow]DRY RUN - No changes will be made[/bold yellow]"
                        )
                        console.print(
                            f"\nWould create MeiliSearch index and backfill {len(qdrant_file_paths)} files"
                        )
                    if not all_corpora_mode:
                        interaction_logger.finish(result_count=0)
                    return
                else:
                    if _create_missing_meili_index(corpus, output_json):
                        index_created = True
                    else:
                        raise ResourceNotFoundError(
                            f"Failed to create MeiliSearch index '{corpus}'. "
                            f"Create it manually with: arc corpus create {corpus} --type <type>"
                        )
            else:
                raise ResourceNotFoundError(
                    f"MeiliSearch index '{corpus}' not found. "
                    f"Create it first with: arc corpus create {corpus} --type <type> "
                    f"or use --create-missing to auto-create"
                )

        # Get corpus metadata
        corpus_type = get_collection_type(qdrant, corpus)
        metadata = get_collection_metadata(qdrant, corpus)

        if not corpus_type:
            corpus_type = "pdf"
            logger.warning(f"Collection type not set, defaulting to {corpus_type}")

        configured_models = (
            metadata.get("model") or DEFAULT_MODELS_BY_CORPUS_TYPE.get(corpus_type) or "stella"
        )
        raw_model_list = [m.strip() for m in configured_models.split(",") if m.strip()]
        model_list = [
            prompt_policy_model_key_for_name(model_name) or model_name
            for model_name in raw_model_list
        ]
        metadata, _ = _maybe_backfill_legacy_prompt_policy(
            qdrant,
            corpus,
            corpus_type,
            model_list,
            metadata,
            output_json,
        )

        if not output_json:
            print_info(f"Corpus type: {corpus_type}, Models: {configured_models}")

        # Get file paths from both systems
        sync_manager = MetadataBasedSync(qdrant)
        qdrant_file_paths = sync_manager._get_indexed_file_paths_set(corpus)
        meili_file_paths = meili.get_all_file_paths(corpus)

        # Calculate set operations, checking differences against stored chunks
        in_both = qdrant_file_paths & meili_file_paths
        reconciled = _reconcile_parity_paths(
            qdrant, sync_manager, corpus, qdrant_file_paths, meili_file_paths
        )
        missing_from_meili = reconciled["missing_from_meili"]
        missing_from_qdrant = reconciled["missing_from_qdrant"]
        manifest_missing = sorted(reconciled["manifest_missing"])
        if not output_json and (reconciled["empty_files"] or manifest_missing):
            if reconciled["empty_files"]:
                console.print(
                    f"[dim]{len(reconciled['empty_files'])} indexed files are empty "
                    "(no chunks in either system); nothing to backfill[/dim]"
                )
            if manifest_missing:
                console.print(
                    f"[dim]{len(manifest_missing)} files have chunks in Qdrant but no file "
                    "record; rebuilding the record instead of re-embedding[/dim]"
                )

        # Verify chunk counts if requested
        chunk_mismatches = []
        if verify and in_both:
            if not output_json:
                console.print(f"\n[dim]Verifying chunk counts for {len(in_both)} files...[/dim]")

            # Get chunk counts from both systems
            # Count real points: the manifest's cached chunk_count is itself
            # what drifts when a file was indexed twice, so trusting it here
            # reports a mismatch that backfilling real points can never close.
            qdrant_chunk_counts = sync_manager.get_chunk_counts_by_file(corpus, count_points=True)
            meili_chunk_counts = meili.get_chunk_counts_by_file(corpus)

            # Show diagnostic info
            total_qdrant_chunks = sum(qdrant_chunk_counts.values())
            total_meili_chunks = sum(meili_chunk_counts.values())
            if not output_json:
                console.print(
                    f"[dim]  Qdrant total chunks: {total_qdrant_chunks} across {len(qdrant_chunk_counts)} files[/dim]"
                )
                console.print(
                    f"[dim]  MeiliSearch total chunks: {total_meili_chunks} across {len(meili_chunk_counts)} files[/dim]"
                )

            # Compare counts for files in both systems
            for file_path in in_both:
                qdrant_count = qdrant_chunk_counts.get(file_path, 0)
                meili_count = meili_chunk_counts.get(file_path, 0)
                if qdrant_count != meili_count:
                    chunk_mismatches.append(
                        {
                            "file_path": file_path,
                            "qdrant_chunks": qdrant_count,
                            "meili_chunks": meili_count,
                        }
                    )

            # Also check for files in the counts but not in file_paths (edge case)
            qdrant_only_in_counts = set(qdrant_chunk_counts.keys()) - meili_file_paths
            meili_only_in_counts = set(meili_chunk_counts.keys()) - qdrant_file_paths
            if verbose and not output_json:
                if qdrant_only_in_counts:
                    console.print(
                        f"[dim]  Files in Qdrant counts but not MeiliSearch file_paths: {len(qdrant_only_in_counts)}[/dim]"
                    )
                if meili_only_in_counts:
                    console.print(
                        f"[dim]  Files in MeiliSearch counts but not Qdrant file_paths: {len(meili_only_in_counts)}[/dim]"
                    )

            if chunk_mismatches:
                # Move mismatched files from "in_both" to the appropriate backfill list
                # Files with more chunks in Qdrant need MeiliSearch backfill
                # Files with more chunks in MeiliSearch need Qdrant backfill (re-index)
                for mismatch in chunk_mismatches:
                    fp = mismatch["file_path"]
                    in_both.discard(fp)
                    # Qdrant is source of truth - backfill to MeiliSearch
                    missing_from_meili.add(fp)

        # Report status
        if not output_json:
            console.print("\n[bold]Index Status:[/bold]")
            console.print(f"  Files in both systems:     {len(in_both)}")
            console.print(f"  Files in Qdrant only:      {len(missing_from_meili)}")
            console.print(f"  Files in MeiliSearch only: {len(missing_from_qdrant)}")

            if chunk_mismatches:
                console.print(
                    f"\n[yellow]Chunk count mismatches:      {len(chunk_mismatches)} files[/yellow]"
                )
                if verbose:
                    for m in chunk_mismatches[:10]:
                        console.print(
                            f"  [yellow]{Path(m['file_path']).name}: "
                            f"Qdrant={m['qdrant_chunks']}, MeiliSearch={m['meili_chunks']}[/yellow]"
                        )
                    if len(chunk_mismatches) > 10:
                        console.print(
                            f"  [yellow]... and {len(chunk_mismatches) - 10} more[/yellow]"
                        )

        # Check which files missing from Qdrant exist on disk
        qdrant_backfill_paths = []
        qdrant_skip_paths = []
        for path in missing_from_qdrant:
            if Path(path).exists():
                qdrant_backfill_paths.append(path)
            else:
                qdrant_skip_paths.append(path)

        meili_backfill_paths = list(missing_from_meili)

        # MeiliSearch-only files missing from disk cannot be backfilled. With
        # --prune-orphans, delete the documents nothing in Qdrant still references.
        orphans = None
        if prune_orphans and qdrant_skip_paths:
            orphans = _classify_meili_orphans(
                qdrant, sync_manager, corpus, qdrant_skip_paths, force_prune=force_prune
            )
        prunable_orphans = orphans["prunable"] if orphans else []
        kept_orphans = orphans["dir_missing"] if orphans else []
        if qdrant_skip_paths and not output_json:
            if orphans is None:
                console.print(
                    f"\n[dim]{len(qdrant_skip_paths)} MeiliSearch-only files are missing from "
                    "disk; pass --prune-orphans to delete their MeiliSearch documents[/dim]"
                )
            elif kept_orphans:
                console.print(
                    f"\n[yellow]Keeping {len(kept_orphans)} orphaned files whose directory is "
                    "missing (unmounted volume?); pass --force-prune to prune them[/yellow]"
                )
                if verbose:
                    for p in kept_orphans[:10]:
                        console.print(f"  [yellow]{p}[/yellow]")

        # Dry-run mode: report and exit
        if dry_run:
            if not output_json:
                console.print("\n[bold yellow]DRY RUN - No changes will be made[/bold yellow]")

                if meili_backfill_paths:
                    console.print(
                        f"\nWould backfill to MeiliSearch: {len(meili_backfill_paths)} files"
                    )
                    if verbose:
                        for p in meili_backfill_paths[:10]:
                            console.print(f"  {Path(p).name}")
                        if len(meili_backfill_paths) > 10:
                            console.print(f"  ... and {len(meili_backfill_paths) - 10} more")

                if qdrant_backfill_paths:
                    console.print(f"\nWould backfill to Qdrant: {len(qdrant_backfill_paths)} files")
                    if verbose:
                        for p in qdrant_backfill_paths[:10]:
                            console.print(f"  {Path(p).name}")
                        if len(qdrant_backfill_paths) > 10:
                            console.print(f"  ... and {len(qdrant_backfill_paths) - 10} more")

                if qdrant_skip_paths:
                    console.print(
                        f"\n[yellow]Would skip (file not found): {len(qdrant_skip_paths)} files[/yellow]"
                    )
                    if verbose:
                        for p in qdrant_skip_paths[:10]:
                            console.print(f"  [yellow]{Path(p).name}[/yellow]")
                        if len(qdrant_skip_paths) > 10:
                            console.print(f"  ... and {len(qdrant_skip_paths) - 10} more")

                if prunable_orphans:
                    console.print(
                        f"\nWould prune from MeiliSearch: {len(prunable_orphans)} orphaned files"
                    )
                    for p in prunable_orphans if verbose else prunable_orphans[:10]:
                        console.print(f"  {p}")

                if manifest_missing:
                    console.print(
                        f"\nWould rebuild file records from stored chunks: "
                        f"{len(manifest_missing)} files"
                    )
                    for p in manifest_missing if verbose else manifest_missing[:10]:
                        console.print(f"  {p}")

                if (
                    not meili_backfill_paths
                    and not qdrant_backfill_paths
                    and not prunable_orphans
                    and not manifest_missing
                ):
                    if qdrant_skip_paths:
                        console.print("\n[yellow]Nothing to backfill[/yellow]")
                    else:
                        console.print("\n[green]✓ Indexes are already in parity[/green]")
            else:
                data = {
                    "corpus": corpus,
                    "dry_run": True,
                    "files_in_both": len(in_both),
                    "would_backfill_to_meili": len(meili_backfill_paths),
                    "would_backfill_to_qdrant": len(qdrant_backfill_paths),
                    "would_skip_not_found": len(qdrant_skip_paths),
                    "skipped_files": qdrant_skip_paths,
                    "would_prune_orphans": prunable_orphans,
                    "orphans_kept_dir_missing": kept_orphans,
                    "would_rebuild_manifests": manifest_missing,
                }
                print_json("success", "Dry run complete", data=data)

            if not all_corpora_mode:
                interaction_logger.finish(result_count=0)
            return

        if qdrant_backfill_paths:
            policy_issues = [
                issue
                for model_name in model_list
                for issue in prompt_policy_issues(metadata, model_name)
            ]
            if policy_issues:
                raise InvalidArgumentError(
                    _stale_policy_error(policy_issues, "Qdrant parity backfill")
                )

        # Nothing to do (unless repair_metadata is requested)
        if (
            not meili_backfill_paths
            and not qdrant_backfill_paths
            and not prunable_orphans
            and not manifest_missing
            and not repair_metadata
        ):
            # Unreachable MeiliSearch-only files mean the indexes still differ.
            message = (
                "Nothing to backfill" if qdrant_skip_paths else "Indexes are already in parity"
            )
            if output_json:
                data = {
                    "corpus": corpus,
                    "files_in_both": len(in_both),
                    "meili_backfilled": 0,
                    "qdrant_backfilled": 0,
                    "qdrant_skipped_not_found": len(qdrant_skip_paths),
                    "skipped_files": qdrant_skip_paths,
                    "pruned_orphans": [],
                    "orphans_kept_dir_missing": kept_orphans,
                }
                print_json("success", message, data=data)
            elif qdrant_skip_paths:
                console.print(f"\n[yellow]{message}[/yellow]")
            else:
                console.print(f"\n[green]✓ {message}[/green]")
            if not all_corpora_mode:
                interaction_logger.finish(result_count=0)
            return

        # Delete mismatched files from MeiliSearch before re-syncing
        if chunk_mismatches:
            mismatched_paths = [m["file_path"] for m in chunk_mismatches]
            if not output_json:
                console.print(
                    f"\n[dim]Deleting {len(mismatched_paths)} mismatched files from MeiliSearch...[/dim]"
                )
            try:
                meili.delete_documents_by_file_paths(corpus, mismatched_paths)
            except Exception as e:
                logger.warning(f"Failed to delete mismatched files: {e}")
                if not output_json:
                    console.print(
                        f"[yellow]Warning: Could not delete mismatched files: {e}[/yellow]"
                    )

        # Prune orphaned MeiliSearch documents (nothing in Qdrant or on disk)
        pruned_orphans: List[str] = []
        if prunable_orphans:
            if not output_json:
                console.print(
                    f"\n[dim]Pruning {len(prunable_orphans)} orphaned files from MeiliSearch...[/dim]"
                )
            meili.delete_documents_by_file_paths(corpus, prunable_orphans)
            pruned_orphans = prunable_orphans

        # Rebuild file records for content already in Qdrant (no re-embedding)
        manifests_rebuilt: List[str] = []
        if manifest_missing:
            if not output_json:
                console.print(
                    f"\n[dim]Rebuilding {len(manifest_missing)} file records from stored "
                    "chunks...[/dim]"
                )
            manifests_rebuilt = [
                path
                for path in manifest_missing
                if sync_manager.rebuild_file_manifest(corpus, path, store_type=corpus_type)
            ]

        # Backfill MeiliSearch from Qdrant
        meili_backfilled = 0
        meili_backfill_chunks = 0
        meili_backfill_failed = 0

        if meili_backfill_paths:
            if not output_json:
                console.print(
                    f"\n[blue]Backfilling {len(meili_backfill_paths)} files to MeiliSearch...[/blue]"
                )

            with AdaptiveProgress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                AdaptiveTimeRemainingColumn(),
                console=console,
                disable=output_json,
            ) as progress:
                backfill_task = progress.add_task("Backfilling...", total=len(meili_backfill_paths))
                meili_backfilled, meili_backfill_chunks, meili_backfill_failed = (
                    _backfill_qdrant_to_meili(
                        qdrant,
                        meili,
                        corpus,
                        meili_backfill_paths,
                        verbose,
                        output_json,
                        progress,
                        backfill_task,
                    )
                )

        # Backfill Qdrant from MeiliSearch
        qdrant_backfilled = 0
        qdrant_backfill_chunks = 0
        qdrant_backfill_failed = 0

        if qdrant_backfill_paths:
            if not output_json:
                console.print(
                    f"\n[blue]Backfilling {len(qdrant_backfill_paths)} files to Qdrant (requires embedding)...[/blue]"
                )

            # Initialize embedding client (parity uses env var only, not CLI flag)
            # Parity backfill has no explicit accelerator flag; stable CPU is mandatory.
            use_gpu = False
            embedding_client = EmbeddingClient(use_gpu=use_gpu)
            _report_embedding_backend(
                embedding_client, locals().get("model_list", []), verbose, output_json
            )

            # Get model config for chunking
            first_model = model_list[0]
            if first_model in DEFAULT_MODELS:
                model_config = DEFAULT_MODELS[first_model].__dict__
            else:
                model_config = {
                    "chunk_size": 512,
                    "chunk_overlap": 50,
                    "char_to_token_ratio": 3.3,
                }

            with AdaptiveProgress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                AdaptiveTimeRemainingColumn(),
                console=console,
                disable=output_json,
            ) as progress:
                backfill_task = progress.add_task(
                    "Backfilling Qdrant...", total=len(qdrant_backfill_paths)
                )
                qdrant_backfilled, qdrant_backfill_chunks, qdrant_backfill_failed, _ = (
                    _backfill_meili_to_qdrant(
                        qdrant,
                        embedding_client,
                        corpus,
                        corpus_type,
                        model_list,
                        model_config,
                        qdrant_backfill_paths,
                        verbose,
                        output_json,
                        progress,
                        backfill_task,
                        text_workers=effective_text_workers,
                        max_embedding_batch=max_embedding_batch,
                    )
                )

        # Repair metadata if requested (for code corpora)
        metadata_repaired = 0
        metadata_repair_failed = 0
        if repair_metadata and corpus_type == "code":
            if not output_json:
                console.print("\n[blue]Repairing git metadata in MeiliSearch...[/blue]")
            metadata_repaired, metadata_repair_failed = _repair_meili_metadata(
                qdrant, meili, corpus, output_json, console
            )

        # Output results
        data = {
            "corpus": corpus,
            "index_created": index_created,
            "files_in_both": len(in_both),
            "meili_backfilled": meili_backfilled,
            "meili_backfill_chunks": meili_backfill_chunks,
            "meili_backfill_failed": meili_backfill_failed,
            "qdrant_backfilled": qdrant_backfilled,
            "qdrant_backfill_chunks": qdrant_backfill_chunks,
            "qdrant_backfill_failed": qdrant_backfill_failed,
            "qdrant_skipped_not_found": len(qdrant_skip_paths),
            "skipped_files": qdrant_skip_paths,
            "pruned_orphans": pruned_orphans,
            "orphans_kept_dir_missing": kept_orphans,
            "manifests_rebuilt": manifests_rebuilt,
            "metadata_repaired": metadata_repaired,
            "metadata_repair_failed": metadata_repair_failed,
        }

        if output_json:
            print_json("success", f"Parity restored for corpus '{corpus}'", data=data)
        else:
            console.print(f"\n[green]✅ Parity restored for corpus '{corpus}'[/green]")
            if index_created:
                console.print("   [blue]MeiliSearch index created[/blue]")

            if meili_backfilled > 0 or meili_backfill_failed > 0:
                status = f"{meili_backfilled} files ({meili_backfill_chunks} chunks)"
                if meili_backfill_failed > 0:
                    status += f" [yellow]({meili_backfill_failed} failed)[/yellow]"
                console.print(f"   Backfilled to MeiliSearch: {status}")

            if qdrant_backfilled > 0 or qdrant_backfill_failed > 0:
                status = f"{qdrant_backfilled} files ({qdrant_backfill_chunks} chunks)"
                if qdrant_backfill_failed > 0:
                    status += f" [yellow]({qdrant_backfill_failed} failed)[/yellow]"
                console.print(f"   Backfilled to Qdrant:      {status}")

            if pruned_orphans:
                console.print(f"   Pruned from MeiliSearch:   {len(pruned_orphans)} files")

            if manifest_missing:
                status = f"{len(manifests_rebuilt)} files"
                if len(manifests_rebuilt) < len(manifest_missing):
                    failed = len(manifest_missing) - len(manifests_rebuilt)
                    status += f" [yellow]({failed} lacked the metadata to rebuild)[/yellow]"
                console.print(f"   File records rebuilt:      {status}")

            still_skipped = len(qdrant_skip_paths) - len(pruned_orphans)
            if still_skipped:
                console.print(
                    f"   [yellow]Skipped (not found):      {still_skipped} files[/yellow]"
                )

            if metadata_repaired > 0 or metadata_repair_failed > 0:
                status = f"{metadata_repaired} documents"
                if metadata_repair_failed > 0:
                    status += f" [yellow]({metadata_repair_failed} failed)[/yellow]"
                console.print(f"   Metadata repaired:         {status}")

        if not all_corpora_mode:
            interaction_logger.finish(
                result_count=meili_backfilled + qdrant_backfilled,
            )

    except KeyboardInterrupt:
        # Handle Ctrl-C gracefully - this can happen during embedding which blocks in native code
        if not all_corpora_mode:
            interaction_logger.finish(error="interrupted by user")
        if not output_json:
            console.print("\n[yellow]Interrupted - parity operation cancelled[/yellow]")
        raise
    except (InvalidArgumentError, ResourceNotFoundError):
        if not all_corpora_mode:
            interaction_logger.finish(error="invalid argument or resource not found")
        raise
    except Exception as e:
        if not all_corpora_mode:
            interaction_logger.finish(error=str(e))
        raise
    finally:
        if embedding_client is not None:
            _finalize_embedding_clients(
                [embedding_client], locals().get("model_list", []), verbose, output_json
            )


def parity_command(
    corpus: Optional[str],
    dry_run: bool,
    verify: bool,
    repair_metadata: bool,
    text_workers: Optional[int],
    max_embedding_batch: Optional[int],
    qdrant_timeout: int,
    create_missing: bool,
    confirm: bool,
    verbose: bool,
    output_json: bool,
    prune_orphans: bool = False,
    force_prune: bool = False,
    embed_mode: str = "default",
    auto_deploy: Optional[bool] = None,
):
    """Check and restore parity between Qdrant and MeiliSearch.

    When corpus is provided, operates on a single corpus.
    When corpus is None, discovers all corpora and processes them with confirmation.

    Compares indexed files in both systems and backfills missing entries:
    - Qdrant -> MeiliSearch: Copies metadata (no file access needed)
    - MeiliSearch -> Qdrant: Re-chunks and embeds files (requires file access)

    Files that don't exist on disk are skipped with a warning, or pruned from
    MeiliSearch with prune_orphans (force_prune implies it).

    Args:
        corpus: Corpus name (optional - if None, process all corpora)
        dry_run: If True, show what would be backfilled without making changes
        verify: If True, verify chunk counts match for files in both systems
        repair_metadata: If True, update MeiliSearch docs with missing git metadata from Qdrant
        text_workers: Number of parallel workers for code chunking (None=auto, 0/1=sequential)
        max_embedding_batch: Cap for embedding batch size during Qdrant backfill
        qdrant_timeout: Timeout in seconds for Qdrant operations
        create_missing: If True, create missing MeiliSearch indexes for qdrant_only corpora
        confirm: If True, skip confirmation prompt when processing all corpora
        verbose: If True, show detailed progress
        output_json: If True, output JSON format
    """
    _configure_remote_embedding(embed_mode, output_json, auto_deploy, dry_run=dry_run)

    # Calculate effective workers
    if text_workers is None:
        effective_text_workers = max(1, cpu_count() // 2)
    elif text_workers <= 1:
        effective_text_workers = 1  # Sequential
    else:
        effective_text_workers = text_workers

    prune_orphans = prune_orphans or force_prune

    if corpus:
        # Single corpus mode. Backfill deletes and rewrites documents in both
        # systems, so it takes the corpus write lock like sync does; a dry run
        # only reads.
        lock_ctx = (
            contextlib.nullcontext() if dry_run else acquire_corpus_lock(corpus, quiet=output_json)
        )
        try:
            with lock_ctx:
                _parity_single_corpus(
                    corpus=corpus,
                    dry_run=dry_run,
                    verify=verify,
                    repair_metadata=repair_metadata,
                    effective_text_workers=effective_text_workers,
                    qdrant_timeout=qdrant_timeout,
                    max_embedding_batch=max_embedding_batch,
                    create_missing=create_missing,
                    verbose=verbose,
                    output_json=output_json,
                    all_corpora_mode=False,
                    prune_orphans=prune_orphans,
                    force_prune=force_prune,
                )
        except CorpusLockUnavailable as e:
            print_error(str(e), output_json)
            sys.exit(e.exit_code)
    else:
        # All corpora mode
        _parity_all_corpora(
            dry_run=dry_run,
            verify=verify,
            repair_metadata=repair_metadata,
            qdrant_timeout=qdrant_timeout,
            max_embedding_batch=max_embedding_batch,
            create_missing=create_missing,
            confirm=confirm,
            verbose=verbose,
            output_json=output_json,
            effective_text_workers=effective_text_workers,
            prune_orphans=prune_orphans,
            force_prune=force_prune,
        )


_JSON_STATUS_SEVERITY = {"success": 0, "warning": 1, "error": 2}


def repair_corpus_command(
    corpus: str,
    models: str,
    quality_threshold: float,
    dry_run: bool,
    no_gpu: bool,
    max_embedding_batch: Optional[int],
    include_stale_policy: bool,
    verbose: bool,
    output_json: bool,
    prune_orphans: bool = False,
    force_prune: bool = False,
    embed_mode: str = "default",
    auto_deploy: Optional[bool] = None,
):
    """Repair verifier-selected files, then restore cross-system parity.

    Content repair re-indexes the files the Qdrant verifier selects; it never
    compares against MeiliSearch. The parity pass (`arc corpus parity
    --verify`) follows, so one command fixes what `arc corpus verify` reports
    as qdrant_only, meili_only, or chunk-count mismatch. Both passes run
    under one corpus lock; a dry run previews both and takes no lock.

    Under --json the passes emit one document: the content repair response,
    with the parity response nested under data.parity.
    """
    lock_ctx = (
        contextlib.nullcontext() if dry_run else acquire_corpus_lock(corpus, quiet=output_json)
    )
    try:
        with lock_ctx:
            _repair_corpus_locked(
                corpus,
                models,
                quality_threshold,
                dry_run,
                no_gpu,
                max_embedding_batch,
                include_stale_policy,
                verbose,
                output_json,
                prune_orphans=prune_orphans,
                force_prune=force_prune,
                embed_mode=embed_mode,
                auto_deploy=auto_deploy,
            )
    except CorpusLockUnavailable as e:
        print_error(str(e), output_json)
        sys.exit(e.exit_code)


def _repair_corpus_locked(
    corpus: str,
    models: str,
    quality_threshold: float,
    dry_run: bool,
    no_gpu: bool,
    max_embedding_batch: Optional[int],
    include_stale_policy: bool,
    verbose: bool,
    output_json: bool,
    prune_orphans: bool = False,
    force_prune: bool = False,
    embed_mode: str = "default",
    auto_deploy: Optional[bool] = None,
):
    content_docs: List[Dict[str, Any]] = []
    try:
        with capture_json(content_docs) if output_json else contextlib.nullcontext():
            sync_directory_command(
                corpus,
                paths=(),
                from_file=None,
                models=models,
                file_types=None,
                force=False,
                verify=False,
                text_workers=None,
                max_embedding_batch=max_embedding_batch,
                no_gpu=no_gpu,
                cpu_workers=None,
                verbose=verbose,
                output_json=output_json,
                git_update=False,
                git_version=False,
                skip_dir_prefixes=("_",),
                dry_run=dry_run,
                parity=False,
                repair=True,
                repair_stale_policy=include_stale_policy,
                quality_threshold=quality_threshold,
                embed_mode=embed_mode,
                auto_deploy=auto_deploy,
            )
    except BaseException:
        # Content repair already reported its failure. Parity would compare a
        # half-repaired corpus, so stop and surface the failure unchanged.
        for doc in content_docs:
            print_json(doc["status"], doc["message"], doc["data"], doc["errors"])
        raise

    parity_docs: List[Dict[str, Any]] = []
    parity_error = None
    try:
        with capture_json(parity_docs) if output_json else contextlib.nullcontext():
            parity_command(
                corpus,
                dry_run=dry_run,
                verify=True,
                repair_metadata=False,
                text_workers=None,
                max_embedding_batch=max_embedding_batch,
                qdrant_timeout=120,
                create_missing=False,
                confirm=False,
                verbose=verbose,
                output_json=output_json,
                prune_orphans=prune_orphans,
                force_prune=force_prune,
                embed_mode=embed_mode,
                auto_deploy=auto_deploy,
            )
        parity_doc = parity_docs[-1] if parity_docs else {"status": "success", "message": ""}
        parity = {
            "status": parity_doc["status"],
            "message": parity_doc["message"],
            **parity_doc.get("data", {}),
        }
    except ResourceNotFoundError as e:
        # A corpus missing from one system has no parity to restore here;
        # `arc corpus parity --create-missing` promotes it.
        parity = {"status": "skipped", "message": str(e)}
        if not output_json:
            console.print(f"[yellow]Parity check skipped: {e}[/yellow]")
    except Exception as e:
        parity_error = f"Parity repair failed: {e}"
        parity = {"status": "error", "message": str(e)}
        if not output_json:
            console.print(f"[red]{parity_error}[/red]")

    if not dry_run and parity_error is None:
        _stamp_repaired_count_metadata(corpus)

    if output_json:
        content_doc = (
            content_docs[-1]
            if content_docs
            else {"status": "success", "message": "", "data": {}, "errors": []}
        )
        # Earlier documents are unexpected; pass them through rather than drop them.
        for doc in content_docs[:-1]:
            print_json(doc["status"], doc["message"], doc["data"], doc["errors"])
        status = max(
            content_doc["status"],
            "warning" if parity["status"] == "skipped" else parity["status"],
            key=lambda s: _JSON_STATUS_SEVERITY.get(s, 0),
        )
        print_json(
            status,
            content_doc["message"],
            data={**content_doc["data"], "parity": parity},
            errors=content_doc["errors"] + ([parity_error] if parity_error else []),
        )

    if parity_error:
        sys.exit(1)
