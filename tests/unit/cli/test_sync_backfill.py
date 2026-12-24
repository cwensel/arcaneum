"""Regression tests for sync backfill helpers."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from arcaneum.cli import sync as sync_module
from arcaneum.cli.sync import (
    AdaptiveProgress,
    AdaptiveTimeRemainingColumn,
    _backfill_meili_to_qdrant,
    _fetch_chunks_for_files_bulk,
    _file_progress_weight,
    _maybe_backfill_legacy_prompt_policy,
    _qdrant_paths_missing_from_meili,
    _raise_if_sync_failures,
    _repair_meili_metadata,
)
from arcaneum.embeddings.client import get_embedding_prompt_policy
from arcaneum.indexing.common.sync import MetadataBasedSync


def test_adaptive_progress_uses_manual_refresh(monkeypatch):
    """Avoid Rich's background renderer racing task mutation during long syncs."""
    progress = AdaptiveProgress(disable=True)
    refresh = MagicMock()
    monkeypatch.setattr(progress, "refresh", refresh)

    assert progress.live.auto_refresh is False

    progress.start()
    task = progress.add_task("Indexing...", total=2)
    refresh.reset_mock()

    progress.update(task, description="Processing file.py...")
    progress.advance(task)

    assert refresh.call_count == 2


def test_adaptive_eta_retains_history_as_window_grows():
    """Early samples remain available when the adaptive window expands."""
    now = [0.0]
    progress = AdaptiveProgress(
        disable=True,
        get_time=lambda: now[0],
        min_estimate_period=20,
        max_estimate_period=100,
    )
    progress.start()
    task_id = progress.add_task("Indexing...", total=10)

    for timestamp in (10.0, 30.0, 70.0):
        now[0] = timestamp
        progress.advance(task_id)

    task = progress.tasks[task_id]
    column = AdaptiveTimeRemainingColumn(min_period=20, max_period=100)

    assert progress.speed_estimate_period == 100
    assert len(task._progress) == 3
    assert column._time_remaining(task) == 210


def test_file_progress_weight_uses_bytes_and_keeps_empty_files_visible(tmp_path):
    small = tmp_path / "small.pdf"
    empty = tmp_path / "empty.pdf"
    small.write_bytes(b"x" * 4096)
    empty.touch()

    assert _file_progress_weight(small) == 4096
    assert _file_progress_weight(empty) == 1
    assert _file_progress_weight(tmp_path / "missing.pdf") == 1


def test_duplicate_manifest_records_canonical_source_path():
    qdrant = MagicMock()
    qdrant.retrieve.return_value = [
        SimpleNamespace(
            payload={
                "file_hash": "same-content",
                "chunk_count": 3,
                "file_size": 100,
                "store_type": "pdf",
                "canonical_path": "/papers/a.pdf",
            }
        )
    ]
    sync = MetadataBasedSync(qdrant)
    sync.upsert_file_manifest = MagicMock()

    sync.copy_file_manifest(
        "papers",
        "/papers/a.pdf",
        "/papers/b.pdf",
        "quick-b",
    )

    assert sync.upsert_file_manifest.call_args.kwargs["canonical_path"] == "/papers/a.pdf"


class MetadataQdrant:
    def __init__(self, metadata):
        self.metadata = dict(metadata)
        self.upserted = None

    def get_collection(self, _name):
        return SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=2)))
        )

    def retrieve(self, collection_name, ids, with_payload, with_vectors):
        return [SimpleNamespace(payload={**self.metadata, "is_metadata": True})]

    def upsert(self, collection_name, points):
        self.upserted = points[0].payload
        self.metadata = dict(self.upserted)


@pytest.mark.parametrize("corpus_type", ["pdf", "markdown", "code"])
def test_corpus_sync_backfills_missing_prompt_policy_for_all_types(corpus_type):
    qdrant = MetadataQdrant({"collection_type": corpus_type, "model": "stella"})

    metadata, issues = _maybe_backfill_legacy_prompt_policy(
        qdrant=qdrant,
        corpus="Docs",
        corpus_type=corpus_type,
        model_list=["stella"],
        metadata={"collection_type": corpus_type, "model": "stella"},
        output_json=True,
    )

    assert issues == []
    assert metadata["embedding_prompt_policy"]["stella"] == get_embedding_prompt_policy("stella")
    assert qdrant.upserted["collection_type"] == corpus_type


def test_corpus_sync_does_not_backfill_changed_prompt_policy():
    stale_policy = {
        **get_embedding_prompt_policy("stella"),
        "query": {"method": "encode"},
    }
    metadata = {
        "collection_type": "markdown",
        "model": "stella",
        "embedding_prompt_policy": {"stella": stale_policy},
    }
    qdrant = MetadataQdrant(metadata)

    _, issues = _maybe_backfill_legacy_prompt_policy(
        qdrant=qdrant,
        corpus="Docs",
        corpus_type="markdown",
        model_list=["stella"],
        metadata=metadata,
        output_json=True,
    )

    assert "differs" in issues[0]
    assert qdrant.upserted is None


def test_corpus_sync_allows_success_when_no_file_operations_failed():
    _raise_if_sync_failures(
        files_failed=0,
        meili_backfill_failed=0,
        qdrant_backfill_failed=0,
    )


def test_corpus_sync_rejects_success_when_file_operations_failed():
    with pytest.raises(RuntimeError) as exc:
        _raise_if_sync_failures(
            files_failed=1,
            meili_backfill_failed=2,
            qdrant_backfill_failed=3,
        )

    message = str(exc.value)
    assert "1 file(s) failed" in message
    assert "2 MeiliSearch backfill(s) failed" in message
    assert "3 Qdrant backfill(s) failed" in message
    # Extraction failures are deterministic: a plain re-run reprocesses the same
    # bytes through the same code path and fails identically, so the message must
    # not advertise --force as a retry. The --git-update caveat is still real.
    assert "--force" not in message
    assert "--git-update" in message


def test_fetch_chunks_for_files_bulk_preserves_pdf_ocr_metadata():
    qdrant = MagicMock()
    qdrant.scroll.return_value = (
        [
            SimpleNamespace(
                id="point-1",
                payload={
                    "text": "Recovered OCR text",
                    "file_path": "/docs/report.pdf",
                    "filename": "report.pdf",
                    "file_extension": ".pdf",
                    "chunk_index": 3,
                    "document_type": "pdf",
                    "page_number": 2,
                    "section_type": "references",
                    "section_title": "References",
                    "ocr_confidence": 64.5,
                    "ocr_language": "eng",
                    "ocr_pages_processed": 4,
                    "ocr_pages_failed": 1,
                    "ocr_low_confidence_word_count": 7,
                    "ocr_merge_strategy": "append_missing_pages",
                    "ocr_triggered_by": "quality_gate",
                    "quality_manifest": {
                        "schema_version": 1,
                        "source_hash": "abc123",
                        "quality_warnings": ["low_text_pages"],
                    },
                },
            )
        ],
        None,
    )

    chunks_by_file, error = _fetch_chunks_for_files_bulk(
        qdrant,
        "test-corpus",
        {"/docs/report.pdf"},
        verbose=False,
        output_json=True,
        console=MagicMock(),
    )

    assert error is None
    doc = chunks_by_file["/docs/report.pdf"][0]
    assert doc["ocr_confidence"] == 64.5
    assert doc["ocr_language"] == "eng"
    assert doc["ocr_pages_processed"] == 4
    assert doc["ocr_pages_failed"] == 1
    assert doc["ocr_low_confidence_word_count"] == 7
    assert doc["ocr_merge_strategy"] == "append_missing_pages"
    assert doc["ocr_triggered_by"] == "quality_gate"
    assert doc["quality_manifest"]["source_hash"] == "abc123"
    assert doc["section_type"] == "references"
    assert doc["section_title"] == "References"


def test_backfill_meili_to_qdrant_preserves_pdf_section_metadata(monkeypatch, tmp_path):
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    chunks = [
        {
            "text": "A cited work.",
            "metadata": {
                "page_number": 3,
                "section_type": "references",
                "section_title": "References",
                "section_offset": 0,
            },
        }
    ]
    monkeypatch.setattr(sync_module, "chunk_pdf_file", lambda *_args, **_kwargs: chunks)
    qdrant = MagicMock()
    embedding_client = MagicMock()
    embedding_client.embed.return_value = [[0.1, 0.2]]

    result = _backfill_meili_to_qdrant(
        qdrant=qdrant,
        embedding_client=embedding_client,
        corpus="papers",
        corpus_type="pdf",
        model_list=["test-model"],
        model_config={"chunk_size": 512, "chunk_overlap": 50},
        file_paths=[str(source)],
        verbose=False,
        output_json=True,
        progress=MagicMock(),
        backfill_task=1,
        text_workers=1,
    )

    assert result[:3] == (1, 1, 0)
    point = qdrant.upsert.call_args_list[0].kwargs["points"][0]
    assert point.payload["section_type"] == "references"
    assert point.payload["section_title"] == "References"
    assert point.payload["section_offset"] == 0


@pytest.mark.parametrize("backfill", [False, True], ids=["index", "parity-backfill"])
def test_corpus_sync_stores_section_offset(tmp_path, backfill):
    """Both Qdrant write sites of a sync keep the offset, 0 included."""
    source = (tmp_path / "paper.pdf").resolve()
    source.write_bytes(b"%PDF-1.4\n")
    offsets = [0, 412, None]
    chunks = [
        {
            "text": f"Chunk {index} of the paper.",
            "metadata": {
                "section_type": "unknown" if offset is None else "body",
                "section_title": None if offset is None else "Results",
                "section_offset": offset,
            },
        }
        for index, offset in enumerate(offsets)
    ]
    qdrant = MagicMock()
    meili = MagicMock()
    meili.health_check.return_value = True
    meili.index_exists.return_value = True
    manifests = MagicMock()
    manifests.get_unindexed_files.return_value = ([] if backfill else [source], [])
    manifests._get_indexed_file_paths_set.return_value = set()
    manifests.find_file_by_content_hash.return_value = []
    embedding_client = MagicMock()
    embedding_client.embed.side_effect = lambda texts, *_a, **_k: [[0.1, 0.2] for _ in texts]
    targets = {
        "create_qdrant_client": MagicMock(return_value=qdrant),
        "get_meili_client": MagicMock(return_value=meili),
        "get_collection_type": MagicMock(return_value="pdf"),
        "get_collection_metadata": MagicMock(return_value={"model": "arctic-m"}),
        "_maybe_backfill_legacy_prompt_policy": MagicMock(
            side_effect=lambda q, c, t, m, metadata, o: (metadata, [])
        ),
        "MetadataBasedSync": MagicMock(return_value=manifests),
        "_ensure_file_manifests": MagicMock(),
        "EmbeddingClient": MagicMock(return_value=embedding_client),
        "_report_embedding_backend": MagicMock(),
        "_finalize_embedding_clients": MagicMock(),
        "_plan_parity_backfill": MagicMock(return_value=([], [str(source)])),
        "chunk_pdf_file": MagicMock(return_value=chunks),
        "interaction_logger": MagicMock(),
    }
    with ExitStack() as stack:
        for name, value in targets.items():
            stack.enter_context(patch.object(sync_module, name, value))
        try:
            sync_module._sync_directory_locked(
                "Papers", (str(source),), None, "arctic-m", None, not backfill, False,
                None, None, True, None, False, True, parity=backfill,
            )  # fmt: skip
        except SystemExit:
            pass

    payloads = [
        point.payload
        for upsert in qdrant.upsert.call_args_list
        for point in upsert.kwargs.get("points", [])
        if "text" in (point.payload or {})
    ]
    assert [payload.get("section_offset") for payload in payloads] == offsets
    assert "section_offset" not in payloads[2]


def test_backfill_meili_to_qdrant_builds_code_quality_manifest(tmp_path):
    source = tmp_path / "example.py"
    source.write_text("def hello():\n    return 'world'\n")
    qdrant = MagicMock()
    embedding_client = MagicMock()
    embedding_client.embed.return_value = [[0.1, 0.2]]
    progress = MagicMock()

    files_success, chunks_success, files_failed, skipped = _backfill_meili_to_qdrant(
        qdrant=qdrant,
        embedding_client=embedding_client,
        corpus="code-corpus",
        corpus_type="code",
        model_list=["test-model"],
        model_config={"chunk_size": 8000, "chunk_overlap": 20},
        file_paths=[str(source)],
        verbose=False,
        output_json=True,
        progress=progress,
        backfill_task=1,
        text_workers=1,
    )

    assert files_success == 1
    assert chunks_success >= 1
    assert files_failed == 0
    assert skipped == []
    points = qdrant.upsert.call_args_list[0].kwargs["points"]
    manifest = points[0].payload["quality_manifest"]
    assert manifest["extractor"] == "code"
    assert manifest["source_hash"] == points[0].payload["source_hash"]


def test_backfill_meili_to_qdrant_batches_embeddings_per_file(monkeypatch, tmp_path):
    source = tmp_path / "example.py"
    source.write_text("print('hello')\n")
    chunks = [
        {"text": "first", "metadata": {"method": "line"}},
        {"text": "second", "metadata": {"method": "line"}},
        {"text": "third", "metadata": {"method": "line"}},
    ]
    monkeypatch.setattr(sync_module, "chunk_code_file", lambda *args, **kwargs: chunks)

    qdrant = MagicMock()
    embedding_client = MagicMock()

    def embed(texts, model, max_internal_batch=None):
        base = 10 if model == "model-a" else 20
        return [[base + i] for i, _ in enumerate(texts)]

    embedding_client.embed.side_effect = embed

    files_success, chunks_success, files_failed, skipped = sync_module._backfill_meili_to_qdrant(
        qdrant=qdrant,
        embedding_client=embedding_client,
        corpus="code-corpus",
        corpus_type="code",
        model_list=["model-a", "model-b"],
        model_config={"chunk_size": 8000, "chunk_overlap": 20},
        file_paths=[str(source)],
        verbose=False,
        output_json=True,
        progress=MagicMock(),
        backfill_task=1,
        text_workers=1,
        max_embedding_batch=2,
    )

    assert files_success == 1
    assert chunks_success == 3
    assert files_failed == 0
    assert skipped == []
    assert embedding_client.embed.call_count == 2
    for call in embedding_client.embed.call_args_list:
        assert call.args[0] == ["first", "second", "third"]
        assert call.kwargs["max_internal_batch"] == 2

    points = qdrant.upsert.call_args_list[0].kwargs["points"]
    assert [point.vector["model-a"] for point in points] == [[10], [11], [12]]
    assert [point.vector["model-b"] for point in points] == [[20], [21], [22]]


def test_backfill_meili_to_qdrant_writes_manifest_for_zero_chunks(monkeypatch, tmp_path):
    source = tmp_path / "empty.py"
    source.write_text("")
    monkeypatch.setattr(sync_module, "chunk_code_file", lambda *args, **kwargs: [])
    qdrant = MagicMock()
    qdrant.get_collection.return_value = SimpleNamespace(
        payload_schema={},
        config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=3))),
    )

    result = sync_module._backfill_meili_to_qdrant(
        qdrant=qdrant,
        embedding_client=MagicMock(),
        corpus="code-corpus",
        corpus_type="code",
        model_list=["model-a"],
        model_config={"chunk_size": 8000, "chunk_overlap": 20},
        file_paths=[str(source)],
        verbose=False,
        output_json=True,
        progress=MagicMock(),
        backfill_task=1,
    )

    assert result[:3] == (1, 0, 0)
    manifest = qdrant.upsert.call_args.kwargs["points"][0].payload
    assert manifest["metadata_type"] == "file_manifest"
    assert manifest["chunk_count"] == 0


def test_repair_meili_version_identifier_stamps_persisted_schema():
    index = MagicMock()
    index.get_documents.side_effect = [
        {
            "results": [
                {
                    "id": "doc-1",
                    "file_path": "/repo/example.py",
                    "chunk_index": 0,
                    "git_project_identifier": "proj#main",
                    "git_project_name": "proj",
                    "git_branch": "main",
                    "git_commit_hash": "abcdef123456",
                }
            ]
        },
        {"results": []},
    ]
    index.update_documents.return_value = SimpleNamespace(task_uid=123)
    meili = MagicMock()
    meili.get_index.return_value = index

    updated, failed = _repair_meili_metadata(
        qdrant=MagicMock(),
        meili=meili,
        corpus="code-corpus",
        output_json=True,
        console=MagicMock(),
    )

    assert updated == 1
    assert failed == 0
    update_doc = index.update_documents.call_args.args[0][0]
    assert update_doc["schema_version"] == 1
    assert update_doc["app_version"]
    assert update_doc["git_version_identifier"] == "proj#main@abcdef1"


def test_fetch_chunks_for_files_bulk_skips_file_manifest_points():
    """File manifest points are bookkeeping, not content, and must not reach MeiliSearch.

    Manifests carry a file_path, so an unfiltered scroll picks them up and
    uploads one extra document per file. That leaves MeiliSearch permanently
    one chunk ahead of Qdrant's manifest chunk_count, so parity reports a
    chunk_mismatch that re-running parity can never resolve.
    """
    qdrant = MagicMock()
    qdrant.scroll.return_value = (
        [
            SimpleNamespace(
                id="chunk-point",
                payload={
                    "text": "Real chunk text",
                    "file_path": "/docs/paper.pdf",
                    "filename": "paper.pdf",
                    "file_extension": ".pdf",
                    "chunk_index": 0,
                },
            ),
            SimpleNamespace(
                id="manifest-point",
                payload={
                    "is_metadata": True,
                    "metadata_type": "file_manifest",
                    "manifest_schema_version": 1,
                    "file_path": "/docs/paper.pdf",
                    "chunk_count": 1,
                    "file_size": 1234,
                    "store_type": "pdf",
                },
            ),
        ],
        None,
    )

    chunks_by_file, error = _fetch_chunks_for_files_bulk(
        qdrant,
        "test-corpus",
        {"/docs/paper.pdf"},
        verbose=False,
        output_json=True,
        console=MagicMock(),
    )

    assert error is None
    docs = chunks_by_file["/docs/paper.pdf"]
    assert [d["id"] for d in docs] == ["chunk-point"]


def test_parity_does_not_backfill_pdf_aliases_to_meili():
    """Alias manifests share the canonical path's chunks, so MeiliSearch never
    holds documents under the alias path. Treating them as missing sends the
    backfill on a full Qdrant scan that finds nothing and warns per alias.
    """
    sync_manager = MagicMock()
    sync_manager.get_alias_file_paths.return_value = {"/papers/copy.pdf"}

    missing = _qdrant_paths_missing_from_meili(
        sync_manager,
        "Papers",
        qdrant_file_paths={"/papers/a.pdf", "/papers/copy.pdf", "/papers/b.pdf"},
        meili_file_paths={"/papers/a.pdf"},
    )

    assert missing == {"/papers/b.pdf"}
    sync_manager.get_alias_file_paths.assert_called_once_with("Papers")


def test_backfill_meili_to_qdrant_splits_a_file_over_the_upsert_budget(monkeypatch, tmp_path):
    from arcaneum.indexing import qdrant_batching

    source = tmp_path / "example.py"
    source.write_text("print('hello')\n")
    chunks = [{"text": "y" * 2000, "metadata": {"method": "line"}} for _ in range(6)]
    monkeypatch.setattr(sync_module, "chunk_code_file", lambda *args, **kwargs: chunks)
    monkeypatch.setattr(qdrant_batching, "QDRANT_UPSERT_BUDGET_BYTES", 2 * 4096)

    qdrant = MagicMock()
    embedding_client = MagicMock()
    embedding_client.embed.side_effect = lambda texts, model, max_internal_batch=None: [
        [0.1, 0.2] for _ in texts
    ]

    files_success, chunks_success, files_failed, _ = sync_module._backfill_meili_to_qdrant(
        qdrant=qdrant,
        embedding_client=embedding_client,
        corpus="code-corpus",
        corpus_type="code",
        model_list=["model-a"],
        model_config={"chunk_size": 8000, "chunk_overlap": 20},
        file_paths=[str(source)],
        verbose=False,
        output_json=True,
        progress=MagicMock(),
        backfill_task=1,
        text_workers=1,
    )

    assert (files_success, chunks_success, files_failed) == (1, 6, 0)
    chunk_calls = [
        call
        for call in qdrant.upsert.call_args_list
        if call.kwargs["points"][0].payload.get("metadata_type") != "file_manifest"
    ]
    assert len(chunk_calls) > 1
    for call in chunk_calls:
        size = sum(qdrant_batching.point_request_bytes(p) for p in call.kwargs["points"])
        assert size <= 2 * 4096
    sent = [p.payload["chunk_index"] for call in chunk_calls for p in call.kwargs["points"]]
    assert sent == list(range(6))


def test_backfill_meili_to_qdrant_reports_an_oversized_chunk_by_file(monkeypatch, tmp_path):
    from arcaneum.indexing import qdrant_batching

    source = tmp_path / "example.py"
    source.write_text("print('hello')\n")
    chunks = [{"text": "y" * 5000, "metadata": {"method": "line"}}]
    monkeypatch.setattr(sync_module, "chunk_code_file", lambda *args, **kwargs: chunks)
    monkeypatch.setattr(qdrant_batching, "QDRANT_UPSERT_BUDGET_BYTES", 1024)
    errors = []
    monkeypatch.setattr(sync_module.logger, "error", lambda msg, *a, **k: errors.append(msg))

    qdrant = MagicMock()
    embedding_client = MagicMock()
    embedding_client.embed.side_effect = lambda texts, model, max_internal_batch=None: [
        [0.1, 0.2] for _ in texts
    ]

    files_success, chunks_success, files_failed, _ = sync_module._backfill_meili_to_qdrant(
        qdrant=qdrant,
        embedding_client=embedding_client,
        corpus="code-corpus",
        corpus_type="code",
        model_list=["model-a"],
        model_config={"chunk_size": 8000, "chunk_overlap": 20},
        file_paths=[str(source)],
        verbose=False,
        output_json=True,
        progress=MagicMock(),
        backfill_task=1,
        text_workers=1,
    )

    assert (files_success, chunks_success, files_failed) == (0, 0, 1)
    qdrant.upsert.assert_not_called()
    assert len(errors) == 1
    assert str(source.absolute()) in errors[0]
    assert "bytes" in errors[0]


def test_backfill_meili_to_qdrant_removes_a_partial_upload(monkeypatch, tmp_path):
    from arcaneum.indexing import qdrant_batching

    source = tmp_path / "example.py"
    source.write_text("print('hello')\n")
    chunks = [{"text": "y" * 2000, "metadata": {"method": "line"}} for _ in range(6)]
    monkeypatch.setattr(sync_module, "chunk_code_file", lambda *args, **kwargs: chunks)
    monkeypatch.setattr(qdrant_batching, "QDRANT_UPSERT_BUDGET_BYTES", 2 * 4096)

    qdrant = MagicMock()
    sent = []

    def upsert(collection_name, points, wait=True):
        if sent:
            raise RuntimeError("upsert refused")
        sent.extend(points)

    qdrant.upsert.side_effect = upsert
    embedding_client = MagicMock()
    embedding_client.embed.side_effect = lambda texts, model, max_internal_batch=None: [
        [0.1, 0.2] for _ in texts
    ]

    files_success, chunks_success, files_failed, _ = sync_module._backfill_meili_to_qdrant(
        qdrant=qdrant,
        embedding_client=embedding_client,
        corpus="code-corpus",
        corpus_type="code",
        model_list=["model-a"],
        model_config={"chunk_size": 8000, "chunk_overlap": 20},
        file_paths=[str(source)],
        verbose=False,
        output_json=True,
        progress=MagicMock(),
        backfill_task=1,
        text_workers=1,
    )

    assert (files_success, chunks_success, files_failed) == (0, 0, 1)
    assert sent
    qdrant.delete.assert_called_once()
    deleted = qdrant.delete.call_args.kwargs["points_selector"].points
    assert deleted == [p.id for p in sent]


def test_fetch_chunks_for_files_bulk_writes_meilisearch_field_names():
    """A backfilled code chunk carries the fields to_meilisearch_doc writes.

    The hand mapping wrote git_project_name and git_branch, where MeiliSearch
    filters on project and branch, so a project= filter missed every
    backfilled document (RDR-027 Q9's --to meili refill).
    """
    from arcaneum.fulltext.indexes import SOURCE_CODE_SETTINGS
    from arcaneum.search.filters import parse_filter, to_meilisearch_filter

    qdrant = MagicMock()
    qdrant.scroll.return_value = (
        [
            SimpleNamespace(
                id="code-point",
                payload={
                    "text": "def run(): pass",
                    "file_path": "/repo/run.py",
                    "filename": "run.py",
                    "file_extension": ".py",
                    "chunk_index": 0,
                    "programming_language": "python",
                    "line_number": 12,
                    "git_project_name": "arcaneum",
                    "git_branch": "main",
                    "git_project_identifier": "arcaneum#main",
                    "git_version_identifier": "arcaneum#main@abcdef1",
                    "git_commit_hash": "abcdef1",
                    "function_names": ["run"],
                    "embedding_model": "jina-code",
                },
            )
        ],
        None,
    )

    chunks_by_file, error = _fetch_chunks_for_files_bulk(
        qdrant,
        "code-corpus",
        {"/repo/run.py"},
        verbose=False,
        output_json=True,
        console=MagicMock(),
    )

    assert error is None
    doc = chunks_by_file["/repo/run.py"][0]
    assert doc["project"] == "arcaneum"
    assert doc["branch"] == "main"
    assert doc["language"] == "python"
    assert doc["line_number"] == 12
    assert doc["git_version_identifier"] == "arcaneum#main@abcdef1"
    assert doc["function_names"] == ["run"]
    assert doc["schema_version"] == 1 and doc["app_version"]
    for qdrant_only in ("git_project_name", "git_branch", "git_commit_hash", "embedding_model"):
        assert qdrant_only not in doc
    # The filter a project= search sends names a field MeiliSearch filters on.
    native = to_meilisearch_filter(parse_filter("project=arcaneum"))
    assert native.split()[0] == "project"
    assert "project" in SOURCE_CODE_SETTINGS["filterableAttributes"]
