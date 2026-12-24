"""CLI tests for corpus management commands.

Tests for 'arc corpus' subcommands: create, list, delete, info, items, verify, parity, sync.
"""

import json
from types import SimpleNamespace

import pytest


def _collection_info(points_count=6, vectors=None):
    if vectors is None:
        vectors = SimpleNamespace(size=768, distance="Cosine")
    return SimpleNamespace(
        points_count=points_count,
        config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)),
    )


def _mock_corpus_list_clients(
    monkeypatch,
    metadata_by_name,
    collection_info_by_name,
    meili_chunks=None,
    qdrant_payloads_by_name=None,
    qdrant_scroll_pages_by_name=None,
    qdrant_scroll_calls=None,
    qdrant_facets_by_name=None,
    qdrant_facet_calls=None,
    qdrant_metadata_updates=None,
    global_meili_stats=None,
):
    from arcaneum.cli import corpus
    from arcaneum.retrieval import corpora as corpora_core

    meili_chunks = meili_chunks or {}
    qdrant_payloads_by_name = qdrant_payloads_by_name or {}
    qdrant_scroll_pages_by_name = qdrant_scroll_pages_by_name or {}
    qdrant_facets_by_name = qdrant_facets_by_name or {}

    class Qdrant:
        def get_collections(self):
            return SimpleNamespace(
                collections=[SimpleNamespace(name=name) for name in metadata_by_name]
            )

        def get_collection(self, name):
            return collection_info_by_name[name]

        def scroll(self, collection_name, **_kwargs):
            if qdrant_scroll_calls is not None:
                qdrant_scroll_calls[collection_name] = (
                    qdrant_scroll_calls.get(collection_name, 0) + 1
                )
            if collection_name in qdrant_scroll_pages_by_name:
                page_index = qdrant_scroll_calls[collection_name] - 1
                payloads, next_offset = qdrant_scroll_pages_by_name[collection_name][page_index]
                return [SimpleNamespace(payload=payload) for payload in payloads], next_offset
            payloads = qdrant_payloads_by_name.get(collection_name, [])
            return [SimpleNamespace(payload=payload) for payload in payloads], None

        def facet(self, collection_name, key, **_kwargs):
            if qdrant_facet_calls is not None:
                qdrant_facet_calls.append((collection_name, key))
            counts = qdrant_facets_by_name.get(collection_name, {}).get(key, [])
            return SimpleNamespace(
                hits=[SimpleNamespace(value=value, count=count) for value, count in counts]
            )

    class Meili:
        def health_check(self):
            return True

        def list_indexes(self):
            return [{"uid": name} for name in meili_chunks]

        def get_index_stats(self, name):
            return {"numberOfDocuments": meili_chunks[name]}

        def get_stats(self):
            if global_meili_stats is not None:
                return global_meili_stats
            return {
                "indexes": {
                    name: {"numberOfDocuments": count} for name, count in meili_chunks.items()
                }
            }

    def record_update(_client, name, **updates):
        if qdrant_metadata_updates is not None:
            qdrant_metadata_updates.append((name, updates))
        return {**metadata_by_name.get(name, {}), **updates}

    monkeypatch.setattr(corpus, "create_qdrant_client", lambda: Qdrant())
    monkeypatch.setattr(corpus, "create_meili_client", lambda: Meili())
    # Listing reads through the retrieval core; any metadata write from either
    # module is recorded so tests can assert that listing stays read-only.
    for module in (corpus, corpora_core):
        monkeypatch.setattr(
            module,
            "get_collection_metadata",
            lambda _client, name: metadata_by_name.get(name, {}),
        )
        monkeypatch.setattr(module, "update_collection_metadata", record_update, raising=False)


def _mock_corpus_update_clients(monkeypatch, metadata):
    from arcaneum.cli import corpus

    class Qdrant:
        def get_collection(self, name):
            return _collection_info()

    monkeypatch.setattr(corpus, "create_qdrant_client", lambda: Qdrant())
    monkeypatch.setattr(
        corpus,
        "update_collection_metadata",
        lambda _client, _name, **_updates: metadata,
    )


def test_full_directory_sync_stamps_exact_count_metadata(monkeypatch):
    from arcaneum.cli import sync

    updates = []
    monkeypatch.setattr(
        sync,
        "update_collection_metadata",
        lambda _client, name, **metadata: updates.append((name, metadata)),
    )

    sync._stamp_full_directory_count_metadata(
        object(),
        "code-corpus",
        "code",
        {"/repo/a.py", "/repo/b.py", "/other/c.py"},
        ["/repo", "/other"],
        files_failed=0,
    )

    assert updates == [
        (
            "code-corpus",
            {
                "item_count": 2,
                "item_unit": "repositories",
                "file_count": 3,
                "file_unit": "source files",
                "count_source": "sync",
                "counts_updated_at": updates[0][1]["counts_updated_at"],
            },
        )
    ]


def test_full_directory_sync_skips_count_metadata_when_files_failed(monkeypatch):
    from arcaneum.cli import sync

    updates = []
    monkeypatch.setattr(
        sync,
        "update_collection_metadata",
        lambda _client, name, **metadata: updates.append((name, metadata)),
    )

    sync._stamp_full_directory_count_metadata(
        object(),
        "docs",
        "markdown",
        {"/docs/a.md"},
        [],
        files_failed=1,
    )

    assert updates == []


def test_corpus_verify_json_exposes_dropped_chunk_manifest(monkeypatch):
    from arcaneum.cli import corpus
    from arcaneum.indexing import verify as verify_module

    manifest = {
        "dropped_chunk_count": 2,
        "dropped_chunk_reason": "replacement_character_ratio_gt_0.05",
    }
    verification = SimpleNamespace(
        collection_name="Docs",
        collection_type="pdf",
        is_healthy=False,
        total_points=0,
        total_items=1,
        complete_items=1,
        incomplete_items=0,
        duplicate_items=0,
        duplicate_source_groups=1,
        garbled_items=1,
        dropout_items=1,
        dropped_chunks=2,
        sub_floor_chunks=1,
        kept_sub_floor_chunks=4,
        stale_policy_items=1,
        stale_extraction_items=3,
        quality_manifest_gaps=1,
        schema_version=1,
        app_version="test",
        errors=[],
        files=[
            SimpleNamespace(
                file_path="/tmp/all-garbage.pdf",
                is_complete=True,
                has_duplicate_chunks=False,
                duplicate_chunk_count=0,
                quality_manifest=manifest,
            )
        ],
    )
    monkeypatch.setattr(corpus, "create_qdrant_client", lambda: object())
    verify_calls = []

    def verify(*args, **kwargs):
        verify_calls.append((args, kwargs))
        return verification

    monkeypatch.setattr(verify_module.CollectionVerifier, "verify_collection", verify)
    monkeypatch.setattr(
        corpus,
        "create_meili_client",
        lambda: SimpleNamespace(health_check=lambda: False),
    )
    output = {}
    monkeypatch.setattr(
        corpus,
        "print_json",
        lambda status, message, data: output.update(
            {"status": status, "message": message, "data": data}
        ),
    )

    corpus.corpus_verify_command("Docs", project=None, verbose=False, output_json=True, deep=False)

    assert output["data"]["qdrant"]["files"][0]["quality_manifest"] == manifest
    assert output["data"]["quality"] == {
        "garbled_files": 1,
        "dropout_files": 1,
        "dropped_chunks": 2,
        "sub_floor_chunks": 1,
        "duplicate_source_groups": 1,
        "stale_policy_files": 1,
        "stale_extraction_files": 3,
        "incomplete_files": 0,
        "quality_manifest_gaps": 1,
        "warnings": [
            {"code": "garbled_files", "count": 1},
            {"code": "dropout_files", "count": 1},
            {"code": "dropped_chunks", "count": 2},
            {"code": "sub_floor_chunks", "count": 1},
            {"code": "duplicate_source_groups", "count": 1},
            {"code": "stale_policy_files", "count": 1},
            {"code": "stale_extraction_files", "count": 3},
            {"code": "quality_manifest_gaps", "count": 1},
        ],
        "kept_sub_floor_chunks": 4,
        "mode": "persisted",
    }
    assert output["data"]["service_errors"] == ["MeiliSearch: Server not available"]
    assert verify_calls[0][1]["deep"] is False


def test_corpus_verify_strict_exits_nonzero_for_quality_issues(monkeypatch):
    from arcaneum.cli import corpus
    from arcaneum.indexing import verify as verify_module

    verification = SimpleNamespace(
        collection_name="Docs",
        collection_type="pdf",
        is_healthy=False,
        total_points=1,
        total_items=1,
        complete_items=0,
        incomplete_items=1,
        duplicate_items=0,
        schema_version=1,
        app_version="test",
        errors=[],
        files=[],
    )
    monkeypatch.setattr(corpus, "create_qdrant_client", lambda: object())
    monkeypatch.setattr(
        verify_module.CollectionVerifier,
        "verify_collection",
        lambda *_args, **_kwargs: verification,
    )
    monkeypatch.setattr(
        corpus,
        "create_meili_client",
        lambda: SimpleNamespace(health_check=lambda: False),
    )
    monkeypatch.setattr(corpus, "print_json", lambda *_args, **_kwargs: None)

    with pytest.raises(SystemExit) as exc_info:
        corpus.corpus_verify_command(
            "Docs",
            project=None,
            verbose=False,
            output_json=True,
            strict=True,
        )

    assert exc_info.value.code == 1


def _verification_result(collection_type="pdf", total_points=3, qdrant_payloads=()):
    # Like the real verifier, file-level results carry each file's point
    # counts (code collections report projects instead).
    files = []
    if collection_type != "code":
        counts = {}
        for payload in qdrant_payloads:
            counts[payload["file_path"]] = counts.get(payload["file_path"], 0) + 1
        files = [
            SimpleNamespace(
                file_path=path,
                actual_chunks=count,
                duplicate_chunk_count=0,
                is_complete=True,
                has_duplicate_chunks=False,
                quality_manifest=None,
            )
            for path, count in counts.items()
        ]
    return SimpleNamespace(
        collection_name="Docs",
        collection_type=collection_type,
        is_healthy=True,
        total_points=total_points,
        total_items=2,
        complete_items=2,
        incomplete_items=0,
        duplicate_items=0,
        schema_version=1,
        app_version="test",
        errors=[],
        files=files,
        projects=[],
    )


def _mock_parity_clients(
    monkeypatch, qdrant_payloads, meili_docs, collection_type="pdf", scroll_calls=None
):
    """Patch both store clients so verify/items see the given chunks."""
    from arcaneum.cli import corpus
    from arcaneum.indexing import verify as verify_module

    class Qdrant:
        def scroll(self, collection_name, **_kwargs):
            if scroll_calls is not None:
                scroll_calls.append(collection_name)
            return [SimpleNamespace(payload=payload) for payload in qdrant_payloads], None

    class Index:
        def get_documents(self, params):
            start = params["offset"]
            return {"results": meili_docs[start : start + params["limit"]]}

    class Meili:
        def health_check(self):
            return True

        def index_exists(self, _name):
            return True

        def get_index_stats(self, _name):
            return {"numberOfDocuments": len(meili_docs), "isIndexing": False}

        def get_index_settings(self, _name):
            return {"searchableAttributes": ["content"], "filterableAttributes": ["file_path"]}

        def search(self, _name, _query, limit=1):
            return {"hits": meili_docs[:limit]}

        def get_index(self, _name):
            return Index()

    monkeypatch.setattr(corpus, "create_qdrant_client", lambda: Qdrant())
    monkeypatch.setattr(corpus, "create_meili_client", lambda: Meili())
    monkeypatch.setattr(
        verify_module.CollectionVerifier,
        "verify_collection",
        lambda *_args, **_kwargs: _verification_result(
            collection_type, len(qdrant_payloads), qdrant_payloads
        ),
    )
    output = {}
    monkeypatch.setattr(
        corpus,
        "print_json",
        lambda status, message, data: output.update(
            {"status": status, "message": message, "data": data}
        ),
    )
    return output


def test_corpus_verify_parity_reuses_verifier_counts_instead_of_rescanning(monkeypatch):
    """The verifier already scrolled every point; parity must not scroll again."""
    from arcaneum.cli import corpus

    chunks = [{"file_path": "/docs/a.pdf"}, {"file_path": "/docs/a.pdf"}]
    scroll_calls = []
    output = _mock_parity_clients(
        monkeypatch, chunks, [dict(c) for c in chunks], scroll_calls=scroll_calls
    )

    corpus.corpus_verify_command("Docs", project=None, verbose=False, output_json=True)

    assert output["data"]["parity_status"] == "synced"
    assert scroll_calls == []


def test_corpus_verify_reports_synced_when_stores_agree(monkeypatch):
    from arcaneum.cli import corpus

    chunks = [
        {"file_path": "/docs/a.pdf"},
        {"file_path": "/docs/a.pdf"},
        {"file_path": "/docs/b.pdf"},
    ]
    output = _mock_parity_clients(monkeypatch, chunks, [dict(c) for c in chunks])

    corpus.corpus_verify_command("Docs", project=None, verbose=False, output_json=True)

    data = output["data"]
    assert data["parity_status"] == "synced"
    assert data["parity"] == {
        "status": "synced",
        "summary": {"synced": 2, "mismatch": 0, "qdrant_only": 0, "meili_only": 0},
        "items": [],
    }
    assert data["overall_healthy"] is True


def test_corpus_verify_reports_mismatch_naming_the_file(monkeypatch):
    from arcaneum.cli import corpus

    qdrant_chunks = [
        {"file_path": "/docs/a.pdf"},
        {"file_path": "/docs/a.pdf"},
        {"file_path": "/docs/b.pdf"},
        {"file_path": "/docs/c.pdf"},
    ]
    # One chunk of a.pdf and all of c.pdf were deleted from MeiliSearch;
    # d.pdf exists only in MeiliSearch.
    meili_docs = [
        {"file_path": "/docs/a.pdf"},
        {"file_path": "/docs/b.pdf"},
        {"file_path": "/docs/d.pdf"},
    ]
    output = _mock_parity_clients(monkeypatch, qdrant_chunks, meili_docs)

    with pytest.raises(SystemExit) as exc_info:
        corpus.corpus_verify_command(
            "Docs", project=None, verbose=False, output_json=True, strict=True
        )

    assert exc_info.value.code == 1
    data = output["data"]
    assert data["parity_status"] == "mismatch"
    assert data["overall_healthy"] is False
    assert data["parity"]["summary"] == {
        "synced": 1,
        "mismatch": 1,
        "qdrant_only": 1,
        "meili_only": 1,
    }
    assert data["parity"]["items"] == [
        {"id": "/docs/a.pdf", "qdrant_chunks": 2, "meili_chunks": 1, "status": "mismatch"},
        {"id": "/docs/c.pdf", "qdrant_chunks": 1, "meili_chunks": 0, "status": "qdrant_only"},
        {"id": "/docs/d.pdf", "qdrant_chunks": 0, "meili_chunks": 1, "status": "meili_only"},
    ]


def test_corpus_verify_text_output_lists_unsynced_items(monkeypatch, capsys):
    from arcaneum.cli import corpus

    qdrant_chunks = [{"file_path": "/docs/a.pdf"}, {"file_path": "/docs/b.pdf"}]
    meili_docs = [{"file_path": "/docs/a.pdf"}]
    _mock_parity_clients(monkeypatch, qdrant_chunks, meili_docs)

    corpus.corpus_verify_command("Docs", project=None, verbose=False, output_json=False)

    out = capsys.readouterr().out
    assert "Status: mismatch" in out
    assert "Items: 1 synced, 1 qdrant_only" in out
    assert "/docs/b.pdf: qdrant_only (qdrant 1, meili 0)" in out
    assert "Fix with: arc corpus repair Docs" in out


def test_corpus_verify_parity_honors_project_filter(monkeypatch):
    from arcaneum.cli import corpus

    qdrant_chunks = [
        {"git_project_identifier": "repo#main"},
        {"git_project_identifier": "other#main"},
    ]
    # other#main is out of parity, but only repo#main is being verified.
    meili_docs = [{"git_project_identifier": "repo#main"}]
    output = _mock_parity_clients(monkeypatch, qdrant_chunks, meili_docs, collection_type="code")

    corpus.corpus_verify_command("Code", project="repo#main", verbose=False, output_json=True)

    assert output["data"]["parity_status"] == "synced"
    assert output["data"]["parity"]["summary"]["synced"] == 1


def test_corpus_verify_reports_unknown_parity_when_scan_fails(monkeypatch):
    from arcaneum.cli import corpus

    chunks = [{"file_path": "/docs/a.pdf"}]
    output = _mock_parity_clients(monkeypatch, chunks, chunks)

    def fail(*_args, **_kwargs):
        raise RuntimeError("scroll timed out")

    monkeypatch.setattr(corpus, "_scan_meili_parity_items", fail)

    corpus.corpus_verify_command("Docs", project=None, verbose=False, output_json=True)

    data = output["data"]
    assert data["parity_status"] == "unknown"
    assert data["parity"]["reason"] == "Parity scan failed: scroll timed out"
    assert data["overall_healthy"] is False


def test_corpus_items_reports_per_item_parity(monkeypatch):
    from arcaneum.cli import corpus
    from arcaneum.indexing import collection_metadata

    qdrant_chunks = [
        {"file_path": "/docs/a.md", "filename": "a.md"},
        {"file_path": "/docs/a.md", "filename": "a.md"},
        {"file_path": "/docs/b.md", "filename": "b.md"},
    ]
    meili_docs = [{"file_path": "/docs/a.md", "filename": "a.md"}]
    output = _mock_parity_clients(monkeypatch, qdrant_chunks, meili_docs)
    monkeypatch.setattr(
        collection_metadata,
        "get_collection_metadata",
        lambda *_args: {"collection_type": "markdown"},
    )

    corpus.corpus_items_command("Docs", output_json=True)

    data = output["data"]
    assert data["summary"] == {"synced": 0, "mismatch": 1, "qdrant_only": 1, "meili_only": 0}
    assert [
        (i["id"], i["qdrant_chunks"], i["meili_chunks"], i["status"]) for i in data["items"]
    ] == [
        ("/docs/a.md", 2, 1, "mismatch"),
        ("/docs/b.md", 1, 0, "qdrant_only"),
    ]


def test_corpus_module_exports_expected_commands():
    """Every documented 'arc corpus' subcommand function is importable."""
    from arcaneum.cli import corpus

    expected = {
        "create_corpus_command",
        "update_corpus_command",
        "list_corpora_command",
        "delete_corpus_command",
        "corpus_info_command",
        "corpus_verify_command",
    }
    missing = [name for name in expected if not callable(getattr(corpus, name, None))]
    assert missing == [], f"corpus module missing exported commands: {missing}"


def test_corpus_create_indexes_file_path_and_chunk_index(monkeypatch):
    """A new corpus gets the indexes sync filters on (RDR-027 Q3)."""
    from unittest.mock import MagicMock

    from arcaneum.cli import corpus

    events = []
    qdrant = MagicMock()
    meili = MagicMock()
    meili.health_check.return_value = True
    meili.index_exists.return_value = False
    sync_manager = MagicMock()
    sync_manager.ensure_corpus_payload_indexes.side_effect = lambda name: events.append(
        ("indexes", name)
    )
    monkeypatch.setattr(corpus, "create_qdrant_client", lambda: qdrant)
    monkeypatch.setattr(corpus, "create_meili_client", lambda: meili)
    monkeypatch.setattr(corpus, "build_vectors_config", lambda _models: {})
    monkeypatch.setattr(corpus, "get_model_dimensions", lambda _model: 768)
    monkeypatch.setattr(
        corpus, "set_collection_metadata", lambda **_kwargs: events.append(("metadata",))
    )
    monkeypatch.setattr(corpus, "MetadataBasedSync", lambda client: sync_manager)

    corpus.create_corpus_command("Docs", "markdown", "arctic-m", None, output_json=True)

    assert events == [("metadata",), ("indexes", "Docs")]


def test_corpus_module_uses_interaction_logger():
    """corpus commands rely on the shared interaction_logger singleton."""
    from arcaneum.cli.corpus import interaction_logger
    from arcaneum.cli.interaction_logger import interaction_logger as canonical

    # Must be the same singleton, not some unrelated object with matching attrs
    assert interaction_logger is canonical


class TestCorpusCollectionMetadata:
    """CollectionType enum covers all corpus types the CLI advertises."""

    def test_collection_type_values_include_pdf_code_markdown(self):
        from arcaneum.indexing.collection_metadata import CollectionType

        values = set(CollectionType.values())
        assert {"pdf", "code", "markdown"}.issubset(values), (
            f"CollectionType missing required values: {values}"
        )


class TestCorpusDefaultModels:
    """Stable model defaults are inferred from corpus type."""

    def test_document_corpora_default_to_arctic_m(self):
        from arcaneum.cli.corpus import default_models_for_type

        assert default_models_for_type("pdf") == "arctic-m"
        assert default_models_for_type("markdown") == "arctic-m"

    def test_code_corpora_default_to_lightweight_code_model(self):
        from arcaneum.cli.corpus import default_models_for_type

        assert default_models_for_type("code") == "jina-code"


class TestCorpusMarkdownChunking:
    """Corpus sync markdown chunking should avoid embedding-time truncation."""

    def test_chunk_markdown_file_applies_hard_max_chars(self, tmp_path):
        from arcaneum.cli.sync import chunk_markdown_file

        marker = "TAIL_SENTINEL"
        file_path = tmp_path / "large.md"
        file_path.write_text("# Big\n\n" + ("A" * 900) + marker, encoding="utf-8")

        chunks = chunk_markdown_file(
            file_path,
            chunk_size=1000,
            chunk_overlap=10,
            hard_max_chars=300,
        )

        assert len(chunks) > 1
        assert all(len(chunk["text"]) <= 300 for chunk in chunks)
        assert any(marker in chunk["text"] for chunk in chunks)
        assert any(chunk["metadata"].get("hard_split") is True for chunk in chunks)


class TestCorpusListModelInfo:
    """Corpus list exposes embedding model metadata for selection and audits."""

    def test_meili_client_construction_failure_still_lists_qdrant(self, monkeypatch, capsys):
        from arcaneum.cli import corpus
        from arcaneum.cli.corpus import list_corpora_command

        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={"docs": {"collection_type": "pdf", "model": "arctic-m"}},
            collection_info_by_name={"docs": _collection_info()},
        )

        def unreadable_key():
            raise PermissionError("meili key file unreadable")

        monkeypatch.setattr(corpus, "create_meili_client", unreadable_key)

        list_corpora_command(details=False, output_json=True)

        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "success"
        assert [c["name"] for c in payload["data"]["corpora"]] == ["docs"]
        assert payload["data"]["service_errors"] == ["MeiliSearch: meili key file unreadable"]

    def test_json_includes_single_model_backend_vector_and_policy(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import list_corpora_command

        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={
                "docs": {
                    "collection_type": "pdf",
                    "model": "arctic-m",
                    "prompt_policy": "none",
                    "schema_policy": "rdr-009",
                }
            },
            collection_info_by_name={
                "docs": _collection_info(vectors=SimpleNamespace(size=768, distance="Cosine"))
            },
            meili_chunks={"docs": 5},
        )

        list_corpora_command(details=False, output_json=True)

        payload = json.loads(capsys.readouterr().out)
        corpus = payload["data"]["corpora"][0]
        assert corpus["description"] is None
        assert corpus["model_summary"] == "arctic-m (fastembed)"
        assert corpus["models"] == [
            {
                "alias": "arctic-m",
                "name": "snowflake/snowflake-arctic-embed-m",
                "backend": "fastembed",
                "vector_name": "unknown/legacy",
                "dimensions": 768,
                "distance": "Cosine",
                "policy": {
                    "prompt_policy": "none",
                    "schema_policy": "rdr-009",
                },
            }
        ]

    def test_json_includes_named_vector_multi_model_details(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import list_corpora_command

        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={
                "code": {
                    "collection_type": "code",
                    "model": "jina-code,codesage-large",
                }
            },
            collection_info_by_name={
                "code": _collection_info(
                    vectors={
                        "codesage-large": SimpleNamespace(size=1024, distance="Cosine"),
                        "jina-code": SimpleNamespace(size=768, distance="Cosine"),
                    }
                )
            },
            meili_chunks={"code": 5},
        )

        list_corpora_command(details=False, output_json=True)

        corpus = json.loads(capsys.readouterr().out)["data"]["corpora"][0]
        assert corpus["model_summary"] == (
            "jina-code (fastembed), codesage-large (sentence-transformers)"
        )
        assert [model["vector_name"] for model in corpus["models"]] == [
            "jina-code",
            "codesage-large",
        ]
        assert [model["backend"] for model in corpus["models"]] == [
            "fastembed",
            "sentence-transformers",
        ]

    def test_json_marks_legacy_corpus_without_metadata_explicitly(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import UNKNOWN_LEGACY, list_corpora_command

        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={"legacy": {}},
            collection_info_by_name={"legacy": _collection_info(points_count=1, vectors=None)},
        )

        list_corpora_command(details=False, output_json=True)

        corpus = json.loads(capsys.readouterr().out)["data"]["corpora"][0]
        assert corpus["model"] is None
        assert corpus["model_summary"] == UNKNOWN_LEGACY
        assert corpus["models"][0]["alias"] == UNKNOWN_LEGACY
        assert corpus["models"][0]["backend"] == UNKNOWN_LEGACY

    def test_json_uses_named_vector_when_model_metadata_is_missing(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import list_corpora_command

        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={"legacy-code": {}},
            collection_info_by_name={
                "legacy-code": _collection_info(
                    vectors={
                        "jina-code": SimpleNamespace(size=768, distance="Cosine"),
                    }
                )
            },
        )

        list_corpora_command(details=False, output_json=True)

        corpus = json.loads(capsys.readouterr().out)["data"]["corpora"][0]
        assert corpus["model_summary"] == "jina-code (fastembed)"
        assert corpus["models"][0]["alias"] == "jina-code"
        assert corpus["models"][0]["vector_name"] == "jina-code"

    def test_table_view_keeps_default_columns_selection_oriented(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import list_corpora_command

        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={"docs": {"collection_type": "pdf", "model": "arctic-m"}},
            collection_info_by_name={"docs": _collection_info()},
        )

        list_corpora_command(details=False, output_json=False)

        output = capsys.readouterr().out
        assert "Name" in output
        assert "Type" in output
        assert "Status" in output
        assert "Items" in output
        assert "Description" in output
        assert "Model" not in output
        assert "Last Sync" not in output
        assert "Chunks" not in output

    def test_table_details_shows_operational_columns(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import list_corpora_command

        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={
                "docs": {
                    "collection_type": "pdf",
                    "model": "arctic-m",
                    "last_sync": "2026-05-28T22:03:04+00:00",
                }
            },
            collection_info_by_name={"docs": _collection_info()},
        )

        list_corpora_command(details=True, output_json=False)

        output = capsys.readouterr().out
        assert "Model" in output
        assert "Last Sync" in output
        assert "Items" in output
        assert "Chunks" in output
        assert "arctic-m" in output

    def test_table_last_sync_timestamp_is_compact(self):
        from arcaneum.cli.corpus import _format_last_sync_for_table

        assert (
            _format_last_sync_for_table("2026-05-28T22:03:04.123456+00:00", "synced")
            == "2026-05-28 22:03:04Z"
        )

    def test_json_default_uses_cached_item_counts_without_scanning(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import UNKNOWN_LEGACY, list_corpora_command

        scroll_calls = {}
        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={
                "code": {
                    "collection_type": "code",
                    "model": "jina-code",
                    "last_sync": "2026-05-28T22:01:02+00:00",
                    "item_count": 2,
                    "file_count": 3,
                    "count_source": "sync",
                },
                "docs": {
                    "collection_type": "pdf",
                    "model": "arctic-m",
                    "last_sync": "2026-05-28T22:03:04+00:00",
                    "item_count": 2,
                    "count_source": "sync",
                },
                "legacy": {},
                "markdown": {
                    "collection_type": "markdown",
                    "model": "arctic-m",
                    "item_count": 2,
                    "count_source": "sync",
                },
            },
            collection_info_by_name={
                "code": _collection_info(points_count=4),
                "docs": _collection_info(points_count=4),
                "legacy": _collection_info(points_count=1, vectors=None),
                "markdown": _collection_info(points_count=3),
            },
            qdrant_payloads_by_name={
                "code": [
                    {"file_path": "/repo/a.py", "file_paths": ["/repo/a.py", "/repo/c.py"]},
                    {"file_path": "/repo/a.py"},
                    {"file_path": "/repo/b.py"},
                ],
                "docs": [
                    {"file_path": "/docs/guide.pdf"},
                    {"file_path": "/docs/guide.pdf"},
                    {"file_path": "/docs/spec.pdf"},
                ],
                "markdown": [
                    {"file_path": "/notes/a.md"},
                    {"file_path": "/notes/b.md"},
                ],
            },
            qdrant_scroll_calls=scroll_calls,
        )

        list_corpora_command(details=False, output_json=True)

        corpora = {
            item["name"]: item for item in json.loads(capsys.readouterr().out)["data"]["corpora"]
        }
        assert corpora["code"]["last_sync"] == "2026-05-28T22:01:02+00:00"
        assert corpora["code"]["item_count"] == 2
        assert corpora["code"]["item_unit"] == "repositories"
        assert corpora["code"]["file_count"] == 3
        assert corpora["code"]["file_unit"] == "source files"
        assert corpora["code"]["item_count_status"] == "sync"
        assert corpora["docs"]["item_count"] == 2
        assert corpora["docs"]["item_unit"] == "documents"
        assert corpora["markdown"]["last_sync"] is None
        assert corpora["markdown"]["last_sync_status"] == "unknown"
        assert corpora["markdown"]["item_count"] == 2
        assert corpora["markdown"]["item_unit"] == "files"
        assert corpora["legacy"]["last_sync_status"] == "unknown"
        assert corpora["legacy"]["item_count"] is None
        assert corpora["legacy"]["item_unit"] == UNKNOWN_LEGACY
        assert scroll_calls == {}

    def test_json_default_counts_pdf_corpus_without_cached_metadata(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import list_corpora_command

        facet_calls = []
        metadata_updates = []
        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={
                "LLM": {
                    "collection_type": "pdf",
                    "model": "arctic-m",
                }
            },
            collection_info_by_name={"LLM": _collection_info(points_count=8)},
            qdrant_facets_by_name={
                "LLM": {
                    "file_path": [("/llm/a.pdf", 4), ("/llm/b.pdf", 3)],
                },
            },
            qdrant_facet_calls=facet_calls,
            qdrant_metadata_updates=metadata_updates,
        )

        list_corpora_command(details=False, output_json=True)

        corpus = json.loads(capsys.readouterr().out)["data"]["corpora"][0]
        assert corpus["type"] == "pdf"
        assert corpus["item_count"] == 2
        assert corpus["item_unit"] == "documents"
        assert corpus["item_count_status"] == "facet"
        assert facet_calls == [("LLM", "file_path")]
        # Listing counts on demand but persists nothing (RDR-026 Q10).
        assert metadata_updates == []

    def test_json_marks_chunk_mismatches(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import list_corpora_command

        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={
                "docs": {
                    "collection_type": "pdf",
                    "model": "arctic-m",
                }
            },
            collection_info_by_name={
                "docs": _collection_info(points_count=6),
            },
            meili_chunks={"docs": 4},
        )

        list_corpora_command(details=False, output_json=True)

        corpus = json.loads(capsys.readouterr().out)["data"]["corpora"][0]
        assert corpus["status"] == "chunk_mismatch"
        assert corpus["qdrant_chunks"] == 5
        assert corpus["meili_chunks"] == 4

    def test_chunk_summary_collapses_equal_counts(self):
        from arcaneum.cli.corpus import _format_chunk_summary

        assert (
            _format_chunk_summary(
                {
                    "qdrant_chunks": 5,
                    "meili_chunks": 5,
                }
            )
            == "5"
        )
        assert (
            _format_chunk_summary(
                {
                    "qdrant_chunks": 5,
                    "meili_chunks": 4,
                }
            )
            == "Q: 5 / M: 4"
        )

    def test_json_details_includes_last_sync_and_type_specific_item_counts(
        self, monkeypatch, capsys
    ):
        from arcaneum.cli.corpus import UNKNOWN_LEGACY, list_corpora_command

        facet_calls = []
        metadata_updates = []
        scroll_calls = {}
        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={
                "code": {
                    "collection_type": "code",
                    "model": "jina-code",
                    "last_sync": "2026-05-28T22:01:02+00:00",
                    "item_count": 2,
                    "file_count": 3,
                },
                "docs": {
                    "collection_type": "pdf",
                    "model": "arctic-m",
                    "last_sync": "2026-05-28T22:03:04+00:00",
                    "item_count": 2,
                },
                "legacy": {},
                "markdown": {
                    "collection_type": "markdown",
                    "model": "arctic-m",
                    "item_count": 2,
                },
            },
            collection_info_by_name={
                "code": _collection_info(points_count=4),
                "docs": _collection_info(points_count=4),
                "legacy": _collection_info(points_count=1, vectors=None),
                "markdown": _collection_info(points_count=3),
            },
            qdrant_scroll_calls=scroll_calls,
            qdrant_facet_calls=facet_calls,
            qdrant_metadata_updates=metadata_updates,
        )

        list_corpora_command(details=True, output_json=True)

        corpora = {
            item["name"]: item for item in json.loads(capsys.readouterr().out)["data"]["corpora"]
        }
        assert corpora["code"]["last_sync"] == "2026-05-28T22:01:02+00:00"
        assert corpora["code"]["item_count"] == 2
        assert corpora["code"]["item_unit"] == "repositories"
        assert corpora["code"]["file_count"] == 3
        assert corpora["code"]["file_unit"] == "source files"
        assert corpora["code"]["item_count_status"] == "metadata"
        assert corpora["docs"]["item_count"] == 2
        assert corpora["docs"]["item_unit"] == "documents"
        assert corpora["markdown"]["last_sync"] is None
        assert corpora["markdown"]["last_sync_status"] == "unknown"
        assert corpora["markdown"]["item_count"] == 2
        assert corpora["markdown"]["item_unit"] == "files"
        assert corpora["legacy"]["last_sync_status"] == "unknown"
        assert corpora["legacy"]["item_count"] is None
        assert corpora["legacy"]["item_unit"] == UNKNOWN_LEGACY
        assert scroll_calls == {}
        assert facet_calls == []
        assert metadata_updates == []

    def test_json_details_uses_bounded_qdrant_facets_for_legacy_counts(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import list_corpora_command

        scroll_calls = {}
        facet_calls = []
        metadata_updates = []
        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={
                "code": {"collection_type": "code", "model": "jina-code"},
                "docs": {"collection_type": "pdf", "model": "arctic-m"},
            },
            collection_info_by_name={
                "code": _collection_info(points_count=4),
                "docs": _collection_info(points_count=4),
            },
            qdrant_facets_by_name={
                "code": {
                    "git_project_identifier": [("repo-a#main", 2), ("repo-b#main", 1)],
                    "file_path": [("/repo/a.py", 2), ("/repo/b.py", 1), ("/repo/c.py", 1)],
                },
                "docs": {
                    "file_path": [("/docs/guide.pdf", 2), ("/docs/spec.pdf", 1)],
                },
            },
            qdrant_scroll_calls=scroll_calls,
            qdrant_facet_calls=facet_calls,
            qdrant_metadata_updates=metadata_updates,
        )

        list_corpora_command(details=True, output_json=True)

        corpora = {
            item["name"]: item for item in json.loads(capsys.readouterr().out)["data"]["corpora"]
        }
        assert corpora["code"]["item_count"] == 2
        assert corpora["code"]["file_count"] == 3
        assert corpora["code"]["item_count_status"] == "facet"
        assert corpora["docs"]["item_count"] == 2
        assert corpora["docs"]["item_count_status"] == "facet"
        assert scroll_calls == {}
        assert facet_calls == [
            ("code", "git_project_identifier"),
            ("code", "file_path"),
            ("docs", "file_path"),
        ]
        assert metadata_updates == []

    def test_json_details_counts_pdf_corpus_named_llm_with_facets(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import list_corpora_command

        facet_calls = []
        metadata_updates = []
        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={
                "LLM": {"collection_type": "pdf", "model": "arctic-m"},
            },
            collection_info_by_name={"LLM": _collection_info(points_count=4)},
            qdrant_facets_by_name={
                "LLM": {
                    "file_path": [("/llm/a.pdf", 2), ("/llm/b.pdf", 1)],
                },
            },
            qdrant_facet_calls=facet_calls,
            qdrant_metadata_updates=metadata_updates,
        )

        list_corpora_command(details=True, output_json=True)

        corpus = json.loads(capsys.readouterr().out)["data"]["corpora"][0]
        assert corpus["type"] == "pdf"
        assert corpus["item_count"] == 2
        assert corpus["item_unit"] == "documents"
        assert corpus["item_count_status"] == "facet"
        assert facet_calls == [("LLM", "file_path")]
        assert metadata_updates == []

    def test_json_details_lazily_scrolls_capped_facets_without_persisting(
        self, monkeypatch, capsys
    ):
        from arcaneum.cli.corpus import list_corpora_command

        scroll_calls = {}
        metadata_updates = []
        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={
                "docs": {"collection_type": "pdf", "model": "arctic-m"},
            },
            collection_info_by_name={"docs": _collection_info(points_count=11_000)},
            qdrant_facets_by_name={
                "docs": {
                    "file_path": [(f"/docs/{i}.pdf", 1) for i in range(10_000)],
                },
            },
            qdrant_payloads_by_name={
                "docs": [
                    {"file_path": "/docs/guide.pdf"},
                    {"file_path": "/docs/guide.pdf"},
                    {"file_path": "/docs/spec.pdf"},
                ],
            },
            qdrant_scroll_calls=scroll_calls,
            qdrant_metadata_updates=metadata_updates,
        )

        list_corpora_command(details=True, output_json=True)

        corpus = json.loads(capsys.readouterr().out)["data"]["corpora"][0]
        assert corpus["item_count"] == 2
        assert corpus["item_count_status"] == "scroll"
        assert scroll_calls == {"docs": 1}
        assert metadata_updates == []

    def test_json_details_scroll_count_paginates_and_deduplicates(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import list_corpora_command

        scroll_calls = {}
        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={
                "docs": {"collection_type": "pdf", "model": "arctic-m"},
            },
            collection_info_by_name={"docs": _collection_info(points_count=11_000)},
            qdrant_facets_by_name={
                "docs": {
                    "file_path": [(f"/docs/{i}.pdf", 1) for i in range(10_000)],
                },
            },
            qdrant_scroll_pages_by_name={
                "docs": [
                    ([{"file_path": "/docs/a.pdf"}, {"file_path": "/docs/b.pdf"}], "next"),
                    ([{"file_path": "/docs/b.pdf"}, {"file_path": "/docs/c.pdf"}], None),
                ],
            },
            qdrant_scroll_calls=scroll_calls,
        )

        list_corpora_command(details=True, output_json=True)

        corpus = json.loads(capsys.readouterr().out)["data"]["corpora"][0]
        assert corpus["item_count"] == 3
        assert corpus["item_count_status"] == "scroll"
        assert scroll_calls == {"docs": 2}

    def test_cached_qdrant_count_ignores_stale_source_without_counts(self):
        from arcaneum.retrieval.corpora import _cached_qdrant_list_item_count

        counts = _cached_qdrant_list_item_count("pdf", {"count_source": "sync"})

        assert counts["item_count"] is None
        assert counts["item_count_status"] == "not_requested"

    def test_qdrant_item_count_uses_repositories_for_code(self):
        from arcaneum.cli.corpus import _get_qdrant_item_count

        class Qdrant:
            def scroll(self, **_kwargs):
                return [
                    SimpleNamespace(
                        payload={
                            "git_project_identifier": "repo-a#main",
                        }
                    ),
                    SimpleNamespace(
                        payload={
                            "git_project_identifier": "repo-a#main",
                        }
                    ),
                    SimpleNamespace(
                        payload={
                            "git_project_identifier": "repo-b#main",
                        }
                    ),
                ], None

        assert _get_qdrant_item_count(Qdrant(), "code", "code") == 2

    def test_qdrant_item_count_includes_deduplicated_file_paths_for_docs(self):
        from arcaneum.cli.corpus import _get_qdrant_item_count

        class Qdrant:
            def scroll(self, **_kwargs):
                return [
                    SimpleNamespace(
                        payload={
                            "file_path": "/docs/renamed-a.md",
                            "file_paths": ["/docs/a.md", "/docs/b.md"],
                        }
                    ),
                    SimpleNamespace(payload={"file_path": "/docs/c.md"}),
                ], None

        assert _get_qdrant_item_count(Qdrant(), "docs", "markdown") == 3

    def test_qdrant_list_item_count_uses_repositories_for_code(self):
        from arcaneum.retrieval.corpora import _get_qdrant_list_item_count

        class Qdrant:
            def facet(self, collection_name, key, **_kwargs):
                counts = {
                    "git_project_identifier": [("repo-a#main", 2), ("repo-b#main", 1)],
                    "file_path": [
                        ("/repo-a/a.py", 1),
                        ("/repo-a/b.py", 1),
                        ("/repo-a/c.py", 1),
                        ("/repo-b/d.py", 1),
                    ],
                }
                return SimpleNamespace(
                    hits=[SimpleNamespace(value=value, count=count) for value, count in counts[key]]
                )

        assert _get_qdrant_list_item_count(Qdrant(), "code", "code") == {
            "item_count": 2,
            "item_unit": "repositories",
            "file_count": 4,
            "file_unit": "source files",
            "item_count_status": "facet",
        }


class TestCorpusDescriptions:
    """Corpus description metadata is create/update/list/info visible."""

    def test_list_json_includes_description(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import list_corpora_command

        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={
                "docs": {
                    "collection_type": "markdown",
                    "model": "arctic-m",
                    "description": "Design notes and decision records",
                }
            },
            collection_info_by_name={"docs": _collection_info()},
        )

        list_corpora_command(details=False, output_json=True)

        corpus = json.loads(capsys.readouterr().out)["data"]["corpora"][0]
        assert corpus["description"] == "Design notes and decision records"

    def test_list_table_includes_description(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import list_corpora_command

        _mock_corpus_list_clients(
            monkeypatch,
            metadata_by_name={
                "docs": {
                    "collection_type": "markdown",
                    "model": "arctic-m",
                    "description": "Design docs",
                    "item_count": 2,
                    "count_source": "sync",
                }
            },
            collection_info_by_name={"docs": _collection_info()},
        )

        list_corpora_command(details=False, output_json=False)

        output = capsys.readouterr().out
        assert "Design docs" in output
        assert "2 files" in output

    def test_update_description_outputs_new_metadata(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import update_corpus_command

        _mock_corpus_update_clients(
            monkeypatch,
            {"description": "Updated project notes"},
        )

        update_corpus_command(
            "docs",
            description="Updated project notes",
            clear_description=False,
            output_json=True,
        )

        payload = json.loads(capsys.readouterr().out)
        assert payload["data"] == {
            "corpus": "docs",
            "description": "Updated project notes",
        }

    def test_update_allows_empty_description(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import update_corpus_command

        _mock_corpus_update_clients(monkeypatch, {"description": ""})

        update_corpus_command(
            "docs",
            description="",
            clear_description=False,
            output_json=True,
        )

        payload = json.loads(capsys.readouterr().out)
        assert payload["data"]["description"] == ""

    def test_clear_description_removes_metadata_value(self, monkeypatch, capsys):
        from arcaneum.cli.corpus import update_corpus_command

        _mock_corpus_update_clients(monkeypatch, {})

        update_corpus_command(
            "docs",
            description=None,
            clear_description=True,
            output_json=True,
        )

        payload = json.loads(capsys.readouterr().out)
        assert payload["data"]["description"] is None

    def test_metadata_update_preserves_existing_fields(self, monkeypatch):
        from arcaneum.indexing import collection_metadata
        from arcaneum.indexing.collection_metadata import update_collection_metadata

        class Qdrant:
            def __init__(self):
                self.points = None

            def get_collection(self, name):
                return _collection_info()

            def upsert(self, collection_name, points):
                self.points = points

        qdrant = Qdrant()
        monkeypatch.setattr(
            collection_metadata,
            "get_collection_metadata",
            lambda _client, _name: {
                "collection_type": "markdown",
                "model": "arctic-m",
                "created_at": "2026-05-26T00:00:00",
            },
        )

        updated = update_collection_metadata(
            qdrant,
            "docs",
            description="Project notes",
        )

        assert updated["collection_type"] == "markdown"
        assert updated["model"] == "arctic-m"
        assert updated["created_at"] == "2026-05-26T00:00:00"
        assert updated["description"] == "Project notes"
        assert "schema_version" not in updated
        assert "app_version" not in updated
        assert qdrant.points[0].payload["is_metadata"] is True
        assert qdrant.points[0].payload["description"] == "Project notes"
