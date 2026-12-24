"""Regression tests for PDF chunk boundary selection."""

import json

import pytest

from arcaneum.indexing.pdf.chunker import PDFChunker


def _chunker(
    *, chunk_size: int, overlap_percent: float = 0.15, min_chunk_chars: int = 0
) -> PDFChunker:
    return PDFChunker(
        {
            "chunk_size": chunk_size,
            "char_to_token_ratio": 1,
            "min_chunk_chars": min_chunk_chars,
        },
        overlap_percent=overlap_percent,
        late_chunking_enabled=False,
    )


def test_chunk_edges_preserve_whole_words_with_overlap():
    text = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima"

    chunks = _chunker(chunk_size=20, overlap_percent=0.25).chunk(text, {})

    assert len(chunks) > 2
    for chunk in chunks:
        start = chunk.metadata["chunk_start_char"]
        end = chunk.metadata["chunk_end_char"]
        assert chunk.text == text[start:end]
        assert start == 0 or text[start - 1].isspace()
        assert end == len(text) or text[end].isspace()

    assert all(
        current.metadata["chunk_start_char"] < previous.metadata["chunk_end_char"]
        for previous, current in zip(chunks, chunks[1:])
    )


def test_end_boundary_prefers_paragraph_over_later_sentence():
    text = "alpha bravo charlie xx\n\nY. Echo foxtrot golf hotel india"
    paragraph_end = text.index("\n\n")

    chunks = _chunker(chunk_size=28, overlap_percent=0).chunk(text, {})

    assert chunks[0].text == text[:paragraph_end]
    assert chunks[0].metadata["chunk_end_char"] == paragraph_end


def test_end_boundary_falls_back_to_sentence_before_whitespace():
    text = "alpha bravo charlie. Delta echo foxtrot golf hotel"
    sentence_end = text.index(".") + 1

    chunks = _chunker(chunk_size=23, overlap_percent=0).chunk(text, {})

    assert chunks[0].text == text[:sentence_end]
    assert chunks[0].metadata["chunk_end_char"] == sentence_end


def test_unbroken_token_hard_cuts_and_makes_progress():
    text = "x" * 55

    chunks = _chunker(chunk_size=20, overlap_percent=0.25).chunk(text, {})

    assert [len(chunk.text) for chunk in chunks] == [20, 20, 20, 10]
    assert [chunk.metadata["chunk_start_char"] for chunk in chunks] == [0, 15, 30, 45]
    assert chunks[-1].metadata["chunk_end_char"] == len(text)


@pytest.mark.parametrize("overlap_percent", [-0.1, 1])
def test_out_of_range_overlap_is_rejected(overlap_percent):
    with pytest.raises(ValueError, match="overlap_percent"):
        _chunker(chunk_size=20, overlap_percent=overlap_percent)


def test_negative_fragment_floor_is_rejected():
    with pytest.raises(ValueError, match="min_chunk_chars"):
        _chunker(chunk_size=20, min_chunk_chars=-1)


def test_trimmed_span_drives_page_provenance_at_page_boundary():
    page_one = "alpha bravo charlie"
    separator = "\n\n"
    page_two = "delta echo foxtrot golf"
    text = page_one + separator + page_two
    page_two_start = len(page_one) + len(separator)
    metadata = {
        "page_boundaries": [
            {"page_number": 1, "start_char": 0, "page_text_length": len(page_one)},
            {
                "page_number": 2,
                "start_char": page_two_start,
                "page_text_length": len(page_two),
            },
        ]
    }

    chunks = _chunker(chunk_size=23, overlap_percent=0).chunk(text, metadata)

    assert chunks[1].text.startswith("delta")
    assert chunks[1].metadata["chunk_start_char"] == page_two_start
    assert chunks[1].metadata["page_number"] == 2
    assert (
        chunks[1].text
        == text[chunks[1].metadata["chunk_start_char"] : chunks[1].metadata["chunk_end_char"]]
    )


def test_reference_fragments_merge_and_recompute_final_chunk_metadata():
    text = "References\n\n" + " ".join(
        f"{chr(65 + index % 26)}. B. Author. Distributed Systems Study {index}. "
        f"Conf., 20{index:02d}."
        for index in range(24)
    )
    page_two_start = len(text) // 2
    metadata = {
        "page_boundaries": [
            {
                "page_number": 1,
                "start_char": 0,
                "page_text_length": page_two_start,
            },
            {
                "page_number": 2,
                "start_char": page_two_start,
                "page_text_length": len(text) - page_two_start,
            },
        ]
    }

    chunks = _chunker(chunk_size=220, overlap_percent=0, min_chunk_chars=200).chunk(text, metadata)

    assert len(chunks) > 1
    assert all(len(chunk.text) >= 200 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        start = chunk.metadata["chunk_start_char"]
        end = chunk.metadata["chunk_end_char"]
        assert chunk.text == text[start:end]
        assert chunk.token_count == len(chunk.text)
        assert chunk.metadata["chunk_index"] == chunk.chunk_index
        assert chunk.metadata["chunk_count"] == len(chunks)
        assert chunk.metadata["page_number"] == (1 if start < page_two_start else 2)


def test_document_shorter_than_fragment_floor_is_the_only_exception():
    text = " ".join(
        [
            "A. B. Author. Distributed Systems Study.",
            "C. D. Author. Reliable Storage Study.",
            "E. F. Author. Network Protocol Study.",
        ]
    )

    chunks = _chunker(chunk_size=50, overlap_percent=0, min_chunk_chars=200).chunk(text, {})

    assert len(chunks) == 1
    assert chunks[0].text == text
    assert len(chunks[0].text) < 200


def test_single_replacements_become_spaces_without_losing_source_offsets():
    text = "alpha\ufffdbeta gamma\ufffddelta"

    chunks = _chunker(chunk_size=100, overlap_percent=0).chunk(text, {})

    assert [chunk.text for chunk in chunks] == ["alpha beta gamma delta"]
    assert chunks[0].metadata["chunk_start_char"] == 0
    assert chunks[0].metadata["chunk_end_char"] == len(text)
    assert chunks[0].metadata["chunk_text_normalized"] is True
    assert chunks[0].metadata["normalized_replacement_character_count"] == 2
    assert (
        chunks[0].metadata["chunk_source_offset_semantics"] == "original_extracted_text_half_open"
    )
    assert chunks.replacement_omissions == {
        "source_character_count": len(text),
        "retained_character_count": len(text) - 2,
        "character_count": 2,
        "replacement_ratio": 2 / len(text),
        "degraded": True,
        "singleton_count": 2,
        "multi_character_run_count": 0,
        "multi_character_run_character_count": 0,
        "hard_boundary_count": 0,
        "hard_boundary_character_count": 0,
        "normalized_run_count": 0,
        "normalized_run_character_count": 0,
    }


def test_replacement_runs_are_omitted_hard_boundaries():
    left = ("alpha bravo " * 6).strip()
    right = ("delta echo " * 6).strip()
    text = left + "\ufffd\ufffd\ufffd" + right
    boundary_start = text.index("\ufffd")

    chunks = _chunker(chunk_size=200, overlap_percent=0, min_chunk_chars=50).chunk(text, {})

    assert [chunk.text for chunk in chunks] == [left, right]
    assert chunks[0].metadata["chunk_end_char"] == boundary_start
    assert chunks[1].metadata["chunk_start_char"] == boundary_start + 3
    assert chunks.replacement_omissions == {
        "source_character_count": len(text),
        "retained_character_count": len(text) - 3,
        "character_count": 3,
        "replacement_ratio": 3 / len(text),
        "degraded": False,
        "singleton_count": 0,
        "multi_character_run_count": 1,
        "multi_character_run_character_count": 3,
        "hard_boundary_count": 1,
        "hard_boundary_character_count": 3,
        "normalized_run_count": 0,
        "normalized_run_character_count": 0,
    }


def test_overlap_never_crosses_a_replacement_boundary():
    left = " ".join(f"left{index}" for index in range(20))
    right = " ".join(f"right{index}" for index in range(20))
    text = left + "\ufffd\ufffd" + right
    boundary_start = len(left)
    boundary_end = boundary_start + 2

    chunks = _chunker(chunk_size=35, overlap_percent=0.25).chunk(text, {})

    assert len(chunks) > 4
    assert all(
        chunk.metadata["chunk_end_char"] <= boundary_start
        or chunk.metadata["chunk_start_char"] >= boundary_end
        for chunk in chunks
    )
    assert all("\ufffd" not in chunk.text for chunk in chunks)


def test_many_single_replacements_do_not_create_many_regions():
    text = "\ufffd".join(f"word{index}" for index in range(50))

    chunks = _chunker(chunk_size=len(text), overlap_percent=0).chunk(text, {})

    assert len(chunks) == 1
    assert "\ufffd" not in chunks[0].text
    assert chunks.replacement_omissions["singleton_count"] == 49
    assert chunks.replacement_omissions["hard_boundary_count"] == 0


def test_only_replacement_runs_produce_no_indexable_chunks_with_audit_details():
    text = "\ufffd" * 12

    chunks = _chunker(chunk_size=100, overlap_percent=0).chunk(text, {})

    assert chunks == []
    assert chunks.replacement_omissions["character_count"] == 12
    assert chunks.replacement_omissions["hard_boundary_character_count"] == 0
    assert chunks.replacement_omissions["normalized_run_character_count"] == 12


def test_zero_indexable_text_is_degraded_even_below_replacement_ratio_threshold():
    text = (" " * 100) + "\ufffd" + (" " * 100)

    chunks = _chunker(chunk_size=1000, overlap_percent=0).chunk(text, {})

    assert chunks == []
    assert chunks.replacement_omissions["replacement_ratio"] < 0.05
    assert chunks.replacement_omissions["degraded"] is True


def test_repeated_short_regions_do_not_amplify_chunks_or_manifest_size():
    # "x", not "a": a chunk of only stop words has no token and is dropped.
    text = ("x\ufffd\ufffd") * 10_000

    chunks = _chunker(chunk_size=1000, overlap_percent=0).chunk(text, {})

    assert 20 <= len(chunks) <= 40
    assert all("\ufffd" not in chunk.text for chunk in chunks)
    assert chunks.replacement_omissions["multi_character_run_count"] == 10_000
    assert chunks.replacement_omissions["source_character_count"] == len(text)
    assert chunks.replacement_omissions["retained_character_count"] == 10_000
    assert chunks.replacement_omissions["replacement_ratio"] == 2 / 3
    assert chunks.replacement_omissions["degraded"] is True
    assert chunks.replacement_omissions["hard_boundary_count"] == 0
    assert chunks.replacement_omissions["normalized_run_count"] == 10_000
    assert "boundaries" not in chunks.replacement_omissions
    assert len(json.dumps(chunks.replacement_omissions)) < 512


def test_whitespace_heavy_regions_do_not_become_hard_boundaries():
    sparse_region = "a" + (" " * 100) + "b"
    text = "\ufffd\ufffd".join(sparse_region for _ in range(1000))

    chunks = _chunker(chunk_size=1000, overlap_percent=0).chunk(text, {})

    assert 50 <= len(chunks) <= 150
    assert chunks.replacement_omissions["multi_character_run_count"] == 999
    assert chunks.replacement_omissions["hard_boundary_count"] == 0
    assert chunks.replacement_omissions["normalized_run_count"] == 999


def test_page_attribution_uses_original_offset_after_hard_boundary():
    left = ("left page text " * 10).strip()
    right = ("right page text " * 10).strip()
    right_start = len(left) + 3
    metadata = {
        "page_boundaries": [
            {"page_number": 1, "start_char": 0, "page_text_length": len(left)},
            {
                "page_number": 2,
                "start_char": right_start,
                "page_text_length": len(right),
            },
        ]
    }

    chunks = _chunker(chunk_size=1000, overlap_percent=0).chunk(
        left + "\ufffd\ufffd\ufffd" + right, metadata
    )

    assert [chunk.metadata["page_number"] for chunk in chunks] == [1, 2]
    assert chunks[1].metadata["chunk_start_char"] == right_start


def test_late_chunking_path_preserves_replacement_boundaries():
    left = ("left context " * 15).strip()
    right = ("right context " * 15).strip()
    chunker = PDFChunker(
        {
            "chunk_size": 1000,
            "char_to_token_ratio": 1,
            "min_chunk_chars": 0,
            "late_chunking": True,
        },
        overlap_percent=0,
        late_chunking_enabled=True,
        min_doc_tokens=10,
        max_doc_tokens=1000,
    )

    chunks = chunker.chunk(left + "\ufffd\ufffd" + right, {})

    assert [chunk.text for chunk in chunks] == [left, right]
    assert all(chunk.metadata["late_chunking"] is True for chunk in chunks)
    assert chunks.replacement_omissions["hard_boundary_count"] == 1


def test_pdf_chunks_are_split_and_classified_at_academic_sections():
    introduction = "The body explains the experiment and its results. " * 4
    references = "[1] Example, A. A cited work. " * 5
    text = f"# Introduction\n{introduction}\nReferences\n{references}"

    chunks = _chunker(chunk_size=120, overlap_percent=0).chunk(text, {})

    assert {chunk.metadata["section_type"] for chunk in chunks} == {"body", "references"}
    reference_chunks = [chunk for chunk in chunks if chunk.metadata["section_type"] == "references"]
    assert reference_chunks
    assert all(chunk.metadata["section_title"] == "References" for chunk in reference_chunks)
    assert all("experiment" not in chunk.text for chunk in reference_chunks)


@pytest.mark.parametrize(
    ("heading", "expected"),
    [
        ("Acknowledgements", "acknowledgements"),
        ("Table of Contents", "contents"),
        ("Appendix A: Fixtures", "appendix"),
        ("2. Methods", "body"),
    ],
)
def test_pdf_section_classifier_recognizes_common_bare_and_numbered_headings(heading, expected):
    chunks = _chunker(chunk_size=500, overlap_percent=0).chunk(
        f"{heading}\nThis is enough section text to produce a stable chunk.", {}
    )

    assert chunks[0].metadata["section_type"] == expected
    assert chunks[0].metadata["section_title"] == heading


def test_pdf_without_recognized_headings_retains_unknown_section_recall():
    chunks = _chunker(chunk_size=500, overlap_percent=0).chunk(
        "Unstructured extracted prose without a reliable section heading.", {}
    )

    assert chunks[0].metadata["section_type"] == "unknown"
    assert chunks[0].metadata["section_title"] is None


def test_numbered_reference_entries_remain_in_reference_section():
    text = (
        "References\n"
        "1. Author, A. Reliable Systems. Conference, 2024.\n"
        "2. Author, B. Durable Storage. Journal, 2025.\n"
        "3. Author, C. Network Protocols. Workshop, 2026."
    )

    chunks = _chunker(chunk_size=55, overlap_percent=0).chunk(text, {})

    assert len(chunks) > 1
    assert all(chunk.metadata["section_type"] == "references" for chunk in chunks)
    assert all(chunk.metadata["section_title"] == "References" for chunk in chunks)


_BODY = "Detailed body evidence and analysis of the measured system. " * 8
_CITATIONS = "[1] Example, A. A cited work. Conference, 2024. " * 8


def _floor_chunks(text, *, chunk_size=1000):
    chunks = _chunker(chunk_size=chunk_size, overlap_percent=0, min_chunk_chars=200).chunk(text, {})
    for index, chunk in enumerate(chunks):
        start = chunk.metadata["chunk_start_char"]
        end = chunk.metadata["chunk_end_char"]
        assert chunk.text == text[start:end].replace("\ufffd", " ")
        assert chunk.chunk_index == chunk.metadata["chunk_index"] == index
        assert chunk.metadata["chunk_count"] == len(chunks)
    return chunks


def _sections(chunks):
    return [(c.metadata["section_type"], c.metadata["section_title"]) for c in chunks]


def test_leading_title_block_merges_forward_and_keeps_the_absorbing_label():
    text = f"A Paper Title\nA. Author\n\nIntroduction\n{_BODY}"

    chunks = _floor_chunks(text)

    assert _sections(chunks) == [("body", "Introduction")]
    assert chunks[0].text.startswith("A Paper Title")
    assert chunks[0].metadata["chunk_start_char"] == 0
    assert chunks[0].metadata["section_offset"] == text.index("Introduction")


def test_heading_only_section_merges_backward_into_the_same_type():
    text = f"Methods\n{_BODY}\nResults\nDiscussion\n{_BODY}"

    chunks = _floor_chunks(text)

    assert _sections(chunks) == [("body", "Methods"), ("body", "Discussion")]
    assert chunks[0].text.endswith("Results")


def test_short_section_prefers_the_same_type_forward_over_another_type_backward():
    text = f"Appendix A\n{_BODY}\nDiscussion\nBrief.\nConclusion\n{_BODY}"

    chunks = _floor_chunks(text)

    assert _sections(chunks) == [("appendix", "Appendix A"), ("body", "Conclusion")]
    assert chunks[1].text.startswith("Discussion")


def test_acknowledgements_before_references_merge_into_the_body():
    text = f"Conclusion\n{_BODY}\nAcknowledgements\nWe thank all.\nReferences\n{_CITATIONS}"

    chunks = _floor_chunks(text)

    assert _sections(chunks) == [("body", "Conclusion"), ("references", "References")]
    assert chunks[0].text.endswith("We thank all.")
    assert chunks[1].text.startswith("References")


def test_consecutive_short_sections_merge_until_none_is_below_the_floor():
    text = f"Title\n\nAbstract\nBrief.\nBackground\nBrief.\nMethods\n{_BODY}"

    chunks = _floor_chunks(text)

    assert _sections(chunks) == [("body", "Methods")]
    assert chunks[0].text == text.strip()


def test_short_references_section_is_never_merged():
    text = f"Conclusion\n{_BODY}\nReferences\n[1] One.\nAppendix A\n{_BODY}"

    chunks = _floor_chunks(text)

    assert [c.metadata["section_type"] for c in chunks] == ["body", "references", "appendix"]
    assert chunks[1].text == "References\n[1] One."


def test_short_span_with_only_references_neighbours_is_kept():
    text = f"References\n{_CITATIONS}\nAcknowledgements\nThanks.\nReferences\n{_CITATIONS}"

    chunks = _floor_chunks(text)

    assert [c.metadata["section_type"] for c in chunks] == [
        "references",
        "acknowledgements",
        "references",
    ]
    assert chunks[1].text == "Acknowledgements\nThanks."


def test_short_section_never_merges_across_a_replacement_boundary():
    left = f"Introduction\n{_BODY}".strip()
    text = f"{left}\ufffd\ufffd\ufffdtail words\nReferences\n{_CITATIONS}"

    chunks = _floor_chunks(text)

    assert chunks.replacement_omissions["hard_boundary_count"] == 1
    assert [c.text for c in chunks][:2] == [left, "tail words"]
    assert chunks[2].metadata["section_type"] == "references"


def test_many_short_sections_do_not_collapse_into_one_oversized_chunk():
    text = "\n".join(f"Appendix {index}\nA short note on item {index}." for index in range(200))

    chunks = _floor_chunks(text, chunk_size=500)

    assert len(chunks) > 5
    assert all(200 <= len(chunk.text) <= 500 + 2 * 200 for chunk in chunks)


def test_zero_fragment_floor_leaves_short_sections_apart():
    text = f"Title\n\nIntroduction\n{_BODY}"

    chunks = _chunker(chunk_size=1000, overlap_percent=0).chunk(text, {})

    assert _sections(chunks) == [("unknown", None), ("body", "Introduction")]


@pytest.mark.parametrize("filler", [". " * 150, "the and " * 40])
def test_chunks_without_a_searchable_token_are_dropped(filler):
    text = f"{filler}\nIntroduction\n{_BODY}"

    chunks = _floor_chunks(text)

    assert _sections(chunks) == [("body", "Introduction")]
    assert chunks[0].text.startswith("Introduction")


def test_document_without_a_searchable_token_yields_no_chunk():
    assert _floor_chunks("* * *\n" * 100) == []


_PROSE = "Players choose strategies and payoffs follow from the profile chosen. " * 60
_CITATION = "Nash, J. 1950. Equilibrium points in n-person games. PNAS 36: 48-49.\n"


def _reference_text(text, *, chunk_size=2500):
    """Return the source text labelled ``references``, and the chunks."""
    chunks = _floor_chunks(text, chunk_size=chunk_size)
    labelled = [c for c in chunks if c.metadata["section_type"] == "references"]
    return "\n".join(c.text for c in labelled), chunks


@pytest.mark.parametrize(
    "opening",
    ["Chapter {n}\nGames of Kind {n}\n\n", "Games of Kind {n}\n\n", "## Games of Kind {n}\n\n"],
    ids=["chapter-heading", "title-only", "markdown-title"],
)
def test_references_section_ends_where_the_next_chapter_starts(opening):
    text = "".join(
        f"{opening.format(n=n)}{_PROSE}\n\nReferences\n{_CITATION * 5}\n" for n in (1, 2, 3)
    )

    references, chunks = _reference_text(text)

    assert "Players choose" not in references
    assert "Games of Kind" not in references
    assert references.count("Nash, J. 1950.") == 15
    assert references.count("PNAS 36: 48-49.") == 15
    resumed = text.index(opening.format(n=2))
    assert ("body", None, resumed) in {
        (c.metadata["section_type"], c.metadata["section_title"], c.metadata["section_offset"])
        for c in chunks
    }


def test_references_section_ends_in_ocr_text_without_blank_lines_or_markdown():
    prose = (
        "Players choose strategies and payoffs follow\nfrom the profile that they have chosen.\n"
    )
    text = f"Static Games\n{prose * 40}References\n{_CITATION * 5}Repeated Games\n{prose * 40}"

    references, chunks = _reference_text(text)

    assert "Players choose" not in references
    assert "Repeated Games" not in references
    assert references.count("PNAS 36: 48-49.") == 5
    assert any(c.text.startswith("Repeated Games") for c in chunks)


@pytest.mark.parametrize(
    "last_entry",
    [
        "Zadeh, Lotfi. 1965. Fuzzy sets.",
        "Rabin, M. 1989. Predictions and solution concepts in noncooperative games. Ph.D. dis-\n"
        "sertation, Department of Economics, MIT.",
    ],
    ids=["one-mark", "wrapped"],
)
def test_last_reference_entry_stays_with_its_list(last_entry):
    text = f"References\n{_CITATION * 5}{last_entry}\nRepeated Games\n{_PROSE}"

    references, _ = _reference_text(text)

    assert references.endswith(last_entry)


def test_references_section_resuming_in_prose_that_cites_a_work_ends_there():
    prose = f"As Nash (1950) showed, equilibria exist. {_PROSE}"
    text = f"References\n{_CITATION * 5}\n{prose}"

    references, _ = _reference_text(text)

    assert "equilibria exist" not in references


@pytest.mark.parametrize(
    "entry",
    [
        _CITATION,
        "[12] Smith, John and Jones, Mary. On the durability of long running systems, 2024.\n\n",
        "Lamport, Leslie. Time, clocks and the ordering of events in a system. 21: 558–565.\n",
    ],
    ids=["author-year", "numbered", "page-range"],
)
def test_bibliography_spanning_several_chunks_stays_references_to_its_last_entry(entry):
    text = f"Conclusion\n{_BODY}\nReferences\n{entry * 60}"

    _, chunks = _reference_text(text, chunk_size=800)

    types = [c.metadata["section_type"] for c in chunks]
    assert types[0] == "body"
    assert len(types) > 4
    assert set(types[1:]) == {"references"}
    assert chunks[-1].metadata["chunk_end_char"] == len(text.rstrip())


@pytest.mark.parametrize(
    ("emphasised", "plain"),
    [
        ("###### **Abstract**", "###### Abstract"),
        ("**References**", "References"),
        ("**References:**", "References:"),
        ("**References**:", "References:"),
        ("###### **1 Introduction**", "###### 1 Introduction"),
        ("## 1. **Introduction**", "## 1. Introduction"),
        ("_References_", "References"),
        ("## _**References**_", "## References"),
        ("***References***", "References"),
        ("# **Appendix A: Proofs**", "# Appendix A: Proofs"),
    ],
)
def test_emphasised_heading_makes_the_same_section_marker_as_its_plain_form(emphasised, plain):
    expected = PDFChunker._section_markers(f"{plain}\nText.")

    assert len(expected) == 1
    assert PDFChunker._section_markers(f"{emphasised}\nText.") == expected


@pytest.mark.parametrize(
    "line",
    [
        "The **References** are good",
        "**References** are listed below",
        "**Appendix A** lists the proofs",
        "**References** and **Abstract**",
        "**References*",
        "**References",
        "_**References_**",
        "** References **",
        "****References****",
        "**Strategy**",
    ],
)
def test_line_that_is_not_one_emphasised_known_heading_makes_no_marker(line):
    assert PDFChunker._section_markers(f"{line}\nText.") == []


def test_emphasised_headings_bound_a_references_section():
    text = (
        f"###### **Abstract**\n{_BODY}\n\n## **References**\n{_CITATION * 5}\n"
        f"**Introduction**\n{_BODY}"
    )

    references, chunks = _reference_text(text)

    assert _sections(chunks) == [
        ("body", "Abstract"),
        ("references", "References"),
        ("body", "Introduction"),
    ]
    assert references == f"## **References**\n{_CITATION * 5}".rstrip()
    assert chunks[2].metadata["section_offset"] == text.index("**Introduction**")
