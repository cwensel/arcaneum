"""PDF chunking with semantic awareness and late chunking support (RDR-004)."""

import logging
import re
from bisect import bisect_left
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

_REFERENCE_HEADINGS = {"references", "bibliography", "works cited", "literature cited"}
_ACKNOWLEDGEMENT_HEADINGS = {
    "acknowledgement",
    "acknowledgements",
    "acknowledgment",
    "acknowledgments",
}
_CONTENTS_HEADINGS = {"contents", "table of contents"}
_BODY_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "methods",
    "methodology",
    "materials and methods",
    "results",
    "discussion",
    "conclusion",
    "conclusions",
}

# A heading wholly inside one Markdown emphasis run, such as "1. **Methods**:".
_EMPHASISED_HEADING = re.compile(
    r"(?P<number>\d+(?:\.\d+)*[.)]?\s+)?"
    r"(?P<opener>[*_]{1,3})(?P<inner>[^\s*_](?:[^*]*[^\s*])?)(?P<closer>[*_]{1,3})"
    r"(?P<colon>:?)"
)

# What a bibliography is dense in and body text isn't: years, page ranges,
# "[n]" entry numbers and author initials.
_CITATION_MARK = re.compile(
    r"\b(?:1[5-9]|20)\d\d[a-z]?\b"
    r"|\b\d{1,5}\s*[-\u2013\u2014]\s*\d{1,5}\b"
    r"|(?m:^[ \t]*(?:[-*][ \t]+)?\[\d+\])"
    r"|\b[A-Z]\.(?=[\s,)A-Z-])"
)
# A references section ends at the first line whose next _CITATION_WINDOW
# characters hold at most _MAX_BODY_CITATION_MARKS. With less than
# _MIN_JUDGED_CHARS left there is too little text to judge.
_CITATION_WINDOW = 800
_MAX_BODY_CITATION_MARKS = 1
_MIN_JUDGED_CHARS = 400
# Longest line still taken for a citation entry rather than a paragraph, and
# shortest line still taken for one wrapped at the page width.
_MAX_ENTRY_LINE_CHARS = 400
_MIN_WRAPPED_LINE_CHARS = 50

# A section's type, title and heading offset. The title is None where body text
# resumes after a bibliography, and the offset is then where it resumes.
Section = Tuple[str, Optional[str], Optional[int]]
# A chunk's source start and end offsets, and the section it is labelled with.
SectionSpan = Tuple[int, int, Section]


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""

    text: str
    chunk_index: int
    token_count: int
    metadata: Dict


class ChunkList(list):
    """Chunks plus file-level replacement-character omission details."""

    def __init__(
        self, chunks: Iterable[Chunk] = (), *, replacement_omissions: Optional[Dict] = None
    ):
        super().__init__(chunks)
        self.replacement_omissions = replacement_omissions or {
            "source_character_count": 0,
            "retained_character_count": 0,
            "character_count": 0,
            "replacement_ratio": 0.0,
            "degraded": False,
            "singleton_count": 0,
            "multi_character_run_count": 0,
            "multi_character_run_character_count": 0,
            "hard_boundary_count": 0,
            "hard_boundary_character_count": 0,
            "normalized_run_count": 0,
            "normalized_run_character_count": 0,
        }


class PDFChunker:
    """Chunk PDF text with semantic awareness and late chunking support."""

    def __init__(
        self,
        model_config: Dict,
        overlap_percent: float = 0.15,
        late_chunking_enabled: bool = True,
        min_doc_tokens: int = 2000,
        max_doc_tokens: int = 8000,
    ):
        """Initialize PDF chunker.

        Args:
            model_config: Model configuration with chunk_size, char_to_token_ratio, etc.
            overlap_percent: Overlap between chunks (default 0.15 = 15%)
            late_chunking_enabled: Enable late chunking for long documents
            min_doc_tokens: Minimum document length for late chunking
            max_doc_tokens: Maximum document length for late chunking
        """
        if not 0 <= overlap_percent < 1:
            raise ValueError("overlap_percent must be at least 0 and less than 1")

        self.model_config = model_config
        self.overlap_percent = overlap_percent
        self.late_chunking_enabled = late_chunking_enabled
        self.min_doc_tokens = min_doc_tokens
        self.max_doc_tokens = max_doc_tokens

        self.chunk_size = model_config["chunk_size"]
        self.chunk_overlap = int(self.chunk_size * overlap_percent)
        self.min_chunk_chars = model_config.get("min_chunk_chars", 200)
        if self.min_chunk_chars < 0:
            raise ValueError("min_chunk_chars must be at least 0")

    def chunk(self, text: str, metadata: Dict) -> ChunkList:
        """Chunk text using appropriate strategy.

        Strategies:
        1. Late chunking: For documents 2K-8K tokens (if supported by model)
        2. Traditional chunking: Token-aware splitting with overlap

        Args:
            text: Text to chunk
            metadata: Base metadata to attach to all chunks

        Returns:
            List of Chunk objects
        """
        # Estimate token count (rough approximation)
        char_to_token = self.model_config.get("char_to_token_ratio", 3.3)
        estimated_tokens = len(text) / char_to_token

        # Select chunking strategy
        if (
            self.late_chunking_enabled
            and self.model_config.get("late_chunking", False)
            and self.min_doc_tokens < estimated_tokens < self.max_doc_tokens
        ):
            logger.info(f"Using late chunking (doc tokens: {estimated_tokens:.0f})")
            return self._late_chunking(text, metadata)

        else:
            logger.info(f"Using traditional chunking (doc tokens: {estimated_tokens:.0f})")
            return self._traditional_chunking(text, metadata)

    def _late_chunking(self, text: str, metadata: Dict) -> ChunkList:
        """Implement late chunking strategy.

        Note: This is a simplified example. Production implementation would:
        1. Embed entire document first
        2. Apply mean pooling to chunk-sized windows of token embeddings
        3. Return contextual chunk embeddings

        For jina-v3, use API parameter: late_chunking=True
        For stella/modernbert, implement custom mean pooling after embedding.
        """
        # For now, return traditional chunks with metadata flag
        # Actual late chunking happens in embedding phase
        chunks = self._traditional_chunking(text, metadata)

        # Mark chunks for late chunking processing
        for chunk in chunks:
            chunk.metadata["late_chunking"] = True

        return chunks

    def _traditional_chunking(self, text: str, metadata: Dict) -> ChunkList:
        """Traditional token-aware chunking with overlap.

        U+FFFD characters are normalized to spaces so nearby valid text stays
        searchable. Runs of two or more become hard omitted boundaries only
        when both adjacent regions contain enough meaningful text; other runs
        remain length-preserving spaces to avoid tiny-chunk amplification.
        Source offsets remain coordinates in the original extracted text.

        Chunks whose text yields no full-text token are dropped.
        """
        from ...retrieval.qdrant_text import zero_token

        char_to_token = self.model_config.get("char_to_token_ratio", 3.3)
        chunk_chars = max(1, int(self.chunk_size * char_to_token))
        overlap_chars = max(0, int(self.chunk_overlap * char_to_token))
        boundary_window = max(1, (chunk_chars + 4) // 5)

        regions, replacement_omissions = self._replacement_regions(text)
        section_markers = self._section_markers(text)
        spans = []
        for source_start, normalized_region in regions:
            region_end = source_start + len(normalized_region)
            section_offsets = [
                offset - source_start
                for offset, _, _ in section_markers
                if source_start <= offset < region_end
            ]
            segment_starts = sorted({0, *section_offsets})
            segment_ends = [*segment_starts[1:], len(normalized_region)]
            sectioned_spans: List[SectionSpan] = []
            for segment_start, segment_end in zip(segment_starts, segment_ends):
                segment = normalized_region[segment_start:segment_end]
                region_spans = self._chunk_region_spans(
                    segment,
                    chunk_chars=chunk_chars,
                    overlap_chars=overlap_chars,
                    boundary_window=boundary_window,
                )
                region_spans = self._merge_fragment_spans(region_spans)
                for chunk_start, chunk_end in region_spans:
                    chunk_start += source_start + segment_start
                    chunk_end += source_start + segment_start
                    section = self._section_at_offset(section_markers, chunk_start)
                    sectioned_spans.append((chunk_start, chunk_end, section))
            # A fragment that is all its section holds may join a neighbouring
            # section, but never across a replacement run.
            spans.extend(
                self._merge_lone_section_spans(
                    sectioned_spans, max_chars=chunk_chars + self.min_chunk_chars
                )
            )

        spans = [
            span
            for span in spans
            if not zero_token(text[span[0] : span[1]].replace("\ufffd", " "), "pdf")
        ]
        chunk_count = len(spans)
        if replacement_omissions["character_count"] and chunk_count == 0:
            replacement_omissions["degraded"] = True
        chunks = []
        for chunk_index, (chunk_start, chunk_end, section) in enumerate(spans):
            source_text = text[chunk_start:chunk_end]
            chunk_text = source_text.replace("\ufffd", " ")
            chunk_metadata = {
                **metadata,
                "chunk_index": chunk_index,
                "chunk_count": chunk_count,
                "chunk_start_char": chunk_start,
                "chunk_end_char": chunk_end,
                "late_chunking": False,
            }
            normalized_count = source_text.count("\ufffd")
            if normalized_count:
                chunk_metadata.update(
                    {
                        "chunk_text_normalized": True,
                        "normalized_replacement_character_count": normalized_count,
                        "chunk_source_offset_semantics": "original_extracted_text_half_open",
                    }
                )
            page_number = self._calculate_page_number(chunk_start, metadata.get("page_boundaries"))
            if page_number is not None:
                chunk_metadata["page_number"] = page_number
            section_type, section_title, section_offset = section
            chunk_metadata["section_type"] = section_type
            chunk_metadata["section_title"] = section_title
            chunk_metadata["section_offset"] = section_offset

            chunks.append(
                Chunk(
                    text=chunk_text,
                    chunk_index=chunk_index,
                    token_count=int(len(chunk_text) / char_to_token),
                    metadata=chunk_metadata,
                )
            )

        logger.info(f"Created {chunk_count} chunks")
        return ChunkList(chunks, replacement_omissions=replacement_omissions)

    @staticmethod
    def _section_type(title: str) -> str:
        normalized = re.sub(r"\s+", " ", title.strip().rstrip(":")).casefold()
        normalized = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", normalized)
        if normalized in _REFERENCE_HEADINGS:
            return "references"
        if normalized in _ACKNOWLEDGEMENT_HEADINGS:
            return "acknowledgements"
        if normalized in _CONTENTS_HEADINGS:
            return "contents"
        if normalized.startswith("appendix"):
            return "appendix"
        return "body"

    @staticmethod
    def _without_emphasis(heading: str) -> str:
        """Return a heading without the emphasis around all of it, else unchanged."""
        match = _EMPHASISED_HEADING.fullmatch(heading)
        if match is None:
            return heading
        opener, inner = match["opener"], match["inner"]
        if match["closer"] != opener[::-1] or ("_" in opener and "_" in inner):
            return heading
        return f"{match['number'] or ''}{inner}{match['colon']}"

    @classmethod
    def _section_markers(cls, text: str) -> List[tuple[int, str, Optional[str]]]:
        """Return conservative academic section headings and their source offsets.

        A references section also ends without a recognized heading, where its
        text stops looking like citations: an untitled body marker goes there.
        """
        markers = []
        known_bare = (
            _REFERENCE_HEADINGS | _ACKNOWLEDGEMENT_HEADINGS | _CONTENTS_HEADINGS | _BODY_HEADINGS
        )
        for line_match in re.finditer(r"(?m)^[^\r\n]+", text):
            raw_line = line_match.group(0)
            title = raw_line.strip()
            if not title:
                continue
            semantic_title = cls._without_emphasis(re.sub(r"^#{1,6}\s+", "", title).strip())
            normalized = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", semantic_title.casefold()).rstrip(
                ":"
            )
            is_known_bare = normalized in known_bare or normalized.startswith("appendix")
            if not is_known_bare:
                continue
            offset = line_match.start() + len(raw_line) - len(raw_line.lstrip())
            markers.append((offset, cls._section_type(semantic_title), semantic_title))

        bounded: List[tuple[int, str, Optional[str]]] = []
        section_ends = [*(marker[0] for marker in markers[1:]), len(text)]
        for marker, section_end in zip(markers, section_ends):
            bounded.append(marker)
            if marker[1] == "references":
                body_offset = cls._references_end(text, marker[0], section_end)
                if body_offset is not None:
                    bounded.append((body_offset, "body", None))
        return bounded

    @staticmethod
    def _references_end(text: str, heading: int, section_end: int) -> Optional[int]:
        """Return where body text resumes in a references section, if it does.

        When unsure this ends the section: a bibliography chunk in the search
        results costs less than a chapter hidden from them.
        """
        marks = [match.start() for match in _CITATION_MARK.finditer(text, heading, section_end)]
        lines = [
            (match.start(), match.end())
            for match in re.compile(r"[^\s][^\r\n]*").finditer(text, heading, section_end)
        ]

        def marks_between(start: int, end: int) -> int:
            return bisect_left(marks, end) - bisect_left(marks, start)

        def may_be_entry(line: tuple[int, int]) -> bool:
            return line[1] - line[0] <= _MAX_ENTRY_LINE_CHARS and text[line[0]] != "#"

        for index in range(1, len(lines)):
            start = lines[index][0]
            if section_end - start < _MIN_JUDGED_CHARS:
                return None
            if marks_between(start, start + _CITATION_WINDOW) > _MAX_BODY_CITATION_MARKS:
                continue

            # The last entry can itself be this sparse; keep it whole.
            if marks_between(*lines[index]) and may_be_entry(lines[index]):
                index += 1
            if 1 < index < len(lines) and may_be_entry(lines[index]):
                previous_start, previous_end = lines[index - 1]
                previous = text[previous_start:previous_end].rstrip()
                is_wrapped = (
                    len(previous) >= _MIN_WRAPPED_LINE_CHARS
                    and previous[-1] not in ".!?"
                    and text.count("\n", previous_end, lines[index][0]) == 1
                )
                if is_wrapped:
                    index += 1
            return lines[index][0] if index < len(lines) else None
        return None

    @staticmethod
    def _section_at_offset(
        markers: List[tuple[int, str, Optional[str]]], offset: int
    ) -> tuple[str, Optional[str], Optional[int]]:
        active = None
        for marker in markers:
            if marker[0] > offset:
                break
            active = marker
        if active is None:
            return "unknown", None, None
        return active[1], active[2], active[0]

    def _chunk_region_spans(
        self,
        text: str,
        *,
        chunk_chars: int,
        overlap_chars: int,
        boundary_window: int,
    ) -> List[tuple[int, int]]:
        """Return local spans for one region that cannot cross a hard boundary."""
        spans = []
        start = 0
        while start < len(text):
            end = min(start + chunk_chars, len(text))
            if end < len(text):
                end = self._find_end_boundary(text, start, end, boundary_window)

            chunk_start, chunk_end = self._trim_span(text, start, end)
            if chunk_start < chunk_end:
                spans.append((chunk_start, chunk_end))

            if end >= len(text):
                break

            overlap_end = chunk_end if chunk_start < chunk_end else end
            desired_start = max(start + 1, overlap_end - overlap_chars)
            next_start = self._snap_start_to_whitespace(
                text,
                desired_start,
                boundary_window,
                minimum=start + 1,
                maximum=overlap_end,
            )
            start = max(start + 1, next_start)

        return spans

    def _replacement_regions(self, text: str) -> tuple[List[tuple[int, str]], Dict]:
        """Split only meaningful regions on U+FFFD runs.

        A run becomes a hard boundary only when the immediately adjacent
        clean regions are both at least ``max(32, min_chunk_chars)`` chars.
        Shorter neighbors would create low-value tiny chunks, so those runs
        are length-preserving-normalized to spaces instead. Only aggregate
        counts are retained to keep manifests bounded for hostile input.
        """
        matches = list(re.finditer(r"\ufffd{2,}", text))
        segment_starts = [0, *(match.end() for match in matches)]
        segment_ends = [*(match.start() for match in matches), len(text)]
        segments = [text[start:end] for start, end in zip(segment_starts, segment_ends)]
        safety_floor = max(32, self.min_chunk_chars)
        meaningful_character_counts = [
            sum(1 for character in segment if not character.isspace() and character != "\ufffd")
            for segment in segments
        ]
        hard_boundaries = [
            meaningful_character_counts[index] >= safety_floor
            and meaningful_character_counts[index + 1] >= safety_floor
            for index in range(len(matches))
        ]

        regions = []
        region_start = 0
        region_parts = [segments[0]]
        for index, match in enumerate(matches):
            if hard_boundaries[index]:
                raw_region = "".join(region_parts)
                if raw_region:
                    regions.append((region_start, raw_region.replace("\ufffd", " ")))
                region_start = match.end()
                region_parts = [segments[index + 1]]
            else:
                region_parts.extend((" " * (match.end() - match.start()), segments[index + 1]))

        raw_region = "".join(region_parts)
        if raw_region:
            regions.append((region_start, raw_region.replace("\ufffd", " ")))

        multi_character_run_character_count = sum(match.end() - match.start() for match in matches)
        hard_boundary_character_count = sum(
            match.end() - match.start()
            for match, is_hard in zip(matches, hard_boundaries)
            if is_hard
        )
        hard_boundary_count = sum(hard_boundaries)
        source_character_count = len(text)
        character_count = text.count("\ufffd")
        retained_character_count = source_character_count - character_count
        replacement_ratio = (
            character_count / source_character_count if source_character_count else 0.0
        )
        return regions, {
            "source_character_count": source_character_count,
            "retained_character_count": retained_character_count,
            "character_count": character_count,
            "replacement_ratio": replacement_ratio,
            "degraded": replacement_ratio > 0.05,
            "singleton_count": character_count - multi_character_run_character_count,
            "multi_character_run_count": len(matches),
            "multi_character_run_character_count": multi_character_run_character_count,
            "hard_boundary_count": hard_boundary_count,
            "hard_boundary_character_count": hard_boundary_character_count,
            "normalized_run_count": len(matches) - hard_boundary_count,
            "normalized_run_character_count": (
                multi_character_run_character_count - hard_boundary_character_count
            ),
        }

    def _merge_fragment_spans(self, spans: List[tuple[int, int]]) -> List[tuple[int, int]]:
        """Merge sub-floor source spans into an adjacent chunk.

        Leading and interior fragment runs attach forward. A trailing run
        attaches backward. If the whole section is shorter than the floor,
        all spans collapse to one, for ``_merge_lone_section_spans`` to place.
        """
        if not self.min_chunk_chars or len(spans) < 2:
            return spans

        groups: List[List[tuple[int, int]]] = []
        pending: List[tuple[int, int]] = []
        for span in spans:
            pending.append(span)
            if span[1] - span[0] >= self.min_chunk_chars:
                groups.append(pending)
                pending = []

        if pending:
            if groups:
                groups[-1].extend(pending)
            else:
                groups.append(pending)

        merged = [(group[0][0], max(end for _, end in group)) for group in groups]
        merged_count = len(spans) - len(merged)
        if merged_count:
            logger.info(
                "Merged %d PDF fragments below %d chars into adjacent chunks",
                merged_count,
                self.min_chunk_chars,
            )
        return merged

    def _merge_lone_section_spans(
        self, spans: List[SectionSpan], *, max_chars: int
    ) -> List[SectionSpan]:
        """Merge spans still below the floor into a neighbouring section's span.

        A neighbour of the same section type is preferred, then the one before
        over the one after, so a leading title block goes forward. The merged
        span keeps the absorbing span's section, whichever side it is on. A
        neighbour that would grow past ``max_chars`` is used only when no other
        is available, so a run of short sections doesn't pile into one chunk.

        Text never moves into or out of a references section, because search
        excludes those by default: a short references span, and a short span
        with only references beside it, stay as they are.
        ``CollectionVerifier`` applies the same rule to tell these kept spans
        from defects.
        """
        merged = list(spans)
        index = 0
        while index < len(merged):
            start, end, section = merged[index]
            if end - start >= self.min_chunk_chars or section[0] == "references":
                index += 1
                continue
            neighbours = [
                position
                for position in (index - 1, index + 1)
                if 0 <= position < len(merged) and merged[position][2][0] != "references"
            ]
            if not neighbours:
                index += 1
                continue
            target = min(
                neighbours,
                key=lambda position: (
                    max(end, merged[position][1]) - min(start, merged[position][0]) > max_chars,
                    merged[position][2][0] != section[0],
                    position,
                ),
            )
            target_start, target_end, target_section = merged[target]
            first = min(index, target)
            merged[first : first + 2] = [
                (min(start, target_start), max(end, target_end), target_section)
            ]
            # Look at the merged span again: it may still be below the floor.
            index = first

        merged_count = len(spans) - len(merged)
        if merged_count:
            logger.info(
                "Merged %d PDF sections below %d chars into adjacent sections",
                merged_count,
                self.min_chunk_chars,
            )
        return merged

    @staticmethod
    def _find_end_boundary(text: str, start: int, end: int, window: int) -> int:
        """Choose the strongest boundary near the target chunk end."""
        search_start = max(start + 1, end - window)
        search_text = text[search_start : end + 1]

        paragraph_matches = list(re.finditer(r"\n[ \t]*\n", search_text))
        if paragraph_matches:
            return search_start + paragraph_matches[-1].start()

        sentence_matches = list(re.finditer(r"[.!?](?=\s)", search_text))
        if sentence_matches:
            return search_start + sentence_matches[-1].end()

        for boundary in range(end, search_start - 1, -1):
            if boundary < len(text) and text[boundary].isspace():
                return boundary
            if boundary > start and text[boundary - 1].isspace():
                return boundary

        return end

    @staticmethod
    def _snap_start_to_whitespace(
        text: str,
        desired: int,
        window: int,
        *,
        minimum: int,
        maximum: int,
    ) -> int:
        """Snap an overlap-derived start to the nearest word boundary."""
        desired = min(desired, len(text))
        if desired == 0 or (desired > 0 and text[desired - 1].isspace()):
            return desired

        search_start = max(minimum, desired - window)
        search_end = min(len(text), maximum + 1, desired + window + 1)
        candidates = []
        position = search_start
        while position < search_end:
            if not text[position].isspace():
                position += 1
                continue

            while position < len(text) and text[position].isspace():
                position += 1
            if minimum <= position <= maximum + 1:
                candidates.append(position)

        if candidates:
            return min(candidates, key=lambda candidate: (abs(candidate - desired), candidate))

        return desired

    @staticmethod
    def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
        """Return source offsets after removing edge whitespace."""
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        return start, end

    def _calculate_page_number(
        self, chunk_start_char: int, page_boundaries: List[Dict]
    ) -> Optional[int]:
        """Calculate which page a chunk belongs to based on its character position.

        Args:
            chunk_start_char: Starting character position of chunk
            page_boundaries: List of dicts with page_number, start_char, page_text_length

        Returns:
            Page number (1-indexed) or None if page_boundaries not available
        """
        if not page_boundaries:
            return None

        # Find the page this chunk starts in
        for page in page_boundaries:
            page_start = page["start_char"]
            page_end = page_start + page["page_text_length"]

            if page_start <= chunk_start_char < page_end:
                return page["page_number"]

        # If not found (edge case), return last page
        # This handles chunks at exact page boundaries
        if page_boundaries:
            return page_boundaries[-1]["page_number"]

        return None
