"""Unit tests for hierarchical chunking (no network, no database)."""

import random
from itertools import pairwise

import pytest

from app.services.hierarchical_chunking import (
    HierarchicalSettings,
    build_document_text,
    clean_text,
    count_tokens,
    find_sections,
    hierarchical_chunk_pages,
    split_spans,
)
from app.services.parsing import PageText

WORDS = [
    "the",
    "refund",
    "policy",
    "applies",
    "to",
    "all",
    "orders",
    "placed",
    "within",
    "thirty",
    "days",
    "section",
    "customers",
    "must",
    "provide",
    "a",
    "receipt",
    "and",
    "the",
    "original",
    "packaging",
    "warranty",
    "claims",
    "are",
    "handled",
    "separately",
    "by",
    "the",
    "manufacturer",
    "support",
    "team",
]

HEADINGS = ["1 Overview", "2 Refunds", "2.1 Exceptions", "Section 3 Warranty", "# Notes"]


def random_text(rng: random.Random, n_words: int, *, headings: bool = False) -> str:
    out: list[str] = []
    for _ in range(n_words):
        out.append(rng.choice(WORDS))
        roll = rng.random()
        if headings and roll < 0.01:
            out.append(f"\n{rng.choice(HEADINGS)}\n")
        elif roll < 0.06:
            out.append(".\n\n")
        elif roll < 0.10:
            out.append(".\n")
        elif roll < 0.20:
            out.append(". ")
        elif roll < 0.25:
            out.append(", ")
        else:
            out.append(" ")
    return "".join(out)


def non_space_positions(text: str, start: int = 0, end: int | None = None) -> set[int]:
    end = len(text) if end is None else end
    return {i for i in range(start, end) if not text[i].isspace()}


# --- helpers ------------------------------------------------------------------


def test_count_tokens_uses_tiktoken() -> None:
    assert count_tokens("") == 0
    assert count_tokens("hello world") == 2


def test_clean_text_keeps_structure() -> None:
    raw = "Title\r\n\r\n\r\n\r\nFirst   para\tline\nsecond line  \n\n\nNext\u00a0para"
    assert clean_text(raw) == "Title\n\nFirst para line\nsecond line\n\nNext para"


def test_document_text_maps_offsets_to_pages() -> None:
    document = build_document_text(
        [
            PageText(page=1, text="first page", source_type="pdf"),
            PageText(page=2, text="   ", source_type="pdf"),  # empty pages are skipped
            PageText(page=3, text="third page", source_type="pdf"),
        ]
    )
    assert document.text == "first page\nthird page"
    assert document.pages_for(0, 5) == (1, 1)
    assert document.pages_for(6, 16) == (1, 3)
    assert document.pages_for(11, 21) == (3, 3)


# --- sections -------------------------------------------------------------------


def test_find_sections_builds_heading_paths() -> None:
    text = clean_text(
        "Handbook title\n"
        "1 Overview\nintro text.\n"
        "2 Refunds\nrefund text.\n"
        "2.1 Exceptions\nsale items.\n"
        "Section 3 Warranty\none year.\n"
        "# Notes\nmisc."
    )
    sections = find_sections(text)
    assert [(s.level, s.heading_path) for s in sections] == [
        (0, None),
        (1, "1 Overview"),
        (1, "2 Refunds"),
        (2, "2 Refunds > 2.1 Exceptions"),
        (1, "Section 3 Warranty"),
        (1, "Notes"),
    ]
    # Sections tile the text without gaps.
    assert sections[0].start == 0 and sections[-1].end == len(text)
    for left, right in pairwise(sections):
        assert left.end == right.start


@pytest.mark.parametrize(
    "line",
    [
        "1. Customers must keep the receipt.",  # ends like a sentence: a list item
        "2023 was a good year for the company and its many customers around the world",
        "Refunds take 30 days",  # no number, no keyword
    ],
)
def test_sentences_are_not_headings(line: str) -> None:
    assert [s.heading_path for s in find_sections(line)] == [None]


# --- split_spans ----------------------------------------------------------------


def test_split_prefers_paragraph_break() -> None:
    text = ("a" * 30 + ". ") * 2 + "\n\n" + "word " * 12
    spans = split_spans(text, max_tokens=count_tokens(text) - 2)
    first = text[spans[0][0] : spans[0][1]]
    assert first.endswith(".")  # cut at the paragraph break, not inside the words
    assert "word" not in first


def test_split_prefers_sentence_end_over_line_break() -> None:
    # PDF text: a line break at every printed line, sentences run across lines.
    text = "The refund is issued\nwithin thirty days. After that\nno refund is possible here"
    spans = split_spans(text, max_tokens=count_tokens(text) - 3)
    assert text[spans[0][0] : spans[0][1]].endswith("thirty days.")


def test_split_cuts_long_word_at_limit() -> None:
    text = "x" * 3000
    spans = split_spans(text, max_tokens=100)
    assert len(spans) > 1
    assert all(count_tokens(text[s:e]) <= 100 for s, e in spans)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)


def test_split_rejects_bad_settings() -> None:
    with pytest.raises(ValueError):
        split_spans("abc", max_tokens=0)
    with pytest.raises(ValueError):
        split_spans("abc", max_tokens=10, overlap_tokens=10)


def test_split_empty_and_whitespace() -> None:
    assert split_spans("", 10) == []
    assert split_spans("   \n\n  ", 10) == []


def test_split_respects_start_and_end() -> None:
    text = "skip this. " + "keep these words. " * 20 + "and skip this"
    start, end = 11, len(text) - 14
    for s, e in split_spans(text, 30, start=start, end=end):
        assert start <= s < e <= end


@pytest.mark.parametrize("seed", range(30))
def test_split_invariants(seed: int) -> None:
    rng = random.Random(1000 + seed)
    text = clean_text(random_text(rng, rng.randint(1, 1500)))
    max_tokens = rng.randint(10, 600)
    overlap = rng.randint(0, max_tokens - 1) if rng.random() < 0.7 else 0
    spans = split_spans(text, max_tokens, overlap)

    covered: set[int] = set()
    previous_start = -1
    for start, end in spans:
        piece = text[start:end]
        assert piece and count_tokens(piece) <= max_tokens
        assert piece == piece.strip()
        assert start > previous_start  # always moves forward
        previous_start = start
        covered.update(range(start, end))
    assert non_space_positions(text) <= covered  # no text is lost


def test_split_overlap_is_shared_text() -> None:
    text = clean_text(random_text(random.Random(7), 600))
    spans = split_spans(text, max_tokens=100, overlap_tokens=20)
    assert len(spans) > 2
    for (_, e1), (s2, _) in pairwise(spans):
        assert s2 < e1  # the next chunk starts inside the previous one
        assert count_tokens(text[s2:e1]) <= 21  # ...by about the overlap


# --- hierarchical chunking --------------------------------------------------


def test_settings_validation() -> None:
    with pytest.raises(ValueError):
        HierarchicalSettings(parent_tokens=300, child_tokens=300)
    with pytest.raises(ValueError):
        HierarchicalSettings(parent_tokens=1500, child_tokens=300, child_overlap_tokens=300)
    settings = HierarchicalSettings()
    assert (settings.parent_tokens, settings.child_tokens, settings.child_overlap_tokens) == (
        1500,
        300,
        60,
    )


def test_parent_spans_pages_when_a_section_continues() -> None:
    pages = [
        PageText(page=1, text="1 Refunds\nRefunds are issued within", source_type="pdf"),
        PageText(page=2, text="thirty days of purchase.", source_type="pdf"),
    ]
    parents = hierarchical_chunk_pages(pages, HierarchicalSettings())
    assert len(parents) == 1
    parent = parents[0]
    assert (parent.page_start, parent.page_end) == (1, 2)
    assert "within\nthirty days" in parent.text
    assert parent.heading_path == "1 Refunds"


def test_children_record_their_own_pages() -> None:
    page_one = "1 Intro\n" + "Alpha words here. " * 60
    page_two = "Beta words there. " * 60
    parents = hierarchical_chunk_pages(
        [
            PageText(page=1, text=page_one, source_type="pdf"),
            PageText(page=2, text=page_two, source_type="pdf"),
        ],
        HierarchicalSettings(parent_tokens=1000, child_tokens=100, child_overlap_tokens=10),
    )
    children = [child for parent in parents for child in parent.children]
    assert children[0].page_start == children[0].page_end == 1
    assert children[-1].page_start == children[-1].page_end == 2
    assert any(child.page_start == 1 and child.page_end == 2 for child in children)


def test_each_top_level_section_starts_a_new_parent() -> None:
    body = "This sentence fills the section. " * 12  # ~80 tokens, more than one child
    text = f"Title page\n1 Overview\n{body}\n2 Refunds\n{body}\n2.1 Sale items\nNone."
    settings = HierarchicalSettings(parent_tokens=1500, child_tokens=50, child_overlap_tokens=10)
    parents = hierarchical_chunk_pages(
        [PageText(page=None, text=text, source_type="txt")], settings
    )
    # The title merges into the first section (it is tiny); "2.1" stays with "2".
    assert [parent.heading_path for parent in parents] == ["1 Overview", "2 Refunds"]
    assert parents[0].text.startswith("Title page")
    assert parents[1].text.endswith("None.")


def test_shallowest_heading_level_counts_as_top_level() -> None:
    # Docling exports every PDF heading as "##"; those are still chapters.
    body = "This sentence fills the section. " * 12
    text = f"## Returns\n\n{body}\n\n## Warranty\n\n{body}\n\n### Claims\n\nCall us."
    settings = HierarchicalSettings(parent_tokens=1500, child_tokens=50, child_overlap_tokens=10)
    parents = hierarchical_chunk_pages([PageText(page=1, text=text, source_type="pdf")], settings)
    assert [parent.heading_path for parent in parents] == ["Returns", "Warranty"]
    assert parents[1].text.endswith("Call us.")


def test_sections_smaller_than_a_child_are_packed_together() -> None:
    # A parent smaller than one child adds no context, so short sections pack.
    text = "1 Overview\nShort overview.\n2 Refunds\nShort refunds.\n3 Contact\nEmail us."
    parents = hierarchical_chunk_pages(
        [PageText(page=None, text=text, source_type="txt")], HierarchicalSettings()
    )
    assert len(parents) == 1
    # The parent lists every section it holds; each child knows its own section.
    assert parents[0].heading_path == "1 Overview; 2 Refunds; 3 Contact"
    assert parents[0].children[0].heading_path == "1 Overview"


def test_small_subsections_are_packed_into_one_parent() -> None:
    text = "1 Policy\n" + "".join(f"1.{n} Rule\nRule {n} text.\n" for n in range(1, 6))
    parents = hierarchical_chunk_pages(
        [PageText(page=None, text=text, source_type="txt")], HierarchicalSettings()
    )
    assert len(parents) == 1


def test_children_record_the_section_they_start_in() -> None:
    body = "This sentence fills the section. " * 30
    text = f"1 Overview\n{body}\n1.1 Scope\n{body}"
    parents = hierarchical_chunk_pages(
        [PageText(page=None, text=text, source_type="txt")],
        HierarchicalSettings(parent_tokens=1500, child_tokens=60, child_overlap_tokens=0),
    )
    assert [parent.heading_path for parent in parents] == ["1 Overview"]  # 1.1 is inside 1
    sections = {child.heading_path for child in parents[0].children}
    assert sections == {"1 Overview", "1 Overview > 1.1 Scope"}


def test_oversized_section_is_split_into_several_parents() -> None:
    text = "1 Terms\n" + "Every clause matters here. " * 600  # ~3000 tokens
    parents = hierarchical_chunk_pages(
        [PageText(page=None, text=text, source_type="txt")], HierarchicalSettings()
    )
    assert len(parents) >= 2
    assert all(parent.heading_path == "1 Terms" for parent in parents)
    assert all(parent.token_count <= 1500 for parent in parents)


def test_document_without_headings_is_split_by_size() -> None:
    text = clean_text(random_text(random.Random(42), 6000))
    parents = hierarchical_chunk_pages(
        [PageText(page=None, text=text, source_type="txt")], HierarchicalSettings()
    )
    assert len(parents) >= 3
    assert all(parent.heading_path is None for parent in parents)
    for parent in parents[:-1]:
        assert 750 <= parent.token_count <= 1500  # cut in the second half of the window


def test_short_document_has_single_child_equal_to_parent() -> None:
    parents = hierarchical_chunk_pages(
        [PageText(page=None, text="Only a sentence.", source_type="txt")], HierarchicalSettings()
    )
    assert len(parents) == 1 and len(parents[0].children) == 1
    assert parents[0].children[0].text == parents[0].text == "Only a sentence."


def test_empty_document_has_no_chunks() -> None:
    pages = [PageText(page=1, text="  \n ", source_type="pdf")]
    assert hierarchical_chunk_pages(pages, HierarchicalSettings()) == []


@pytest.mark.parametrize("seed", range(25))
def test_hierarchical_invariants(seed: int) -> None:
    rng = random.Random(5000 + seed)
    pages = [
        PageText(
            page=n, text=random_text(rng, rng.randint(0, 2000), headings=True), source_type="pdf"
        )
        for n in range(1, rng.randint(2, 6))
    ]
    parent_tokens = rng.randint(200, 1500)
    child_tokens = rng.randint(50, parent_tokens - 1)
    settings = HierarchicalSettings(
        parent_tokens=parent_tokens,
        child_tokens=child_tokens,
        child_overlap_tokens=rng.randint(0, child_tokens - 1),
    )
    parents = hierarchical_chunk_pages(pages, settings)
    document = build_document_text(pages)
    text = document.text

    parent_covered: set[int] = set()
    child_indexes: list[int] = []
    previous_parent_end = 0
    for position, parent in enumerate(parents):
        assert parent.chunk_index == position
        assert text[parent.char_start : parent.char_end] == parent.text  # exact slice
        assert 0 < parent.token_count <= settings.parent_tokens
        assert parent.char_start >= previous_parent_end  # parents never overlap
        previous_parent_end = parent.char_end
        assert (parent.page_start, parent.page_end) == document.pages_for(
            parent.char_start, parent.char_end
        )
        assert parent.children
        parent_covered.update(range(parent.char_start, parent.char_end))

        child_covered: set[int] = set()
        for child in parent.children:
            assert parent.char_start <= child.char_start < child.char_end <= parent.char_end
            assert text[child.char_start : child.char_end] == child.text
            assert 0 < child.token_count <= settings.child_tokens
            child_covered.update(range(child.char_start, child.char_end))
            child_indexes.append(child.chunk_index)
        # Children cover all of their parent's text.
        assert non_space_positions(text, parent.char_start, parent.char_end) <= child_covered

    assert child_indexes == list(range(len(child_indexes)))
    assert non_space_positions(text) <= parent_covered  # no text is lost
