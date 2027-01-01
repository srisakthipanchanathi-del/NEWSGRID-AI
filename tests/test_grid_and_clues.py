"""Offline tests for deterministic crossword grid generation and anti-leak checks."""

from typing import List

from crossword.clue_generator import leaks_answer
from crossword.grid_generator import generate_grid
from crossword.validator import extract_grid_runs, is_grid_connected
from models.contracts import CandidateWord
from models.schemas import ArticleSource


def _sample_candidates() -> List[CandidateWord]:
    specs = [
        ("WICKET", "sports", 0.85),
        ("TRAILER", "entertainment", 0.82),
        ("BUDGET", "current_affairs", 0.90),
        ("ALBUM", "entertainment", 0.88),
        ("MEDAL", "sports", 0.86),
        ("MERGER", "current_affairs", 0.78),
        ("ACTOR", "entertainment", 0.91),
        ("SINGER", "entertainment", 0.89),
        ("DERBY", "sports", 0.80),
        ("SCRIPT", "entertainment", 0.77),
        ("TARIFF", "current_affairs", 0.84),
        ("LAUNCH", "current_affairs", 0.81),
        ("TENNIS", "sports", 0.92),
        ("STUDIO", "entertainment", 0.83),
        ("SUMMIT", "current_affairs", 0.87),
    ]
    return [
        CandidateWord(
            answer=answer,
            topic=topic,  # type: ignore[arg-type]
            familiarity=fam,
            source_article=ArticleSource(
                title=f"Synthetic article featuring {answer}",
                url=f"https://example.com/{answer.lower()}",
                published_date="2026-12-31",
            ),
            context_snippet=f"Key detail mentioning {answer} in the story.",
        )
        for answer, topic, fam in specs
    ]


def test_generate_grid_invariants() -> None:
    generated = generate_grid(_sample_candidates(), seed=42)

    assert len(generated.grid) == 9
    assert all(len(row) == 9 for row in generated.grid)
    assert all(ch == "#" or ("A" <= ch <= "Z") for row in generated.grid for ch in row)

    assert len(generated.placed_words) == 8
    assert len({w.answer for w in generated.placed_words}) == 8
    assert is_grid_connected(generated.grid) is True

    runs = extract_grid_runs(generated.grid)
    assert len(runs) == 8

    run_tuples = [
        (str(r["id"]), str(r["direction"]), int(r["row"]), int(r["col"]), str(r["answer"]))  # type: ignore[arg-type]
        for r in runs
    ]
    word_tuples = [
        (w.id, w.direction, w.row, w.col, w.answer) for w in generated.placed_words
    ]
    assert run_tuples == word_tuples

    # Zero accidental adjacency: every maximal horizontal/vertical run of length >= 2
    # must be exactly one of the 8 placed words.
    assert len(run_tuples) == len(word_tuples) == 8
    assert generated.across_count >= 1
    assert generated.down_count >= 1
    assert generated.across_count + generated.down_count == 8


def test_leaks_answer_exact_case_and_boundary() -> None:
    assert leaks_answer("STAR", "A bright star appears") is True
    assert leaks_answer("STAR", "Leading StAr in the finale") is True
    assert leaks_answer("STAR", "The last arena show") is True
    assert leaks_answer("STAR", "Last-arena premiere tonight") is True
    assert leaks_answer("STAR", "Lead performer in the evening premiere") is False
    assert leaks_answer("ALBUM", "Studio record released on Friday") is False
