"""Offline tests for data-isolation firewall and deterministic Judge scoring."""

import json
from typing import List

import pytest
from pydantic import ValidationError

from agents.judge import evaluate_persona_play, to_public_puzzle
from agents.player_agent import PlayerAgent, build_persona_context
from models.contracts import NewsArticle, PersonaContext, PersonaNewsItem, PublicWordClue
from models.schemas import ArticleSource, Attempt, PuzzleWord


def _sample_grid_and_words():
    grid = [
        "#########",
        "DERBY####",
        "###U#####",
        "STUDIO##W",
        "I##G##A#I",
        "N#MEDAL#C",
        "G##T##B#K",
        "E#####U#E",
        "R##SUMMIT",
    ]
    specs = [
        ("1A", "across", 2, 1, "DERBY", "Rival city match", "sports"),
        ("2D", "down", 2, 4, "BUDGET", "Annual fiscal plan", "current_affairs"),
        ("3A", "across", 4, 1, "STUDIO", "Film production house", "entertainment"),
        ("3D", "down", 4, 1, "SINGER", "Vocalist on tour", "entertainment"),
        ("4D", "down", 4, 9, "WICKET", "Cricket dismissal post", "sports"),
        ("5D", "down", 5, 7, "ALBUM", "Full-length record release", "entertainment"),
        ("6A", "across", 6, 3, "MEDAL", "Podium hardware prize", "sports"),
        ("7A", "across", 9, 4, "SUMMIT", "High-level leaders meeting", "current_affairs"),
    ]
    words: List[PuzzleWord] = [
        PuzzleWord(
            id=wid,
            direction=direction,  # type: ignore[arg-type]
            row=row,
            col=col,
            answer=ans,
            clue=clue,
            topic=topic,  # type: ignore[arg-type]
            source=ArticleSource(
                title=f"Source for {ans}",
                url=f"https://example.com/{ans.lower()}",
                published_date="2026-12-31",
            ),
        )
        for wid, direction, row, col, ans, clue, topic in specs
    ]
    return grid, words


def _sample_articles() -> List[NewsArticle]:
    return [
        NewsArticle(
            title="Derby headline",
            url="https://example.com/s",
            published_date="2026-12-31",
            topic="sports",
            body="Full sports article body.",
        ),
        NewsArticle(
            title="Studio headline",
            url="https://example.com/e",
            published_date="2026-12-31",
            topic="entertainment",
            body="Full entertainment article body.",
        ),
        NewsArticle(
            title="Budget headline",
            url="https://example.com/c",
            published_date="2026-12-31",
            topic="current_affairs",
            body="Full current affairs article body.",
        ),
    ]


def test_public_word_clue_forbids_answer_and_source() -> None:
    base = dict(
        id="1A",
        direction="across",
        row=2,
        col=1,
        length=5,
        clue="Rival city match",
        topic="sports",
    )
    clue = PublicWordClue(**base)
    assert clue.id == "1A"

    with pytest.raises(ValidationError):
        PublicWordClue(**base, answer="DERBY")

    with pytest.raises(ValidationError):
        PublicWordClue(**base, source={"title": "Leak"})


def test_to_public_puzzle_masks_grid_and_strips_secrets() -> None:
    grid, words = _sample_grid_and_words()
    pub = to_public_puzzle("p-1", "2026-12-31", grid, words)

    assert all(ch in ("#", "_") for row in pub.blank_grid for ch in row)
    serialized = json.dumps(pub.model_dump())
    for word in words:
        assert word.answer not in serialized
        assert word.source.url not in serialized


def test_build_persona_context_firewall_all_personas() -> None:
    grid, words = _sample_grid_and_words()
    pub = to_public_puzzle("p-1", "2026-12-31", grid, words)
    articles = _sample_articles()

    expected_owned = {
        "sports_fan": "sports",
        "entertainment_fan": "entertainment",
        "current_affairs_fan": "current_affairs",
    }

    for persona, owned_topic in expected_owned.items():
        ctx = build_persona_context(persona, pub, articles)  # type: ignore[arg-type]
        for item in ctx.accessible_news:
            if item.topic == owned_topic:
                assert item.body is not None
            else:
                assert item.body is None

    # Direct construction with leaked body must also be rejected by PersonaContext.
    with pytest.raises(ValidationError):
        PersonaContext(
            persona="sports_fan",
            miss_limit=3,
            puzzle=pub,
            accessible_news=[
                PersonaNewsItem(title="Film", topic="entertainment", body="LEAK")
            ],
        )


def test_judge_miss_streak_limits_and_reset() -> None:
    grid, words = _sample_grid_and_words()

    # sports_fan: 1 hit, then 3 consecutive misses (including "") -> stops at 4 attempts.
    sports_play = evaluate_persona_play(
        "sports_fan",
        [
            Attempt(word="1A", guess="DERBY"),
            Attempt(word="4D", guess=""),
            Attempt(word="6A", guess="WRONG"),
            Attempt(word="2D", guess="XXXXXX"),
            Attempt(word="7A", guess="SUMMIT"),
        ],
        words,
    )
    assert len(sports_play.attempts) == 4
    assert sports_play.gave_up is True
    assert sports_play.words_solved == 1

    # entertainment_fan: 1 miss, 1 hit (resets streak), then 4 misses -> stops at 6 attempts.
    ent_play = evaluate_persona_play(
        "entertainment_fan",
        [
            Attempt(word="3A", guess="BADWRD"),
            Attempt(word="3D", guess="singer"),
            Attempt(word="5D", guess=""),
            Attempt(word="1A", guess="XXXXX"),
            Attempt(word="2D", guess="XXXXXX"),
            Attempt(word="4D", guess="XXXXXX"),
            Attempt(word="7A", guess="SUMMIT"),
        ],
        words,
    )
    assert len(ent_play.attempts) == 6
    assert ent_play.gave_up is True
    assert ent_play.words_solved == 1

    # current_affairs_fan: 6 consecutive misses -> gave_up=True at 6 attempts.
    ca_quit = evaluate_persona_play(
        "current_affairs_fan",
        [
            Attempt(word="1A", guess="XXXXX"),
            Attempt(word="2D", guess=""),
            Attempt(word="3A", guess="XXXXXX"),
            Attempt(word="3D", guess="XXXXXX"),
            Attempt(word="4D", guess="XXXXXX"),
            Attempt(word="5D", guess="XXXXX"),
            Attempt(word="6A", guess="MEDAL"),
            Attempt(word="7A", guess="SUMMIT"),
        ],
        words,
    )
    assert len(ca_quit.attempts) == 6
    assert ca_quit.gave_up is True
    assert ca_quit.words_solved == 0

    # current_affairs_fan: 5 misses, 1 hit (resets streak), 1 miss, 1 hit -> finishes without giving up.
    ca_finish = evaluate_persona_play(
        "current_affairs_fan",
        [
            Attempt(word="1A", guess=""),
            Attempt(word="3A", guess="XXXXXX"),
            Attempt(word="3D", guess="XXXXXX"),
            Attempt(word="4D", guess="XXXXXX"),
            Attempt(word="5D", guess="XXXXX"),
            Attempt(word="2D", guess="BUDGET"),
            Attempt(word="6A", guess="XXXXX"),
            Attempt(word="7A", guess="SUMMIT"),
        ],
        words,
    )
    assert len(ca_finish.attempts) == 8
    assert ca_finish.gave_up is False
    assert ca_finish.words_solved == 2


def test_player_agent_prompt_isolation_with_mock_adapter() -> None:
    grid, words = _sample_grid_and_words()
    pub = to_public_puzzle("p-1", "2026-12-31", grid, words)
    articles = _sample_articles()
    captured_prompts: List[str] = []

    class _MockAdapter:
        def solve_clues(self, prompt: str) -> str:
            captured_prompts.append(prompt)
            return json.dumps(
                {
                    "attempts": [
                        {"word": "1A", "guess": "DERBY"},
                        {"word": "4D", "guess": "invalid!"},
                    ]
                }
            )

    agent = PlayerAgent(model_adapter=_MockAdapter())
    ctx = build_persona_context("sports_fan", pub, articles)
    attempts = agent.play_persona(ctx)

    assert len(attempts) == 8
    assert attempts[0] == Attempt(word="1A", guess="DERBY")
    assert attempts[1] == Attempt(word="4D", guess="")
    assert len(captured_prompts) == 1
    for word in words:
        assert word.answer not in captured_prompts[0]
        assert word.source.url not in captured_prompts[0]
    assert "Full sports article body." in captured_prompts[0]
    assert "Full entertainment article body." not in captured_prompts[0]
    assert "Full current affairs article body." not in captured_prompts[0]
