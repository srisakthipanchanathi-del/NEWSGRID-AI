"""Offline tests for the deterministic Bayesian-smoothed learning agent."""

import json
from pathlib import Path
from typing import List

from agents.learning_agent import load_strategy, save_strategy, update_strategy
from evaluation.metrics import persona_summary, round_summary
from models.contracts import StrategyState
from models.schemas import ArticleSource, Attempt, OfficialPuzzle, PersonaPlay, PuzzleWord


def _make_words() -> List[PuzzleWord]:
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
    return [
        PuzzleWord(
            id=wid,
            direction=direction,  # type: ignore[arg-type]
            row=row,
            col=col,
            answer=ans,
            clue=clue,
            topic=topic,  # type: ignore[arg-type]
            source=ArticleSource(
                title=f"Source {ans}",
                url=f"https://example.com/{ans.lower()}",
                published_date="2026-12-28",
            ),
        )
        for wid, direction, row, col, ans, clue, topic in specs
    ]


def _make_puzzle(pid: str, s: int, e: int, c: int) -> OfficialPuzzle:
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
    words = _make_words()

    def build_play(persona: str, correct_count: int) -> PersonaPlay:
        attempts = [
            Attempt(
                word=w.id,
                guess=w.answer if idx < correct_count else "WRONGX"[: len(w.answer)],
            )
            for idx, w in enumerate(words)
        ]
        return PersonaPlay(
            persona=persona,  # type: ignore[arg-type]
            attempts=attempts,
            gave_up=(correct_count < 3),
            words_solved=correct_count,
        )

    return OfficialPuzzle(
        puzzle_id=pid,
        news_date="2026-12-28",
        grid=grid,
        words=words,
        plays=[
            build_play("sports_fan", s),
            build_play("entertainment_fan", e),
            build_play("current_affairs_fan", c),
        ],
    )


def test_update_strategy_directions_and_weights(tmp_path: Path) -> None:
    strategy_path = tmp_path / "strategy.json"
    log_path = tmp_path / "improvement_log.json"

    s0 = StrategyState()

    # Round 1: underperforming (<5) -> clue_specificity and target_familiarity increase.
    p1 = _make_puzzle("t-1", 2, 3, 4)
    s1, _ = update_strategy(1, p1, s0, log_path=log_path)
    save_strategy(s1, path=strategy_path)
    assert s1.clue_specificity > s0.clue_specificity
    assert s1.target_familiarity > s0.target_familiarity
    assert s1.round_completed == 1

    # Round 2: all in target band [5-6] -> parameters hold steady.
    p2 = _make_puzzle("t-2", 5, 6, 5)
    loaded = load_strategy(path=strategy_path)
    s2, _ = update_strategy(2, p2, loaded, log_path=log_path)
    save_strategy(s2, path=strategy_path)
    assert s2.clue_specificity == s1.clue_specificity
    assert s2.target_familiarity == s1.target_familiarity
    assert s2.topic_weights == s1.topic_weights
    assert s2.headline_accessibility_weight == s1.headline_accessibility_weight
    assert s2.body_info_weight == s1.body_info_weight
    assert s2.round_completed == 2

    # Round 3: overperforming (>6) -> clue_specificity and target_familiarity decrease,
    # headline_accessibility_weight never increases.
    p3 = _make_puzzle("t-3", 7, 8, 7)
    s3, _ = update_strategy(3, p3, load_strategy(path=strategy_path), log_path=log_path)
    save_strategy(s3, path=strategy_path)
    assert s3.clue_specificity < s2.clue_specificity
    assert s3.target_familiarity < s2.target_familiarity
    assert s3.headline_accessibility_weight <= s2.headline_accessibility_weight
    assert s3.round_completed == 3

    # Round 4: already at floor (0.1) -> logs floor message instead of 0.1000 -> 0.1000.
    floored = s3.model_copy(update={"clue_specificity": 0.1})
    s4, log4 = update_strategy(4, p3, floored, log_path=log_path)
    assert s4.clue_specificity == 0.1
    assert any("already at minimum (0.1000)" in msg for msg in log4["actual_changes"])

    for st in (s1, s2, s3):
        core_sum = round(
            sum(st.topic_weights[t] for t in ("sports", "entertainment", "current_affairs")),
            4,
        )
        assert abs(core_sum - 1.0) < 1e-6
        assert all(
            st.topic_weights[t] >= 0.15
            for t in ("sports", "entertainment", "current_affairs")
        )
        assert st.topic_weights["other"] == 0.0

    logs = json.loads(log_path.read_text(encoding="utf-8"))
    assert len(logs) == 4
    assert [entry["round"] for entry in logs] == [1, 2, 3, 4]

    ps = persona_summary(p2)
    assert ps["sports_fan"]["in_target_band"] is True
    assert ps["entertainment_fan"]["in_target_band"] is True
    assert ps["current_affairs_fan"]["in_target_band"] is True

    rs = round_summary([p1, p2, p3])
    assert rs["num_puzzles"] == 3
    assert rs["overall_delta"] > 0
