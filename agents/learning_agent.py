"""Deterministic Bayesian-smoothed self-learning engine for NEWSGRID AI."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import (
    IMPROVEMENT_LOG_FILE,
    MAX_WORD_LENGTH,
    MIN_WORD_LENGTH,
    PERSONA_FULL_ACCESS_TOPICS,
    STRATEGY_FILE,
    TARGET_SOLVED_MAX,
    TARGET_SOLVED_MIN,
)
from models.contracts import StrategyState
from models.schemas import OfficialPuzzle, PuzzleWord, Topic

CORE_TOPICS: Tuple[Topic, ...] = ("sports", "entertainment", "current_affairs")
LEARNING_RATE = 0.15
MIN_CORE_TOPIC_WEIGHT = 0.15
PRIOR_ALPHA = 2.0
PRIOR_BETA = 2.0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _beta_binomial_rate(solved: int, misses: int) -> float:
    alpha = solved + PRIOR_ALPHA
    beta = misses + PRIOR_BETA
    return alpha / (alpha + beta)


def _normalize_core_weights(raw_weights: Dict[Topic, float]) -> Dict[Topic, float]:
    """Normalize core topic weights via exact water-filling with floor MIN_CORE_TOPIC_WEIGHT."""
    floor = MIN_CORE_TOPIC_WEIGHT
    vals: Dict[Topic, float] = {
        t: max(0.0, float(raw_weights.get(t, 0.0))) for t in CORE_TOPICS
    }
    total = sum(vals.values())
    if total <= 0.0:
        vals = {t: 1.0 for t in CORE_TOPICS}
        total = float(len(CORE_TOPICS))

    weights: Dict[Topic, float] = {t: vals[t] / total for t in CORE_TOPICS}
    locked = set()

    while True:
        below = [t for t in CORE_TOPICS if t not in locked and weights[t] < floor]
        if not below:
            break
        for t in below:
            weights[t] = floor
            locked.add(t)
        remaining = 1.0 - floor * len(locked)
        free = [t for t in CORE_TOPICS if t not in locked]
        if not free:
            break
        free_sum = sum(vals[t] for t in free)
        if free_sum <= 0.0:
            share = remaining / len(free)
            for t in free:
                weights[t] = share
        else:
            for t in free:
                weights[t] = remaining * (vals[t] / free_sum)

    normalized: Dict[Topic, float] = {t: round(weights[t], 4) for t in CORE_TOPICS}
    diff = round(1.0 - sum(normalized.values()), 4)
    if diff != 0.0:
        largest = max(CORE_TOPICS, key=lambda t: normalized[t])
        normalized[largest] = round(normalized[largest] + diff, 4)

    normalized["other"] = 0.0
    return normalized


def load_strategy(path: Optional[Path] = None) -> StrategyState:
    """Load persisted StrategyState from disk or return round-0 defaults."""
    target = Path(path) if path is not None else STRATEGY_FILE
    if not target.exists():
        return StrategyState()
    raw = json.loads(target.read_text(encoding="utf-8"))
    return StrategyState.model_validate(raw)


def save_strategy(strategy: StrategyState, path: Optional[Path] = None) -> None:
    """Persist StrategyState JSON to disk."""
    target = Path(path) if path is not None else STRATEGY_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(strategy.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _append_improvement_log(
    entry: Dict[str, Any],
    log_path: Optional[Path] = None,
) -> None:
    target = Path(log_path) if log_path is not None else IMPROVEMENT_LOG_FILE
    target.parent.mkdir(parents=True, exist_ok=True)

    history: List[Dict[str, Any]] = []
    if target.exists():
        loaded = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(
                f"Improvement log at {target} must be a JSON array, got {type(loaded).__name__}."
            )
        history = loaded

    history.append(entry)
    target.write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def update_strategy(
    round_num: int,
    puzzle: OfficialPuzzle,
    strategy: StrategyState,
    log_path: Optional[Path] = None,
) -> Tuple[StrategyState, Dict[str, Any]]:
    """Analyze a played OfficialPuzzle and apply damped, smoothed strategy updates."""
    words_by_id: Dict[str, PuzzleWord] = {w.id: w for w in puzzle.words}
    before_dump = strategy.model_dump()

    persona_results: List[Dict[str, Any]] = []
    topic_counts: Dict[str, Dict[str, int]] = {
        t: {"solved": 0, "misses": 0}
        for t in ("sports", "entertainment", "current_affairs", "other")
    }
    access_counts: Dict[str, Dict[str, int]] = {
        "full_body": {"solved": 0, "misses": 0},
        "headline_only": {"solved": 0, "misses": 0},
    }
    long_counts = {"solved": 0, "misses": 0}
    short_counts = {"solved": 0, "misses": 0}

    underperforming: List[str] = []
    overperforming: List[str] = []

    for play in puzzle.plays:
        full_access = PERSONA_FULL_ACCESS_TOPICS[play.persona]
        empty_guesses = 0
        incorrect_guesses = 0
        streak = 0
        max_streak = 0

        for attempt in play.attempts:
            word = words_by_id.get(attempt.word)
            if word is None:
                continue
            guess = attempt.guess.strip().upper()
            is_correct = guess == word.answer.strip().upper()

            access_key = "full_body" if word.topic in full_access else "headline_only"
            length_bucket = long_counts if len(word.answer) >= 7 else short_counts

            if is_correct:
                topic_counts[word.topic]["solved"] += 1
                access_counts[access_key]["solved"] += 1
                length_bucket["solved"] += 1
                streak = 0
            else:
                topic_counts[word.topic]["misses"] += 1
                access_counts[access_key]["misses"] += 1
                length_bucket["misses"] += 1
                streak += 1
                max_streak = max(max_streak, streak)
                if guess == "":
                    empty_guesses += 1
                else:
                    incorrect_guesses += 1

        persona_results.append(
            {
                "persona": play.persona,
                "words_solved": play.words_solved,
                "gave_up": play.gave_up,
                "attempts": len(play.attempts),
                "empty_guesses": empty_guesses,
                "incorrect_guesses": incorrect_guesses,
                "max_consecutive_misses": max_streak,
                "in_target_band": TARGET_SOLVED_MIN <= play.words_solved <= TARGET_SOLVED_MAX,
            }
        )

        if play.words_solved < TARGET_SOLVED_MIN:
            underperforming.append(play.persona)
        elif play.words_solved > TARGET_SOLVED_MAX:
            overperforming.append(play.persona)

    new_topic_solved: Dict[str, int] = dict(strategy.topic_solved_counts)
    new_topic_misses: Dict[str, int] = dict(strategy.topic_miss_counts)
    for topic, counts in topic_counts.items():
        new_topic_solved[topic] = new_topic_solved.get(topic, 0) + counts["solved"]
        new_topic_misses[topic] = new_topic_misses.get(topic, 0) + counts["misses"]

    topic_solve_rates: Dict[str, Dict[str, float]] = {}
    for topic, counts in topic_counts.items():
        total = counts["solved"] + counts["misses"]
        cum_solved = new_topic_solved[topic]
        cum_misses = new_topic_misses[topic]
        topic_solve_rates[topic] = {
            "solved": float(counts["solved"]),
            "misses": float(counts["misses"]),
            "cumulative_solved": float(cum_solved),
            "cumulative_misses": float(cum_misses),
            "raw_rate": round(counts["solved"] / total, 4) if total > 0 else 0.0,
            "smoothed_rate": round(_beta_binomial_rate(cum_solved, cum_misses), 4),
        }

    access_solve_rates: Dict[str, Dict[str, float]] = {}
    for access_key, counts in access_counts.items():
        total = counts["solved"] + counts["misses"]
        access_solve_rates[access_key] = {
            "solved": float(counts["solved"]),
            "misses": float(counts["misses"]),
            "raw_rate": round(counts["solved"] / total, 4) if total > 0 else 0.0,
            "smoothed_rate": round(
                _beta_binomial_rate(counts["solved"], counts["misses"]), 4
            ),
        }

    headline_rate = access_solve_rates["headline_only"]["smoothed_rate"]
    body_rate = access_solve_rates["full_body"]["smoothed_rate"]
    long_rate = _beta_binomial_rate(long_counts["solved"], long_counts["misses"])
    short_rate = _beta_binomial_rate(short_counts["solved"], short_counts["misses"])

    observations: List[str] = []
    identified_problems: List[str] = []
    actual_changes: List[str] = []

    avg_solved = (
        sum(p.words_solved for p in puzzle.plays) / float(len(puzzle.plays))
        if puzzle.plays
        else 0.0
    )
    observations.append(
        f"Average solved={avg_solved:.2f}, headline_smoothed={headline_rate:.3f}, "
        f"full_body_smoothed={body_rate:.3f}, long_smoothed={long_rate:.3f}, "
        f"short_smoothed={short_rate:.3f}."
    )

    new_specificity = float(strategy.clue_specificity)
    new_headline_w = float(strategy.headline_accessibility_weight)
    new_body_w = float(strategy.body_info_weight)
    new_min_len = int(strategy.preferred_min_length)
    new_max_len = int(strategy.preferred_max_length)
    new_target_fam = float(strategy.target_familiarity)
    new_topic_weights: Dict[Topic, float] = dict(strategy.topic_weights)

    if not underperforming and not overperforming and puzzle.plays:
        observations.append(
            f"All personas hit target band [{TARGET_SOLVED_MIN}-{TARGET_SOLVED_MAX}]; holding strategy steady."
        )
        actual_changes.append("No parameter changes (all personas in target band).")
    elif puzzle.plays:
        if underperforming:
            identified_problems.append(
                f"Underperforming (<{TARGET_SOLVED_MIN} solved): {', '.join(underperforming)}."
            )
        if overperforming:
            identified_problems.append(
                f"Overperforming (>{TARGET_SOLVED_MAX} solved): {', '.join(overperforming)}."
            )

        if len(underperforming) >= len(overperforming) and underperforming:
            deficit_mag = sum(
                max(0, TARGET_SOLVED_MIN - p.words_solved) for p in puzzle.plays
            ) / float(len(puzzle.plays) * TARGET_SOLVED_MIN)
            delta = LEARNING_RATE * max(0.5, min(1.5, deficit_mag * 2.5))
            candidate_spec = round(_clamp(new_specificity + delta, 0.1, 1.0), 4)
            if candidate_spec == new_specificity and new_specificity >= 1.0:
                actual_changes.append(
                    f"clue_specificity already at maximum ({new_specificity:.4f})."
                )
            else:
                actual_changes.append(
                    f"Increased clue_specificity {strategy.clue_specificity:.4f} -> {candidate_spec:.4f}."
                )
                new_specificity = candidate_spec

            candidate_fam = round(_clamp(new_target_fam + 0.1, 0.3, 0.9), 4)
            if candidate_fam == new_target_fam and new_target_fam >= 0.9:
                actual_changes.append(
                    f"target_familiarity already at maximum ({new_target_fam:.2f})."
                )
            else:
                actual_changes.append(
                    f"Increased target_familiarity {new_target_fam:.2f} -> {candidate_fam:.2f}."
                )
                new_target_fam = candidate_fam

            if headline_rate < body_rate:
                identified_problems.append(
                    "Misses concentrated on out-of-domain (headline-only) words."
                )
                new_headline_w = round(
                    _clamp(new_headline_w + LEARNING_RATE * 0.5, 0.1, 1.0), 4
                )
                new_body_w = round(
                    _clamp(new_body_w - LEARNING_RATE * 0.25, 0.1, 1.0), 4
                )
                actual_changes.append(
                    f"Adjusted accessibility weights headline {strategy.headline_accessibility_weight:.4f} -> "
                    f"{new_headline_w:.4f}, body {strategy.body_info_weight:.4f} -> {new_body_w:.4f}."
                )
            else:
                identified_problems.append(
                    "Misses also occurred on in-domain (full-body) words."
                )
                new_headline_w = round(
                    _clamp(new_headline_w - LEARNING_RATE * 0.25, 0.1, 1.0), 4
                )
                new_body_w = round(
                    _clamp(new_body_w + LEARNING_RATE * 0.5, 0.1, 1.0), 4
                )
                actual_changes.append(
                    f"Adjusted accessibility weights headline {strategy.headline_accessibility_weight:.4f} -> "
                    f"{new_headline_w:.4f}, body {strategy.body_info_weight:.4f} -> {new_body_w:.4f}."
                )

            if (long_counts["misses"] > 0) and (long_rate < short_rate):
                candidate_max = max(new_min_len, 5, new_max_len - 1)
                if candidate_max < new_max_len:
                    actual_changes.append(
                        f"Reduced preferred_max_length {new_max_len} -> {candidate_max} (long words missed more often)."
                    )
                    new_max_len = candidate_max

            # Gently nudge topic weights toward topics with stronger smoothed solve rates
            # when trying to lift underperforming personas into 5-6 solved.
            raw_tw: Dict[Topic, float] = {}
            for topic in CORE_TOPICS:
                rate = topic_solve_rates[topic]["smoothed_rate"]
                raw_tw[topic] = new_topic_weights.get(topic, 1.0 / 3.0) * (
                    1.0 + LEARNING_RATE * (rate - 0.5)
                )
            new_topic_weights = _normalize_core_weights(raw_tw)
            actual_changes.append(
                f"Normalized core topic_weights -> {new_topic_weights}."
            )

        else:
            surplus_mag = sum(
                max(0, p.words_solved - TARGET_SOLVED_MAX) for p in puzzle.plays
            ) / float(len(puzzle.plays) * 2.0)
            delta = LEARNING_RATE * max(0.5, min(1.5, surplus_mag * 2.0))
            candidate_spec = round(_clamp(new_specificity - delta, 0.1, 1.0), 4)
            if candidate_spec == new_specificity and new_specificity <= 0.1:
                actual_changes.append(
                    f"clue_specificity already at minimum ({new_specificity:.4f})."
                )
            else:
                actual_changes.append(
                    f"Decreased clue_specificity {strategy.clue_specificity:.4f} -> {candidate_spec:.4f}."
                )
                new_specificity = candidate_spec

            candidate_fam = round(_clamp(new_target_fam - 0.1, 0.3, 0.9), 4)
            if candidate_fam == new_target_fam and new_target_fam <= 0.3:
                actual_changes.append(
                    f"target_familiarity already at minimum ({new_target_fam:.2f})."
                )
            else:
                actual_changes.append(
                    f"Decreased target_familiarity {new_target_fam:.2f} -> {candidate_fam:.2f}."
                )
                new_target_fam = candidate_fam

            # During overperformance, always shift away from headline-accessible words
            # toward deeper body-grounded facts so puzzles become harder, not easier.
            candidate_hw = round(_clamp(new_headline_w - LEARNING_RATE * 0.5, 0.1, 1.0), 4)
            candidate_bw = round(_clamp(new_body_w + LEARNING_RATE * 0.25, 0.1, 1.0), 4)
            if candidate_hw == new_headline_w and new_headline_w <= 0.1:
                actual_changes.append(
                    f"headline_accessibility_weight already at minimum ({new_headline_w:.4f})."
                )
            else:
                actual_changes.append(
                    f"Adjusted accessibility weights headline {strategy.headline_accessibility_weight:.4f} -> "
                    f"{candidate_hw:.4f}, body {strategy.body_info_weight:.4f} -> {candidate_bw:.4f}."
                )
                new_headline_w = candidate_hw
                new_body_w = candidate_bw

            if long_rate >= 0.6 and new_max_len < MAX_WORD_LENGTH:
                new_max_len = min(MAX_WORD_LENGTH, new_max_len + 1)
                actual_changes.append(
                    f"Increased preferred_max_length {strategy.preferred_max_length} -> {new_max_len}."
                )

            # Gently nudge topic weights toward more challenging core topics (lower smoothed rate).
            raw_tw = {}
            for topic in CORE_TOPICS:
                rate = topic_solve_rates[topic]["smoothed_rate"]
                raw_tw[topic] = new_topic_weights.get(topic, 1.0 / 3.0) * (
                    1.0 + LEARNING_RATE * (0.5 - rate)
                )
            new_topic_weights = _normalize_core_weights(raw_tw)
            actual_changes.append(
                f"Normalized core topic_weights -> {new_topic_weights}."
            )

    new_min_len = max(MIN_WORD_LENGTH, min(new_min_len, new_max_len))

    updated_strategy = StrategyState(
        round_completed=round_num,
        topic_weights=new_topic_weights,
        clue_specificity=new_specificity,
        headline_accessibility_weight=new_headline_w,
        body_info_weight=new_body_w,
        preferred_min_length=new_min_len,
        preferred_max_length=new_max_len,
        target_familiarity=new_target_fam,
        topic_solved_counts=new_topic_solved,
        topic_miss_counts=new_topic_misses,
    )

    log_entry: Dict[str, Any] = {
        "round": round_num,
        "puzzle_id": puzzle.puzzle_id,
        "news_date": puzzle.news_date,
        "persona_results": persona_results,
        "topic_solve_rates": topic_solve_rates,
        "access_solve_rates": access_solve_rates,
        "observations": observations,
        "identified_problems": identified_problems,
        "actual_changes": actual_changes,
        "strategy_before": before_dump,
        "strategy_after": updated_strategy.model_dump(),
    }

    _append_improvement_log(log_entry, log_path=log_path)
    return updated_strategy, log_entry
