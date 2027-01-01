"""Deterministic, pure-Python candidate scoring and topic-balanced selection."""

import re
from typing import Dict, List, Set, Tuple

from models.contracts import CandidateWord, StrategyState
from models.schemas import Topic

CORE_TOPICS: Tuple[Topic, ...] = ("sports", "entertainment", "current_affairs")


def _in_text(answer: str, text: str) -> bool:
    if not text:
        return False
    return bool(
        re.search(
            rf"(?<![A-Za-z]){re.escape(answer)}(?![A-Za-z])",
            text,
            flags=re.IGNORECASE,
        )
    )


def score_candidate(candidate: CandidateWord, strategy: StrategyState) -> float:
    """Compute a deterministic ranking score for a single CandidateWord."""
    topic_weight = strategy.topic_weights.get(candidate.topic, 0.0)

    length = len(candidate.answer)
    if strategy.preferred_min_length <= length <= strategy.preferred_max_length:
        length_bonus = 1.0
    else:
        distance = min(
            abs(length - strategy.preferred_min_length),
            abs(length - strategy.preferred_max_length),
        )
        length_bonus = max(0.2, 1.0 - 0.25 * distance)

    in_headline = _in_text(candidate.answer, candidate.source_article.title)
    snippet_richness = min(1.0, len(candidate.context_snippet.strip()) / 120.0)
    fit = max(0.0, 1.0 - abs(candidate.familiarity - strategy.target_familiarity))

    accessibility_signal = fit * (1.0 if in_headline else 0.65)
    body_signal = fit * (0.4 + 0.6 * snippet_richness)
    if not in_headline:
        body_signal *= 1.1

    weighted_familiarity = (
        strategy.headline_accessibility_weight * accessibility_signal
        + strategy.body_info_weight * body_signal
    )
    weight_denom = max(
        0.01,
        strategy.headline_accessibility_weight + strategy.body_info_weight,
    )
    normalized_familiarity = weighted_familiarity / weight_denom

    # Combine topic relevance, familiarity signal, and crossword length fitness.
    return (
        0.40 * (topic_weight * 4.0)
        + 0.40 * normalized_familiarity
        + 0.20 * length_bonus
    )


def select_candidates(
    candidates: List[CandidateWord],
    strategy: StrategyState,
    pool_size: int = 28,
    min_per_core_topic: int = 4,
) -> List[CandidateWord]:
    """Rank candidates and return a topic-balanced pool for grid generation."""
    if not candidates:
        return []

    scored: List[Tuple[float, CandidateWord]] = [
        (score_candidate(c, strategy), c) for c in candidates
    ]
    scored.sort(key=lambda pair: (-pair[0], -pair[1].familiarity, pair[1].answer))

    by_topic: Dict[Topic, List[Tuple[float, CandidateWord]]] = {
        "sports": [],
        "entertainment": [],
        "current_affairs": [],
        "other": [],
    }
    for pair in scored:
        by_topic[pair[1].topic].append(pair)

    selected: List[Tuple[float, CandidateWord]] = []
    seen_answers: Set[str] = set()

    # Pass 1: Guarantee balanced coverage across the three core topics via round-robin.
    topic_indices: Dict[Topic, int] = {t: 0 for t in CORE_TOPICS}
    for _ in range(min_per_core_topic):
        if len(selected) >= pool_size:
            break
        progressed = False
        for topic in CORE_TOPICS:
            idx = topic_indices[topic]
            bucket = by_topic[topic]
            if idx < len(bucket) and len(selected) < pool_size:
                pair = bucket[idx]
                topic_indices[topic] = idx + 1
                if pair[1].answer not in seen_answers:
                    selected.append(pair)
                    seen_answers.add(pair[1].answer)
                    progressed = True
        if not progressed:
            break

    # Pass 2: Fill remaining pool slots by highest overall score.
    for pair in scored:
        if len(selected) >= pool_size:
            break
        if pair[1].answer not in seen_answers:
            selected.append(pair)
            seen_answers.add(pair[1].answer)

    selected.sort(key=lambda pair: (-pair[0], -pair[1].familiarity, pair[1].answer))
    return [pair[1] for pair in selected]
