"""Pure-Python deterministic Judge and public-puzzle projection firewall."""

from typing import Dict, List, Set

from config import PERSONA_MISS_LIMITS
from models.contracts import PublicPuzzle, PublicWordClue
from models.schemas import Attempt, PersonaName, PersonaPlay, PuzzleWord


def to_public_puzzle(
    puzzle_id: str,
    news_date: str,
    grid: List[str],
    words: List[PuzzleWord],
) -> PublicPuzzle:
    """Mask solution letters to '_' and strip answer/source fields for the Player."""
    blank_grid: List[str] = [
        "".join("#" if ch == "#" else "_" for ch in row) for row in grid
    ]
    clues: List[PublicWordClue] = [
        PublicWordClue(
            id=word.id,
            direction=word.direction,
            row=word.row,
            col=word.col,
            length=len(word.answer),
            clue=word.clue,
            topic=word.topic,
        )
        for word in words
    ]
    return PublicPuzzle(
        puzzle_id=puzzle_id,
        news_date=news_date,
        blank_grid=blank_grid,
        clues=clues,
    )


def evaluate_persona_play(
    persona: PersonaName,
    proposed_attempts: List[Attempt],
    words: List[PuzzleWord],
) -> PersonaPlay:
    """Deterministically score a persona's ordered attempts with miss-streak cutoff."""
    answers: Dict[str, str] = {
        word.id: word.answer.strip().upper() for word in words
    }
    miss_limit = PERSONA_MISS_LIMITS[persona]

    recorded_attempts: List[Attempt] = []
    seen_ids: Set[str] = set()
    solved: Set[str] = set()
    streak = 0

    for attempt in proposed_attempts:
        word_id = attempt.word.strip()
        if word_id not in answers or word_id in seen_ids:
            continue

        seen_ids.add(word_id)
        guess = attempt.guess.strip().upper()
        recorded_attempts.append(Attempt(word=word_id, guess=guess))

        if guess == answers[word_id]:
            solved.add(word_id)
            streak = 0
        else:
            streak += 1

        if streak >= miss_limit:
            break

    return PersonaPlay(
        persona=persona,
        attempts=recorded_attempts,
        gave_up=(streak >= miss_limit),
        words_solved=len(solved),
    )
