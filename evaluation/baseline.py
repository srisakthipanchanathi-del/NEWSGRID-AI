"""No-news baseline runner measuring parametric knowledge vs. news grounding."""

from typing import Any, Dict, List, Optional, Tuple

from agents.judge import evaluate_persona_play, to_public_puzzle
from agents.player_agent import PlayerAgent
from config import PERSONA_MISS_LIMITS
from models.contracts import PersonaContext
from models.schemas import OfficialPuzzle, PersonaName

PERSONAS: Tuple[PersonaName, ...] = (
    "sports_fan",
    "entertainment_fan",
    "current_affairs_fan",
)


def run_no_news_baseline(
    puzzles: List[OfficialPuzzle],
    player_agent: Optional[PlayerAgent] = None,
) -> Dict[str, Any]:
    """Play each puzzle with accessible_news=[] and compare to news-grounded plays."""
    player = player_agent or PlayerAgent()
    per_puzzle: List[Dict[str, Any]] = []

    total_no_news = 0
    total_news = 0
    total_entries = 0

    for puzzle in puzzles:
        public_puzzle = to_public_puzzle(
            puzzle_id=puzzle.puzzle_id,
            news_date=puzzle.news_date,
            grid=puzzle.grid,
            words=puzzle.words,
        )
        news_by_persona = {p.persona: p for p in puzzle.plays}
        persona_comparisons: List[Dict[str, Any]] = []

        for persona in PERSONAS:
            context = PersonaContext(
                persona=persona,
                miss_limit=PERSONA_MISS_LIMITS[persona],
                puzzle=public_puzzle,
                accessible_news=[],
            )
            proposed = player.play_persona(context)
            no_news_play = evaluate_persona_play(persona, proposed, puzzle.words)
            news_play = news_by_persona.get(persona)
            news_solved = news_play.words_solved if news_play is not None else None

            total_no_news += no_news_play.words_solved
            if news_solved is not None:
                total_news += news_solved
                total_entries += 1

            persona_comparisons.append(
                {
                    "persona": persona,
                    "no_news_solved": no_news_play.words_solved,
                    "no_news_gave_up": no_news_play.gave_up,
                    "news_solved": news_solved,
                    "news_gave_up": news_play.gave_up if news_play is not None else None,
                    "delta_news_minus_baseline": (
                        news_solved - no_news_play.words_solved
                        if news_solved is not None
                        else None
                    ),
                }
            )

        per_puzzle.append(
            {
                "puzzle_id": puzzle.puzzle_id,
                "news_date": puzzle.news_date,
                "personas": persona_comparisons,
            }
        )

    num_baseline_plays = len(puzzles) * len(PERSONAS)
    avg_no_news = (
        round(total_no_news / float(num_baseline_plays), 4)
        if num_baseline_plays
        else 0.0
    )
    avg_news = (
        round(total_news / float(total_entries), 4) if total_entries else 0.0
    )

    return {
        "num_puzzles": len(puzzles),
        "avg_no_news_solved": avg_no_news,
        "avg_news_solved": avg_news,
        "avg_news_lift": round(avg_news - avg_no_news, 4) if total_entries else 0.0,
        "per_puzzle": per_puzzle,
    }
