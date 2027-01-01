"""Pure-Python evaluation metrics for NEWSGRID AI puzzles and training rounds."""

from typing import Any, Dict, List

from config import TARGET_SOLVED_MAX, TARGET_SOLVED_MIN
from models.schemas import OfficialPuzzle


def persona_summary(puzzle: OfficialPuzzle) -> Dict[str, Dict[str, Any]]:
    """Return per-persona solved count, give-up status, and target-band hit."""
    summary: Dict[str, Dict[str, Any]] = {}
    for play in puzzle.plays:
        summary[play.persona] = {
            "words_solved": play.words_solved,
            "gave_up": play.gave_up,
            "attempts": len(play.attempts),
            "in_target_band": TARGET_SOLVED_MIN <= play.words_solved <= TARGET_SOLVED_MAX,
        }
    return summary


def round_summary(puzzles: List[OfficialPuzzle]) -> Dict[str, Any]:
    """Aggregate average solved, target-band hit rate, and round-over-round deltas."""
    if not puzzles:
        return {
            "num_puzzles": 0,
            "avg_solved": 0.0,
            "target_band_hit_rate": 0.0,
            "give_up_count": 0,
            "give_up_rate": 0.0,
            "round_deltas": [],
            "overall_delta": 0.0,
            "per_puzzle": [],
        }

    total_plays = 0
    total_solved = 0
    total_in_band = 0
    total_give_ups = 0
    per_puzzle: List[Dict[str, Any]] = []
    round_deltas: List[float] = []
    prev_avg: float = 0.0

    for idx, puzzle in enumerate(puzzles):
        p_plays = puzzle.plays
        p_avg = (
            sum(p.words_solved for p in p_plays) / float(len(p_plays))
            if p_plays
            else 0.0
        )
        p_hits = sum(
            1 for p in p_plays if TARGET_SOLVED_MIN <= p.words_solved <= TARGET_SOLVED_MAX
        )
        p_give_ups = sum(1 for p in p_plays if p.gave_up)

        delta = round(p_avg - prev_avg, 4) if idx > 0 else 0.0
        round_deltas.append(delta)
        prev_avg = p_avg

        total_plays += len(p_plays)
        total_solved += sum(p.words_solved for p in p_plays)
        total_in_band += p_hits
        total_give_ups += p_give_ups

        per_puzzle.append(
            {
                "puzzle_id": puzzle.puzzle_id,
                "news_date": puzzle.news_date,
                "avg_solved": round(p_avg, 4),
                "delta_from_prev": delta,
                "target_band_hits": p_hits,
                "num_personas": len(p_plays),
                "give_ups": p_give_ups,
                "personas": persona_summary(puzzle),
            }
        )

    overall_delta = (
        round(per_puzzle[-1]["avg_solved"] - per_puzzle[0]["avg_solved"], 4)
        if len(per_puzzle) >= 2
        else 0.0
    )

    return {
        "num_puzzles": len(puzzles),
        "avg_solved": round(total_solved / float(total_plays), 4) if total_plays else 0.0,
        "target_band_hit_rate": round(total_in_band / float(total_plays), 4) if total_plays else 0.0,
        "give_up_count": total_give_ups,
        "give_up_rate": round(total_give_ups / float(total_plays), 4) if total_plays else 0.0,
        "round_deltas": round_deltas,
        "overall_delta": overall_delta,
        "per_puzzle": per_puzzle,
    }
