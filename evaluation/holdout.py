"""Holdout evaluation comparing round-0 default vs. trained strategy."""

from typing import Any, Dict, List, Optional, Tuple

from agents.creator_agent import CreatorAgent
from agents.judge import evaluate_persona_play, to_public_puzzle
from agents.player_agent import PlayerAgent, build_persona_context
from evaluation.metrics import round_summary
from models.contracts import StrategyState
from models.schemas import OfficialPuzzle, PersonaName, PersonaPlay

PERSONAS: Tuple[PersonaName, ...] = (
    "sports_fan",
    "entertainment_fan",
    "current_affairs_fan",
)


def _evaluate_puzzle_with_player(
    puzzle: OfficialPuzzle,
    articles: list,
    player: PlayerAgent,
) -> OfficialPuzzle:
    pub = to_public_puzzle(
        puzzle_id=puzzle.puzzle_id,
        news_date=puzzle.news_date,
        grid=puzzle.grid,
        words=puzzle.words,
    )
    plays: List[PersonaPlay] = []
    for persona in PERSONAS:
        ctx = build_persona_context(persona, pub, articles)
        attempts = player.play_persona(ctx)
        plays.append(evaluate_persona_play(persona, attempts, puzzle.words))
    return puzzle.model_copy(update={"plays": plays})


def run_holdout_comparison(
    news_dates: List[str],
    initial_strategy: StrategyState,
    trained_strategy: StrategyState,
    creator_agent: Optional[CreatorAgent] = None,
    player_agent: Optional[PlayerAgent] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Evaluate initial vs. trained strategies on the same unseen news dates."""
    creator = creator_agent or CreatorAgent()
    player = player_agent or PlayerAgent()

    initial_puzzles: List[OfficialPuzzle] = []
    trained_puzzles: List[OfficialPuzzle] = []

    for idx, news_date in enumerate(news_dates, start=1):
        init_puzzle, articles = creator.create_puzzle(
            puzzle_id=f"holdout-init-{idx}",
            news_date=news_date,
            strategy=initial_strategy,
            use_cache=use_cache,
        )
        initial_puzzles.append(_evaluate_puzzle_with_player(init_puzzle, articles, player))

        tr_puzzle, tr_articles = creator.create_puzzle(
            puzzle_id=f"holdout-trained-{idx}",
            news_date=news_date,
            strategy=trained_strategy,
            use_cache=use_cache,
        )
        trained_puzzles.append(_evaluate_puzzle_with_player(tr_puzzle, tr_articles, player))

    init_stats = round_summary(initial_puzzles)
    trained_stats = round_summary(trained_puzzles)

    return {
        "dates": list(news_dates),
        "initial_strategy": init_stats,
        "trained_strategy": trained_stats,
        "comparison": {
            "avg_solved_delta": round(
                trained_stats["avg_solved"] - init_stats["avg_solved"], 4
            ),
            "target_band_hit_rate_delta": round(
                trained_stats["target_band_hit_rate"]
                - init_stats["target_band_hit_rate"],
                4,
            ),
            "give_up_count_delta": (
                trained_stats["give_up_count"] - init_stats["give_up_count"]
            ),
        },
    }
