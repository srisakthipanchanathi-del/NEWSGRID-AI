"""CLI entry point for NEWSGRID AI training, final generation, and evaluation."""

import argparse
import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple

from agents.creator_agent import CreatorAgent
from agents.judge import evaluate_persona_play, to_public_puzzle
from agents.learning_agent import load_strategy, save_strategy, update_strategy
from agents.player_agent import PlayerAgent, build_persona_context
from config import FINAL_DIR, IMPROVEMENT_LOG_FILE, STRATEGY_FILE, TRAINING_DIR
from crossword.validator import validate_puzzle_file
from evaluation.baseline import run_no_news_baseline
from evaluation.holdout import run_holdout_comparison
from evaluation.metrics import round_summary
from models.contracts import StrategyState
from models.schemas import OfficialPuzzle, PersonaName, PersonaPlay

logger = logging.getLogger(__name__)

PERSONAS: Tuple[PersonaName, ...] = (
    "sports_fan",
    "entertainment_fan",
    "current_affairs_fan",
)

DEFAULT_TRAIN_DATES: List[str] = [
    "2026-12-24",
    "2026-12-25",
    "2026-12-26",
    "2026-12-27",
    "2026-12-28",
]

DEFAULT_FINAL_DATES: List[str] = [
    "2026-12-29",
    "2026-12-30",
    "2026-12-31",
]


def _write_puzzle(puzzle: OfficialPuzzle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(puzzle.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _load_puzzle(path: Path) -> OfficialPuzzle:
    return OfficialPuzzle.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _run_all_personas(
    puzzle: OfficialPuzzle,
    articles: list,
    player: PlayerAgent,
) -> OfficialPuzzle:
    public_puzzle = to_public_puzzle(
        puzzle_id=puzzle.puzzle_id,
        news_date=puzzle.news_date,
        grid=puzzle.grid,
        words=puzzle.words,
    )
    plays: List[PersonaPlay] = []
    for persona in PERSONAS:
        context = build_persona_context(persona, public_puzzle, articles)
        proposed = player.play_persona(context)
        plays.append(evaluate_persona_play(persona, proposed, puzzle.words))
    return puzzle.model_copy(update={"plays": plays})


def _parse_dates(raw: Optional[str], fallback: List[str]) -> List[str]:
    if not raw:
        return list(fallback)
    return [d.strip() for d in raw.split(",") if d.strip()]


def _clear_training_state() -> None:
    if STRATEGY_FILE.exists():
        STRATEGY_FILE.unlink()
    if IMPROVEMENT_LOG_FILE.exists():
        IMPROVEMENT_LOG_FILE.unlink()
    for round_file in TRAINING_DIR.glob("round-*.json"):
        round_file.unlink()
    print("Cleared state/strategy.json, logs/improvement_log.json, and data/training/round-*.json.")


def cmd_train(dates: List[str], use_cache: bool, fresh: bool = False) -> None:
    if fresh:
        _clear_training_state()

    creator = CreatorAgent()
    player = PlayerAgent()
    strategy = load_strategy()
    puzzles: List[OfficialPuzzle] = []

    for round_num, news_date in enumerate(dates, start=1):
        round_path = TRAINING_DIR / f"round-{round_num}.json"
        if round_path.exists():
            print(f"[round {round_num}] Resuming existing {round_path.name}")
            played = _load_puzzle(round_path)
            if played.news_date != news_date:
                raise RuntimeError(
                    f"Resume mismatch for {round_path.name}: file has news_date "
                    f"{played.news_date!r}, expected {news_date!r}. Pass --fresh to reset."
                )
        else:
            print(f"[round {round_num}] Creating & evaluating puzzle for {news_date}...")
            draft, articles = creator.create_puzzle(
                puzzle_id=f"round-{round_num}",
                news_date=news_date,
                strategy=strategy,
                use_cache=use_cache,
            )
            played = _run_all_personas(draft, articles, player)
            _write_puzzle(played, round_path)

        ok, msgs = validate_puzzle_file(round_path)
        status = "PASS" if ok else "FAIL"
        print(f"[round {round_num}] check_puzzle.py: {status}")
        for msg in msgs:
            print(f"  {msg}")
        if not ok:
            raise RuntimeError(
                f"check_puzzle.py failed for {round_path.name}: {'; '.join(msgs)}"
            )

        puzzles.append(played)
        if strategy.round_completed < round_num:
            strategy, log_entry = update_strategy(round_num, played, strategy)
            save_strategy(strategy)
            print(
                f"[round {round_num}] Strategy updated -> specificity={strategy.clue_specificity}, "
                f"weights={strategy.topic_weights}"
            )
            for change in log_entry["actual_changes"]:
                print(f"  change: {change}")
        else:
            print(f"[round {round_num}] Strategy already reflects round {round_num}; skipping update.")

    print("\n=== TRAINING SUMMARY ===")
    print(json.dumps(round_summary(puzzles), indent=2))


def cmd_final(dates: List[str], use_cache: bool) -> None:
    strategy = load_strategy()
    creator = CreatorAgent()
    player = PlayerAgent()
    puzzles: List[OfficialPuzzle] = []

    print(f"Loaded trained strategy (round_completed={strategy.round_completed}).")
    for idx, news_date in enumerate(dates, start=1):
        out_path = FINAL_DIR / f"final-{idx}.json"
        print(f"[final-{idx}] Creating & evaluating puzzle for {news_date}...")
        draft, articles = creator.create_puzzle(
            puzzle_id=f"final-{idx}",
            news_date=news_date,
            strategy=strategy,
            use_cache=use_cache,
        )
        played = _run_all_personas(draft, articles, player)
        _write_puzzle(played, out_path)
        puzzles.append(played)

        ok, msgs = validate_puzzle_file(out_path)
        status = "PASS" if ok else "FAIL"
        print(f"[final-{idx}] {out_path.name} check_puzzle.py: {status}")
        for msg in msgs:
            print(f"  {msg}")
        if not ok:
            raise RuntimeError(
                f"check_puzzle.py failed for {out_path.name}: {'; '.join(msgs)}"
            )

    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(round_summary(puzzles), indent=2))


def cmd_baseline() -> None:
    final_paths = sorted(FINAL_DIR.glob("final-*.json"))
    if not final_paths:
        raise RuntimeError(
            f"No final puzzles found in {FINAL_DIR}. Run `python main.py --mode final` first."
        )
    puzzles = [_load_puzzle(p) for p in final_paths]
    report = run_no_news_baseline(puzzles)
    print("=== NO-NEWS BASELINE COMPARISON ===")
    print(json.dumps(report, indent=2))


def cmd_holdout(dates: List[str], use_cache: bool) -> None:
    trained = load_strategy()
    initial = StrategyState()
    report = run_holdout_comparison(
        news_dates=dates,
        initial_strategy=initial,
        trained_strategy=trained,
        use_cache=use_cache,
    )
    print("=== HOLDOUT STRATEGY COMPARISON ===")
    print(json.dumps(report, indent=2))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="NEWSGRID AI autonomous puzzle pipeline.")
    parser.add_argument(
        "--mode",
        choices=("train", "final", "baseline", "holdout"),
        required=True,
        help="Pipeline mode to execute.",
    )
    parser.add_argument(
        "--dates",
        type=str,
        default=None,
        help="Optional comma-separated YYYY-MM-DD dates overriding defaults.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force fresh fetching and extraction instead of reading cache.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="With --mode train, clear strategy, improvement log, and training rounds first.",
    )
    args = parser.parse_args()
    use_cache = not args.no_cache

    if args.mode == "train":
        cmd_train(
            _parse_dates(args.dates, DEFAULT_TRAIN_DATES),
            use_cache=use_cache,
            fresh=args.fresh,
        )
    elif args.mode == "final":
        cmd_final(_parse_dates(args.dates, DEFAULT_FINAL_DATES), use_cache=use_cache)
    elif args.mode == "baseline":
        cmd_baseline()
    elif args.mode == "holdout":
        cmd_holdout(_parse_dates(args.dates, DEFAULT_FINAL_DATES), use_cache=use_cache)


if __name__ == "__main__":
    main()
