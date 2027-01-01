"""Creator Agent orchestrating news -> grid -> clues -> validated OfficialPuzzle."""

from typing import List, Optional, Tuple

from agents.news_agent import NewsAgent
from config import GRID_SIZE, PRIMARY_MODEL, WORD_COUNT
from crossword.clue_generator import generate_clues, leaks_answer
from crossword.grid_generator import generate_grid
from crossword.validator import extract_grid_runs, is_grid_connected
from models.contracts import NewsArticle, StrategyState
from models.schemas import OfficialPuzzle, PuzzleWord


class CreatorAgent:
    """Builds structurally verified, grounded OfficialPuzzles from daily news."""

    def __init__(
        self,
        news_agent: Optional[NewsAgent] = None,
        clue_model: str = PRIMARY_MODEL,
        api_key: Optional[str] = None,
        max_restarts: int = 80,
        seed: Optional[int] = 42,
    ) -> None:
        self.news_agent = news_agent or NewsAgent(api_key=api_key)
        self.clue_model = clue_model
        self.api_key = api_key
        self.max_restarts = max_restarts
        self.seed = seed

    def _verify_puzzle_structure(
        self,
        puzzle: OfficialPuzzle,
        expected_date: str,
    ) -> None:
        if len(puzzle.grid) != GRID_SIZE or any(len(r) != GRID_SIZE for r in puzzle.grid):
            raise RuntimeError(f"Puzzle '{puzzle.puzzle_id}' does not have a {GRID_SIZE}x{GRID_SIZE} grid.")
        if len(puzzle.words) != WORD_COUNT:
            raise RuntimeError(f"Puzzle '{puzzle.puzzle_id}' must contain exactly {WORD_COUNT} words.")
        if len({w.answer for w in puzzle.words}) != WORD_COUNT:
            raise RuntimeError(f"Puzzle '{puzzle.puzzle_id}' contains duplicate answer words.")
        if not is_grid_connected(puzzle.grid):
            raise RuntimeError(f"Puzzle '{puzzle.puzzle_id}' grid is not 4-neighbor connected.")

        runs = extract_grid_runs(puzzle.grid)
        if len(runs) != WORD_COUNT:
            raise RuntimeError(
                f"Puzzle '{puzzle.puzzle_id}' has {len(runs)} grid runs, expected {WORD_COUNT}."
            )
        run_tuples = [
            (str(r["id"]), str(r["direction"]), int(r["row"]), int(r["col"]), str(r["answer"]))  # type: ignore[arg-type]
            for r in runs
        ]
        word_tuples = [(w.id, w.direction, w.row, w.col, w.answer) for w in puzzle.words]
        if run_tuples != word_tuples:
            raise RuntimeError(
                f"Puzzle '{puzzle.puzzle_id}' word placements do not match extracted grid runs."
            )

        for word in puzzle.words:
            if leaks_answer(word.answer, word.clue):
                raise RuntimeError(
                    f"Puzzle '{puzzle.puzzle_id}' clue for {word.id} ('{word.answer}') leaks the answer."
                )
            if word.source.published_date != expected_date:
                raise RuntimeError(
                    f"Puzzle '{puzzle.puzzle_id}' word {word.id} source date "
                    f"{word.source.published_date!r} != {expected_date!r}."
                )

    def create_puzzle(
        self,
        puzzle_id: str,
        news_date: str,
        strategy: StrategyState,
        use_cache: bool = True,
    ) -> Tuple[OfficialPuzzle, List[NewsArticle]]:
        """Generate a validated OfficialPuzzle (plays=[]) and return it with its corpus."""
        articles = self.news_agent.get_daily_corpus(
            news_date=news_date,
            use_cache=use_cache,
        )
        candidates = self.news_agent.get_ranked_candidates(
            news_date=news_date,
            strategy=strategy,
            use_cache=use_cache,
            articles=articles,
        )

        generated = generate_grid(
            candidates=candidates,
            max_restarts=self.max_restarts,
            seed=self.seed,
        )
        clues_by_id = generate_clues(
            placed_words=generated.placed_words,
            strategy=strategy,
            model=self.clue_model,
            api_key=self.api_key,
        )

        words: List[PuzzleWord] = []
        for pw in generated.placed_words:
            clue = clues_by_id.get(pw.id, "").strip()
            if not clue:
                raise RuntimeError(
                    f"Missing generated clue for word {pw.id} ('{pw.answer}')."
                )
            words.append(
                PuzzleWord(
                    id=pw.id,
                    direction=pw.direction,
                    row=pw.row,
                    col=pw.col,
                    answer=pw.answer,
                    clue=clue,
                    topic=pw.candidate.topic,
                    source=pw.candidate.source_article,
                )
            )

        puzzle = OfficialPuzzle(
            puzzle_id=puzzle_id,
            news_date=news_date,
            grid=generated.grid,
            words=words,
            plays=[],
        )
        self._verify_puzzle_structure(puzzle, expected_date=news_date)
        return puzzle, articles
