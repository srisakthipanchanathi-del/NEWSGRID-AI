"""Pure-Python CSP / backtracking 9x9 crossword grid generator."""

import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from config import GRID_SIZE, MAX_WORD_LENGTH, MIN_WORD_LENGTH, WORD_COUNT
from crossword.validator import extract_grid_runs, is_grid_connected
from models.contracts import CandidateWord
from models.schemas import Direction

_ANSWER_RE = re.compile(rf"^[A-Z]{{{MIN_WORD_LENGTH},{MAX_WORD_LENGTH}}}$")


@dataclass
class PlacedWord:
    """A single placed word in the generated grid with official 1-indexed coords."""

    id: str
    direction: Direction
    row: int
    col: int
    answer: str
    candidate: CandidateWord


@dataclass
class GeneratedGrid:
    """Complete verified 9x9 crossword grid with numbered word placements."""

    grid: List[str]
    placed_words: List[PlacedWord]
    score: float
    across_count: int
    down_count: int


@dataclass
class _DraftPlacement:
    candidate: CandidateWord
    answer: str
    row: int  # 0-indexed internally
    col: int  # 0-indexed internally
    direction: Direction
    intersections: int


def _empty_board() -> List[List[str]]:
    return [["#" for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]


def _board_to_lines(board: List[List[str]]) -> List[str]:
    return ["".join(row) for row in board]


def _step_vector(direction: Direction) -> Tuple[int, int]:
    return (0, 1) if direction == "across" else (1, 0)


def _in_bounds(r: int, c: int) -> bool:
    return 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE


def _can_place(
    board: List[List[str]],
    word: str,
    r: int,
    c: int,
    direction: Direction,
    require_intersection: bool = True,
) -> Optional[int]:
    """Check strict crossword invariants; return intersection count or None."""
    length = len(word)
    dr, dc = _step_vector(direction)
    pr, pc = dc, dr  # perpendicular vector

    end_r = r + dr * (length - 1)
    end_c = c + dc * (length - 1)
    if not (_in_bounds(r, c) and _in_bounds(end_r, end_c)):
        return None

    # End-caps immediately before start and after end must be '#' or out of bounds.
    before_r, before_c = r - dr, c - dc
    if _in_bounds(before_r, before_c) and board[before_r][before_c] != "#":
        return None

    after_r, after_c = end_r + dr, end_c + dc
    if _in_bounds(after_r, after_c) and board[after_r][after_c] != "#":
        return None

    intersections = 0
    prev_intersected = False

    for idx, ch in enumerate(word):
        cr = r + dr * idx
        cc = c + dc * idx
        existing = board[cr][cc]

        if existing != "#":
            if existing != ch:
                return None
            # Reject parallel overlaps / adjacent double-intersections.
            if prev_intersected:
                return None
            intersections += 1
            prev_intersected = True
        else:
            # Non-intersecting cells must have '#' or border on both perpendicular sides
            # so no accidental 2-letter or extra perpendicular words are created.
            for side in (-1, 1):
                nr = cr + pr * side
                nc = cc + pc * side
                if _in_bounds(nr, nc) and board[nr][nc] != "#":
                    return None
            prev_intersected = False

    if require_intersection and intersections == 0:
        return None

    return intersections


def _apply_placement(
    board: List[List[str]],
    placement: _DraftPlacement,
) -> List[Tuple[int, int]]:
    """Write letters onto ``board`` and return list of newly filled cells."""
    dr, dc = _step_vector(placement.direction)
    changed: List[Tuple[int, int]] = []
    for idx, ch in enumerate(placement.answer):
        r = placement.row + dr * idx
        c = placement.col + dc * idx
        if board[r][c] == "#":
            board[r][c] = ch
            changed.append((r, c))
    return changed


def _undo_placement(board: List[List[str]], changed: List[Tuple[int, int]]) -> None:
    for r, c in changed:
        board[r][c] = "#"


def _find_intersecting_placements(
    board: List[List[str]],
    placed: List[_DraftPlacement],
    candidate: CandidateWord,
) -> List[_DraftPlacement]:
    """Find all legal placements crossing at least one already placed word."""
    word = candidate.answer.upper()
    seen: Set[Tuple[int, int, Direction]] = set()
    options: List[_DraftPlacement] = []

    for existing in placed:
        new_dir: Direction = "down" if existing.direction == "across" else "across"
        edr, edc = _step_vector(existing.direction)
        ndr, ndc = _step_vector(new_dir)

        for e_idx, e_ch in enumerate(existing.answer):
            er = existing.row + edr * e_idx
            ec = existing.col + edc * e_idx

            for w_idx, w_ch in enumerate(word):
                if w_ch != e_ch:
                    continue
                start_r = er - ndr * w_idx
                start_c = ec - ndc * w_idx
                key = (start_r, start_c, new_dir)
                if key in seen:
                    continue
                seen.add(key)

                hits = _can_place(
                    board,
                    word,
                    start_r,
                    start_c,
                    new_dir,
                    require_intersection=True,
                )
                if hits is not None:
                    options.append(
                        _DraftPlacement(
                            candidate=candidate,
                            answer=word,
                            row=start_r,
                            col=start_c,
                            direction=new_dir,
                            intersections=hits,
                        )
                    )

    return options


def _score_layout(placed: List[_DraftPlacement]) -> float:
    """Favor balanced across/down counts, topic diversity, and intersections."""
    across_count = sum(1 for p in placed if p.direction == "across")
    down_count = WORD_COUNT - across_count
    balance_score = 1.0 - (abs(across_count - down_count) / float(WORD_COUNT))

    topic_counts = Counter(p.candidate.topic for p in placed)
    distinct_topics = len(topic_counts)
    core_covered = sum(
        1 for t in ("sports", "entertainment", "current_affairs") if topic_counts[t] > 0
    )
    max_single_topic = max(topic_counts.values())
    diversity_score = (
        0.5 * (core_covered / 3.0)
        + 0.3 * min(1.0, distinct_topics / 3.0)
        + 0.2 * (1.0 - max(0, max_single_topic - 3) / float(WORD_COUNT))
    )

    total_intersections = sum(p.intersections for p in placed)
    connectivity_bonus = min(1.0, total_intersections / float(WORD_COUNT + 2))

    return (
        0.40 * balance_score
        + 0.40 * diversity_score
        + 0.20 * connectivity_bonus
    )


def _finalize_and_verify(
    board: List[List[str]],
    placed: List[_DraftPlacement],
) -> Optional[GeneratedGrid]:
    """Run BFS connectivity and exact run-extraction verification; number words."""
    grid = _board_to_lines(board)
    if not is_grid_connected(grid):
        return None

    runs = extract_grid_runs(grid)
    if len(runs) != WORD_COUNT:
        return None

    by_key: Dict[Tuple[int, int, Direction, str], _DraftPlacement] = {
        (p.row + 1, p.col + 1, p.direction, p.answer): p for p in placed
    }
    if len(by_key) != WORD_COUNT:
        return None

    numbered: List[PlacedWord] = []
    for run in runs:
        key = (
            int(run["row"]),  # type: ignore[arg-type]
            int(run["col"]),  # type: ignore[arg-type]
            str(run["direction"]),  # type: ignore[arg-type]
            str(run["answer"]),
        )
        draft = by_key.get(key)  # type: ignore[arg-type]
        if draft is None:
            return None
        numbered.append(
            PlacedWord(
                id=str(run["id"]),
                direction=draft.direction,
                row=draft.row + 1,
                col=draft.col + 1,
                answer=draft.answer,
                candidate=draft.candidate,
            )
        )

    if len(numbered) != WORD_COUNT:
        return None

    across_count = sum(1 for w in numbered if w.direction == "across")
    down_count = WORD_COUNT - across_count
    return GeneratedGrid(
        grid=grid,
        placed_words=numbered,
        score=_score_layout(placed),
        across_count=across_count,
        down_count=down_count,
    )


def _dedupe_candidates(candidates: List[CandidateWord]) -> List[CandidateWord]:
    best: Dict[str, CandidateWord] = {}
    for cand in candidates:
        answer = cand.answer.strip().upper()
        if not _ANSWER_RE.match(answer):
            continue
        existing = best.get(answer)
        if existing is None or cand.familiarity > existing.familiarity:
            best[answer] = cand.model_copy(update={"answer": answer})
    return list(best.values())


def generate_grid(
    candidates: List[CandidateWord],
    max_restarts: int = 80,
    nodes_per_restart: int = 1200,
    max_solutions: int = 8,
    seed: Optional[int] = 42,
) -> GeneratedGrid:
    """Generate a verified 9x9 crossword grid with exactly 8 intersecting words."""
    pool = _dedupe_candidates(candidates)
    if len(pool) < WORD_COUNT:
        raise RuntimeError(
            f"Need at least {WORD_COUNT} unique valid candidates (3..9 A-Z letters) "
            f"to build a grid, got {len(pool)}."
        )

    rng = random.Random(seed)
    solutions: List[GeneratedGrid] = []
    anchor_rows = (4, 3, 5, 2, 6)

    for restart in range(max_restarts):
        ordered = list(pool)
        if restart == 0:
            ordered.sort(key=lambda c: (-len(c.answer), c.answer))
        else:
            rng.shuffle(ordered)
            # Bias slightly toward longer anchors without overriding target familiarity.
            ordered.sort(
                key=lambda c: -(
                    0.55 * (len(c.answer) / float(MAX_WORD_LENGTH))
                    + 0.45 * rng.random()
                )
            )

        anchor = ordered[restart % len(ordered)]
        anchor_row = anchor_rows[restart % len(anchor_rows)]
        base_col = (GRID_SIZE - len(anchor.answer)) // 2
        anchor_col = max(0, min(GRID_SIZE - len(anchor.answer), base_col))

        board = _empty_board()
        if _can_place(board, anchor.answer, anchor_row, anchor_col, "across", False) is None:
            continue

        anchor_placement = _DraftPlacement(
            candidate=anchor,
            answer=anchor.answer,
            row=anchor_row,
            col=anchor_col,
            direction="across",
            intersections=0,
        )
        _apply_placement(board, anchor_placement)
        placed: List[_DraftPlacement] = [anchor_placement]
        used_answers: Set[str] = {anchor.answer}
        nodes_visited = [0]
        found_this_restart: List[GeneratedGrid] = []

        def backtrack() -> None:
            if found_this_restart or nodes_visited[0] >= nodes_per_restart:
                return
            nodes_visited[0] += 1

            if len(placed) == WORD_COUNT:
                verified = _finalize_and_verify(board, placed)
                if verified is not None:
                    found_this_restart.append(verified)
                return

            across_so_far = sum(1 for p in placed if p.direction == "across")
            down_so_far = len(placed) - across_so_far
            preferred_dir: Direction = "down" if across_so_far >= down_so_far else "across"
            topic_counts = Counter(p.candidate.topic for p in placed)

            options: List[Tuple[float, _DraftPlacement]] = []
            for cand in ordered:
                if cand.answer in used_answers:
                    continue
                for opt in _find_intersecting_placements(board, placed, cand):
                    dir_bonus = 0.25 if opt.direction == preferred_dir else 0.0
                    topic_bonus = 0.30 / (1 + topic_counts[cand.topic])
                    intersect_bonus = 0.25 * opt.intersections
                    noise = 0.05 * rng.random()
                    options.append(
                        (dir_bonus + topic_bonus + intersect_bonus + noise, opt)
                    )

            if not options:
                return

            options.sort(key=lambda item: -item[0])
            # Limit branching factor per node for fast exploration across restarts.
            for _, opt in options[:20]:
                changed = _apply_placement(board, opt)
                placed.append(opt)
                used_answers.add(opt.answer)

                backtrack()

                used_answers.remove(opt.answer)
                placed.pop()
                _undo_placement(board, changed)

                if found_this_restart or nodes_visited[0] >= nodes_per_restart:
                    return

        backtrack()
        if found_this_restart:
            solutions.append(found_this_restart[0])
            if len(solutions) >= max_solutions:
                break

    if not solutions:
        raise RuntimeError(
            f"Failed to generate a valid {WORD_COUNT}-word {GRID_SIZE}x{GRID_SIZE} "
            f"crossword grid within {max_restarts} restarts using {len(pool)} candidates."
        )

    solutions.sort(key=lambda g: -g.score)
    return solutions[0]
