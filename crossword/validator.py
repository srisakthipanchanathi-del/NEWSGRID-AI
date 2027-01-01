"""Grid run extraction, connectivity checking, and official validator wrapper."""

import json
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import Dict, List, Set, Tuple

from config import GRID_SIZE, OFFICIAL_VALIDATOR


def extract_grid_runs(grid: List[str]) -> List[Dict[str, object]]:
    """Extract and number all across/down letter runs matching check_puzzle.py."""
    if len(grid) != GRID_SIZE:
        raise ValueError(f"Expected {GRID_SIZE} grid rows, got {len(grid)}.")
    for idx, row in enumerate(grid, start=1):
        if len(row) != GRID_SIZE:
            raise ValueError(
                f"Grid row {idx} must have length {GRID_SIZE}, got {len(row)}."
            )

    runs: List[Dict[str, object]] = []
    clue_num = 0

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            ch = grid[r][c]
            if ch == "#":
                continue

            starts_across = (c == 0 or grid[r][c - 1] == "#") and (
                c + 1 < GRID_SIZE and grid[r][c + 1] != "#"
            )
            starts_down = (r == 0 or grid[r - 1][c] == "#") and (
                r + 1 < GRID_SIZE and grid[r + 1][c] != "#"
            )

            if not (starts_across or starts_down):
                continue

            clue_num += 1

            if starts_across:
                cc = c
                letters: List[str] = []
                while cc < GRID_SIZE and grid[r][cc] != "#":
                    letters.append(grid[r][cc])
                    cc += 1
                runs.append(
                    {
                        "id": f"{clue_num}A",
                        "number": clue_num,
                        "direction": "across",
                        "row": r + 1,
                        "col": c + 1,
                        "answer": "".join(letters),
                    }
                )

            if starts_down:
                rr = r
                letters = []
                while rr < GRID_SIZE and grid[rr][c] != "#":
                    letters.append(grid[rr][c])
                    rr += 1
                runs.append(
                    {
                        "id": f"{clue_num}D",
                        "number": clue_num,
                        "direction": "down",
                        "row": r + 1,
                        "col": c + 1,
                        "answer": "".join(letters),
                    }
                )

    return runs


def is_grid_connected(grid: List[str]) -> bool:
    """Return True iff all letter cells form a single 4-neighbor connected component."""
    if len(grid) != GRID_SIZE or any(len(row) != GRID_SIZE for row in grid):
        return False

    letter_cells: Set[Tuple[int, int]] = set()
    start: Tuple[int, int] = (-1, -1)
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if grid[r][c] != "#":
                cell = (r, c)
                letter_cells.add(cell)
                if start == (-1, -1):
                    start = cell

    if not letter_cells:
        return False

    visited: Set[Tuple[int, int]] = {start}
    queue: deque = deque([start])

    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            nxt = (nr, nc)
            if nxt in letter_cells and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    return len(visited) == len(letter_cells)


def validate_puzzle_file(puzzle_path: Path) -> Tuple[bool, List[str]]:
    """Invoke the unmodified official check_puzzle.py validator on a JSON file."""
    validator_path = Path(OFFICIAL_VALIDATOR)
    if not validator_path.exists():
        return False, [f"Official validator not found at {validator_path}"]

    result = subprocess.run(
        [sys.executable, str(validator_path), str(puzzle_path)],
        capture_output=True,
        text=True,
    )

    lines: List[str] = []
    for stream in (result.stdout, result.stderr):
        for line in stream.splitlines():
            stripped = line.strip()
            if stripped:
                lines.append(stripped)

    return result.returncode == 0, lines


def validate_puzzle_dict(puzzle_dict: dict) -> Tuple[bool, List[str]]:
    """Write an in-memory puzzle dict to a temp JSON file and run check_puzzle.py."""
    tmp_path: Path
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".json",
        encoding="utf-8",
        delete=False,
    ) as tmp:
        json.dump(puzzle_dict, tmp, indent=2, ensure_ascii=False)
        tmp_path = Path(tmp.name)

    try:
        return validate_puzzle_file(tmp_path)
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass
