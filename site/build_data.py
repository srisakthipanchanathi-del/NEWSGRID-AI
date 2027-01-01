"""Export safe public NEWSGRID AI artifacts into site/data.js (no secrets or bodies)."""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (  # noqa: E402
    FINAL_DIR,
    IMPROVEMENT_LOG_FILE,
    PERSONA_FULL_ACCESS_TOPICS,
    PERSONA_MISS_LIMITS,
    STRATEGY_FILE,
    TARGET_SOLVED_MAX,
    TARGET_SOLVED_MIN,
    TRAINING_DIR,
)

OUTPUT_FILE = Path(__file__).resolve().parent / "data.js"
_NUM_RE = re.compile(r"^(\d+)")


def _read_json(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"Warning: skipping unreadable {path}: {exc}")
        return None


def _sort_key_by_number(path: Path) -> Tuple[int, str]:
    match = re.search(r"(\d+)", path.stem)
    return (int(match.group(1)) if match else 9999, path.name)


def _clue_number(word_id: str) -> int:
    match = _NUM_RE.match(word_id)
    return int(match.group(1)) if match else 0


def _sanitize_puzzle(raw: Dict[str, Any], group: str, label: str) -> Dict[str, Any]:
    words_out: List[Dict[str, Any]] = []
    answers_by_id: Dict[str, str] = {}

    for w in raw.get("words", []):
        answer = str(w.get("answer", "")).strip().upper()
        word_id = str(w.get("id", ""))
        answers_by_id[word_id] = answer

        src = w.get("source") or {}
        # Explicitly whitelist attribution fields only — never copy full article bodies.
        safe_source = {
            "title": str(src.get("title", "")),
            "url": str(src.get("url", "")),
            "published_date": str(src.get("published_date", "")),
        }

        words_out.append(
            {
                "id": word_id,
                "number": _clue_number(word_id),
                "direction": str(w.get("direction", "")),
                "row": int(w.get("row", 1)),
                "col": int(w.get("col", 1)),
                "length": len(answer),
                "answer": answer,
                "clue": str(w.get("clue", "")),
                "topic": str(w.get("topic", "other")),
                "source": safe_source,
            }
        )

    plays_out: List[Dict[str, Any]] = []
    for play in raw.get("plays", []):
        persona = str(play.get("persona", ""))
        miss_limit = int(PERSONA_MISS_LIMITS.get(persona, 6))
        streak = 0
        max_streak = 0
        trace: List[Dict[str, Any]] = []

        for att in play.get("attempts", []):
            wid = str(att.get("word", ""))
            guess = str(att.get("guess", "")).strip().upper()
            correct = guess == answers_by_id.get(wid, "")
            if correct:
                streak = 0
            else:
                streak += 1
                max_streak = max(max_streak, streak)

            trace.append(
                {
                    "word": wid,
                    "guess": guess,
                    "correct": correct,
                    "streak_after": streak,
                    "miss_limit": miss_limit,
                }
            )

        plays_out.append(
            {
                "persona": persona,
                "words_solved": int(play.get("words_solved", 0)),
                "gave_up": bool(play.get("gave_up", False)),
                "miss_limit": miss_limit,
                "max_streak": max_streak,
                "attempts": trace,
            }
        )

    return {
        "id": str(raw.get("puzzle_id", label.lower().replace(" ", "-"))),
        "label": label,
        "group": group,
        "news_date": str(raw.get("news_date", "")),
        "grid": [str(row) for row in raw.get("grid", [])],
        "words": words_out,
        "plays": plays_out,
    }


def _collect_puzzles(directory: Path, pattern: str, group: str, prefix: str) -> List[Dict[str, Any]]:
    if not directory.exists():
        return []
    files = sorted(directory.glob(pattern), key=_sort_key_by_number)
    puzzles: List[Dict[str, Any]] = []
    for path in files:
        raw = _read_json(path)
        if not isinstance(raw, dict):
            continue
        match = re.search(r"(\d+)", path.stem)
        num = match.group(1) if match else path.stem
        puzzles.append(_sanitize_puzzle(raw, group=group, label=f"{prefix} {num}"))
    return puzzles


def _sanitize_improvement_log(raw: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    allowed_keys = (
        "round",
        "puzzle_id",
        "news_date",
        "persona_results",
        "topic_solve_rates",
        "access_solve_rates",
        "observations",
        "identified_problems",
        "actual_changes",
        "strategy_before",
        "strategy_after",
    )
    cleaned: List[Dict[str, Any]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        cleaned.append({k: entry[k] for k in allowed_keys if k in entry})
    return cleaned


def build_export() -> Dict[str, Any]:
    final_puzzles = _collect_puzzles(FINAL_DIR, "final-*.json", group="final", prefix="Final")
    training_puzzles = _collect_puzzles(TRAINING_DIR, "round-*.json", group="training", prefix="Round")
    improvement_log = _sanitize_improvement_log(_read_json(IMPROVEMENT_LOG_FILE))
    raw_strategy = _read_json(STRATEGY_FILE)
    strategy = raw_strategy if isinstance(raw_strategy, dict) else None

    personas_meta = {
        persona: {
            "miss_limit": int(PERSONA_MISS_LIMITS[persona]),
            "full_access_topics": sorted(list(PERSONA_FULL_ACCESS_TOPICS[persona])),
            "headline_only_topics": sorted(
                [t for t in ("sports", "entertainment", "current_affairs") if t not in PERSONA_FULL_ACCESS_TOPICS[persona]]
            ),
        }
        for persona in ("sports_fan", "entertainment_fan", "current_affairs_fan")
    }

    return {
        "meta": {
            "target_min": TARGET_SOLVED_MIN,
            "target_max": TARGET_SOLVED_MAX,
            "grid_size": 9,
            "word_count": 8,
            "has_final_puzzles": len(final_puzzles) > 0,
            "has_training_puzzles": len(training_puzzles) > 0,
            "personas": personas_meta,
        },
        "puzzles": final_puzzles + training_puzzles,
        "improvement_log": improvement_log,
        "strategy": strategy,
    }


def main() -> None:
    payload = build_export()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    js_body = (
        "// Auto-generated by site/build_data.py — public artifacts only.\n"
        "// Never includes .env secrets or data/cache/ article bodies.\n"
        f"window.NEWSGRID_DATA = {json.dumps(payload, indent=2, ensure_ascii=False)};\n"
    )
    OUTPUT_FILE.write_text(js_body, encoding="utf-8")

    n_final = sum(1 for p in payload["puzzles"] if p["group"] == "final")
    n_train = sum(1 for p in payload["puzzles"] if p["group"] == "training")
    print(
        f"Wrote {OUTPUT_FILE} | final={n_final}, training={n_train}, "
        f"log_entries={len(payload['improvement_log'])}, "
        f"has_strategy={payload['strategy'] is not None}"
    )


if __name__ == "__main__":
    main()
