# NEWSGRID AI

**An autonomous, self-improving daily news crossword engine.**

NEWSGRID AI fetches verifiable public news via RSS, builds valid 9×9 intersecting 8-word crosswords with a deterministic CSP/backtracking generator, writes grounded leak-free clues with Gemini, evaluates each puzzle with three isolated fixed personas, and tunes puzzle generation parameters across training rounds using Bayesian-smoothed feedback—without ever modifying the Player Agent.

---

## Architecture & Data Flow

```mermaid
flowchart LR
    RSS["Public RSS Feeds\n(Sports / Entertainment / Current Affairs)"] --> News["NewsAgent\n(fetcher -> extractor -> candidate_selector)"]
    News --> Creator["CreatorAgent\n(grid_generator -> clue_generator)"]
    Creator --> Official["OfficialPuzzle\n(answers + sources + clues)"]
    Official --> Firewall["Isolation Firewall\n(to_public_puzzle + build_persona_context)"]
    Firewall -->|"PublicPuzzle +\nscoped news only"| Player["Fixed PlayerAgent\n(stateless, 3 personas)"]
    Player -->|"Attempt[]"| Judge["Deterministic Judge\n(miss-streak cutoff)"]
    Official -->|"Ground truth\nanswers only"| Judge
    Judge -->|"PersonaPlay[]"| Learner["LearningAgent\n(Beta-Binomial smoothing)"]
    Learner -->|"Updated StrategyState\n(state/strategy.json)"| Creator
    Learner --> Logs["logs/improvement_log.json"]
```

- **Strict firewall**: `PublicWordClue` forbids `answer` and `source` (`extra="forbid"`). `PersonaContext` enforces that article `body` is `None` unless the article's topic belongs to that persona's full-access set.
- **Zero player drift**: The `PlayerAgent` prompts, persona descriptions, and model adapter remain fixed across all training and evaluation rounds.

---

## Setup & Commands (macOS)

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure API credentials
cat <<'EOF' > .env
GEMINI_API_KEY=your_api_key_here
PRIMARY_MODEL=gemini-3.8-flash
FAST_MODEL=gemini-3.5-flash-lite
EOF

# 3. Run offline unit tests (no API key required)
pytest -v

# 4. Run 5 autonomous training rounds (saves data/training/round-1..5.json)
python main.py --mode train

# 5. Generate 3 final puzzles on unseen dates (saves data/final/final-1..3.json)
python main.py --mode final

# 6. Validate final puzzles with the unmodified official checker
python check_puzzle.py data/final/final-1.json
python check_puzzle.py data/final/final-2.json
python check_puzzle.py data/final/final-3.json

# 7. Run evaluation benchmarks
python main.py --mode baseline   # no-news vs. news-grounded comparison
python main.py --mode holdout    # round-0 default vs. trained strategy on unseen dates
```

> **Note:** Both `--mode train` and `--mode final` accept `--dates YYYY-MM-DD,...` to override default dates and `--no-cache` to bypass `data/cache/`.

---

## Project Structure

```text
NEWSGRID-AI/
├── config.py                  # Paths, env settings, and assignment constants
├── main.py                    # Single CLI (train, final, baseline, holdout)
├── models/
│   ├── schemas.py             # Official puzzle schemas (OfficialPuzzle, PersonaPlay, ...)
│   └── contracts.py           # Isolated Creator/Player contracts & StrategyState
├── news/
│   ├── fetcher.py             # Public RSS + Google News fetcher with date filtering & caching
│   ├── extractor.py           # Gemini grounded candidate extractor with regex verification
│   └── candidate_selector.py  # Deterministic strategy-weighted topic-balanced ranking
├── crossword/
│   ├── validator.py           # Grid run extractor, BFS connectivity, check_puzzle.py wrapper
│   ├── grid_generator.py      # Pure-Python CSP/backtracking 9x9, 8-word generator
│   └── clue_generator.py      # Gemini clue writer with exact anti-leak rewrite loop
├── agents/
│   ├── news_agent.py          # News pipeline orchestrator
│   ├── creator_agent.py       # Puzzle builder & structural verifier
│   ├── player_agent.py        # Stateless fixed player with pluggable model adapters
│   ├── judge.py               # Public-puzzle projection & deterministic streak evaluator
│   └── learning_agent.py      # Beta-Binomial damped strategy updater & improvement logger
├── evaluation/
│   ├── metrics.py             # Per-persona & round-over-round metrics
│   ├── baseline.py            # No-news parametric baseline
│   └── holdout.py             # Round-0 vs. trained strategy holdout comparison
└── tests/                     # Fast offline pytest suite
```

---

## Key Design Decisions & Talking Points

- **Why deterministic CSP/backtracking beats LLM grid placement:** LLMs routinely miscount indices, introduce conflicting crossings, create accidental 2-letter words, or disconnect components. Enforcing bounds, `#`/border end-caps, perpendicular neighbor isolation, 4-neighbor BFS connectivity, and exact run-extraction in pure Python guarantees valid 9×9, 8-word grids every time.
- **Why strict Pydantic isolation prevents answer leakage:** Instead of relying on prompt discipline alone, `PublicWordClue` sets `extra="forbid"` without `answer` or `source`, `to_public_puzzle()` masks every letter cell to `_`, and `PersonaContext` validates that out-of-domain news items carry `body=None`.
- **Why the Player Agent stays fixed during training:** If both creator and player changed simultaneously, score improvements could reflect a "smarter" or "cooperating" player rather than genuinely better puzzles. Fixing the player prompts and model ensures `state/strategy.json` optimizes puzzle calibration honestly toward the `5–6` solved target band.
- **Why Beta-Binomial smoothing is used:** With only 8 words per puzzle and 3 personas, raw solve ratios are noisy. Adding a Beta(2, 2) prior with damped updates (`learning_rate = 0.15`) and a hold-steady rule inside `[5, 6]` prevents oscillation across rounds.
- **Honest limitations of an LLM player vs. a human reader:** Pretrained LLMs carry broad parametric memory that real humans may not have for breaking news or niche topics, and conversely can hallucinate or miss trivial visual wordplay. `evaluation/baseline.py` quantifies that parametric baseline explicitly by running the same player with `accessible_news=[]`.

---

## Experimental Results

*To be populated after running the live pipeline with `GEMINI_API_KEY` configured.*

### Training Trajectory (Rounds 1–5)

| Round | Date | Sports Fan | Entertainment Fan | Current Affairs Fan | Avg Solved | Target Band Hits (`5–6`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| 2 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| 3 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| 4 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| 5 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

### Final Puzzles (`check_puzzle.py`)

| File | Date | Sports Fan | Entertainment Fan | Current Affairs Fan | `check_puzzle.py` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `data/final/final-1.json` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `data/final/final-2.json` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `data/final/final-3.json` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

### Baseline & Holdout Comparisons

- **No-news baseline (`--mode baseline`):** *TBD*
- **Holdout round-0 vs. trained (`--mode holdout`):** *TBD*
