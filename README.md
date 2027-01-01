# NEWSGRID AI

**A two-agent self-improving daily news crossword system.**

NEWSGRID AI implements the dubdub AI Engineer assignment as a **two-agent architecture** containing **exactly two assignment-level agents**:

- **Creator Agent:** Retrieves real news articles from the Guardian Content API, constructs valid 9×9 intersecting 8-word crosswords with a deterministic CSP/backtracking generator, writes grounded leak-free clues with Gemini, evaluates play traces deterministically, and automatically updates its own generation strategy across rounds.
- **Player Agent:** Plays each puzzle through **three fixed, stateless personas** (`sports_fan`, `entertainment_fan`, `current_affairs_fan`) using only the isolated public puzzle and persona-scoped news access.

---

## Two-Agent Architecture & Data Flow

```mermaid
flowchart TB
    API["Guardian Content API\n(Sports / Entertainment / Current Affairs)"] --> NewsMod

    subgraph Creator["Creator Agent (self-improving)"]
        NewsMod["News retrieval and analysis\n(internal module)"]
        WordClue["Word and clue generation\n(internal module)"]
        GridMod["Crossword grid construction\n(internal module)"]
        EvalMod["Deterministic evaluation / judging\n(internal module)"]
        LearnMod["Adaptive strategy learning\n(internal module)"]
        State["state/strategy.json &\nlogs/improvement_log.json"]

        NewsMod --> GridMod
        GridMod --> WordClue
        EvalMod -->|"feedback"| LearnMod
        LearnMod -->|"updated strategy"| State
        State -->|"next puzzle"| NewsMod
        State -->|"next puzzle"| WordClue
    end

    Firewall["Strict Data-Isolation Firewall\n(blank_grid + clues + scoped news only)"]

    subgraph Player["Player Agent (fixed & stateless)"]
        Sports["Sports fan\n(miss limit: 3)"]
        Ent["Entertainment fan\n(miss limit: 4)"]
        CA["Current affairs fan\n(miss limit: 6)"]
    end

    WordClue -->|"OfficialPuzzle\n(answers + sources)"| EvalMod
    WordClue -->|"generated puzzle"| Firewall
    Firewall -->|"PublicPuzzle +\nPersonaContext"| Player
    Player -->|"Attempt[]"| EvalMod
```

**Feedback loop:** Creator Agent generates a puzzle → the isolated **Player Agent** plays it across three fixed personas → the Creator Agent's deterministic evaluation module measures performance against ground-truth answers → feedback flows to the internal learning module → the Creator Agent updates `state/strategy.json` → the updated strategy guides the next puzzle.

- **Strict firewall:** `PublicWordClue` forbids `answer` and `source` (`extra="forbid"`). `PublicPuzzle` rejects any `blank_grid` character outside `{"_", "#"}`. `PersonaContext` enforces that article `body` is `None` unless the article's topic belongs to that persona's full-access set.
- **Fixed and stateless Player Agent:** Player prompts, persona descriptions, and model adapter remain unchanged across every training and evaluation round, with zero memory between calls.

---

## Why Internal Modules Under Two Agents

The assignment requires **two agents**: a **Creator Agent** and a **Player Agent**. Internally, this codebase decomposes the Creator Agent into focused Python modules so each responsibility is easier to maintain, unit-test, and evaluate in isolation.

To be explicit about the boundaries:

- **The Play Judge (`agents/judge.py`)** is a deterministic evaluation module of the Creator Agent, **not** a third agent.
- **The Self-Learning module (`agents/learning_agent.py`)** is the Creator Agent's internal adaptive learning module, **not** a separate assignment-level agent.
- **News Intelligence (`agents/news_agent.py` and `news/`)** is an internal news-processing module of the Creator Agent, **not** an independent agent.
- **The three player personas** (`sports_fan`, `entertainment_fan`, `current_affairs_fan`) are configurations of **one** fixed Player Agent, **not** three separate agents.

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
GUARDIAN_API_KEY=your_guardian_api_key_here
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

> **Note:** Both `--mode train` and `--mode final` accept `--dates YYYY-MM-DD,...` to override default dates and `--no-cache` to bypass `data/cache/`. Pass `--fresh` with `--mode train` to reset `state/strategy.json`, `logs/improvement_log.json`, and `data/training/round-*.json`.

---

## Project Structure

The `agents/` folder groups the two assignment-level agents alongside the Creator Agent's modular internal helpers for clean code organization:

```text
NEWSGRID-AI/
├── config.py                  # Paths, env settings, and assignment constants
├── main.py                    # Single CLI (train, final, baseline, holdout)
├── render.yaml                # Render Static Site configuration for site/
├── models/
│   ├── schemas.py             # Official puzzle schemas (OfficialPuzzle, PersonaPlay, ...)
│   └── contracts.py           # Isolated Creator/Player contracts & StrategyState
├── news/                      # Creator Agent internal news-processing helpers
│   ├── fetcher.py             # Guardian Content API fetcher with date filtering & caching
│   ├── extractor.py           # Gemini grounded central-entity extractor & accent folding
│   └── candidate_selector.py  # Deterministic strategy-weighted topic-balanced ranking
├── crossword/                 # Creator Agent internal puzzle construction helpers
│   ├── validator.py           # Grid run extractor, BFS connectivity, check_puzzle.py wrapper
│   ├── grid_generator.py      # Pure-Python CSP/backtracking 9x9, 8-word generator
│   └── clue_generator.py      # Gemini news-only clue writer with exact anti-leak rewrite loop
├── agents/
│   ├── creator_agent.py       # [Assignment Agent 1] Creator Agent orchestrator & verifier
│   ├── player_agent.py        # [Assignment Agent 2] Fixed stateless Player Agent (3 personas)
│   ├── news_agent.py          # Creator internal module: news retrieval & ranking pipeline
│   ├── judge.py               # Creator internal module: deterministic evaluation & firewall
│   └── learning_agent.py      # Creator internal module: Beta-Binomial strategy learning & log
├── evaluation/
│   ├── metrics.py             # Per-persona & round-over-round metrics
│   ├── baseline.py            # No-news parametric baseline
│   └── holdout.py             # Round-0 vs. trained strategy holdout comparison
├── site/                      # Static web demonstration UI (exported by site/build_data.py)
│   ├── build_data.py          # Exports safe public artifacts into site/data.js
│   ├── data.js                # Pre-exported puzzles, Guardian attribution, and logs
│   └── index.html             # Interactive static frontend (Play Puzzle, Learning Loop, Players & Limits)
└── tests/                     # Fast offline pytest suite
```

---

## Key Design Decisions & Talking Points

- **Two-agent architecture with strict boundaries:** Keeping exactly two assignment-level agents (Creator and Player) matches the specification directly, while decomposing the Creator Agent into testable internal modules avoids a monolithic script and makes every stage independently verifiable.
- **Why deterministic CSP/backtracking beats LLM grid placement:** LLMs routinely miscount indices, introduce conflicting crossings, create accidental 2-letter words, or disconnect components. Enforcing bounds, `#`/border end-caps, perpendicular neighbor isolation, 4-neighbor BFS connectivity, and exact run-extraction in pure Python guarantees valid 9×9, 8-word grids every time.
- **Why strict Pydantic isolation prevents answer leakage:** Instead of relying on prompt discipline alone, `PublicWordClue` sets `extra="forbid"` without `answer` or `source`, `to_public_puzzle()` masks every letter cell to `_`, and `PersonaContext` validates that out-of-domain news items carry `body=None`.
- **Why the Player Agent stays fixed during training:** In a two-agent architecture, if both Creator and Player changed simultaneously, score improvements could reflect a "smarter" or "cooperating" Player rather than better-calibrated puzzles. Fixing the Player Agent's prompts, personas, and model ensures `state/strategy.json` optimizes the Creator Agent honestly toward the `5–6` solved target band.
- **Why Beta-Binomial smoothing is used:** With only 8 words per puzzle and 3 personas, raw solve ratios are noisy. Adding a Beta(2, 2) prior with damped updates (`learning_rate = 0.15`), cumulative topic counts, water-filling core topic weights (floor `0.15`), and a hold-steady rule inside `[5, 6]` prevents oscillation across rounds.
- **Honest limitations of an LLM player vs. a human reader:** Pretrained LLMs carry broad parametric memory that real humans may not have for breaking news or niche topics, and conversely can hallucinate or miss visual wordplay. Because the Player Agent receives all clues in a single call, it also performs one-shot guessing without iteratively using confirmed crossing letters. `evaluation/baseline.py` quantifies that parametric baseline explicitly by running the same Player Agent with `accessible_news=[]`.

---

## Deployment (Static Web Interface)

`render.yaml` deploys the `site/` directory as a **Render Static Site** (`env: static`, `buildCommand: ""`, `staticPublishPath: site`).

- Render hosts **only** the static demonstration interface (`site/index.html` and pre-exported `site/data.js`) containing public puzzles, Guardian attribution metadata, and saved evaluation logs—no API keys, no `.env`, and no cached article bodies.
- All actual news fetching, puzzle generation, persona evaluation, and strategy learning happen in the **Python pipeline (`main.py`)**. The deployed Render website does **not** run live or continuous autonomous agent training.
- After running new pipeline rounds locally, refresh the static bundle with:

```bash
python site/build_data.py
```

---

## Experimental Results

Results below come directly from the saved run artifacts (`logs/improvement_log.json`, `logs/improvement_log_v1.json`, `state/strategy.json`, `data/training/round-*.json`, and `data/final/final-*.json`).

- **v1 baseline log (`logs/improvement_log_v1.json`):** avg `7.20/8`, target-band hits (`5–6`): `3/15` (`20.0%`).
- **v2 trained log (`logs/improvement_log.json`):** avg `5.07/8`, target-band hits (`5–6`): `8/15` (`53.3%`), give-ups: `2/15` (`13.3%`).
- **Final strategy (`state/strategy.json`, after Round 5):** `clue_specificity = 0.525`, `target_familiarity = 0.6`, `headline_accessibility_weight = 0.425`, `body_info_weight = 0.5375`, `preferred_min_length = 4`, `preferred_max_length = 8`, `topic_weights = {"sports": 0.3416, "entertainment": 0.3367, "current_affairs": 0.3217, "other": 0.0}`.

### Training Trajectory (v2, Rounds 1–5)

| Round | Date | Sports Fan | Entertainment Fan | Current Affairs Fan | Avg Solved | Target Band Hits (`5–6`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `2026-12-24` | `6/8` | `7/8` | `6/8` | `6.33` | `2/3` |
| 2 | `2026-12-25` | `4/8` | `5/8` | `5/8` | `4.67` | `2/3` |
| 3 | `2026-12-26` | `7/8` | `5/8` | `5/8` | `5.67` | `2/3` |
| 4 | `2026-12-27` | `6/8` | `7/8` | `5/8` | `6.00` | `2/3` |
| 5 | `2026-12-28` | `2/8` (gave up) | `3/8` (gave up) | `3/8` | `2.67` | `0/3` |

### Final Puzzles (`check_puzzle.py`)

Currently generated unseen-date final puzzles (all `PASS` with `check_puzzle.py`; avg `6.00/8`, `7/9` target-band hits, `0/9` give-ups):

| File | Date | Sports Fan | Entertainment Fan | Current Affairs Fan | `check_puzzle.py` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `data/final/final-1.json` | `2026-12-29` | `7/8` | `6/8` | `7/8` | `PASS` |
| `data/final/final-2.json` | `2026-12-30` | `6/8` | `5/8` | `6/8` | `PASS` |
| `data/final/final-3.json` | `2026-12-31` | `6/8` | `6/8` | `5/8` | `PASS` |


## Live Demo

Try the deployed NEWSGRID-AI crossword experience:

**[Play NEWSGRID-AI](https://newsgrid-ai.onrender.com/)**

The Render deployment hosts the static demonstration interface. The autonomous Python training, puzzle generation, evaluation and learning pipeline runs separately.


> **Submission-date note:** `DEFAULT_FINAL_DATES` in `main.py` has been updated to `["2026-12-31", "2027-01-01", "2027-01-02"]` so the final set can include `2027-01-02` (the day before the January 3 deadline). Do not fabricate future news — re-run `python main.py --mode final`, `python check_puzzle.py data/final/final-*.json`, and `python site/build_data.py` once `2027-01-02` articles are published.

### Baseline & Holdout Comparisons

- **No-news baseline (`--mode baseline`):** *Not run / not saved in repository yet.*
- **Holdout round-0 vs. trained (`--mode holdout`):** *Not run / not saved in repository yet.*
