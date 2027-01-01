# NEWSGRID AI

A daily news crossword engine whose creator tunes itself from how three simulated players perform.

**Live demo:** [Play NEWSGRID AI](https://newsgrid-ai.onrender.com/)

NEWSGRID AI fetches a day's articles from The Guardian Content API, builds a 9×9 crossword with 8 connected words, writes clues with Gemini, and has three fixed personas solve it. After each training round the creator updates its own strategy. The player never changes.

## Results

| Run | Player runs in the 5–6 target |
| :--- | :---: |
| v1 training (before `target_familiarity`) | 3 / 15 |
| v2 training (final) | `<__>` / 15 |
| 3 final puzzles | 6 / 9 |

**What the creator changed:** In v1, most runs solved too many words. `clue_specificity` hit its `0.1` floor after round 2, and topic weights stayed close to equal, so the creator had little left to adjust. v2 adds `target_familiarity`, which lets it choose less familiar answers when players overperform.

**Did it improve?** Across the 3 held-out final puzzles, **6 of 9** persona runs landed in the 5–6 target band (averaging **6.00 / 8** with news vs. **3.78 / 8** without news, a **+2.22** word news lift), compared with only 3/15 in v1 training. On `final-2`, the no-news solver outperformed the news-informed personas by 1–2 words, showing that pretrained general knowledge can still offset news grounding on some days.

*Rounds use different news days, so a change in score suggests a trend and does not prove improvement.*

## Architecture

```mermaid
flowchart LR
    API["Guardian Content API"] --> News["NewsAgent<br/>fetch, extract, select"]
    News --> Creator["CreatorAgent<br/>grid, clues"]
    Creator --> Official["OfficialPuzzle<br/>answers, sources, clues"]
    Official --> Firewall["Isolation firewall"]
    Firewall -->|"public puzzle + scoped news"| Player["PlayerAgent<br/>3 fixed personas"]
    Player -->|"attempts"| Judge["Deterministic judge"]
    Official -->|"answers"| Judge
    Judge -->|"play records"| Learner["LearningAgent"]
    Learner -->|"StrategyState"| Creator
    Learner --> Logs["improvement_log.json"]
    Official --> Export["site/build_data.py"]
    Logs --> Export
    Export --> Web["Static web UI"]
```

## Personas

| Persona | Full articles | Everything else | Stops after |
| :--- | :--- | :--- | :--- |
| Sports fan | Sports | Headlines only | 3 misses in a row |
| Entertainment fan | Films, music, celebrities | Headlines only | 4 misses in a row |
| Current affairs fan | Politics, business, technology | Headlines only | 6 misses in a row |

## Isolation

- `PublicWordClue` has no `answer` or `source` field and rejects extra fields.
- `to_public_puzzle()` masks every letter in the grid.
- `PersonaContext` rejects article bodies outside the persona's topics.
- The player is not told whether a guess was right.

## Models

| Stage | Model |
| :--- | :--- |
| Clue writing and rewrites | `gemini-3.8-flash` |
| Candidate extraction and personas | `gemini-3.5-flash-lite` |

*`final-3` used `gemini-3.5-flash-lite` for clues because the free Flash daily limit was reached.*

## Setup (macOS)

Requires Python 3.9+, a Gemini API key and a Guardian developer key (non-commercial use).

```bash
git clone [https://github.com/srisakthipanchanathi-del/NEWSGRID-AI.git](https://github.com/srisakthipanchanathi-del/NEWSGRID-AI.git)
cd NEWSGRID-AI

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp -n .env.example .env   # then add your two keys; never commit .env
```

## Run

```bash
# Offline tests (no API key needed)
pytest -v

# All 5 training rounds with one command
python main.py --mode train --fresh

# 3 final puzzles
python main.py --mode final

# Official validator (unmodified)
python check_puzzle.py data/final/final-1.json data/final/final-2.json data/final/final-3.json

# Optional evaluation
python main.py --mode baseline   # compare with a player that gets no news
python main.py --mode holdout    # default vs. trained strategy

# Rebuild and preview the web app
python site/build_data.py
python3 -m http.server 8000 --directory site
```

- `--dates YYYY-MM-DD,...` overrides the default dates in `train` and `final`.
- `--no-cache` ignores `data/cache/`.
- `--fresh` replaces earlier training results. Copy anything you want to keep.
- Reruns can differ because LLM output is not deterministic.
- Free-tier quotas can stop a run. Check your limits in Google AI Studio.

## Project structure

```text
├── config.py                 # Paths, settings, assignment constants
├── main.py                   # CLI: train, final, baseline, holdout
├── check_puzzle.py           # Official validator, unmodified
├── render.yaml               # Render static site config
├── models/                   # Official schemas and isolation contracts
├── news/                     # Fetcher, extractor, candidate selector
├── crossword/                # Validator, grid generator, clue generator
├── agents/                   # News, creator, player, judge, learner
├── evaluation/               # Metrics, baseline, holdout
├── data/training/            # round-1.json to round-5.json
├── data/final/               # final-1.json to final-3.json
├── logs/                     # improvement_log.json (v2), improvement_log_v1.json
├── state/strategy.json       # Strategy after round 5
├── site/                     # Static web app and safe data exporter
└── tests/                    # Offline tests
```

## Design decisions

- **Code places the grid, not the LLM.** A backtracking search checks bounds, crossings, word ends, side neighbours and connectivity. It can fail to find a layout, but an invalid grid is rejected.
- **The player is fixed.** Its prompts, personas and model stay the same, so score changes are not caused by a changing solver. News differences between days still affect scores.
- **Answers must appear in their source.** This is checked in code. It does not prove that every fact in a clue is correct.
- **Damped updates.** Counts are smoothed with a Beta(2, 2) prior, and the strategy holds when all three personas score 5–6. This dampens noise but does not rule out oscillation.
- **Learnable familiarity.** `target_familiarity` (0.3–0.9) moves down when players overperform and up when they underperform.

## Limitations

- The players are language models, not people.
- Each persona guesses in one pass and cannot use crossing letters.
- The model has general knowledge, so it can solve clues without the news.
- The player is shown each clue's topic, which a normal crossword solver may not get.
- Five rounds is a very small sample.

## Web app and attribution

The site is static and needs no API keys. Its export includes puzzle data, training logs and Guardian headline, link and date. It excludes article bodies. Answers are present in the browser, so Check and Reveal are spoiler protection, not security.

News content is attributed to *The Guardian* through its Open Platform.
