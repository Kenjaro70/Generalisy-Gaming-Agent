# Generalist Gaming Agent

Our entry for the Kaggle competition
[Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent):
one offline agent plays 32 real-time browser games (4 public samples, 28 hidden) from
screen frames and keyboard/mouse input. Each game scores 0–1 against a human baseline.
The private leaderboard uses 16 hidden games, so general behaviour matters more than
the sample games.

## Layout

| Path | What it is |
|---|---|
| `agent/agent.py` | The agent: `Agent.step(obs, tools) -> Action` |
| `local_readers/` | Our score readers for the sample games (the dataset ships none) |
| `scripts/setup.sh` | Downloads the data, builds `.venv`, installs the readers |
| `scripts/play.sh` | Plays sample games locally and prints the scores |
| `scripts/build_notebook.py` | Generates the Kaggle submission notebook from `agent/agent.py` |
| `notebooks/submission/` | The generated notebook and `kernel-metadata.json` |
| `tests/` | Unit tests on saved frames and simulated games: `.venv/bin/python tests/test_agent.py` |
| `tools/` | Diagnostics: Blarglike ground truth logged by a wrapper agent, and a tracker scorer |
| `data/`, `.venv/` | Created by setup, git-ignored |

## Setup

Accept the competition rules on Kaggle first. Then:

```bash
export KAGGLE_API_TOKEN=...      # from kaggle.com/settings (not needed where a proxy injects it)
scripts/setup.sh                 # needs python >= 3.11, curl, unzip
```

## Play locally

```bash
scripts/play.sh off_line 1                            # one game, 1 minute
scripts/play.sh all                                   # all four samples, 10 minutes each
scripts/play.sh all 2 data/gga/submission/agent.py    # the organizers' template, for comparison
```

Each run writes `data/gga/runs/<stamp>_<agent>/` with a video, the final frame and
per-step logs, then prints a score table.

What local scores cover:

- `off_line`, `asteroid_capitalist` and `blarglike` are scored by our readers in
  `local_readers/`. Each reader hooks the game's own score variable.
- `cavebots` is a WebAssembly build and is not scored locally.
- Local builds lack the evaluation's game fixes and fixed seeds. Use local scores to
  compare agents, not to predict the leaderboard.
- Games run on the harness's virtual clock (20 frames per virtual second), so game
  behaviour is the same on a slow machine. A slow CPU only makes runs take longer in
  wall-clock time (`speed` in the table), and a very slow run is cut short (`wall-capped`).
- To analyse a run, log what you need from inside the agent (`Action.meta` lands in
  `steps.jsonl`). The screen recording runs on wall-clock time, so frames cut from it
  don't line up with game time on a slow machine.

## CI

`.github/workflows/tests.yml` runs on every pull request and on pushes to `main`:

1. **Lint:** `pyflakes` catches undefined names, unused variables and broken imports.
2. **Harness:** `scripts/fetch_harness.sh` downloads just the harness files the tests
   import (about 55 KB), using the `KAGGLE_API_TOKEN` repository secret. Add it under
   Settings → Secrets and variables → Actions. The token's account must have accepted
   the competition rules.
3. **Unit tests:** `tests/test_vision.py`, `tests/test_agent.py` and `tests/test_planner.py`.
4. **Notebooks:** it rebuilds both submission notebooks, checks that every cell compiles,
   and fails if the committed notebooks are out of date with `agent/`. The notebook is
   what Kaggle runs, so a stale one would submit old code.

Full game runs (`scripts/play.sh`) stay manual: they need Chromium and take minutes per game.

To run the same checks locally:

```bash
.venv/bin/pyflakes agent scripts tests local_readers tools
for t in tests/test_*.py; do .venv/bin/python $t; done
python scripts/build_notebook.py && python scripts/build_notebook.py --gemma
python tests/check_notebooks.py && git diff --exit-code notebooks/
```

## Submit

```bash
scripts/submit.sh "what changed"   # build, push, wait for the run, submit (1 of 5 daily)
scripts/submit.sh --push-only      # build, push and run only
scripts/submit.sh --status         # list submissions
```

The script calls Kaggle's REST API directly. The `kaggle` CLI checks its token inside the
request body, which a header-injecting proxy cannot fill in.

You can also upload `notebooks/submission/gga-agent.ipynb` by hand. Attach the
competition data and turn internet off. Then **Save & Run All**, and **Submit** from
the version viewer. A score appears about 6 hours later. The baseline needs no GPU.

## Agent design

The current agent is the fast "reflex" layer of a planned two-speed agent:

1. **Brief parsing:** it reads which keys move and act, whether the mouse aims or
   fires, whether moves are one tap per step, and which keys start or restart.
2. **Start and unstick:** an opener tries the start actions. When the screen has been
   frozen for about 2.4 s (a menu, dialog or game over), it cycles restart keys and
   clicks on high-contrast spots.
3. **Play:** short held-input `sequence` programs for real-time games (it replies
   `skip` while one runs), and clicks on salient or moving spots for mouse games.
   Menus are handled by clicking boxed buttons top-first and remembering which key
   restarts the game.
4. **Grid games** (one step per key press) are explored without revisiting cells:
   - It locates its own avatar as the thing that moves along each pressed direction,
     locking on once consecutive moves agree.
   - It judges every tap by whether the avatar moved, waiting for the screen to settle.
   - It dead-reckons a map of visited cells and walls, and always heads for the
     least-visited neighbour.
   - On Blarglike, measured against ground truth (`tools/`), 95% of taps are judged
     correctly, and the locked avatar estimate stays within 30 px of the robot.

The next layer is a vision-language model planner on the Kaggle GPU that steers the
reflex layer through `Agent.plan` and never blocks a step.

## Kaggle submissions

| Date | Notebook | Agent | Public score | Rank |
|---|---|---|---|---|
| 2026-12-01 | `kennethroth/gga-agent` v1 | Reflex v3, CPU only, no model | **0.045** | 883 of 1019 |

For comparison: the top public score was 0.588, and the median team was at 0.187. The
official starters scored 0.093 (Gemma acting directly) and 0.058 (decision model).

The public score is the mean over 16 games, 4 of them the sample games. Our local runs put
the sample games at roughly 0.3 combined. That leaves about 0.03 per hidden game, so the
rule-based agent alone barely registers on unseen games. The Gemma starter, which has the
model choose every action, does about twice as well overall. Understanding the game
matters more on hidden games than fast reflexes.

## Local results

Each sample game was played for 2 minutes (`scripts/play.sh all 2`) on a 4-CPU machine with
no GPU. Scores are 0–1 against the human baseline.

| Game | Organizers' template | Agent v1 | Agent v2 | Agent v3 (grid explorer) |
|---|---|---|---|---|
| asteroid_capitalist | 0.000 (never leaves the menu) | 0.179 | 0.247 | (same as v2) |
| off_line | 0.004 | 0.041 | 0.060 | (same as v2) |
| blarglike | 0.000 | 0.003 | 0.003 | 0.001 |
| cavebots | not scored | not scored (opened Settings) | not scored (in the battle) | (same as v2) |

v3 changed only how grid games are played. On Blarglike it now moves where it means to,
but the score stays near zero: it explores evenly instead of seeking nutrients and
stairs. Knowing what to go for needs an understanding of the game, which is the job
of the planned model layer.

Local builds are not seeded, so scores vary between runs. A full game lasts 10 minutes,
so these 2-minute scores understate a full run on the games that accumulate score.
