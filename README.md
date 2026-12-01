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
- Local builds lack the evaluation's game fixes and fixed seeds, and a slow CPU renders
  the heavier games below real time (`speed` in the table). Use local scores to
  compare agents, not to predict the leaderboard.

## Submit

```bash
python scripts/build_notebook.py
# set "id" in notebooks/submission/kernel-metadata.json to <your-username>/gga-agent, then:
kaggle kernels push -p notebooks/submission
```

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
   `skip` while one runs), single taps for grid games, and clicks on salient or moving
   spots for mouse games.

The next layer is a vision-language model planner on the Kaggle GPU that steers the
reflex layer through `Agent.plan` and never blocks a step.

## Local results

Each sample game was played for 2 minutes (`scripts/play.sh all 2`) on a 4-CPU machine with
no GPU. Scores are 0–1 against the human baseline.

| Game | Organizers' template | Agent v1 | Agent v2 |
|---|---|---|---|
| asteroid_capitalist | 0.000 (never leaves the menu) | 0.179 | 0.247 |
| off_line | 0.004 | 0.041 | 0.060 |
| blarglike | 0.000 | 0.003 | 0.003 |
| cavebots | not scored | not scored (opened Settings) | not scored (in the battle) |

Local builds are not seeded, so scores vary between runs. A full game lasts 10 minutes,
so these 2-minute scores understate a full run on the games that accumulate score.
