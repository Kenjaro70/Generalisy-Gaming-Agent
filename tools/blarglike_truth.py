"""The real agent, plus Blarglike's true robot position (yellow pixels) in each step's
meta, for measuring the tracker. Diagnosis only: the agent never sees this.

    scripts/play.sh blarglike 2 tools/blarglike_truth.py
    python3 tools/score_tracker.py            # scores the newest such run
"""
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_spec = importlib.util.spec_from_file_location("real_agent", str(Path(__file__).resolve().parents[1] / "agent" / "agent.py"))
_mod = importlib.util.module_from_spec(_spec)
sys.modules["real_agent"] = _mod
_spec.loader.exec_module(_mod)


def robot(jpeg):
    im = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB")).astype(int)
    ys, xs = np.nonzero((im[..., 0] > 180) & (im[..., 1] > 160) & (im[..., 2] < 110))
    return [round(float(xs.mean())), round(float(ys.mean()))] if len(xs) >= 10 else None


class Agent(_mod.Agent):
    def step(self, obs, tools):
        act = super().step(obs, tools)
        act.meta = dict(act.meta or {}, robot=robot(obs.image))
        return act
