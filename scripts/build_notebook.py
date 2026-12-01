"""Build the Kaggle submission notebook from agent/agent.py.

    python scripts/build_notebook.py            # CPU reflex agent -> notebooks/submission/
    python scripts/build_notebook.py --gemma    # + Gemma planner on the GPU -> notebooks/gemma/

Output: notebooks/submission/gga-agent.ipynb plus kernel-metadata.json, ready for
`kaggle kernels push -p notebooks/submission` (or upload the .ipynb by hand, attach
the competition data, and turn internet off). The agent file is embedded with
%%writefile, so the notebook needs nothing besides the competition dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


SETUP = """
import os, sys
from pathlib import Path

# The competition dataset holds the harness (gga/) and the inference server (kaggle_evaluation/).
harness = next(Path('/kaggle/input').rglob('gga/protocol.py')).parents[1]
sys.path.insert(0, str(harness))
os.environ.setdefault('GGA_ROOT', str(harness))
print('harness:', harness)
"""

SERVE = """
# Last cell, unconditional: in the competition rerun this plays all 32 games against
# /kaggle/working/agent.py; in a normal run it writes the placeholder submission file.
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer

server = GGAInferenceServer()
server.run()
"""

SMOKE = """
# Sanity check outside the competition rerun: build the agent and answer one fake frame.
if not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    import io, importlib.util
    from PIL import Image
    from gga.protocol import Observation, tools
    spec = importlib.util.spec_from_file_location('agent', '/kaggle/working/agent.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules['agent'] = mod                     # as the inference server does (dataclasses need it)
    spec.loader.exec_module(mod)
    buf = io.BytesIO(); Image.new('RGB', (640, 480), 'black').save(buf, 'JPEG')
    obs = Observation(image=buf.getvalue(), elapsed_s=0.0,
                      info={'description': 'test', 'controls': 'Press Space to start; arrow keys move.',
                            'width': 640, 'height': 480})
    print(mod.Agent().step(obs, tools(640, 480)))
"""


GEMMA_MODEL = "google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2"

GEMMA_SETUP = """
import os, subprocess, sys
from pathlib import Path

harness = next(Path('/kaggle/input').rglob('gga/protocol.py')).parents[1]
kit = next(Path('/kaggle/input').rglob('kit/wheels')).parent
subprocess.run(f'pip install -q --no-index --find-links {kit}/wheels compressed-tensors', shell=True, check=True)

# The test games below need Chromium; the competition rerun plays its games elsewhere.
TEST_PLAY = not os.getenv('KAGGLE_IS_COMPETITION_RERUN')
if TEST_PLAY:
    # The dataset ships no score readers: test games use a copy of the harness package with
    # ours (local_readers/ in the repository); the game files themselves are linked, not copied.
    import shutil
    local = Path('/tmp/gga_local')
    if not local.exists():
        shutil.copytree(harness / 'gga', local / 'gga')
        for name in ('assets', 'games.json'):
            (local / name).symlink_to(harness / name)
        for name, src in READERS.items():
            (local / 'gga' / 'readers' / name).write_text(src)
    harness = local
    subprocess.run(f'cp -r {kit}/browsers /tmp && chmod -R +x /tmp/browsers'
                   f' && dpkg -i {kit}/debs/*.deb > /dev/null 2>&1', shell=True)
    subprocess.run(f'pip install -q --no-index --find-links {kit}/wheels playwright', shell=True, check=True)
    subprocess.Popen(['Xvfb', ':99', '-screen', '0', '1920x1080x24'],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.environ.update(GGA_SEED='0', DISPLAY=':99', PLAYWRIGHT_BROWSERS_PATH='/tmp/browsers')
sys.path.insert(0, str(harness))
os.environ.setdefault('GGA_ROOT', str(harness))
print('harness:', harness)
"""

GEMMA_TEST = """
# Outside the competition rerun: each scored sample game with and without the planner.
if TEST_PLAY:
    import importlib.util, statistics, time
    sys.path.insert(0, '/kaggle/working')
    spec = importlib.util.spec_from_file_location('agent', '/kaggle/working/agent.py')
    mod = importlib.util.module_from_spec(spec); sys.modules['agent'] = mod; spec.loader.exec_module(mod)
    from gga.game import Game

    t = time.time()
    with_model = mod.Agent()                 # loads Gemma (once per process; the server reuses it)
    print(f'agent ready in {time.time() - t:.0f} s, planner: {with_model.planner is not None}')
    reflex = mod.Agent()
    reflex.planner = None

    def play(agent, name, seconds):
        game = Game(name)
        game.initialize({'minutes': seconds / 60})
        tools = game.tools()
        seen, last_at, step_s = [], None, []
        while not game.is_terminal():
            obs = game.get_observation()
            t = time.time()
            act = agent.step(obs, tools)
            step_s.append(time.time() - t)
            game.handle_tool(act.tool, act.params)
            adv = agent.planner.latest()[0] if agent.planner else None
            if adv and adv.at != last_at:
                last_at = adv.at
                seen.append((round(obs.elapsed_s, 1), adv.screen, adv.click, adv.goal, adv.note,
                             round(adv.seconds, 2)))
        game.stop()
        return game.get_score(), game.best_value, step_s, seen

    rows = []
    for name in ('off_line', 'asteroid_capitalist', 'blarglike'):
        for label, agent in (('reflex', reflex), ('gemma', with_model)):
            score, raw, step_s, seen = play(agent, name, TEST_SECONDS)
            rows.append((name, label, score, raw))
            print(f'{name:20} {label:7} score {score} (raw {raw}); step median '
                  f'{1000 * statistics.median(step_s):.1f} ms, max {1000 * max(step_s):.0f} ms'
                  + (f'; {len(seen)} pieces of advice, model median '
                     f'{statistics.median([a[-1] for a in seen]):.2f} s' if seen else ''))
            for a in seen[:6]:
                print('      ', a)
    print()
    for name in ('off_line', 'asteroid_capitalist', 'blarglike'):
        r = {label: score for n, label, score, _ in rows if n == name}
        print(f'{name:20} reflex {r.get(\'reflex\')}  gemma {r.get(\'gemma\')}')
"""


def readers_cell() -> str:
    """READERS: our score reader sources, as a dict for the setup cell."""
    files = {p.name: p.read_text() for p in sorted((ROOT / "local_readers").glob("*.py"))}
    return f"READERS = {files!r}\nTEST_SECONDS = 60\n"


def build(gemma: bool) -> None:
    out = ROOT / "notebooks" / ("gemma" if gemma else "submission")
    slug = "gga-agent-gemma" if gemma else "gga-agent"
    agent_src = (ROOT / "agent" / "agent.py").read_text()
    if gemma:
        cells = [
            md("""
# Generalist Gaming Agent: reflex layer + Gemma planner

The reflex agent (CPU, every 200 ms step) steered by Gemma 4 31B. In a background thread, Gemma reads
the brief and the screen and advises what to click and where to head; no step ever waits for it.
Outside the competition rerun, the test cell plays two sample games and prints Gemma's advice and timings.
Source: `agent/` in the project repository; this notebook is generated by `scripts/build_notebook.py --gemma`.
"""),
            code(readers_cell() + GEMMA_SETUP),
            code("%%writefile /kaggle/working/planner.py\n" + (ROOT / "agent" / "planner.py").read_text()),
            code("%%writefile /kaggle/working/agent.py\n" + agent_src),
            code(GEMMA_TEST),
            code(SERVE),
        ]
    else:
        cells = [
            md("""
# Generalist Gaming Agent: reflex baseline

A CPU-only agent with no model. It reads the game brief for its keys and mouse use, starts and restarts
games by watching for a frozen screen, and plays with short held-input programs.
Source: `agent/agent.py` in the project repository; this notebook is generated by `scripts/build_notebook.py`.
"""),
            code(SETUP),
            code("%%writefile /kaggle/working/agent.py\n" + agent_src),
            code(SMOKE),
            code(SERVE),
        ]
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1))
    meta = {
        "id": f"YOUR_KAGGLE_USERNAME/{slug}",
        "title": "GGA Agent Gemma" if gemma else "GGA Agent",
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": gemma,
        "enable_internet": False,
        "competition_sources": ["generalist-gaming-agent"],
        "dataset_sources": [],
        "kernel_sources": [],
        "model_sources": [GEMMA_MODEL] if gemma else [],
    }
    if gemma:
        meta["machine_shape"] = "NvidiaRtxPro6000"
    meta_path = out / "kernel-metadata.json"
    if meta_path.exists():          # keep the user's id once they have set it
        meta["id"] = json.loads(meta_path.read_text()).get("id", meta["id"])
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out / (slug + '.ipynb')} and kernel-metadata.json")


if __name__ == "__main__":
    import sys
    build(gemma="--gemma" in sys.argv[1:])
