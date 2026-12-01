"""Agent behaviour on synthetic screens: python tests/test_agent.py (or pytest)."""
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE.parent / "data" / "gga"
sys.path[:0] = [str(HERE.parent / "agent"), str(DATA)]

from PIL import Image, ImageDraw  # noqa: E402

from agent import Agent, parse_brief  # noqa: E402
from gga.protocol import Observation, tools  # noqa: E402

GAMES = json.loads((DATA / "games.json").read_text())["games"]


def jpeg(box=None, size=(640, 640)) -> bytes:
    im = Image.new("RGB", size, "gray")
    if box:
        ImageDraw.Draw(im).rectangle(box, fill="white")
    buf = io.BytesIO()
    im.save(buf, "JPEG")
    return buf.getvalue()


def play(info, frames_for, steps):
    """Drive one Agent: frames_for(i, last_action) -> jpeg. Returns (agent, actions)."""
    agent, acts, last = Agent(), [], None
    w, h = info["width"], info["height"]
    for i in range(steps):
        img = frames_for(i, last)
        obs = Observation(image=img, elapsed_s=0.2 * (i + 1), info=info,
                          frames=[(0.2 * (i + 1), img)] * 4, last_action={"ok": True} if i else {})
        last = agent.step(obs, tools(w, h))
        acts.append(last)
    return agent, acts


def test_briefs():
    b = parse_brief(GAMES["blarglike"])
    assert b.taps and b.start_keys[0] == "r" and "r" not in b.action_keys
    b = parse_brief(GAMES["cavebots"])
    assert not b.move and b.mouse_play            # arrows only scroll the camera there
    b = parse_brief(GAMES["asteroid_capitalist"])
    assert b.mouse_aim and b.mouse_hold_fire and b.click_start
    assert parse_brief(GAMES["off_line"]).start_keys[0] == "Space"


def test_learns_restart_key():
    """A frozen screen that only Enter unfreezes: try Space, then Enter, then keep Enter."""
    info = dict(GAMES["off_line"], width=640, height=640)
    state = {"moving": 0}

    def frames(i, last):
        if last and last.tool == "press_key" and last.params["key"] == "Enter" \
                and last.meta.get("phase") == "unstick":
            state["moving"] = 8
        state["moving"] = max(0, state["moving"] - 1)
        return jpeg((100 + (i % 2) * 200, 100, 200 + (i % 2) * 200, 200)) if state["moving"] else jpeg()

    agent, acts = play(info, frames, 80)
    keys = [a.params["key"] for a in acts if a.meta.get("phase") == "unstick" and a.tool == "press_key"]
    assert keys[:2] == ["Space", "Enter"], keys
    assert set(keys[2:]) == {"Enter"}, keys
    assert agent.g.good_key == "Enter"


def test_small_moves_are_not_frozen():
    """A grid game whose only change is a small sprite stepping: its layout looks steady, so
    the agent may click around, but must never press a start/restart key (R resets the run)."""
    info = dict(GAMES["blarglike"], width=1600, height=1000)

    def frames(i, last):
        x = 200 + (i % 6) * 32                    # a 32 px player stepping one tile per turn
        return jpeg((x, 500, x + 32, 532), size=(1600, 1000))

    _, acts = play(info, frames, 150)
    unstick = [a for a in acts if a.meta.get("phase") == "unstick"]
    assert not [a for a in unstick if a.tool == "press_key"], unstick
    assert len(unstick) <= 6, len(unstick)       # backs off: 4, 8, 16 s ... between attempts


def test_layout_stuck_without_targets_presses_nothing():
    """A steady, featureless screen that still flickers (never fully frozen): no keys."""
    info = dict(GAMES["blarglike"], width=640, height=640)

    def frames(i, last):                          # a small blinking marker: moving, never "still"
        x = 300 + (i % 2) * 40
        return jpeg((x, 300, x + 20, 320))

    _, acts = play(info, frames, 100)
    assert not [a for a in acts if a.meta.get("phase") == "unstick" and a.tool == "press_key"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
