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


class GridWorld:
    """A room with a wall segment; arrow taps move a 32 px player one 64 px cell. A HUD
    counter in the top band changes on every press (like a battery), and a reply shows
    two observations later, as in the harness (it lands on the next grid point, whose
    frame is drawn before it)."""
    COLS, ROWS, CELL, X0, Y0 = 20, 12, 64, 160, 116

    def __init__(self, enemies: int = 0):
        self.pos = (10, 6)
        self.walls = {(7, y) for y in range(2, 10)}       # an interior wall
        self.presses = 0
        self.visited = {self.pos}
        self.pending = [None]          # the reply to observation i shows in observation i + 2
        # enemies take a random step on every press, even one that bumps a wall (a turn)
        self.rng = __import__("random").Random(1)
        self.enemies = [(2 + 3 * i, 1 + 2 * i) for i in range(enemies)]
        self.bumped = False
        self.history = [self.pos]      # the player's cell after each arrow press

    def frame(self) -> bytes:
        im = Image.new("RGB", (1600, 1000), (40, 40, 60))
        d = ImageDraw.Draw(im)
        d.text((20, 20), f"Battery: {50 - self.presses}", fill="white")
        for wx, wy in self.walls:
            d.rectangle((self.X0 + wx * 64, self.Y0 + wy * 64, self.X0 + wx * 64 + 63,
                         self.Y0 + wy * 64 + 63), fill=(90, 120, 170))
        for ex, ey in self.enemies:
            d.ellipse((self.X0 + ex * 64 + 12, self.Y0 + ey * 64 + 12, self.X0 + ex * 64 + 51,
                       self.Y0 + ey * 64 + 51), fill=(230, 90, 110))
        if self.bumped:                           # a message in the play area, as games do
            d.text((40, 840), "Ooof! You've run into a wall!", fill="white")
        x, y = self.pos
        d.rectangle((self.X0 + x * 64 + 16, self.Y0 + y * 64 + 16, self.X0 + x * 64 + 47,
                     self.Y0 + y * 64 + 47), fill=(240, 220, 60))
        buf = io.BytesIO()
        im.save(buf, "JPEG")
        return buf.getvalue()

    def apply(self, act):
        if act is None or act.tool != "press_key":
            return
        self.presses += 1
        dx, dy = {"ArrowUp": (0, -1), "ArrowDown": (0, 1), "ArrowLeft": (-1, 0),
                  "ArrowRight": (1, 0)}.get(act.params["key"], (0, 0))
        nx, ny = self.pos[0] + dx, self.pos[1] + dy
        self.bumped = not (0 <= nx < self.COLS and 0 <= ny < self.ROWS and (nx, ny) not in self.walls)
        if not self.bumped:
            self.pos = (nx, ny)
            self.visited.add(self.pos)
        if (dx, dy) != (0, 0):
            self.history.append(self.pos)
        moved = []
        for ex, ey in self.enemies:
            mx, my = self.rng.choice([(0, -1), (0, 1), (-1, 0), (1, 0)])
            ok = 0 <= ex + mx < self.COLS and 0 <= ey + my < self.ROWS
            moved.append((ex + mx, ey + my) if ok else (ex, ey))
        self.enemies = moved

    def step(self, i, last):
        # `last` answered observation i - 1; apply the answer to observation i - 2
        self.apply(self.pending.pop(0))
        self.pending.append(last)
        return self.frame()


def test_grid_exploration():
    _explore(GridWorld())


def test_grid_exploration_with_enemies():
    """Enemies step on every turn and a bump prints a message: only motion along the
    pressed direction may count as our move (the run that hammered a wall for 60 s)."""
    _explore(GridWorld(enemies=4))


def _explore(world):
    info = {"description": "Explore the dungeon.",
            "controls": "Use the arrow keys for one grid step per press.",
            "width": 1600, "height": 1000}
    agent, acts = play(info, world.step, 400)
    taps = [a for a in acts if a.meta.get("kind") == "tap"]
    moves = len(world.visited)
    # dead reckoning matches the true displacement as of the last tap the agent judged
    judged = len(taps) - (agent.g.last_tap is not None)
    (x0, y0), (x, y) = world.history[0], world.history[judged]
    assert agent.g.pos == (x - x0, y - y0), (agent.g.pos, (x - x0, y - y0))
    # self-avoiding: most taps reach a new cell (a random walk revisits far more)
    assert moves >= 0.6 * len(taps), (moves, len(taps))
    assert not [a for a in acts if a.meta.get("phase") == "unstick"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
