"""The planner layer with a fake model (no GPU needed): python tests/test_planner.py"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "agent"), str(HERE.parent / "data" / "gga")]

import test_agent as T  # noqa: E402
from agent import Agent  # noqa: E402
from planner import Planner, parse_advice  # noqa: E402


class Fake:
    """A model that always gives the same reply, after `delay` seconds."""
    def __init__(self, reply: str, delay: float = 0.0):
        self.reply, self.delay, self.calls = reply, delay, 0

    def generate(self, image, system, user):
        self.calls += 1
        self.last_user = user
        time.sleep(self.delay)
        return self.reply


def wait_for(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


def test_parse_advice():
    a = parse_advice('Sure! {"screen": "menu", "click": [500, 999], "goal": null, "keys": ["Space"], '
                     '"note": "press play"} trailing', 1600, 1000)
    assert a.screen == "menu" and a.click == (800, 999) and a.goal is None and a.keys == ("Space",)
    assert parse_advice("no json here", 100, 100) is None
    a = parse_advice('{"screen": "weird", "click": [5000, -3], "goal": "x"}', 1000, 1000)
    assert a.screen == "other" and a.click == (999, 0) and a.goal is None


def test_never_blocks_and_drops_stale_advice():
    fake = Fake('{"screen": "playing", "goal": [100, 100]}', delay=0.3)
    p = Planner(fake)
    info = {"description": "d", "controls": "c", "width": 640, "height": 640}
    jpeg = T.jpeg()
    t = time.monotonic()
    assert p.submit(jpeg, info) and not p.submit(jpeg, info)   # busy: the second offer is declined
    assert time.monotonic() - t < 0.05                       # submitting never waits for the model
    p.new_game()                                              # the game ends before the model answers
    assert wait_for(lambda: not p.busy)
    assert p.latest()[0] is None                              # its advice belonged to the old game
    assert p.submit(jpeg, info) and wait_for(lambda: p.latest()[0] is not None)
    assert p.latest()[0].goal == (63, 63)                  # 100/999 of 639


def test_goal_pulls_the_grid_walk():
    """With advice to head for the right edge, the explorer ends far to the right."""
    info = {"description": "Explore.", "controls": "Use the arrow keys for one grid step per press.",
            "width": 1600, "height": 1000}

    def run(planner):
        world = T.GridWorld()
        agent = Agent()
        agent.planner = planner
        last = None
        from gga.protocol import Observation, tools
        for i in range(300):
            img = world.step(i, last)
            obs = Observation(image=img, elapsed_s=0.2 * (i + 1), info=info,
                              frames=[(0.2 * (i + 1), img)] * 4, last_action={"ok": True} if i else {})
            last = agent.step(obs, tools(1600, 1000))
            time.sleep(0.001)                                 # let the planner thread answer
        return world

    plain = run(None)
    steered = run(Planner(Fake('{"screen": "playing", "goal": [990, 500], "keys": []}')))
    right = max(x for x, _ in steered.history[-20:])
    assert right >= 18, steered.history[-20:]                 # reached the right edge (20 columns)
    assert right > max(x for x, _ in plain.history[-20:]) or right == 19


def test_menu_click_from_advice():
    """A frozen menu: the advised click is played, in game pixels, before the reflex unstick."""
    fake = Fake('{"screen": "menu", "click": [250, 750], "goal": null, "keys": []}')
    info = {"description": "A game.", "controls": "Click the green button to start.", "width": 800, "height": 600}
    agent = Agent()
    agent.planner = Planner(fake)
    from gga.protocol import Observation, tools
    img = T.jpeg(size=(800, 600))
    clicks = []
    for i in range(30):
        obs = Observation(image=img, elapsed_s=0.2 * (i + 1), info=info, frames=[(0.2 * (i + 1), img)] * 4,
                          last_action={"ok": True} if i else {})
        act = agent.step(obs, tools(800, 600))
        if act.tool == "click" and act.meta.get("phase") == "advice":
            clicks.append((act.params["x"], act.params["y"]))
        time.sleep(0.002)
    assert clicks and clicks[0] == (199, 449), clicks          # 250/999 and 750/999 of 800 x 600


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
