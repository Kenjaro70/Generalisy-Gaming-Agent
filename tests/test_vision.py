"""Vision helpers on saved frames: python -m pytest tests (or run this file)."""
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent / "agent"), str(HERE.parent / "data" / "gga")]

from agent import find_buttons  # noqa: E402


def frame(name: str) -> bytes:
    return (HERE / "frames" / name).read_bytes()


def test_play_button_found():
    (x, y), *_ = find_buttons(frame("asteroid_menu.jpg"))
    assert abs(x - 800) < 40 and abs(y - 625) < 30


def test_menu_stack_top_first():
    # PLAY, SETTINGS, CREDITS: equal boxes; PLAY (top) must come first, gaps excluded
    pts = find_buttons(frame("cavebots_menu.jpg"))
    assert [abs(x - 800) < 40 for x, _ in pts] == [True] * len(pts)
    ys = [y for _, y in pts]
    assert 300 < ys[0] < 380 and 420 < ys[1] < 500 and 540 < ys[2] < 620, ys


def test_no_buttons_in_gameplay():
    assert find_buttons(frame("blarglike_play.jpg")) == []


def test_fast_enough():
    t = time.perf_counter()
    for _ in range(5):
        find_buttons(frame("asteroid_menu.jpg"))
    assert (time.perf_counter() - t) / 5 < 0.1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
