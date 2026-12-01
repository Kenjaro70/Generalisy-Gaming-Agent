"""Generalist Gaming Agent: fast reflex layer (CPU only, no model).

One Agent plays every game. Each step must answer quickly (the game runs at
20 fps with a decision point every 200 ms), so this layer only uses cheap
signals:

* the text brief (obs.info description/controls) -> which keys and mouse
  actions the game uses, whether movement is tap-per-step, how to start;
* frame differences -> is the game moving, did our input change anything,
  are we stuck on a menu / game-over screen;
* local contrast -> candidate spots to click (buttons, units, cells).

Policy: an opener tries the start actions, then a play loop holds movement /
fire inputs as short `sequence` programs (replying `skip` while they run),
and an unstick routine cycles restart keys and clicks whenever the screen has
been frozen for a while.

A slower planner (e.g. a VLM on the Kaggle GPU) can steer it later through
`Agent.plan` (see `Plan`); without one the reflex layer plays alone.
"""
from __future__ import annotations

import hashlib
import io
import os
import random
import re
import sys
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from gga.protocol import NAMED_KEYS, Action, Observation, ToolSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # planner.py sits beside this file
try:
    from planner import make_planner
except Exception:                         # no planner module: the reflex layer plays alone
    make_planner = None

TICK_S = 0.2
SMALL = (160, 100)          # analysis resolution (w, h)
PIX_EPS = 16                # a pixel "changed" if it moved by more than this (0-255)
STILL_PX = 2                # at most this many changed pixels: the frame counts as still
MOVING_PX = 40              # at least this many: clear motion (credits an unstick key)
STUCK_S = 2.4               # still this long while "playing" -> try to unstick
LAYOUT_EPS = 2.0            # coarse layout change (0-255) below which the screen "looks the same"
LAYOUT_STUCK_S = 4.0        # same layout this long (animated menus) -> click buttons
RESTARTS = ("reload", "relaunch")
ARROWS = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
WASD = ("w", "s", "a", "d")


# --------------------------------------------------------------------------- brief parsing
@dataclass
class Brief:
    move: tuple[str, ...] = ()          # up, down, left, right keys
    action_keys: tuple[str, ...] = ()   # other keys the brief names (fire, jump, build...)
    start_keys: tuple[str, ...] = ()    # keys that start / restart the game
    click_start: bool = False           # "click Play" / "click to start"
    mouse_aim: bool = False             # aim with the pointer
    mouse_hold_fire: bool = False       # hold the left button to fire
    mouse_play: bool = False            # the game is played by clicking
    right_click: bool = False
    taps: bool = False                  # one step per key press (grid / turn-based)
    jump_keys: tuple[str, ...] = ()


_KEY_WORDS = {
    "space": "Space", "spacebar": "Space", "enter": "Enter", "return": "Enter",
    "shift": "Shift", "escape": "Escape", "esc": "Escape", "tab": "Tab",
    "ctrl": "Control", "control": "Control",
}


def parse_brief(info: dict) -> Brief:
    text = f"{info.get('description', '')} {info.get('controls', '')}"
    low = text.lower()
    b = Brief()
    move: list[str] = []
    if "arrow" in low:
        move = list(ARROWS)
    elif "wasd" in low:
        move = list(WASD)
    # "left and right arrows" style briefs: keep only the axes mentioned
    if move and re.search(r"(left|right)( and| or|/)( the)? (left|right) arrow", low) \
            and not re.search(r"\bup\b|\bdown\b", low):
        move = move[2:]
    b.move = tuple(move)

    keys: list[str] = []
    for word, name in _KEY_WORDS.items():
        if re.search(rf"\b{word}\b", low):
            keys.append(name)
    # single letters/digits named as keys: "press Q", "Q, W, E or R", "'R'", "the X key"
    for m in re.finditer(r"(?:press(?:ing)?|hit|key|keys|tap|hold)\s+((?:'?[A-Z0-9]'?(?:,\s*|\s+or\s+|\s+and\s+|/)?)+)", text):
        keys += re.findall(r"\b([A-Z0-9])\b", m.group(1))
    keys += re.findall(r"'([A-Z0-9])'", text)
    keys += re.findall(r"\b([A-Z0-9]) key\b", text)
    seen: list[str] = []
    for k in keys:
        k = k.lower() if len(k) == 1 else k
        if k not in seen and k not in b.move and k.upper() not in "WASD" * bool(b.move == WASD):
            seen.append(k)
    b.action_keys = tuple(seen[:6])

    starts: list[str] = []
    for m in re.finditer(r"press(?:ing)?\s+(\w+|'.')\s+(?:to|again)\s+(?:start|begin|restart|play|retry|continue)", low):
        k = m.group(1).strip("'")
        starts.append(_KEY_WORDS.get(k, k if len(k) == 1 else None) or "Space")
    if "any key" in low:
        starts.append("Space")
    b.start_keys = tuple(dict.fromkeys(starts + ["Space", "Enter"]))
    # keys that (re)start the game are not gameplay keys: pressing them mid-run may reset it
    b.action_keys = tuple(k for k in b.action_keys if k not in starts)
    # arrows that only scroll the camera: the game is played with the mouse
    if b.move and re.search(r"(arrow|wasd)[\w ]{0,12}\bscroll", low):
        b.move = ()
    b.click_start = bool(re.search(r"click (the )?(play|start|new game|ok|begin|continue)|click to (start|play|begin)", low))
    b.mouse_aim = bool(re.search(r"\baim\b|mouse to (aim|look|steer|move)|move the mouse", low))
    b.mouse_hold_fire = bool(re.search(r"hold (down )?the (left )?(mouse|button)", low))
    b.right_click = "right-click" in low or "right click" in low
    b.mouse_play = bool(re.search(r"\bclick|\bdrag|\btap\b|mouse", low)) and not b.move
    b.taps = bool(re.search(r"per press|one (grid )?(step|square|tile|cell) per|turn-based|grid step", low))
    b.jump_keys = tuple(k for k in ("Space", "ArrowUp", "w", "z", "x") if
                        re.search(rf"{'space' if k == 'Space' else re.escape(k.lower())}\W+(to )?jump", low))
    return b


# --------------------------------------------------------------------------- vision
def small_gray(jpeg: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(jpeg))
    img.draft("L", SMALL)            # let the JPEG decoder downscale (must precede decoding)
    return np.asarray(img.convert("L").resize(SMALL, Image.BILINEAR), dtype=np.float32)


def diff(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Mean absolute change: how different two images look overall."""
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    return float(np.abs(a - b).mean())


def changed_px(a: np.ndarray | None, b: np.ndarray | None) -> int:
    """How many pixels changed: a small sprite moving one tile still counts, which the
    mean change of a whole frame would wash out."""
    if a is None or b is None or a.shape != b.shape:
        return 0
    return int((np.abs(a - b) > PIX_EPS).sum())


def salient_points(gray: np.ndarray, w: int, h: int, k: int = 8) -> list[tuple[int, int]]:
    """Centres of the highest-contrast cells (buttons, text, units), strongest first."""
    gh, gw = 10, 16
    ch, cw = gray.shape[0] // gh, gray.shape[1] // gw
    cells = gray[:gh * ch, :gw * cw].reshape(gh, ch, gw, cw).std(axis=(1, 3))
    order = np.argsort(cells, axis=None)[::-1]
    out: list[tuple[int, int]] = []
    taken: set[tuple[int, int]] = set()
    for idx in order:
        r, c = divmod(int(idx), gw)
        if cells[r, c] < 8 or any(abs(r - r2) <= 1 and abs(c - c2) <= 1 for r2, c2 in taken):
            continue
        taken.add((r, c))
        x = int((c + 0.5) / gw * w)
        y = int((r + 0.5) / gh * h)
        out.append((clamp(x, w), clamp(y, h)))
        if len(out) >= k:
            break
    return out


def coarse(gray: np.ndarray) -> np.ndarray:
    """The screen's layout: 12x6 block means. Small moving sprites barely change it."""
    gh, gw = 6, 12
    ch, cw = gray.shape[0] // gh, gray.shape[1] // gw
    return gray[:gh * ch, :gw * cw].reshape(gh, ch, gw, cw).mean(axis=(1, 3))


def find_buttons(jpeg: bytes, k: int = 4) -> list[tuple[int, int]]:
    """Centres of boxed buttons: two horizontal edge runs with the same x-extent a
    button's height apart (PLAY / START / OK boxes). Order: the full-size buttons
    top to bottom (menus list PLAY / START first), then smaller boxes by size."""
    img = Image.open(io.BytesIO(jpeg)).convert("L")
    W, H = img.size
    gw = min(W, 800)
    gh = max(2, int(gw * H / W))
    g = np.asarray(img.resize((gw, gh), Image.BILINEAR), dtype=np.int16)
    strong = np.abs(np.diff(g, axis=0)) > 30
    pad = np.zeros((strong.shape[0], 1), dtype=bool)
    edges = np.diff(np.hstack([pad, strong, pad]).astype(np.int8), axis=1)
    segs: list[tuple[int, int, int]] = []
    for r in range(strong.shape[0]):
        starts = np.flatnonzero(edges[r] == 1)
        ends = np.flatnonzero(edges[r] == -1)
        for a, b in zip(starts, ends):
            if 0.06 * gw <= b - a <= 0.6 * gw:
                segs.append((r, int(a), int(b)))
    if len(segs) > 400:                  # a busy screen (text, tiles): not a button screen
        return []
    found: list[tuple[int, int, int]] = []
    for i, (r1, a1, b1) in enumerate(segs):
        for r2, a2, b2 in segs[i + 1:]:
            if r2 - r1 > 0.2 * gh:
                break
            if r2 - r1 >= 0.025 * gh and abs(a1 - a2) <= 4 and abs(b1 - b2) <= 4:
                found.append(((b1 - a1) * (r2 - r1), int((a1 + b1) / 2 / gw * W),
                              int(((r1 + r2) / 2 + 1) / gh * H)))
    found.sort(reverse=True)
    boxes: list[tuple[int, int, int]] = []            # the largest box per spot
    for area, x, y in found:
        if all(abs(x - bx) > W * 0.05 or abs(y - by) > H * 0.05 for _, bx, by in boxes):
            boxes.append((area, x, y))
    if not boxes:
        return []
    big = boxes[0][0] * 0.5                           # gaps between stacked buttons are thin boxes
    ordered = sorted((b for b in boxes if b[0] >= big), key=lambda b: b[2]) + \
        [b for b in boxes if b[0] < big]
    return [(clamp(x, W), clamp(y, H)) for _, x, y in ordered[:k]]


def motion_centroid(a: np.ndarray | None, b: np.ndarray | None, w: int, h: int) -> tuple[int, int] | None:
    if a is None or b is None or a.shape != b.shape:
        return None
    d = np.abs(a - b)
    if d.max() < 20:
        return None
    ys, xs = np.nonzero(d >= max(20, d.max() * 0.5))
    if not len(xs):
        return None
    x = int(xs.mean() / SMALL[0] * w)
    y = int(ys.mean() / SMALL[1] * h)
    return clamp(x, w), clamp(y, h)


def clamp(v: int, size: int) -> int:
    m = max(8, int(size * 0.04))        # stay off the edges (edge-scrolling cameras)
    return max(m, min(size - 1 - m, v))


# --------------------------------------------------------------------------- planner hook
@dataclass
class Plan:
    """What a slow planner may set; the reflex layer reads it every step."""
    move: tuple[str, ...] | None = None      # direction keys to prefer
    hold: tuple[str, ...] = ()               # keys to keep held (fire, run)
    click: tuple[int, int] | None = None     # a target to click next (consumed)
    mode: str | None = None                  # "keys" | "mouse" | "taps"
    goal: tuple[int, int] | None = None      # where the player should head (game pixels)


ADVICE_MAX_AGE_S = 8.0      # older model advice is ignored
GOAL_PULL = 1.5             # how strongly a goal outweighs visit counts in the grid walk


def valid_key(k: str) -> bool:
    return len(k) == 1 and k.isprintable() or k in NAMED_KEYS


# --------------------------------------------------------------------------- the agent
@dataclass
class GameState:
    brief: Brief
    rng: random.Random
    w: int
    h: int
    turn: int = 0
    phase: str = "start"
    queue: list[Action] = field(default_factory=list)
    prev: np.ndarray | None = None
    still_s: float = 0.0
    unsticks: int = 0
    direction: int = 0
    dir_turns: int = 0
    click_i: int = 0
    restarts: int = 0
    layout_ref: np.ndarray | None = None
    layout_s: float = 0.0
    layout_limit: float = LAYOUT_STUCK_S
    screen_tries: dict[bytes, int] = field(default_factory=dict)   # unstick attempts per screen
    good_key: str | None = None      # the key that last got a frozen screen moving
    key_i: int = 0                   # rotation through start/restart keys
    pending_key: str | None = None   # an unstick key whose effect we are waiting to see
    pending_s: float = 0.0
    # grid exploration (tap games): dead-reckoned position, visit counts, bumped walls
    pos: tuple[int, int] = (0, 0)
    visits: dict[tuple[int, int], int] = field(default_factory=dict)
    blocked: dict[tuple[tuple[int, int], int], int] = field(default_factory=dict)
    last_tap: int | None = None
    tap_turn: int = 0
    tap_ref: np.ndarray | None = None
    tap_ref_mid: np.ndarray | None = None
    # the avatar on screen (1/MID_DIV pixel coordinates), once two moves agree on it
    avatar: tuple[float, float] | None = None
    cand: tuple[float, float] | None = None
    cand_links: int = 0              # consecutive moves that agree on the candidate
    step_px: int = 0
    misses: int = 0


KEY_EFFECT_S = 2.4          # motion within this long after an unstick key credits that key
GRID_DELTAS = ((0, -1), (0, 1), (-1, 0), (1, 0))   # up, down, left, right (the order of ARROWS)
HUD_FRAC = 0.08             # top and bottom bands left out of "did we move" (score, battery)
NEW_SCREEN_FRAC = 0.25      # this share of the play area changing at once: a new level/screen


MID_DIV = 4                 # moves are judged at 1/4 resolution (a 32 px tile is 8 px)
MOVE_MIN_PX = 6             # matched pixels for "something moved this way"
TAP_MAX_WAIT = 8            # steps to wait for a tap's move to finish (1.6 s), if never still
CALM_FRAC = 0.015           # locate the avatar only when at most this share of the play
                            # area changed (not during intro animations or level changes)


def mid_gray(jpeg: bytes) -> np.ndarray:
    """The frame at 1/MID_DIV resolution, gray, for locating the avatar."""
    img = Image.open(io.BytesIO(jpeg))
    size = (max(1, img.width // MID_DIV), max(1, img.height // MID_DIV))
    img.draft("L", size)
    img = img.convert("L")
    if img.size != size:
        img = img.resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.int16)


def changed_mask(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pixels that changed between a and b, outside the HUD bands."""
    H = a.shape[0]
    band = int(H * HUD_FRAC)
    changed = np.abs(a - b) > PIX_EPS
    changed[:band] = changed[H - band:] = False
    return changed


def shifted_match(a: np.ndarray, b: np.ndarray, changed: np.ndarray, dx: int, dy: int,
                  k: int) -> np.ndarray:
    """Pixels p (in a's coordinates) whose content moved to p + k*(dx, dy): p changed, its
    new position changed, and a's value at p reappears there in b."""
    H, W = a.shape
    sx, sy = k * dx, k * dy
    src = (slice(max(0, -sy), H - max(0, sy)), slice(max(0, -sx), W - max(0, sx)))
    dst = (slice(max(0, sy), H - max(0, -sy)), slice(max(0, sx), W - max(0, -sx)))
    full = np.zeros_like(changed)
    full[src] = changed[src] & changed[dst] & (np.abs(a[src] - b[dst]) <= PIX_EPS)
    return full


def forward_matches(a: np.ndarray, b: np.ndarray, dx: int, dy: int) -> tuple[int, np.ndarray | None, int]:
    """Where content moved k pixels along (dx, dy) between frames a and b, for the k that
    explains the most pixels: (count, match mask in a's coordinates, k)."""
    H, W = a.shape
    changed = changed_mask(a, b)
    if changed.sum() < MOVE_MIN_PX:
        return 0, None, 0
    best: tuple[int, np.ndarray | None, int] = (0, None, 0)
    for k in range(1, max(4, min(W, H) // 8) + 1):
        m = shifted_match(a, b, changed, dx, dy, k)
        n = int(m.sum())
        if n > best[0]:
            best = (n, m, k)
    return best


def densest_cluster(mask: np.ndarray, block: int) -> tuple[float, float, int] | None:
    """Centre (x, y) and size of the densest clump of True pixels (3x3 blocks)."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    block = max(2, block)
    grid = np.zeros((mask.shape[0] // block + 3, mask.shape[1] // block + 3), dtype=np.int32)
    np.add.at(grid, (ys // block + 1, xs // block + 1), 1)
    near = sum(np.roll(np.roll(grid, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1))
    cy, cx = np.unravel_index(int(near.argmax()), near.shape)
    keep = (np.abs(ys // block + 1 - cy) <= 1) & (np.abs(xs // block + 1 - cx) <= 1)
    return float(xs[keep].mean()), float(ys[keep].mean()), int(keep.sum())


def play_area_size(gray: np.ndarray) -> int:
    band = int(gray.shape[0] * HUD_FRAC)
    return (gray.shape[0] - 2 * band) * gray.shape[1]


def play_area_px(a: np.ndarray | None, b: np.ndarray | None) -> int:
    """Changed pixels outside the HUD bands: counters there change on every key press,
    even a press that bumps a wall."""
    if a is None or b is None:
        return 0
    band = int(a.shape[0] * HUD_FRAC)
    return changed_px(a[band:a.shape[0] - band], b[band:b.shape[0] - band])


def screen_key(layout: np.ndarray) -> bytes:
    """A coarse, quantized fingerprint of the screen, to count attempts per menu."""
    return (layout // 24).astype(np.uint8).tobytes()


class Agent:
    def __init__(self) -> None:
        self.g: GameState | None = None
        self.last_elapsed = float("inf")
        self.plan = Plan()
        self.planner = None
        self._advice_at = None               # the advice already applied
        if make_planner is not None:
            try:
                self.planner = make_planner()
            except Exception as exc:           # no GPU, no weights, a load error: play without it
                print(f"agent: planner unavailable ({type(exc).__name__}: {exc})", flush=True)

    # -- bookkeeping ---------------------------------------------------------
    def _new_game(self, obs: Observation) -> None:
        info = obs.info or {}
        seed = int(hashlib.sha256((info.get("description", "") + info.get("controls", "")).encode())
                   .hexdigest()[:8], 16)
        w, h = int(info.get("width", 1600)), int(info.get("height", 1000))
        self.g = GameState(brief=parse_brief(info), rng=random.Random(seed), w=w, h=h)
        self.plan = Plan()               # the opener is queued on the game's first step
        if self.planner:
            self.planner.new_game()

    def _opener(self, jpeg: bytes | None = None) -> list[Action]:
        g = self.g
        acts: list[Action] = []
        for x, y in (find_buttons(jpeg)[:1] if jpeg else []):
            acts.append(Action("click", {"x": x, "y": y}))
        if g.brief.click_start or g.brief.mouse_play or g.brief.mouse_aim:
            acts.append(Action("click", {"x": g.w // 2, "y": g.h // 2}))
        for k in g.brief.start_keys[:3]:
            acts.append(Action("press_key", {"key": k}))
        if not (g.brief.click_start or g.brief.mouse_play):
            acts.append(Action("click", {"x": g.w // 2, "y": g.h // 2}))
        return acts

    def _unstick_actions(self, gray: np.ndarray, jpeg: bytes, layout: np.ndarray,
                         keys_too: bool) -> list[Action]:
        """Get a menu, dialog or game-over screen moving again.

        A key that restarted the game before is pressed alone first. Otherwise click a
        boxed button (top first; each new attempt on the same screen tries the next
        one) or, without buttons, two high-contrast spots; on a fully frozen screen also
        press a start/restart key: the brief's own first, then the usual ones."""
        g = self.g
        g.unsticks += 1
        if g.pending_key is not None:            # the last key brought no motion: it failed
            self._key_failed()
        if keys_too:
            self._reset_map()                     # a restart begins a fresh map
        if keys_too and g.good_key:
            g.pending_key, g.pending_s = g.good_key, 0.0
            return [Action("press_key", {"key": g.good_key})]
        sk = screen_key(layout)
        tries = g.screen_tries.get(sk, 0)
        g.screen_tries[sk] = tries + 1
        acts: list[Action] = []
        buttons = find_buttons(jpeg)
        if buttons:
            x, y = buttons[tries % len(buttons)]
            acts.append(Action("click", {"x": x, "y": y}))
        else:
            pts = salient_points(gray, g.w, g.h, k=6)
            rotate = tries % max(1, len(pts))
            for x, y in (pts[rotate:] + pts[:rotate])[:2]:
                acts.append(Action("click", {"x": x, "y": y}))
        if keys_too:
            # only on a fully frozen screen: keys pressed while the game moves can reset it.
            # The brief's start/restart keys, then the common ones; never a guessed "r",
            # which resets the level in many games
            keys = list(dict.fromkeys(list(g.brief.start_keys) + ["Space", "Enter"]))
            key = keys[g.key_i % len(keys)]
            g.pending_key, g.pending_s = key, 0.0
            acts.append(Action("press_key", {"key": key}))
        return acts

    def _credit_keys(self, change: int) -> None:
        """Learn which unstick key restarts this game: clear motion soon after it."""
        g = self.g
        if g.pending_key is None:
            return
        g.pending_s += TICK_S
        if change >= MOVING_PX and not g.queue:
            g.good_key, g.pending_key = g.pending_key, None
        elif g.pending_s > KEY_EFFECT_S:
            self._key_failed()

    def _key_failed(self) -> None:
        g = self.g
        if g.good_key == g.pending_key:
            g.good_key = None                     # it stopped working: rotate again
        g.key_i += 1
        g.pending_key = None

    # -- main step -----------------------------------------------------------
    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        la = obs.last_action or {}
        if self.g is None or obs.elapsed_s < self.last_elapsed or (
                obs.elapsed_s == self.last_elapsed and not la):
            self._new_game(obs)
        elif self.g.restarts < 3 and any(d.get("code") in RESTARTS for d in la.get("dropped", []) or []):
            self.g.restarts += 1
            self.g.queue = self._opener(obs.image)
            self.g.phase = "start"
        self.last_elapsed = obs.elapsed_s
        g = self.g
        g.turn += 1

        gray = small_gray(obs.image)
        frames = [small_gray(j) for _, j in (obs.frames or [])[-2:]]
        change = max(changed_px(g.prev, gray), changed_px(*frames) if len(frames) == 2 else 0)
        g.still_s = g.still_s + TICK_S if change <= STILL_PX else 0.0
        mc = motion_centroid(frames[0] if len(frames) == 2 else g.prev, gray, g.w, g.h)
        g.prev = gray
        layout = coarse(gray)
        if g.layout_ref is None or diff(g.layout_ref, layout) >= LAYOUT_EPS:
            if g.layout_ref is not None:
                g.layout_limit = LAYOUT_STUCK_S       # the screen really changed: be eager again
            g.layout_ref, g.layout_s = layout, 0.0
        else:
            g.layout_s += TICK_S
        self._credit_keys(change)
        if g.turn == 1:
            g.queue = self._opener(obs.image)
        self._consult(obs)

        # 1. queued actions (opener, unstick): one per step, then let them show
        if g.queue:
            return self.step_queue()

        # 2. frozen screen -> menu, dialog or game over: try to get going again
        # (sooner once we know the key that restarts this game)
        # (step-by-step games stand still between our moves: never hurry those)
        quick = g.good_key and not g.brief.taps
        frozen = g.still_s >= (STUCK_S / 2 if quick else STUCK_S)
        if frozen or g.layout_s >= g.layout_limit:
            g.phase = "unstick"
            g.queue = self._unstick_actions(gray, obs.image, layout, keys_too=frozen)
            g.still_s = g.layout_s = 0.0
            if not frozen:                        # back off: in-game layouts can be steady too
                g.layout_limit = min(g.layout_limit * 2, 32.0)
            if g.queue:
                return self.step_queue()
            g.phase = "play"

        # 3. a program is still running: let it play on
        if obs.program_left_s > TICK_S * 1.5:
            return Action("skip", {}, {"phase": "play"})

        return self._play(obs, gray, change, mc)

    # -- the slow layer ------------------------------------------------------
    def _context(self) -> str:
        """What the reflex layer knows, for the model's prompt (0-999 coordinates)."""
        g, parts = self.g, []
        if g.avatar is not None:
            x = round(g.avatar[0] * MID_DIV * 999 / max(1, g.w - 1))
            y = round(g.avatar[1] * MID_DIV * 999 / max(1, g.h - 1))
            parts.append(f"The controller tracks the player at ({x}, {y}).")
        if g.still_s >= 1.0:
            parts.append(f"The screen has not changed for {g.still_s:.0f} s.")
        return " ".join(parts)

    def _consult(self, obs: Observation) -> None:
        """Offer this frame to the planner (taken only when it is idle) and fold its newest
        advice into the plan. A menu click is acted on only while the screen is still or
        its layout steady, so a wrong "menu" reading cannot interrupt play."""
        if not self.planner:
            return
        g, b = self.g, self.g.brief
        self.planner.submit(obs.image, obs.info or {}, self._context())
        advice, age = self.planner.latest()
        if advice is None or age > ADVICE_MAX_AGE_S:
            self.plan.goal, self.plan.hold = None, ()
            return
        playing = advice.screen == "playing"
        self.plan.goal = advice.goal if playing else None
        self.plan.hold = tuple(
            k for k in advice.keys
            if valid_key(k) and k not in b.start_keys and k not in b.move
            and k not in ("Escape", "Tab") and not (len(k) > 1 and k[0] == "F" and k[1:].isdigit())
        )[:2] if playing else ()
        if advice.at == self._advice_at:
            return
        self._advice_at = advice.at                # new advice: its click is used once
        if advice.click is None:
            return
        if not playing and (g.still_s >= 0.4 or g.layout_s >= 1.0):
            x, y = advice.click
            g.queue = [Action("click", {"x": clamp(x, g.w), "y": clamp(y, g.h)})] + g.queue
            g.phase = "advice"
        elif playing and (b.mouse_play or b.click_start or not b.move):
            self.plan.click = advice.click

    def step_queue(self) -> Action:
        """One queued action per step, so each one's effect shows before the next."""
        g = self.g
        act = g.queue.pop(0)
        act.meta = {"phase": g.phase}
        if not g.queue:
            g.phase = "play"
            g.still_s = 0.0
        return act

    # -- grid exploration ----------------------------------------------------
    def _reset_map(self) -> None:
        g = self.g
        g.pos, g.visits, g.blocked, g.last_tap = (0, 0), {}, {}, None
        g.avatar = g.cand = None
        g.misses = g.cand_links = 0

    def _judge_tap(self, cur_mid: np.ndarray, dx: int, dy: int) -> bool:
        """Did our tap move us? Only motion along the pressed direction counts, and once
        the avatar is located, only near it: enemies that step on every turn, and
        messages such as "you ran into a wall", must not count as our move."""
        g = self.g
        a, b = g.tap_ref_mid, cur_mid
        if a is None or a.shape != b.shape:
            return False
        if g.avatar is not None and g.step_px:
            if self._avatar_moved(a, b, dx, dy):
                g.misses = 0
                return True
            # a bump. Many in a row: maybe we lost the avatar, so find it again
            g.misses += 1
            if g.misses >= 6:
                g.avatar = g.cand = None
                g.misses = g.cand_links = 0
            return False
        n, m, k = forward_matches(a, b, dx, dy)
        if m is None:
            return False
        if self._scrolled(a, b, dx, dy):
            return True
        c = densest_cluster(m, k)
        if c is None or c[2] < MOVE_MIN_PX:
            return False
        calm = changed_mask(a, b).sum() <= CALM_FRAC * play_area_size(a)
        dest = (c[0] + k * dx, c[1] + k * dy)
        if not calm:
            g.cand, g.cand_links = None, 0
            return True                          # a busy screen: no better guess than "moved"
        if g.cand is None:
            g.cand, g.cand_links = dest, 0       # a first trail to follow
            return True
        if abs(c[0] - g.cand[0]) <= 2 * k + 2 and abs(c[1] - g.cand[1]) <= 2 * k + 2:
            g.cand, g.cand_links = dest, g.cand_links + 1
            # three moves in a row agree: this is us (two, after a restart, when the step
            # matches the one we locked on before: the tile size has not changed)
            known = g.step_px and abs(k - g.step_px) <= 2
            if g.cand_links >= (1 if known else 2):
                g.avatar, g.step_px = dest, k
            return True
        # motion off the trail (a flower, an enemy) is not ours: count a bump, so a wall
        # gets marked instead of being pushed forever; follow the new trail from here
        g.cand, g.cand_links = dest, 0
        return False

    def _avatar_moved(self, a: np.ndarray, b: np.ndarray, dx: int, dy: int) -> bool:
        """Did the located avatar step along (dx, dy)? Its moved pixels sit at its old
        position: look there (half a step around it) for shifts up to a step, then a
        little wider; accept the nearest clump. Anything further is a neighbour."""
        g = self.g
        ax, ay = g.avatar
        s = g.step_px
        changed = changed_mask(a, b)
        ys_all, xs_all = np.nonzero(changed)
        if len(ys_all) < MOVE_MIN_PX:
            return False
        for r in (max(s // 2, 4), max(s, 6)):
            if not ((np.abs(xs_all - ax) <= r) & (np.abs(ys_all - ay) <= r)).sum():
                continue
            best_n, best_k, best_c = 0, 0, (ax, ay)
            for k in range(max(1, s // 3), s + 3):
                ys, xs = np.nonzero(shifted_match(a, b, changed, dx, dy, k))
                near = (np.abs(xs - ax) <= r) & (np.abs(ys - ay) <= r)
                if near.sum() > best_n:
                    best_n, best_k = int(near.sum()), k
                    best_c = (float(xs[near].mean()), float(ys[near].mean()))
            if best_n >= MOVE_MIN_PX:
                # a whole step from a blend of the estimate and what we saw (neighbours
                # can pull a centroid; the estimate alone drifts)
                sx, sy = (ax + best_c[0]) / 2, (ay + best_c[1]) / 2
                g.avatar = (sx + s * dx, sy + s * dy)
                return True
        return self._scrolled(a, b, dx, dy)

    def _scrolled(self, a: np.ndarray, b: np.ndarray, dx: int, dy: int) -> bool:
        """A camera that follows the avatar: the world shifts the other way, widely."""
        n, _, _ = forward_matches(a, b, -dx, -dy)
        return n >= 0.1 * play_area_size(a)

    def _tap_explore(self, gray: np.ndarray, jpeg: bytes, move: tuple[str, ...],
                     change: int) -> Action:
        """Self-avoiding exploration for step-per-press games.

        Dead reckoning: a tap that moved the avatar (see _judge_tap) moved us one cell;
        one that did not bumped a wall. Each tap heads for the least visited neighbour
        (ties: keep going straight). After a tap, wait until the screen is still again
        (at least two steps: a reply shows one grid point after the one it lands on;
        at most TAP_MAX_WAIT) and judge the whole move then. Pressing again sooner
        queues presses in some games and is ignored mid-animation in others."""
        g, b, rng = self.g, self.g.brief, self.g.rng
        deltas = GRID_DELTAS[:len(move)] if len(move) == 4 else ((-1, 0), (1, 0))
        cur_mid = mid_gray(jpeg)
        if g.last_tap is not None:
            waited = g.turn - g.tap_turn
            if waited < 2 or (change > STILL_PX and waited < TAP_MAX_WAIT):
                return Action("skip", {}, {"phase": "play", "kind": "tap-wait"})
            d = g.last_tap
            if play_area_px(g.tap_ref, gray) >= NEW_SCREEN_FRAC * play_area_size(gray):
                self._reset_map()                 # a new level or screen: a fresh map
            elif self._judge_tap(cur_mid, *deltas[d]):
                g.pos = (g.pos[0] + deltas[d][0], g.pos[1] + deltas[d][1])
                g.layout_s = 0.0                  # the game answers our moves: not a menu
            else:
                g.blocked[(g.pos, d)] = g.blocked.get((g.pos, d), 0) + 1
            g.last_tap = None
        g.visits[g.pos] = g.visits.get(g.pos, 0) + 1
        if b.action_keys and rng.random() < 0.03:  # now and then try the game's other keys
            return Action("press_key", {"key": rng.choice(b.action_keys), "hold_ms": 60},
                          {"phase": "play", "kind": "tap-key"})
        # a bump can be a tap the game ignored (mid-animation): a wall needs two
        options = [d for d in range(len(deltas)) if g.blocked.get((g.pos, d), 0) < 2] \
            or list(range(len(deltas)))

        # the planner's goal pulls the walk toward it (needs the avatar's screen position)
        pull = None
        if self.plan.goal and g.avatar is not None:
            vx = self.plan.goal[0] - g.avatar[0] * MID_DIV
            vy = self.plan.goal[1] - g.avatar[1] * MID_DIV
            dist = (vx * vx + vy * vy) ** 0.5
            if dist > max(g.step_px, 4) * MID_DIV / 2:   # not there yet
                pull = (vx / dist, vy / dist)

        def cost(d: int) -> float:
            nxt = (g.pos[0] + deltas[d][0], g.pos[1] + deltas[d][1])
            c = g.visits.get(nxt, 0) + (0.0 if d == g.direction else 0.3) + rng.random() * 0.2
            if pull:
                c -= GOAL_PULL * (deltas[d][0] * pull[0] + deltas[d][1] * pull[1])
            return c

        d = min(options, key=cost)
        g.direction, g.last_tap, g.tap_turn = d, d, g.turn
        g.tap_ref, g.tap_ref_mid = gray, cur_mid
        avatar = [round(v * MID_DIV) for v in g.avatar] if g.avatar else None
        return Action("press_key", {"key": move[d], "hold_ms": 60},
                      {"phase": "play", "kind": "tap", "pos": list(g.pos), "avatar": avatar})

    # -- play policy ---------------------------------------------------------
    def _play(self, obs: Observation, gray: np.ndarray, change: int,
              mc: tuple[int, int] | None) -> Action:
        g, b, rng = self.g, self.g.brief, self.g.rng
        move = self.plan.move or b.move

        # pure mouse games: click around the interesting parts of the screen
        if not move and (b.mouse_play or b.click_start or self.plan.mode == "mouse"):
            if self.plan.click:
                x, y = self.plan.click
                self.plan.click = None
            elif self.plan.goal and rng.random() < 0.5:
                x, y = self.plan.goal
            else:
                pts = salient_points(gray, g.w, g.h, k=10)
                if mc and rng.random() < 0.4:
                    pts.insert(0, mc)
                g.click_i += 1
                x, y = pts[g.click_i % len(pts)] if pts else (g.w // 2, g.h // 2)
                x = clamp(x + rng.randint(-20, 20), g.w)
                y = clamp(y + rng.randint(-20, 20), g.h)
            # right-click is often a big move (units, the player's base): use it sparingly
            button = "right" if b.right_click and rng.random() < 0.1 else "left"
            if b.action_keys and rng.random() < 0.3:
                return Action("sequence", {"steps": [
                    {"x": x, "y": y, "duration_ms": 50},
                    {"keys": [rng.choice(b.action_keys)], "x": x, "y": y, "duration_ms": 100},
                    {"keys": [], "duration_ms": 100}]}, {"phase": "play", "kind": "hover-key"})
            return Action("click", {"x": x, "y": y, "button": button}, {"phase": "play", "kind": "click"})

        if not move:
            move = ARROWS

        # tap games: one step per press, explored as a grid
        if b.taps or self.plan.mode == "taps":
            return self._tap_explore(gray, obs.image, move, change)

        # real-time key games: hold a direction (plus fire) for a short burst
        if g.dir_turns <= 0 or rng.random() < 0.1:
            g.direction = rng.randrange(len(move))
            g.dir_turns = rng.randint(2, 6)
        g.dir_turns -= 1
        keys = [move[g.direction]]
        if len(move) == 4 and rng.random() < 0.3:          # diagonals now and then
            perp = (2, 3) if g.direction < 2 else (0, 1)
            keys.append(move[rng.choice(perp)])
        keys += list(self.plan.hold)
        fire = [k for k in b.action_keys if k not in keys][:2]
        jump = list(b.jump_keys)
        step: dict = {"duration_ms": int(rng.choice((300, 500, 800)))}
        if jump and rng.random() < 0.35:
            keys.append(jump[0])
        elif fire and rng.random() < 0.6:
            keys.append(fire[0])
        step["keys"] = list(dict.fromkeys(keys))[:8]
        if b.mouse_aim or b.mouse_hold_fire:
            # aim at the planner's target while its advice is fresh, else at what moves
            target = self.plan.goal or mc or (salient_points(gray, g.w, g.h, k=3)
                                               or [(g.w // 2, g.h // 2)])[0]
            step["x"], step["y"] = target
            if b.mouse_hold_fire:
                step["buttons"] = ["left"]
        return Action("sequence", {"steps": [step]}, {"phase": "play", "kind": "hold"})
