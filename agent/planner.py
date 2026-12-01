"""The slow layer: a vision-language model that reads the brief and the screen and
steers the reflex agent, in a background thread so no step ever waits for it.

    planner = make_planner()            # None without a GPU and model weights
    planner.new_game()                  # forget the last game's advice
    planner.submit(jpeg, info, context) # non-blocking; ignored while the model is busy
    advice, age_s = planner.latest()    # the newest parsed advice for this game, or (None, inf)

The model answers with JSON advice (ADVICE below), never an action: the reflex layer
turns it into inputs at its own 200 ms pace. Coordinates use a 0-999 grid over the
image, as in the official starter notebook.
"""
from __future__ import annotations

import io
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

SYSTEM = """You advise a fast game-playing controller in a real-time browser game. The
controller already presses keys and clicks many times a second; you look at the
screen now and then and say what it should aim for. Coordinates are on a 0-999 grid
over the screenshot: x from 0 (left) to 999 (right), y from 0 (top) to 999 (bottom).

Reply with one JSON object and nothing else:
{"screen": "menu" | "playing" | "game_over" | "other",
 "click": [x, y] or null,
 "goal": [x, y] or null,
 "keys": ["key", ...],
 "note": "a few words"}

- screen: what the screenshot shows now.
- click: on a menu, dialog or game-over screen, the button that starts or continues
  the game; in a game played with the mouse, the best thing to click now. Else null.
- goal: while playing, where the player should head next (something to collect, an
  exit, a safe spot). Null when the player has nothing specific to reach.
- keys: keys from the controls worth holding or using now besides movement (fire,
  jump, build), as key names such as Space, Enter, ArrowUp, a, q. May be empty.
- note: why, in a few words."""

USER = """Game brief: {description}
Controls: {controls}
{context}
What should the controller do now?"""


@dataclass
class Advice:
    screen: str = "other"
    click: tuple[int, int] | None = None      # in game pixels
    goal: tuple[int, int] | None = None       # in game pixels
    keys: tuple[str, ...] = ()
    note: str = ""
    raw: str = ""
    seconds: float = 0.0                      # how long the model took
    at: float = field(default_factory=time.monotonic)


class Backend(Protocol):
    def generate(self, image: Image.Image, system: str, user: str) -> str: ...


def parse_advice(text: str, width: int, height: int) -> Advice | None:
    """The first JSON object in a reply, as Advice in game pixels; None if unusable."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None

    def point(v: Any) -> tuple[int, int] | None:
        if not (isinstance(v, (list, tuple)) and len(v) == 2):
            return None
        try:
            x, y = (min(max(float(c), 0.0), 999.0) for c in v)
        except (TypeError, ValueError):
            return None
        return int(x * (width - 1) / 999), int(y * (height - 1) / 999)

    keys = obj.get("keys") or []
    keys = tuple(str(k)[:32] for k in keys if isinstance(k, (str, int)))[:4] if isinstance(keys, list) else ()
    screen = obj.get("screen") if obj.get("screen") in ("menu", "playing", "game_over", "other") else "other"
    return Advice(screen=screen, click=point(obj.get("click")), goal=point(obj.get("goal")),
                  keys=keys, note=str(obj.get("note", ""))[:120], raw=text[:400])


class Planner:
    """Runs one model request at a time in a background thread; the newest advice wins."""

    def __init__(self, backend: Backend, max_side: int = 768):
        self.backend, self.max_side = backend, max_side
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._request: tuple[int, bytes, dict, str] | None = None
        self._advice: Advice | None = None
        self._game = 0
        self.busy = False
        self.calls = 0
        self.failures = 0
        threading.Thread(target=self._run, daemon=True, name="planner").start()

    def new_game(self) -> None:
        with self._lock:
            self._game += 1
            self._advice, self._request = None, None

    def submit(self, jpeg: bytes, info: dict, context: str = "") -> bool:
        """Offer the current frame; taken only when the model is idle. Never blocks."""
        with self._lock:
            if self.busy or self._request is not None:
                return False
            self._request = (self._game, jpeg, info, context)
        self._wake.set()
        return True

    def latest(self) -> tuple[Advice | None, float]:
        with self._lock:
            advice = self._advice
        return (advice, time.monotonic() - advice.at) if advice else (None, float("inf"))

    def _run(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                request, self._request = self._request, None
                if request is None:
                    continue
                self.busy = True
            game, jpeg, info, context = request
            try:
                image = Image.open(io.BytesIO(jpeg)).convert("RGB")
                image.thumbnail((self.max_side, self.max_side))
                user = USER.format(description=info.get("description", ""),
                                   controls=info.get("controls", ""), context=context)
                t = time.monotonic()
                text = self.backend.generate(image, SYSTEM, user)
                advice = parse_advice(text, int(info.get("width", image.width)),
                                      int(info.get("height", image.height)))
                self.calls += 1
                if advice is None:
                    self.failures += 1
                else:
                    advice.seconds = time.monotonic() - t
                    with self._lock:
                        if game == self._game:          # stale advice from the last game is dropped
                            self._advice = advice
            except Exception as exc:                    # a failing model must never stop the agent
                self.failures += 1
                print(f"planner: {type(exc).__name__}: {exc}", flush=True)
            finally:
                with self._lock:
                    self.busy = False


# --------------------------------------------------------------------------- backends
class GemmaBackend:
    """Gemma 4 31B (4-bit QAT weights) on transformers, loaded as the official starter does."""

    def __init__(self, weights: Path, max_new_tokens: int = 96):
        import contextlib
        import torch
        from compressed_tensors.offload import remove_dispatch
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        prefetch(weights / "model.safetensors")
        self.processor = AutoProcessor.from_pretrained(weights)
        config = AutoConfig.from_pretrained(weights)
        config.quantization_config["dequantize"] = True
        with contextlib.redirect_stderr(io.StringIO()):
            self.model = AutoModelForImageTextToText.from_pretrained(
                weights, config=config, dtype=torch.bfloat16, device_map="cuda")
        remove_dispatch(self.model)

    def generate(self, image: Image.Image, system: str, user: str) -> str:
        messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True) + "{"
        inputs = self.processor(text=prompt, images=[image], return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return "{" + self.processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def prefetch(path: Path, piece: int = 64 * 2**20, streams: int = 16) -> None:
    """Read a large file in parallel streams first (Kaggle's input folder is slow per
    stream but scales), so loading it afterwards reads from the page cache."""
    from concurrent.futures import ThreadPoolExecutor
    fd = os.open(path, os.O_RDONLY)
    try:
        with ThreadPoolExecutor(streams) as pool:
            list(pool.map(lambda off: os.pread(fd, piece, off), range(0, os.fstat(fd).st_size, piece)))
    finally:
        os.close(fd)


def find_weights(pattern: str = "gemma-4-31b-it-qat-w4a16-ct/*/model.safetensors") -> Path | None:
    roots = [Path(p) for p in os.environ.get("GGA_MODEL_ROOTS", "/kaggle/input").split(os.pathsep)]
    for root in roots:
        if root.is_dir():
            for hit in root.rglob(pattern):
                return hit.parent
    return None


_PLANNER: list[Planner | None] = []        # built once per process: two Gemmas would not fit


def make_planner() -> Planner | None:
    """A planner when a GPU and model weights are present (GGA_PLANNER=0 turns it off).
    Built once per process and shared by every Agent."""
    if os.environ.get("GGA_PLANNER", "1") == "0":
        return None
    if not _PLANNER:
        _PLANNER.append(_build_planner())
    return _PLANNER[0]


def _build_planner() -> Planner | None:
    try:
        import torch
        if not torch.cuda.is_available():
            return None
    except ImportError:
        return None
    weights = find_weights()
    if weights is None:
        return None
    t = time.monotonic()
    planner = Planner(GemmaBackend(weights))
    print(f"planner: Gemma loaded from {weights} in {time.monotonic() - t:.0f} s", flush=True)
    return planner

