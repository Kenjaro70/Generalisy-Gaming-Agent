"""Local score readers for the public sample games.

The competition dataset ships an empty ``gga/readers`` package (the organizers'
readers are withheld), so local runs are unscored. ``scripts/setup.sh`` copies
this package over ``data/gga/gga/readers`` so ``gga.runner`` can score the
sample games locally, using the same Reader/Hook mechanism the harness defines
in ``gga/state.py``.

These are our own approximations of each game's metric (games.json
``scoring.metric``), not the official readers, and local builds also lack the
evaluation's game fixes and seeds. Treat local scores as a guide, not a
leaderboard prediction.

cavebots is not covered: it is a Go/Ebiten WebAssembly build whose battle clock
lives in WASM memory. It still runs locally, unscored.
"""
from gga.state import Hook, Reader, reader_js

OFF_LINE = Reader(
    game="off_line",
    hooks=(Hook(
        path="Racing/off-line/web_build/src/js/script.js",
        sha256="9a5bdb2ef5087c8f4d6561299d996147952642ac4634053018e41733282cce30",
        # `score` counts frames on the line; the game displays floor(score / 10).
        append=reader_js(
            "if (typeof g === 'undefined' || !g || typeof score === 'undefined')"
            " return {state:'loading', value:0};"
            "const st = g.state === play ? 'playing' : (g.state === end ? 'terminal' : 'menu');"
            "return {state: st, value: Math.floor(score / 10)};"),
    ),),
    note="value = floor(score/10), the number the game shows",
)

ASTEROID_CAPITALIST = Reader(
    game="asteroid_capitalist",
    hooks=(Hook(
        path="Action/asteroid-capitalist/web_build/dist/app.js",
        sha256="9e2953a511d63e12c5d0171b58750d8dce6f6f8660d184d558fbcfb80057fefb",
        # The player constructor resets the shared game object's dollars: keep a handle to it.
        replace=(("__constructor:function(){x.score=0,",
                  "__constructor:function(){x.score=0,globalThis.__ggaAC=x,"),),
        append=reader_js(
            "const x = globalThis.__ggaAC;"
            "if (!x) return {state:'menu', value:0};"
            "return {state:'playing', value: Number(x.score) || 0};"),
    ),),
    note="value = dollars earned this run (x.score); the observer keeps the best run",
)

BLARGLIKE = Reader(
    game="blarglike",
    hooks=(Hook(
        path="Adventure/blarglike/web_build/html5game/Blarglike.js",
        sha256="99b7a2a6ed3fca7d63fd2b5b0fc235f1ffc8fa9362e118f80bc230706bd15a17",
        # GameMaker keeps game globals on the script-level `global` object.
        append=reader_js(
            "if (typeof global === 'undefined' || !global"
            " || global.gmlplayer_floor === undefined) return {state:'loading', value:0};"
            "const v = Number(global.gmlplayer_floor) * Number(global.gmlplayer_nutrients);"
            "return {state:'playing', value: Number.isFinite(v) ? v : 0};"),
    ),),
    note="value = floor * nutrients (scr_update_player_score)",
)

READERS: dict = {r.game: r for r in (OFF_LINE, ASTEROID_CAPITALIST, BLARGLIKE)}
