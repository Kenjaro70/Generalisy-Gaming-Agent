"""Score the tracker in a tools/blarglike_truth.py run: each tap's judgement (from the agent's logged
grid position) against the robot's true motion (from in-agent ground truth).

    python3 tools/score_tracker.py [run_dir]  # default: the newest tools/blarglike_truth.py run
"""
import glob
import json
import os
import sys
from pathlib import Path

runs = sorted(glob.glob(str(Path(__file__).resolve().parents[1] / 'data/gga/runs/*_blarglike_truth')), key=os.path.getmtime)
run = sys.argv[1] if len(sys.argv) > 1 else runs[-1]
steps = [json.loads(line) for line in open(f'{run}/blarglike/steps.jsonl')]
D = {'ArrowUp': (0, -1), 'ArrowDown': (0, 1), 'ArrowLeft': (-1, 0), 'ArrowRight': (1, 0)}
taps = [(s['elapsed_s'], s['params']['key'], s['meta']) for s in steps
        if (s.get('meta') or {}).get('kind') == 'tap' and s['params'].get('key') in D]
n = right = fp = fn = locked = near = true_moves = 0
bad = []
for (t0, k0, m0), (t1, k1, m1) in zip(taps, taps[1:]):
    r0, r1, p0, p1 = m0.get('robot'), m1.get('robot'), m0.get('pos'), m1.get('pos')
    if not (r0 and r1 and p0 and p1):
        continue
    dx, dy = D[k0]
    if p1 == [0, 0] and p0 != [0, 0] and (p0[0] + dx, p0[1] + dy) != (0, 0):
        continue                                      # the map was reset in between
    true_moved = (r1[0] - r0[0]) * dx + (r1[1] - r0[1]) * dy > 20
    judged = (p1[0] - p0[0], p1[1] - p0[1]) == (dx, dy)
    n += 1
    true_moves += true_moved
    right += judged == true_moved
    fp += judged and not true_moved
    fn += true_moved and not judged
    a = m1.get('avatar')
    if a:
        locked += 1
        near += abs(a[0] - r1[0]) < 30 and abs(a[1] - r1[1]) < 30
    if judged != true_moved:
        bad.append((t0, k0, r0, r1, judged, a))
print(f'{run}\ntaps {n}: true moves {true_moves}, judged right {right} ({right / max(n, 1):.0%}), '
      f'false moves {fp}, missed {fn}; locked {locked}, avatar within 30 px of the robot {near}')
for b in bad[:12]:
    print('  wrong:', b)
values = [s.get('value') for s in steps if s.get('value') is not None]
print('max value', max(values) if values else None)
