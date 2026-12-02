"""Every code cell of the generated notebooks compiles (%%writefile cells: their Python
body), and each notebook embeds the current agent/ sources. Run after build_notebook.py."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
failed = False
for nb_path in sorted((ROOT / "notebooks").glob("*/*.ipynb")):
    nb = json.loads(nb_path.read_text())
    embedded = {}
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if src.startswith("%%writefile"):
            target, src = src.split("\n", 1)
            embedded[Path(target.split()[-1]).name] = src
        try:
            compile(src, f"{nb_path.name}[{i}]", "exec")
        except SyntaxError as exc:
            print(f"FAIL {nb_path.relative_to(ROOT)} cell {i}: {exc}")
            failed = True
    for name, src in embedded.items():
        # the builder strips a cell's trailing newlines; nothing else may differ
        if src.rstrip("\n") != (ROOT / "agent" / name).read_text().rstrip("\n"):
            print(f"FAIL {nb_path.relative_to(ROOT)}: embedded {name} differs from agent/{name}")
            failed = True
    print(f"ok {nb_path.relative_to(ROOT)}: {len(nb['cells'])} cells, embeds {sorted(embedded)}")
sys.exit(1 if failed else 0)
