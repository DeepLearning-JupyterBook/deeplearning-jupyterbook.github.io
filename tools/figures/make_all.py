"""Re-create every figure of the book.

Run from the repository root:

    python tools/figures/make_all.py

To change one figure, edit its script and run only that script, for example
``python tools/figures/convolution.py``.
"""

from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

for script in sorted(HERE.glob("*.py")):
    if script.name not in {"make_all.py", "style.py"}:
        runpy.run_path(str(script), run_name="__main__")
