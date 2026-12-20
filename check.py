"""Offline regression check. Run from this project directory."""
import json, subprocess, sys
from pathlib import Path
import run


def data(name):
    return json.loads(Path(name).read_text())


assert list(run.bounds(8000,7741,7750))[0]==(9,0,.00390625)
subprocess.run([sys.executable,'run.py'],check=True,stdout=subprocess.DEVNULL)
print("Regression check passed")
