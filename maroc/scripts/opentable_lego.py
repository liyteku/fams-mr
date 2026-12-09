"""Record the open-table LEGO tower for the demo site: random LEGO task 108
(three bricks stacked on the blue baseplate), planned in code (B4's search)
and carried out concurrently.

    PYTHONPATH=. .venv/bin/python scripts/opentable_lego.py <out dir> [seed]
"""
import sys

from maroc.opentable.episode import run_open
from maroc.opentable.layout import CellParams
from maroc.opentable.tasks import lego_task

task = lego_task(int(sys.argv[2]) if len(sys.argv) > 2 else 108)
print(task.text, flush=True)
r = run_open(task, CellParams(), out_dir=sys.argv[1])
print(r["status"], r.get("sim_time"), r.get("steps"), r.get("detail", ""))
