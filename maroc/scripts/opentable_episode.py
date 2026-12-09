"""Record an open-table episode (the demo site's opentable.gif):
the demo's things, four requirements at once, planned in code (B4's search),
carried out concurrently.

    .venv/bin/python scripts/opentable_episode.py runs/readme/opentable
"""
import sys
from maroc.opentable.episode import run_open
from maroc.opentable.layout import CellParams
from maroc.opentable.tasks import OpenTask
from maroc.opentable.zeroshot import things_of
out = sys.argv[1]
reqs = [{"kind": "goal", "object": "purple_bar", "on": "back_left"},
        {"kind": "goal", "object": "red_cube", "on": "yellow_big_cube"},
        {"kind": "goal", "object": "green_cube", "on": "white_pad"},
        {"kind": "goal", "object": "orange_can", "on": "front_right"}]
text = "把紫色长条送到后排左边，红色方块叠到黄色大方块上，绿色方块放到白色垫子上，橙色罐子移到前排右边"
task = OpenTask(0, things_of("demo"), reqs, "mixed", text)
r = run_open(task, CellParams(), out_dir=out, instruction=text)
print(r["status"], r.get("sim_time"), r.get("steps"), r.get("travels"), r.get("detail", ""))
