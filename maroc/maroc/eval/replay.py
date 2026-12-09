"""CLI: replay a saved episode trace.

    maroc-replay runs/m0/handover/seed_000                  # event timeline
    maroc-replay runs/m0/handover/seed_000 --video out.mp4  # render a video
    maroc-replay runs/e2e/v2/relay/seed_3002 --gif relay.gif  # captioned GIF

Rendering needs an OpenGL backend: MUJOCO_GL=egl on GPU machines,
MUJOCO_GL=osmesa on CPU-only machines (under WSL2, MUJOCO_GL=glfw through
WSLg). GIF captions are in Chinese and need a CJK font (Noto Sans CJK, as
in the fonts-noto-cjk package, is found by itself; --font gives another).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import mujoco
import numpy as np

from maroc.eval.tasks import TASKS, glare_views
from maroc.sim.scene import build_scene, config_from_dict
from maroc.trace import load

TIMELINE_TYPES = ("node_start", "node_end", "skill_start", "skill_end", "decision", "handover",
                  "lease", "retry", "escalation", "reserve_denied", "snapped", "unsnapped",
                  "episode_end")

TAPE_LEN = 0.025          # m of the bar's marked end drawn as black tape
TAPE_RGBA = np.array([0.06, 0.06, 0.07, 1.0], dtype=np.float32)


def timeline(events: list[dict]) -> list[str]:
    lines = []
    for e in events:
        if e["type"] not in TIMELINE_TYPES:
            continue
        extra = {k: v for k, v in e.items() if k not in ("t", "type", "state_text", "candidates", "spec")}
        lines.append(f"{e['t']:7.2f}  {e['type']:14s} {extra}")
    return lines


def _mark(meta: dict):
    """The (object, end) the task's note marks, if any: the tape is drawn there."""
    spec = TASKS.get(meta["task"])
    note = spec.note(meta["seed"]) if spec is not None else None
    return (note.obj, note.mark.end) if note is not None else None


def _draw_tape(renderer: mujoco.Renderer, m, d, mark) -> None:
    """A black band over the marked end of the object, added to the drawn
    scene only: the model and the physics do not change."""
    obj, end = mark
    g = m.geom(obj).id
    half = m.geom_size[g]
    R = d.geom_xmat[g].reshape(3, 3)
    pos = d.geom_xpos[g] + R[:, 0] * end * (half[0] - TAPE_LEN / 2)
    size = np.array([TAPE_LEN / 2, half[1] + 0.0006, half[2] + 0.0006])
    scn = renderer.scene
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, size, pos,
                        R.flatten(), TAPE_RGBA)
    scn.ngeom += 1


def _frames(out_dir: Path, camera: str, width: int, height: int, step: float):
    """(sim time, RGB image) every `step` seconds of simulated time."""
    meta, _, frames, _ = load(out_dir)
    scene = build_scene(config_from_dict(meta["layout"]))
    m, d = scene.model, scene.data
    mark = _mark(meta)
    renderer = mujoco.Renderer(m, height, width)
    t, qpos = frames["t"], frames["qpos"]
    stride = max(1, round(step / float(np.median(np.diff(t)))))
    for i in range(0, len(t), stride):
        d.qpos[:] = qpos[i]
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera=camera)
        if mark is not None:
            _draw_tape(renderer, m, d, mark)
        yield float(t[i]), renderer.render()


def render(out_dir: Path, video: Path, camera: str = "overview", fps: int = 25,
           width: int = 640, height: int = 480) -> int:
    import imageio.v2 as imageio

    n = 0
    with imageio.get_writer(video, fps=fps) as writer:
        for _, img in _frames(out_dir, camera, width, height, 1.0 / fps):
            writer.append_data(img)
            n += 1
    return n


# --- captions ----------------------------------------------------------------

END_NAMES = {"taped": "缠胶带的一端", "bare": "没缠胶带的一端"}
VIEW_NAMES = {"clear": "视野清楚，位置误差约 ±2 mm", "dim": "光线暗，位置误差约 ±9 mm",
              "glare": "强反光，位置误差约 ±20 mm"}
CONTEXT = {
    "handover": "指令：左臂拿起长条，在 H 区上方空中交给右臂，右臂放到盘子上",
    "relay": "指令：左臂把长条放到 H 区桌面上，右臂再从那里拿起，放到盘子上",
    "distractor": "指令只说把长条放到盘子上；A 那边还有一块蓝色方块",
    "blocked": "H 区桌面被一块方块占着，桌面中转走不通",
    "slip": "故障注入：A 搬着长条经过 H 区时，夹爪会被强制张开",
    "stack3": "指令：在灰色垫子上搭塔，橙色大积木在下、绿色中积木在中、紫色小积木在上；"
              "三台臂可以同时干活，尽快搭好",
    "relay3": "指令：把红色长条送到最右边的盘子上，三台臂配合；空中交接或经桌面中转都行，尽快完成",
    "relay3w": "指令：把红色长条送到最右边的盘子上，三台臂配合；空中交接或经桌面中转都行，尽快完成",
    "shapes3": "指令：把每块积木从分拣盒上形状相同的孔放进去，三台臂配合，尽快完成；"
               "够不到对应孔的积木，先放到盒盖中间交给别的臂",
    "twist2": "指令：把瓶盖拧下来放到垫子上，瓶子要一直立着；瓶子很轻，"
              "没人扶就会跟着瓶盖一起转",
    "swap3": "指令：把每块方块放到同颜色的垫子上，三台臂同时干活，尽快完成；"
             "中间的 S 区一次只放得下一块",
    "conveyor4": "指令：传送带陆续送来红、绿、蓝方块，把每块放进同颜色的箱子，一块也别漏；"
                 "每个箱子两边的臂都能放，谁接哪块边来边定",
    "carry2": "指令：B 先把杯子放到托盘中间，然后两台臂一起端起托盘放到前面的灰色标记上；"
              "杯子很滑，托盘一歪就会滑掉",
    "lego_bridge": "指令：在底板上搭桥，蓝色、绿色 2×2 当桥墩，红色 2×4 横跨其上；"
                   "每块都要压到凸点上锁住，三台臂同时干活",
    "lego_wall": "指令：砌两层错缝墙，下层红色 2×4 和蓝色 2×2，上层黄色 2×2 和绿色 2×4 压住接缝；"
                 "每块都要压到凸点上锁住，三台臂同时干活",
}
COLOUR_NAMES = {"red": "红色", "green": "绿色", "blue": "蓝色"}
# What objects and fixtures are called in the captions.
NAMES = {"red_bar": "长条", "blue_block": "蓝色方块", "big_block": "橙色大积木",
         "mid_block": "绿色中积木", "small_block": "紫色小积木", "plate": "盘子", "pad": "灰色垫子",
         "red_block": "红色方块", "green_block": "绿色方块", "red_pad": "红色垫子",
         "green_pad": "绿色垫子", "blue_pad": "蓝色垫子", "bottle": "瓶子", "cap": "瓶盖",
         "cap_pad": "垫子", "yellow_block": "黄色积木", "sorter": "盒盖中间",
         "square_hole": "方孔", "round_hole": "圆孔", "short_slot": "短槽", "long_slot": "长槽",
         "tray": "托盘", "cup": "杯子", "mat": "灰色标记", "base": "底板",
         "red_brick": "红色积木", "blue_brick": "蓝色积木", "green_brick": "绿色积木",
         "yellow_brick": "黄色积木"}
DONE = {"opentable": "完成：每件东西都到了要求的地方，四台臂回到原位",
        "stack3": "完成：塔搭好了，三台臂回到原位",
        "relay3": "完成：长条到了最右边的盘子上，三台臂回到原位",
        "relay3w": "完成：长条到了最右边的盘子上，三台臂回到原位",
        "shapes3": "完成：四块积木都从对应的孔进了盒子，三台臂回到原位",
        "twist2": "完成：瓶盖拧下来放到了垫子上，瓶子立着，两台臂回到原位",
        "swap3": "完成：每块方块都在同色的垫子上，三台臂回到原位",
        "conveyor4": "完成：六块方块都进了同颜色的箱子，四台臂回到原位",
        "carry2": "完成：托盘放在了标记上，杯子还在托盘上，两台臂回到原位",
        "lego_bridge": "完成：桥搭好了，三块积木都锁在凸点上，三台臂回到原位",
        "lego_wall": "完成：两层墙砌好了，四块积木都锁在凸点上，三台臂回到原位"}
DONE_DEFAULT = "完成：长条在盘子上，两臂回到原位"
_END = re.compile(r"(?:hold the|toward the) (taped|bare) end")
_LOOK = re.compile(r"about ±(\d+) mm instead of ±(\d+) mm")


def _view(seed: int) -> str:
    why = glare_views(seed)["red_bar"].why
    key = "glare" if "glare" in why else "dim" if "dim" in why else "clear"
    return VIEW_NAMES[key]


def context_line(meta: dict) -> str:
    """What the viewer needs to know about the episode, in one line."""
    task = meta["task"]
    note = meta.get("note")
    if task == "glare":
        return f"视野：{_view(meta['seed'])}；A 可以先凑近再看一眼"
    if note and task == "tape-glare":
        return f"说明：{note['text']}　视野：{_view(meta['seed'])}"
    if note:
        return f"编排器的说明：{note['text']}"
    return CONTEXT.get(task, meta.get("instruction", ""))


def _chosen(e: dict) -> str:
    return next((c["description"] for c in e.get("candidates", []) if c["id"] == e["choice"]), "")


def _name(thing: str | None) -> str:
    """What a thing is called in the captions: a task's own name for it, or
    an open-table thing's Chinese name ("橙色乐高")."""
    from maroc.opentable.objects import zh_name
    return NAMES.get(thing or "") or zh_name(thing or "") or (thing or "")


def _onto(target: str | None, zones: set[str]) -> str:
    """Where a place puts its object, as the end of '...放到...'."""
    if target in zones:
        return f" {target} 区的桌面上"
    return f"{_name(target)}上"


def narrate(events: list[dict], status: str, task: str | None = None,
            zones: set[str] = frozenset({"H"})) -> list[tuple[float, str]]:
    """(time, caption) for what happens in an episode, from its events.
    Captions at the same moment (arms starting together) are joined."""
    out: list[tuple[float, str]] = []
    waiting: set[str] = set()
    holding: dict[str, str] = {}   # arm -> the object of its current step
    catching: dict[str, str] = {}  # arm -> colour of the cube it claimed last (conveyor4)
    together: dict[str, float] = {}  # carry2: when a phase both arms reach at once was said
    for e in events:
        t, kind = e["t"], e["type"]
        if kind == "node_start":
            s = e["spec"]
            obj = s.get("obj") or s.get("args", {}).get("obj")
            if s.get("type") == "handover":
                out.append((t, f"{s['giver']} 在 {s['zone']} 区上方把{_name(obj)}递给 {s['taker']}"))
            elif s.get("skill") == "pick":
                holding[s["arm"]] = obj
                out.append((t, f"{s['arm']} 去抓{_name(obj)}"))
            elif s.get("skill") == "hold":
                holding[s["arm"]] = obj
                out.append((t, f"{s['arm']} 去扶住{_name(obj)}"))
            elif s.get("skill") == "twist":
                out.append((t, f"{s['arm']} 拧{_name(obj)}：抓住、转 45°、松开、转回，一下一下来"))
            elif s.get("skill") == "release":
                out.append((t, f"{s['arm']} 松开{_name(obj)}"))
            elif s.get("skill") == "carry":
                side = {"handle_a": "左", "handle_b": "右"}.get(s.get("args", {}).get("handle"), "")
                out.append((t, f"{s['arm']} 去抓{_name(obj)}{side}边的把手"))
            elif s.get("skill") == "sort":
                mine = "、".join(COLOUR_NAMES.get(c, c) for c in s.get("args", {}).get("colours", {}))
                out.append((t, f"{s['arm']} 管{mine}"))
            elif s.get("skill") == "place" and s.get("args", {}).get("at"):
                k = s["args"]["at"][2]
                where = f"{_name(s['args'].get('target'))}上" if k == 0 else f"第 {k + 1} 层"
                out.append((t, f"{s['arm']} 把{_name(obj)}压到{where}"))
            elif s.get("skill") == "place":
                tgt = s.get("args", {}).get("target")
                out.append((t, f"{s['arm']} 把{_name(obj)}放到{_onto(tgt, zones)}"))
        elif kind == "decision":
            arm, c = e["arm"], e["choice"]
            desc = _chosen(e)
            end = _END.search(desc)
            if c != "wait":
                waiting.discard(arm)
            if c == "look_again":
                look = _LOOK.search(desc)
                more = f"（误差 ±{look.group(2)} → ±{look.group(1)} mm）" if look else ""
                out.append((t, f"{arm} 凑近再看一眼{more}"))
            elif c == "wait" and arm not in waiting:
                waiting.add(arm)
                out.append((t, f"{arm} 等另一台臂让开"))
            elif c.startswith("turn_then_"):
                held = f"，再握{END_NAMES[end.group(1)]}" if end else ""
                out.append((t, f"{arm} 先把{_name(holding.get(arm, 'red_bar'))}在原地调个头{held}"))
            elif c.startswith("grasp_"):
                held = f"，握{END_NAMES[end.group(1)]}" if end else ""
                out.append((t, f"{arm} 抓{_name(holding.get(arm, 'red_bar'))}{held}"))
            elif c == "retry":
                out.append((t, f"{arm} 再试一次"))
        elif kind == "injected" and e.get("what") == "slip":
            out.append((t, f"{e['arm']} 的夹爪打滑，长条掉进 {e.get('zone', 'H')} 区"))
        elif kind == "message" and e.get("message") == "ask_partner_adjust":
            out.append((t, f"{e['sender']} 请 {e['to']} 让一下"))
        elif kind == "travel":
            # An arm on a rail going to where it does its step.
            out.append((t, f"{e['arm']} 沿导轨移到 x = {e['x']:.2f} m"))
        elif kind == "idle_move" and e.get("what") == "counter":
            # Two hands unscrewing a cap.
            out.append((t, f"{e['arm']} 跟着对方的节奏反向转瓶子：对方每拧一下，它往回转；"
                           "对方松开后再转回来"))
        # Concurrent execution: what the arms tell each other.
        elif kind == "message" and e.get("message") == "meet":
            out.append((t, f"{e['sender']} → {e['to']}：我在 {e['zone']} 区上方把"
                           f"{_name(e.get('obj'))}交给你"))
        elif kind == "message" and e.get("message") == "meet_ok":
            out.append((t, f"{e['sender']} → {e['to']}：好，我先去 {e['zone']} 区旁边等"))
        elif kind == "message" and e.get("message") == "intent":
            if e.get("what") == "place":
                out.append((t, f"{e['sender']} 拿着{_name(e.get('obj'))}去"
                               f"{_name(e.get('target'))}旁边等"))
            else:
                where = f" {e['zone']} 区" if e.get("zone") else ""
                out.append((t, f"{e['sender']} 去{where}旁边等着拿{_name(e.get('obj'))}"))
        # Carrying together: one beat for both hands.
        elif kind == "message" and e.get("message") == "carry_ready":
            out.append((t, f"{e['sender']} 抓好了，等 {e.get('to')}"))
        elif kind == "message" and e.get("message") == "carry_go":
            out.append((t, f"{e['sender']} 和 {e.get('to')} 对好时刻：0.2 s 后一起抬"))
        elif kind == "progress" and str(e.get("node", "")).startswith("carry_"):
            # Both arms report the same moment: say it once, for both.
            said = together.get(e.get("phase"))
            if said is None or t - said > 0.1:
                together[e.get("phase")] = t
                if e.get("phase") == "lifted":
                    out.append((t, "两台臂按同一个节拍：一起抬起、搬过去、放下（搬运时手臂放软）"))
                elif e.get("phase") == "released":
                    out.append((t, "两台臂同时松手"))
        # Sorting off a belt: who takes which cube, said on the board.
        elif kind == "message" and e.get("message") == "claim":
            catching[e["sender"]] = colour = COLOUR_NAMES.get(e.get("colour", ""), "")
            out.append((t, f"{e['sender']}：这块{colour}方块我来接"))
        elif kind == "message" and e.get("message") == "drop_claim":
            out.append((t, f"{e['sender']} 没接上，放弃这块"))
        elif kind == "progress" and str(e.get("node", "")).startswith("sort_"):
            if e.get("phase") == "grasped":
                out.append((t, f"{e['arm']} 接住了{catching.get(e['arm'], '')}方块"))
            elif e.get("phase") == "released":
                colour = catching.get(e["arm"], "")
                out.append((t, f"{e['arm']} 把{colour}方块放进{colour}箱子"))
        elif kind == "snapped":
            out.append((t, f"{_name(e['obj'])}卡在{_name(e['onto'])}上（{e['studs']} 个凸点）"))
        elif kind == "unsnapped":
            out.append((t, f"{_name(e['obj'])}从{_name(e['off'])}上脱开了"))
        elif kind == "fell_off":
            colour = COLOUR_NAMES.get(e.get("colour", ""), "")
            out.append((t, f"一块{colour}方块走到传送带尽头掉了下去"))
        elif kind == "message" and e.get("message") == "done":
            what = "放好了" if e.get("skill") == "place" else "拿走了"
            out.append((t, f"{e['sender']} → {e['to']}：{_name(e.get('obj'))}{what}"))
        elif kind == "idle_move" and e.get("what") == "park":
            out.append((t, f"{e['arm']} 回待命位"))
        elif kind == "make_way":
            out.append((t, f"{e['arm']} 往自己那边让开" if e.get("moves")
                        else f"{e['arm']} 让不开，{e['requester']} 接着等"))
        elif kind == "replan":
            out.append((t, "编排器按当前状态重新规划"))
        elif kind == "grip_end":
            out.append((t, f"{e['arm']} 握住了{END_NAMES.get(e['end'], e['end'])}"))
        elif kind == "skill_end" and e.get("result") == "FAIL_GRASP_MISSED":
            out.append((t, f"{e['arm']} 没抓住"))
        elif kind == "episode_end":
            out.append((t, DONE.get(task or "", DONE_DEFAULT) if status == "success"
                        else f"本局失败（{status}）"))
    # What happens at one moment, in one caption: each arm's last word then
    # (a step start and the decision taken right away), arms side by side.
    merged: list[tuple[float, str]] = []
    i = 0
    while i < len(out):
        j = i
        while j < len(out) and out[j][0] - out[i][0] < 0.05:
            j += 1
        last: dict[str, str] = {}
        for _, c in out[i:j]:
            arm = c.split(" ", 1)[0]
            key = arm if len(arm) == 1 else c
            last.pop(key, None)
            last[key] = c
        merged.append((out[i][0], "；".join(last.values())))
        i = j
    return merged


def _font(path: str | None, size: int, bold: bool = False):
    from PIL import ImageFont

    names = ("NotoSansCJK-Bold.ttc", "NotoSansCJK-Regular.ttc") if bold else \
        ("NotoSansCJK-Regular.ttc",)
    dirs = ("/usr/share/fonts/opentype/noto", "/usr/share/fonts/noto-cjk",
            "/usr/share/fonts/google-noto-cjk")
    candidates = [Path(path)] if path else [Path(d) / n for n in names for d in dirs]
    for p in candidates:
        if p.exists():
            # The .ttc holds JP, KR, SC, TC, HK in that order: 2 is Simplified Chinese.
            return ImageFont.truetype(str(p), size, index=2 if p.suffix == ".ttc" and not path else 0)
    raise SystemExit("GIF captions need a CJK font: install fonts-noto-cjk or pass --font")


def _wrap(draw, text: str, font, width: float) -> list[str]:
    lines, line = [], ""
    for ch in text:
        if draw.textlength(line + ch, font=font) > width and line:
            lines.append(line)
            line = ch
        else:
            line += ch
    return lines + ([line] if line else [])


def render_gif(out_dir: Path, gif: Path, camera: str = "overview", speed: float = 2.5,
               fps: float = 12.5, width: int = 400, font: str | None = None,
               hold_s: float = 1.6, crop_top: float = 0.16) -> int:
    """A captioned GIF: the episode at `speed` times real time, what happens
    written under it, the task's setting on the line below. `crop_top` cuts
    that share of the picture off its top (the floor beyond the table)."""
    from PIL import Image, ImageDraw

    meta, events, _, result = load(out_dir)
    zones = {z["name"] for z in meta.get("layout", {}).get("zones", [])} or {"H"}
    captions = narrate(events, result.get("status", ""), meta["task"], zones)
    context = context_line(meta)
    big, small = _font(font, 15, bold=True), _font(font, 12)
    full = round(width * 2 / 3)
    height = round(full * (1 - crop_top))
    pad = 10
    probe = ImageDraw.Draw(Image.new("RGB", (width, 10)))
    context_lines = _wrap(probe, context, small, width - 2 * pad)[:2]
    # Captions wrap (the arms' messages can be long): room for the longest,
    # at most three lines, and two lines of context, in every frame.
    wrapped = {c: _wrap(probe, c, big, width - 2 * pad)[:3] for _, c in captions}
    n_cap = max((len(v) for v in wrapped.values()), default=1)
    bar = pad + 22 * n_cap + 17 * 2 + pad - 4
    images = []
    for t, img in _frames(out_dir, camera, round(width * 1.25), round(full * 1.25),
                          speed / fps):
        shot = Image.fromarray(img)
        shot = shot.crop((0, round(shot.height * crop_top), shot.width, shot.height))
        frame = Image.new("RGB", (width, height + bar), (29, 37, 48))
        frame.paste(shot.resize((width, height), Image.LANCZOS), (0, 0))
        draw = ImageDraw.Draw(frame)
        tag = f"{meta['task']} · 种子 {meta['seed']}" + (" · 并行执行" if meta.get("concurrent") else "")
        tw = draw.textlength(tag, font=small)
        draw.rectangle((6, 6, 6 + tw + 12, 6 + 20), fill=(29, 37, 48))
        draw.text((12, 8), tag, font=small, fill=(232, 236, 242))
        rate = f"{speed:g}× · t = {t:4.1f} s"
        rw = draw.textlength(rate, font=small)
        draw.rectangle((width - rw - 18, 6, width - 6, 26), fill=(29, 37, 48))
        draw.text((width - rw - 12, 8), rate, font=small, fill=(232, 236, 242))
        now = next((c for s, c in reversed(captions) if s <= t + 1e-6), "")
        for i, line in enumerate(wrapped.get(now, [now])):
            draw.text((pad, height + pad - 2 + 22 * i), line, font=big, fill=(255, 255, 255))
        for i, line in enumerate(context_lines):
            draw.text((pad, height + pad + 22 * n_cap + 17 * i), line, font=small,
                      fill=(176, 188, 204))
        images.append(frame)
    # The episode ends with the goal holding for 0.5 s: show the closing caption on it.
    last = images[-1].copy()
    draw = ImageDraw.Draw(last)
    draw.rectangle((0, height, width, height + pad + 22 * n_cap - 1), fill=(29, 37, 48))
    final = captions[-1][1] if captions else ""
    for i, line in enumerate(wrapped.get(final, [final])):
        draw.text((pad, height + pad - 2 + 22 * i), line, font=big, fill=(255, 255, 255))
    images[-1] = last
    # One palette for every frame: no flicker, and unchanged pixels stay unchanged.
    sample = Image.new("RGB", (width, (height + bar) * 4))
    for k, im in enumerate(images[:: max(1, len(images) // 4)][:4]):
        sample.paste(im, (0, (height + bar) * k))
    palette = sample.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    durations = [round(1000 / fps)] * len(frames)
    durations[-1] = round(1000 * hold_s)
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=False, disposal=1)
    return len(frames)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace_dir")
    ap.add_argument("--video", default=None, help="write an mp4 to this path")
    ap.add_argument("--gif", default=None, help="write a captioned GIF to this path")
    ap.add_argument("--camera", default="overview")
    ap.add_argument("--fps", type=float, default=None, help="frames per second (video 25, GIF 12.5)")
    ap.add_argument("--speed", type=float, default=2.5, help="GIF: times real time")
    ap.add_argument("--width", type=int, default=400, help="GIF: width in pixels")
    ap.add_argument("--font", default=None, help="GIF: a font with Chinese glyphs")
    args = ap.parse_args(argv)
    out_dir = Path(args.trace_dir)
    meta, events, frames, result = load(out_dir)
    print(f"task={meta['task']} seed={meta['seed']} policy={meta['policy']} "
          f"code={meta.get('code_version')} status={result['status']} sim_time={result['sim_time']}")
    for line in timeline(events):
        print(line)
    if args.video:
        n = render(out_dir, Path(args.video), args.camera, round(args.fps or 25))
        print(f"wrote {n} frames to {args.video}")
    if args.gif:
        n = render_gif(out_dir, Path(args.gif), args.camera, args.speed, args.fps or 12.5,
                       args.width, args.font)
        print(f"wrote {n} frames to {args.gif}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
