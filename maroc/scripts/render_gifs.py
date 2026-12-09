"""Render the demo site's GIFs from recorded episodes: no captions, only a small
English tag (task, seed) and the playback speed in the top corners.

    MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe \
        PYTHONPATH=. .venv/bin/python scripts/render_gifs.py <out dir> [name ...]

The traces are episodes recorded with `maroc-run --out` (runs/readme/conc:
oracle plans with --concurrent on seeds 700-719; runs/readme/step: the same
without --concurrent; runs/lego/concurrent: the Duplo tasks). The open-table
LEGO tower is `lego_task(108)` recorded with scripts/opentable_lego.py;
pass its trace with OT_LEGO=<dir>.

MAROC-Build's demo video (maroc-build/docs/media/demo_bridge.mp4) becomes maroc-build.gif when MB_VIDEO=<mp4> is set: the HUD band
with the Chinese instruction is cut off, every second frame is kept.
"""
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from maroc.eval.replay import _frames
from maroc.trace import load

C = "runs/readme/conc"
# name, trace, speed (x real time), camera
JOBS = [
    ("m0-handover", "runs/m0/handover/seed_000", 2.5, "overview"),
    ("handover", f"{C}/handover/seed_714", 2.5, "overview"),
    ("relay", f"{C}/relay/seed_716", 2.5, "overview"),
    ("blocked", f"{C}/blocked/seed_714", 2.5, "overview"),
    ("slip", f"{C}/slip/seed_703", 2.5, "overview"),
    ("distractor", f"{C}/distractor/seed_702", 2.5, "overview"),
    ("glare", "runs/e2e/v2/glare/seed_3000", 2.5, "overview"),
    ("tape", "runs/e2e/v2/tape/seed_3018", 2.5, "overview"),
    ("tape-glare", "runs/l2-tg/dev-cascade/tape-glare/seed_047", 2.5, "overview"),
    # the same oracle plan as "stack3" below, executed step by step
    ("stack3-step", "runs/readme/step/stack3/seed_703", 2.5, "overview"),
    ("stack3", f"{C}/stack3/seed_703", 2.5, "overview"),
    ("relay3", f"{C}/relay3/seed_713", 2.5, "overview"),
    ("swap3", f"{C}/swap3/seed_707", 2.5, "overview"),
    ("shapes3", f"{C}/shapes3/seed_706", 3.0, "overview"),
    ("twist2", f"{C}/twist2/seed_718", 2.5, "overview"),
    ("carry2", f"{C}/carry2/seed_702", 2.5, "overview"),
    ("conveyor4", f"{C}/conveyor4/seed_706", 4.0, "overview"),
    ("opentable", "runs/readme/opentable", 3.5, "overview"),
    ("lego-bridge", "runs/lego/concurrent/lego_bridge/seed_122", 2.5, "overview"),
    ("lego-wall", "runs/lego/concurrent/lego_wall/seed_108", 2.5, "overview"),
    ("opentable-lego", os.environ.get("OT_LEGO", "runs/readme/opentable-lego"), 3.5, "front"),
]
WIDTH, FPS, CROP, HOLD = 480, 12.5, 0.16, 1.6
INK, PAPER = (236, 240, 245), (24, 31, 41)


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def label(draw, xy, text, f, right=False):
    w = draw.textlength(text, font=f)
    x, y = (xy[0] - w - 12, xy[1]) if right else xy
    draw.rectangle((x, y, x + w + 12, y + 19), fill=PAPER)
    draw.text((x + 6, y + 2), text, font=f, fill=INK)


def gif(trace: Path, out: Path, speed: float, camera: str) -> tuple[int, float, str]:
    meta, _, _, result = load(trace)
    full = round(WIDTH * 2 / 3)
    height = round(full * (1 - CROP))
    f = font(12)
    tag = f"{meta['task']} · seed {meta['seed']}"
    images, t_end = [], 0.0
    for t, img in _frames(trace, camera, round(WIDTH * 1.25), round(full * 1.25), speed / FPS):
        shot = Image.fromarray(img)
        shot = shot.crop((0, round(shot.height * CROP), shot.width, shot.height))
        frame = shot.resize((WIDTH, height), Image.LANCZOS)
        draw = ImageDraw.Draw(frame)
        label(draw, (6, 6), tag, f)
        label(draw, (WIDTH - 6, 6), f"{speed:g}× · t = {t:4.1f} s", f, right=True)
        images.append(frame)
        t_end = t
    sample = Image.new("RGB", (WIDTH, height * 4))
    for k, im in enumerate(images[:: max(1, len(images) // 4)][:4]):
        sample.paste(im, (0, height * k))
    palette = sample.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    durations = [round(1000 / FPS)] * len(frames)
    durations[-1] = round(1000 * HOLD)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=False, disposal=1)
    return len(frames), t_end, result.get("status", "")


def video_gif(video: Path, out: Path, every: int = 2, dt: float = 0.4,
              hud: int = 72, width: int = 720) -> tuple[int, float]:
    """The MAROC-Build demo: two views side by side under a HUD band. The
    video has one frame per `dt` seconds of simulated time."""
    import imageio.v2 as imageio

    f = font(12)
    images, t = [], 0.0
    for i, img in enumerate(imageio.get_reader(video)):
        if i % every:
            continue
        shot = Image.fromarray(img)
        shot = shot.crop((0, hud, shot.width, shot.height))
        frame = shot.resize((width, round(shot.height * width / shot.width)), Image.LANCZOS)
        t = i * dt
        draw = ImageDraw.Draw(frame)
        label(draw, (width - 6, frame.height - 25),
              f"{every * dt * FPS:g}\u00d7 \u00b7 t = {t:5.1f} s", f, right=True)
        images.append(frame)
    w, h = images[0].size
    sample = Image.new("RGB", (w, h * 4))
    for k, im in enumerate(images[:: max(1, len(images) // 4)][:4]):
        sample.paste(im, (0, h * k))
    palette = sample.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    durations = [round(1000 / FPS)] * len(frames)
    durations[-1] = round(1000 * HOLD)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=False, disposal=1)
    return len(frames), t


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    want = set(sys.argv[2:])
    for name, trace, speed, camera in JOBS:
        if want and name not in want:
            continue
        if not Path(trace).exists():
            print(f"{name}: no trace at {trace}, skipped", flush=True)
            continue
        n, t, status = gif(Path(trace), out / f"{name}.gif", speed, camera)
        kb = (out / f"{name}.gif").stat().st_size / 1024
        print(f"{name}: {n} frames, t = {t:.1f} s, {status}, {kb:.0f} KB", flush=True)
    video = os.environ.get("MB_VIDEO")
    if video and (not want or "maroc-build" in want):
        n, t = video_gif(Path(video), out / "maroc-build.gif")
        kb = (out / "maroc-build.gif").stat().st_size / 1024
        print(f"maroc-build: {n} frames, t = {t:.1f} s, {kb:.0f} KB", flush=True)


if __name__ == "__main__":
    main()
