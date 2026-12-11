"""Plot measured contact-fixture trajectories from the nominal deterministic cases."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output file: {args.output}")
    titles = {"aligned": "Aligned", "tilted": "Tilted 15°", "rim": "Tilted 15° + offset 2.5 mm"}
    traces = defaultdict(list)
    with args.traces.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row["profile"] == "nominal" and row["branch"] in ("initial", "probe"):
                traces[row["condition"]].append(row)

    fig, axes = plt.subplots(
        2, 3, figsize=(10.2, 5.1), sharex=True, sharey="row", gridspec_kw={"height_ratios": (2, 1)}
    )
    for column, (name, title) in enumerate(titles.items()):
        rows = traces[name]
        times = [float(r["time_s"]) for r in rows]
        depth, force = axes[:, column]
        for side, color, line in (("left", "#0072B2", "-"), ("right", "#D55E00", "--")):
            depth.plot(
                times,
                [float(r[f"{side}_mm"]) for r in rows],
                line,
                color=color,
                linewidth=2,
                label=f"{side.title()} socket",
            )
        force.step(times, [float(r["down_n"]) for r in rows], where="pre", color="#35464e")
        depth.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=23)
        start = 0.0
        for phase, label, color in (
            ("initial_press", "Press", "#eaf2f6"),
            ("unloaded", "Release", "#fafafa"),
            ("initial_pull", "Pull", "#eee9f2"),
        ):
            end = max(float(r["time_s"]) for r in rows if r["phase"] == phase)
            for ax in (depth, force):
                ax.axvspan(start, end, color=color, zorder=-3)
            depth.text(
                (start + end) / 2,
                1.025,
                label,
                transform=depth.get_xaxis_transform(),
                fontsize=8,
                ha="center",
            )
            start = end
        for ax in (depth, force):
            ax.spines[["top", "right"]].set_visible(False)
            ax.axhline(0, color="#838383", linewidth=0.65, zorder=-1)
            ax.set_xlim(0, times[-1])
            ax.tick_params(length=3, color="#777777")
        force.set_xlabel("Time (s)")
        force.set_xticks([0.0, 0.2, 0.4, 0.6, 0.78], ["0", "0.2", "0.4", "0.6", "0.78"])
    axes[0, 0].set_ylabel("Insertion depth (mm)")
    axes[1, 0].set_ylabel("Gripper force (N)\ndownward positive")
    axes[1, 0].set_yticks([-4, -2, 0, 2, 4])
    axes[0, 0].set_yticks([-6, -3, 0, 3, 4.5])
    axes[0, 0].legend(loc="lower center", fontsize=8, frameon=False)
    fig.suptitle(
        "Contact during insertion, release and a 0.25 N tensile probe",
        x=0.085,
        y=0.98,
        ha="left",
        fontweight="bold",
        fontsize=15,
    )
    fig.text(
        0.085,
        0.045,
        "Nominal simulated fixture · one trajectory per start · samples every 5 ms."
        "   Negative depth places the socket entrance above the stud tip.",
        fontsize=8.5,
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.18, hspace=0.17, wspace=0.12)
    fig.savefig(args.output, dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
