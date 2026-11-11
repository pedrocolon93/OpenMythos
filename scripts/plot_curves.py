#!/usr/bin/env python3
"""
Plot training curves from the metrics a 300M run emits.

Reads the `metrics.jsonl` files that `training/300m_fine_web_edu.py` writes
beside its checkpoints -- one JSON object per log interval, per eval and one at
exit. `modal_300m.py::curves` pulls those down (from the live `modal.Dict` or
from the checkpoint volume) and calls this; it also runs standalone on files
already on disk, which is the point of keeping it out of the Modal module:

    python scripts/plot_curves.py run-a/metrics.jsonl run-b/metrics.jsonl \\
        --out curves.png --labels control,concept

Two panels, never two y-axes on one panel: loss and throughput are different
measures and overlaying them on a twin axis is the single most common way to
make a training chart lie about which curve moved.

Colors come from the validated categorical palette (blue, orange, aqua, ...)
assigned in fixed slot order, one slot per run, so adding a third run never
repaints the first two. Dark mode is a deliberate second set of steps for the
dark surface, not an inversion of the light one.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap

# Validated categorical palette, in fixed slot order. Worst adjacent pair in
# light mode: CVD Delta E 24.7, normal-vision 33.6 for the first two slots.
# Assigned per run and never cycled -- a fourth run takes slot 4, and past
# eight the answer is small multiples, not a generated hue.
SERIES_LIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                "#e87ba4", "#008300", "#6250d6", "#e34948"]
SERIES_DARK = ["#3987e5", "#d95926", "#199e70", "#c98500",
               "#d55181", "#008300", "#9085e9", "#e66767"]

INK = {
    "light": {
        "surface": "#fcfcfb",
        "primary": "#0b0b0b",
        "secondary": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
    },
    "dark": {
        "surface": "#1a1a19",
        "primary": "#f0efec",
        "secondary": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
    },
}


def read_rows(path: str) -> list[dict]:
    """
    Load one metrics.jsonl, skipping anything unparseable.

    A run killed mid-write can leave a truncated last line; that is a reason
    to drop the line, not to refuse to plot two hours of training.

    Args:
        path -- a metrics.jsonl written by the training script

    Returns:
        List of row dicts in file order.
    """
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"  {path}: skipping an unparseable line", file=sys.stderr)
    return latest_attempt(rows)


def latest_attempt(rows: list[dict]) -> list[dict]:
    """
    Collapse a record that spans several attempts down to the one that ran.

    A single run's log or metrics.jsonl is not guaranteed to hold one pass
    through the step range. Two things put a step in there twice: a resume,
    which re-runs from the last checkpoint, and the OOM retry, which rebuilds
    the run in the same container from step 0. The concept arm's log holds
    four attempts -- three killed at step ~360 by a stale watchdog, then the
    one that reached 1,907 -- and plotted raw it is a sawtooth that reads as
    if the loss kept exploding and recovering.

    Last write wins, per (kind, step). The attempt that produced the final
    checkpoint is the one that wrote last at every step it reached, so this
    keeps exactly its curve and nothing else, without needing to know where
    the attempt boundaries were.

    Args:
        rows -- rows in file order, possibly spanning attempts

    Returns:
        One row per (kind, step), ordered by step.
    """
    keep: dict[tuple, dict] = {}
    for row in rows:
        keep[(row.get("kind"), row.get("step"))] = row
    dropped = len(rows) - len(keep)
    if dropped:
        print(f"  collapsed {dropped} superseded row(s) from earlier attempts",
              file=sys.stderr)
    return sorted(keep.values(), key=lambda r: (r.get("step") or 0,
                                                r.get("kind") or ""))


def rolling_median(values: list[float], window: int = 9) -> list[float]:
    """
    Median filter, for the training-loss wash.

    Per-step training loss on a 131k-token batch is noisy enough that the
    trend is hard to see and two runs' raw curves overlap into mud. A median
    rather than a mean so a single spiking batch does not drag the line.

    Args:
        values -- the series
        window -- odd window size; smaller near the ends

    Returns:
        A list the same length as `values`.
    """
    half = window // 2
    out = []
    for i in range(len(values)):
        lo, hi = max(0, i - half), min(len(values), i + half + 1)
        chunk = sorted(values[lo:hi])
        out.append(chunk[len(chunk) // 2])
    return out


def plot(runs: list[tuple[str, list[dict]]], out: str, mode: str = "light",
         title: str = "OpenMythos 300M", skip_tokens: float = 0.0,
         note: str = "") -> str:
    """
    Two stacked panels: loss against tokens, throughput against tokens.

    Loss is plotted against tokens rather than steps because that is the axis
    on which two runs are comparable -- a concept arm runs ~10% slower per
    step and would otherwise appear shifted. Eval points carry markers and a
    direct label on the last one; training loss is a low-alpha wash under a
    median-filtered line, so the trend is readable without hiding the
    variance.

    Args:
        runs  -- (label, rows) pairs, in the order they take color slots
        out   -- PNG path to write
        mode  -- "light" or "dark"; dark uses its own validated steps
        title -- figure title
        skip_tokens -- drop rows before this many tokens. Loss falls from 8.7
                     to 4.2 in the first fifth of a run, which on a shared
                     axis crushes everything after it -- and the gap an A/B is
                     about is a few hundredths of a nat. Rows are filtered
                     rather than the axis clipped, so the axes stay honest
                     about what is drawn; the subtitle says what was skipped.

    Returns:
        The path written.
    """
    if skip_tokens > 0:
        runs = [
            (label, [r for r in rows if r.get("tokens", 0) >= skip_tokens])
            for label, rows in runs
        ]
        runs = [(label, rows) for label, rows in runs if rows]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    ink = INK[mode]
    series = SERIES_LIGHT if mode == "light" else SERIES_DARK

    fig, (ax_loss, ax_tps) = plt.subplots(
        2, 1, figsize=(10, 7.5), sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.0], "hspace": 0.12},
    )
    fig.patch.set_facecolor(ink["surface"])

    for axis in (ax_loss, ax_tps):
        axis.set_facecolor(ink["surface"])
        axis.grid(True, color=ink["grid"], linewidth=0.8, alpha=1.0)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(ink["axis"])
            axis.spines[side].set_linewidth(1.0)
        axis.tick_params(colors=ink["muted"], labelsize=9, length=0)

    end_labels: list[tuple[float, float, str, str]] = []
    for slot, (label, rows) in enumerate(runs):
        color = series[slot % len(series)]
        train = [r for r in rows if r.get("kind") == "train" and r.get("loss") is not None]
        evals = [r for r in rows
                 if r.get("kind") in ("eval", "final") and r.get("eval_loss") is not None]

        if train:
            x = [r["tokens"] / 1e6 for r in train]
            y = [r["loss"] for r in train]
            # The raw series as a wash, the median filter as the line: same
            # hue, so this reads as one series with its variance shown rather
            # than as two series competing for the legend.
            ax_loss.plot(x, y, color=color, linewidth=1.0, alpha=0.28)
            ax_loss.plot(x, rolling_median(y), color=color, linewidth=2.0,
                         label=f"{label} — train")

            tps = [(r["tokens"] / 1e6, r["tok_per_sec"]) for r in train
                   if r.get("tok_per_sec")]
            if tps:
                ax_tps.plot([p[0] for p in tps], [p[1] / 1e3 for p in tps],
                            color=color, linewidth=2.0, label=label)

        if evals:
            ex = [r["tokens"] / 1e6 for r in evals]
            ey = [r["eval_loss"] for r in evals]
            ax_loss.plot(ex, ey, color=color, linewidth=2.0, linestyle=(0, (4, 2)),
                         marker="o", markersize=6, markerfacecolor=ink["surface"],
                         markeredgewidth=1.8, label=f"{label} — eval")
            # One direct label per series, on the last point only. A number on
            # every point is the fastest way to make a loss curve unreadable.
            # Drawn after the loop, because the whole point of an A/B is that
            # the two finals land close together -- 3.9422 over 3.9460 struck
            # through each other until these were spread apart.
            end_labels.append((ex[-1], ey[-1], f"{ey[-1]:.4f}", color))

    # Spread labels that would overlap. The whole point of an A/B is two
    # finals that land close together, so this is the normal case, not an
    # edge case: 3.9422 and 3.9460 struck through each other before this.
    if end_labels:
        lo, hi = ax_loss.get_ylim()
        x_lo, x_hi = ax_loss.get_xlim()
        gap = (hi - lo) * 0.032          # ~one 10pt line at this figure size
        dx = (x_hi - x_lo) * 0.012
        placed: list[float] = []
        for x, y, text, color in sorted(end_labels, key=lambda t: t[1]):
            at = y
            if placed and at - placed[-1] < gap:
                at = placed[-1] + gap
            placed.append(at)
            # Coloured, so a label that had to move is still attributable to
            # its curve without tracing the y-position back.
            ax_loss.text(x + dx, at, text, va="center", ha="left", fontsize=10,
                         color=color, fontweight="medium", clip_on=False)

    ax_loss.set_ylabel("cross-entropy (nats/token)", color=ink["secondary"], fontsize=10)
    ax_tps.set_ylabel("thousand tokens/s", color=ink["secondary"], fontsize=10)
    ax_tps.set_xlabel("tokens seen (millions)", color=ink["secondary"], fontsize=10)
    ax_tps.set_ylim(bottom=0)
    ax_tps.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))

    legend = ax_loss.legend(
        loc="upper right", frameon=False, fontsize=9.5,
        labelcolor=ink["secondary"], handlelength=2.4,
    )
    for text in legend.get_texts():
        text.set_color(ink["secondary"])

    fig.suptitle(title, x=0.125, y=0.975, ha="left",
                 fontsize=14, color=ink["primary"], fontweight="semibold")
    subtitle = ("Solid line: median-filtered training loss over the pale raw "
                "series. Dashed with markers: held-out loss.")
    if skip_tokens > 0:
        subtitle += f"  First {skip_tokens / 1e6:,.0f}M tokens not shown."
    if note:
        subtitle += f"  {note}"
    # Wrap rather than let it run off the canvas. The caveats are the part a
    # reader most needs and the part most likely to be truncated, since they
    # are appended last.
    lines = textwrap.wrap(subtitle, width=128)
    for i, line in enumerate(lines):
        fig.text(0.125, 0.928 - i * 0.019, line, ha="left", fontsize=9,
                 color=ink["muted"])

    # Right margin leaves room for the direct end labels, which sit outside
    # the axes; top grows with the subtitle so a third line cannot collide
    # with the title.
    fig.subplots_adjust(top=0.928 - len(lines) * 0.019 - 0.014,
                        bottom=0.085, left=0.085, right=0.925)
    fig.savefig(out, dpi=160, facecolor=ink["surface"])
    plt.close(fig)
    return out


LOG_TRAIN = re.compile(
    r"step\s+(\d+)/(\d+) \| loss ([\d.]+) \| gnorm ([\d.]+) \| lr ([\d.e+-]+) \| "
    r"([\d,]+) tok/s.*?\| ([\d.]+)B tokens \| ([\d.]+)h / [\d.]+h elapsed, \$([\d.]+) spent"
)
LOG_EVAL = re.compile(r"step\s+(\d+) \| eval loss ([\d.]+)")
# The exit line carries the run's real final eval, which is taken after the
# last periodic one and is the number the run is judged on. Without this the
# recovered curve stops at the last 250-step eval and understates the finish.
LOG_FINAL = re.compile(
    r"Stopped: (.+?)\. step (\d+)/\d+, [\d.]+B tokens, eval loss ([\d.]+)"
)


def rows_from_log(path: str, global_batch_tok: int = 131_072,
                  log_every: int = 20, eval_every: int = 250) -> list[dict]:
    """
    Recover a curve from a run's container log.

    The first 300M run finished before the metrics hook existed, so its only
    record of the curve is its log. Rather than leave that run unplottable --
    which would mean an A/B could never show its control -- the log lines are
    parsed back into the same row shape the hook emits. Steps are converted to
    token counts the same way the training script does, so the x-axis matches
    an instrumented run exactly.

    Args:
        path             -- a captured training log
        global_batch_tok -- tokens per optimizer step, for the token axis
        log_every        -- the run's logging interval, to locate the rows
                            whose throughput the pre-fix timer corrupted
        eval_every       -- the run's eval interval, same purpose

    Returns:
        Rows in the shape read_rows() produces.
    """
    rows = []
    with open(path, errors="replace") as fh:
        for line in fh:
            hit = LOG_TRAIN.search(line)
            if hit:
                step = int(hit.group(1))
                rows.append({
                    "kind": "train",
                    "step": step,
                    "tokens": step * global_batch_tok,
                    "loss": float(hit.group(3)),
                    "grad_norm": float(hit.group(4)),
                    "lr": float(hit.group(5)),
                    "tok_per_sec": float(hit.group(6).replace(",", "")),
                    "hours": float(hit.group(8)),
                    "spend": float(hit.group(9)),
                })
                continue
            hit = LOG_EVAL.search(line)
            if hit:
                step = int(hit.group(1))
                rows.append({
                    "kind": "eval",
                    "step": step,
                    "tokens": step * global_batch_tok,
                    "eval_loss": float(hit.group(2)),
                })
                continue
            hit = LOG_FINAL.search(line)
            if hit:
                step = int(hit.group(2))
                rows.append({
                    "kind": "final",
                    "step": step,
                    "tokens": step * global_batch_tok,
                    "eval_loss": float(hit.group(3)),
                    "stop_reason": hit.group(1),
                })

    # Logs written before 2026-11-11 carry a structurally corrupt throughput
    # sample after every eval that lands mid-window. eval_every=250 is not a
    # multiple of log_every=20, so evals at 250, 750, 1250, 1750 reset the
    # interval timer halfway through a logging window while the rate was
    # still computed as if the window spanned log_every steps -- those four
    # lines read almost exactly 2x high. (Evals at 500, 1000, 1500 fall on a
    # log boundary and are fine, as are checkpoints, which are multiples of
    # log_every.)
    #
    # Identified by that arithmetic rather than by magnitude. A threshold on
    # size also removes the genuine 50-59k tok/s of the first few hundred
    # steps, which is not noise -- it is the prefetch buffer draining, and it
    # is the most interesting thing in the panel. The loss on these rows is
    # correct either way; only the rate is dropped.
    dropped = [
        row for row in rows
        if row.get("kind") == "train" and row.get("tok_per_sec")
        and any(
            row["step"] - log_every < m < row["step"]
            for m in range(eval_every, row["step"] + 1, eval_every)
        )
    ]
    for row in dropped:
        row["tok_per_sec"] = None
    if dropped:
        steps = ", ".join(str(r["step"]) for r in dropped)
        print(f"  {os.path.basename(path)}: dropped throughput at step(s) "
              f"{steps} (pre-2026-11-11 mid-window eval reset)", file=sys.stderr)
    return latest_attempt(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("metrics", nargs="+",
                    help="metrics.jsonl files, one per run; a .log is parsed "
                         "with --from-log")
    ap.add_argument("--from-log", action="store_true",
                    help="inputs are container logs, not metrics.jsonl (for "
                         "runs that predate the metrics hook)")
    ap.add_argument("--out", default="curves.png")
    ap.add_argument("--labels", default="",
                    help="comma-separated labels; defaults to each file's parent dir")
    ap.add_argument("--mode", choices=["light", "dark"], default="light")
    ap.add_argument("--title", default="OpenMythos 300M")
    ap.add_argument("--note", default="",
                    help="one line appended to the subtitle, for a caveat the "
                         "chart cannot show -- e.g. that two runs used "
                         "different hardware, which makes the lower panel a "
                         "record rather than a comparison")
    ap.add_argument("--skip-tokens", type=float, default=0.0,
                    help="drop rows before this many tokens (e.g. 40e6) so the "
                         "warmup does not crush the axis an A/B is read on")
    args = ap.parse_args()

    labels = [s.strip() for s in args.labels.split(",") if s.strip()]
    runs = []
    for i, path in enumerate(args.metrics):
        rows = rows_from_log(path) if args.from_log else read_rows(path)
        if not rows:
            print(f"  {path}: no rows, skipping", file=sys.stderr)
            continue
        if i < len(labels):
            label = labels[i]
        else:
            parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
            label = parent or os.path.basename(path)
        runs.append((label, rows))

    if not runs:
        sys.exit("No metrics to plot.")

    out = plot(runs, args.out, mode=args.mode, title=args.title,
               skip_tokens=args.skip_tokens, note=args.note)
    for label, rows in runs:
        evals = [r for r in rows if r.get("eval_loss") is not None]
        last = evals[-1] if evals else {}
        print(f"  {label:20s} {len(rows):4d} rows | "
              f"final eval {last.get('eval_loss', float('nan')):.4f} | "
              f"{last.get('tokens', 0) / 1e6:,.0f}M tokens")
    print(f"\n  Wrote {out}")


if __name__ == "__main__":
    main()
