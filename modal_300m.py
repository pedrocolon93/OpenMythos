#!/usr/bin/env python3
"""
Pretrain OpenMythos 300M on a rented Modal GPU, under a fixed credit budget.

Modal bills per second with no idle charge, which is the reason to use it for
this rather than a cheaper hourly box: a run that stops itself on its budget
stops costing money at that second.

    pip install modal
    python3 -m modal setup                      # one-time browser login

    modal run modal_300m.py::survey             # ~$1, 10 min: which GPU to rent
    modal run modal_300m.py::calibrate          # ~$0.25: how many tokens fit
    modal run --detach modal_300m.py::train     # the real run, one call

    # Ten hours on an A10 (~$11), sizing its own schedule, surviving a dead
    # leg, and stopping itself if it hangs:
    modal run --detach modal_300m.py::train_long --gpu A10 --hours 10

    modal run modal_300m.py::status             # free: progress and failures
    modal run modal_300m.py::status --download latest

Three things stop this from quietly spending money, because a rented run bills
per second whether or not it is making progress:

  * The stall watchdog. `Budget` only gets to check the clock between steps,
    so it cannot see a hang *inside* one — and the likely hang here is the
    dataloader blocking on an HTTP read from the FineWeb-Edu stream. A thread
    watches a heartbeat and exits the process (status 75) if the loop goes
    quiet for `MYTHOS_STALL_MINUTES`, default 20. Exiting ends the container,
    and ending the container is what stops the meter.
  * `retries=0`, set explicitly. A retrying function would pay for container
    boots on a crash loop; a leg that dies propagates and ends the chain
    instead, and `train_long` also stops on its own if a leg advances no
    steps.
  * The function timeout, as the last line of defence rather than the first.
    It is the one exit that does NOT checkpoint, which is why the budget is
    always set below it.

Checkpoints are committed as they are written, not at the end. On Modal a
volume write only survives the container once `commit()` has returned, so
without that a ten-hour run killed by any of the three exits above would keep
nothing.

Run `survey` before deciding the hardware and `calibrate` before deciding the
token budget. Neither is ceremony:

  * `survey` exists because this model's bottleneck is not known to be
    arithmetic. The 9.8% MFU the sibling dim-768 run measured was traced to
    the MoE dispatch loop and fixed (`moe_dispatch="batched"`, 11.7x end to
    end on MPS; see docs/renting-a-gpu.md), but that fix has never been
    measured on CUDA. If it carries over, the model is FLOP-bound and the
    biggest card wins; if a different launch-overhead wall waits on CUDA, the
    cheapest card with enough memory wins instead. Those predict opposite
    orderings, and five minutes per card settles it.
  * `calibrate` exists because the token target sets the cosine schedule and
    so must be fixed before the run starts. Size it from a guessed MFU and
    the run either stops with its learning rate halfway down the cosine, or
    finishes hours early with credit unspent.

`train` is one function call and so is capped at Modal's 24h function limit.
`train_long` chains resumed calls over the same checkpoint volume, which is
how a run outlasts that cap — needed to spend a budget on a cheap card, since
$26 of L4 at $0.80/h is 32h and does not fit in one call. It is also what
makes a dead leg survivable: the next one resumes instead of starting over.

`--detach` on the real run matters: without it, closing the laptop kills the
app. Watch it with `modal app logs <app-id>` (printed on launch) or at
modal.com/apps; `status` reports progress and the reason each leg stopped
without renting anything, and pulls the weights down.
"""

import modal

# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------

# Modal list price in $/hour, VRAM in GB, and the microbatch that fits it.
# 304M parameters plus fp32 Adam moments is ~3.7GB before activations; eight
# retained loop passes are what actually sets the microbatch, which is why the
# microbatch column tracks memory and not price. Prices checked against
# modal.com/pricing on 2026-10-18 and the A10's re-checked 2026-11-11; if one
# is stale the only effect is that the logged spend drifts from the invoice.
#
# The microbatch column is now derived from a measurement rather than from
# that arithmetic, because the arithmetic was wrong. An A10 run at microbatch
# 4 OOM'd on its first step on 2026-11-11, having allocated 21.57GiB of the
# 22.06GiB the card actually exposes (24GB nominal, ~2GB kept by the driver).
# Backing the fixed cost out of that:
#
#     fp32 weights + grads + Adam m,v   304.5M x 4 x 4B  =  4.87 GB
#     activations at microbatch 4                        = 16.70 GB
#     ---------------------------------------------------------------
#     per 1024-token sequence                            =  4.17 GB
#
# 4.17GB of activations for ONE sequence of a 300M model is the architecture
# showing up in the memory bill: eight retained loop iterations, each with its
# own MLA and MoE activations, plus the batched dispatch's padded
# (n_experts, capacity, dim) buffer. The 11.7x dispatch speedup buys part of
# its speed with memory -- the masked loop it replaced never materialized that
# buffer.
#
# Each row below is the largest microbatch that fits in 88% of the card, the
# remaining 12% covering fragmentation and the cross_entropy logits spike
# (which is where the A10 actually died). The old table would have OOM'd the
# A100-40GB too, at 38.3GB of 39.5.
#
# If a row still OOMs, halve it: `grad_accum` is derived as
# 131_072 // (micro_batch * seq_len), so tokens per step stay at 131,072 and
# the cosine schedule is untouched. Throughput drops -- microbatch 2 means 64
# sequential microbatches per step instead of 32 -- but the run's shape does
# not.
HARDWARE = {
    #              $/h   GB  microbatch (est. GB used)
    "H100":      (3.95,  80, 8),    # measured: 12 does not fit (76.8/79.2)
    "A100-80GB": (2.50,  80, 8),    # measured: 12 does not fit (76.8/79.2)
    "L40S":      (1.95,  48, 8),    # 38.3
    "A100-40GB": (2.10,  40, 6),    # 29.9
    "A10":       (1.10,  24, 2),    # 13.2  <- measured: 4 does not fit
    "L4":        (0.80,  24, 2),    # 13.2
}

# What `train` rents. Change this to whatever `survey` ranks first.
#
# A10 (24GB, $1.10/h) is the default because this budget buys wall clock, not
# scale: $11 of A10 is ten hours, where the same ten hours of A100-80GB is
# $25 and leaves nothing for a second attempt. 24GB is the tightest memory
# here, so A10 is the row most likely to need its microbatch halved — see the
# note on the table above for why that costs throughput and nothing else.
#
# It is NOT the best card per token. Holding
# MFU constant at the 9.8% the sibling dim-768 run measured, $26 buys:
#
#     H100       6.6h   41,100 tok/s   0.97B tokens
#     L40S      13.3h   15,000 tok/s   0.72B
#     A100-80GB 10.4h   13,000 tok/s   0.49B
#     A10       23.6h    5,200 tok/s   0.44B
#
# The H100 is 3.2x the arithmetic for 1.6x the price, so if this model is
# FLOP-bound the H100 wins outright. If it is launch-overhead-bound the extra
# arithmetic is unusable and the cheapest card with enough memory wins. The
# dispatch fix should have moved it into the first camp — but that was measured
# on MPS, not CUDA, so `survey` is what confirms which camp it is actually in.
# The rows above were computed at the OLD 9.8% MFU and are now pessimistic.
GPU = "A10"

# What is actually available to spend. The Starter plan's monthly credit is
# $30; the margin covers the survey, the calibration, the image build's CPU
# minutes and the volume.
CREDIT_BUDGET = 26.00

# Set from the number `calibrate` prints. The default is deliberately
# pessimistic rather than optimistic: a target that is too small finishes
# early with a fully annealed learning rate and unspent credit, which is
# recoverable, while one that is too large gets guillotined mid-cosine, which
# is not.
TARGET_TOKENS = 400_000_000

# Modal caps a single function at 24h. The budget is kept below the timeout
# so the run stops itself and checkpoints, rather than being killed.
TIMEOUT_HOURS = 12

# Chinchilla-optimal tokens for 304M stored parameters, for the honesty line
# in the calibration report.
CHINCHILLA_TOKENS = 6.1e9


# ---------------------------------------------------------------------------
# Image and storage
# ---------------------------------------------------------------------------

# Every version here is one the training script was actually exercised
# against locally, not a plausible-looking pin. `datasets` matters most:
# the loader calls `IterableDataset.shard(num_shards=, index=)`, which is
# what splits the stream into the training and held-out halves, and a
# version that renamed or dropped it would fail only after the GPU is rented
# and the image is built.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.11.0",
        "transformers==5.6.2",
        "datasets==4.8.5",
        "loguru==0.7.3",
        "hf_transfer==0.1.9",
    )
    .env(
        {
            # Streaming FineWeb-Edu is the one part of this that can be
            # network-bound rather than GPU-bound, and paying by the second to
            # wait on HTTP is an expensive way to discover that.
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": "/cache/hf",
            "TOKENIZERS_PARALLELISM": "false",
            # Suggested by the A10 OOM itself. This model allocates a few
            # large short-lived buffers per loop iteration (the padded expert
            # dispatch among them), which is the pattern that fragments a
            # caching allocator; expandable segments let it give the space
            # back instead of stranding it.
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_python_source("open_mythos")
    .add_local_dir("training", remote_path="/root/training")
)

ckpt_vol = modal.Volume.from_name("openmythos-300m-ckpts", create_if_missing=True)
cache_vol = modal.Volume.from_name("openmythos-hf-cache", create_if_missing=True)
# ConceptNet/Numberbatch tables, uploaded once with
#   modal volume put openmythos-concept-data data/concept_table_gpt2.pt
# They are CC-BY-SA 4.0 and are deliberately NOT baked into the image, which
# would redistribute them; this volume is private to the workspace.
concept_vol = modal.Volume.from_name("openmythos-concept-data", create_if_missing=True)

app = modal.App("openmythos-300m")

VOLUMES = {"/ckpts": ckpt_vol, "/cache": cache_vol, "/concept": concept_vol}

# Path of the real table inside the container, once the volume is mounted.
CONCEPT_TABLE = "/concept/concept_table_gpt2.pt"

# Live metrics, keyed by run name. A modal.Dict is readable from anywhere
# while the run is still going, which is the point: the alternative is
# scraping numbers back out of container logs after the fact, or waiting
# two hours for the summary. Rows also go to metrics.jsonl on the checkpoint
# volume, which is what survives a container that dies before it can write
# a summary -- the Dict is for watching, the file is the record.
metrics_dict = modal.Dict.from_name("openmythos-300m-metrics", create_if_missing=True)


# ---------------------------------------------------------------------------
# Running the training script
# ---------------------------------------------------------------------------


def _run(target_tokens: int, max_hours: float, rate: float, micro_batch: int,
         ckpt_dir: str, on_checkpoint=None, stall_minutes: float = 20.0,
         concept: dict | None = None, seed: int = 0,
         metrics_key: str = "") -> dict:
    """
    Import the training script and run it with the budget wired in.

    Imported by path rather than by name because the module name begins with a
    digit, which `import` cannot express. The environment variables are that
    script's documented outside knobs; every other setting of the run is a
    literal in `training/300m_fine_web_edu.py`, so a run's configuration can
    be read off one file.

    Args:
        target_tokens -- token budget, which also sets the cosine schedule
        max_hours     -- wall-clock stop
        rate          -- $/hour, for the spend figures in the log
        micro_batch   -- sequences per forward; set by the card's memory
        ckpt_dir      -- directory on the mounted volume to checkpoint into
        on_checkpoint -- called after each save; pass the volume's `commit` to
                         make checkpoints survive a killed container
        stall_minutes -- idle time the training loop's watchdog treats as a
                         hang, after which it exits rather than keep billing
        concept       -- None leaves the ConceptNet channel off. A dict turns
                         it on: keys sites, combiner, gate_init, max_span,
                         walk, router, router_paths, router_mode,
                         router_gate_init, router_mem_gate_init, any of which
                         may be omitted to take the script's default.
        seed          -- base-weight seed. An arm and its control must share
                         it, or they differ by their initialization as well as
                         by the channel.
        metrics_key    -- key in the shared `metrics_dict` to publish the
                         live curve under. Empty disables the live feed;
                         metrics.jsonl is written either way.

    Returns:
        The training script's summary dict.
    """
    import importlib.util
    import os
    import sys

    os.environ["MYTHOS_TARGET_TOKENS"] = str(target_tokens)
    os.environ["MYTHOS_MAX_HOURS"] = str(max_hours)
    os.environ["MYTHOS_RATE_PER_HR"] = str(rate)
    os.environ["MYTHOS_MICRO_BATCH"] = str(micro_batch)
    os.environ["MYTHOS_CKPT_DIR"] = ckpt_dir
    os.environ["MYTHOS_STALL_MINUTES"] = str(stall_minutes)
    os.environ["MYTHOS_SEED"] = str(seed)

    # The real table always labels eval positions, for the control too, so the
    # two arms' category numbers mean the same thing. Setting the channel on
    # is a separate variable.
    os.environ["MYTHOS_CATEGORY_TABLE"] = CONCEPT_TABLE
    if concept is not None:
        os.environ["MYTHOS_CONCEPT_TABLE"] = CONCEPT_TABLE
        for key, value in concept.items():
            os.environ[f"MYTHOS_CONCEPT_{key.upper()}"] = str(value)
    else:
        os.environ.pop("MYTHOS_CONCEPT_TABLE", None)

    sys.path.insert(0, "/root/training")
    spec = importlib.util.spec_from_file_location(
        "mythos_300m_train", "/root/training/300m_fine_web_edu.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # The live feed. Seeded from whatever is already under this key so a
    # resumed leg extends its run's curve instead of truncating it to its own
    # steps, and republished whole on every row because a Dict value is
    # replaced, not appended to. A curve is ~95 rows per 1,900-step run, so
    # the rewrite is cheap and, unlike a read-modify-write, cannot interleave
    # badly with itself.
    on_metrics = None
    if metrics_key:
        rows = list(metrics_dict.get(metrics_key, []))

        def on_metrics(row, _rows=rows, _key=metrics_key):  # noqa: F811
            _rows.append(row)
            metrics_dict[_key] = _rows

    # Halve the microbatch and retry, in this same container, until it fits.
    #
    # The table in HARDWARE is a starting guess, and three successive guesses
    # were wrong: microbatch 4 OOM'd an A10 at 21.6 of 22.1GiB, then 12 OOM'd
    # both 80GB cards at 76.8 of 79.2. Activation memory does not scale the
    # way the arithmetic suggested, so predicting it is the wrong approach --
    # each wrong guess otherwise costs a fresh container boot and a rented
    # minute to discover, and that is a bad way to spend a $30 credit.
    #
    # Retrying here instead costs only the seconds already burnt, because the
    # container and the built image are still warm. Halving is safe for the
    # run's shape: grad_accum is derived as 131_072 // (micro_batch *
    # seq_len), so tokens per step stay fixed and the cosine schedule does not
    # move. Only throughput pays.
    import gc

    import torch

    while True:
        os.environ["MYTHOS_MICRO_BATCH"] = str(micro_batch)
        try:
            return module.main(on_checkpoint=on_checkpoint, on_metrics=on_metrics)
        except torch.OutOfMemoryError:
            if micro_batch <= 1:
                # Nothing left to halve. A single sequence not fitting is a
                # real answer about this card, not something to retry.
                print("OOM at microbatch 1: this card cannot hold one "
                      "sequence of this model. Rent a bigger one.")
                raise
            micro_batch //= 2
            print(f"OOM -> retrying at microbatch {micro_batch} "
                  f"(grad_accum rises to keep tokens/step fixed)")
            # Disarm the failed attempt's stall watchdog before building the
            # next one. It is a daemon thread, so it outlived the main() that
            # armed it, and it is still counting from its last beat -- which
            # was before the OOM. Left armed, it hard-exits this container
            # roughly 20 minutes from now, killing a retry that is training
            # perfectly well. That is not a guess: on 2026-11-11 it happened
            # three times in a row on this exact path, each attempt dying at
            # step ~360 two seconds after a healthy log line, and it read for
            # all the world like a hardware stall.
            module.Watchdog.stop_all()
            # The failed attempt's model, optimizer and graph are unreachable
            # now that main() has unwound; make the allocator actually give
            # the memory back before rebuilding.
            gc.collect()
            torch.cuda.empty_cache()


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=25 * 60,
              retries=0)
def measure(gpu_name: str = GPU, minutes: float = 6.0) -> dict:
    """
    Time the real training loop on whatever GPU this container was given.

    Runs a slice of the actual loop — same model, same batch shape, same
    streaming data — rather than a synthetic benchmark, because the thing most
    likely to be slow here is not the matmuls. A FLOP microbenchmark would
    miss the Python expert-dispatch loop entirely and report a figure several
    times too high.

    `gpu_name` is what this reports and prices itself as; the hardware itself
    comes from the decorator or from `with_options(gpu=...)` at the call site.
    The two are set together by `survey` and must not be set apart, or the
    report prices the wrong card.

    Args:
        gpu_name -- key into HARDWARE, for the price and the microbatch
        minutes  -- wall clock to spend measuring

    Returns:
        The summary dict, plus `gpu`, `rate` and `tokens_per_dollar`.
    """
    rate, _vram, micro_batch = HARDWARE[gpu_name]
    summary = _run(
        # Large enough that the measurement is never the thing that stops the
        # run — `minutes` should be. Warmup is 100 steps, so this leaves it.
        target_tokens=4_000_000_000,
        max_hours=minutes / 60.0,
        rate=rate,
        micro_batch=micro_batch,
        # Container-local, NOT the volume. It was /ckpts/measure-<gpu>, which
        # kept a measurement's checkpoints on durable storage -- so measuring
        # the same card twice made the second run RESUME from the first, and
        # report its cumulative step count against one run's elapsed time.
        # That inflated an A10 measurement by 2.3x (21 cumulative steps, only
        # 10 of them new) and very nearly picked the wrong GPU. /tmp dies with
        # the container, so a probe is always a cold start and can never
        # become something the real run resumes from either.
        ckpt_dir="/tmp/measure",
    )
    summary["gpu"] = gpu_name
    summary["rate"] = rate
    # Not the value from HARDWARE: `_run` may have halved it to make it fit,
    # and reporting the guess instead of what actually ran would put a
    # microbatch in the survey table that OOMs the moment it is used.
    summary.setdefault("micro_batch", micro_batch)
    summary["tokens_per_dollar"] = summary["tok_per_sec"] * 3600.0 / rate
    return summary


@app.function(image=image, gpu=GPU, volumes=VOLUMES,
              timeout=TIMEOUT_HOURS * 60 * 60, retries=0)
def train(gpu_name: str = GPU, hours: float | None = None,
          target_tokens: int = TARGET_TOKENS,
          budget: float = CREDIT_BUDGET,
          run: str = "", concept: str = "", sites: str = "e",
          combiner: str = "mean", gate_init: float = 0.0,
          router: str = "none", seed: int = 0) -> dict:
    """
    One leg of the real run. Resumes from `/ckpts` if an earlier leg left anything.

    Stops on whichever comes first: the token target, the wall-clock budget,
    or Modal's function timeout. The first two write a checkpoint on the way
    out; the third does not, which is why the budget is set below the timeout
    and why the script checkpoints every 500 steps.

    Every argument has a module-level default, so `train.remote()` is still
    the one-shot run. They exist because a longer run must not require editing
    this file: `train_long` drives several legs through here, and the GPU and
    the timeout it needs are per-call, applied with `.with_options()` at the
    call site rather than baked into the decorator above.

    `target_tokens` sets the cosine schedule, so every leg of one run must be
    given the same value. Passing a different one to a resumed leg does not
    extend the run, it rescales the learning-rate curve underneath a model
    halfway along the old one.

    Args:
        gpu_name      -- key into HARDWARE; must match the card actually
                         attached by the decorator or `.with_options(gpu=)`,
                         since it is what the spend figures are priced from
        hours         -- wall clock for this leg; None means as much as the
                         budget affords, capped just under the timeout
        target_tokens -- token budget for the WHOLE run, not this leg
        budget        -- dollars this leg may spend
        run           -- subdirectory of /ckpts to train in. An A/B MUST set
                         this: `_list_ckpts` resumes from the newest
                         checkpoint in its directory, so a second arm pointed
                         at the bare /ckpts would resume from the first arm's
                         weights instead of starting its own run.
        concept       -- "" leaves the ConceptNet channel off; any other value
                         ("on" reads clearest) turns it on
        sites         -- comma-separated subset of embed,e,attn
        combiner      -- mean | attend | cross
        gate_init     -- starting value of the per-site gates. At 0 the arm is
                         bit-identical to its control at step 0 and has to
                         learn to open the gate, which is the conservative
                         test; a small positive value buys the layers behind
                         the gate some early gradient.
        router        -- none | mix; needs attn in `sites` and combiner attend
        seed          -- base-weight seed, shared with the control

    Returns:
        The training script's summary dict.
    """
    import os

    rate, _vram, micro_batch = HARDWARE[gpu_name]
    if hours is None:
        hours = min(budget / rate, TIMEOUT_HOURS - 0.25)
    concept_cfg = None
    if concept:
        concept_cfg = {
            "sites": sites,
            "combiner": combiner,
            "gate_init": gate_init,
            "router": router,
        }
    ckpt_dir = f"/ckpts/{run}" if run else "/ckpts"
    if run:
        os.makedirs(ckpt_dir, exist_ok=True)
    summary = _run(
        metrics_key=run or "main",
        target_tokens=target_tokens,
        max_hours=hours,
        rate=rate,
        micro_batch=micro_batch,
        ckpt_dir=ckpt_dir,
        concept=concept_cfg,
        seed=seed,
        # Committing after every save, not just at the end, is what makes a
        # killed run recoverable: a volume write only survives the container
        # once commit() has returned.
        on_checkpoint=ckpt_vol.commit,
    )
    ckpt_vol.commit()

    print()
    print("=" * 72)
    print(f"  {gpu_name} at ${rate:.2f}/h  ->  {ckpt_dir}")
    for key in ("steps", "tokens", "tok_per_sec", "tflops", "mfu",
                "eval_loss", "hours", "stop_reason"):
        print(f"  {key:>14}: {summary[key]}")
    print(f"  {'est. spend':>14}: ${summary['hours'] * rate:.2f}")
    if summary.get("concept"):
        print(f"  {'concept':>14}: {summary['concept']}")
    if summary.get("eval_categories"):
        for name, row in summary["eval_categories"].items():
            print(f"  {name:>14}: {row['loss']:.4f}  ({row['tokens']:,} tok)")
    print("=" * 72)
    return summary


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=60 * 60, retries=0)
def score(ckpt: str, batches: int = 64, micro_batch: int = 8) -> dict:
    """
    Re-score one finished checkpoint on a fixed slice of the held-out shard.

    An A/B cannot be read off the two runs' own final eval numbers: the in-run
    eval iterator walks forward through the held-out stream, so two runs that
    ended at different steps scored different tokens. This asks both arms the
    same questions -- always the first `batches` microbatches of shard 1 --
    and labels every position with the real table, controls included.

    Args:
        ckpt        -- path on the volume, e.g. "step_0001907.pt" or
                       "concept-attend/step_0001907.pt"
        batches     -- microbatches to score; 64 is ~524k tokens
        micro_batch -- sequences per forward

    Returns:
        {"loss", "tokens", "categories", "step", "concept"} plus "ckpt".
    """
    import importlib.util
    import os
    import sys

    sys.path.insert(0, "/root/training")
    spec = importlib.util.spec_from_file_location(
        "mythos_300m_train", "/root/training/300m_fine_web_edu.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    path = os.path.join("/ckpts", ckpt.lstrip("/"))
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is not on the volume")
    out = module.score_checkpoint(
        path, CONCEPT_TABLE, batches=batches, micro_batch=micro_batch
    )
    out["ckpt"] = ckpt
    return out


# ---------------------------------------------------------------------------
# Local entrypoints
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def survey(gpus: str = "H100,A100-80GB,A10", minutes: float = 5.0):
    """
    Time the loop on several cards and rank them by tokens per dollar.

    Sequential, not parallel: these share one HF cache volume, and the point
    is a clean throughput number per card rather than finishing sooner. Three
    cards at five minutes costs well under a dollar, against a $26 decision.

    The default three span the hypothesis: the most arithmetic per second,
    the card with the most memory, and a cheap one. If throughput tracks price
    the model is FLOP-bound and the H100 wins; if the three come back within
    spitting distance of each other it is overhead-bound and the A10 wins by
    costing a third as much per hour.

    A card whose memory cannot hold the configured microbatch fails here with
    a CUDA OOM rather than silently training something smaller. That is the
    intended outcome — it is a real answer about that card.
    """
    results = []
    for name in [g.strip() for g in gpus.split(",") if g.strip()]:
        if name not in HARDWARE:
            print(f"  {name}: not in HARDWARE, skipping")
            continue
        print(f"\n--- measuring {name} ({minutes:.0f} min) ---")
        try:
            results.append(
                measure.with_options(gpu=name).remote(gpu_name=name, minutes=minutes)
            )
        except Exception as exc:  # OOM, capacity, or anything else per-card
            print(f"  {name} failed: {type(exc).__name__}: {exc}")

    if not results:
        print("\nNothing measured.")
        return

    results.sort(key=lambda r: -r["tokens_per_dollar"])
    print()
    print("=" * 78)
    print(f"  {'GPU':<12} {'$/h':>6} {'mb':>3} {'tok/s':>9} {'TFLOP/s':>8} "
          f"{'MFU':>6} {'tok/$':>10} {'tokens for $' + str(int(CREDIT_BUDGET)):>16}")
    for r in results:
        mfu = f"{100 * r['mfu']:.1f}%" if r["mfu"] else "   —"
        buys = r["tokens_per_dollar"] * CREDIT_BUDGET
        print(f"  {r['gpu']:<12} {r['rate']:>6.2f} {r['micro_batch']:>3} "
              f"{r['tok_per_sec']:>9,.0f} {r['tflops']:>8.1f} {mfu:>6} "
              f"{r['tokens_per_dollar'] / 1e6:>9.1f}M {buys / 1e9:>15.2f}B")
    best = results[0]
    print()
    print(f"  Best tokens per dollar: {best['gpu']}")
    print(f"    Set GPU = \"{best['gpu']}\" and run calibrate.")
    print("=" * 78)


@app.local_entrypoint()
def calibrate(minutes: float = 6.0):
    """
    Measure the chosen GPU and print the TARGET_TOKENS the budget affords.

    The printed target is 10% under the measurement so the cosine schedule
    finishes inside the budget rather than being cut off by it.
    """
    summary = measure.remote(gpu_name=GPU, minutes=minutes)
    rate = summary["rate"]
    hours = CREDIT_BUDGET / rate
    affordable = summary["tok_per_sec"] * hours * 3600.0
    target = int(affordable * 0.9 / 1e7) * 10_000_000
    mfu = summary["mfu"]

    print()
    print("=" * 72)
    print(f"  Measured on {summary['device']}  ({GPU} @ ${rate:.2f}/h)")
    print(f"    {summary['tok_per_sec']:>14,.0f} tok/s")
    print(f"    {summary['tflops']:>14.1f} TFLOP/s"
          + (f"   ({100 * mfu:.1f}% MFU)" if mfu else ""))
    print(f"    {summary['gflops_per_tok']:>14.2f} GFLOP/token (6N)")
    print()
    print(f"  ${CREDIT_BUDGET:.2f} buys {hours:.1f}h = {affordable / 1e9:.2f}B tokens")
    print(f"  Chinchilla-optimal for 304M is {CHINCHILLA_TOKENS / 1e9:.1f}B, so this")
    print(f"  run is undertrained by {CHINCHILLA_TOKENS / max(affordable, 1):.1f}x. "
          "Expected at this budget.")
    print()
    print(f"  Set TARGET_TOKENS = {target:_}")
    print("=" * 72)


@app.local_entrypoint()
def status(download: str = "", to: str = "."):
    """
    Show what is on the checkpoint volume, and optionally pull a file down.

    This is the "did it work, and where is the model" command. It needs no GPU
    and costs nothing, so it is safe to run against a detached run at any
    point — including while it is still training, since checkpoints are
    committed as they are written.

    Reads `runs.jsonl`, which each finished leg appends a line to. That file
    is the durable record of why a run stopped: the container's logs say more
    but are gone once it is reaped, and a leg killed by the stall watchdog or
    the function timeout writes no line at all, which is itself the signal
    that something went wrong rather than merely ended.

    Args:
        download -- a filename from the listing, or "latest" for the newest
                    checkpoint; empty just lists
        to       -- local directory to write the download into

    A 3.7GB checkpoint over this path is slower than the CLI, which does it
    in parallel chunks:

        modal volume get openmythos-300m-ckpts step_0012000.pt .
    """
    import json
    import os
    import time

    try:
        entries = ckpt_vol.listdir("/", recursive=True)
    except Exception as exc:
        print(f"  Could not read the volume: {type(exc).__name__}: {exc}")
        print("  If no run has started yet, this is expected — the volume is")
        print("  created on first use.")
        return

    files = [e for e in entries if getattr(e, "size", 0) > 0]
    if not files:
        print("  Volume is empty: no run has checkpointed yet.")
        return

    ckpts = sorted(
        (e for e in files if e.path.endswith(".pt") and "measure-" not in e.path),
        key=lambda e: e.path,
    )

    print("=" * 78)
    print(f"  openmythos-300m-ckpts — {len(files)} files, "
          f"{sum(e.size for e in files) / 1e9:.2f}GB")
    print("=" * 78)
    for e in sorted(files, key=lambda e: e.mtime):
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(e.mtime))
        tag = "  <- newest checkpoint" if ckpts and e.path == ckpts[-1].path else ""
        print(f"  {when}  {e.size / 1e6:>9.1f}MB  {e.path}{tag}")

    # The run history, newest last.
    history = [e for e in files if e.path.endswith("runs.jsonl")]
    if history:
        print()
        print("  Run history (runs.jsonl):")
        raw = b"".join(ckpt_vol.read_file(history[0].path.lstrip("/")))
        for line in raw.decode().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            mfu = f"{100 * r['mfu']:.1f}%" if r.get("mfu") else "—"
            print(f"    step {r['steps']:>7,} | {r['tokens'] / 1e9:>6.3f}B tok "
                  f"| loss {r['eval_loss']:.4f} | {r['tok_per_sec']:>7,.0f} tok/s "
                  f"| MFU {mfu:>6} | {r['hours']:.2f}h | {r['stop_reason']}")
    else:
        print()
        print("  No runs.jsonl. Either nothing has finished a leg yet, or a leg")
        print("  was killed before it could write one (stall watchdog, function")
        print("  timeout, or OOM). Check `modal app logs` for which.")

    if not download:
        if ckpts:
            print()
            print("  Pull the newest down with:  modal run modal_300m.py::status "
                  "--download latest")
        return

    name = ckpts[-1].path if download == "latest" else download
    if not any(e.path == name or e.path == "/" + name for e in files):
        print(f"\n  {name}: not on the volume.")
        return

    dest = os.path.join(to, os.path.basename(name))
    print(f"\n  Downloading {name} -> {dest}")
    written = 0
    with open(dest, "wb") as fh:
        for chunk in ckpt_vol.read_file(name.lstrip("/")):
            fh.write(chunk)
            written += len(chunk)
    print(f"  Wrote {written / 1e6:.1f}MB to {dest}")


@app.local_entrypoint()
def train_long(gpu: str = GPU, hours: float = 0.0,
               budget: float = CREDIT_BUDGET,
               target_tokens: int = 0,
               auto_target: bool = True,
               hours_per_leg: float = TIMEOUT_HOURS - 0.25,
               max_legs: int = 12,
               run: str = "", concept: str = "", sites: str = "e",
               combiner: str = "mean", gate_init: float = 0.0,
               router: str = "none", seed: int = 0):
    """
    Train for longer than one function call allows, by chaining resumed legs.

    Modal caps a single function at 24h, which is a cap on one call, not on a
    run: `train` already resumes from `/ckpts`, so a run longer than the cap
    is a sequence of legs over the same volume. Each leg trains until its own
    wall clock runs out, checkpoints on the way out, and the next one picks up
    at that step.

    What actually limits the run is money, not the cap. The whole credit is
    $30, so at the A100-80GB's $2.50/h the chain ends after ~10h whether it
    is one leg or five. Chaining buys two things that matter anyway: a run
    that survives a leg dying (the next leg resumes instead of starting over),
    and the ability to spend a budget larger than 24h affords on a cheap card
    — $26 of L4 at $0.80/h is 32h, which does not fit in one call.

    Every leg is given the same `target_tokens`, so the cosine schedule is one
    curve across the whole chain rather than being restarted per leg.

    The loop stops on the first of: the token target reached, the budget spent,
    `max_legs` legs, or a leg that made no progress. That last guard is the
    important one — without it a leg that dies on startup would be retried
    until the budget was gone, paying for container boots.

    Args:
        gpu           -- key into HARDWARE; the card every leg rents
        hours         -- total wall clock to train for; 0 means "whatever the
                         budget affords". Given both, the stricter wins, so
                         `--hours 10` on a $26 budget stops at ten hours and
                         `--budget 5` stops at $5 whichever comes first
        budget        -- dollars for the whole chain, not per leg
        target_tokens -- token target for the whole run; sets the schedule.
                         0 with auto_target on means measure it
        auto_target   -- measure throughput for a few minutes first and set
                         the token target from it
        hours_per_leg -- wall clock per leg, kept under Modal's 24h cap
        max_legs      -- hard stop on the number of legs
        run           -- subdirectory of /ckpts for this run's checkpoints.
                         Required for an A/B: two arms sharing /ckpts would
                         resume from each other.
        concept       -- "" leaves the ConceptNet channel off, anything else
                         turns it on
        sites, combiner, gate_init, router, seed -- passed to `train`; see
                         there. An arm and its control must share `seed`.

    Run it detached, or closing the laptop ends the chain at the current leg:

        modal run --detach modal_300m.py::train_long --gpu A10 --hours 10
    """
    if gpu not in HARDWARE:
        print(f"  {gpu}: not in HARDWARE ({', '.join(HARDWARE)})")
        return

    rate, vram, micro_batch = HARDWARE[gpu]
    hours_per_leg = min(hours_per_leg, TIMEOUT_HOURS - 0.25)

    # Hours and dollars are two spellings of the same limit; keep the stricter
    # one so neither can be overrun by naming the other.
    if hours > 0:
        budget = min(budget, hours * rate)

    print("=" * 78)
    print(f"  {gpu}: {vram}GB, ${rate:.2f}/h, microbatch {micro_batch}")
    print(f"  Budget ${budget:.2f} = {budget / rate:.2f}h, "
          f"in legs of <={hours_per_leg:.2f}h (max {max_legs})")
    print("=" * 78)

    spent = 0.0
    last_steps = -1
    summary = None

    # Sizing the token target before the run rather than guessing it. The
    # target sets total_steps and so the cosine schedule, so getting it wrong
    # is not a rounding error: too high and the run is guillotined with its
    # learning rate halfway down, too low and it anneals early and sits idle.
    # Five minutes on the same card is the cheapest way to not guess, and on
    # an A10 it costs about a dime.
    if target_tokens <= 0:
        if not auto_target:
            print("  Need --target-tokens, or --auto-target to measure one.")
            return
        print("\n--- measuring throughput to size the schedule (5 min) ---")
        probe = measure.with_options(gpu=gpu, timeout=25 * 60).remote(
            gpu_name=gpu, minutes=5.0
        )
        spent += probe["hours"] * rate
        usable_hours = max(budget - spent, 0.0) / rate
        affordable = probe["tok_per_sec"] * usable_hours * 3600.0
        # 10% under, so the schedule finishes inside the budget instead of
        # being cut off by it.
        target_tokens = max(10_000_000, int(affordable * 0.9 / 1e7) * 10_000_000)
        mfu = probe["mfu"]
        print(f"  {probe['tok_per_sec']:,.0f} tok/s on {probe['device']}"
              + (f"  ({100 * mfu:.1f}% MFU)" if mfu else ""))
        print(f"  ${budget - spent:.2f} left = {usable_hours:.2f}h "
              f"-> target {target_tokens / 1e9:.2f}B tokens")
        print(f"  (Chinchilla-optimal for 304M is "
              f"{CHINCHILLA_TOKENS / 1e9:.1f}B; this run is "
              f"{CHINCHILLA_TOKENS / max(target_tokens, 1):.0f}x undertrained, "
              "expected at this budget.)")

    for leg in range(1, max_legs + 1):
        remaining = budget - spent
        # Under a tenth of an hour of credit left buys a container boot and
        # little else, so stop rather than pay to start one.
        if remaining <= rate * 0.1:
            print(f"\n  Budget spent (${spent:.2f} of ${budget:.2f}). Stopping.")
            break

        leg_hours = min(hours_per_leg, remaining / rate)
        print(f"\n--- leg {leg}/{max_legs}: {leg_hours:.2f}h, "
              f"${remaining:.2f} left ---")

        summary = train.with_options(
            gpu=gpu, timeout=int((leg_hours + 0.5) * 3600),
        ).remote(
            gpu_name=gpu,
            hours=leg_hours,
            target_tokens=target_tokens,
            budget=remaining,
            run=run,
            concept=concept,
            sites=sites,
            combiner=combiner,
            gate_init=gate_init,
            router=router,
            seed=seed,
        )

        spent += summary["hours"] * rate
        print(f"  leg {leg}: step {summary['steps']:,}, "
              f"{summary['tokens'] / 1e9:.3f}B tokens, "
              f"eval loss {summary['eval_loss']:.4f}, "
              f"${spent:.2f} spent of ${budget:.2f}")

        if summary["stop_reason"].startswith("reached the token target"):
            print(f"\n  Hit the token target at step {summary['steps']:,}.")
            break

        # A leg that resumed and advanced nothing will not advance on a retry
        # either; paying for more container boots to find out is the one
        # failure mode of a chain that a single call does not have.
        if summary["steps"] <= last_steps:
            print(f"\n  Leg {leg} made no progress (step {summary['steps']:,} "
                  f"<= {last_steps:,}). Stopping rather than retrying.")
            break
        last_steps = summary["steps"]

    if summary is None:
        print("\n  Nothing ran.")
        return

    print()
    print("=" * 78)
    print(f"  {gpu} at ${rate:.2f}/h, {spent:.2f} spent of ${budget:.2f}")
    for key in ("steps", "tokens", "tok_per_sec", "tflops", "mfu",
                "eval_loss", "stop_reason"):
        print(f"  {key:>14}: {summary[key]}")
    done = summary["tokens"] / max(target_tokens, 1)
    print(f"  {'of target':>14}: {100 * done:.1f}%")
    print(f"  {'vs Chinchilla':>14}: "
          f"{summary['tokens'] / CHINCHILLA_TOKENS * 100:.1f}% of {CHINCHILLA_TOKENS / 1e9:.1f}B")
    print("=" * 78)
    print("  Pull the checkpoint down with:")
    print("    modal volume ls openmythos-300m-ckpts")
    print("    modal volume get openmythos-300m-ckpts <file>")


@app.local_entrypoint()
def main():
    """`modal run modal_300m.py` with no function named runs the real thing."""
    train.remote()


@app.local_entrypoint()
def scoreone(ckpt: str, gpu: str = "H100", batches: int = 64):
    """
    Score one checkpoint on the fixed held-out slice.

    A thin wrapper over `score` whose only job is to choose the card.
    `score`'s decorator fixes the GPU at the module default, and calling the
    function directly gives no way to override it -- a scoring job queued for
    an unavailable A10 waits indefinitely while a free H100 sits next to it.
    Scoring is a fixed amount of work, so the fastest card is also the
    cheapest: 64 microbatches is about 30 seconds of H100.

    Args:
        ckpt    -- path on the volume, e.g. "concept-attend/step_0001907.pt"
        gpu     -- card to score on
        batches -- microbatches to score
    """
    out = score.with_options(gpu=gpu).remote(ckpt=ckpt, batches=batches)
    print()
    print("=" * 72)
    print(f"  {out['ckpt']}  (step {out['step']})")
    print(f"  {'overall':>12}: {out['loss']:.4f}  over {out['tokens']:,} tokens")
    for name, row in out["categories"].items():
        print(f"  {name:>12}: {row['loss']:.4f}  ({row['tokens']:,} tok)")
    print(f"  {'concept':>12}: {out['concept']}")
    print("=" * 72)
    return out


@app.local_entrypoint()
def compare(control: str, arm: str, gpu: str = "H100", batches: int = 64):
    """
    Score a control and an arm on the identical held-out slice, and diff them.

    The per-category deltas are the point. The channel delivers a vector only
    to `span_end` and `unigram` positions, so a gain concentrated there is the
    channel doing work; a gain spread evenly across all four categories is the
    arm's extra parameters or its gate doing something that has nothing to do
    with ConceptNet. Prior sweeps at dim 512 showed exactly the former --
    -0.084 nats on span_end against -0.009 on uncovered positions -- and the
    tie-preserving shuffled control showed neither, which is what made the
    earlier result credible.

    Both checkpoints are scored in one container, sequentially, so they see
    the same card and the same slice.

        modal run modal_300m.py::compare \
            --control control-s0/step_0001907.pt --arm concept-attend/step_0001907.pt

    Args:
        control -- path on the volume of the no-concept checkpoint
        arm     -- path on the volume of the concept checkpoint
        gpu     -- card to score on; only affects speed
        batches -- microbatches each is scored over
    """
    rows = []
    for label, ckpt in (("control", control), ("arm", arm)):
        print(f"\n--- scoring {label}: {ckpt} ---")
        rows.append(
            score.with_options(gpu=gpu).remote(ckpt=ckpt, batches=batches)
        )
    c, a = rows

    print()
    print("=" * 78)
    print(f"  {'':12s} {'control':>10s} {'arm':>10s} {'delta':>10s} {'tokens':>12s}")
    print(f"  {'overall':12s} {c['loss']:10.4f} {a['loss']:10.4f} "
          f"{a['loss'] - c['loss']:+10.4f} {c['tokens']:12,}")
    print("  " + "-" * 74)
    for name in c["categories"]:
        cc, aa = c["categories"][name], a["categories"][name]
        print(f"  {name:12s} {cc['loss']:10.4f} {aa['loss']:10.4f} "
              f"{aa['loss'] - cc['loss']:+10.4f} {cc['tokens']:12,}")
    print("=" * 78)
    print(f"  control: step {c['step']}, concept={c['concept']}")
    print(f"  arm:     step {a['step']}, concept={a['concept']}")
    print("  Negative deltas favour the arm. Read the GRADIENT across")
    print("  categories, not any single row: an injected vector can reach")
    print("  later positions through attention, so after_span and none are")
    print("  not placebos.")
    print("=" * 78)
    return {"control": c, "arm": a}


@app.local_entrypoint()
def curves(runs: str = "", out: str = "curves.png", mode: str = "light",
           skip_tokens: float = 0.0, source: str = "auto",
           title: str = "OpenMythos 300M"):
    """
    Plot the loss and throughput curves of one or more runs.

    Two sources, because they fail in opposite ways. The `modal.Dict` is live
    -- it has the current row of a run that is still going, which is the only
    way to see a curve without waiting two hours or scraping container logs --
    but it is not a record: it is keyed by run name and a rerun overwrites it.
    `metrics.jsonl` on the checkpoint volume is the record, durable as of the
    last commit, and is what a run that died mid-flight leaves behind. "auto"
    takes the Dict when it has rows and falls back to the file.

    With no `--runs`, plots every key the Dict knows about.

        modal run modal_300m.py::curves                       # everything, live
        modal run modal_300m.py::curves --runs main,concept-attend \
            --skip-tokens 40e6 --out ab.png

    Args:
        runs        -- comma-separated run keys; empty means all
        out         -- PNG path to write locally
        mode        -- light | dark
        skip_tokens -- drop the first N tokens, so a warmup that falls 4 nats
                       does not crush the axis a 0.03-nat A/B is read on
        source      -- auto | dict | volume
        title       -- figure title
    """
    import importlib.util
    import json
    import os

    spec = importlib.util.spec_from_file_location(
        "plot_curves", os.path.join(os.path.dirname(__file__), "scripts", "plot_curves.py")
    )
    plot_curves = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot_curves)

    keys = [k.strip() for k in runs.split(",") if k.strip()]
    if not keys:
        try:
            keys = sorted(metrics_dict.keys())
        except Exception as exc:  # noqa: BLE001
            print(f"  Could not list the metrics Dict: {exc}")
            keys = []
        if not keys:
            print("  No runs in the metrics Dict. Pass --runs, or --source volume.")
            return

    collected = []
    for key in keys:
        rows = []
        if source in ("auto", "dict"):
            try:
                rows = list(metrics_dict.get(key, []))
            except Exception as exc:  # noqa: BLE001
                print(f"  {key}: Dict read failed ({exc})")
        if not rows and source in ("auto", "volume"):
            remote = "metrics.jsonl" if key == "main" else f"{key}/metrics.jsonl"
            try:
                raw = b"".join(ckpt_vol.read_file(remote))
                rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
                print(f"  {key}: {len(rows)} rows from the volume")
            except Exception as exc:  # noqa: BLE001
                print(f"  {key}: nothing on the volume either ({exc})")
        else:
            if rows:
                print(f"  {key}: {len(rows)} rows from the live Dict")
        if rows:
            collected.append((key, rows))

    if not collected:
        print("\n  Nothing to plot.")
        return

    path = plot_curves.plot(collected, out, mode=mode, title=title,
                            skip_tokens=skip_tokens)
    for label, rows in collected:
        evals = [r for r in rows if r.get("eval_loss") is not None]
        if evals:
            last = evals[-1]
            print(f"  {label:24s} final eval {last['eval_loss']:.4f} "
                  f"at {last.get('tokens', 0) / 1e6:,.0f}M tokens")
    print(f"\n  Wrote {path}")
    return path
