#!/usr/bin/env python3
"""
OpenMythos 300M pretraining on FineWeb-Edu, sized for a rented single GPU.

The sibling `3b_fine_web_edu.py` assumes a cluster and a token budget set by
how much data you want to spend. This one assumes one GPU and a budget set by
how much money you have, which changes three things:

  * It stops on a wall clock (`MAX_HOURS`), not only on a step count, and it
    writes a checkpoint on the way out so the next container resumes.
  * It reports MFU every log interval. On a rented GPU that is the only number
    that distinguishes training from paying for idle silicon — a measured 10%
    means the same token budget costs three and a half times what a healthy
    35% would.
  * It holds out a disjoint shard of the stream and reports eval loss, because
    a run you cannot judge is not worth renting a GPU for.

Hyperparameters are literal constants below, as in the 3B script. The five
that a rented run has to be able to set from outside — the token target, the
wall clock, the GPU's price, the microbatch and where checkpoints live — read
an environment variable and fall back to the constant; `modal_300m.py` sets
them, and nothing else does. The microbatch is on that list only because the
right value is a property of the rented card's memory, which the script cannot
know: 16 fits an 80GB A100, a 24GB L4 needs 4.

Single GPU:
    python training/300m_fine_web_edu.py

On Modal (recommended; see modal_300m.py for the budget arithmetic):
    modal run modal_300m.py::calibrate
    modal run --detach modal_300m.py::train
"""

import dataclasses
import json
import os
import sys
import time
import torch
import torch.nn as nn
from loguru import logger
from torch.utils.data import DataLoader
from contextlib import nullcontext

from open_mythos import OpenMythos
from open_mythos.main import ConceptFusion
from open_mythos.variants import mythos_300m
from open_mythos.tokenizer import MythosTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (  # noqa: E402
    Budget,
    FineWebEduDataset,
    Watchdog,
    _list_ckpts,
    active_params_per_token,
    get_lr,
    load_checkpoint,
    save_checkpoint,
)


# ---------------------------------------------------------------------------
# Hardware peak throughput, for MFU
# ---------------------------------------------------------------------------

# Dense bf16/fp16 tensor-core peak, TFLOP/s, no sparsity. Vendor sparsity
# figures are double these and are not reachable by dense training, so using
# them would halve every MFU number reported here.
PEAK_TFLOPS = {
    "A100": 312.0,
    "H100": 989.0,
    "H200": 989.0,
    "L40S": 362.0,
    "A10": 125.0,
    "L4": 121.0,
    "4090": 165.0,
    "B200": 2250.0,
}


def peak_tflops(device_name: str) -> float | None:
    """
    Dense bf16 peak for the attached GPU, or None if its name is unrecognized.

    Matched by substring because `torch.cuda.get_device_name` returns strings
    like "NVIDIA A100-SXM4-80GB" and "NVIDIA GeForce RTX 4090". An unknown
    name returns None rather than a guess: a wrong denominator makes MFU worse
    than no MFU, since it reads as a hardware fact.

    Args:
        device_name -- what torch reports for the device

    Returns:
        Peak dense TFLOP/s, or None.
    """
    for key, value in PEAK_TFLOPS.items():
        if key in device_name:
            return value
    return None


# ---------------------------------------------------------------------------
# ConceptNet channel
# ---------------------------------------------------------------------------

# Positions are labelled by what the real table injects AT them, which is how
# a single run can carry its own control. The channel delivers a vector to
# span_end and unigram positions and nothing to the others, so a gain
# concentrated on span_end is the channel doing work, while a gain spread
# evenly across all four is the arm's extra parameters or its gate doing
# something unrelated to ConceptNet.
#
# These say what is injected at a position, not what can reach it: once a
# vector joins the residual stream, causal attention can carry it to any later
# position. So `after_span` and `none` are not placebo positions and a gain
# there is not by itself wrong -- the signal is the GRADIENT across the four,
# not any one of them.
CATEGORIES = ("span_end", "unigram", "after_span", "none")
AFTER_SPAN_WINDOW = 16


def concept_overrides_from_env() -> dict | None:
    """
    The concept channel's config, or None when MYTHOS_CONCEPT_TABLE is unset.

    Every concept field of MythosConfig is set here and the set is checked
    against the dataclass, for the same reason `tests/concept_benchmark.py`
    does it: a field left at its default by omission produces an arm that
    trains, reports the setting it was asked for, and does not have it. That
    failure is invisible in the results, because "no effect" is also what a
    working arm might honestly report.

    Returns:
        A dict of config overrides, or None to leave the channel off.
    """
    if not os.environ.get("MYTHOS_CONCEPT_TABLE"):
        return None
    env = os.environ.get
    overrides = {
        "use_concept_injection": True,
        "concept_dim": 300,
        "concept_max_span": int(env("MYTHOS_CONCEPT_MAX_SPAN", 6)),
        "concept_sites": tuple(env("MYTHOS_CONCEPT_SITES", "e").split(",")),
        "concept_combiner": env("MYTHOS_CONCEPT_COMBINER", "mean"),
        "concept_attn_dim": 64,
        "concept_gate_init": float(env("MYTHOS_CONCEPT_GATE_INIT", 0.0)),
        "concept_walk": env("MYTHOS_CONCEPT_WALK", "none"),
        "concept_walk_k": int(env("MYTHOS_CONCEPT_WALK_K", 4)),
        "concept_walk_fanout": int(env("MYTHOS_CONCEPT_WALK_FANOUT", 4)),
        "concept_walk_gate_init": float(env("MYTHOS_CONCEPT_WALK_GATE_INIT", 0.0)),
        "concept_router": env("MYTHOS_CONCEPT_ROUTER", "none"),
        "concept_router_paths": tuple(
            env("MYTHOS_CONCEPT_ROUTER_PATHS", "none,own,memory").split(",")
        ),
        "concept_router_mode": env("MYTHOS_CONCEPT_ROUTER_MODE", "soft"),
        "concept_router_temp": float(env("MYTHOS_CONCEPT_ROUTER_TEMP", 1.0)),
        "concept_router_halt": env("MYTHOS_CONCEPT_ROUTER_HALT", "free"),
        "concept_router_gate_init": float(env("MYTHOS_CONCEPT_ROUTER_GATE_INIT", 0.0)),
        "concept_router_mem_gate_init": float(
            env("MYTHOS_CONCEPT_ROUTER_MEM_GATE_INIT", 0.0)
        ),
    }
    known = {
        f.name
        for f in dataclasses.fields(mythos_300m())
        if f.name == "use_concept_injection" or f.name.startswith("concept_")
    }
    missing, stray = known - overrides.keys(), overrides.keys() - known
    if missing or stray:
        raise RuntimeError(
            f"concept_overrides_from_env() is out of step with MythosConfig: "
            f"missing={sorted(missing)} unknown={sorted(stray)}"
        )
    return overrides


def build_category_fusion(cfg, table_path: str, device):
    """
    A lookup used only to label eval positions, never to train.

    Built from the real table with the plainest settings regardless of the
    arm's own, so that every run -- the control included -- is broken down the
    same way and the categories mean the same thing across runs. It is not
    part of the model, gets no gradient, and is not saved.

    Args:
        cfg        -- the run's config, for vocab_size and dim
        table_path -- the .pt from scripts/build_concept_table.py
        device     -- where to put it

    Returns:
        A loaded ConceptFusion in eval mode.
    """
    cat_cfg = dataclasses.replace(
        cfg,
        use_concept_injection=True,
        concept_dim=300,
        concept_max_span=int(os.environ.get("MYTHOS_CONCEPT_MAX_SPAN", 6)),
        concept_sites=("e",),
        concept_combiner="mean",
        concept_walk="none",
        concept_router="none",
    )
    fusion = ConceptFusion(cat_cfg).to(device)
    fusion.load(table_path, tokenizer_id="gpt2")
    fusion.eval()
    return fusion


@torch.no_grad()
def categorize(fusion: ConceptFusion, x: torch.Tensor) -> dict:
    """Per-position masks for what the real table offers at each position."""
    _, valid = fusion.candidates(x)
    span_end = valid[..., 1:].any(-1)
    has = valid.any(-1)
    T = x.shape[1]
    pos = torch.arange(T, device=x.device).expand_as(span_end)
    last = torch.where(span_end, pos, torch.full_like(pos, -(10**9))).cummax(dim=1).values
    after = ~has & (pos - last <= AFTER_SPAN_WINDOW)
    return {
        "span_end": span_end,
        "unigram": valid[..., 0] & ~span_end,
        "after_span": after,
        "none": ~has & ~after,
    }


@torch.no_grad()
def evaluate_categorized(
    model, loader_iter, device, vocab_size, amp_ctx, batches: int, fusion
) -> dict:
    """
    Held-out loss, broken down by what the table injects at each position.

    Per-token losses are summed with `reduction="none"` rather than averaged
    per batch, so each category's mean is weighted by its token count and not
    by how the categories happened to fall across microbatches.

    Args:
        model, loader_iter, device, vocab_size, amp_ctx, batches -- as evaluate()
        fusion -- from build_category_fusion(); labels positions only

    Returns:
        {"loss", "tokens", "categories": {name: {"loss", "tokens"}}}
    """
    was_training = model.training
    model.eval()
    sums = {c: 0.0 for c in CATEGORIES}
    counts = {c: 0 for c in CATEGORIES}
    total, n_tok = 0.0, 0
    for _ in range(batches):
        x, y = next(loader_iter)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with amp_ctx:
            logits = model(x)
        loss = nn.functional.cross_entropy(
            logits.float().view(-1, vocab_size), y.view(-1), reduction="none"
        ).view_as(y)
        total += loss.sum().item()
        n_tok += y.numel()
        for name, mask in categorize(fusion, x).items():
            sums[name] += loss[mask].sum().item()
            counts[name] += int(mask.sum())
    if was_training:
        model.train()
    return {
        "loss": total / max(1, n_tok),
        "tokens": n_tok,
        "categories": {
            c: {"loss": sums[c] / max(1, counts[c]), "tokens": counts[c]}
            for c in CATEGORIES
        },
    }


# ---------------------------------------------------------------------------
# Held-out loss
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(model, loader_iter, device, vocab_size, amp_ctx, batches: int) -> float:
    """
    Mean cross-entropy over `batches` microbatches of the held-out shard.

    The iterator is passed in and kept across calls rather than rebuilt, so
    successive evals walk forward through the held-out stream instead of
    re-scoring the same first few thousand tokens all run. That makes the
    numbers noisier between evals and honest across them; a fixed eval slice
    would look smoother and would start reporting memorization of the slice
    once the run is long enough to come back around.

    Args:
        model       -- the model, left in whatever mode it arrived in
        loader_iter -- long-lived iterator over the held-out DataLoader
        device      -- device to move batches to
        vocab_size  -- for the logits reshape
        amp_ctx     -- autocast context to score under (match training)
        batches     -- how many microbatches to average over

    Returns:
        Mean loss in nats per token.
    """
    was_training = model.training
    model.eval()
    total = 0.0
    for _ in range(batches):
        x, y = next(loader_iter)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with amp_ctx:
            logits = model(x)
            total += nn.functional.cross_entropy(
                logits.view(-1, vocab_size), y.view(-1)
            ).item()
    if was_training:
        model.train()
    return total / batches


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def score_checkpoint(
    ckpt_path: str,
    table_path: str,
    batches: int = 64,
    micro_batch: int = 8,
    seq_len: int = 1024,
    dataset_subset: str = "sample-10BT",
) -> dict:
    """
    Re-score a finished checkpoint on a fixed slice of the held-out shard.

    This exists because a run's own final eval is not comparable across runs.
    The in-run eval iterator walks forward through the held-out stream so that
    successive evals see fresh tokens, which means two runs that stopped at
    different step counts scored their final eval at different positions in
    the stream. For an A/B the two arms have to be asked the same questions,
    so this builds a FRESH loader and always scores the first `batches`
    microbatches of shard 1.

    The model is rebuilt from the config stored in the checkpoint, not from
    `mythos_300m()`, so a concept arm and a control are each reconstructed as
    the thing that was actually trained.

    Args:
        ckpt_path      -- a .pt written by save_checkpoint
        table_path     -- real concept table, used to label positions for
                          every checkpoint including controls
        batches        -- microbatches to score
        micro_batch    -- sequences per forward
        seq_len        -- must match training
        dataset_subset -- FineWeb-Edu subset

    Returns:
        {"loss", "tokens", "categories": ...} plus "step" and "concept".
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = blob["cfg"]
    model = OpenMythos(cfg).to(device)
    model.load_state_dict(blob["model"], strict=True)
    if getattr(cfg, "use_concept_injection", False):
        # The arm's own table has to be reloaded: it is a buffer, and
        # save_checkpoint does not carry 336MB of frozen lookup into every
        # checkpoint.
        model.load_concept_table(table_path, tokenizer_id="gpt2")
    model.eval()

    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_ctx = (
        torch.amp.autocast(
            device_type="cuda",
            dtype=torch.bfloat16 if bf16_ok else torch.float16,
        )
        if device == "cuda"
        else nullcontext()
    )

    encoding = MythosTokenizer("gpt2")
    eval_ds = FineWebEduDataset(encoding, seq_len, dataset_subset, 1, 2)
    loader = DataLoader(eval_ds, batch_size=micro_batch, num_workers=2, pin_memory=True)
    fusion = build_category_fusion(cfg, table_path, device)
    out = evaluate_categorized(
        model, iter(loader), device, cfg.vocab_size, amp_ctx, batches, fusion
    )
    out["step"] = blob.get("step")
    out["concept"] = (
        None
        if not getattr(cfg, "use_concept_injection", False)
        else {
            "sites": list(cfg.concept_sites),
            "combiner": cfg.concept_combiner,
            "router": cfg.concept_router,
            "walk": cfg.concept_walk,
        }
    )
    logger.success(
        f"{os.path.basename(ckpt_path)} @ step {out['step']}: "
        f"loss {out['loss']:.4f} over {out['tokens']:,} tokens | "
        + " | ".join(
            f"{c} {out['categories'][c]['loss']:.4f}" for c in CATEGORIES
        )
    )
    return out


def main(on_checkpoint=None, on_metrics=None):
    """
    Pretrain the 300M variant on one GPU under a wall-clock budget.

    Args:
        on_checkpoint -- called with no arguments after every save,
                         including the final one. This is how a rented run
                         makes a checkpoint durable rather than merely
                         written: on Modal a volume write is only guaranteed
                         to survive the container once `commit()` has
                         returned, so a run that is killed -- by the function
                         timeout, an OOM, or the stall watchdog -- keeps only
                         what was committed. Without this hook, ten hours of
                         periodic checkpoints would be lost on any exit that
                         is not the clean one.
        on_metrics    -- called with one flat dict per log interval and per
                         eval, while the run is still going. This is the live
                         feed: `modal_300m.py` pushes it into a `modal.Dict`
                         so a curve can be plotted from another machine
                         mid-run, instead of waiting for the summary at the
                         end or scraping it back out of container logs. Every
                         row also lands in `metrics.jsonl` next to the
                         checkpoints, which is what survives the container.
                         Exceptions raised by this hook are swallowed: a
                         metrics sink that is down must not end a paid run.

    Differs from the 3B script's lifecycle in that there is no distributed
    init and no FSDP: one GPU holds 304M parameters, their fp32 Adam moments
    and eight loop passes of activations inside 80GB without sharding, and
    FSDP on a single device costs the all-gather without buying anything.

    Lifecycle:
        1. Build the GPT-2 tokenizer and check it against the variant's vocab.
        2. Construct the model, measure active parameters per token for MFU.
        3. Build fused AdamW, resume from the newest checkpoint if present.
        4. Split the stream: shard 0 trains, shard 1 is held out.
        5. Loop until the token target or the wall clock runs out, logging
           loss, MFU and spend, checkpointing periodically and on exit.

    Returns:
        A summary dict. `tok_per_sec` is the median of the per-log-interval
        rates with the first interval dropped — the first interval carries
        cuDNN autotuning, the dataset's first HTTP range requests and the
        allocator reaching steady state, and including it understates
        throughput by enough to matter when the number is then used to size a
        12-hour budget. `calibrate` in modal_300m.py reads exactly this.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------------------------
    # Hyperparameters
    # ------------------------------------------------------------------
    seq_len = 1024
    micro_batch = int(os.environ.get("MYTHOS_MICRO_BATCH", 16))
    # Held fixed at 131,072 tokens per optimizer step regardless of microbatch,
    # so a card that needs a smaller microbatch trains the same schedule more
    # slowly rather than training a different schedule.
    grad_accum = max(1, 131_072 // (micro_batch * seq_len))
    global_batch_tok = micro_batch * grad_accum * seq_len
    lr = 6e-4
    wd = 0.1
    log_every = 20
    eval_every = 250
    eval_batches = 16
    ckpt_every = 500
    dataset_subset = "sample-10BT"

    # The rest of what a rented run sets from outside. TARGET_TOKENS decides the
    # cosine schedule, so it has to be chosen before the run starts rather
    # than discovered during it: `modal_300m.py::calibrate` measures
    # throughput on the real GPU and prints the value that fits the budget.
    target_tokens = int(os.environ.get("MYTHOS_TARGET_TOKENS", 1_500_000_000))
    max_hours = os.environ.get("MYTHOS_MAX_HOURS")
    max_hours = float(max_hours) if max_hours else None
    rate_per_hr = float(os.environ.get("MYTHOS_RATE_PER_HR", 0.0))
    ckpt_dir = os.environ.get("MYTHOS_CKPT_DIR", "checkpoints")
    # Idle time that counts as a hang. Has to clear the longest legitimate
    # gap between heartbeats, which is a checkpoint save to a network volume
    # or an eval pass, not a training step -- so minutes, not seconds.
    stall_minutes = float(os.environ.get("MYTHOS_STALL_MINUTES", 20.0))
    # Seeded so that a concept arm and its control start from bit-identical
    # base weights. The baseline run of 2026-11-11 predates this and was
    # unseeded, so it is not reproducible; that is why the comparison leans on
    # the within-run category breakdown and not only on the run-to-run delta.
    seed = int(os.environ.get("MYTHOS_SEED", 0))
    concept_table = os.environ.get("MYTHOS_CONCEPT_TABLE", "")

    total_steps = max(1, target_tokens // global_batch_tok)
    warmup_steps = max(100, int(0.02 * total_steps))

    budget = Budget(max_hours, rate_per_hr)

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    cfg = mythos_300m()
    encoding = MythosTokenizer("gpt2")
    if encoding.vocab_size != cfg.vocab_size:
        # Not a warning: a mismatch here silently trains a model whose
        # embedding rows and token ids disagree past the smaller of the two.
        raise RuntimeError(
            f"Tokenizer vocab {encoding.vocab_size} != config vocab "
            f"{cfg.vocab_size}. mythos_300m() is built for GPT-2's 50257; "
            "change both together or not at all."
        )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    # Every card this run is ever launched on (H100, A100, L40S, A10, L4) is
    # Ampere or newer and so supports bf16, which is why there is no
    # GradScaler anywhere here: bf16 keeps fp32's exponent range and does not
    # need loss scaling. The float16 fallback below is unreachable on that
    # hardware set and would need a scaler to be safe -- do not route a
    # pre-Ampere card (T4, V100) here without adding one.
    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16

    # Anything still running in fp32 under autocast -- the optimizer math and
    # the norms -- gets tensor cores instead of the fp32 pipeline. Free on
    # Ampere and newer, and this model does enough small matmuls for it to
    # matter.
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        if device == "cuda"
        else nullcontext()
    )

    # The control's weights, always built first and from the same seed, so the
    # concept arm is the control plus the channel rather than a different draw
    # from the initializer. Seeding alone would not do it: ConceptFusion is
    # constructed partway through __init__ and shifts the RNG stream for every
    # module after it, so the shared weights have to be copied in, not
    # re-drawn. At concept_gate_init=0 the arm is then bit-identical to the
    # control at step 0 and can only diverge by learning to open its gate.
    torch.manual_seed(seed)
    model = OpenMythos(cfg)
    overrides = concept_overrides_from_env()
    if overrides is not None:
        cfg = dataclasses.replace(cfg, **overrides)
        torch.manual_seed(seed)
        arm = OpenMythos(cfg)
        missing, unexpected = arm.load_state_dict(model.state_dict(), strict=False)
        stray = [k for k in missing if not k.startswith("concept.")]
        if unexpected or stray:
            raise RuntimeError(
                f"base weights did not transfer to the concept arm: "
                f"unexpected={unexpected} missing={stray}"
            )
        model = arm
        logger.info(
            f"Concept channel ON: sites={cfg.concept_sites} "
            f"combiner={cfg.concept_combiner!r} gate_init={cfg.concept_gate_init} "
            f"router={cfg.concept_router!r} walk={cfg.concept_walk!r}"
        )

    active_per_tok = active_params_per_token(model, cfg)
    model = model.to(device)

    if overrides is not None:
        # After .to(device): load() rebuilds buffers on the device the table
        # already sits on, so loading first would put 336MB of table on the
        # CPU and then move it.
        summary_load = model.load_concept_table(concept_table, tokenizer_id="gpt2")
        n_concept = sum(p.numel() for n, p in model.named_parameters() if n.startswith("concept."))
        logger.info(
            f"Concept table loaded: {summary_load.get('unigram_rows'):,} unigram rows, "
            f"spans={summary_load.get('spans')} | {n_concept:,} concept parameters"
        )
        if n_concept == 0:
            raise RuntimeError(
                "concept channel requested but the model has no concept parameters"
            )

    n_params = sum(p.numel() for p in model.parameters())
    gflops_per_tok = 6 * active_per_tok / 1e9
    dev_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    peak = peak_tflops(dev_name)

    logger.info(f"Device: {dev_name}  |  AMP dtype: {amp_dtype}")
    logger.info(
        f"Parameters: {n_params:,} stored  |  {active_per_tok:,} touched per token "
        f"(T={cfg.max_loop_iters}, {cfg.n_experts_per_tok}/{cfg.n_experts} experts)"
    )
    logger.info(
        f"seq_len={seq_len} | micro_batch={micro_batch} | grad_accum={grad_accum} | "
        f"global_batch_tokens={global_batch_tok:,} | total_steps={total_steps:,} | "
        f"target_tokens={target_tokens:,}"
    )
    logger.info(
        f"Training cost: {gflops_per_tok:.2f} GFLOP/token (6N) | "
        f"budget: {budget.max_hours or 'unlimited'}h @ ${rate_per_hr:.2f}/h"
    )
    if peak is None:
        logger.warning(f"No peak-FLOPS entry for {dev_name!r}; MFU will not be reported")

    # ------------------------------------------------------------------
    # Optimizer + resume
    # ------------------------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=wd,
        betas=(0.9, 0.95),
        fused=(device == "cuda"),
    )

    os.makedirs(ckpt_dir, exist_ok=True)
    start_step = 0
    existing = _list_ckpts(ckpt_dir)
    if existing:
        logger.info(f"Resuming from {existing[-1]}")
        start_step = load_checkpoint(model, optimizer, existing[-1], ddp=False)
        logger.success(f"Resumed at step {start_step} of {total_steps}")

    # ------------------------------------------------------------------
    # Data: shard 0 trains, shard 1 is held out
    # ------------------------------------------------------------------
    # Splitting the stream in half rather than by document means the held-out
    # tokens come from documents the training shard never sees, which is the
    # property an eval number needs. It costs half of sample-10BT's 10B
    # tokens, which is irrelevant at a budget measured in single-digit
    # billions.
    train_ds = FineWebEduDataset(encoding, seq_len, dataset_subset, 0, 2)
    eval_ds = FineWebEduDataset(encoding, seq_len, dataset_subset, 1, 2)
    train_loader = DataLoader(
        train_ds, batch_size=micro_batch, num_workers=4, pin_memory=True
    )
    eval_loader = DataLoader(
        eval_ds, batch_size=micro_batch, num_workers=2, pin_memory=True
    )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    # Arm the stall guard before the first batch is pulled: the dataloader's
    # first fetch is itself a plausible place to hang, since it is the one
    # that opens the HTTP stream.
    watchdog = Watchdog(stall_minutes * 60.0, label="training loop").start()

    metrics_path = os.path.join(ckpt_dir, "metrics.jsonl")
    curve: list[dict] = []

    def emit(**row):
        """
        Record one row of the curve, three ways.

        In memory for the summary, appended to metrics.jsonl next to the
        checkpoints (durable once the next commit returns), and handed to
        on_metrics for the live feed. Both of the latter are wrapped: a full
        disk or a metrics sink that is down must not end a run that is
        training fine, and the row is already in `curve` either way.

        The watchdog is beaten on both sides because on_metrics is a network
        call -- it is a plausible place to block, and blocking here would
        otherwise look exactly like a hung training loop.
        """
        row = {"at": time.time(), **row}
        curve.append(row)
        try:
            with open(metrics_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
        except OSError as exc:
            logger.warning(f"Could not append to {metrics_path}: {exc}")
        if on_metrics is not None:
            watchdog.beat()
            try:
                on_metrics(row)
            except Exception as exc:  # noqa: BLE001 - never fatal
                logger.warning(f"on_metrics failed (continuing): {exc}")
            watchdog.beat()

    def checkpoint(at_step: int) -> None:
        """
        Save, then make the save durable, beating the watchdog around both.

        One path for every checkpoint in this script so the commit can never
        be forgotten at one of the call sites -- which is the whole failure
        this exists to prevent, since an uncommitted volume write does not
        survive the container.

        The beats matter: a 3.7GB write to a network volume plus a commit is
        easily the longest legitimate gap between heartbeats in the run, and
        without them the watchdog would eventually kill a run for the crime
        of saving its own progress.
        """
        watchdog.beat()
        save_checkpoint(
            model, optimizer, at_step, cfg, cfg.vocab_size, ckpt_dir,
            ddp=False, master=True,
        )
        if on_checkpoint is not None:
            on_checkpoint()
            logger.info("Checkpoint committed to durable storage")
        watchdog.beat()

    model.train()
    data_iter = iter(train_loader)
    eval_iter = iter(eval_loader)
    step = start_step
    last_saved = start_step
    t0 = time.perf_counter()
    # The step the current throughput window opened at. Eval and checkpoint
    # both reset t0 mid-window, so the window is not always log_every steps
    # long; dividing by log_every regardless reported 2x high after every eval.
    # Seeded from start_step, not 0, or a resumed leg's first window would be
    # charged every step of every previous leg.
    step_at_t0 = start_step
    stop_reason = "reached the token target"
    rates: list[float] = []
    # Throughput is sampled per step rather than per log interval. It used to
    # be appended only every `log_every` steps, so a run shorter than one
    # interval reported 0.0 tok/s -- and a short run is exactly what the GPU
    # probes are. A zero there does not look like a failure, it silently sizes
    # the cosine schedule from nothing.
    step_rates: list[float] = []

    while step < total_steps:
        if budget.exhausted():
            stop_reason = f"ran out of wall clock ({budget.summary()})"
            break

        cur_lr = get_lr(step, warmup_steps, total_steps, lr, lr * 0.1)
        for g in optimizer.param_groups:
            g["lr"] = cur_lr

        t_step = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0

        for _ in range(grad_accum):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                x, y = next(data_iter)

            # One beat per microbatch, not per step: with grad_accum of 32 a
            # step is long, and the fetch above is the thing most likely to
            # block.
            watchdog.beat()

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with amp_ctx:
                logits = model(x)
                loss = nn.functional.cross_entropy(
                    logits.view(-1, cfg.vocab_size), y.view(-1)
                )
                loss = loss / grad_accum

            loss.backward()
            loss_accum += loss.item()

        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        step += 1

        # Taken here, above the logging/eval/checkpoint blocks, so none of
        # their time is charged to training throughput.
        step_dt = time.perf_counter() - t_step
        if step_dt > 0:
            step_rates.append(global_batch_tok / step_dt)

        if step % log_every == 0:
            dt = time.perf_counter() - t0
            steps_in_window = step - step_at_t0
            tok_per_sec = global_batch_tok * steps_in_window / dt
            rates.append(tok_per_sec)
            mfu = ""
            if peak is not None:
                achieved = tok_per_sec * gflops_per_tok / 1e3  # TFLOP/s
                mfu = f"| {achieved:.1f} TFLOP/s ({100 * achieved / peak:.1f}% MFU) "
            logger.info(
                f"step {step:6d}/{total_steps} | loss {loss_accum:.4f} "
                f"| gnorm {float(grad_norm):.2f} | lr {cur_lr:.2e} "
                f"| {tok_per_sec:,.0f} tok/s {mfu}"
                f"| {step * global_batch_tok / 1e9:.3f}B tokens | {budget.summary()}"
            )
            emit(
                kind="train",
                step=step,
                tokens=step * global_batch_tok,
                loss=loss_accum,
                grad_norm=float(grad_norm),
                lr=cur_lr,
                tok_per_sec=tok_per_sec,
                tflops=(tok_per_sec * gflops_per_tok / 1e3),
                mfu=(tok_per_sec * gflops_per_tok / 1e3 / peak) if peak else None,
                hours=budget.elapsed_hours,
                spend=budget.elapsed_hours * rate_per_hr,
            )
            t0 = time.perf_counter()
            step_at_t0 = step

        if step % eval_every == 0:
            watchdog.beat()
            eval_loss = evaluate(
                model, eval_iter, device, cfg.vocab_size, amp_ctx, eval_batches
            )
            logger.success(
                f"step {step:6d} | eval loss {eval_loss:.4f} "
                f"| eval ppl {torch.tensor(eval_loss).exp():.2f}"
            )
            emit(
                kind="eval",
                step=step,
                tokens=step * global_batch_tok,
                eval_loss=eval_loss,
                hours=budget.elapsed_hours,
                spend=budget.elapsed_hours * rate_per_hr,
            )
            t0 = time.perf_counter()  # don't bill eval time to training throughput
            step_at_t0 = step

        if step % ckpt_every == 0:
            checkpoint(step)
            last_saved = step
            t0 = time.perf_counter()
            step_at_t0 = step

    if step != last_saved:
        # Without this the tokens since the last periodic save are lost, which
        # for a budget-stopped run is most of the final interval.
        checkpoint(step)

    watchdog.beat()
    # The final eval is scored over 4x the periodic batches and, when a table
    # is available, broken down by category. The periodic evals stay cheap and
    # uncategorized -- they exist to watch the curve, not to decide anything.
    # MYTHOS_CATEGORY_TABLE lets a control run label its positions with the
    # real table without training on it, which is what makes the control's
    # per-category numbers comparable to the arm's.
    cat_table = os.environ.get("MYTHOS_CATEGORY_TABLE", "") or concept_table
    final_detail = None
    if cat_table:
        try:
            fusion = build_category_fusion(mythos_300m(), cat_table, device)
            final_detail = evaluate_categorized(
                model, eval_iter, device, cfg.vocab_size, amp_ctx,
                eval_batches * 4, fusion,
            )
            del fusion
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            # A failure to label positions must not cost the run its loss
            # number, which is the thing it was rented to produce.
            logger.warning(f"Categorized eval failed, falling back to plain: {exc}")
            final_detail = None
    if final_detail is not None:
        final = final_detail["loss"]
    else:
        final = evaluate(model, eval_iter, device, cfg.vocab_size, amp_ctx, eval_batches)
    logger.success(
        f"Stopped: {stop_reason}. step {step}/{total_steps}, "
        f"{step * global_batch_tok / 1e9:.3f}B tokens, eval loss {final:.4f} "
        f"(ppl {torch.tensor(final).exp():.2f}), {budget.summary()}"
    )
    if overrides is not None:
        logger.success(
            "Concept gates at exit (started at "
            f"{cfg.concept_gate_init}): "
            + " | ".join(
                f"{n.removeprefix('concept.')} mean "
                f"{p.detach().float().mean():+.4f} absmax "
                f"{p.detach().float().abs().max():.4f}"
                for n, p in model.named_parameters()
                if n.startswith("concept.") and "gate" in n
            )
        )
    if final_detail is not None:
        logger.success(
            "Eval by what the table injects at the position: "
            + " | ".join(
                f"{c} {final_detail['categories'][c]['loss']:.4f} "
                f"({final_detail['categories'][c]['tokens']:,} tok)"
                for c in CATEGORIES
            )
        )

    watchdog.stop()

    # Drop the first step: it carries cuBLAS autotuning, allocator growth and
    # the dataloader's first fetch, and is several times a steady-state step.
    steady = sorted(step_rates[1:]) or sorted(step_rates)
    median_rate = steady[len(steady) // 2] if steady else 0.0
    if not steady:
        logger.warning(
            "No completed steps to measure; throughput reported as 0. "
            "Treat any token target derived from this as meaningless."
        )
    achieved = median_rate * gflops_per_tok / 1e3
    summary = {
        "device": dev_name,
        "steps": step,
        "tokens": step * global_batch_tok,
        "tok_per_sec": median_rate,
        "tflops": achieved,
        "mfu": (achieved / peak) if peak else None,
        "gflops_per_tok": gflops_per_tok,
        "eval_loss": final,
        "hours": budget.elapsed_hours,
        "stop_reason": stop_reason,
        "amp_dtype": str(amp_dtype),
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "target_tokens": target_tokens,
        "total_steps": total_steps,
        "seed": seed,
        # The curve itself, so one JSON object is the whole run: no need to
        # join a summary against a separate metrics file to plot it. The file
        # still exists, for the live feed and for a run killed before it could
        # write a summary at all.
        "curve": curve,
        "eval_tokens": (final_detail or {}).get("tokens"),
        "eval_categories": (final_detail or {}).get("categories"),
        "concept": (
            None
            if overrides is None
            else {
                "table": os.path.basename(concept_table),
                "sites": list(cfg.concept_sites),
                "combiner": cfg.concept_combiner,
                "gate_init": cfg.concept_gate_init,
                "max_span": cfg.concept_max_span,
                "walk": cfg.concept_walk,
                "router": cfg.concept_router,
                "router_paths": list(cfg.concept_router_paths),
                "router_mode": cfg.concept_router_mode,
                "router_gate_init": cfg.concept_router_gate_init,
                "router_mem_gate_init": cfg.concept_router_mem_gate_init,
                "params": sum(
                    p.numel()
                    for n, p in model.named_parameters()
                    if n.startswith("concept.")
                ),
                # Whether the gates moved is what makes a null result
                # readable. Every gate starts at concept_gate_init (zero
                # unless asked otherwise) and the delta behind it is scaled by
                # the gate, so a gate still at its starting value means the
                # channel was never used and the run says nothing about
                # ConceptNet -- as opposed to saying ConceptNet does not help.
                "gates": {
                    name.removeprefix("concept."): {
                        "mean": float(param.detach().float().mean()),
                        "absmax": float(param.detach().float().abs().max()),
                    }
                    for name, param in model.named_parameters()
                    if name.startswith("concept.") and "gate" in name
                },
            }
        ),
    }

    emit(
        kind="final",
        step=step,
        tokens=step * global_batch_tok,
        eval_loss=final,
        eval_categories=(final_detail or {}).get("categories"),
        hours=budget.elapsed_hours,
        spend=budget.elapsed_hours * rate_per_hr,
        stop_reason=stop_reason,
        gates=summary["concept"]["gates"] if summary.get("concept") else None,
    )

    # Write the summary next to the checkpoints and commit it. The container's
    # logs are the other record of a run, but they are harder to get at once
    # it is gone and they are not structured; this is a file the next leg, or
    # a human asking "did that actually finish", can read straight off the
    # volume. Appended rather than overwritten so a chain of legs leaves a
    # history instead of only its last entry.
    try:
        log_path = os.path.join(ckpt_dir, "runs.jsonl")
        with open(log_path, "a") as fh:
            fh.write(json.dumps({"at": time.time(), **summary}) + "\n")
        if on_checkpoint is not None:
            on_checkpoint()
    except OSError as exc:
        # A run that trained fine must not be reported as failed because its
        # receipt could not be written.
        logger.warning(f"Could not write {log_path}: {exc}")

    return summary


if __name__ == "__main__":
    main()
