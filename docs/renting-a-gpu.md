# Renting a GPU

What a pretraining run of this architecture actually costs, and the one thing
worth fixing before paying for any of it.

## Why the parameter count is the wrong number

A dense transformer's training cost is roughly `6N` FLOPs per token, where `N`
is the parameter count. Two features of OpenMythos break that identity in
opposite directions, and both have to be applied before any cost estimate
means anything:

- **The MoE FFN stores more than it uses.** `n_experts` experts are stored;
  `n_experts_per_tok` run. At 64 and 4 that divides the expert bank by 16.
- **The recurrent block uses more than it stores.** One copy of the weights is
  applied `max_loop_iters` times. At T=16 that multiplies it by 16.

The second effect is larger, so these models cost *more* per token than their
parameter count suggests, not less:

| Variant | Stored | Touched per token | Train FLOPs/token |
|---|---|---|---|
| `mythos_300m` | 304M | 394M (T=8) | 2.36 GFLOP |
| `mythos_1b` | 1.06B | 2.58B (T=16) | 15.5 GFLOP |

`mythos_1b` costs 2.4× what a dense 1B costs per token. `training/common.py`
exposes `active_params_per_token` so a run reports the right denominator
instead of the flattering one.

## The number that dominates every other decision

The measured MFU on the dim-768 concept run was **9.8%** — 16.2 TFLOP/s out of
a 4090's 165. At 35% MFU the same work costs a third as much:

| | 21B tokens (`mythos_1b`) | 100B tokens |
|---|---|---|
| at 35% MFU | 261 H100-hours, ~$700 | 1,242 H100-hours, ~$3,300 |
| at 9.8% MFU | 932 H100-hours, ~$2,400 | 4,437 H100-hours, ~$11,700 |

The gap is **$8,400 on the 100B run**, which is more than any provider choice
on the market is worth. So it is worth knowing exactly where it went.

### Where the time went

Expert dispatch was a Python loop over `(top-k slot, expert)` pairs. For a
64-expert, top-4 config that is 256 iterations per `MoEFFN` call, and the
recurrent block calls it once per loop iteration — so **2,048 iterations per
forward pass at T=8, and 4,096 at T=16**. Three measurements, all on MPS:

**1. Time scaled with expert count at constant arithmetic.** Holding top-4
fixed so every row does the same 6.44 GFLOP of expert work:

| n_experts | ms/call | vs 8 experts |
|---|---|---|
| 8 | 111 | 1.00× |
| 16 | 242 | 2.18× |
| 32 | 434 | 3.91× |
| 64 | 764 | 6.89× |

Eight times the experts, 6.9 times the time, identical FLOPs. Whatever was
costing the time, it was not arithmetic.

**2. 18% of the call was spent before any expert ran.** `mask.any()` forces a
device-to-host synchronization every iteration, and `flat[mask]` has to count
selected rows on the host, so it synchronizes too:

| statement | share of the call |
|---|---|
| `mask = expert_ids == eid` | 1.2% |
| `mask.any()` (sync) | 5.0% |
| `flat[mask]` (bool gather) | 12.1% |
| expert matmuls + `out[mask] +=` | 81.6% |

**3. The matmuls were launch-bound, not compute-bound.** Each expert saw only
`n_tokens × topk / n_experts` rows, far too few to fill a GPU. The same 2.15
GFLOP, split different ways:

| | GFLOP/s |
|---|---|
| 1 matmul, (4096×512)@(512×512) | 1,929 |
| 64 matmuls of (64×512)@(512×512) | 677 |
| 256 matmuls of (16×512)@(512×512) | 249 |
| 1 `bmm`, (64,64,512)@(64,512,512) | 3,440 |

So the 81.6% was launch latency wearing a matmul's clothing, and `bmm` was
5× faster than the loop it replaces.

### The fix

`moe_dispatch="batched"` (now the default) sorts the `n_tokens × topk`
assignments by expert, pads each expert's group out to the largest group, and
runs every expert in three `bmm` calls. No Python loop, and one sync per call
instead of 256. Capacity is the largest observed group rather than a fixed
factor, so **no token is dropped — this is exact, not approximate**. Measured
padding waste at 64 experts is 1.36×, which the `router_bias` load balancer is
what keeps small.

| n_experts | loop | batched | speedup |
|---|---|---|---|
| 8 | 133 ms | 26.7 ms | 4.99× |
| 16 | 172 ms | 24.5 ms | 7.04× |
| 32 | 386 ms | 29.5 ms | 13.1× |
| 64 | 724 ms | 32.7 ms | **22.1×** |

End to end on a `mythos_300m`-shaped model, forward and backward:
**5,444 ms/step → 465 ms/step, an 11.7× speedup.** The batched MoE reaches 10%
of this machine's single-large-matmul throughput, against 0.5% for the loop.

`moe_dispatch="loop"` keeps the original path. The two are not bit-identical —
they sum the same products in a different order — but they agree to 1.2e-16 in
fp64 and one float epsilon in fp32, with gradients matching to 3.3e-16.
Checkpoints written with the old per-expert layout load into the new one
through a state-dict hook, so the billion-token run's weights are not stranded.

**Caveat on these numbers:** all of them were measured on Apple MPS, because
the 4090 box was unreachable when this was written. The direction is not in
doubt — three independent measurements agree, and the mechanism is understood —
but the *magnitude* on CUDA will differ, since CUDA's per-launch cost and sync
cost are both different from Metal's. The run's own MFU line is the number to
trust. Re-measure before quoting 11.7× as a CUDA figure.

### Expert granularity is a throughput decision too

Holding total expert parameters at 50.3M *and* active parameters per token
fixed, only changing how finely the bank is divided:

| n_experts | expert_dim | top-k | batched | loop |
|---|---|---|---|---|
| 64 | 512 | 4 | 35.3 ms | 672 ms |
| 32 | 1024 | 2 | 11.2 ms | 139 ms |
| 16 | 2048 | 1 | **7.9 ms** | 52 ms |

Same weights, same arithmetic per token, **4.5× the throughput** from coarser
experts — because a `bmm` over 16 groups of 2048 columns fills the hardware
better than one over 64 groups of 512. Against the original loop at 64 experts,
the coarse batched config is 85× faster.

This one is a real trade, not a free win. Fine granularity is the whole claim of
DeepSeekMoE — more, smaller experts are meant to buy quality at equal compute.
Coarsening spends that hypothesis to buy tokens. On a budget run where tokens
are the binding constraint, 4.5× more of them is probably the better side of
the trade; on a run testing the architecture itself, it is not. Worth deciding
deliberately rather than inheriting.

## Provider rates

Checked 2026-10-18. Rates move; re-check before committing.

| GPU | Modal | Cheapest found | Premium |
|---|---|---|---|
| B200 | $6.25 | $5.98 | 1.0× |
| H200 SXM | $4.54 | $3.59 | 1.3× |
| H100 SXM | $3.95 | $2.69 | 1.5× |
| A100 80GB | $2.50 | $1.19 | 2.1× |
| L40S | $1.95 | $0.79 | 2.5× |

Modal carries a 1.3–2.5× premium on the same silicon, in exchange for
per-second billing and scale-to-zero. For a single long run that elasticity is
worth nothing and the premium is real — rent dedicated hours instead. For a
burst of short paired runs it is worth exactly the idle time it avoids: 71
runs averaging 37 minutes waste about 27 GPU-hours to hourly rounding, which
at H100 rates is $73–$108. Judge it against the premium on the same work.

## The 300M budget run

`modal_300m.py` pretrains `mythos_300m` on FineWeb-Edu inside a fixed credit
budget. It is three commands, and the first two are not optional:

```bash
pip install modal && python3 -m modal setup

modal run modal_300m.py::survey      # ~$1: which card is fastest per dollar
modal run modal_300m.py::calibrate   # ~$0.25: how many tokens the budget buys
modal run --detach modal_300m.py::train
```

`survey` exists because the ranking is not predictable from the spec sheet. If
the model is FLOP-bound the H100 wins outright — 3.2× the arithmetic for 1.6×
the price. If it is launch-overhead-bound, the extra arithmetic is unusable and
the cheapest card with enough memory wins. The two hypotheses predict opposite
orderings. The dispatch fix above should have moved this model into the first
camp, but it was measured on MPS, so `survey` is what establishes that on
CUDA.

`calibrate` exists because the token target sets the cosine schedule, which
must be fixed before the run starts. Size it from a guessed MFU and the run
either stops with its learning rate halfway down the cosine or finishes early
with credit unspent.

### What $30 actually buys

At the **pre-fix** 9.8% MFU, $26 of credit on a 304M model costing 2.36
GFLOP/token. Every row here is now a floor rather than an estimate — the
batched dispatch should raise all of them, by a factor `calibrate` will
measure:

| GPU | $/h | hours | tok/s | tokens | % of Chinchilla |
|---|---|---|---|---|---|
| H100 | 3.95 | 6.6 | 41,100 | 0.97B | 16% |
| L40S | 1.95 | 13.3 | 15,000 | 0.72B | 12% |
| A100 80GB | 2.50 | 10.4 | 13,000 | 0.49B | 8% |
| A10 | 1.10 | 23.6 | 5,200 | 0.44B | 7% |

Chinchilla-optimal for 304M is about 6.1B tokens, so a $30 run lands at **7–16%
of it**. That is a real signal and a genuinely undertrained model, and the
report `calibrate` prints says so rather than rounding it up to a headline.

The honest comparison is not against a bigger budget but against the hardware
already on the desk. A 4090 reaches ~6,850 tok/s on this config, so it does the
same 1B tokens in about 40 hours, for free. **What the credit buys is six times
the wall clock, not more tokens.** Spend it when the answer is needed today, or
when the experiment needs more memory than 24GB; otherwise the local card is
strictly cheaper. Where the per-second billing does pay is the thing the single
local GPU cannot do at all: ten paired runs at once, on the Starter plan's 10
GPU concurrency, each stopping and billing nothing the second it finishes.

## What the hardware actually does (measured on CUDA, 2026-11-11)

Every figure above this section was measured on Apple MPS. These are the real
ones: five minutes per card, the actual training loop, microbatch 8 on the
80 GB cards and 2 on the A10.

| GPU | $/h | mb | tok/s | TFLOP/s | MFU | tok/$ | $26 buys |
|---|---|---|---|---|---|---|---|
| **H100** | 3.95 | 8 | **26,432** | 62.5 | 6.3% | **24.1M** | **0.63B** |
| A100-80GB | 2.50 | 8 | 11,793 | 27.9 | 8.9% | 17.0M | 0.44B |
| A10 | 1.10 | 2 | 4,120 | 9.7 | 7.8% | 13.5M | 0.35B |

**The H100 wins at every budget**, by roughly 1.8× the A10 on tokens per
dollar: 6.4× the throughput for 3.6× the price. The pre-measurement guess in
"What $30 actually buys" had the A10 as the thrifty option and was wrong,
because it assumed every card could run the same microbatch. They cannot —
the A10's 22 GiB forces microbatch 2, which means 64 sequential microbatches
of two sequences per optimizer step, and kernels that small cannot fill even
a small card.

MFU is 6–9% everywhere, so the dispatch fix did **not** reproduce its 11.7×
MPS result as an MFU figure on CUDA. That is not a contradiction: the fix
removed 2,048 Python-loop iterations and their device syncs per forward, and
what remains at 6% is a different limit — the architecture's own memory
traffic, eight loop iterations deep, at a microbatch the card can hold. The
honest reading is that the loop was *a* bottleneck, not *the* bottleneck, and
the next one is activation memory — and behind that, as the first full run
showed, the dataloader. See "The first real run" below.

### Two measurement traps, both hit

- **A probe that resumes from itself.** `measure` wrote checkpoints to the
  durable volume, so a second probe of the same card resumed from the first
  and reported a cumulative step count against one probe's elapsed time. An
  A10 read as 9,557 tok/s against a true 4,551 — a 2.3× overstatement that
  briefly inverted the ranking. Probes now write to container-local `/tmp`,
  so each is a cold start by construction.
- **Throughput sampled too rarely to exist.** `tok_per_sec` was appended once
  per `log_every`=20 steps, but a five-minute probe on an A10 completes about
  ten. It returned `0.0`, which nothing downstream reads as a failure:
  `--auto-target` would have sized the cosine schedule from zero. Sampled per
  step now, first step dropped.

Both were caught only by cross-checking two independently derived numbers
against each other. A single figure, reported confidently, would have chosen
the wrong GPU.

## What the memory actually costs (measured on CUDA, 2026-11-11)

The first run on real hardware OOM'd before its first optimizer step, which
settled a question the MPS measurements could not: this model is limited by
activation memory well before it is limited by arithmetic.

An A10 at microbatch 4 allocated **21.57 GiB of the 22.06 GiB the card
exposes** (24 GB nominal; the driver keeps about 2 GB) and died asking for 394
MiB more, inside `cross_entropy`. Backing out the fixed cost:

| Term | Size |
|---|---|
| fp32 weights + grads + Adam `m`,`v` (304.5M × 4 × 4B) | 4.87 GB |
| activations at microbatch 4 | 16.70 GB |
| **per 1024-token sequence** | **4.17 GB** |

4.17 GB of activations for *one* sequence of a 300M model is the architecture
appearing in the memory bill: eight retained loop iterations, each holding its
own MLA and MoE activations, plus the batched dispatch's padded
`(n_experts, capacity, dim)` buffer. **Part of the 11.7× dispatch speedup is
bought with memory** — the masked loop it replaced never materialized that
buffer. That is a trade worth remembering before the fix is called free.

The corrected microbatch per card, each the largest that fits in 88% of the
card (the remaining 12% covering fragmentation and the logits spike that
actually killed the A10):

| GPU | Usable | Microbatch | Est. used |
|---|---|---|---|
| H100 / A100-80GB | 79.2 GB | 12 | 55.0 GB |
| L40S | 44.5 GB | 8 | 38.3 GB |
| A100-40GB | 39.5 GB | 6 | 29.9 GB |
| A10 / L4 | 22.1 GB | 2 | 13.2 GB |

The previous table's figures (16 for the 80 GB cards, 8 for the A100-40GB, 4
for the A10) were arithmetic, not measurement, and two of those rows would
have OOM'd. Halving a microbatch is safe for the *run*, if not for its speed:
`grad_accum` is `131_072 // (micro_batch * seq_len)`, so tokens per step stay
at 131,072 and the cosine schedule is untouched. It does mean more sequential
microbatches per step — 64 rather than 32 on an A10 — so throughput pays for
it.

Confirmed on the same run: bf16 autocast is live (`AMP dtype: torch.bfloat16`
on an A10, which is Ampere and so has bf16, which is why no `GradScaler` is
needed anywhere), and the parameter accounting matches the variant exactly —
304,494,530 stored, 394,144,784 touched per token at T=8 with 4 of 64 experts.

## The first real run (H100, 2026-11-11)

250M tokens on one H100, start to finish: **1,907 steps, 2.05 hours, $8.10**
of an $11.85 budget. It stopped because it reached the token target, not
because it ran out of money or clock.

| | |
|---|---|
| eval loss | **3.9422** (ppl 51.53), from 8.75 at step 20 |
| throughput | 32,424 tok/s sustained |
| MFU | 7.8% (76.7 TFLOP/s of 989) |
| grad norm | 0.30–0.57 the whole way, no clipping events |
| tokens | 249,954,304 — 4.1% of Chinchilla-optimal for 304M |

The eval curve, every 250 steps: 5.33, 4.76, 4.59, 4.34, 4.10, 4.04, 3.97,
3.94. Still falling at the end, as 4% of Chinchilla should be. The checkpoint
loads on CPU with `strict=True`, has no non-finite tensor, and completes
"The process of photosynthesis allows plants to" with topical, grammatical
English — which at 0.8 tokens per parameter is about the most that can be
asked of it.

**The five-minute probe underestimated the real run by 23%** — 26,432 tok/s
predicted against 32,424 delivered. A probe pays fixed startup costs (cuBLAS
autotuning, allocator growth, the first stream reads) across far fewer steps,
so it is biased low. Biased low is the safe direction for a budget estimate:
the run finished early and under cost rather than being cut off mid-cosine.

### Throughput is input-bound, not just memory-bound

Per-interval throughput was **53,000 tok/s at step 120** and decayed to a flat
**32,000** by step 620, where it stayed for the remaining 1,300 steps. The
same card, the same microbatch, the same kernels — so the plateau is not what
the GPU can do, it is what the GPU was fed. At 53k tok/s the MFU would have
been 12.7%.

The prime suspect is one line of log noise:

```
Too many dataloader workers: 4 (max is dataset.num_shards=2).
Stopping 2 dataloader workers.
```

Splitting `sample-10BT` into 2 shards — shard 0 train, shard 1 eval — caps the
dataloader at **two** workers, so two processes do all the HTTP streaming and
all the GPT-2 tokenization for a card consuming 131,072 tokens per step. The
early 53k is consistent with a prefetch buffer built during model init and
first-step warmup; the 32k plateau is consistent with the steady-state rate
those two workers can sustain. Sharding the training stream more finely and
raising `num_workers` is the cheap experiment, and it is testable in a
five-minute probe before any paid run.

So the MFU story has two layers, and the earlier section named only one.
Activation memory sets the microbatch; the input pipeline then keeps the card
from using even the microbatch it has. Neither is the MoE dispatch loop.

### One logging artifact, recorded so it is not mistaken for a result

Two intervals report ~65,000 tok/s (steps 1260 and 1760) — exactly 2× the
plateau. `eval_every` is 250 and `log_every` is 20, so an eval lands halfway
through a logging interval and resets `t0`; the next line then divides 20
steps' worth of tokens by 10 steps' worth of elapsed time. The summary's
`tok_per_sec` is sampled per step and is unaffected, but the log line reads
2× high in exactly those two places.

## Budget mechanics

- **`Budget`** (`training/common.py`) is a wall-clock stop, not a schedule. A
  run that halts on it halts mid-cosine, which costs real loss; it exists so a
  bad throughput estimate costs money instead of costing the run.
- **`Watchdog`** (`training/common.py`) is the other half of `Budget`. The
  budget can only check the clock between steps, so it cannot see a hang
  inside one — and the likely hang is the dataloader blocking on an HTTP read
  from the stream. A thread watches a heartbeat and `os._exit(75)`s the
  process when it goes stale, because ending the container is the only thing
  that stops the billing; an exception would not interrupt a main thread stuck
  in a socket read. Default 20 minutes, which has to clear the longest
  *legitimate* gap — a checkpoint write to a network volume.
- **A volume write is not durable until `commit()` returns.** Checkpoints are
  committed as they are written, not at the end of the run, so an exit that is
  not the clean one — timeout, OOM, watchdog — still leaves the last
  checkpoint. Without that, a ten-hour run would keep nothing.
- **`retries=0`** is set explicitly, so a crash loop cannot bill for container
  boots.
- **Modal caps a function at 24h.** The budget is set below the timeout so the
  run stops itself and checkpoints rather than being killed. It resumes from
  the volume either way.
- **The held-out split** is shard 1 of 2 of `sample-10BT`; training takes shard
  0. Splitting the stream rather than the documents is what makes the eval
  number mean something.
- **`mythos_300m` uses GPT-2's 50257-token vocabulary**, not the 201k of
  `openai/gpt-oss-20b` that `MythosTokenizer` defaults to. Embeddings are
  weight-tied, so 201k rows at dim=1024 would spend 206M parameters — two
  thirds of the budget — on a lookup table. It also matches the tokenizer the
  concept tables are built against, so the concept channel can be switched on
  later without rebuilding them.

## Watching a run while it is running

A rented run that reports only at the end is a run you cannot stop early. The
training script emits one flat row per log interval, per eval and one at exit,
to three places at once:

- **`curve` in the summary dict**, so one JSON object is the whole run.
- **`metrics.jsonl` beside the checkpoints**, durable as of the next commit.
  This is what a container that dies before writing a summary leaves behind.
- **`on_metrics`**, a hook. `modal_300m.py` points it at a `modal.Dict` keyed
  by run name, which is readable from any machine while the run is still
  going.

The Dict and the file fail in opposite ways and that is the reason for both.
The Dict is live but is not a record — it is keyed by run name and a rerun
overwrites it. The file is a record but only as durable as the last commit.
`curves --source auto` takes the Dict when it has rows and falls back to the
file.

```bash
modal run modal_300m.py::curves                      # every run, live
modal run modal_300m.py::curves --runs main,concept-attend \
    --skip-tokens 40e6 --out ab.png
```

The hook is wrapped so that it can never end a run: a metrics sink that is
down costs a warning line, not two hours of H100. It also beats the watchdog
on both sides, because a network call inside the training loop is a plausible
place to block and blocking there would otherwise look exactly like a hang.

**Plotting**: `scripts/plot_curves.py` also runs standalone on files already
on disk, and with `--from-log` it reconstructs a curve from a container log —
which is how the first 300M run, which finished before the hook existed, is
still plottable as the control of an A/B.

Two things the plotter does deliberately:

- **No twin axis.** Loss and throughput get their own panel. Overlaying two
  measures on one chart with two y-scales is the fastest way to make a
  training chart lie about which curve moved.
- **It drops exactly four throughput samples from pre-2026-11-11 logs**, at
  steps 260, 760, 1260 and 1760. `eval_every`=250 is not a multiple of
  `log_every`=20, so those evals reset the interval timer halfway through a
  logging window while the rate was still divided by `log_every` — they read
  2x high. They are found by that arithmetic and not by size, because a
  threshold on magnitude also deletes the genuine 50–60k tok/s of the first
  few hundred steps, which is not noise: it is the prefetch buffer draining,
  and it is the most interesting thing in the panel.
