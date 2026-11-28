# Recommended Training Datasets

| Dataset | HuggingFace | Tokens | License | Use |
|---|---|---|---|---|
| FineWeb-Edu | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | 1.3T | Apache 2.0 | Primary pretraining |
| OpenHermes 2.5 | [teknium/OpenHermes-2.5](https://huggingface.co/datasets/teknium/OpenHermes-2.5) | ~1M samples | Apache 2.0 | Instruction tuning (~5% mix) |
| OpenWebMath | [open-web-math/open-web-math](https://huggingface.co/datasets/open-web-math/open-web-math) | 14.7B | ODC-By | Math/reasoning boost |

---

## Primary Pretraining

### FineWeb-Edu
- **HuggingFace:** `HuggingFaceFW/fineweb-edu`
- **Size:** 1.3T tokens
- **License:** Apache 2.0
- **Why:** Web text filtered for educational quality. Outperforms The Pile, C4, and RefinedWeb on downstream benchmarks. Already deduplicated and cleaned.
- **Start with:** `sample-10BT` to validate your pipeline, then `sample-100BT` or the full corpus for a serious run.

## Supplementary

### OpenHermes 2.5
- **HuggingFace:** `teknium/OpenHermes-2.5`
- **Size:** ~1M instruction samples
- **License:** Apache 2.0
- **Why:** High-quality instruction-following data. Mix in ~5% by token count on top of FineWeb-Edu to improve instruction following without degrading general capability.

### OpenWebMath
- **HuggingFace:** `open-web-math/open-web-math`
- **Size:** ~14.7B tokens
- **License:** ODC-By
- **Why:** Math-focused web text. Add if you want stronger quantitative and symbolic reasoning. Particularly useful for the 10B+ variants where reasoning depth matters.

## Token Budget Recommendations

| Variant | Chinchilla-optimal | Recommended (looped) |
|---|---|---|
| 1B | ~20B tokens | ~10–15B tokens |
| 3B | ~60B tokens | ~30–40B tokens |
| 10B | ~200B tokens | ~100–150B tokens |
| 50B+ | ~1T+ tokens | ~500B+ tokens |

The looped architecture is more sample-efficient than a standard transformer — same validation loss is reachable with fewer tokens due to faster convergence. The "recommended (looped)" column reflects this and is based on the Tiny Shakespeare result where OpenMythos reached equivalent loss ~2.5× faster than nanoGPT.

---


## ConceptNet Numberbatch (optional static knowledge channel)

Not a training corpus. Numberbatch supplies 300-dimensional term vectors that
OpenMythos can fuse into the network at configurable sites: the token
embedding (`embed`), the encoded input `e` that the recurrent block re-injects
at every loop iteration (the default), and the recurrent attention input
(`attn`). Each enabled site has its own zero-init gate. Disabled by default.

| Resource | Source | Terms | License |
|---|---|---|---|
| Numberbatch 19.08 (English) | [conceptnet-numberbatch](https://github.com/commonsense/conceptnet-numberbatch) | ~516k | CC-BY-SA 4.0 |

```bash
python scripts/download_numberbatch.py
python scripts/build_concept_table.py \
    --input data/numberbatch/numberbatch-en-19.08.txt.gz \
    --out data/concept_table.pt
```

**Download.** The file is streamed to a `.part` file and renamed into place
only after two checks pass: the number of bytes received matches the server's
`Content-Length` (when the server sends one), and the whole archive
decompresses to the end behind a `<term_count> 300` header. A failed or
interrupted download removes the `.part` file. If the file already exists it
is not downloaded again, but it is still verified, which costs one full
decompression pass; a truncated or corrupt file stops with a message to re-run
with `--force`. There is no checksum and no resume. `--multilingual` fetches
the multilingual file instead.

**Building the table.** `build_concept_table.py` aligns the vectors to one
tokenizer and writes two lookup paths.

| Flag | Default | Effect |
|---|---|---|
| `--tokenizer` | `openai/gpt-oss-20b` | Tokenizer the table is aligned to. Must be the one the model trains with. |
| `--vocab-size` | the tokenizer's `vocab_size` | Row count of the unigram table. Must equal `cfg.vocab_size`. |
| `--max-span` | `6` | Longest token-id span indexed. `1` disables the span path. |
| `--lang` | `en` | For the multilingual file, whose terms look like `/c/fr/chat`: keep only terms prefixed with this language. Other prefixes are skipped; unprefixed terms (the English-only file) are always kept. The script exits if the file has prefixed terms but none for `--lang`. |
| `--bare-unigrams` | off | Also give unigram rows to continuation pieces (see below). |

- **Unigram path.** One row per token id, for terms the tokenizer emits as a
  single *word-initial* token, meaning the token decodes with leading
  whitespace. Surfaces are stripped and lowercased, so ` Photos` and ` photos`
  get the same vector. Continuation pieces get no row by default, because the
  `cat` inside `con|cat|en|ate` would otherwise receive the vector of the
  unrelated word. The cost: a word at the very start of a document has no
  leading space and gets no unigram row. `--bare-unigrams` restores rows for
  continuation pieces.
- **Span path.** Every term is tokenized in three casings (lowercase, sentence
  case such as `Machine learning`, and per-word capitals such as
  `Machine Learning`), each both bare and with a leading space. Id sequences
  of length 2 to `--max-span` are kept.
- **Conflicts.** When one token id or id sequence is reachable from several
  terms, the first term in the file wins, on both paths. The script prints how
  many collisions it resolved.

Then enable it on the model:

```python
from open_mythos import MythosTokenizer, OpenMythos, mythos_3b

cfg = mythos_3b()
cfg.vocab_size = MythosTokenizer().vocab_size  # must match the table's rows
cfg.use_concept_injection = True
cfg.concept_max_span = 6                     # match the build's --max-span
cfg.concept_sites = ("embed", "e", "attn")   # any non-empty subset
cfg.concept_combiner = "cross"               # "mean" | "attend" | "cross"
model = OpenMythos(cfg)
summary = model.load_concept_table(
    "data/concept_table.pt", tokenizer_id="openai/gpt-oss-20b"
)
```

`load_concept_table(source, tokenizer_id=None)` raises `RuntimeError` if
`tokenizer_id` is given and differs from the tokenizer the table was built
for, if the table's `vocab_size` differs from the model's, or if the table
shape does not match the config. Span lengths above `concept_max_span` are
skipped with a warning and listed in `summary["dropped_span_lengths"]`.
Calling the model with the channel enabled but no table loaded raises
`RuntimeError`.

**Sites.** `embed` adds the delta to the token embedding before the Prelude,
`e` adds it to the frozen encoding that the recurrent block re-injects every
iteration, and `attn` adds it to the recurrent attention input on each
iteration. Each site has its own zero-init gate, so they can be enabled
together and ablated separately.

**Combiners.** A position can have several concept vectors available: its own
unigram entry plus every span ending there. `mean` applies a learned weight
per slot, then divides by the number of valid slots (not by the sum of the
weights). `attend` lets a query from the site's hidden state pick among them.
`cross` runs causal cross-attention over the whole sequence's concept memory,
so a token can read a concept that completed earlier.

**Causality.** A span delivers its vector at its *last* token, the first
position where the span is fully observed. Delivering it earlier would hand
the model the identity of its own next-token target. So when the GPT-2
tokenizer splits ` photosynthesis` into ` photos|ynthesis`, the first fragment
receives no span vector, the second receives the word vector, and every later
token can reach it through the `cross` memory.

**Loading and checkpoints.** Every lookup structure is a non-persistent
buffer, so the table never enters `state_dict`: checkpoints stay small and do
not depend on which table is loaded. It must therefore be loaded after
building the model on every run and every distributed rank. Every site's gate
starts at zero, so an untrained model is numerically identical to the baseline
until training moves them. Enabling the channel does add trainable `concept.*`
parameters, so resuming a checkpoint saved without it needs
`model.load_state_dict(..., strict=False)` (the only missing keys should be
`concept.*`) plus a fresh optimizer state.

**Coverage.** Coverage is partial by design. A term the tokenizer emits as one
word-initial token matches through the unigram table. A term split across
several tokens matches through the span table at its last fragment only;
earlier fragments get no span vector, although a word-initial fragment that is
itself a word, like ` photos`, still gets its own unrelated unigram row.
Uncovered unigram rows are all zeros and the projection is bias-free, so under
`mean` and `attend` a position with no candidates gets exactly zero. Under
`cross` an uncovered position can still read concepts that completed earlier
in the sequence, so its delta is not zero.

**Licensing:** Numberbatch is CC-BY-SA 4.0 while this repository is MIT. Neither
the downloaded vectors nor the derived table may be committed; both are covered
by `.gitignore`. Attribution: Robyn Speer, Joshua Chin and Catherine Havasi
(2017), "ConceptNet 5.5: An Open Multilingual Graph of General Knowledge".

## ConceptNet graph (optional retrieval of concepts the text lacks)

The table above can only inject concepts the text already contains. The graph
adds the other direction: from a concept a position has, walk out to related
concepts it does not have, and let the model attend over those too. Numberbatch
was retrofitted on this graph, so the relations are implicit in the vectors,
but only the assertions dump carries them explicitly.

| Resource | Source | Size | License |
|---|---|---|---|
| ConceptNet 5.7 assertions | [conceptnet5 downloads](https://github.com/commonsense/conceptnet5/wiki/Downloads) | ~500MB gzipped | CC-BY-SA 4.0 |

```bash
python scripts/download_conceptnet_edges.py
python scripts/build_concept_graph.py \
    --edges data/conceptnet/conceptnet-assertions-5.7.0.csv.gz \
    --table data/concept_table_gpt2.pt \
    --out data/concept_graph_gpt2.pt
```

**Download.** Same machinery as the vectors: streamed to a `.part` file,
byte count checked against `Content-Length`, whole archive decompressed, and
the first row checked for five tab-separated fields with `/a/`, `/r/` and
`/c/` URIs. No checksum, no resume.

**Building the graph.** The builder needs a table built by the current
`build_concept_table.py`, which records the term behind each row (`span_terms`,
`unigram_terms`). Without those a row is a vector and nothing else, and a walk
has nowhere to start. Rebuild an older table before running this.

| Flag | Default | Effect |
|---|---|---|
| `--max-degree` | `32` | Neighbours kept per node, strongest edges first. ConceptNet hubs have tens of thousands of edges, almost all weak. |
| `--min-weight` | `1.0` | Drop edges below this weight. |
| `--held-out` | `20000` | Probe edges removed from the adjacency entirely. |

Nodes are English terms that appear in the assertions *and* have a Numberbatch
vector, so anything a walk reaches can also be injected. Edges are stored in
both directions, the reverse carrying its own relation id, and each node's
neighbours are sorted strongest-first so taking the top few needs no scoring.

**Using it.**

```python
cfg = MythosConfig(
    ..., use_concept_injection=True, concept_max_span=6,
    concept_combiner="attend",   # the walk needs attend; it scores retrieved slots
    concept_walk="fixed",        # "none" (default) or "fixed"
    concept_walk_k=4,            # retrieved concepts kept per position
    concept_walk_fanout=4,       # neighbours considered per seed concept
)
model = OpenMythos(cfg)
model.load_concept_table("data/concept_table_gpt2.pt")
model.load_concept_graph("data/concept_graph_gpt2.pt")   # table first: it is checked against it
```

Retrieved vectors join the position's own candidates in one softmax, so the two
compete for the same attention, and the gate is shared with the site. The
architecture is identical with `concept_walk="none"`, which is what makes that
setting the control to judge a walking run against.

**Causality.** A walk starts only from nodes a position reached causally, so it
inherits the table's causality: no retrieved concept can depend on a later
token. `tests/test_main.py::TestConceptWalk::test_walk_is_causal` asserts the
concept path is bit-identical over a shared prefix.

**Licensing:** the ConceptNet assertions are CC-BY-SA 4.0, as is any graph
derived from them, and `.gitignore` covers `data/`. Attribution as above.

## What the concept channel actually buys (93 runs, aggregated)

`tests/concept_benchmark.py` has been run across five scales. Every number
below is a mean of final held-out loss over the seeds in that sweep, against
the baseline from the same sweep and the same seeds:

| Sweep | tokens | dim | arm | Δ loss | seeds |
|---|---|---|---|---|---|
| results | 12M | 128 | `real-mean-e` | **−0.0415** | 3 |
| gateinit | 12M | 128 | `real-attend-embed+e+attn` | −0.0313 | 3 |
| scale3000 | 25M | 128 | `real-mean-e` | **−0.0378** | 3 |
| big512 | 197M | 512 | `real-attend-embed+e+attn` | −0.0272 | 3 |
| big512 | 197M | 512 | `real-mean-e` | −0.0233 | 3 |
| night768 | 393M | 768 | `real-attend-embed+e+attn` | **−0.0364** | 3 |
| billion768 | 1,044M | 768 | `real-attend-embed+e+attn` | −0.0340 | 1 |

Run-to-run spread within a sweep is ±0.003 to ±0.016, so a −0.03 effect is
several sigma at every scale, and it does **not** decay as tokens grow — the
1B-token run is as good as the 12M one.

**The control is what makes this credible.** `shuffled_tied` keeps the table's
tie structure and the arm's parameter count but destroys which vector belongs
to which token. At 197M tokens it bought −0.0025 against the real table's
−0.0233. So the gain is ConceptNet's semantics, not the extra parameters, not
the gate, and not the shuffle-invariant statistics of the table.

**And it lands where it should.** Held-out loss split by what the table
injects at the position (`big512`, seed 0):

| | baseline | real-mean-e | shuffled_tied | Δ real |
|---|---|---|---|---|
| `span_end` | 3.9708 | 3.8870 | 3.9625 | **−0.0838** |
| `unigram` | 4.1198 | 4.1039 | 4.1198 | −0.0159 |
| `after_span` | 4.1436 | 4.1288 | 4.1403 | −0.0148 |
| `none` | 4.1085 | 4.0992 | 4.1078 | −0.0093 |

The channel delivers a vector to `span_end` and `unigram` positions and to no
others, and that is where nine tenths of the gain is. A flat improvement
across all four rows would have meant something else was responsible.

**Retrieval is dead.** `--walk fixed` measured −0.0051 against `--walk none`'s
−0.0250 at 12M tokens: adding the graph made the arm *worse*, and costs 25% of
throughput. Under a nested gate it is a wash (−0.0226 vs −0.0250). Nothing in
93 runs supports switching it on.

**Throughput cost**, measured on CUDA at dim 512/768:

| arm | tok/s vs baseline | extra params |
|---|---|---|
| `mean` / `e` | 97.5% | +244k |
| `attend` / `embed+e+attn` | 90.3% | +363k |
| `attend` + `walk fixed` | 75.2% | +482k |

**What has never been measured: the router.** `concept_router="mix"` was
unreachable until 2026-11-11 — the benchmark had no `--router` flag and
`build_model` enumerated config fields by hand, so the seven `concept_router_*`
fields could not arrive. There are zero router results. See
`concept_overrides()` for the guard that now makes a dropped field a startup
error.

### Running the A/B at 300M on Modal

The tables are CC-BY-SA 4.0 and must not go into the image, which would
redistribute them. They live on a private volume, uploaded once:

```bash
modal volume create openmythos-concept-data
modal volume put openmythos-concept-data data/concept_table_gpt2.pt /concept_table_gpt2.pt
```

Two things an A/B here has to get right, both of which the harness now
enforces rather than trusting:

- **`--run` is not optional.** Checkpoints resume from the newest file in
  their directory, so a second arm pointed at the bare `/ckpts` resumes from
  the first arm's weights. Each arm gets its own subdirectory.
- **The arms share `--seed`, and the base weights are copied, not re-drawn.**
  `ConceptFusion` is constructed partway through `__init__` and shifts the RNG
  stream for every module after it, so seeding alone does not give two runs
  the same base weights. The arm is built, then the control's `state_dict` is
  loaded into it. At `--gate-init 0` the result is bit-identical to the
  control at step 0, verified by forward pass.

```bash
# The arm, as it was actually run (gate_init 0.01, all three sites, attend)
modal run --detach modal_300m.py::train_long --gpu H100 --hours 3 \
    --target-tokens 250000000 --no-auto-target \
    --run concept-attend --concept on --sites embed,e,attn \
    --combiner attend --gate-init 0.01 --seed 0

# Its seeded control: same seed, no channel, its own directory
modal run --detach modal_300m.py::train_long --gpu H100 --budget 10 \
    --target-tokens 250000000 --no-auto-target --run control-s0 --seed 0

modal run modal_300m.py::compare \
    --control control-s0/step_0001907.pt --arm concept-attend/step_0001907.pt
```

`compare` re-scores both checkpoints on the *same* fixed slice — the first 64
microbatches of held-out shard 1 — because a run's own final eval is taken at
whatever position its eval iterator had reached, which differs between runs
that stopped at different steps.

### The 300M A/B: control numbers

The control is the 250M-token H100 run of 2026-11-11 (`step_0001907.pt`),
re-scored by `score` on the fixed slice — the first 64 microbatches of
held-out shard 1, 524,288 tokens:

| category | control loss | tokens |
|---|---|---|
| **overall** | **3.9704** | 524,288 |
| `span_end` | 3.8950 | 60,103 |
| `unigram` | 3.9721 | 332,035 |
| `after_span` | 4.0066 | 110,165 |
| `none` | 3.9688 | 21,985 |

Note 3.9704 against the 3.9422 the run itself reported at exit. Same weights,
different tokens: the in-run eval iterator had walked 1,907 steps into the
held-out stream by then. That gap is the whole reason `score` exists, and it
is larger than the effect an A/B is looking for — comparing two runs' own
final evals would have been reading noise.

**One limitation, stated plainly.** The control run predates `MYTHOS_SEED` and
was unseeded, so the arm cannot share its base weights; the two differ by
their initialization as well as by the channel. Prior sweeps put the
seed-to-seed spread of a baseline at ±0.003 (dim 768, n=3) against an expected
effect near −0.03, so this is roughly a ten-sigma question and the comparison
survives — but it is a two-sample comparison with one sample each, not the
paired design `build_model` gives the small-scale sweeps. The per-category
gradient is the part that does not depend on the control at all: the channel
injects at `span_end` and `unigram` and nowhere else, so a gain concentrated
there is internal evidence no difference in initialization can produce.

Re-running the control seeded would make it properly paired, at the cost of
another ~$8. It was not done because the credit does not cover both.

### The 300M A/B: the first, unpaired result (superseded)

> **Superseded by the paired control below.** The numbers in this section
> compare the arm against the unseeded control of 2026-11-11. Against a
> seeded control that shares the arm's base weights, the arm loses.


Both checkpoints scored on one identical 524,288-token slice
(`modal run modal_300m.py::compare`), 1,907 steps and 250M tokens each:

| category | control | concept arm | delta | tokens |
|---|---|---|---|---|
| **overall** | 3.9704 | **3.9617** | **−0.0087** | 524,288 |
| span_end | 3.8950 | 3.8634 | **−0.0316** | 60,103 |
| unigram | 3.9721 | 3.9646 | −0.0076 | 332,035 |
| after_span | 4.0066 | 4.0057 | −0.0009 | 110,165 |
| none | 3.9688 | 3.9658 | −0.0031 | 21,985 |

The arm is ahead, and the gradient has the shape the channel predicts: the
gain is four times larger at `span_end` — the position where a multi-token
ConceptNet span has just closed and the table injects its vector — than at
positions the table never touches. Extra parameters would lift every category
about equally. They do not, so what is helping is where the knowledge is.

**The gates moved**, which rules out the other boring reading. All three
started at 0.01 and grew 2–6×: `embed` to a mean of 0.0597, `e` to 0.0420,
`attn` to 0.0170, with individual gates reaching 0.20. The model opened the
channel rather than learning to ignore it. Had they stayed at 0.01, "ConceptNet
does not help" and "the channel was never used" would have been
indistinguishable.

**The effect is attenuating with scale**, and that is the most interesting
number here:

| sweep | tokens | dim | span_end delta |
|---|---|---|---|
| big512 (seed 0) | 197M | 512 | −0.0838 |
| 300M A/B | 250M | 768 | −0.0316 |

Roughly a third of the benefit, at 1.5× the dim and 1.3× the tokens. That is
the expected trajectory — the model learns from data what the table was
lending it — and extrapolating it is the thing worth doing before spending
more on this channel. It does not say the channel is worthless; it says its
value is a decreasing function of how much text the model has already seen,
and the useful question is where the curve crosses the ~9% throughput cost.

**Caveats that have not gone away.** The overall −0.0087 is about 3× the
measured seed spread (±0.003), so it is probably real but not comfortably so;
the control is unseeded, so this is unpaired; and n=1 per arm. The
per-category gradient carries more weight than the overall number precisely
because it is internal to the arm.

Throughput could not be measured from this pair: Modal served the control an
H100 and the arm an H200, so the arm's higher tok/s is the card, not the
channel. The dim-512 sweep's 90.3% remains the best estimate of the cost.

Curves: `scripts/plot_curves.py`, which collapses an OOM-retried or resumed
log to the attempt that actually finished.

### The 300M A/B, paired: the result reverses

The control was re-run on 2026-11-28 with `--seed 0` into `control-s0`:
the same base weights the arm was built from, the same unshuffled
FineWeb-Edu stream, the same code, an H100, 250M tokens in 2.05h for $8.08.
Scored against the arm on the same 524,288-token slice:

| category | seeded control | concept arm | delta | tokens |
|---|---|---|---|---|
| **overall** | **3.9400** | 3.9617 | **+0.0216** | 524,288 |
| span_end | 3.8509 | 3.8634 | +0.0125 | 60,103 |
| unigram | 3.9485 | 3.9646 | +0.0160 | 332,035 |
| after_span | 3.9654 | 4.0057 | +0.0403 | 110,165 |
| none | 3.9285 | 3.9657 | +0.0373 | 21,985 |

Positive deltas favour the control. **The arm is behind in every category.**
The training curves say the same thing: the two runs are level to within
0.01 through step 1000 (4.201 vs 4.206), and the arm falls behind from there
(step 1500: 3.974 vs 3.992; step 1900: 3.878 vs 3.894). Unlike an eval slice,
that cannot be one unlucky batch.

What this does to the earlier reading:

- **The −0.0087 "win" was the control's draw, not the channel.** The two
  controls differ only by initialization (and the code between 2026-11-11
  04:30 and the A/B wiring), and they are 0.030 apart on the same slice
  (3.9704 vs 3.9400). That is ten times the ±0.003 seed spread measured at
  dim 768 on the small sweeps, so that figure does not carry to a 2h, 250M
  run; the honest seed spread at this scale is unknown, and is plausibly as
  large as the effects being chased.
- **The per-category gradient survives only in a weak form.** `span_end` is
  still where the arm loses least (+0.013 against +0.037–0.040 at positions
  the table never touches), so the vector it injects is still worth something
  locally. But the channel costs more elsewhere than it buys there. The
  earlier argument — that a gain concentrated at `span_end` cannot come from
  initialization — was right about the gradient and wrong about its sign.
- **The gates opening is not evidence of benefit.** They grew 2–6× and the
  model is worse; a model can open a channel that hurts the global loss
  because each gate follows its local gradient.
- **The scale trend is steeper than recorded.** At dim 512 the channel won
  (−0.084 at `span_end`); at 300M, paired, it loses overall. Whether that is
  attenuation reaching zero or this configuration (`attend` combiner, all
  three sites, gate 0.01) being worse than the dim-512 one is not separable
  from this pair.

Still n=1 per side, and the arm ran on an H200 where the control ran on an
H100 (bf16 numerics differ slightly by card, not by 0.02). The conclusion the
pair supports: **at 300M and 250M tokens, this ConceptNet channel does not
help, and probably hurts**, and the next run worth paying for is a second
seed of each, not a larger arm.
