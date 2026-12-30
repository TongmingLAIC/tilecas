---
name: ako4all
description: Drive an agentic loop that iteratively optimizes a GPU kernel for maximum speedup. Use this skill whenever the user wants to optimize / speed up / benchmark a GPU kernel (CUDA, Triton, TileLang, C++, Python), mentions AKO / AKO4ALL / AKO4X / agentic kernel optimization, asks to "make this kernel faster", or has a kernel they want measured against a PyTorch reference. The skill handles setup, profiling (ncu), correctness checking, iteration logging, and git commits. Bootstraps a workspace in any directory the user points at.
---

# AKO4ALL — Agentic Kernel Optimization

Drive a profile → modify → benchmark → log → commit loop on a GPU kernel until it runs faster than the reference. The user provides at minimum a kernel; everything else (reference, inputs, bench script, hints) is optional.

## Select the workflow from the supplied contract

**When a runner already provides the solution interface, evaluator and iteration rules, use this section for the whole loop.** The standalone bootstrap, branch, plan template, fixed stall thresholds, profiling and commit rules below are for independent workspaces. Honor the supplied paths, permitted tools, GPU access method, evaluator, source format, notes, Git requirements and stop conditions. A single-file `run(*args)` task stays self-contained. Keep the official wrapper unchanged and use it for every measurement. If GPU access is restricted to that wrapper, do all other diagnosis offline. Never touch locks, measurement records, evaluator settings, inputs or timing.

1. **Start with the work the reference requires.** Read the input contract and the aggregate used for selection. For each workload regime note the active rows or tiles, required input and output bytes, reductions, dtype of intermediates, rounding boundaries, and legal layout assumptions. Identify expensive extra passes, repeated operands, workspace and launches. Include conversion, initialization and final reduction in each candidate. Predict which case will change and in what direction.
2. **Choose a competitive first mapping.** For a stream, assign aligned contiguous packs to adjacent lanes and fuse the producer with its consumer. For row reductions, compare a CTA per row with several rows per CTA or a split across warps based on independent work. For thin matrix problems count output CTAs against usable SMs, then consider parallelism along the reduction dimension. Prefer a level that exposes the control needed now. Direct CUDA with the TileCas bridge is a viable root when permitted. Use the TileCas guide for concrete lowering and cache experiments.
3. **Get a complete pass early.** Count the actual positional slots, including optional None arguments and sequences passed as one argument. Check all returned tensors, their order, shapes, strides and dtypes. Extracted reference comments can omit optional arguments or delegates. Verify against the callable and the runner's diagnostics. Independently check the compiled device ABI using TileCas `--module`. Check tails, offsets, stride and alignment, narrowing and special values, reduction participation, aliasing, current stream and scalar ABI. Keep a valid general path for all supported inputs. Cache compiled functions by immutable configuration, never computed answers, input pointers or tensor contents. After a failure, fix the first decisive defect. Do not rank a partial pass.
4. **Run comparisons with an interpretable parent.** Preserve the exact validated source. Keep trials separate from the winner. Use an observation to choose the next change, such as scalar global instructions, redundant reads, an exposed shuffle chain, a partial grid wave or a second launch. Check emitted instructions or a controlled perturbation before repeating tile sweeps. Distinguish changing the mapping from tuning an instruction. If a useful idea moves a cost elsewhere, try a version that keeps its benefit while removing that cost.
5. **Read every case.** Keep full per-case timings and the official aggregate, including slow repeats. If cases favor different strategies, branch only on legitimate runtime properties that affect the algorithm, such as alignment, dtype or available parallelism. Validate the combined implementation. For a geometric mean, compare ratios across cases. A large absolute gain on one long case can lose to a proportional regression on a short one.
6. **Resolve noise and finish.** Interleave unchanged parent and contender runs for close calls, surprising jumps and regressions on untouched cases. Keep compile and queue time separate from kernel latency. Record parent, changed mechanism, full result, evidence and disposition in the requested form. A single minimum, a theoretical bandwidth estimate or an instruction count cannot establish a winner. For very short kernels, interleave the parent with an unchanged repeat of a surprising first result before abandoning an entire mapping. A spike on one case after a build can dominate the aggregate. Keep it in the record. Check whether a different source even changed the hot entry with TileCas `--compare`. If its machine words match, investigate launch geometry, descriptors, host work and timing variation before tuning it again. Budget for restoring the exact best validated source and completing the required final measurement before the deadline. Report repeat spread and any outstanding limitations.

### What to change when local tuning stalls

- **Global statistic followed by a map.** Count how much of the input must be read twice. Try a CTA, then a Hopper cluster with DSM for a small reduction domain. For a larger domain, compare a multi-launch baseline with a cooperative grid that fits concurrently. Check TileCas `cooperative_capacity` for the actual compiled entry. Keep input packs in registers and shared memory across grid sync, prioritize only the remaining rereads in L2 and consume those in reverse strip order. See `tl::RetainedPacks` for a fused magnitude reduction. Sweep one pack at a time near the spill threshold. Check full coverage at the chosen grid size.
- **Integer decisions from floating scales.** Trace the scale floor, its dtype and shape, multiplication by a rounded constant versus division, the rounding mode and the clamp order. A small scale error can change an integer at a half-step. Check exact ties, both sides of ties, small magnitudes and the most negative code. Preserve the reference decision unless equivalence over the input domain is established.
- **Projection and row norm over the same features.** If tensor cores have headroom, compare a separate sum of squares against appending the input rows to the right operand of a projection. The diagonal of the resulting Gram tile gives the norms squared. Skip stores for unused elements. Count extra MMA work and accumulator pressure. For mixed precision, compare an FP32 baseline with two BF16 coefficient planes via `T.split_bf16` only when the error budget permits. Include packing and split reduction in the timing.
- **Tiny elementwise and gated outputs.** First write the rounding sequence. A BF16 product rounded before a residual addition cannot in general use one fused BF16 multiply-add. Try paired operations with separate RN steps, e.g. `T.packed_axpy`. Compare coalesced 64- and 128-bit loads, one or two warps per CTA, and one broadcast group per CTA against sharing the branch across several groups. Check that the packed type actually led to vector stores. TileCas `--packs` can find scalarized runs. Confirm alignment independently.
- **Too few rows.** Try several CTAs per row when repeating the reduction is cheap. Have each CTA reduce the entire row and write a disjoint strip. Read weights and epilogue operands only for that strip. Keep its input pack live. Compare one CTA and a warp per row, counting replicated traffic. Preserve identical row statistics across writers when required. Do not overwrite inputs while another CTA might still read them. Use a dynamic outer extent when it affects only the grid. The TileCas recipe combines `T.local_dot`, `T.block_sum_f32` and packed transfers.
- **Whole-row gather or routing.** Compare two strategies early. Have a warp or CTA read a few IDs, issue independent packed loads, then store contiguous strips. Or have one Hopper producer issue raw bulk copies for selected rows into consecutive shared slots and one bulk store for the group. Try `T.bulk_gather_rows` when complete rows fit. Check signed indices, 64-bit byte offsets, valid tail IDs, shared footprint and the final copy wait. Try L2 retention on the large source alone before adding write hints.
- **Indirect reads.** Count the dependent steps from a scalar index to the first useful load. For a short contiguous list, load naturally aligned groups of four words, then a pair and a singleton as needed. Never assume readable padding. Compare issuing independent key and value packs together with delaying one stream until after the first reduction. In TileLang try `T.load_indices` and `T.load_indexed128` for page or embedding lookups. Check pre-barrier branches and local spills. Fewer registers can cost more exposed memory latency.
- **Few queries, many keys.** Compare one CTA per output head against sharing a KV tile among sibling heads. Repeated reads may be cheaper than reducing an already thin grid. Include an FP32 SIMT dot baseline with adjacent feature packs and a subgroup per key. Reduce the row maximum, then accumulate the numerator and denominator against the same shift. Benchmark L2 retention on reused KV and the index stream. With a warp per short key tile, assign whole tiles within each page to avoid redundant page lookups. Compare loading values immediately after the ID against delaying them until scores are ready. A warp-local maximum allows one CTA barrier if you rescale both the numerator and mass at the merge. Trace one output coordinate through every permutation. Only lanes carrying the same coordinate may reduce together. Count a replicated mass once.
- **Many queries.** Estimate useful causal tiles per CTA. Schedule deeper prefixes early and spread long sequences over waves. Compare one warpgroup per tile with larger tiles at the measured register count. Try WGMMA shared/shared for scores, register/shared for weighted values and TMA for repeated aligned tiles. Stage a packed output only if it avoids scattered stores. Use a short direct path if setup dominates. Preserve signed scale, partial pages, ragged boundaries, mask convention, empty rows and the requested log base. A single valid key permits copying its value when the contract allows it, but the score still contributes to log-sum-exp.
- **Sampling and rank selection.** Establish the exact RNG, subsequence and offset contract, including which decisions share a draw. Separate sparse proposal checks from dense distribution work. For a long row and a small batch try parallel strip masses, a compact workspace and a final warp that rereads only the chosen strip. Compare that complete two-launch cost against a clustered exchange. Check zero mass, interval endpoints, padding, rare branches and grid bounds under correctness inputs. Passing a statistical check alone cannot establish seed parity.
- **Build and submission cost.** When time is short, submit a simple correct root early. Keep its file immutable while waiting and work on distinct variants offline. If a runner reports no result yet, check for a pending invocation before adding load to the same queue. Put related specializations in one translation unit, cache builders by configuration and regenerate address-bearing descriptors every invocation. The TileCas guide covers `compile_tilelang_kernel`, `for_entry`, `tensor_map` and `inspect(summary=True, threads=nt)`. Inspect the compiled device argument order when changing layers.
- **Serial state.** Count independent streams and dependent reductions per stream. If time grows with thousands of dependent steps, first derive a block transition. For a linear or affine recurrence try parallel preparation followed by a short ordered scan. Compare applying a low-rank update directly with composing a dense map when its production, storage and reads are affordable. Partition independent output columns across CTAs and state rows across warps. Keep the state resident, exchange only needed fragments, and overlap independent next-step reads. Check inclusive versus exclusive updates, scaling, initial and returned state, causality, precision and error growth on the longest sequence. For a scalar decay, derive the incoming projection, within-block causal product and outgoing update separately. Precompute shared pair products once per distinct group. Consider a full FP32 carry scan between blocks. A small transition alone does not justify forgetting earlier states. See the TileCas scan recipe.
- **Byte matrix inputs.** Hopper FP8 QGMMA consumes K-major operands. If one operand is contiguous across output columns, compare a shared transpose with computing the transposed product and feeding that operand from registers via LDSM.T and PRMT. The TileCas FP8 recipe pairs the register permutation with its matching epilogue. For short K, reuse a register operand across smaller independent output slices to reduce live accumulators. For long K, compare larger output tiles and pipelined stage refill. Preserve scale granularity and precision. Moving scale outside a sum needs a rounding argument even for common factors.
- **Warpgroup scheduling.** When a full warpgroup owns a matrix tile on Hopper, compare FP16/BF16 SS and RS WGMMA with warp MMA. Check `--summary` for ptxas serialization warnings and counts of HGMMA between waits. For C7520 move a uniform branch outside the whole group and specialize its trip count. For C7513 check that every new register operand is ready before the fence and avoid ordinary accumulator accesses between groups. Try one group still in flight and drain before the epilogue. Count both HGMMA and QGMMA waits. A lower register count accompanied by serialization can lose. Compare direct register stores with a warp-private swizzled exchange to wider stores. Watch for a register cliff or a new barrier.
- **Metadata driving wide payloads.** When one flag or index selects a whole row, compute rank and source address once per group. Compare a fused packed prefix and coalesced copy with materializing a routing map. Count repeated metadata bytes across the whole grid. Only use a row prefix when the broadcast and consumption order prove it is equivalent. Handle noncanonical true values and empty selections.
- **Register-limited streams.** Compare the generated launch bounds and ptxas allocation. A minimum of one CTA can increase live registers. With an existing thread bound, try TileCas `with_min_blocks_per_sm(0)` and one feasible higher target before rewriting math. Check spills and load spacing. If testing a TileLang transfer, first launch the unchanged export with the same grid, device ABI and shared bytes to separate launch-path changes from PTX edits.
- **Streaming reductions.** Compare a full warp with aligned subgroups doing more independent strips per lane. Keep the total row coverage fixed and check occupancy, issue order and spills. For mixed precisions, match logical elements across narrow and wide packs. Look separately at reused coefficients, streamed state, and a small projected output. Try independent L1 and L2 policies per operand, then retain just a few strips if the full priority footprint competes with other work.
- **Numerical cost.** Check reference output dtype and implicit promotion before optimizing arithmetic. A fast intrinsic needs a domain and error argument. For a short packed map try `T.packed_op` with explicit rounding and broadcast constants. Check the low-precision domain for overflow of intermediates before saturation, subnormals, signed zero, rounding transitions and special values. Once throughput stops responding to arithmetic changes, favor the more accurate expression at comparable speed. For periodic functions, measure explicit range reduction with a split constant and fused subtraction if large arguments are possible. Preserve sign, special values and required rounding. A passing sample alone does not establish accuracy across a wider domain.
- **Wall time.** Use wrapper turnaround to budget remaining trials. Keep a submitted file immutable. Where allowed, inspect static code while queued. Compare the same physical entry and flags. Record full timing vectors, including spikes, and interleave repeats. Repair an invalid assumption early and use the remaining time for an algorithm or ownership change before pursuing tiny instruction differences.

## When the standalone workflow applies

- "optimize this kernel" / "speed up this CUDA / Triton / TileLang kernel"
- "run AKO / AKO4ALL on ..."
- "benchmark this kernel against PyTorch"
- "iterate on this kernel until it's faster"
- mentions of `ncu`, kernel profiling, GPU speedup target

Does NOT apply when:
- User wants to *write* a new kernel from scratch with no optimization target — just write code, no loop.
- User wants Codex / GPT to review or implement — use `codex:rescue` instead.
- User wants generic performance advice for code that isn't a GPU kernel.

## First action

Before doing anything else, establish the **workspace** — the directory the loop runs in. It is typically the user's CWD, or a subdirectory / path they name in the prompt.

### Inventory the workspace + prompt

Browse the workspace (don't run a fixed checklist — look around) and read the user's prompt to identify what the loop needs:

- **Kernel** (required) — the code to optimize
- **Reference** (optional) — correctness golden
- **Input data** (optional) — data files the kernel consumes (`.npz`, `.bin`, shape lists, custom formats, etc.)
- **Knowledge** (optional) — reference materials the user wants you to consult: algorithm notes, papers, design docs, prior PRs. Typically under `knowledge/` but anywhere the user points at.
- **Bench mode** — user-provided bench script vs. default `bench/kernelbench/` evaluator
- **Scaffold presence** — whether `bench-wrapper.sh`, `HINTS.md`, `ITERATIONS.md`, `bench/kernelbench/` are already at workspace root

Whether the workspace follows AKO4ALL's `source/` / `knowledge/` / `bench/` naming or some entirely different layout is **not** the signal. What matters is whether you can identify each item above with confidence.

### Ask only when genuinely uncertain

If the user's prompt + filesystem give you confidence about every required item, **don't ask** — skip straight to presenting the plan. Ask only when a piece's role is genuinely ambiguous (a kernel-shaped file with no obvious reference, two files that could both be the kernel, an input data file in an unfamiliar format you need permission to wire up a custom way, etc.). When in doubt, asking is cheaper than guessing wrong.

### Always present the resolved plan before running anything

Whether you asked the user or not, list back what you decided — so the user can correct you even when you didn't think you needed to ask.

Use the format below. Bold field labels + inline-code path values + the leading emoji marker make the plan visually scannable in any terminal theme (don't flatten to a wall of prose):

**📋 Resolved Plan**

- **Workspace** — `<path>`
- **Kernel** — `<path>`
- **Reference** — `<path>` *(or none — will use original kernel)*
- **Input data** — `<path>` *(or inline in ref, or none)*
- **Knowledge** — `<path>` *(or none)*
- **Bench mode** — default (KernelBench) *(or custom: `<path>`)*
- **Scaffold to copy** — `<list of missing files>` *(or none — already present)*

If anything still feels uncertain at this point, **stop and ask**. Otherwise proceed to Workflow.

### Bringing in scaffold

When copying scaffold (`bench-wrapper.sh`, `bench/kernelbench/`, starter `HINTS.md` / `ITERATIONS.md`, `workspace.gitignore` → as `.gitignore` in the workspace) from this skill's own directory into the workspace, **do not overwrite** files that already exist — the user may have edited `HINTS.md`, or `ITERATIONS.md` may carry prior iteration history. Copy only what's missing.

### Persisting user-supplied hints

The user may supply behavior directives in two ways:
- **Inline in the prompt** — e.g., "do not use shared memory" or "prefer Triton".
- **External file reference** — e.g., "follow rules in /tmp/x.md" or "see hints.md".

In **both cases**, merge those directives into `HINTS.md`. It's the persistence
layer — directives that only live in the current session's plan are lost on resume.

### Surfacing HINTS.md changes

Whenever you merge directives into `HINTS.md`, tell the user explicitly what
happened. Example phrasings:

> "I added your 'avoid shared memory' directive from the prompt to HINTS.md."
> "I added the 3 rules from /tmp/user-hints.md to HINTS.md."

Without this acknowledgment the user can't tell from your reply whether you
added, replaced, or silently dropped their directives. Always name the **source**
("from your prompt" / "from /tmp/x.md").

## Workflow

1. **Analyze inputs.** Building on the inventory above, confirm `class Model` and `get_inputs()` can be assembled for default bench mode; if not, **stop and ask the user**. See `bench/kernelbench/GUIDE.md` for the input assembly contract (KernelBench-format input / raw kernel / kernel + separate data file / external path patterns).
2. **Create branch.** `git checkout -b opt/<kernel-name>`. If the workspace isn't a git repo, init one first.
3. **Initialize solution.** Create `solution/` and `scripts/`. Copy the kernel implementation files into `solution/` (only the kernel itself — reference / inputs helper files stay at their resolved locations). **Do not copy or `mkdir` canonical directories** (`source/`, `input/`, etc.) when the user's files already exist elsewhere. Point bench.sh's `--ref` and `--inputs` flags at the resolved paths in place. `solution/` is the only directory the loop owns.
4. **Generate bench.sh.** Build the bench command with adjusted paths, pipe through `2>&1 | tee _bench_output.txt`. Replace `{{BENCH_COMMAND}}` in `bench-wrapper.sh` to produce `scripts/bench.sh`. For default bench mode the command is `python bench/kernelbench/bench.py --ref <ref> --solution solution/<kernel> [--inputs <inputs-file>] --verbose` — include `--inputs` only when inputs are defined outside the ref file. **Do not hardcode `--backend`** in the rendered command; bench.py auto-detects backend from solution source. Add `--backend` only to override the sniff (explicit HIP labelling or mixed-backend solutions). `scripts/bench.sh` is a starting template — when the bench env needs setup (conda activate, sub-env python paths, multi-CUDA toolkit selection), edit it freely; preserve only the trajectory section (LABEL/TIMESTAMP handling and `cp -r solution/* "$TRAJ_DIR/"`).

   **Common env friction:** base shell often has no `python` on PATH when python lives in a sub-env (e.g. `~/anaconda3/envs/py312/bin/python`). Tools that internally subprocess `python` (sol-execbench CLI, torch `cpp_extension.load_inline`) will then fail with `command not found`. Workaround: put `PATH=<env-bin>:$PATH` at the top of `scripts/bench.sh` (or `source <conda>/etc/profile.d/conda.sh && conda activate <env>`). Discover sub-envs via `ls /home/*/anaconda3/envs/*/bin /root/*/envs/*/bin /opt/conda/envs/*/bin 2>/dev/null`.
5. **Verify baseline.** Run `bash scripts/bench.sh`. Expect `CORRECT=True`. If not, diagnose and fix before iterating. Commit: `git add -A && git commit -m "[baseline] Initialize solution and benchmark"`. Then run `ncu` once on the baseline to inform iter-1 direction.

## Iteration protocol

Every modification to `solution/` followed by a bench run = one iteration. Number sequentially (1, 2, 3, …). Each iter is exactly three steps:

1. `bash scripts/bench.sh iter-N` — label is required, must match `iter-N` format.
2. Append a structured entry to `ITERATIONS.md` (template inside that file).
3. `git commit -m "[iter N] <short description of optimization direction>"`.

**Steps 2 and 3 MUST be the next two tool calls after step 1 — no ncu, no probes, no reads, no planning the next iter between them.** A failed or partial bench is still an iter; log + commit first, debug after. This is the most-missed step in practice: agents read the bench result and telescope into next-iter analysis (probes, ncu, hypothesis forming) without closing out the current one, leaving commit gaps with `ITERATIONS.md` entries written from memory later.

Backstop: if you catch yourself starting a new iter (Editing `solution/`, or running ncu/probes for the next direction) and `git log -1` doesn't show `[iter N] ...`, stop and finish the prior iter's steps 2 and 3 first. Related experiments that belong together narratively get grouped in `ITERATIONS.md` analysis prose, not in batched git commits.

Profile to identify bottlenecks — see "ncu profiling" below for the ncu workflow and analytical fallback. Do not optimize blindly.

## Keeping the iteration loop fast

A bench run must be cheap enough to iterate against (seconds to low minutes). When it isn't, the cause is almost always an **expensive reference** — it's re-run for every correctness trial *and* re-timed for the speedup denominator, yet it's **invariant across solution edits**, so most of that cost is wasted. This is an eval-*time* problem, not a metric problem: never change *what* you compare against to make the bench cheaper.

Separate the per-iteration **signal** from the final **verdict**:

- **Signal** (every iter): rank candidates by the **solution's own `RUNTIME`** (lower is better) — the reference contributes nothing to comparing two solutions.
- **Verdict** (before committing a winner / a `final`): a full run — full trial counts, reference measured, real `SPEEDUP`, reward-hack check.

**Whose eval is it determines what you may touch:**

- **Default bench** (`bench/kernelbench/bench.py` — the skill owns it): pull levers freely, cheapest-and-safest first — `--no-ref` (skip reference timing; `REF_RUNTIME`/`SPEEDUP` → -1, `COMPILED`/`CORRECT`/`RUNTIME` unaffected) → trim `--num-perf-trials` (e.g. 50→20; latency noise only) → trim `--num-correct-trials` (higher risk: weakens the fresh-input anti-cheat and still runs the ref once per trial, so keep ≥1 in the loop, full at the gate). Keep the input regime **fixed across the whole run**: `--fresh-inputs` (the default) and `--no-fresh-inputs` measure different quantities, so switching mid-run makes iterations incomparable — and the final verdict must use the same regime the loop ranked under.
- **User-provided eval** (custom `{{BENCH_COMMAND}}`): the trial counts, correctness rounds, and reference handling are the **user's contract** — do **not** inject `--no-ref` or cut counts on a script you didn't author (it may have no such flag, break the interface, or silently invalidate the measurement / a leaderboard's required N). Use only the fast-iteration switches the user exposed (flags / env vars documented in the prompt or `HINTS.md`). If iteration is too slow and none exist, **raise it with the user** — don't fabricate one.

Caching the reference's *runtime* across iterations is sound only on a clock-locked GPU; on unlocked clocks (ref and solution timed in different clock states) prefer ranking by the solution's own latency.

## Stall handling

When 3 consecutive iterations show no improvement (≥3% over current best), pause the loop and re-assess before iter N+1. Re-assessment combines:

- **Re-profile** with `ncu` if available, or re-read runtime stats from `ITERATIONS.md` (median vs min/mean, distribution shape) if not.
- **WebSearch** for op-specific best-known techniques / numbers on the same hardware class.
- **Review `ITERATIONS.md`** for patterns (which axes have been tried, which haven't, where prior wins came from).

Default outcome: pick a new direction and continue. Only escalate to stop (see next section) if re-assessment produces concrete evidence the current state is at a physical floor.

## When to stop

Legitimate triggers:

1. User-specified iteration cap reached (in prompt or `HINTS.md`).
2. Stall re-assessment produced hard evidence of a floor — e.g., min runtime at cuda-event timer resolution, kernel arithmetic at HBM bandwidth limit, launch overhead dominating compute. Cite the evidence in `ITERATIONS.md`.
3. All viable directions exhausted: document at least 3 distinct directions tried (with their iteration numbers) in `ITERATIONS.md` before invoking this trigger, to prevent premature stops.

Do not stop silently because tooling is unavailable — that's a re-assessment input, not a stop reason.

### HEAD handling on stop

After deciding to stop, leave HEAD at the best-performing iter — not necessarily the latest. Procedure:

1. Identify the best iter by reading `ITERATIONS.md` Summary, the bench output for each iter under `trajectory/`, and your own reasoning notes. Useful signals from KernelBench output: median speedup, runtime std (consistency), min runtime (tail), `CORRECT` flag. Other bench harnesses expose different shapes — use what's available. Justify your pick in the commit message (e.g., "iter 4: best mean AND lowest min, while iter 6 ties on mean but has higher std").

2. If best iter ≠ latest iter:
   - `git checkout <best-iter-sha> -- solution/` — verbatim copy, do NOT hand-reconstruct from memory or earlier notes.
   - `bash scripts/bench.sh final` to sanity-verify on a fresh run.
   - `git commit -m "[final] Restore iter-K (X.XXx) — <one-sentence why>"`.

The `git checkout` step is mandatory. Manual reconstruction risks introducing silent drift from the actually-benched code.

## ncu profiling — best effort, not a gate

Probe `ncu` once after baseline. If it fails (driver mismatch, missing toolkit, user opt-out via free-text `HINTS.md` directive), proceed analytically for the rest of the loop without re-probing within this session. Don't gate iteration progress on ncu availability; analytical reasoning + runtime stats from the bench harness are a valid substitute for the optimizer's direction picking.

## Gotchas

- **Pursue genuine latency reduction, not reward hacking.** No CUDA stream injection to evade timing, no monkey-patching the benchmark, no returning uninitialized results. The built-in evaluator flags >10× speedups for a reason — investigate before celebrating. It also re-randomizes the timed inputs in place after timing (mutation sentinel): a solution that keys on input identity and replays a stored output fails outright.
- **The solution file must not contain `get_inputs` / `get_init_inputs`.** The bench script strips the solution's module-level tail before eval as an anti-cheat boundary. Inputs come from the reference or `--inputs` file, never the solution.
- **`get_inputs()` must produce fresh data each call.** Bench calls it many times — every correctness trial, and (under the default fresh regime) before every timed trial. Module-level cached tensors make correctness checks trivially pass and let timing measure cache-warm performance. Use `torch.randn` or reload from disk on every call.
- **Don't be lazy.** Stay-in-PyTorch, only-tune-configurations, skip-profiling — these are the default low-effort failure modes for agents. The point of the loop is to *rewrite* the implementation — switch languages (Triton → CUDA, etc.) when it helps.

## Reference files

- `bench/kernelbench/GUIDE.md` — full input assembly patterns, CLI flags, timing methods, tolerances. Read this before writing the bench command if anything about input shape, precision, or backend is non-obvious.
- `HINTS.md` (workspace) — user-editable behavior directives. Read at session start; respect any constraint named there.
- `ITERATIONS.md` (workspace) — your own iteration log. Write to it every iteration.
