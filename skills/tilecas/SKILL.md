---
name: tilecas
description: Optimize kernels across TileLang, CUDA, PTX and Hopper SASS using measured, fully correct candidates and reversible changes.
---

# TileCas

Deliver the fastest validated source under the supplied contract. One agent owns implementation, diagnosis and selection. Start from the supplied task and permitted materials. Do not delegate or import other runs.

## Choose the interface first

Read the task, reference, hints, shapes, strides, dtypes, rounding, tolerance, allowed libraries and timing rules. Keep every input, correctness check, candidate restriction, lock and timing method intact. Use the assigned device information and permitted diagnostics. A nominal GPU specification can overstate usable resources.

**Supplied runner or single file.** Follow its exact path, API, wrapper, recording and finalization rules throughout. A `run(*args)` file must contain its implementation, compile from source and use the current stream. Do not introduce a scaffold, additional runtime files, separate launches outside the evaluator or a new protocol. If only wrapper GPU access is allowed, use emitted code and offline assembly for diagnosis. Never run a separate GPU query, profiler or warmup. Use the search guidance below and skip standalone commands.

**Standalone TileCas workspace.** Use the setup and transfer steps at the end. Follow the AKO iteration loop and `ITERATIONS.md`. Use Git and the existing trajectory for history.

## Pick ownership before tuning instructions

Estimate useful work and unavoidable bytes for each regime. Count independent output tiles and CTAs, remaining serial dependencies, launches, temporaries and redundant passes. Choose High (TileLang) or Low (CUDA, PTX, SASS) by the control needed. Direct CUDA is a valid first candidate for lane ownership, barriers, vector packing or instruction control. A native root needs no invented High parent.

- **Contiguous maps and epilogues.** Put adjacent lanes on adjacent aligned 16-byte packs. Verify vector loads *and* stores in the binary. Packed arithmetic alone can leave scalar memory traffic. Compare one pack to two independent strips per thread spaced by the CTA width. Issue independent reads before dependent work and stores. Load a broadcast operand once across several outputs if the grid remains large enough. Keep a valid scalar or narrower path for tails, unaligned views and supported strides. For tiny inputs try smaller packs to expose more warps.
- **Row reductions.** Keep intermediates in registers when possible. Form independent FP32 partials and combine with a balanced tree. Compare full-warp XOR with the shorter dependency chain below. For a multi-warp row, one lane per warp can publish to shared memory, then one CTA barrier lets each warp reduce the same partials and directly finish its own outputs. Handle non-power-of-two counts with zero padding for sums and respect the width limit. Check register pressure, extra shuffles, repeated final work and the need for another barrier before reusing shared memory. Try moving a later independent read ahead of the reduction and check that the compiler kept it there.
- **Thin outputs and long reductions.** If output tiling underfills the device, compare vector dots sharing a loaded operand across several outputs against splitting K across warps with a local FP32 combine. Account for the extra traffic and launch of global split-K. For a mostly empty MMA tile, a legal alternative is to partition both row and column groups into S equal groups. Replicate the useful rows and columns at different K offsets in their respective groups. Keep the S matching diagonal output subtiles, discard cross-products, and sum the disjoint partials. Check fragment mapping, exact K coverage, alignment, tail padding, and whether the reduced serial depth pays for the wasted work. Compare conventional MMA when output dimensions fill the tile.
- **Precision and fusion.** Preserve required rounding boundaries, residual values, masks, NaNs, extremes and output ownership. Accumulate in the required precision. Reassociation, approximate transcendentals, fast math and narrow intermediate storage each need explicit semantic justification and full validation. Fuse where a producer can feed the next operation locally. Compare a split when fusion adds redundant work, barriers, spills or cuts grid parallelism.

### Ordered state updates and scans

A warp reduction per time step can leave most of the GPU idle. Establish the equations and precision with a simple complete implementation, then reduce the number of serial steps. For affine state updates, independent blocks can prepare maps `S_next = A S + B` and `Y = C S + D`. Compose successive transitions as `(A2 A1, A2 B1 + B2)` in that order. Evaluate a short scan with the state resident in registers. Include map creation and traffic in the comparison.

For a block of rank updates `S_next = S + kᵀ x`, `x = b (v - k S)`, let S be the **incoming** block state. Stack rows and solve `(I + diag(b) strict_lower(K Kᵀ)) X = diag(b) (V - K S)`. With post-update queries the outputs are `Q S + tril(Q Kᵀ) X`, and the outgoing state is `S + Kᵀ X`. Pre-update queries use a strict mask. Derive scaling, gates and boundaries from the actual operator. When feature width exceeds block length try applying the factors directly. When dense maps are economical, precompute both maps across blocks. Skip fully masked products only if permitted by special-value semantics. Mask partial tiles explicitly. Exploit a known zero initial state or an unused final state only when justified.

- Try CTAs over independent value columns and warps over state rows. Exchange packed fragments using ping-pong shared slots with a barrier before consumption and a safe reuse schedule. Compare pretransposition once per producer against repeated per-consumer transposes. Check both MOVM and added register moves.
- For short scans compare full unrolling. For longer scans compare a register ring with staged shared copies. Prime only valid slots, consume before overwrite, issue a future independent load each step, and drain a guarded tail. Verify actual load distribution between barriers. Compile-time unrolling alone can leave all refills together. Check register pressure and spills.
- On SM80+ CUDA can include `<tl_templates/cuda/warp_fragment.h>`. In converged full warps `tl::mma_bf16(uint4_a, uint2_b, float4_acc)` returns FP32 m16n8k16 row/column accumulators. `tl::transpose_b16(word)` transposes one distributed 8×8 pair tile. A uint4 overload transposes a 16×16 tile in top-left, bottom-left, top-right, bottom-right order. Lane l owns row l/4 and columns 2(l%4) and 2(l%4)+1 within each 8×8 tile. `tl::pack_bf16x2(lo, hi)` rounds two floats to BF16 and `tl::unpack_bf16x2(word)` returns float2. Validate precision throughout the recurrence. BF16 fragments and FP32 state still change intermediate rounding.

## Hopper controls available in this workspace

### Scalar decay with a low-rank update

For `S_i = a_i S_prev + b_iᵀ u_i` and `y_i = c_i S_i`, let S be the incoming block state. Let h[i] be the prefix product of scalar a through i. Let G[i,j] be the product **after** j through i, with unit diagonal and zeros above it. Stack b, c and u as rows of B, C and U. Include any input scale in U exactly once.

- Prepare the block update `Bᵀ diag(G[last,:]) U` and multiplier `h[last]`. Scan these affine pairs in order for the exclusive incoming states. A final inclusive state is required when returned. With a long serial scan, load several independent updates before consuming them. For in-place scans give each state element one writer and read before overwrite.
- Each output block can form `diag(h) C S + (G ⊙ (C Bᵀ)) U`. If many streams share B and C, prepare the causal pair products once, in the consuming MMA layout. Apply stream-specific decay later. Overlap the shared/shared projection with register preparation of the weighted causal tile for a register/shared product. Compare with recomputing the pair product when traffic dominates.
- For positive factors use log-prefix differences for valid pairs only. Direct products handle zeros. Mask future positions before exponentiating large positive differences. Handle resets, uneven last tiles and the incoming state. Prune only under a proof for the actual arithmetic. For example a finite FP16 input times an absolute factor at most 2⁻⁴¹ rounds to zero **if separately rounded to FP16** under round-to-nearest. This says nothing about an FP32 carry added before rounding, or a large sum of unrounded terms. Check signed zero requirements too.

### TileLang

Use ordinary `T.copy` and `T.reduce_sum` for tile mappings. For explicit per-thread packs with `import tilelang.language as T`, the CUDA dialect also provides

```python
v = T.alloc_local((8,), "float16")
T.copy128(X[i], v[0], eviction_policy="evict_last")
# Compute on the local pack, e.g. with T.vectorized(8).
T.copy128(v[0], Y[i], eviction_policy="evict_first")
```

Each call moves exactly 16 contiguous bytes between global and local buffers with matching scalar dtype. Guarantee a 16-byte aligned global address and valid storage at both ends, including the final pack. Predicate or handle tails separately. The default `evict_normal` uses plain coherent accesses. The other policies also request L1 no-allocation on SM80+. No automatic mapping or barrier is added.

`T.warp_sum4(value, width=32)` returns the FP32 sum to each lane of an aligned subgroup. Width must be a static power of two up to 32. **Every lane in the full warp must participate**, even with a smaller width. Compute the result before a lane-selective write. Three independent shuffles replace two dependent XOR stages. Measure both forms because instruction count rises. CUDA C++ can include `<tl_templates/cuda/warp_io.h>` for `tl::warp_sum4<Width>(x)`, `tl::load128<2>(ptr)` and `tl::store128<1>(ptr, uint4_value)`. The policy IDs are 0 normal, 1 evict first and 2 evict last.

**Mixed packs.** `T.copy64` requires eight valid bytes at both ends and eight-byte global alignment. Both widths allow a load-only override `l1_policy="evict_normal"` to keep L1 allocation with L2 priority, or `"evict_last"`, `"evict_first"`, `"no_allocate"`. Use `read_only=True` only when the memory is immutable across the kernel, including aliases. In CUDA `tl::load64<2, 0, true>(p)` and `tl::load128<2, 0, true>(p)` request L2 last, default L1, and noncoherent reads. L1 ID 3 requests no allocation. The plain forms are coherent. Load placement can change after ptxas.

**Stable byte masks.** For compacted rows or conditional routing, share a prefix across a CTA when every index lies in the same aligned group of 32 mask bytes. Use a static, contiguous 1D global uint8 or int8 mask with a 16-byte aligned start and positive int32 length. Every lane of every complete warp must call at a valid index before divergence. Bind the result once. In CUDA include `<tl_templates/cuda/mask_prefix.h>` and use `tl::mask_prefix<Threads, Count>(mask, i)` with the actual CTA thread count. In TileLang, with valid aligned addresses for both sources

```python
code = T.mask_prefix(mask, i, single_use=True)
rank = T.cast(code >> 1, "int32")
T.copy_select((code & 1) != 0, A[rank, col], B[i, col], v[0], bits=128)
```

Rank counts all preceding nonzero bytes. The low bit gives the current flag. Use single-use mode only once per CTA to omit the final reuse barrier. `T.copy_select` loads one 64- or 128-bit pack from two matching global sources into local storage with the same options as packed loads. If either address can be invalid, branch and form only the valid one. Compare grouping several adjacent rows per CTA with a separate prefix pass when metadata grows.

### Register arithmetic and row ownership

- `T.local_absmax(v, chains=1)` returns an FP32 maximum magnitude over an even, compact 1D local FP16 or BF16 vector **without NaNs**. Chains are a power of two up to half the length. The implementation reduces packed values before clearing both signs. `T.block_absmax_f32(x)` reduces one FP32 scalar per thread with integer REDUX and propagates NaNs. On SM80+ use complete warps, call uniformly and bind the result before branching. Set `single_use=True` only for one block reduction per CTA.
- `T.split_bf16(x, hi, lo)` on SM80+ takes disjoint compact 1D locals of equal even length. It rounds FP32 x to BF16 hi, subtracts the expanded hi in FP32 and rounds the residual to BF16 lo. Use finite inputs with finite rounded highs. This is lossy. Compare FP32 error and packing cost. CUDA can use `tl::split_bf16<Count>(x,hi,lo)` from `<tl_templates/cuda/packed_math.h>`.
- `T.packed_op("fma", y, x, a, b)` computes one rounded fused operation per element. Supply an even, static 1D local FP16 or BF16 destination and equal local vectors or FP32 scalar broadcasts rounded to the lane type. In-place updates are supported. Binary `"mul"` and `"add"` round separately. `"min"` and `"max"` prefer numbers over NaNs. Unary `"tanh_approx"` is FP16 only. Use only when approximation is allowed and justified. Check numerical tails independently of transfer width.
- `T.packed_axpy(x, alpha, y, dst)` takes compact equal-length 1D local FP16 or BF16 vectors of even length, and a scalar FP32 alpha. It rounds alpha to the vector dtype, then multiplies and adds with separate paired RN operations. BF16 needs SM90+. Exact in-place output is allowed. Keep FP32 intermediates instead when that is the specified operation.
- `T.local_dot(x, y, chains=4)` converts matching FP16, BF16 or FP32 local vectors to FP32 before multiplying. It uses independent sums and a balanced merge. Chains default to one and must be a power of two no greater than vector length. Check order and FMA tolerance.
- `T.block_sum_f32(s)` sums an FP32 scalar across all CTA threads, including non-power-of-two counts of complete warps. One partial per warp goes to shared memory. The default includes a reuse barrier. `single_use=True` permits only one invocation per CTA. Bind once before divergence. CUDA can include `<tl_templates/cuda/packed_math.h>` for `tl::block_sum_f32<Threads, SingleUse>(s)`, `tl::local_dot<Count, Chains>(x, y)` and `tl::packed_axpy<Count, BF16>(x, alpha, y, dst)`.
- For two aligned strips of equal size, assign adjacent lanes one vector each. Let each CTA load the same two strips, compute `s = T.local_dot(a,a,chains=2) + T.local_dot(b,b,chains=2)`, then `total = T.block_sum_f32(s, single_use=True)`. Give each CTA a distinct output strip and read only its epilogue parameters. Use disjoint input and output allocations so another CTA cannot overwrite a strip before its peers read it. Compare with a single CTA. Use the same arithmetic order in replicas if required.
- To experiment on ordinary CUDA reductions, pass a separate `compile_flags=["-DTL_CUDA_BROADCAST_SUM"]` to TileLang JIT for shared broadcasts on small aligned multiwarp FP32 scalar sums at unit stride. `-DTL_CUDA_RADIX4_SUM` tries independent exchanges in full-warp FP32 sums. Both target SM90, default off. Compare each against the unchanged schedule.

### Indirect packs and warp collectives

- **Whole rows on SM90+.** For compact signed int32 or int64 IDs of length count, compact table and output matrices with identical static width, use one terminal call in a 1D grid

```python
with T.Kernel(T.ceildiv(count, group), threads=1) as bx:
    T.bulk_gather_rows(ids, table, out, group=group, eviction_policy="evict_last")
```

  Require disjoint storage, valid IDs in `[-rows,rows)`, 16-byte aligned payloads and whole 16-byte rows. Skip empty launches. A short final group copies just its valid rows. Try two or four rows per CTA, limiting bytes per group to 48 KiB minus 128. `vector_ids=True` also requires 16-byte ID alignment and full packs per group. In CUDA include `<tl_templates/cuda/bulk_gather.h>` and call `tl::bulk_gather_rows<RowBytes, Group, Policy, VectorIds>(ids, table, out, rows, count)` once per block, with policy 0/1/2 for normal/first/last. Compare against packed SIMT loads. Use a separate mapping for strided views or fused computation.
- `T.load_indices(ids[start], ix)` fills a whole compact local vector of static length with int32 or uint32 words. Each thread provides its own start. Guarantee the full length and natural alignment of 16 bytes for four or more words, eight bytes for two or three, four for one. A final pair and singleton avoid reading past the list. CUDA can include `<tl_templates/cuda/warp_io.h>` for `tl::load_indices<Count>(base, local)`.
- For a compact global table use `T.load_indexed128(table, ix[i], offset, pack[0], eviction_policy="evict_last")`. Axis zero may be dynamic. All trailing dimensions must be static and flatten to a whole number of packs. Offset counts **elements within the row**. Use 32-bit integer indices and offsets. Supply 16 aligned readable bytes for each valid address and 16 contiguous writable local bytes. Invalid rows and incomplete packs yield zero, so still apply the operator's mask before softmax or other nonlinear work. Only set `read_only=True` for immutable data. CUDA can include `<tl_templates/cuda/indexed_io.h>` and call `tl::load_indexed128<RowElements, ElementBytes, Policy, ReadOnly>(base, rows, index, offset, local)`.
- Use `T.warp_sum4(x, width, stride=s)` for interleaved FP32 partials. Width and stride are powers of two with product at most 32. Groups repeat every width times stride lanes. For example, a dot over adjacent lanes can feed a value accumulation over lanes with matching feature offsets via a strided sum. Count each replicated denominator only once.
- `T.warp_reduce_max(x)` follows ordinary floating maximum semantics. On Hopper, full-warp FP32 extrema use an initial pair reduction and signed integer REDUX. `T.warp_max_f32(x)` explicitly propagates NaN. Set `assume_no_nan=True` only with a proof. `T.warp_prefix_f32(x, width)` gives an inclusive scan in each aligned subgroup. **All 32 lanes must call** these routines, including inactive lanes supplied with identities. Bind the answer before selecting a writer. CUDA equivalents include `tl::warp_sum4<Width, Stride>(x)`, `tl::warp_max_f32<AssumeNoNaN>(x)`, and `tl::warp_prefix_f32<Width>(x)`.
- For finite nonnegative masses with a finite total, `int lane = tl::warp_select_mass(mass, u)` consumes a warp-uniform FP32 fraction and leaves the selected interval's residual in u. Use `tl::warp_select_mass<false>(mass, u)` for an absolute residual. It skips empty bins, returns -1 on zero total and clamps a rounded endpoint into a positive bin. Floating scans round. Match ordering, precision and RNG requirements before adopting this convention. If splitting a distribution, fully initialize any workspace padding that a vector reread can touch.

### One-barrier partial softmax

Use `<tl_templates/cuda/warp_merge.h>`. With finite scaled scores in base two, each producer warp computes a local maximum, shifted mass and unnormalized numerator. Empty warps supply zero mass and numerator. Publish once to shared memory and synchronize the CTA. Each consumer warp places one maximum and mass in each lane, padding unused lanes with zero mass. In a full warp call `auto m = tl::warp_merge_exp2(local_max, local_mass)`. Give each lane a different column. `m.weighted<Parts, Stride>(column)` sums shifted numerators across up to 32 parts in a flat buffer with row stride in floats. Divide by `m.mass` when positive and use `m.lse2()` for base-2 LSE. For all-empty rows this returns negative infinity. Match the required empty value and LSE convention.

For paired FP32 reductions use `T.warp_fold_pair(a,b,width=2,stride=16)` or `tl::warp_fold_pair<2,16>(a,b)`. All lanes execute. This example combines lane i with i+16. The lower half gets the sum of a, the upper half the sum of b. The defaults reduce across the whole warp. Width and stride are powers of two with product at most 32. Match the consumer's column mapping to those two output owners. If each half already has its own row in a and the other row in b, pass `owned_first=True` or use `tl::warp_fold_pair<Width,Stride,true>(a,b)`. This removes the lane selections. Compare with independent trees when the two streams can overlap.

### Hopper warpgroup fragments

For BF16 inputs and FP32 accumulators on sm_90a include `<tl_templates/cuda/warpgroup_fragment.h>` with the TileLang and CUTLASS include paths. The wrappers reuse TileLang's CuTe instruction selection. Use converged groups of 128 threads. A `float4 acc[N/8]` per thread represents an m64nNk16 operation with a supported N. In each warp the four components cover two adjacent columns in row lane/4 and the same columns eight rows later. Each next fragment adds eight columns.

For a single 128-byte swizzle per row, supply a 1024-byte aligned shared tile. `tl::wg::sw128(row, pack)` gives a byte offset for a 16-byte pack. `tl::wg::desc128(base, displacement)` takes a **32-bit shared address** at the aligned tile start and a displacement in 16-byte units. With BF16 rows a K16 step along the row adds 2 units, a step of 16 rows adds 128. Stay inside the allocation. For two K-major tiles already visible to the async proxy, a fresh score group can use

```cpp
float4 scores[8] = {};
tl::wg::start_ss_bf16(tl::wg::desc128(a), tl::wg::desc128(b), scores);
#pragma unroll
for (int j = 1; j < 4; ++j)
  tl::wg::ss_bf16(tl::wg::desc128(a, 2*j), tl::wg::desc128(b, 2*j), scores);
tl::wg::commit();
tl::wg::wait(scores);
```

Use `begin(acc)` before adding to existing accumulators. For register A, call `tl::wg::begin(acc, packs)` on an initialized float4 array and a uint4 array. Then `tl::wg::rs_bf16<true>(packs[j], desc_b, acc)` selects MN-major B. False selects K-major. Follow with commit and wait. Keep RS operands and shared inputs alive until completion. The caller supplies copy completion waits, proxy fences, CTA synchronization and safe stage reuse. Check actual HGMMA, STSM, TMA issue order, barriers, registers and local traffic. Compare a separate initial step against extending accumulator lifetimes.

For attention use a stable maximum over **scaled valid** scores, then exponentiate and merge numerator and denominator using the same shift. If using base two, convert scales once and return LSE in the specified units. A negative scale reverses score order. Handle wholly masked prefixes explicitly. Preserve empty output semantics and check the effect of rounding weights before the value product. A finite denominator alone does not prove that unshifted exponentials and the weighted numerator are safe.

The FP16 counterparts are `ss_f16`, `start_ss_f16` and `rs_f16`. With visible shared operands, a zero-initialized `float4 acc[8]` and four ready register packs `uint4 a[4]`, a projection and update can use

```cpp
tl::wg::product_ss<4, false, true>(descA, descB, acc);
tl::wg::accumulate_rs<4, true>(a, descX, acc);
```

These helpers commit and wait. The first template argument counts K16 steps. Next come the shared major flags, one per descriptor (true = MN-major). Append true to select BF16. Default descriptor increments assume one 128-byte swizzle atom per row, 2 units along rows or 128 down rows. For K-major 16-bit input, one 128-byte row contains four K16 steps. If the next atom is stored elsewhere, use the low-level issue calls and recompute its descriptor. Adding 2 again would select the next physical row. Initialize the whole register array passed to `accumulate_rs`, including unused packs on shorter paths. For variable work choose a uniform branch between complete fixed-length products. A predicate inside the issue loop can serialize every MMA. Look for C7520 and `mma_between_waits` in `--summary`.

For a single warp, `<tl_templates/cuda/warp_matrix.h>` exposes `tl::mma_f16(uint4_a, uint2_b, float4_acc)`. With `tl::load_matrix_b16<Transpose>(ptr)` and SM90 `tl::store_matrix_b16<Transpose>(ptr, uint4)`, lane 8j+i supplies a 16-byte aligned shared pointer to row i of tile j. Transpose acts within each of four tiles. Preserve producer waits and barriers on scratch reuse. Compiler memory clobbers alone cannot synchronize lanes.

For both MMA and completed WGMMA, each warp stores its own 16 rows with `tl::store_mma_f32(dst, stride, acc)` in 8-byte pairs. Or pass a fourth pointer to a warp-private 16-byte aligned shared buffer of 128 floats per float4 accumulator for swizzled 16-byte output. The latter requires a power-of-two count of float4s. Stride is in floats, with every row aligned to store width. Scratch reuse across warps requires CTA synchronization.

For a projection that also needs row norms, try one K-major SS product with right-hand rows laid out as input, coefficient highs, coefficient residuals. Read just the Gram diagonal and sum the two projection fragments in FP32. Match the actual row and column ownership of each register. Check extra registers against a separate norm. For each completed TMA stage, `tl::wg::accumulate_ss<Steps,false,false,true>(a,b,acc)` adds BF16 products to initialized FP32 registers, commits and waits. For manual pipelining `issue_ss` with the same arguments only issues the instructions. Call `begin(acc)` before the first issue, commit each group, wait before accessing accumulators and release shared tiles only after their last use completes.

### Hopper FP8 and output layout

Use the same warpgroup header. `tl::wg::ss_fp8(a_desc,b_desc,acc,add)` and `rs_fp8(a_pack,b_desc,acc,add)` issue one m64nNk32 with FP32 accumulation. Both operands are K-major. Template flags select E5M2 independently, default E4M3. The first issue can discard zero-initialized accumulators with `add=false`. For 128-byte K-major rows use `desc128` plus 2 units per K32 step within the atom. Use tensor maps directly on FP8 storage. Loads move opaque bytes. Verify the encoding and apply scales with the specified precision and indexing.

For a row-major right operand, compare two paths. Input tiles here have 128 rows of either 64 or 128 bytes with the matching TMA swizzle. Start each shared tile at a 1024-byte boundary. Supply the 32-bit shared address `base` and assign each warp a distinct 16-byte column `pack`.

- **Shared transpose.** `tl::wg::transpose_fp8_to_shared<RowBytes>(dst,base,pack)` transposes a strip into a separate 128-byte swizzled tile. Wait for all producers and publish to the async proxy before SS. For an ordinary completed 64×64 FP32 fragment, `tl::wg::stage_bf16(dst,acc,s0,s1)` stages a 128-byte swizzled BF16 tile. Supply per-lane scales for the two rows, or the same scale twice.
- **Register transpose.** Compute the transposed product. `tl::wg::load_rs_fp8_transposed<RowBytes>(base + j*32*RowBytes,pack)` produces RS A for step j. Each warp's first eight logical rows now represent even output columns, the other eight odd. Use `tl::wg::stage_rs_fp8_bf16(dst,acc,scale)` for a swizzled BF16 tile of N rows by 64 columns before TMA output. Or `tl::wg::store_rs_fp8_bf16(dst,stride,scratch,acc,scale)` interleaves the planes for aligned global vector stores. Stride counts BF16 elements. The latter needs N divisible by 16, full CTA participation and 16-byte row alignment. Each warpgroup needs distinct N×128 bytes of shared storage. Preserve fences and barriers before shared reuse.
- **Overlap.** For consecutive RS groups with untouched FP32 accumulators, prepare all fresh register packs first. Call `tl::wg::begin_rs(packs)`, issue the K steps, then `tl::wg::commit_keep<1>()`. Overwrite on the first issue of a fresh product. Keep both input stages live until their groups complete. Always finish with `tl::wg::wait(acc)` before ordinary accumulator access. Check for C7513, immediate waits and spills. In each static barrier span, pair `mma_between_waits` with `wg_wait_keep`. Repeated single MMA counts with zero groups kept can expose unintended serialization. A proxy fence and CTA synchronization are still needed when publishing ordinary shared stores for TMA or WGMMA.

### CUDA and PTX in one file

When the bridge is provided, use `from tilecas_cuda import compile_cuda_kernel, compile_ptx_kernel`. Cache builders with `@functools.lru_cache(None)` keyed on immutable configuration. Example for a source string containing a named extern-C kernel

```python
@functools.lru_cache(None)
def build(entry):
    base = compile_cuda_kernel(SOURCE, entry=entry, arch="sm_90a")
    return base
```

Launch via `build(entry).launch((blocks,), (threads,), (x, y, n))` with the exact device ABI. Python int and float map to int32 and float32. Use `tilecas_cuda.i64`, `u64`, `f64` etc. for wider parameters. Supply dynamic shared bytes explicitly. Use distinctive extern-C names to avoid CUDA math overloads. Multiple entries in identical source reuse the compilation. Compile once per configuration and leave output allocation and all actual computation in the measured invocation.

### Cooperative reductions and launch bounds

Use a static Hopper cluster for a bounded reduction domain. With `__cluster_dims__(Ranks,1,1)` and a divisible grid, launch normally. In `<tl_templates/cuda/cooperative_reduce.h>`, `tl::cluster_max_u32<Threads,Ranks>(value)` returns one unsigned maximum per cluster via DSM with entry and lifetime barriers. Prefer a small number of warp partials per cluster. Every thread participates, with complete warps and exactly the declared 1D block.

For grid synchronization use a **cooperative** launch of a non-cluster kernel. Query residency inside the GPU runtime only, on the current device. The driver checks active blocks with actual shared bytes. The bridge rejects oversize grids. Preserve coverage when falling back to a two-pass kernel.

```python
block = (threads,)
if blocks <= k.cooperative_capacity(block, shared_bytes=dynamic):
    k.launch((blocks,), block, args, shared_bytes=dynamic, cooperative=True)
else:
    launch_two_pass()
```

- `tl::grid_max_u32<Threads,Blocks>(value,scratch)` returns the maximum to every thread. Launch exactly that 1D geometry. Supply fresh exclusive global scratch of at least Blocks unsigned words aligned to 16 bytes. The third template flag `true` omits the final grid barrier and forbids rewriting scratch until kernel exit. The default allows reuse. Do not use divergent exits.
- For a map after an absolute maximum, include `<tl_templates/cuda/retained_packs.h>`. Construct `tl::RetainedPacks<Threads,Blocks,R,S,H> tile(x,storage,n)` with immutable aligned uint4 input, n complete packs and 16-byte aligned shared storage of `S*Threads` uint4s (nullptr if S is zero). Use a cooperative grid and scratch as above. Require `0 <= n <= (R+S+H)*Threads*Blocks`. Handle any sub-pack tail in the maximum and map or use a separate implementation. Inputs must exclude NaNs.
- Call `unsigned bits = tile.absmax_bits<true>(scratch)` once for BF16 (`false` for FP16). BF16 magnitude expands as `__uint_as_float(bits << 16)`. Apply the operator's precise scaling rules, then call `tile.visit([=](int i, uint4 v){ /* map and store pack i */ })` once. Write disjoint output. Use no collectives in the visitor. Do not reuse scratch. Each thread retains R packs in registers and S in shared memory. Only H packs are read again in reverse order with L2 priority. Check spills. Optional sixth template argument gives the guaranteed number of full initial strips, each of Threads times Blocks packs. Seventh selects L2 policy for retained loads (0 normal, 1 evict first by default, 2 evict last).
- Offline `--module` shows launch directives. With a declared maximum or required block size, `k.with_min_blocks_per_sm(n)` or `--min-blocks-per-sm n` changes only that entry's PTX occupancy hint. Zero removes the hint while preserving the thread bound. Start from the same parent, compare registers, spills and timing. TileLang offers `T.annotate_min_blocks_per_sm(n)` for positive targets. Static ceilings are estimates. Use actual residency for grid sync.

### Descriptors and module ABI

**Tiled tensor maps.** Use `from tilecas_cuda import tensor_map`. For a rank-three CUDA tensor with unit innermost stride, a single group and a complete 128-byte inner box, the call can look like

```python
desc = tensor_map(x, (tile_rows, 1, tile_cols), swizzle=128, promotion=0)
kernel.launch((blocks,), (threads,), (desc, out))
```

Match a by-value `const __grid_constant__ CUtensorMap` argument and use its address inside CUDA. Box extents are **elements in tensor order**. PTX coordinates run innermost first. The encoder uses the current pointer and actual byte strides. Rebuild each invocation. It caches layout metadata only. Use nonempty compact or padded rows, rank 1–5, a 16-byte aligned base, outer pitches divisible by 16 bytes and box extents 1–256. Inner box bytes must be a multiple of 16 and fit the selected swizzle. Swizzle options are 0/32/64/128 bytes and L2 promotion 0/64/128/256 bytes. Respect the swizzled shared layout and mbarrier byte counts. Handle empty tensors before encoding. Launch on the tensor's current device. The bridge checks PTX argument counts and descriptor slots when available. For dynamic shared memory it queries static bytes on demand and opts in when the combined size exceeds 48 KiB.

**ABI.** Count optional positional inputs even when None, and check each returned dtype independently. Inspect `kernel.signatures` or offline `--module` for every device entry, argument storage size and resources. The launch bridge rejects undersized host storage for recognized PTX slots, but equal sizes do not establish types or pointer validity. Move excess static shared storage into aligned dynamic space before increasing launch bytes.

**Shared modules.** Build related entry points in one CUDA source. For example, compile a producer and use `consumer = producer.for_entry("consumer", shared_bytes=nbytes)`. Cache both handles. They share the edited module and its device globals. A single `cache_hints=dict(by_entry={"producer": dict(width="all", loads="evict_last"), "consumer": dict(stores="evict_first")})` applies both edits before assembly. Use real symbols with eligible sites. Keep each trial's original source. Assembler flag changes reuse nvcc output.

For a small family with one common body, use `compile_cuda_family(body, {"small": {"WARPS": 2}, "large": {"WARPS": 4}}, preamble=headers)` from `tilecas_cuda`. Use `extern "C" __global__ void @entry@(...)` and integer placeholders like `@WARPS@`. Put includes in the preamble. The function returns a dict of handles compiled together in separate namespaces. Keep macros scoped manually. Supply `shared_bytes` as one value or a dict by symbol, and cache policies through `by_entry`. Cache the builder. One failed specialization prevents building the module.

**For streaming vectors try load priority early.** First preserve a plain parent. On bandwidth-heavy Hopper passes, even one-use reads can benefit from `evict_last`. Hold mapping and arithmetic fixed while comparing these alternative returns from the builder

```python
return base.with_l2(loads="evict_last")
# Separate trial
return base.with_l2(loads="evict_last", stores="evict_first", no_allocate=True)
```

For a mixed stream, both compilers accept `cache_hints` and assemble only the edited PTX. Use `base.with_l2(**hints)` for a comparison from a plain parent. Example with two vector inputs, narrow coefficients and scalar output

```python
hints = dict(by_width={
    128: dict(by_param={0: dict(loads="evict_last"), 1: dict(l1_loads="no_allocate")}),
    64: dict(l1_loads="evict_last"),
    32: dict(stores="evict_first"),
})
return compile_cuda_kernel(SOURCE, entry=entry, cache_hints=hints)
```

- When a struct scalarizes, `base.pack_sites()` or `--packs` lists consecutive scalar PTX accesses eligible for pairs or quads. Verify the effective start address for **every** participating lane including views and tails. Only for naturally aligned, race-free, ordinary accesses, pass `cache_hints=dict(pack_aligned=[0,1])` with the verified group indices. The example certifies the first two groups. Packing is opt-in. Cache selectors then apply to the packed PTX. Reinspect indices after every source or compiler change.
- `base.bulk_sites()` or `--bulk-sites` lists raw bulk (rank zero) and tiled transfers. `cache_hints=dict(bulk=dict(by_param={1:dict(loads="evict_last")}, stores="evict_first"))` selects reads through ABI slot 1 and all eligible writes. Each direction also accepts an index map. Indices restart per direction and within a slot selection. Use `"default"` to remove an existing hint. Inspect every matched operand. Only ordinary single-line transfers are eligible. Verify UBLKCP or UTMALDG/UTMASTG, operand lifetimes, byte counts, copy completion and storage reuse.
- Async copies are separate. Inspect `base.async_sites(width=128)` or `--async-sites all`. Example for an operand that fits cache is `cache_hints=dict(by_param={1:dict(async_copies="evict_last")})`. Try `async_prefetch=128` independently for a 128-byte line hint. Both accept site maps. Width is transfer bits. Copy mode, source-size or ignore operand, predicate and waits are preserved. Check LDGSTS and measure the entire pipeline. A hint can interfere with other streams.
- Inspect `base.vector_sites(width=128)` first. Width means total bits, including 8, 16, 32, 64 and 128. A v4.u16 and v2.u32 both count as 64. Indices restart per direction and width. `width="all"` combines the eligible widths in PTX order, with its own indices per direction. Use the same width to inspect and edit. `by_param` uses zero-based device ABI slots. Check `params` against actual address arithmetic. Empty means unresolved. Use `operand_index` within a parameter selection, and `index` for all sites in that direction. A sorted tuple such as `(0, 2)` matches exactly a traced pointer choice between those slots. The tracer handles common nvcc arithmetic, selp and simple branch joins. It can miss sites. Recheck after recompiling.
- `loads` and `stores` set L2 first or last. `l1_loads` and `l1_stores` also allow `evict_normal` and `no_allocate`. `prefetch` accepts 64, 128 or 256 bytes for loads. `no_allocate=True` adds L1 bypass to selected L2 sites. With one width, pass options directly and optionally set `width`. Use `by_width` alone to combine widths. Each policy accepts a scalar or a site map such as `loads={0:"evict_last",1:"evict_last"}`. Inside `by_param`, indices and `no_allocate=True` are local to that operand. Try retaining just a few independent strips when a whole stream competes for L2.
- Ordinary load and store hints target single-line global accesses. The editor retains guard and coherence and skips volatile, atomic, already L2-qualified or unfamiliar load and store forms. Async-copy hints preserve existing line-size prefetch modifiers unless explicitly replaced. Missing selections or conflicts raise. Start from the original each time. Hints can be neutral or harmful.
- Offline use `python -m tilecas_cuda kernel.cu --entry my_kernel --cache-dir ./local_cache` with the same options as the measured parent. Use `--summary --threads 128 --shared-bytes 0` with actual launch values for a compact report and optimistic SM90 residency ceilings. Match `--fast-math` and `--ptxas-flag=-O2` only when used by the parent. `--sites all` or a numeric width lists selectable sites. PTX input and `--cache-hints '{"by_param":{"0,2":{"loads":"evict_last"}}}'` work too. `base.inspect()` reports per-entry resources, opcodes, `vector_sites`, `smaller_sites`, `global_accesses` in SASS order and `barrier_spans` with counts between static BAR instructions. Check loads before the first store and branches, shuffles, TMA counts before the first MMA and before its warpgroup wait in each span. Compare stack bytes and LDL/STL even if spill counts are zero. Hopper `wait_pc` is the next visible local encoded wait on that write barrier. Multiple producers can share a barrier. Labels and branches limit attribution. Static counts and distances cannot establish execution frequency or cycles.
- `export_tilelang_kernel(jit_kernel)` from `tilecas_cuda` returns generated CUDA, PTX, cubin path, SASS and resources. It recompiles and selects the first detected entry unless given `entry="symbol"`. Check `cuda_parameters` and `ptx_parameters` because the device order may differ from Python. Verify target, flags, launch grid, dynamic shared memory and parameter order. Preserve a passing source and validate the unchanged transfer before attributing a gain to edits.
- Once the ABI is known, use `from tilecas_cuda import compile_tilelang_kernel` and cache `k = compile_tilelang_kernel(jit_kernel, entry="symbol", shared_bytes=nbytes)` for a direct transfer. Call `k.launch(grid, block, device_args)`. This recompiles the generated CUDA with JIT options and skips disassembly and a second PTX assembly. Optional `cache_hints` and `ptxas_flags` apply during the build. Supply outputs, scratch, descriptors, launch order and any host preprocessing yourself. Stay with the JIT if these are unclear.
- Use `base.sass_instructions()` to inspect the exact entry and `patch_sass_kernel` only for supported, verified Hopper edits when a specific scheduling hypothesis survives higher-level trials. Respect dependencies, scoreboard waits and control fields. Never bypass patch validation. Reassemble or patch from source during the normal build and revalidate correctness.

Compare builds offline with `candidate.compare(parent)` or `python -m tilecas_cuda next.cu --entry hot --compare parent.cu`. Use `--parent-entry` if the name changed. The CLI applies cache hints only to the candidate. Check opcode deltas, registers, spills and changed PCs. Matching instruction words do not cover launch geometry, descriptors, relocations or host work. The summary reports limiting Hopper resources and optimistic budgets for one more CTA where feasible.

## Iterate and choose

1. Get a complete legal pass. Fix the first concrete failure, including compilation, bounds, indexing, scalar ABI, barriers or synchronization. A failed candidate has no valid latency.
2. Keep an exact passing parent and a separate exploration branch. Record what changed, why it could matter, the full case vector and aggregate, and the decision. Change one mechanism at a time for diagnosis. Test coupled changes together when ownership, reuse and scheduling interact.
3. Use measured cost to decide whether to stay, lower or roll back. Trace a costly operation through its producer, buffers, implementation and dependencies. Look for scalarized traffic, spills, extra launches, idle lanes and serial chains. Distinguish static evidence from runtime conclusions. A transfer bound computed from avoidable bytes is conditional on that implementation.
4. If local gains stall, revisit decomposition and shared assumptions. Try a smaller experiment on a credible alternative. Repair a failed idea only with a changed premise. Revisit load width and cache priority after changing reuse. Move back to High for cheaper remapping or continue at Low where instruction control matters.
5. Compare whole candidates with the unchanged evaluator. Interleave the correct parent and contender if differences are close or unchanged cases jump. Retain all repeats. Restore the exact best validated source and complete required final validation before the limit. Explain residual uncertainty and why further experiments lack support. Leave a working fallback if final validation fails.

## Standalone workspace commands

Use these only for a workspace with the corresponding scripts and protocol. Read `HINTS.md` and `reference.py`, create `opt/<name>` and implement `solution/ModelNew.py`. Run `bash scripts/bench.sh iter-N` starting at 1 and number across levels. Record and commit each candidate including failures before the next edit. Never edit source during measurement. When evidence is insufficient and the platform permits it, run `python scripts/diagnose.py` on the unchanged candidate. If diagnostics are unavailable use measured timings and generated code.

For a measured High parent, retain its complete committed source before export to a fresh destination

```bash
python scripts/export.py --source solution/ModelNew.py --reference reference.py \
    --destination lowered --record lowered/export.json
```

Preserve export validation. Replace the complete solution tree with the successful export and commit that representation change separately. Record the actual code parent. Restore the complete High tree on rollback, removing Low-only files. Select across all retained branches. Restore the selected tree verbatim, run `bash scripts/bench.sh final`, record the result and commit the final state.
