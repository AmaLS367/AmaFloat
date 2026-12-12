# HZ2 validation log · 2026-12-12

Experimental branch only. Base `ad2fde5`, preceded by the [context study](../context-coding/README.md).
Keep HZ v1 as the default. GPU validation is open. The host identified a 3050 Laptop GPU
in procfs, but the execution environment had no NVIDIA device nodes and the telemetry
preflight exited with status 9. No new GPU logits, VRAM, latency or throughput samples.

## What changed

* `--hz` with `AMAF_HZ2=1` selects the BF16 FastModel paired-stream layout once at upload.
  Native K uses v1's leading dummy chunks and global lane numbering. Split-K uses v1's
  256-column boundaries, including partial groups. As in v1, native unaligned K and
  split-K are mutually exclusive. The prefill dequantizer already has both traversal
  loops. The descriptor now propagates the split flag. Sandwich, packed SwiGLU and KVZ
  builds use the same layout. Separate Qwen4 expert and 8-bit paths remain unchanged.
* Removed an unused device allocation and seventh descriptor field. The original
  experimental PTX should be rebuilt. Do not override the selected kernel with
  `AMAF_MEGA_PTX` from another layout. No change to on-disk weights.
* Embedding lookup used a worst-case word count to read both directions. For example,
  a single group of K=16384 with one-bit symbols has height 32, yet the lookup stages
  133 words per lane. Four leading guard rows are insufficient. Reads outside the
  region now supply zeros. The L2 hint also stops at the region end.
* The previous v2 encoder repeated a scan for anchors and allocated index vectors to
  test quartet lengths. It now records offsets as it writes and tests contiguous
  quartets directly. Packed metadata rejects excessive height before upload.
* An optional `AMAF_HZ2_ANCHORS=1` stores one u16 minimum per 32 offsets plus
  32 byte deltas. A high header bit indexes a full-width exception. Use original
  offsets if packing would grow or exhaust the index. Bit 21 of packed metadata
  selects this representation. The experiment only affects embedding lookup.
  Leave it off pending latency and GPU bit checks.

## CPU results

The single-shard Qwen audit uses 256 warps, 16 groups per target slice, tied
embeddings and the engine's concatenation order. It independently decodes both
bit directions through the packed uint2 metadata and the reversed u16 LUT, checks
every weight against safetensors, compares the v1/v2 anchors and unpacks every
compact offset. All 113 + 97 matrices matched. See [raw audit](audit.txt).

| Model | Legacy v1 → v2 MiB | Device buffers v1 → v2 MiB | v2 + compact offsets MiB |
|---|---:|---:|---:|
| Qwen3-0.6B | 802.299 → 786.718 | 802.525 → 787.113 | 786.029 |
| Qwen3.5-0.8B | 1006.186 → 989.919 | 1006.380 → 990.262 | 988.487 |

Legacy values reproduce the original accounting. Buffer totals sum lengths for
stream guards, raw bytes, actual metadata, LUT, anchor data and 48-byte descriptor.
Process VRAM also includes allocator overhead, runtime state and other buffers.
The original RTX 3050 decode observations (140.7 → 141.1 and 117.6 → 118.5 tok/s,
respectively) remain unverified here. Neither difference establishes a speedup.

| Model | Padding MiB | Separate pair heights, potential MiB saved | Sorted pairing + separate heights, potential MiB saved | Slice metadata MiB | Wide anchor rows |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 11.3405 | 1.3127 | 4.8215 | 0.2363 | 50 / 37984 |
| Qwen3.5-0.8B | 12.0359 | 1.6858 | 5.7419 | 0.2168 | 28 / 62080 |

Padding counts unused region bits after encoding. For each pair, the first
alternative retains the current rotation and rounds each height separately.
The second pairs the longest forward stream with the shortest backward one and
so on. These are alternative gross savings before addressing and permutation
storage. No CUDA layout change was made for these estimates. Even eliminating
all slice metadata saves less than compressing anchors. Pure byte deltas failed
on spans of 462 and 390 bits, hence the escape path.

## Offline CUDA experiments

CUDA 13.5.79, nvcc -O3, ptxas sm_86. These are compiler resource measurements.
Actual driver JIT output and occupancy can vary. The local LUT control uses
`HZ2_LOCAL_LUT`. Each GEMV template had its own LUT although the grid barrier
separates operations. One block-wide LUT is safe across these operations because
the next load is published by stage_x before use.

| mega_step | Static shared B/block | Registers/thread | Spill stores / loads B |
|---|---:|---:|---:|
| v1 / v1 packed | 3344 | 128 | 0 / 0 |
| v2 local LUT | 6416 | 128 | 0 / 0 |
| v2 shared LUT / packed | 1296 | 128 | 0 / 0 |
| v1 ANYK | 3536 | 128 | 48 / 100 |
| v2 ANYK local LUT | 6608 | 128 | 48 / 100 |
| v2 ANYK shared LUT | 1488 | 128 | 48 / 100 |

ANYK still spills. For large K, the staged MLP input costs 4K bytes or 2K
in the packed build above 12288 for non-sandwich HZ. At 12288, that input
alone with the shared v2 LUT needs 50448 bytes including static storage.
At 16384 with packed input the corresponding sum is 34064. Attention, other
projections and embedding scratch can dominate. For hidden size H the embedding
term is 6H + 128 × (2 × ceil(H/64) + 5) + 512 bytes. The runtime checks the
maximum dynamic requirement plus actual static bytes against the device opt-in
limit and queries occupancy. Set `AMAF_HZ_STATS=1` to record both.

The optional microkernel `H2_ROTATE` looks up four codes from one 32-bit word
and shifts the buffer once. L9/L10 keep the L8 fallback for quartets exceeding
32 bits. A wrapped suffix cannot change a prefix lookup. CPU tests compare
rotated indices to the two-word reader. At MINB=3 all 12 hg2 variants compiled
with 80 registers and zero spill bytes. Shared bytes for Hi L8/9/10 were
512/2048/4096 and for Exp8 1024/4096/8192. Static SASS instruction slots
(including padding, cuobjdump -sass -fun hgemv2) changed from 1096 to 1072
for Hi L9/L10 and 1152 to 1136 for Exp8. The larger tables and exponent
assembly remain. Keep this out of the inference path until timed.

## Reproduce

From the repo root:

```bash
cargo test -p amafloat-core
cargo clippy -p amafloat-core --tests --examples -- -D warnings
cargo run --release -p amafloat-core --example hz2_audit -- models/q*/model*.safetensors
CUDA_COMPUTE_CAP=86 cargo check -p amafloat-engine --all-targets
research/hz2/resources.sh
cargo build --release -p amafloat-engine --bin amafloat-run --bin gemv-bench
for mode in base rotate; do
  HG2_PTX_DIR=target/hz2-resources/$mode HG2_CHECK=1 \
  HG2_VARIANTS=hi_8,hi_9,hi_10,e8_8,e8_9,e8_10 \
  target/release/gemv-bench hg2 path/to/aligned/*.npy
done
```

Use little-endian BF16 bits as 2D C-order uint16 NPY. hg2 is aligned-only.
It checks both outputs against plain BF16, poisons the destination, uses the
minimum supported occupancy across variants and runs two ABBA blocks of
median-of-three timings. Microkernel timings alone cannot qualify a release.

## GPU release gate (pending)

Use a single idle GPU on fixed power, consistent clocks and cooling. Record
model revision and build commit with the run. Use fresh output directories.

```bash
for model in models/qwen3-0.6b models/qwen3.5-0.8B; do
  prefix=bench-results/hz2-$(basename "$model")
  python3 research/hz2/validate.py "$model" "$prefix-default"
  python3 research/hz2/validate.py "$model" "$prefix-compact" --anchors
  AMAF_HZ_WARPS=512 AMAF_HZ_SPLIT=1 python3 research/hz2/validate.py "$model" "$prefix-split" --require-split
  python3 research/hz2/validate.py "$model" "$prefix-kvz" --kvz
done
AMAF_HZ_KPAD=0 python3 research/hz2/validate.py path/to/native-k bench-results/native-k --require-anyk
```

The two Qwens are aligned. Include a genuinely unaligned Llama-like model,
a packed large-K model, sandwich and KVZ configurations, and compute-sanitizer
memcheck on the boundary cases before promotion. Verify kernel selection in
logs. Compare raw token IDs and f32 bits over 17 outputs for short and long
prompts before timing. Trace downloads invalidate decode timings. The timing
phase uses 12 alternating AB/BA pairs, 400 decode steps after prefill, separate
processes, temperature and clock samples, start ≤55 °C, pair start gap ≤2 °C
and ceiling 78 °C. Failed checks abort the series. The script reports mean
paired changes and percentile bootstrap intervals over pairs. Review clocks,
thermal drift, VRAM after decode and load logs. Repeat inconclusive runs.
Require bit equality and evidence against regression before merging.
