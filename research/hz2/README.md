# HZ2 validation log · 2026-12-12

Base `ad2fde5`, preceded by the [context study](../context-coding/README.md).
HZ2 is the default for `--hz` in the CUDA megakernel since the merge on
2026-12-15; `AMAF_HZ2=0` selects HZ v1. The 55 °C release gate was waived:
traces are bit-identical on every path and the warmer runs below show no
slowdown. Gemma 4 E2B (`mega_hz2_sw`, 2959.3 → 2924.7 MiB) was also
bit-identical. Qwen4 MoE, Vulkan, Metal and 8-bit weights keep HZ v1.

## RTX 3050 Laptop GPU follow-up

Driver 620.85.02, CUDA 13.5, sm_86, one 4 GiB GPU. The 55 °C preflight
timed out after five minutes. These runs used `--start 65`, a 78 °C ceiling
and a maximum 2 °C start gap. Clocks varied. Each full Qwen comparison used
12 alternating pairs per run with 400 decode steps each. Traces were separate.
Short and long prompts matched across HZ1 and HZ2 for all 17 token IDs and
every f32 logit at each step. Compare like configurations only. Switching
KVZ or split-K changes reduction order and can change tokens in both versions.

The original HZ2 load penalty was 17.65% and 16.56% on the two Qwens.
The encoder now builds parallel histograms, copies raw bytes in chunks,
packs four codes per write and tests rotations using contiguous lengths.
The table shows paired changes after these edits. Positive throughput
and negative load changes are improvements. VRAM is process memory after
decode. Weight buffers alone shrink even when allocator usage stays flat.

| Model and path | Load | Prefill | Decode | VRAM MiB | Resident blocks/SM |
|---|---:|---:|---:|---:|---:|
| Qwen3 default, 2 runs | −9.33% | −0.15% | +1.28% | 1462 → 1430 | 2 |
| Qwen3 compact | −8.38% | +4.14% | +2.61% | 1462 → 1430 | 2 |
| Qwen3 split | −10.34% | +2.08% | +4.29% | 1462 → 1462 | 2 |
| Qwen3 KVZ | −7.97% | +1.38% | +1.37% | 1366 → 1366 | 2 |
| Qwen3.5 default | −7.95% | +2.05% | +0.95% | 1334 → 1334 | 2 |
| Qwen3.5 compact | −9.96% | +0.44% | +3.13% | 1334 → 1334 | 2 |
| Qwen3.5 split | −8.64% | +4.06% | +4.44% | 1366 → 1334 | 2 |
| Qwen3.5 KVZ | −10.28% | +3.16% | +2.27% | 1334 → 1334 | 2 |
| LFM3 sandwich, 4 pairs | −9.39% | −0.12% | +1.02% | 2678 → 2678 | 2 |

Qwen3 default prefill changed by −2.72% then +2.42%. The pooled 95%
paired bootstrap interval was −3.16% to +2.93%. For Qwen3.5 it was
−2.79% to +6.57%. Neither rules out a slowdown. Mean default decode
rose from 127.63 to 129.27 and 111.12 to 112.17 tok/s respectively.

Occupancy comes from the CUDA launch API. The Qwen defaults used 22,784
dynamic bytes plus 1,296 static bytes for HZ2. LFM3 used 30,720 + 1,328.
Split comparisons forced 512 logical warps. The absolute split decode
rates were below default on both models. Timings across separate runs
do not establish an advantage for compact anchors over ordinary HZ2.

Model SHA-256 prefixes in table order are `f47f71177f32bcd1`,
`04b1c301231dd422` and `cde91100ff1506f4`. The LFM3 run used
`--weights out/lfm3/model.amaf --require-sandwich`. Two-layer Qwen3
fixtures with resized MLPs exercised native K=3064, packed K=16384 and
native packed K=12312. Across 12 valid pairs each, decode changed by
+0.71%, +1.45% and +1.18%. Prefill changed by +0.02%, −0.33% and
+0.30%. Two runs failed the start-gap check and were discarded.
The native packed repeat used `--start 63`. An additional native
hidden size of 1016 exercised unaligned compact embedding lookup.
These resized models measure kernel behavior only. Memcheck
found two lookups of absent DeltaNet functions in sandwich builds.
Skipping those lookups cleared both errors. The five small fixtures
including aligned and native sandwich passed memcheck with KVZ,
compact anchors and 512 logical warps.

## Per-pair heights · 2026-12-15 (`0a4e2a8`)

Each stream pair now owns a 32-column region of its own height. The
second metadata word is `h0 | rot0<<16 | (h1-h0)<<22 | rot1<<27` with a
signed 5-bit gap; the encoder pads the shorter pair to keep the gap in
−16..15. Rows advance by 32 words instead of 64. The CPU audit after
the change matches its earlier estimate:

| Model | Matrices | v2 MiB | Padding MiB | Sorted pairing MiB | Stride MiB |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 113 | 785.800 | 10.03 | 2.98 | 0.68 |
| Qwen3.5-0.8B | 97 | 988.576 | 10.35 | 3.46 | 0.57 |

The last two columns are remaining potential. Sorted pairing (net of
20 B per pair for the permutation) needs a side table and a dependent
load per slice, and the metadata has no free bits for a stride either.
Both stay unimplemented.

Traces were bit-identical between HZ1 and HZ2 over 17 tokens on short
and long prompts for every path below. GEMV weights:

| Model | Kernel | HZ1 MiB | HZ2 MiB |
|---|---|---:|---:|
| Qwen3-0.6B | `mega_hz2` | 802.5 | 785.8 |
| Qwen3.5-0.8B | `mega_hz2` | 1006.4 | 988.6 |
| Qwen2.5-0.5B, hidden 896, native K | `mega_hz2_anyk` | 663.0 | 648.9 |
| LFM3 1.7B | `mega_hz2_sw` | 2273.3 | 2250.0 |
| Qwen2.5-7B, first 2 layers, K=18944 | `mega_hz2_pk` | 2068.6 | 2050.4 |

Qwen2.5-0.5B is the real unaligned model and the truncated Qwen2.5-7B
the real packed large-K model. The 7B load fell from 8.31 to 6.98 s.
Compute-sanitizer memcheck found 0 errors on anyk (plain, compact
anchors, KVZ), Qwen3 compact+KVZ, Qwen3 split-K, LFM3 sandwich and 7B
packed (plain, KVZ+compact). hg2 with `HG2_CHECK` stayed bit-exact.

ANYK no longer spills in `mega_hz2_anyk` (0 bytes, was 48/100 B stores
and loads). `hz2_anyk_pk` still spills 48/100, `hz2_anyk_sw` 8/8; v1
spills the same or more. SASS puts the spill slots at op dispatch and
entry points, outside the `gemv_hz` decode loop. KVZ builds spill about
420/370 B in both versions as before.

The release gate at 55 °C passed only the first series. Qwen3 default:
load −8.68% (−12.88..−5.14), prefill +1.31% (−3.86..+6.50), decode
+0.91% (+0.45..+1.76), VRAM 1462 → 1430 MiB. The idle GPU then stayed
near 58 °C and every later series hit the five-minute cooling timeout.
The gate must be repeated in a cooler room.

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
  It remains opt-in.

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

The audit also evaluates three alternatives independently. A sign and
four bits for the difference between pair heights capture the entire
1.313 / 1.686 MiB separate-height saving in these models. A choice of
four odd strides per rotation (1, 31, 9, 23) with a shared height saves
0.771 / 0.594 MiB. Sorted pairing with a shared height saves 3.168 /
3.303 MiB after charging 40 bytes per improved slice for two packed
permutations, before index overhead. None of these changes GPU addressing.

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

## Timed hg2 experiments

Checks against plain BF16 passed for both PTX builds and all six variants.
The table sums timings over ten aligned matrices in engine concatenation
order. Both models contributed layer 0 MLP and attention projections.
Qwen3.5 also contributed full attention from layer 3. Each launch used
three blocks per SM. Sizes are percentages of raw BF16.

| Alphabet | Limit | Size | Base µs | Rotate µs |
|---|---:|---:|---:|---:|
| Hi | 8 | 68.953% | 448.1 | 444.6 |
| Hi | 9 | 68.778% | 454.7 | 453.3 |
| Hi | 10 | 68.741% | 461.0 | 458.2 |
| Exp8 | 8 | 68.333% | 492.5 | 488.6 |
| Exp8 | 9 | 68.210% | 504.6 | 489.8 |
| Exp8 | 10 | 68.177% | 508.2 | 498.0 |

Hi L8 was fastest in both runs. Exp8 L10 saved another 0.776 percentage
points of raw size and took 12% longer in the rotate run. The two PTX
builds ran separately, so small differences between columns may reflect
clock drift. Keep Hi L8 for inference.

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

## GPU release gate (pending at 55 °C)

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
