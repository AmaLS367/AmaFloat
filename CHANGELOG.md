# 📜 Changelog

All notable changes to AmaFloat. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/) once the first release is tagged.
Benchmark numbers come from the commits that introduced them; current results live in the
[README](README.md#benchmarks) and [docs/](docs/).

## [Unreleased]

### 🚀 Faster prefill on CUDA

- **Less work around the GEMMs** (RTX 30xx and newer): a full chunk's GEMM writes BF16 outputs itself where that gives the same bits
  (each matrix shape is checked when prefill is set up), and K / Q norms and RoPE run without barriers or shared memory. Qwen3-0.6B on
  an RTX 3050 4 GB, 618 / 3090 prompt tokens, GPU clocks up, medians of 3 runs: BF16 5991 → 7281 / 5191 → 6226 tok/s,
  `--hz` 5157 → 5780 / 4648 → 5315. Logits are bit-identical to the previous version at the same chunk length
- **One decode of a matrix serves several chunks:** 2 with `--hz`, one copy 4 with `--offload` (`AMAF_PREFILL_SPAN` tokens). `--hz`,
  same setup: 5867 → 6664 / 5228 → 5768 tok/s on top of the above, for 32 MiB of VRAM. With 24 of Qwen3-0.6B's layers offloaded over
  PCIe, 3090 tokens: 4096 → 4882 tok/s
- **Every weight format prefills in 512-token chunks** (`--hz` and `--offload` had 1024), so BF16, `--hz` and `--offload` give the
  same logits bit for bit without setting `AMAF_PREFILL_T`

### ⚡ Qwen4 experts from the SSD

- **The CPU computes experts too** (`AMAF_Q4_CPU=6` threads, off by default): it decodes the Huffman-coded weights and multiplies in one
  pass, in the GPU's summation order, so the logits stay bit-identical. It takes experts that would wait for a copy to VRAM and those
  that arrive late from the SSD, while the GPU already computes the others. Qwen4-35B-A3B on an RTX 3050 4 GB with an i5-11400H
  (`--hz`, context 1024, 8000 MiB of RAM and 400 MiB of VRAM for experts, 127 tokens): 7.24 / 7.09 tok/s without, 8.38 / 8.41 with
- **Experts are read in pieces:** 8 threads read 256 KiB each instead of 3 reading whole experts (`AMAF_Q4_SSD_THREADS`,
  `AMAF_Q4_SSD_PIECE`), and what a layer needs goes ahead of the rest of a guess. Qwen4-35B-A3B on an RTX 3050 4 GB (`--hz`, context
  1024, 5000 MiB of RAM and 400 MiB of VRAM for experts, `AMAF_Q4_CPU=6`, 127 tokens, means of 4 alternating runs): 7.58 → 7.71 tok/s
  on prose, 7.41 → 7.70 on code; single runs differ by up to 7 %. Same text
- **A better guess while the SSD is late** (with `AMAF_Q4_CPU`, `AMAF_Q4_SSD_PEEK=0` turns it off): when experts of a layer are still on
  their way, the GPU runs the next layer up to its router without them and reads the experts that it finds. Only the reads depend on
  this, so the logits stay bit-identical. Experts that nobody had guessed: 35 → 17 per token on prose, 42 → 18 on code. Qwen4-35B-A3B
  on the setup above, same text, means of alternating runs: 8.63 → 8.88 tok/s on prose (5 runs each), 7.95 → 8.58 on code (3 each)
- Three reader threads instead of four (`AMAF_Q4_SSD_THREADS`): one read fills an NVMe SSD already
- **Guessed experts are read earlier:** reads for the next layer start while the last experts of this one are copied to VRAM, not after
  the layer's answer. Qwen4-35B-A3B on an RTX 3050 4 GB (`--hz`, 127 tokens, two runs each): 7.08 → 7.27 tok/s on prose,
  6.74 → 7.00 on code, same text
- The `ssd` line of `amafloat-run` shows how many experts were read on a guess, and how many of them the next layer used

### 📚 Long Qwen4 prompts

- **Twice as fast with experts from the SSD:** Qwen4-35B-A3B on an RTX 3050 4 GB (`--hz`) reads a 10,480-token prompt in 28.6 s instead of
  56.4 s (186 → 366 tok/s, one run each). Logits are bit-identical to the previous version at the same chunk length
- **Attention past the QSA budget runs for a whole chunk at once** (it went token by token after about 2050 tokens), and 8 heads that
  share K / V read them once: 25.8 → 5.9 s of that prompt
- **The matrices of a layer are decoded once per pass** and not for every chunk: 7.0 → 0.1 s. They, and longer chunks, use VRAM that
  was idle during a prompt
- **32K context on a 4 GB GPU** (`--kv-host` with experts from the SSD): a prompt copies the KV cache of one layer at a time to VRAM
  instead of reading its rows over PCIe for every token, decoding fetches the rows that it attends to once for all heads, and the
  index stays in VRAM. Qwen4-35B-A3B on an RTX 3050 4 GB (`--hz --kvz`, context 32768, 8500 MiB of RAM and 320 MiB of VRAM for
  experts, one run each): 13,207 tokens in 43 s, 31,677 in 112 s, 6.6 tok/s after both. Logits are bit-identical to KV caches in VRAM
  (compared on a synthetic model)
- `scripts/run_qwen4.py` moves a KV cache of more than 192 MiB to RAM before `lm_head`, and no longer overestimates the index fourfold

### 🧟 OpenGL backend for GPUs without Vulkan

- **`--backend opengl`** in `amafloat-run` and `amafloat-serve` (Linux, feature `opengl`): Llama-like models (Llama, SmolLM2, Mistral,
  Qwen2, Qwen3) in BF16 on any GPU with OpenGL 4.3, with batched prefill and conversation snapshots. Nothing extra is needed to
  build it. A GT 730 2 GB (Fermi GF108, nouveau driver) runs SmolLM2-135M at 17.8 tok/s
  ([guide](docs/older-gpus.md#opengl)). Not supported there: `--hz`, `--kvz`, speculative decoding and `--parallel`.

### 🎬 `amafloat-torch` 0.4.1 — MiniMax H3 on a 4 GB laptop

- **Video with sound on an RTX 3050 4 GB with 16 GB of RAM:** MiniMax H3 pruned and its 32B text encoder, 91.7 GB in BF16, make a
  5-second clip (960×544) in about 11 minutes in ComfyUI with a 4-step turbo LoRA, without quantization
  ([guide and ready workflow](https://github.com/AmaLS367/AmaFloat/blob/master/docs/big-models-laptop.md#minimax-h3)).
- **Weights from the SSD (Linux):** a model that fits neither in VRAM nor in the free RAM is read from its `.amaf.safetensors`
  file in every pass, several layers ahead, with the spare RAM as a cache. Automatic with host streaming; `disk_streaming` in
  `amafloat.load` forces it on or off.
- **ComfyUI: compressed text encoders** with the new node *AmaFloat Load Compressed CLIP* (nodes 0.4.1). Tested with the encoder
  of MiniMax H3.
- Files larger than RAM and swap together can be opened: tensors are mapped one by one.

### 📚 Documentation

- The guide to Qwen4 on a laptop is now a part of [Big models on a 4 GB laptop](docs/big-models-laptop.md).

## [0.4.0] - 2027-01-01

- **Pascal (`sm_61`) `--hz` defaults to HZ v1:** below `sm_70` the paired-stream HZ2 layout is slower (GTX 1080 8 GB, LFM3-1.7B: 69.7 vs 61.0 tok/s), so `--hz` now selects HZ v1 there; `AMAF_HZ2=1`/`0` overrides. HZ v1 also shares one 512 B LUT per block instead of one per GEMV specialization (3,888 -> 816 B static shared memory). LFM3 configs with `rope_type: "proportional"` (current `LiquidAI/LFM3-1.7B`) now load directly.
- **Text to speech:** the new `amafloat-tts` and `/v1/audio/speech` in `amafloat-serve` (wav or pcm, streamed or whole) speak with
  Qwen3-TTS in 10 languages. The 0.6B model runs at 2.8 times real time on an RTX 3050 with `--hz`, with 725 MiB of weights in
  VRAM instead of 1056 and the same audio; the first sound comes after 0.26 s. The 1.7B
  VoiceDesign model, which does not fit in 4 GB as BF16, runs there at 1.8 times real time. The Base models copy a voice from
  a short .wav recording (`--ref-audio` and `--ref-text`, in the server `ref_audio` and `ref_text`). On
  CUDA and Vulkan, so the pip packages speak too; on Vulkan the 0.6B model runs at 2.2 times real time on the same card
  ([docs](docs/speech.md)).
- **Qwen4-35B-A3B with experts on the SSD is about 4 % faster** on an RTX 3050 Laptop (6.9 -> 7.1 tok/s): the routing computed
  for the SSD request is reused and copies to VRAM overlap better. Work on the experts is also split more evenly between the
  GPU's threads; that part showed no gain on this laptop, where the SSD is the limit. Expert files written by earlier versions
  still open.
- Sampling with `top_k` is faster. Tokens with exactly equal logits may now be ordered differently, so a sampled
  request can give another text than 0.3.0 with the same seed. The logits are unchanged.
- **Vulkan `--hz`: less work per matrix slice.** The shaders computed slice borders with 64-bit divisions, which GPUs emulate.
  On AMD they made up more than half of the decode kernel's instructions (2953 -> 1310 when compiled for an RX 9070) and
  spilled 41 SGPRs; now none. Together with reading one stream word ahead instead of two, Qwen3.5-0.8B goes from 95.5 to
  99.7 tok/s on an RTX 3050. Not timed on an AMD card yet
  ([#48](https://github.com/AmaLS367/AmaFloat/issues/48)). The output is unchanged.
- **Metal: models with wide MLPs start**, such as Muse Glimmer 1.5 30B (`K` = 19968). Their matrix inputs did not fit in the
  32 KB of threadgroup memory of Apple GPUs, so building the pipelines failed; such inputs are now staged in device memory.
  The same applies to Vulkan GPUs with little shared memory
  ([#51](https://github.com/AmaLS367/AmaFloat/issues/51)).
- **DFlash 2 drafts take less VRAM and run faster:** the drafter reads the target's own embedding and `lm_head` instead of
  copying them (CUDA and Vulkan), and its selector tables stay in host memory. On CUDA, `--hz` now also keeps the drafter's
  large matrices compressed in VRAM. Nanbeige4.3-3B with `--dflash` on a T4 takes 10.6 GB instead of 12.1 as BF16 and 7.9 GB
  with `--hz`; a faster attention kernel brings BF16 chat / code / math from 24.4 / 33.5 / 35.7 to 25.7 / 35.1 / 36.9 tok/s.
  The output is unchanged.
- **`--mtp` picks the draft length by confidence:** each step checks no draft, one (in a cheaper 2-token pass) or three,
  whichever the draft head's probability and the measured pass times favour. With `--hz` on an RTX 3050 Qwen3.5-0.8B goes from
  138 to 154 tok/s on an English explanation, from 147 to 156 on Python and from 94 to 113 on Russian text, where `--mtp` used
  to be slower than plain decoding. BF16 stays about the same. The output is unchanged. `AMAF_MTP_FIXED=1` brings back the
  fixed length.
- `--mtp` with BF16 weights and Dory 2.0 with tied embeddings no longer hold a second copy of the `lm_head`
  (64 MiB less for Qwen3.5-0.8B with `--mtp`).
- **Speculative decoding for sampled requests:** `--spec`, `--mtp`, `--dflash` and `--assistant` in `amafloat-serve` used to
  work for greedy requests only. Now they also speed up requests with a temperature, penalties, structured output, logit bias
  or logprobs. Every token is drawn from the exact logits, so a seed gives the same answer as without speculation.
  Qwen3.5-0.8B with `--mtp` on an RTX 3050 edits code at 212 tok/s instead of 96 at temperature 0.7, and writes code at 161
  instead of 96 ([README](README.md#speculative-decoding)).
- **LoRA, rsLoRA, DoRA, IA³, Heretic, delta and replacement weights for `.amaf` models:** `amafloat mod merge` writes a
  modified model without unpacking the original, `amafloat mod overlay` keeps the modifications beside it for
  `run`, `serve` and `benchmark --overlay`. Several can be combined, each with its scale. Edits run in float32 on CUDA or the
  CPU with the same bits, and unchanged weights keep theirs. Anything that does not fit the model is an error. The Heretic edit of
  Qwen4-35B-A3B merges in 69 s on a laptop with an RTX 3050; as an overlay it runs at the speed of the base model. New crate
  `amafloat-mods`, and `amafloat.merge` / `create_overlay` / `AmafFile(overlay=...)` in `amafloat-torch` ([docs](docs/modifications.md)).
- **Vulkan: models load faster**, most of all with `--hz`: the buffers of a matrix go to the GPU in one transfer through one
  staging buffer of at most 64 MiB, instead of an allocation, a zero fill and two waits each.
  Qwen3-0.6B on an RTX 3050 loads in 2.3 s instead of 3.8 from `.amaf` with `--hz`, and in 1.3 s instead of 2.0 as BF16.
- `amafloat-run --backend vulkan` reports VRAM on GPUs without `nvidia-smi` too, instead of `?`
  ([#48](https://github.com/AmaLS367/AmaFloat/issues/48)).
- The Qwen4 auto-launcher now consumes `--no-chat` instead of passing it to `amafloat-run`, allowing raw prompts.
- **`amafloat-serve --parallel` with Qwen4 MoE, Dory 2.0, `--kvz` and `--bit-split`:** every request has its own KV caches,
  recurrent states and position, and a batched step gives the same logits, bit for bit, as the requests one by one. Qwen4
  works with `--expert-cache` and `--kv-host`, on CUDA and Vulkan, and so does `--kvz`; Dory 2.0 and
  `--bit-split` on CUDA ([docs](docs/serving.md#conversation-cache)).
- Fixed: with `--parallel`, a greedy request that was alone again after a batched step could continue from another request's
  last token.
- Metal: built with a recent `spirv-cross` (seen with 1.4.370), attention kernels synchronized only a SIMD group where the
  whole threadgroup has to wait for the KV cache writes. The shaders now use one explicit workgroup barrier, and the build
  stops if a barrier is narrowed again.
- **Gemma 4 assistant drafts (CUDA):** `--assistant <dir>` (`amafloat-run`, `amafloat-serve`) speeds up greedy decoding with
  Google's draft model for Gemma 4. Output stays byte-identical. Gemma 4 E2B `--hz` on an RTX 3050 decodes a story at
  44 tok/s, an explanation at 55 and code at 59, against 42-43. The draft model's confidence, corrected by how often it
  was right of late, picks a plain step, a 2-token or a 4-token verify. One GPU; not with `--kvz`, `--bit-split` or
  `--parallel` ([README](README.md#speculative-decoding)).
- `--bit-split grid` puts the exact weights together 20 % faster. Where PCIe copies are the limit (Gemma 4 E4B on 4 GB)
  this gives only about 2 %.
- **KV rings for sliding-window attention (CUDA):** layers with an attention window keep the window and a prompt chunk
  instead of the whole context, with bit-identical logits. Gemma 4 E4B needs 170.5 MiB of KV cache instead of 448 at
  `--ctx 8192`, and `--bit-split grid` now loads with `--ctx 20480` on 4 GB. Also Muse Glimmer, LFM3 and windowed Mistral
  models; not with `--kvz` or `--gpus` ([docs](docs/cli.md#kv-rings)).
- **`--expert-cache` on CUDA takes half the host RAM:** every routed expert of Qwen4 MoE is now kept once, in VRAM or in
  host RAM. Qwen4-35B-A3B with 24000 MiB of expert VRAM needs 22217 MiB of host RAM instead of 44920 MiB and decodes at
  57.6 tok/s against 58.9 ([docs](docs/model-benchmarks.md#-expert-cache---expert-cache)). `AMAF_EC_COPIES=1` brings the
  copies back.
- Accept valid safetensors files with empty tensors placed after nonempty tensors sharing the same data offset in the header.
- Preserve byte-exact delta roundtrips when identical target tensors have different or missing base tensors.
- **`--bit-split` (CUDA):** about 44 % of the BF16 weight size in VRAM, with the same greedy output. The low 4 bits of every
  weight move to host RAM; the truncated model drafts and the exact one checks every token. Qwen3-0.6B decodes at 80.7 tok/s
  in 1206 MiB, against 36.3 tok/s for `--offload` over PCIe in the same VRAM. It moves bits to host RAM, it does not compress
  better than `--hz`. `amafloat-serve` supports it too, sampling and structured output included, with the answers of the
  BF16 server ([docs](docs/cli.md#half-the-vram-for-the-weights---bit-split)).
- **`--bit-split` runs every dense model:** LFM3, Qwen3.5, Nanbeige, SenseNova-Loop and Dory 2.0 joined the attention-only ones, with
  logits bit-identical to BF16. LFM3-1.7B on an RTX 3050 peaks at 1769 MiB instead of 3527 and decodes at 31.9 tok/s against
  46.9; Dory 2.0 4B on a T4 keeps 3351 MiB of weights in VRAM instead of 7666, at 6.9 tok/s against 14.1. Qwen4 MoE is
  refused with a pointer to `--expert-cache` ([docs](docs/cli.md#bit-split-recurrent)).
- The initial large-weight placement search now reuses running size totals instead of rescanning every candidate split.
- **`--bit-split grid` and `grid-small` (CUDA):** about 34 % and 30–31 % of the BF16 weight size in VRAM, same exact output.
  VRAM holds a coarse grid of the weights, host RAM the rest: more RAM than `--bit-split 3`, and 15–18 % slower with `grid`
  ([docs](docs/cli.md#smaller-still---bit-split-grid)).
- Stop sequences in split-reasoning responses now preserve the same leading-newline handling regardless of how decoded text is chunked.
- ComfyUI nodes 0.3.1: the original model works again after *AmaFloat Compress Model* in the same session, on its own, with
  LoRAs or in the same workflow. It failed with *Cannot copy out of meta tensor*. It now runs from the compressed
  weights, with the same images.
- ComfyUI nodes 0.3.1, with `--disable-dynamic-vram`: compressing a model that had just run with a LoRA no longer keeps the
  LoRA in the compressed weights.
- The one-command ComfyUI installer also installs the **AmaFloat LoRA** node, which was missing.
- The ComfyUI installer now skips CPU-only PyTorch environments when auto-detecting a CUDA-enabled Python.
- The pip packages, the ZIPs and the Linux CUDA archive (`amafloat-colab.tar.gz`) now include `amafloat-tts`.

### 🎨 `amafloat-torch` 0.4.0 — vLLM, AMD GPUs and faster LoRAs in ComfyUI
- **`.amaf` models in vLLM:** `amafloat-torch` is now a vLLM plugin. `vllm serve AmaLS367/Qwen3-0.6B-AmaFloat` works without
  flags or conversion, with the speed and the exact output of BF16. For models that do not fit in BF16,
  `--quantization amafloat` keeps the linear layers compressed in VRAM: same output, lower speed ([docs](https://github.com/AmaLS367/AmaFloat/blob/master/docs/vllm.md)).
- **AMD GPUs in `amafloat-torch` and the ComfyUI nodes (experimental):** with PyTorch for ROCm the decoder is compiled by
  HIPRTC for the card at hand, so the same wheel serves NVIDIA and AMD. Covers BF16, FP16, F32, grid and int8 weights,
  LoRA, prefetching and host streaming. The kernels compile for Vega, Instinct and RDNA 1-4, and their logic is checked on
  the CPU with waves of 32 and 64 lanes. Tested on an RX 7900 XTX: MiniMax H3 int8 gives bit-identical videos
  ([#45](https://github.com/AmaLS367/AmaFloat/issues/45)).
- **ComfyUI: *Load LoRA* no longer slows down every step of a compressed model.** The merged weights are compressed in the
  background of the first steps and then only decoded, with the same output. Ten int8 layers of MiniMax H3 size with a
  rank 64 LoRA on an RTX 3050: 187 ms per step instead of 397 (167 without AmaFloat); the first three steps are slower.
  The original weights are kept in RAM meanwhile; without enough free RAM, or with host streaming, LoRAs are merged on every
  step as before. `AMAF_TIMING=1` logs the GPU time spent on decoding and on patches.
- **ComfyUI with dynamic VRAM: fixed running out of memory next to a large text encoder or VAE.** ComfyUI does not unload
  one dynamic model for another and cannot page out compressed weights. The nodes now unload idle models before the
  compressed weights are loaded, and take these off the GPU when the next model needs the space. On AMD cards under Linux
  they also count the VRAM used by the desktop and other programs, which HIP does not seem to report
  ([#45](https://github.com/AmaLS367/AmaFloat/issues/45)). If a video will probably not fit even so, the console says so
  and suggests `host_streaming`.
- ComfyUI: weights compressed with a LoRA merged in are kept in RAM between runs while the LoRA stays the same, so only the
  first run has slower steps. They are dropped when RAM is short.
- Loading raw `.amaf` models in ComfyUI now honors host streaming and the pinned-memory setting.

## [0.3.0] - 2026-12-26

- **The conversation cache works with Qwen4 MoE and Dory 2.0:** Qwen4 on CUDA (also split over several GPUs), Vulkan and
  Metal, with `--kvz`, `--kv-host` and `--expert-cache`; Dory 2.0 on CUDA. Coming back to an earlier chat, or its next
  turn, no longer processes the whole prompt again. A restored chat continues with bit-identical logits.
- **The conversation cache works with `--kvz`** on CUDA, Vulkan and Metal: switching back to an earlier chat no longer
  processes its prompt again, and on CUDA attention-only models can now reuse any shared prefix with `--kvz`. Saved states
  are byte-identical to those of the plain KV cache. Rows dropped by a rewind no longer pile up in the overflow pool.
- **`amafloat-serve --cachez`:** the conversation cache compressed without loss to about 2/3 of its RAM: KV rows to 0.65x,
  Gated DeltaNet states to 0.73-0.74x. Restored chats continue with the same tokens and logits, checked by SHA-256 and
  over a 200-token run on Qwen3.5-0.8B. Chats are compressed in the background, so a request waits only for the
  decompression of the chat it returns to (0.02-0.12 s for 1k-3k tokens). Decoding is up to 3 % slower while a chat is
  being compressed and unchanged otherwise. New metric `amafloat_cache_raw_bytes` ([README](README.md#cachez)).
- **NVIDIA Dory 2.0** (`dory2`, Nemotron-Labs-Dory2.0-4B) on CUDA: a hybrid model that runs 24 of its 52 layers up to
  four times per token (`AMAF_LOOPS=1..4`, default from the config). With `--hz` and batched prefill, both bit-identical
  to BF16 on the 4B. On a free T4 `--hz` takes 6066 MiB instead of 8242 MiB and decodes at 10.7 instead of
  13.9 tok/s. One GPU; not yet with `--kvz`, `--mtp`, `--spec`, `--dflash`, `--offload`, `serve --parallel`, Vulkan
  or Metal. Weights:
  [AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat).
- **Dense models larger than VRAM (CUDA):** `--offload [N]` keeps the last layers in host RAM, by default as many as do
  not fit. `--offload-mode` picks who computes with them: the GPU over PCIe (`pcie`), or the CPU on BF16 (`cpu`) or
  Huffman-coded weights (`cpu-hz`) ([docs](docs/cli.md#models-larger-than-vram)).
- **SenseNova-Loop** (`sensenova_loop`, SenseNova-Loop-9B; text only) on CUDA, Vulkan and Metal: looped layers with
  shared weights, two residual streams with hyper-connections, YaRN RoPE. With `--hz`, `--kvz`, batched prefill,
  snapshots and `serve --parallel`; speculative decoding (`--spec`, `--mtp`) and layer splitting over several GPUs (`--gpus`) on CUDA. On a free T4
  the 9B runs with `--hz` in 12754 MiB (BF16 does not fit) and picks the same greedy token as the model's own code on
  64 of 64 steps. Weights: [AmaLS367/SenseNova-Loop-9B-AmaFloat](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat).
- **`--kvz` on CUDA is bit-identical to the plain KV cache again.** The attention keys were split over idle GPU blocks
  into a different number of parts with and without `--kvz`, so the last bits of the logits could differ (Qwen3.5,
  Gemma 4 and models with many heads, such as Qwen3-0.6B). Both now use the same split, and a new test compares every
  logit. Plain decoding on the RTX 3050: Qwen3-0.6B −3 %, Qwen3.5-0.8B +2 %, Gemma 4 E2B +1 %.
- **`amafloat scan`:** finds compressible patterns in `.gguf`, `.safetensors` and `.amaf` models and prices them in
  bytes, with a JSON report. Each finding says whether it is only a potential saving or one with a codec behind it
  ([docs](docs/cli.md)).
- **Identical tensors are stored once** in `.amaf`; existing readers open such files unchanged.
- **`.amaf` v6, `tile_book`:** quantized weights (packed AWQ / GPTQ int4, INT8, FP8) get a Huffman table per
  quantizer group instead of one per tensor; the group shape is found from the data. On one-layer samples, the
  file shrinks by 11.8 % instead of 8.8 % for Qwen2.5-7B AWQ, 16.0 % instead of 15.4 % for its GPTQ-Int4 and
  17.6 % instead of 16.7 % for Qwen3-8B FP8. Files with no such tensor keep their older format version.
- **Pascal GPUs (GTX 10xx, P100), experimental:** the CUDA engine builds for `sm_60` with `AMAF_PTX_ARCH=60` and a
  CUDA 12 toolkit, and the `amafloat-torch` wheels target `sm_60`. Not run on a Pascal GPU yet
  ([docs](docs/older-gpus.md)).
- ComfyUI nodes 0.3.0: the **AmaFloat LoRA** node and compressed `int8_tensorwise` models. Needs `amafloat-torch` 0.3.0.
- ComfyUI nodes 0.2.4: much less RAM with `amafloat-torch` 0.2.1, now installed from PyPI. `host_streaming` follows
  ComfyUI's `--disable-pinned-memory`.
- ComfyUI nodes 0.2.3: a new prompt no longer fails with *VRAM grow failed* when the text encoder does not fit
  beside the compressed model. The weights move to RAM after sampling when another model needs the space.
- ComfyUI nodes 0.2.2: `budget_mb` = 0 typed in the interface stays 0 (it became -1, all free VRAM); *Save Compressed
  Model* writes to `models/diffusion_models` instead of `models/unet`.

### 🎨 `amafloat-torch` 0.3.0 — Several LoRAs and int8 models
- **Several LoRAs on a compressed diffusion model:** `amafloat.load_lora` / `set_loras` / `unload_lora` in Python and the
  **AmaFloat LoRA** node in ComfyUI. LoRAs are stored compressed without loss (BF16 ones at 71-78 % of their size), an
  inactive one takes no VRAM, and plain LoRAs run beside the layers instead of being merged on every decode. DoRA, LoHa,
  LoKr and weight differences are supported. On SANA 600M at 1024 px (RTX 3050), one rank 32 LoRA adds 7 % to a step
  and three add 10 %
  ([docs](https://github.com/AmaLS367/AmaFloat/blob/master/docs/diffusion.md#lora)).
- **int8 weights stay compressed in VRAM:** layers in ComfyUI's `int8_tensorwise` format are Huffman-coded and decoded
  one at a time, bit-identical. On MiniMax H3 layers they take 89.0 % of their int8 size.

### 🎨 `amafloat-torch` 0.2.1 — Much less RAM in ComfyUI
- **Compressed weights are no longer copied into pinned memory**, where PyTorch rounded every block up to a power of
  two and never gave it back. Weights loaded from a file with `offloaded=True`, as the ComfyUI loader does, stay
  mapped, so the OS can reclaim their memory. Thanks to the Reddit user who found it.
- **`host_streaming`** still pins its weights, now in one buffer of the exact size. `pin_memory=False` turns that off.
- `save` replaces the target file only once the new one is complete.
- Reads `.amaf` v6 files.
- **Pascal GPUs (GTX 10xx), experimental:** the wheels target `sm_60`. Not run on a Pascal GPU yet.

## [0.2.0] - 2026-12-24

### ✨ Also in this release
- **Several GPUs:** `--gpus 0,1` splits a model's layers across CUDA devices, for models larger than one card.
- **DFlash 2 drafts:** `--dflash <dir>` (`amafloat-run`, `amafloat-serve`; CUDA and Vulkan) speeds up greedy decoding with
  a draft model, output unchanged. Speculative verify now runs on Vulkan too.
- **Model variants:** `amafloat compress --base` stores a fine-tune as a delta against its base model, and `--variant`
  serves both with shared tensors.

### 🎨 `amafloat-torch` 0.2.0 — PyTorch, diffusers and ComfyUI
- **Install:** prebuilt wheels for Windows and Linux (NVIDIA driver 550+) and a one-command ComfyUI installer
  (`comfyui/install.py`), also for updates. No Rust or CUDA toolkit needed.
- **Models larger than VRAM:** compressed weights can stay in pinned host RAM and be streamed to the GPU
  (`host_streaming`, automatic when the compressed model does not fit) (#31).
- **LoRA in ComfyUI:** ordinary LoRA patches work on compressed weights, streamed or resident (#30).
- **`.amaf` files in ComfyUI:** the loader node reads files made by `amafloat compress` directly.
- **More weight formats:** FP16, and F32 weights that hold BF16 or FP16 values.
- **Hidden quantization:** BF16 weights that came from a quantized model (int, FP8, FP4) are detected and kept
  as packed 2/4/8-bit codes, still bit-exact.
- **Less VRAM:** tied weights are stored once, scratch buffers are sized to the model, and the largest weights
  stay decoded when streaming them would cost more than it saves.

### 💬 Terminal chat in `amafloat run`
- A new interface: header with the model and GPU, an input field with history and multi-line editing, `/` command
  hints, answers with formatted markdown, tables and highlighted code while they stream, token count and speed.
  `Esc` stops an answer. The conversation stays in the terminal's scrollback; piped use is unchanged.
- Model downloads show a progress bar with speed and time left.

### 🚦 2026-12-22 — Concurrent requests in `amafloat-serve` (`--parallel`)
- `amafloat-serve --parallel <1-4>`: requests are generated together, one token each per step, instead of
  one after the other. Every request has its own KV cache and recurrent state ("lane"); one pass over the
  weights (read and Huffman-decoded once) serves all of them, and each request's logits stay bit-identical to
  a run alone. RTX 3050, four requests: ×2.9 total tok/s on Qwen3-0.6B and ×3.4 on LFM3-1.7B (BF16), ×2.1 to
  ×2.5 with `--hz`.
- Two requests: 2-token `_spec2` megakernel builds instead of the 4-token verify build. Qwen3-0.6B `--hz`
  11.44 → 8.80 ms per step (×1.6 total instead of ×1.2), Gemma 4 E2B `--hz` 44.7 → 36.6 ms.
- Qwen3.5: a DeltaNet op per lane, each on its own state. Four requests: ×2.9 (BF16), ×2.3 (`--hz`).
- Vulkan (`vkfast/lanes.rs`, 2-token GEMV shaders): every model of the engine but Qwen4, ×2.2 to ×2.8 with
  four requests. The same code runs on Metal, where the weights are still read once per request.
- Prompts are prefilled in 512-token chunks between decode steps; a lone request keeps full speed and `--spec`;
  a new request goes to the lane that already holds its conversation.
- One GPU; not with Qwen4, `--kvz`, `--mtp`, `--dflash` or `--gpus`.
- Tests: `lanes_cuda.rs`, `lanes_vulkan.rs` (lanes against single runs, logits compared bit for bit; Metal in the
  CPU emulator), a synthetic Qwen3.5 model, scheduler tests on the mock engine, `parallel_requests` in
  `scripts/test_serve.py`.

### 🕵️ 2026-12-19 — Hidden quantization detection (`.amaf` v4 & `amafloat-torch`)
- `amafloat-core::rowint`: automatic bit-exact detection of dequantized BF16 weights stored as
  `bf16(value(code) × scale[unit])` with no metadata — integer codes (symmetric or GPTQ zero points,
  per-unit `i16` offsets, `-0.0` symbol, partial last groups), **FP8 E4M3** (128 × 128 tiles / rows),
  and **FP4 E2M1** (MXFP4/NVFP4 groups of 16 / 32 along rows or columns). 3D tensors are tried as both
  `[d0, d1·d2]` and `[d0·d1, d2]`. Two selection metrics: `Metric::Coded` (disk) and `Metric::Packed` (VRAM).
- `.amaf` v4 (`amafloat-core::container`): new `row_int` (row/col/group/tile × int/e4m3/e2m1) and
  `f32_wide` (BF16 values stored as F32, inner BF16 payload + low-half exceptions) encodings.
  `f32_wide` is chosen only when it strictly beats `var_bit`, and files without v4 encodings stay v3.
- Results on disk (bit-identical roundtrip): Gemma 4 E2B-it `6.868 → 6.494 GB` (−374 MB over Huffman),
  EdgeDiffusion GPTQ UNet `0.867 → 0.805 GB` (all 152 layers found); single tensors from fully quantized
  checkpoints save **57–71%** (gpt-oss-20b MXFP4 `tile_e2m1` 69.3%, Gemma 4 12B QAT `group_int/32` 71%,
  Qwen3-32B FP8 `tile_e4m3` 57%). No false positives on LFM3-1.7B or Qwen3.5-0.8B.
- `amafloat-torch`: supports native `FP16`, `F32` holding `BF16`/`FP16` values (decoded straight to `F32`),
  packed 2/4/8-bit grid weights (including `f32_bf16`) via the fast 8-weights/thread `grid_decode` CUDA kernel
  (0.12–0.19 ms, 1.01–1.03× at 4096-token GEMM), tied-weight sharing, model-sized scratch slots, and
  `pin_large`. RTX 3050: CLIP ViT-L/14 weights `1631 → 881 MiB` (−46%), whisper-tiny `144 → 123 MiB`,
  Qwen3-0.6B `1137 → 957 MiB`, all bit-identical; genuine F32 (taesd) untouched.
- `comfyui/nodes.py`: updated for `(src, dtype)` `FORMATS` keys, exception tensor filtering
  (`amaf_exc_idx::` / `amaf_exc_val::`), `SRC_DTYPE` meta placeholders, and tied weights.
- Docs & scripts: [docs/hidden-quantization.md](docs/hidden-quantization.md), `rowint_scan` example,
  `scripts/bench_torch_wide.py`, `scripts/bench_grid_layers.py`; v4 corruption and hostile-manifest tests
  in `crates/amafloat-core/tests/robustness.rs`.

### 🌟 2026-12-19 — Muse Glimmer 1.5 30B (`muse_glimmer`)
- `--backend vulkan` / `metal`: Muse Glimmer on the Vulkan engine and its Metal translation (the same
  gate, norms, embedding norm and logit multiplier in `ops.comp`; `VkOp` gains `f2` / `f3`, 176 bytes).
  Synthetic test `muse_glimmer_4_layers` against the CUDA megakernel; on small random checkpoints
  Vulkan and the Metal emulator are as close to the `f32` `transformers` model as its BF16 run.
- CUDA megakernel support for the Muse Glimmer 1.5 text decoder: per-channel sigmoid attention gate
  (`gate_proj`), weightless q / k norms with `qk_scale_factor`, sandwich `(1 + w)` norms with their own
  `post_norm_eps`, a weightless norm on the embeddings, NoPE global layers (`layer_rope_theta` 0),
  `output_multiplier` before the logit softcap. Hidden sizes up to 8192 in the sandwich builds: inputs wider
  than 4096 are staged by a separate `__noinline__` path, so the other models' kernels keep their registers.
- `amafloat-run --chat` falls back to the model's own chat template for tokenizers without a built-in format.
- `scripts/make_tiny_muse.py`: small random Muse Glimmer checkpoints with `transformers` reference logits.
- Muse-Glimmer-1.5-30B: 59.553 → 40.126 GB (67.4 %), 12 shards verified bit for bit. A100 80 GB: BF16
  25.82 tok/s in 54747 MiB, `--hz` 24.70 tok/s in 38683 MiB, the same logits and PPL 4.8861 (`transformers`
  4.8935); L40S 48 GB, where BF16 does not fit: `--hz` 17.59 tok/s in 38551 MiB.
  [AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat](https://huggingface.co/AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat).

### 📏 2026-12-19 — Perplexity on the canonical WikiText-2 test file
- The suite scored a copy of the WikiText-2 test split with the articles out of order (the same 1287657 bytes
  rearranged, no blank lines), so its perplexities did not compare with llama.cpp or other tools. Now it scores
  `wiki.test.raw` from wikitext-2-raw-v1 as released (SHA-256 `173c87a5…7dd08`), the file llama.cpp uses;
  `scripts/benchmark.py --ppl wikitext2` downloads and checks it.
- RTX 3050, 1023 tokens, BF16 = `--hz` on every model: SmolLM2-360M 9.1807, Qwen2.5-0.5B 8.6705, Qwen3-0.6B
  12.5496, Qwen3.5-0.8B 10.8164, LFM3-1.7B 9.6590, Gemma-4-E2B-it (`--hz`) 62.23.
- T4 (`--hz`): Qwen2.5-7B-Instruct 5.6715, Qwen3-8B 6.9200, Qwen3.5-9B 5.5244; BF16 = `--hz`: Nanbeige4.3-3B 21.5205,
  Phi-4-mini 6.5479, Phi-3.5-mini 4.4566; `transformers` 5.27.1 on the same tokens within 0.11 % NLL. `--kvz` table:
  every model within 0.15 % of the BF16 cache. L40S: Qwen4-35B-A3B 3.9453, BF16 = `--hz`.

### 🎯 2026-12-19 — Prompt logprobs in `/v1/completions` (`echo`)
- `amafloat-serve`: `echo: true` returns the prompt with the completion; with `logprobs`, the prompt's tokens get
  log probabilities (the first `null`), and `max_tokens: 0` scores the prompt without generating anything.
- Scored prompts are fed token by token from an empty cache, as `amafloat-run --ppl` does: Qwen3-0.6B `--hz`,
  WikiText-2 `wiki.test.raw`, 1023 tokens: `12.5496` from both.

### ⚡ 2026-12-17 — Faster 8-bit Huffman GEMV (fused LUT, `LB = 10`)
- CUDA `hgemv8`: one `u32` LUT entry holds the decoded value and the code length (`bf16 << 16 | len`, exact for
  E4M3 / E5M2 / I8 / U8), one shared-memory load per weight instead of two.
- New code length limit `LB = 10` (3 symbols per refill check), chosen automatically for FP8 / INT8 unless
  `LB = 12` saves another > 2 %; supported by the CUDA, Vulkan, Metal and CPU decoders. Costs 0.6–1.3 pp of size.
- RTX 3050, Qwen3.5-0.8B `--no-mega --hz`: FP8 111 → 127 tok/s, INT8 109 → 125 tok/s (plain 8-bit: 173 / 170);
  kernel x0.53–0.60 → x0.67–0.79 of plain 8-bit on CUDA, x0.45 → x0.58–0.62 on Vulkan. Bit-exact everywhere.

## [0.1.0] - 2026-12-17

### 🎯 2026-12-17 — MTP drafts for speculative decoding (Qwen3.5)
- `--mtp` (`amafloat-run`, `amafloat-serve`; CUDA megakernel, BF16 and `--hz`, not `--kvz`): loads Qwen3.5's
  multi-token-prediction head (`mtp.*`) and drafts with it instead of prompt lookup; implies `--spec`. Output stays
  byte-identical to plain greedy decoding.
- The head's ops (`fc` over the normed embedding and the final-normed hidden state, one gated-attention layer
  with its own KV cache, a draft lm_head over the first 32768 vocabulary rows, `AMAF_MTP_VOCAB`) follow the lm_head
  in the decode and verify tables and run in batched prefill on the next prompt token, so the head attends to the
  whole context. Drafts 2–3 come from a short chained launch. No new kernels: existing ops only.
- RTX 3050, Qwen3.5-0.8B, 400 tokens: story 102 → 129 tok/s, summary 102 → 133, code 102 → 189, code edit
  101 → 234 (prompt lookup: 154); `--hz` 119 → 113 / 117 / 166 / 211. Drafts match a candle reference of the head
  (`qwen35::Mtp`) on the same sequences.

### 🔷 2026-12-16 — Phi-3 / Phi-3.5 / Phi-4-mini
- `model_type` `phi3` in the megakernel (CUDA) and the Vulkan / Metal engine: fused `qkv_proj` / `gate_up_proj`,
  RoPE on the first `head_dim × partial_rotary_factor` dims of a head (rotate-half within them; `OP_ATTN_STD`
  `i3 >> 16`), `longrope` (short factors up to the original context, long ones when `--ctx` exceeds it, cos / sin
  times the attention factor), and head_dim 96 (decode attention puts a key on 16 lanes, 12 used; prefill on
  `pf_flash` and new `fa_std_96` tensor-core kernels). The candle reference does the same.
- Tesla T4, Phi-4-mini-instruct: BF16 `33.7 tok/s` / `8050 MiB` → `--hz` `29.1 tok/s` / `5938 MiB`; Phi-3.5-mini-instruct:
  `34.5 tok/s` / `9042 MiB` → `29.8 tok/s` / `6930 MiB`. Logits bit-identical across safetensors, `.amaf` and `--hz`;
  PPL `6.3268` / `4.6669` vs `transformers` `6.3303` / `4.6634`. Both published on Hugging Face.
- Tests: synthetic Phi-4-mini-like (partial rotary, short factors) and Phi-3.5-mini-like (head_dim 96, long factors)
  models against the CPU reference on Vulkan, CUDA (BF16, `--hz`, `--kvz`) and the Metal emulator.
- `amafloat-run --chat` renders Phi prompts with the model's own template; `<|end|>` ends generation.

### 🍎 2026-12-16 — Metal backend for `amafloat-run` / `amafloat-serve` (Apple silicon)
- `--backend metal` (cargo feature `metal`, macOS, Metal 3; the default without CUDA on Apple): the Vulkan engine on
  Metal. The engine code is shared through a backend-neutral device API (`amafloat-gpu` `device.rs`); the kernels
  are `ops.comp` itself, translated at build time GLSL → SPIR-V → MSL 3.0 (`glslc`, `spirv-cross`), buffer device
  addresses as `gpuAddress` pointers. All models and options of the Vulkan engine.
- Not yet run on Apple hardware. Verified without a Mac: `aarch64-apple-darwin` build, and `--features metal-emu`
  runs the generated MSL as C++ on the CPU (a fiber per GPU thread): Qwen3-0.6B, Qwen3.5-0.8B, Gemma 4 E2B `--hz`
  and the Qwen4 test model pass `vk-check` (BF16 / `--hz` and KVZ / plain bit-identical), and so does the 2-layer
  synthetic test suite (`AMAF_TEST_BACKEND=metal`).
- Fix found by the emulator: `spirv-cross` forwarded a load through a buffer pointer past a store to the same
  address (the LFM3 / Qwen4 conv ring); the MSL is generated with `--force-temporary`.
- `OP_NORM` no longer caches the row in 32 KB of shared memory (Apple GPUs have 32 KB in all); same bits.

### 🌋 2026-12-14 — Vulkan backend for `amafloat-run` / `amafloat-serve`
- `--backend vulkan` (cargo feature `vulkan`; `--device N`): the fast engine's op list on Vulkan for AMD, Intel and
  NVIDIA GPUs. One compute dispatch per op (`shaders/ops.comp`), all ops of a token recorded once into a command
  buffer and replayed per token; the CUDA kernels' summation order is kept, so BF16 and `--hz` logits are
  bit-identical. CUDA stays the default; the engine builds without CUDA when only `vulkan` is enabled.
- Models: Llama-like, Qwen3.5, Gemma 4 (dense), Qwen4 MoE. Qwen4 routed experts past `--expert-vram` stay in
  host-visible memory the GPU reads in place (host-visible device-local on unified memory).
- RTX 3050 Laptop (Vulkan): Qwen3-0.6B `112 / 120 tok/s`, Qwen3.5-0.8B `93 / 99 tok/s` (BF16 / `--hz`), Gemma 4 E2B
  `--hz` `34 tok/s` (within 0.94 of the CUDA megakernel's logits);
  teacher-forced logits within 0.6 of the CPU reference, argmax differing only at near-ties. Same on an Intel UHD
  (TGL) iGPU. Not yet run on AMD hardware; lavapipe cannot run the kernels (subgroups narrower than 32).
- `vk-check` (Vulkan vs CPU reference, vs the other weight format, vs the CUDA megakernel), cargo tests on 2-layer
  synthetic Qwen3 and Qwen4 MoE models, a `vulkan` suite in `scripts/benchmark.py` (picked by `--suite auto`
  when no NVIDIA GPU is visible but a Vulkan driver is), `scripts/make_tiny_qwen4.py`.
- Also on Vulkan: LFM3 (gated short conv, sandwich norms, gated attention) and Nanbeige (looped layers); `--kvz`
  (the megakernel's format, bit-identical logits); snapshots (save / restore / rewind, all models but Qwen4 and
  `--kvz`); Qwen4 `--kv-host` and `--expert-cache`; batched prefill in chunks of up to 256 tokens (per-token op
  copies, a tiled GEMM per GEMV, Huffman weights decoded per chunk): RTX 3050 x6.4 (Qwen3-0.6B), x9.0
  (Qwen3.5-0.8B), x8.7 (Gemma 4 E2B `--hz`), x5.4 (Qwen4 test model); Intel UHD x2.7.
- Fix: the Qwen4 CPU reference shared one PLE conv history between all PLE layers; transformers keeps one per layer.

### 🔁 2026-12-11 — Nanbeige 4.3 (looped layers)
- `model_type` `nanbeige`: the Llama layer stack runs `num_loops` times per token, with a KV cache per pass and
  the final norm between passes (megakernel `OP_NORM`; candle reference too). Decode, batched prefill, `--hz`,
  and `--kvz`.
- Nanbeige4.3-3B on a T4: `.amaf` 67.3 %, `--hz` 8914 → 6706 MiB, logits bit-identical to BF16;
  [benchmarks](docs/model-benchmarks.md#nanbeige43-3b-looped-layers).
- `scripts/build_colab.sh` builds per crate (one cargo call unified cudarc's linking features and failed);
  `CARGO_BUILD_JOBS` is passed to the container.

### 🧰 Project
- CI ([`ci.yml`](.github/workflows/ci.yml)): rustfmt, clippy with `-D warnings`, tests, `amafloat-serve` against the
  official OpenAI / Anthropic / Ollama SDKs (mock engine, no GPU), CUDA build in an `nvidia/cuda` container
  (every kernel compiled to PTX), minimum Rust version. [`scripts/check.sh`](scripts/check.sh) runs the same locally.
- `amafloat-serve` builds without CUDA (`--no-default-features`): mock engine and candle on CPU.
- Engine tests without a GPU: mock engine, model loading, conversation cache, UTF-8-safe streaming detokenization.
- Code formatted with rustfmt (`max_width = 160`), clippy clean; crate metadata and `rust-version`
  (1.88 for core / cli / gpu, 1.94 for the engine); issue forms, PR template, Dependabot.

### 🛰️ 2026-12-10 — Serving
- `amafloat-serve`: OpenAI (`/v1/chat/completions`, `/v1/completions`), Ollama (`/api/*`) and Anthropic
  (`/v1/messages`) APIs with streaming; tool calls (Qwen JSON / XML, Gemma 4); structured output
  (`response_format`, JSON schema, Lark grammar, enforced `tool_choice`) via llguidance; `logprobs`,
  `logit_bias`, `n`; `/tokenize`, `/detokenize`, `/metrics`.
- Conversation cache: the longest shared prefix is reused, up to 8 earlier chats kept in host RAM.
- Shared deployments: several API keys, `--cors-origin`, `--max-queue`, `--rate-limit`, TOML / JSON `--config`,
  access log, graceful shutdown; `--engine mock` for testing clients without a GPU.

### 📦 2026-12-10 — `.amaf` v3
- CRC-32 per tensor and on the manifest, validated on open, clean errors on corrupt files.
- `amafloat check` / `amafloat info`, `--force`, atomic writes, decompressing a whole directory.
- proptest roundtrips and corruption fuzz tests.

### 🎨 2026-12-10 — Diffusion
- `amafloat-torch`: PyTorch / diffusers models with Huffman-coded weights in VRAM, bit-identical outputs;
  VRAM-budget hybrid (`set_budget`), offload / onload, FP16 decode output.
- ComfyUI nodes (compress / save / load): Wan2.1 1.3B bit-identical, −896 MiB VRAM peak.

### 🧠 2026-12-09 → 12-10 — Qwen4 MoE, prefill, KV cache
- Qwen4-35B-A3B in the megakernel, experts that do not fit in VRAM read from host RAM;
  `--expert-cache` keeps the hottest experts in VRAM (×2.6 decode at a 24 GB budget).
- Batched prefill on every architecture (attention on tensor cores on sm_80+); Qwen4 2146-token prompt 94 → 2.4 s.
- `--kvz`: lossless compressed KV cache on all architectures.

### 🚀 2026-12-08 → 12-09 — More models, more GPUs
- Megakernel runs Llama-like models (Llama, Mistral, Qwen2/2.5, Qwen3), LFM3 and Gemma 4, any `K`.
- Portable PTX (sm_75+: T4 to B200, RTX 20xx–50xx), split-K GEMVs for wide GPUs, 7–9B models on a 16 GB T4.
- Vulkan and Metal kernels (`amafloat-gpu`), bit-exact against the CPU replica.
- Colab / Kaggle notebooks, ready-to-run `.amaf` models on Hugging Face, community benchmarks (`scripts/benchmark.py`).

### 🌱 2026-12-07 — First steps
- Lossless BF16 codec, `.amaf` container and the `amafloat` CLI; arbitrary bit widths (1–64) and 8-bit GEMV.
- Hand-written CUDA decode runtime and persistent megakernel for Qwen3.5.
- `--hz`: Huffman-coded weights decoded inside the megakernel's GEMVs, bit-exact:
  102.6 → 118 tok/s and 1638 → 1222 MiB VRAM on an RTX 3050 4 GB.
- CPU GEMV decoder; `mistral.rs --isq amaf` integration.

[Unreleased]: https://github.com/AmaLS367/AmaFloat/commits/master
