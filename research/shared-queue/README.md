# Shared word queue for BF16 GEMV · 2026-12-25 · rejected

Idea: replace the padded word columns of HZ2 with one word queue per slice
(`ballot` + `popc`, as in `int8-decode/int8_queue.cu`). High byte, Huffman L8, RTX 3050 Laptop.
`qR` = R streams per lane; with R < 4 the rows of a group share a stream.

| Layout | Qwen3-0.6B layers 0/9/18/27 | time vs HZ2 | Qwen3.5-0.8B layers 0/3/11/23 | time vs HZ2 |
|---|---:|---:|---:|---:|
| HZ2 | 30.99 % | – | 31.01 % | – |
| q4 | 30.62 % | +1 % | 30.74 % | +1 % |
| q2 | 31.40 % | +7 % | 31.40 % | +9 % |
| q1 | 31.74 % | +28 % | 31.70 % | +31 % |
| q2, 4 blocks/SM | – | – | 31.12 % | +6 % |
| q1, 4 blocks/SM | – | – | 31.56 % | +18 % |

(Saving over raw BF16, 2 blocks/SM unless noted. All outputs bit-exact with the plain GEMV.
Qwen3 layer 9 alone at 4 blocks/SM: q2 +5 %, q1 +13 %; 5 blocks/SM spills and is slower.
Embedding / lm_head: q4 +15 %, q2 +28 %, q1 +54 % time for +0.09 / +0.27 / +0.35 points.)

* The queue itself is nearly free on the layers, but each stream loads about 2.5 words past its end.
  A slice of `o_proj` holds 64 weights per stream (~6 words), so with 4 streams per lane the tails cost more than HZ2's padding.
* Fewer streams remove the tails but serialise the decode; latency then dominates. More resident
  blocks recover a part, but they also mean more slices, hence more tails.

`extract.py` writes the matrices, `size_sim.cpp` computes sizes on the CPU, `queue_bench.cu` measures
(build lines at the top of each file; `-DMINB` sets the blocks per SM). `hz2_loop.cuh` is a copy of the shipping loop.
