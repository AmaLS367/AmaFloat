# amafloat-mods

LoRA, rsLoRA, DoRA, IA³, Heretic, delta and replacement weights for compressed `.amaf` models, applied tensor by tensor without
unpacking the model: merged into a new file, or laid over the model when it is loaded.

- `Model`, `Plan`, `merge`, `Overlay`, `Executor`: see the example in [`src/lib.rs`](src/lib.rs).
- A modification is described in the operations of [`src/ops.rs`](src/ops.rs); a new format implements `formats::Format`, or brings a
  `CustomOp` when the operations do not express it.
- The CPU ([`src/exec.rs`](src/exec.rs)) and CUDA ([`kernels/edit.cu`](kernels/edit.cu), feature `cuda`) executors give the same bits.
  `cargo test --features cuda` checks this; without a GPU that part is skipped (`AMAF_REQUIRE_CUDA=1` makes it an error).

User guide: [docs/modifications.md](../../docs/modifications.md).
