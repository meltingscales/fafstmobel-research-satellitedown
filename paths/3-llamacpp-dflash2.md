# Path 3 — Path 2 plus DFlash2 implemented in llama.cpp

**Goal:** get most of DFlash2's speedup while reusing llama.cpp's RDNA-tuned kernels instead of
porting Cinference.

| | |
|---|---|
| Estimated tok/s | ~30–45 typical, ~60–80 best case |
| Estimated Claude cost | $600–2,000 |
| Wall time | 3–6 weeks after Path 2 |
| Depends on | Path 2 working, ideally Path 0 bandwidth numbers |

## Why lower than Path 1

llama.cpp's speculation runs linear draft chains rather than Cinference's verify trees with prompt
lookup, and its kernels are general rather than specialised for this model. Expect fewer accepted
tokens per round (~3 rather than ~4) and somewhat slower rounds.

## What DFlash2 needs

The drafter (`z-lab/Qwen3.8-27B-DFlash2`, also bundled in the `.ninfer`) is not a standalone small
model. It is a 5-layer block drafter that reads hidden states tapped from target layers
`[5, 19, 33, 47, 61]` and proposes a block of 8 tokens, with a top-k 16 selector. So it needs
access to the target's intermediate activations, which llama.cpp's draft-model path does not
provide.

## Agent steps

1. **Finish Path 2** with a validated GGUF and a baseline tok/s.
2. **Study the reference.** Read the DFlash2 implementation in Cinference (`src/models/qwen3_5`,
   proposal and drafter code) and the z-lab model card. Write a short spec: inputs, taps, block
   size, selector, acceptance rule.
3. **Write a PyTorch reference** of drafter + greedy verification on the bf16 model. Confirm
   ~4 accepted tokens/round on a few coding prompts. This is the oracle for the C++ work.
4. **Convert the drafter to GGUF.** Add a converter entry for the DFlash2 architecture (its own
   arch name), Q8 or Q4 weights.
5. **Expose target hidden states.** Add an option to llama.cpp's graph to keep the outputs of the
   five tap layers for the last verified positions, without copying the whole residual stream.
6. **Implement the drafter graph** in ggml from existing ops; compare its proposals against the
   PyTorch reference.
7. **Implement block verification** in `common/speculative` or a new example: run the target on
   the drafted block in one batch, accept the longest matching prefix, roll back GDN recurrent
   state and KV for rejected positions. GDN state rollback is the hard part; check how llama.cpp's
   Qwen3-Next support handles recurrent-state checkpoints.
8. **Validate exactness**: greedy output with DFlash2 must equal greedy output without it (modulo
   documented near-tie divergence).
9. **Benchmark** accepted tokens/round and tok/s against Path 2's baseline.
10. **Optional: upstream** the drafter and block-verification support to llama.cpp.

## Risks

- GDN recurrent-state rollback on rejection may need new kernels or extra state copies, eating
  into the speedup.
- Keeping llama.cpp changes rebasable on a fast-moving upstream.
