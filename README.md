# fafstmobel on AMD Strix Halo — research notes

Can [satellitedown/fafstmobel](https://huggingface.co/satellitedown/fafstmobel) (a Qwen3.8-27B
derivative with DFlash2 speculative decoding, served by
[Cinference](https://github.com/satellitedown/cinference)) run fast on an AMD Ryzen AI MAX+ 395
with Radeon 8060S graphics instead of an RTX 5090? This repository compares the possible paths,
with estimated cost, estimated throughput, and the steps an AI coding agent would take for each.

All numbers below are **estimates**, not measurements, unless stated otherwise. Path 0 exists to
replace them with measurements.

## Original satellitedown repositories

This is independent research about satellitedown's work; the originals are:

- **Model:** [satellitedown/fafstmobel](https://huggingface.co/satellitedown/fafstmobel) (Hugging Face) — the `.ninfer` artifact, model card and provenance.
- **Engine:** [satellitedown/cinference](https://github.com/satellitedown/cinference) — the C++/CUDA inference engine (fork of [Neroued/ninfer](https://github.com/Neroued/ninfer)).
- **Installer:** [satellitedown/fafstmobel-cinference](https://github.com/satellitedown/fafstmobel-cinference) — one-menu setup, serving profile and verification record.

## TL;DR

- The RTX 5090 headline numbers (300–900 tok/s) are **not reachable** on this hardware. Decode is
  memory-bandwidth bound, and the 8060S has roughly 1/8 of the 5090's bandwidth.
- Realistic target with DFlash2 ported: **~40–50 tok/s typical, ~80–100 tok/s best case**.
- Without speculative decoding: **~11–13 tok/s**.
- Fastest way to *a* working model: Path 2 (rebuild as GGUF, llama.cpp). Fastest *working fast*
  model: Path 1 or Path 3.

## Target hardware

| | RTX 5090 (reference) | This machine |
|---|---|---|
| GPU | Blackwell `sm_120a` | Radeon 8060S, RDNA 3.5, `gfx1151`, 40 CUs |
| Memory | 32 GB GDDR7 | 128 GB LPDDR5X-8000 unified (~96–120 GB GPU-addressable) |
| Bandwidth | 1,792 GB/s | 256 GB/s theoretical, ~210 GB/s expected in practice |
| Low-precision matrix units | FP4 (NVFP4/MXF4), FP8, FP16, INT8 | FP16/BF16, INT8, INT4 WMMA — **no FP8, no FP4** |
| Peak FP16 matrix | ~400+ TFLOPS dense | ~59 TFLOPS |
| Software | CUDA 13.4 | ROCm 10.1, HIP 7.16 (verified present) |

## The model

- Only artifact published: `fafstmobel.ninfer`, 22.9 GB, NInfer v3 format. **Only Cinference loads it.**
- Text model: 64 layers, hidden 5120, vocab 248,320; 16 full-attention + 48 linear-attention
  (Gated DeltaNet) layers.
- Weights: 168 NVFP4 matrices (MLP), 233 FP8 per-channel matrices (attention, GDN projections,
  output head, MLP layers 56–63). Vision, MTP, DFlash2 drafter (Q4/Q8) bundled.
- Reproducible build: Swift-Qwen3.8-27B + Huihui's abliteration delta on 70 tensors (layers 17–51),
  documented in the model's `PROVENANCE.md`.
- Measured on the 5090 (model card): **~4.0 accepted tokens per DFlash2 round** on thinking-mode
  coding requests. The 900 tok/s figure is a benchmark corpus with prompt lookup.

## Why the 5090 is so much faster

Generating text is mostly **reading weights from memory**, not doing math. To produce one token,
the GPU must stream all ~17 GB of active weights through its compute units once.

1. **Bandwidth sets the speed limit.** The 5090 reads memory at ~1,792 GB/s; the 8060S at
   ~210–256 GB/s. That alone is a ~7–8× gap: ~100 vs ~12 full passes over the weights per second.
2. **Speculative decoding multiplies, it does not replace.** DFlash2 drafts ~15 tokens cheaply,
   then the big model checks them all in *one* pass. If ~4 are accepted, one weight read yields
   ~4 tokens. Both machines get this multiplier — so it scales ~100 passes/s to ~300–500 tok/s on
   the 5090, and ~12 passes/s to ~40–50 tok/s here.
3. **Checking 16 tokens at once needs compute too.** The 5090 has FP4/FP8 tensor cores with
   ~400+ TFLOPS, so the verify pass stays almost free. The 8060S has ~59 TFLOPS FP16 and no FP4/FP8
   hardware, so long verify rounds start to cost real time on top of memory reads.
4. **The engine is hand-tuned for the 5090.** Cinference's kernels use Blackwell-only
   instructions and cache tricks. Ported code starts untuned.
5. **"1000 tok/s" is a best case even on the 5090.** The highest measured figure (894.9 tok/s) is
   a repetitive benchmark corpus with prompt lookup, where ~9 drafted tokens are accepted per
   round. Ordinary chat measured ~300–575 tok/s.

What this machine has instead is **memory capacity**: 128 GB unified versus 32 GB, so full 256K
context, vision and large models fit with room to spare.

## Throughput model

Decode reads every active weight once per forward pass. Estimated bytes per pass:

- NVFP4 MLP, ~17.5B params at ~4.5 bits ≈ 9.8 GB
- FP8 attention / GDN / head, ~8B params at 8 bits ≈ 8 GB
- **≈ 17 GB per pass** → 210 GB/s ÷ 17 GB ≈ **12 tok/s** without speculation.

A DFlash2 verify round (up to 16 tokens) costs about one weight pass plus compute
(~860 GFLOP per round, ~15–30 ms at realistic utilization) → ~85–95 ms per round.

| Accepted tokens per round | Estimated tok/s |
|---|---|
| 1 (no speculation) | 11–13 |
| 4 (typical chat / coding, measured on 5090) | 40–50 |
| 8–9 (repetitive text, prompt lookup) | 80–100 |

## Paths

| Path | Result | Est. tok/s (typical / best) | Est. Claude API cost | Est. wall time | Keeps DFlash2 |
|---|---|---|---|---|---|
| [0. Feasibility spike](paths/0-feasibility-spike.md) | measured bandwidth + 2 kernels on `gfx1151` | n/a | $30–100 | 1–2 days | n/a |
| [1. Port Cinference to HIP](paths/1-cinference-hip-port.md) | exact `.ninfer` artifact, full engine | 40–50 / 80–100 | $1,500–4,000 | 6–10 weeks | yes |
| [2. Rebuild as GGUF + llama.cpp](paths/2-gguf-llamacpp.md) | same weights, stock llama.cpp | 11–13 / 13 | $20–80 | 1–2 days | no |
| [3. Path 2 + DFlash2 in llama.cpp](paths/3-llamacpp-dflash2.md) | GGUF model + ported drafter | 30–45 / 60–80 | $600–2,000 | 3–6 weeks | yes (reimplemented) |

Recommended order: **Path 0 and Path 2 in parallel**, then choose Path 1 or Path 3 from the
measured numbers.

### Choosing between Path 1 and Path 3

- **Path 1** keeps the exact artifact, Cinference's verify trees, K8V4 cache, prompt lookup and
  serving stack. Larger port (≈53.5K lines CUDA, ≈94K lines C++), but the design is already proven.
- **Path 3** builds on llama.cpp's existing Vulkan/ROCm kernels, which are already tuned for
  RDNA. Less code to write, but DFlash2 must be reimplemented and matched against the reference,
  and llama.cpp's speculation framework is simpler (likely fewer accepted tokens per round).

## Cost assumptions

Claude API list prices (per million tokens, input / output / cache read):
Opus 5.5 $4 / $20 / $0.20; Fable 5.2 $8 / $40 / $0.20.

Estimates assume an agentic workflow dominated by cached reads of the codebase, with Opus 5.5 as
the main model and Fable 5.2 used for the hardest kernel and numerical-debugging work. On a Claude
Code subscription, usage limits rather than dollars are the constraint. Ranges are order of
magnitude.

## Related notes

- [Local AI speed outlook](notes/local-ai-speed-outlook.md): which hardware has both large memory
  and high bandwidth, what it would take to run a coding MoE at 1000 tok/s, and whether to wait.

## Open questions

- Does llama.cpp support the Qwen3.8 hybrid (full + Gated DeltaNet) architecture? (Path 2/3)
- Actual achievable bandwidth on this board with ROCm 10.1? (Path 0)
- DFlash2 acceptance rate is a property of the model and drafter, so ~4 tokens/round should carry
  over — but only if verification numerics match closely.

## Sources

- Model: <https://huggingface.co/satellitedown/fafstmobel>
- Engine: <https://github.com/satellitedown/cinference> (fork of <https://github.com/Neroued/ninfer>)
- Installer: <https://github.com/satellitedown/fafstmobel-cinference>
