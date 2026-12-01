# Path 1 — Port Cinference to HIP, keep the exact artifact

**Goal:** run the published `fafstmobel.ninfer` unchanged on `gfx1151` with DFlash2, verify trees,
K8V4 KV cache and the OpenAI-compatible server.

| | |
|---|---|
| Estimated tok/s | ~40–50 typical (≈4 tokens/round), ~80–100 best case; ~11–13 without speculation |
| Estimated Claude cost | $1,500–4,000 (Opus 5.5 main, Fable 5.2 for hard kernels) |
| Wall time | 6–10 weeks with an agent doing most of the work; 3–4 months solo expert |
| Context | 262,144 tokens fits easily (≈80 GB unified memory left over) |

## Why it is feasible

- RDNA runs wave32, same width as an NVIDIA warp, so warp-level logic mostly carries over.
- Decode is bandwidth-bound, so the missing FP4/FP8 hardware matters little: weights are
  dequantized to FP16 in registers, and the math runs on FP16 WMMA.
- The engine already has independent numerical oracles to validate each kernel.

## What does not transfer

- ~160 inline PTX sites: `ldmatrix`, `mma.sync` (FP16, BF16, TF32, INT8, FP8, MXF4/NVFP4),
  `cp.async`, `cp.async.bulk.tensor` (TMA).
- Blackwell-specific tuning: SM sub-partition balancing, L2 evict-first and discard hints, warp
  specialization sized for 170 SMs. All kernels need retuning for 40 CUs and 64 KB LDS.
- `sm_120a` build presets, CUDA 13.4 toolkit pinning in the installer.

## Scope

In: dense `Qwen3_5` path, NVFP4/FP8/Q4/Q8 weight-only linears, GDN linear attention, K8V4 softmax
attention (prefill + verify), DFlash2 drafter, proposal head, verify trees, prompt lookup, CUDA
Graphs → HIP graphs, artifact loader, runtime, server.

Out at first: `Qwen3_5Moe`, MTP-10, vision (add later), CausalScoring.

## Agent steps

1. **Complete Path 0** and use its measured bandwidth as the performance target.
2. **Fork** `satellitedown/cinference` into a `hip` branch. Read `AGENTS.md` and
   `docs/maintainer/engine-architecture.md` first; keep its ownership boundaries.
3. **Build system.** Add a HIP CMake preset (`CMAKE_HIP_ARCHITECTURES=gfx1151`), build `.cu`
   files as HIP. Make the host-only libraries (`artifact`, `text`, `serve`, `product`) compile
   first; they should need little or no change.
4. **Mechanical API port.** Run `hipify-perl` over `src/`, then fix by hand: streams, events,
   graphs (`hipGraph*`), `cudaMemcpyAsync`, NVTX → roctx. Replace PDL (`src/core/pdl.cuh`) with
   no-ops.
5. **Primitives layer.** Write a small header of RDNA replacements: WMMA fragment load/store for
   `ldmatrix` + `mma.sync`, `__builtin_amdgcn_global_load_lds` or plain loads for `cp.async`,
   NVFP4/FP8/Q4/Q8 → FP16 dequant helpers. Unit-test each against host references.
6. **Port ops in dependency order**, validating each against its oracle before the next:
   1. `rmsnorm_rope`, `qk_rmsnorm_rope`, `kv_cache`
   2. `linear`, `linear_add`, `linear_pair`, `linear_swiglu`, `rmsnorm_swiglu_ffn` (small-T decode
      and verify widths first, then prefill)
   3. `gdn_input_proj`, `gdn_gating_proj`, `linear_attention`, `dynamic_grouped_conv`, GDN replay
      records
   4. `softmax_attention` (K8V4 decode, verify and prefill)
   5. `linear_topk`, `candidate_selector`, proposal head
7. **End-to-end greedy decode** without speculation. Compare token IDs against a reference
   transcript (generate one on a 5090, or a PyTorch reference of the bf16 model for the first
   ~64 tokens). Measure tok/s; target ≥ 70% of bandwidth limit.
8. **DFlash2.** Enable the drafter, verify trees and prompt lookup. Check accepted tokens per round
   on the model card's workloads is close to the 5090's ~4.0.
9. **Graphs.** Port decode/verify graph capture and reuse to HIP graphs; measure launch overhead
   with and without.
10. **Tune.** Profile with `rocprofv3`. Retune tile sizes, occupancy and LDS use per kernel for 40
    CUs. Priority: linears at verify width, GDN replay, verify attention.
11. **Serving.** Run the server smoke tests (`tools/smoke`) and the 256K recall check from the
    installer's `results/verification.json`.
12. **Installer.** Adapt `fafstmobel-cinference/setup.sh` for ROCm: detect `gfx1151`, skip the
    CUDA toolkit download, build with the HIP preset.
13. **Vision (optional).** Port the vision encoder ops last.
14. **Publish results** with the same benchmark methodology as the upstream README
    (`ninfer_bench`, greedy, 256 tokens, 8K/32K/131K prompts).

## Risks

- Verify-width compute (~860 GFLOP/round) at ~59 TFLOPS peak may cost more than estimated if
  WMMA utilization is low; this reduces the speculation speedup.
- Numerical differences in verification can change which drafts are accepted, lowering tokens per
  round.
- Upstream Cinference moves quickly; keep the port as a rebasable branch or accept divergence.

## Variant: Q4/Q8 re-export

Cinference's `qwen3_8_27b` groupwise recipe (`q4_g64_fp16` / `q8_g32_fp16`) uses integer formats
that map onto RDNA INT8/FP16 paths without FP8 emulation and read fewer bytes for attention than
FP8. It needs the bf16 fafstmobel weights, which are not published: rebuild them per Path 2
step 2, then run `python -m tools.convert` with that recipe. Possible gain ~10–15% tok/s; costs a
second artifact and quality re-validation.
