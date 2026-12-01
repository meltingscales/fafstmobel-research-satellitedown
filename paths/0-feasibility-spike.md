# Path 0 — Feasibility spike

**Goal:** replace the estimates in the README with measurements before committing to a large port.

| | |
|---|---|
| Estimated Claude cost | $30–100 |
| Wall time | 1–2 days |
| Output | measured bandwidth, one linear kernel and one GDN kernel running and correct on `gfx1151` |

## Agent steps

1. **Record the environment.** Capture `rocminfo`, `hipcc --version`, `/opt/rocm/.info/version`,
   kernel version and `free -g` into `results/environment.txt`.
2. **Measure bandwidth.** Port `cinference/tools/hbm_bandwidth_probe.cu` to HIP (`hipify-perl`,
   then fix by hand). Build with `hipcc --offload-arch=gfx1151 -O3`. Record read, write and copy
   bandwidth for buffers from 64 MB to 16 GB. Expected ~200–220 GB/s read.
3. **Set the GPU memory budget.** Check how much memory the GPU can map (BIOS UMA setting,
   `amdgpu.gttsize` / `ttm.pages_limit` kernel parameters). The full model plus 256K KV needs about
   30 GB; confirm a 32 GB allocation succeeds.
4. **Port one weight-only linear kernel.** Take Cinference's small-token NVFP4 linear path
   (`src/ops/linear`). Write a HIP version that dequantizes NVFP4 (E2M1 values, E4M3 group-16
   scales) to FP16 in registers and uses RDNA 3.5 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`).
   Compare against a NumPy reference on random weights; require max relative error < 1e-2.
5. **Benchmark it** at T = 1, 8 and 16 tokens on a 5120 × 17408 matrix. Report achieved GB/s as a
   fraction of step 2's bandwidth.
6. **Port one GDN kernel.** Port the single-token Gated DeltaNet recurrence from
   `src/ops/linear_attention`. Validate against the repository's oracle or a PyTorch reference.
7. **Write `results/spike.md`** with measured numbers and recompute the README throughput table:
   bytes per pass ÷ measured bandwidth, plus measured verify-width cost.
8. **Decide.** If the linear kernel reaches ≥ 70% of measured bandwidth, Path 1 and Path 3 are
   viable as estimated. If it stays below 50%, revise the estimates downward before proceeding.

## Acceptance

- Bandwidth number measured, not assumed.
- Both kernels match references.
- README estimates updated from measurements.
