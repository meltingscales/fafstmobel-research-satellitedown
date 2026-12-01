# Path 2 — Rebuild as GGUF and run with llama.cpp

**Goal:** a working fafstmobel-equivalent model on this machine quickly, using stock tooling.

| | |
|---|---|
| Estimated tok/s | ~11–13 (Q4_K_M, ~16 GB weights); no speculative decoding |
| Estimated Claude cost | $20–80 |
| Wall time | 1–2 days (mostly downloads and conversion) |
| Disk | ~170 GB temporary (three bf16 checkpoints + output), ~16–30 GB final |

## Why a rebuild

The published `.ninfer` is already quantized to NVFP4/FP8 and only Cinference reads it. Converting
it directly would quantize twice. The model card documents a reproducible bf16 recipe instead.

## Agent steps

1. **Check architecture support.** Confirm the current llama.cpp release supports Qwen3.8's hybrid
   architecture (full attention + Gated DeltaNet, `Qwen3_5ForCausalLM`). Search
   `convert_hf_to_gguf.py` and `src/llama-arch.cpp`. If unsupported, stop: this path becomes an
   architecture port and should be re-estimated.
2. **Rebuild the bf16 weights** following the model's `PROVENANCE.md`:
   - Download `ukisai/Swift-Qwen3.8-27b`, `Qwen/Qwen3.8-27B` and the matching Huihui abliterated
     checkpoint named in `PROVENANCE.md`, each into its own directory.
   - Apply `result = (swift.float() + (huihui.float() - base.float())).to(bfloat16)` tensor by
     tensor, streaming so peak RAM stays low.
   - Verify exactly 70 tensors changed, all in layers 17–51, and compare against the stated
     max |Δ| = 2.83e-2 and mean |Δ| = 2.02e-4.
3. **Build llama.cpp** for this GPU: try both `-DGGML_VULKAN=ON` and
   `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151`, keep whichever is faster.
4. **Convert and quantize.** `convert_hf_to_gguf.py` to bf16 GGUF, then `llama-quantize` to
   `Q4_K_M` and `Q6_K`. Optionally use an importance matrix from a small calibration set.
5. **Validate.** Run the model card's checks (`17 × 19` = 323, small code prompt), a perplexity run
   on a fixed text, and a long-context recall test.
6. **Benchmark** with `llama-bench` at 1K/8K/32K prompts and record tok/s for each quant and
   backend in `results/`.
7. **Serve** with `llama-server` on `127.0.0.1` (OpenAI-compatible) and document client setup.
8. **Optional: stock speculation.** Try llama.cpp's built-in draft-model speculation with a small
   Qwen3.8 model if one exists with a matching tokenizer. Expect a modest gain (maybe 1.3–2×),
   below DFlash2.

## Notes

- Vision needs a separate `mmproj` GGUF if llama.cpp supports the Qwen3.8 vision tower.
- The abliteration delta changes model behaviour; review the upstream licenses (Swift Open
  License, Qwen, Apache-2.0) before redistributing any rebuilt weights.
