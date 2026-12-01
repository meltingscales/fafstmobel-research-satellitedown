# Local AI speed outlook: VRAM, bandwidth and 1000 tok/s

Notes from a conversation on 2026-12-01 about whether any hardware gives both large memory and
very high decode speed, which coding models could reach 1000 tok/s, and whether it is worth
waiting for hardware to catch up.

All throughput numbers are **upper bounds from bandwidth arithmetic**, not measurements. Hardware
bandwidth figures were not freshly verified; model specs come from blogs and aggregators (see
Sources) and should be checked against official model cards.

## The rule that decides everything

At batch size 1, every generated token reads all *active* weights from memory once:

```
tok/s ≈ memory bandwidth ÷ bytes of weights read per token
```

Real kernels reach roughly 60–70% of peak bandwidth, and KV-cache reads add more, so halve the
upper bound for a realistic figure.

## Is there a card with both big VRAM and extreme bandwidth?

Not one that can run a 32 GB dense model at 1000 tok/s: that needs about 32 TB/s.

| Card | Memory | Bandwidth | Ceiling on a 32 GB dense model |
|---|---|---|---|
| Strix Halo (this machine) | 128 GB unified | ~256 GB/s | ~8 tok/s (realistic ~5–6) |
| RTX 5090 | 32 GB | ~1.8 TB/s | ~56 tok/s; does not fit with KV cache |
| RTX PRO 6000 Blackwell | 96 GB | ~1.8 TB/s | ~56 tok/s, and it fits |
| B200 / B300, MI355X | 180–288 GB HBM | ~8 TB/s | ~250 tok/s |
| Rubin (HBM4) | ~288 GB | ~13–22 TB/s (claimed) | ~400–700 tok/s, datacenter only |

The closest purchasable "Strix Halo capacity plus 5090 bandwidth" is the RTX PRO 6000 Blackwell
(roughly $8–9k, unverified). Beyond that are $30k+ datacenter HBM parts.

Ways people actually get 1000+ tok/s:

- **MoE models.** Only active experts are read per token. Strix Halo's 128 GB suits MoE: it holds
  a large total model while only the small active slice costs bandwidth.
- **Speculative decoding / MTP.** A draft proposes tokens and the big model verifies several in one
  pass; typically 2–3×.
- **Batching.** Many streams share each weight read. Aggregate throughput rises; a single stream
  does not.
- **Tensor parallelism.** Splitting across GPUs adds bandwidth, but inter-GPU communication limits
  single-stream gains.
- **SRAM chips (Cerebras, Groq).** Weights live in on-chip SRAM at tens to hundreds of TB/s;
  rentable via API only.

## Which coding MoE could reach 1000 tok/s, and on what?

Bandwidth for 1000 tok/s ≈ active params × bytes/param × 1000. Q4 ≈ 0.56 bytes/param, FP8 = 1.
Treat these as floors; roughly double for real hardware.

| Model (total / active, per sources) | Weights at Q4 | Needed for 1000 tok/s (Q4 / FP8) | Hardware |
|---|---|---|---|
| Qwen3-Coder-Next (80B / ~3B) | ~45 GB | ~1.7 / 3 TB/s | One RTX PRO 6000: ~500–700 raw, ~1000 plausible with MTP. One B200 easily. |
| Laguna S 2.1 (118B / 8B) | ~66 GB | ~4.5 / 8 TB/s | One B200 / B300 / MI355X; borderline at Q4. |
| MiniMax M3 (428B / ~23B) | ~240 GB | ~13 / 23 TB/s | 4–8× B200 with tensor parallelism plus speculative decoding. |
| GLM-5.2 (744B / ~40B) | ~420 GB | ~22 / 40 TB/s | 8× B200/B300 node; real single stream a few hundred tok/s; needs speculation for 1000. |
| DeepSeek V4 Pro (1.6T / ~49B) | ~900 GB | ~27 / 49 TB/s | Too big for 8× B200 at FP8; FP4 or a GB300 NVL72 rack. |

Caveats:

- **Very small active sizes stop being bandwidth bound.** Kernel launches, expert routing and
  sampling dominate. A 5090 on 30B-A3B-class models measures around 200+ tok/s, well under the
  bandwidth math. Single-stream 1000 needs speculative decoding or MTP, not just a faster card.
- **Tensor parallelism has a ceiling.** Big-MoE providers on 8-GPU nodes typically serve
  100–300 tok/s per user; their headline numbers are batched aggregates.
- **Real 1000–2000+ tok/s per user on large coders today means SRAM hardware**, rented, not bought.
- **On this Strix Halo**, Qwen3-Coder-Next fits easily: ~150 tok/s ceiling, ~40–60 tok/s expected.

Kimi K2.x / K3 figures conflicted between sources and were left out.

## Is it reasonable to wait a few years?

Partly.

Likely to arrive:

- **Software gains outpace hardware.** Speculative decoding, MTP heads, FP4 quantization and
  better MoE kernels each give 1.5–3× and stack. Diffusion language models, which decode many
  tokens in parallel, already show 1000+ tok/s demos; if they mature for code, the
  one-weight-read-per-token limit stops being the hard ceiling.
- **Small models keep getting smarter.** ~3B-active coders now beat the 70B dense models of two
  years ago, so fast local inference gets easier on existing hardware.
- **Unified-memory machines should get faster memory.** Next generations are expected to move to
  LPDDR6 and wider buses, perhaps 1.5–2× today's bandwidth (expectation, not a confirmed spec).
- **Realistic in 1–3 years:** a coder about as good as today's top open models at several hundred
  tok/s on a ~$3–5k local machine; 1000 with speculation seems likely.

Unlikely to change much:

- **Bandwidth grows slowly.** Consumer GDDR improves roughly 1.3–1.5× per ~2-year generation.
  HBM grows faster but stays in datacenter parts.
- **Consumer VRAM stays small by design.** Large memory is kept on workstation and datacenter cards.
- **The frontier moves too.** Top open models keep growing (1–3T total). The *current best* model
  at 1000 tok/s locally will likely stay out of reach; *today's best* at that speed is what waiting
  buys.

Practical take:

- Don't spend datacenter money now chasing 1000 tok/s; price per unit of bandwidth will fall.
- Use the Strix Halo for large-memory MoE models (for example Qwen3-Coder-Next at 40–60 tok/s).
- Rent speed per token from Cerebras or Groq when needed.
- Re-check at the next GPU/APU generation; the likeliest big jump is software (a good diffusion
  coder, or strong built-in speculation).

The [Hopecore tracker](https://github.com/meltingscales/hopecore) watches these trends monthly.

## Sources

- [5 Best Open-Weight Coding Models for Developers in 2026](https://codeconductor.ai/blog/open-weight-coding-models/) (codeconductor.ai)
- [Top 5 Open Weight Models That Matter to Developers in 2026](https://cline.bot/blog/best-open-weight-models-that-matter-in-2026) (Cline)
- [Best Open Weight LLMs in July 2026](https://medium.com/@techlatest.net/best-open-weight-llms-in-july-2026-tested-compared-9f919423b37d) (Medium)
- [Best LLM for Coding in 2026: 9 Models Ranked](https://www.datacamp.com/blog/best-llm-for-coding) (DataCamp)
- [Kimi (chatbot)](https://en.wikipedia.org/wiki/Kimi_(chatbot)) (Wikipedia)
