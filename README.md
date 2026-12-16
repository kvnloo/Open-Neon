## Open-Neon

A single-file PyTorch implementation of an open, research-oriented **Gemini 4 Neon**-inspired architecture, combining a **Sparse Mixture-of-Experts** backbone with **Gemma 4's hybrid attention**, **Attention Residuals (AttnRes)**, and **Gemma 4's Multi-Token Prediction (MTP) drafter**.

```
                         ┌──────────────────────────────────────────┐
                         │           Block / Full AttnRes           │
                         │  h_l = Σ_i softmax(w_lᵀ RMSNorm(v_i)) v_i│
                         └────────────────────┬─────────────────────┘
                                              │
Token IDs ──► Embed(×√d) ──► [ Gemma 4 Hybrid Attention (5:1 Local/Global) ] ──► [ Sparse MoE (Top-k + Shared) ] ──► Final Norm ──► LM Head
                                              │                                                                            │
                                      Main Model KVs ──────────────────────────────────────────────────────────┐           │ h_t
                                                                                                               ▼           ▼
                                                                                                    ┌────────────────────────────────┐
                                                                                                    │   Gemma 4 MTP Drafter (4L)     │
                                                                                                    │ 3 Local + 1 Global + Cross-KV  │
                                                                                                    │  Optional Clustered Top-k Head │
                                                                                                    └───────────────┬────────────────┘
                                                                                                                    ▼
                                                                                                         Drafted Tokens (t+2 .. t+k)
```

---

### Architecture

- **Gemma 4 Hybrid Attention** — Interleaves local sliding-window attention and global full attention at a `5:1` ratio (with the final layer always global). Local layers use standard RoPE (`θ = 10,000`); global layers use **Proportional RoPE (`p-RoPE`, `θ = 1,000,000`, `p = 0.25`)** with a NoPE tail, **QK-Norm** (`q_norm`, `k_norm`, scale-free `v_norm`) with unity attention scaling, **K=V sharing** on global layers, and sandwich `RMSNorm`.
- **Sparse Mixture-of-Experts (MoE)** — Top-`k` routed GeGLU experts (default `128` experts, `8` active per token) paired with an always-active shared GeGLU expert and Switch-style load-balancing auxiliary loss.
- **Attention Residuals (AttnRes)** — Replaces fixed unit-weight residual accumulation with depth-wise softmax attention over preceding representations using learned per-sublayer pseudo-queries (`w_l`). Supports both **Block AttnRes** (`O(N·d)` memory) and **Full AttnRes** (`O(L·d)` memory).
- **Gemma 4 MTP Drafter** — 4-layer Transformer (`3` local + `1` global) with a separate token embedder that fuses the main model's last-layer hidden states with token embeddings and **cross-attends directly to the main model's KV cache** (zero MTP prefill, arbitrary draft length). Includes optional **Efficient Clustered Top-K Decoding** (`d × 262k → d × 4096`).
- **Optional Unified Encoder-Free Multimodality (Gemma 4 12B Unified)** — Enabled via `use_multimodal=True`. Drops separate vision and audio encoders entirely: projects raw `48×48` RGB image patches (with factorized 2D X/Y positional lookup embeddings) and raw `16 kHz` `40 ms` audio waveform frames directly into the decoder's embedding space. Supports both automatic prefix fusion and in-place placeholder token splicing (`image_token_id` / `audio_token_id`).

---

### Install

Only PyTorch is required.

```bash
pip install torch
```

---

### Usage

#### Forward & Training Loss (LM + MoE Aux + MTP)

```python
import torch
from open_neon import OpenNeon, NeonConfig

config = NeonConfig.small()  # or NeonConfig() for full 26B-A4B scale
model = OpenNeon(config)

x = torch.randint(0, config.vocab_size, (2, 32))
y = torch.randint(0, config.vocab_size, (2, 32))

out = model(x, targets=y)
out.loss.backward()

print(out.logits.shape)      # (2, 32, 8192)
print(out.mtp_logits.shape)  # (2, 31, 8192)
```

#### Optional Encoder-Free Multimodal Pass (Images + Audio)

```python
config = NeonConfig.small()
config.use_multimodal = True

model = OpenNeon(config)
input_ids = torch.randint(0, config.vocab_size, (2, 32))
images = torch.randn(2, 3, 64, 64)   # raw RGB image patches
audio = torch.randn(2, 3200)          # raw 16 kHz waveform (200ms -> 5 x 40ms frames)

out = model(input_ids, images=images, audio=audio)
print(out.logits.shape)  # (2, 53, 8192) -> 16 image + 5 audio + 32 text tokens
```

#### Speculative Drafting with Efficient Clustered Top-K MTP Decoding

```python
config = NeonConfig.small()
config.mtp_use_clustered_head = True

model = OpenNeon(config).eval()
prompt = torch.randint(0, config.vocab_size, (1, 64))

first_token, draft_tokens = model.speculative_draft(prompt, draft_len=5)
print(first_token.shape)   # (1, 1)
print(draft_tokens.shape)  # (1, 5)
```

Run the included end-to-end example:

```bash
python example.py
```

---

---

### What We Know About Gemini 4 Neon

Google DeepMind does not disclose exact parameter counts, layer depths, or active expert ratios for **Gemini 4 Neon** (`gemini-4-neon`, Nov 2026). Open-Neon synthesizes confirmed primary-source disclosures with architectural inferences from Neon's serving behavior and Google's open **Gemma 4** research:

- **Lineage (`Argon → Carbon → Neon`)** — Documented as a latency- and efficiency-optimized adaptation of Gemini 4 Carbon (itself built on the base Gemini 4 Argon Sparse-MoE pre-train), sharing the same March 2026 knowledge cutoff and unified 1M-token KV window (64K sync / segmented long-decode) [[Gemini 4 Neon Docs](https://ai.google.dev/docs/models/gemini-4-neon), [DeepMind Model Cards](https://deepmind.google/discover/model-cards/)].
- **Sparse MoE & ~2× Throughput** — Inherited Sparse MoE backbone; Neon matches Carbon at `high` thinking (~2× faster, 25% lower token pricing) and adds an `xhigh` tier via rubric-based RL trajectory compression, pointing to leaner active-parameter routing and/or speculative decoding — modeled here with Gemma 4's `SparseMoE` and cross-KV `MTPDrafter` [[Gemma 4 Technical Report §2.6](https://arxiv.org/html/2607.02770v1)].
- **Native Early-Fusion Multimodality** — Processes text, code, images, audio, and video in a single unified token stream rather than late-stage bolted encoders — modeled here via optional encoder-free raw patch/waveform projection [[Gemma 4 Unified Multimodal (12B)](https://huggingface.co/blog/gemma4#unified-multimodal-12b)].
- **Serving & Multi-Agent Clues** — Implicit-only prefix caching (≥ 4K tokens, 95% cache-hit discount), locked sampling pipelines (`temperature`/`top_p` fixed), and an identical wire protocol across Neon, Hydrogen, and Carbon for hierarchical subagent routing.
- **Depth Stability** — Replaces static residual addition with depth-wise softmax attention over preceding layer/block representations [[Attention Residuals, arXiv:2603.15031](https://arxiv.org/abs/2603.15031)].

---

### Citations

```bibtex
@article{gemma42026,
  title   = {Gemma 4 Technical Report},
  author  = {Gemma Team, Google DeepMind},
  journal = {arXiv preprint arXiv:2607.02770},
  year    = {2026}
}
```

```bibtex
@article{kimi2026attnres,
  title   = {Attention Residuals},
  author  = {Kimi Team, Moonshot AI},
  journal = {arXiv preprint arXiv:2603.15031},
  year    = {2026}
}
```
