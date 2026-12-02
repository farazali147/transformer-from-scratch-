# Transformer from Scratch — EN→FR Machine Translation

A full encoder-decoder transformer built entirely in PyTorch, trained on WMT14 English-to-French. No `nn.Transformer` wrapper — every layer is hand-rolled.

---

## Architecture

The model (`ScratchTransformer`) implements the original "Attention Is All You Need" structure with three modern improvements.

### Core Modules

**Positional Encoding**
Sinusoidal encoding added to scaled embeddings (`× √d_model`), stored as a non-trainable buffer. No learned positions.

**Multi-Head Attention**
Scaled dot-product attention with separate W_Q, W_K, W_V, W_O projections. Heads are split via reshape + transpose — no loop over heads.

```python
scores = (Q @ K.T) / sqrt(d_k)          # scale
scores = scores.masked_fill(~mask, -inf) # causal or padding mask
attn   = softmax(scores)
out    = W_o(attn @ V)
```

**Feed-Forward Block**
Two linear layers with optional **GeGLU** activation (`GELU(a) × b` from a gated split), replacing standard ReLU.

**Encoder Block**
Self-attention → FFN with residuals and layer norm.

**Decoder Block**
Masked self-attention → cross-attention (queries from decoder, keys/values from encoder) → FFN.

**Full Model**
```
src tokens → Embedding → PE → N × EncoderBlock → enc_out
tgt tokens → Embedding → PE → N × DecoderBlock(enc_out) → Linear → logits
```

### Modern Improvements over the Original Paper

| Feature | Original (2017) | This Model |
|---|---|---|
| Layer Norm placement | Post-LN | **Pre-LN** (more stable training) |
| FFN activation | ReLU | **GeGLU** (gated, smoother gradients) |
| Embedding weights | Independent | **Tied** (src embed = tgt embed = proj) |
| Regularization | Dropout | Dropout + **label smoothing 0.1** |

Pre-LN places `LayerNorm` before each sub-layer (inside the residual branch) rather than after. Weight tying shares the same 512×16000 matrix across both embedding tables and the output projection, reducing parameters and improving token-level coherence.

### Configuration (WIDE)

| Hyperparameter | Value |
|---|---|
| `d_model` | 512 |
| Attention heads `h` | 8 |
| FFN dim `d_ff` | 2048 |
| Layers `N` | 4 |
| Vocab size | 16,000 |
| Total parameters | 46M |
| Non-embedding parameters | 38M |

---

## Training Setup

- **Data**: 60,000 sentence pairs from WMT14 EN-FR (streamed, length-filtered to ≤100 BPE tokens)
- **Tokenizer**: SentencePiece BPE (16k vocab, trained on the same 60k pairs)
- **Optimizer**: AdamW (β₁=0.9, β₂=0.98) with Noam learning rate schedule (warmup 800 steps)
- **Gradient accumulation**: 4 steps → 8,000 effective tokens/step
- **Precision**: FP16 mixed precision with gradient scaling
- **Hardware**: NVIDIA Tesla T4, ~1.5 hours (14 epochs)

---

## Results

Evaluated on **newstest2014** (3,003 sentences), the standard WMT14 EN-FR test set.

### Test Scores

| System | BLEU | chrF | Notes |
|---|---|---|---|
| **Scratch (greedy)** | **10.23** | **37.27** | All 3,003 test sentences |
| **Scratch (beam=4)** | **11.12** | **36.71** | First 500 sentences |
| opus-mt-en-fr (baseline) | 39.45 | 64.54 | 75M params, fully pretrained |

95% bootstrap CI for greedy: **[9.86, 10.59]**

### Training Curve

The model learns rapidly — dev BLEU rises from 0.14 → 14.75 over 14 epochs, with the peak at epoch 8:

| Epoch | Train Loss | Dev BLEU |
|---|---|---|
| 1 | 7.70 | 0.14 |
| 3 | 4.61 | 5.60 |
| 5 | 3.62 | 12.86 |
| 8 | 2.82 | **14.75** ← best |
| 14 | 2.06 | 12.62 |

### BLEU by Sentence Length

| Length bucket | Count | BLEU | chrF |
|---|---|---|---|
| Short (≤15 tokens) | 505 | 7.66 | 33.09 |
| Medium (16–35 tokens) | 1,431 | 11.02 | 37.21 |
| Long (>35 tokens) | 1,067 | 9.96 | 37.80 |

Medium-length sentences score highest in BLEU; longer sentences show stronger chrF, indicating fluent partial matches even on complex inputs.

### Latency (Tesla T4, FP16)

| Batch size | ms / sentence |
|---|---|
| 1 | 377 ms |
| 32 | 39 ms |

### Sample Translations

| Source (EN) | Reference (FR) | Model Output |
|---|---|---|
| "The concept is not a universal hit." | "Le concept n'est pas un succès universel." | "Le concept ne constitue pas un homme." |
| "Thousands of motorists have already taken the black boxes…" | "Des milliers d'automobilistes ont déjà embarqué ces boîtes noires…" | "Des Théennes ont déjà suivi les nodes…" |

---

## Repository Structure

```
transformer.ipynb   # Full pipeline: data → tokenizer → model → training → eval
best.pt             # Best model weights (dev BLEU = 14.75)
tokenizer.json      # Trained SentencePiece BPE tokenizer
results.json        # Full evaluation results
```

---

## Key Design Decisions

**Why Pre-LN?** Post-LN gradients vanish at initialization in deep stacks. Pre-LN normalizes before each sub-layer, keeping gradient magnitudes well-behaved without warmup-sensitive tuning.

**Why GeGLU?** The gating mechanism (`GELU(a) × b`) lets the network learn which FFN activations to suppress per-token, consistently outperforming ReLU in NLP tasks (Noam Shazeer, 2020).

**Why weight tying?** With a shared vocabulary, the embedding that maps token 42 to a vector and the output projection that scores token 42 are logically the same operation. Tying them halves the embedding parameter count and regularizes the output distribution.
