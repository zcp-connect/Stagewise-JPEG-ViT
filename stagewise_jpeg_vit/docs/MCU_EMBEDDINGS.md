# MCU Byte Embedding Implementations

This branch studies how to encode each JPEG MCU byte payload into one ViT patch token.

## Shared Interface

All MCU embedding variants consume the same input:

```text
payload_bytes: [B, 196, Lmax] uint8   (default Lmax = 320)
byte_mask:     [B, 196, Lmax] bool
```

and output:

```text
mcu_tokens:    [B, 196, E]
```

where `196 = 14 × 14` is the image-level MCU token count, `Lmax` (default `320`) is the maximum byte payload length per MCU, and `E` is the ViT embedding size. The ViT encoder therefore always sees `196` tokens, so its attention map size remains `[B, heads, 196, 196]`.

Padding is represented with a dedicated token id:

```python
nn.Embedding(257, inner_dim, padding_idx=256)
```

`0..255` are valid JPEG byte values; `256` is reserved for padding. This avoids mixing real `0x00` bytes with padded positions.

## `embed_type=2`: `PatchEmbedding_MCU_DiscreteMean`

Location: `models/plainvit.py`

Purpose: test whether treating bytes as discrete symbols is useful even without modeling byte order.

Pipeline:

```text
[B,196,Lmax] uint8
→ replace invalid positions with PAD=256
→ Embedding(257, 64)
→ masked mean over the Lmax byte positions
→ LayerNorm
→ Linear(64, E)
→ fixed 2D sin-cos spatial PE
→ [B,196,E]
```

Interpretation:

- Bag-of-bytes baseline.
- No intra-MCU positional encoding.
- Cleanly isolates the effect of discrete lookup embedding.

## `embed_type=3`: `PatchEmbedding_MCU_DiscreteConv`

Location: `models/plainvit.py`

Purpose: test whether local order/context in the JPEG byte stream is useful.

Pipeline:

```text
[B,196,Lmax] uint8
→ replace invalid positions with PAD=256
→ Embedding(257, D)
→ fixed 1D intra-MCU sin-cos PE
→ padding mask
→ Conv1d(D, D, kernel=3, stride=2)
→ GELU
→ Conv1d(D, D, kernel=3, stride=1)
→ GELU
→ downsample byte mask with max_pool1d
→ masked mean pooling
→ LayerNorm
→ Linear(D, E)
→ fixed 2D sin-cos spatial PE
→ [B,196,E]
```

Implementation note:

- The width `D` is set by `--numeric_feature_dim` (default 64; the `raw_conv` row of `scripts/reproduce_paper.sh` uses 128, as for RLE and Huffman events). The first layer uses `stride=2`, reducing activation memory while preserving local byte context modeling.

## `embed_type=4`: `PatchEmbedding_MCU_BitVectorConv`

Location: `models/plainvit.py`

Purpose: test whether JPEG payload bytes are better represented by their bit patterns rather than byte ids.

Pipeline:

```text
[B,196,Lmax] uint8
→ expand each byte to MSB-first 8-bit vector
→ Linear(8, 32)
→ fixed 1D intra-MCU sin-cos PE
→ padding mask
→ Conv1d(32, 32, kernel=3, stride=2)
→ GELU
→ Conv1d(32, 32, kernel=3, stride=1)
→ GELU
→ downsample byte mask with max_pool1d
→ masked mean pooling
→ LayerNorm
→ Linear(32, E)
→ fixed 2D sin-cos spatial PE
→ [B,196,E]
```

Bit expansion is MSB-first:

```python
bits = ((payload_bytes.unsqueeze(-1) >> torch.arange(7, -1, -1)) & 1)
```
