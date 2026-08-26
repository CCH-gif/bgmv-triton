import triton
import triton.language as tl

# Grid: one Triton program per token row of X (b in [0, B)).
GRID_HINT = ["B"]

# H block used for the reduction over the hidden dim (H in {1024,2048,5120} -> divisible).
_BLOCK_H: tl.constexpr = 128


@triton.jit
def sgmv_shrink_kernel(
    X,            # [B, H]    fp16/bf16 activations, one row per token
    lora_a,       # [L, R, H] fp16/bf16 LoRA A weights (H contiguous)
    indices,      # [NR] int32, LoRA index per request (-1 => skip whole request)
    token_nums,   # [NR] int32, token count per request (sum == B)
    y,            # [B, R] fp32 output
    scale: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    L: tl.constexpr,
    NR: tl.constexpr,
):
    pid = tl.program_id(0)

    # ---- token row -> request mapping (prefix sum of token_nums), NR is a power of 2 (1,2,4,8) ----
    offs_nr = tl.arange(0, NR)
    cnt = tl.load(token_nums + offs_nr).to(tl.int32)          # [NR]
    idxs = tl.load(indices + offs_nr).to(tl.int32)            # [NR]

    lower = offs_nr[None, :] < offs_nr[:, None]               # [NR,NR] strictly-lower triangle
    start = tl.sum(tl.where(lower, cnt[None, :], 0), axis=1)  # exclusive prefix sum, [NR]
    end = start + cnt

    in_seg = (pid >= start) & (pid < end)                     # exactly one True
    idx = tl.sum(tl.where(in_seg, idxs, 0), axis=0)           # scalar LoRA index (-1 => skip)

    keep = tl.where(idx >= 0, 1.0, 0.0)                       # scalar fp32 gate
    idx_safe = tl.maximum(idx, 0)                             # keep all loads in bounds

    offs_r = tl.arange(0, R)
    acc = tl.zeros([R], dtype=tl.float32)

    a_base = idx_safe * (R * H)
    x_base = pid * H

    for h0 in range(0, H, _BLOCK_H):
        offs_h = h0 + tl.arange(0, _BLOCK_H)
        hmask = offs_h < H
        x_blk = tl.load(X + x_base + offs_h, mask=hmask, other=0.0).to(tl.float32)   # [BH]
        a_blk = tl.load(
            lora_a + a_base + offs_r[:, None] * H + offs_h[None, :],
            mask=hmask[None, :],
            other=0.0,
        ).to(tl.float32)                                                             # [R, BH]
        acc += tl.sum(a_blk * x_blk[None, :], axis=1)

    out = acc * scale * keep
    tl.store(y + pid * R + offs_r, out)
