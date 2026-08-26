import triton
import triton.language as tl

# one program per token row
GRID_HINT = ["B"]


@triton.jit
def sgmv_expand(
    X_ptr,            # fp32 [B, R]
    lora_b_ptr,       # fp16/bf16 [L, Ho, R]
    indices_ptr,      # int32 [NR]
    token_nums_ptr,   # int32 [NR]
    y_in_ptr,         # fp16/bf16 [B, Ho]
    y_out_ptr,        # fp16/bf16 [B, Ho]
    B: tl.constexpr,
    R: tl.constexpr,
    Ho: tl.constexpr,
    L: tl.constexpr,
    NR: tl.constexpr,
    BLOCK_HO: tl.constexpr,
):
    pid = tl.program_id(0)

    # ---- map token row -> request via exclusive prefix sum of token_nums ----
    r_off = tl.arange(0, NR)
    cnts = tl.load(token_nums_ptr + r_off).to(tl.float32)      # [NR]
    idxs = tl.load(indices_ptr + r_off).to(tl.float32)         # [NR]
    tri = (r_off[None, :] < r_off[:, None]).to(tl.float32)     # [NR, NR]
    starts = tl.sum(tri * cnts[None, :], axis=1)               # [NR] exclusive prefix
    pf = pid.to(tl.float32)
    in_seg = (pf >= starts) & (pf < starts + cnts)
    sel = tl.max(tl.where(in_seg, idxs, -1.0), axis=0)         # scalar fp32
    lora_id = sel.to(tl.int32)
    safe_id = tl.maximum(lora_id, 0)
    skip_scale = tl.where(sel >= 0.0, 1.0, 0.0)

    # ---- fp32 shrink-output row ----
    r_idx = tl.arange(0, R)
    x = tl.load(X_ptr + pid * R + r_idx)                       # fp32 [R]

    base = safe_id * (Ho * R)
    for h0 in range(0, Ho, BLOCK_HO):
        ho = h0 + tl.arange(0, BLOCK_HO)
        ho_mask = ho < Ho
        w = tl.load(lora_b_ptr + base + ho[:, None] * R + r_idx[None, :],
                    mask=ho_mask[:, None], other=0.0)
        acc = tl.sum(w.to(tl.float32) * x[None, :], axis=1)    # fp32 [BLOCK_HO]
        yi = tl.load(y_in_ptr + pid * Ho + ho, mask=ho_mask, other=0.0).to(tl.float32)
        out = yi + acc * skip_scale
        tl.store(y_out_ptr + pid * Ho + ho, out.to(y_out_ptr.dtype.element_ty),
                 mask=ho_mask)
