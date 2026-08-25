import triton
import triton.language as tl

GRID_HINT = ["B"]


@triton.jit
def bgmv_expand(
    y_ptr,
    lora_b_ptr,
    indices_ptr,
    y_in_ptr,
    y_out_ptr,
    B: tl.constexpr,
    R: tl.constexpr,
    Ho: tl.constexpr,
    L: tl.constexpr,
    BLOCK_HO: tl.constexpr,
):
    b = tl.program_id(0)

    idx = tl.load(indices_ptr + b)
    safe_idx = tl.minimum(tl.maximum(idx, 0), L - 1)

    r_offs = tl.arange(0, R)
    y_row = tl.load(y_ptr + b * R + r_offs)  # [R] fp32

    for ho_start in range(0, Ho, BLOCK_HO):
        ho_offs = ho_start + tl.arange(0, BLOCK_HO)
        ho_mask = ho_offs < Ho

        lora_offs = safe_idx * (Ho * R) + ho_offs[:, None] * R + r_offs[None, :]
        lora_vals = tl.load(lora_b_ptr + lora_offs, mask=ho_mask[:, None], other=0.0)

        prod = lora_vals.to(tl.float32) * y_row[None, :]
        acc = tl.sum(prod, axis=1)  # [BLOCK_HO] fp32
        acc = tl.where(idx >= 0, acc, 0.0)

        y_in = tl.load(y_in_ptr + b * Ho + ho_offs, mask=ho_mask, other=0.0)
        res = (y_in.to(tl.float32) + acc).to(y_in.dtype)

        tl.store(y_out_ptr + b * Ho + ho_offs, res, mask=ho_mask)
