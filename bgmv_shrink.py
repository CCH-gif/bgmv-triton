import triton
import triton.language as tl

GRID_HINT = ["B"]


@triton.jit
def bgmv_shrink(X, lora_a, indices, y, scale,
                B: tl.constexpr, H: tl.constexpr, R: tl.constexpr, L: tl.constexpr):
    b = tl.program_id(0)
    idx = tl.load(indices + b)

    r = tl.arange(0, R)
    acc = tl.zeros([R], dtype=tl.float32)

    if idx >= 0:
        x_base = X + b * H
        a_base = lora_a + idx * (R * H)
        for h0 in range(0, H, 64):
            hs = h0 + tl.arange(0, 64)
            m = hs < H
            x = tl.load(x_base + hs, mask=m, other=0.0).to(tl.float32)
            a = tl.load(a_base + r[:, None] * H + hs[None, :],
                        mask=m[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(a * x[None, :], axis=1)
        acc = acc * scale

    tl.store(y + b * R + r, acc)
