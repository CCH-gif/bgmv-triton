import json, math, os, sys, traceback
import numpy as np
import torch
try:
    import torch_npu  # noqa: F401  (Ascend NPU backend)
except Exception:
    pass

# ── 910B4-1 SoC name quirk ─────────────────────────────────────────────
# rtGetSocVersion returns "Ascend910B4-1" but bishengir-compile only knows
# "Ascend910B4" → [ConvertLinalgRToBinary] "Cannot find option named
# 'Ascend910B4-1'". The ascend backend checks TRITON_ASCEND_ARCH FIRST in
# get_current_target / MakeNPUOptions, so set it BEFORE triton is imported
# (any later and a warm path may cache the bad arch). Belt-and-braces
# monkeypatch below for paths that still read the cached get_arch().
os.environ.setdefault("TRITON_ASCEND_ARCH", "Ascend910B4")
import triton
try:
    # Belt-and-braces: compiler.py builds `--target={NPUUtils().get_arch()}`
    # with a FRESH NPUUtils instance per compile — the env var above only
    # covers get_current_target / metadata paths, and patching
    # driver.active.utils (one instance) is not enough. Patch the CLASS
    # method so every instance (new or cached) returns the fixed arch.
    from triton.backends.ascend.driver import NPUUtils
    NPUUtils.get_arch = lambda self: "Ascend910B4"
except Exception:
    pass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sgmv_expand import sgmv_expand as KERNEL

# case 7: Ho=2049 % BLOCK_HO(128) != 0 —— 尾块掩码回归（2026-08 修复的越界写 bug）
CASES = [{'id': '1', 'dims': {'B': 8, 'R': 64, 'Ho': 4096, 'L': 8, 'NR': 1}, 'constants': {'B': 8, 'R': 64, 'Ho': 4096, 'L': 8, 'NR': 1, 'BLOCK_HO': 128}}, {'id': '2', 'dims': {'B': 32, 'R': 32, 'Ho': 2048, 'L': 8, 'NR': 2}, 'constants': {'B': 32, 'R': 32, 'Ho': 2048, 'L': 8, 'NR': 2, 'BLOCK_HO': 128}}, {'id': '3', 'dims': {'B': 64, 'R': 16, 'Ho': 2048, 'L': 16, 'NR': 4}, 'constants': {'B': 64, 'R': 16, 'Ho': 2048, 'L': 16, 'NR': 4, 'BLOCK_HO': 128}}, {'id': '4', 'dims': {'B': 128, 'R': 8, 'Ho': 4096, 'L': 16, 'NR': 8}, 'constants': {'B': 128, 'R': 8, 'Ho': 4096, 'L': 16, 'NR': 8, 'BLOCK_HO': 128}}, {'id': '5', 'dims': {'B': 256, 'R': 64, 'Ho': 1024, 'L': 8, 'NR': 8}, 'constants': {'B': 256, 'R': 64, 'Ho': 1024, 'L': 8, 'NR': 8, 'BLOCK_HO': 128}}, {'id': '6', 'dims': {'B': 32, 'R': 16, 'Ho': 2048, 'L': 8, 'NR': 4}, 'constants': {'B': 32, 'R': 16, 'Ho': 2048, 'L': 8, 'NR': 4, 'BLOCK_HO': 128}, 'dtype_override': {'lora_b': 'bfloat16', 'y_in': 'bfloat16', 'y_out': 'bfloat16'}}, {'id': '7', 'dims': {'B': 8, 'R': 16, 'Ho': 2049, 'L': 8, 'NR': 4}, 'constants': {'B': 8, 'R': 16, 'Ho': 2049, 'L': 8, 'NR': 4, 'BLOCK_HO': 128}}]
CONST_PASS = 'kwargs'
TOLERANCE = {'max_abs': 0.02, 'max_rel': 0.01}
PASS_CRITERIA = 'tolerance'
COSINE_MIN = 0.99
TENSOR_SPECS = [{'name': 'X', 'dtypes': ['float32'], 'shape': ['B', 'R']}, {'name': 'lora_b', 'dtypes': ['float16', 'bfloat16'], 'shape': ['L', 'Ho', 'R']}, {'name': 'indices', 'dtypes': ['int32'], 'shape': ['NR']}, {'name': 'token_nums', 'dtypes': ['int32'], 'shape': ['NR']}, {'name': 'y_in', 'dtypes': ['float16', 'bfloat16'], 'shape': ['B', 'Ho']}, {'name': 'y_out', 'dtypes': ['float16', 'bfloat16'], 'shape': ['B', 'Ho']}]
INPUT_SPECS = [{'name': 'X', 'dtypes': ['float32'], 'shape': ['B', 'R']}, {'name': 'lora_b', 'dtypes': ['float16', 'bfloat16'], 'shape': ['L', 'Ho', 'R']}, {'name': 'indices', 'dtypes': ['int32'], 'shape': ['NR']}, {'name': 'token_nums', 'dtypes': ['int32'], 'shape': ['NR']}, {'name': 'y_in', 'dtypes': ['float16', 'bfloat16'], 'shape': ['B', 'Ho']}]
INPUT_GEN = {'X': {'kind': 'uniform', 'low': 0.0, 'high': 1.0}, 'lora_b': {'kind': 'uniform', 'low': 0.0, 'high': 1.0}, 'y_in': {'kind': 'uniform', 'low': 0.0, 'high': 1.0}, 'indices': {'kind': 'randint', 'low': 0, 'high_expr': 'L', 'neg_ratio': 0.25}, 'token_nums': {'kind': 'segments', 'total_expr': 'B'}}
GRID_HINT = ['B']
OUTPUT_NAMES = ['y_out']

# 平台锁定参考实现（权威契约，请勿修改）
# sgmv_expand 分段式 fp32 参考：
#   token b 属于 request r（token_nums 前缀和分段）
#   y_out[b,:] = y_in[b,:] + X[b,:] @ lora_b[indices[r]].T
#   indices[r] < 0 时该 request 的所有 token 行 y_out[b,:] = y_in[b,:]
# 与 vllm-ascend C++ sgmv_expand 语义一致（CAST_RINT 由 runner 的
# reference-quantization 步骤统一处理）。
import torch


def reference_impl(x, lora_b, indices, token_nums, y_in, dims, constants):
    counts = token_nums.long()                            # [NR]
    assert int(counts.sum()) == x.shape[0], (
        f"token_nums sum {int(counts.sum())} != B {x.shape[0]}")
    # 每 request 一个索引 -> 展开成每 token 一个索引
    tok_idx = torch.repeat_interleave(indices.long(), counts)   # [B]
    W = lora_b[tok_idx.clamp(min=0)].float()              # [B,Ho,R]
    out = torch.bmm(x.float().unsqueeze(1), W.transpose(1, 2)).squeeze(1)
    out = out + y_in.float()                              # [B,Ho]
    skip = (tok_idx < 0).unsqueeze(1)
    return torch.where(skip, y_in.float(), out)


PARAM_NAMES = [p for p in KERNEL.fn.__code__.co_varnames[:KERNEL.fn.__code__.co_argcount]]

def _norm(n):
    return n.lower()[:-4] if n.lower().endswith("_ptr") else n.lower()

def resolve_shape(shape_expr, dims):
    out = []
    for d in shape_expr:
        if isinstance(d, int) or d.isdigit():
            out.append(int(d))
        elif d in dims:
            out.append(int(dims[d]))
        else:
            raise ValueError(f"shape dim '{d}' not defined by case dims {dims}")
    return out

def build_case(case):
    dims = case.get("dims", {})
    tensors, labels = [], []
    seed = case.get("seed", 42)
    torch.manual_seed(seed)
    dtype_override = case.get("dtype_override", {})
    for spec in INPUT_SPECS:
        shape = resolve_shape(spec["shape"], dims)
        dtype = dtype_override.get(spec["name"]) or (spec["dtypes"][0] if spec["dtypes"] else "float32")
        gen = INPUT_GEN.get(spec["name"], {})
        kind = gen.get("kind", "")
        if kind in ("randint", "segments") or dtype in ("int8", "int16", "int32", "int64"):
            if kind == "randint":
                # input_gen override: controllable value range + optional
                # -1 skip tokens. high_expr may be a case dims symbol or an
                # int; a symbol not in dims raises a clear ValueError.
                low = int(gen.get("low", 0))
                high_expr = gen.get("high_expr", 64)
                high = int(dims.get(high_expr, high_expr))
                x = torch.randint(low, high, shape, dtype=getattr(torch, dtype))
                neg_ratio = float(gen.get("neg_ratio", 0.0))
                if neg_ratio > 0:
                    x = torch.where(torch.rand(*shape) < neg_ratio,
                                    torch.full_like(x, -1), x)
            elif kind == "segments":
                # Segmented-index ops (sgmv class): per-request token counts.
                # A random composition of `total_expr` (a case dims symbol,
                # usually the token count B) into len(shape) POSITIVE parts, so
                # sum(x) == total exactly — the kernel's cumsum over this tensor
                # must cover every token row with no gap and no overrun.
                total_expr = gen.get("total_expr", "B")
                total = int(dims.get(total_expr, total_expr))
                n = int(shape[0]) if shape else 1
                if n <= 1:
                    parts = [total]
                elif total <= n:
                    parts = [1] * total + [0] * (n - total)
                else:
                    cuts = sorted(int(v) + 1 for v in torch.randperm(total - 1)[: n - 1])
                    bounds = [0] + cuts + [total]
                    parts = [bounds[i + 1] - bounds[i] for i in range(n)]
                x = torch.tensor(parts, dtype=getattr(torch, dtype))
            else:
                x = torch.randint(0, 64, shape, dtype=getattr(torch, dtype))
        else:
            t_dtype = getattr(torch, dtype)
            if kind == "uniform":
                # Positive uniform inputs keep reduction outputs bounded away
                # from zero — a randn dot product cancels to |y|≈0 for a
                # handful of elements, and the rel-diff denominator floor
                # (1e-6) then turns fp32 accumulation-order noise (~1e-6)
                # into spurious FAILs the kernel can never fix (bgmv class).
                low = float(gen.get("low", 0.0))
                high = float(gen.get("high", 1.0))
                x = torch.rand(*shape, dtype=torch.float32) * (high - low) + low
            else:
                scale = float(gen.get("scale", 0.5))
                x = torch.randn(*shape, dtype=torch.float32) * scale
            if dtype == "float16":
                x = x.half()
            elif dtype == "bfloat16":
                x = x.bfloat16()
        # CRITICAL: torch_npu does NOT set a default device in this container
        # (torch 2.9.0+cpu). Tensors left on CPU are passed to the kernel as
        # garbage device addresses -> 507035 "vector core execution is
        # abnormal". Generate on CPU (reliable RNG), then move H2D explicitly.
        # (.npu() only exists after torch_npu import — keep CPU on torch-only
        # machines so the runner can still be generated/inspected locally.)
        if hasattr(torch, "npu"):
            x = x.npu()
        tensors.append(x)
        labels.append(f"{spec['name']}:{dtype}[{'x'.join(map(str, shape))}]")
    return tensors, labels

def build_launch(case, tensors=None):
    """Return (grid, args, kwargs) — the EXACT kernel invocation.

    `tensors` must be the SAME list run_case passes to the reference —
    the kernel and the reference must see identical data."""
    dims = case.get("dims", {})
    constants = dict(case.get("constants", {}))
    if tensors is None:
        tensors, _ = build_case(case)
    if GRID_HINT:
        grid = []
        for g in GRID_HINT:
            if isinstance(g, int):
                grid.append(g)
            else:
                for name, val in dims.items():
                    if g == name:
                        grid.append(int(val))
                        break
                else:
                    raise ValueError(f"GRID_HINT dim '{g}' not in case dims {dims}")
    else:
        grid = [1]
    args = list(tensors)
    kwargs = {}
    if CONST_PASS == "positional":
        args += [constants[k] for k in constants]  # config-dict order
    else:
        for k, v in constants.items():
            if any(_norm(k) == _norm(p) for p in PARAM_NAMES):
                kwargs[k] = v
    return grid, args, kwargs, constants

def binding_audit(case):
    """bound/dropped/unbound audit vs the kernel signature."""
    dims = case.get("dims", {})
    constants = dict(case.get("constants", {}))
    n_tensors = len(INPUT_SPECS)
    # Positional params only — trailing defaulted params (e.g. BLOCK: constexpr
    # = 1024) are keyword-bound and never receive positional args.
    n_defaults = len(KERNEL.fn.__defaults__ or ())
    pos_names = PARAM_NAMES[:len(PARAM_NAMES) - n_defaults] if n_defaults else PARAM_NAMES
    tensor_pos = [(p, INPUT_SPECS[i]["name"]) for i, p in enumerate(pos_names[:n_tensors])]
    scalar_candidates = list(pos_names[n_tensors:])
    # The preallocated output is appended after the positional span — drop its
    # param from the scalar audit. By name when it matches an output name,
    # else by position: right after the tensors (kwargs mode) or right after
    # the constants (positional mode).
    out_norms = [_norm(o) for o in OUTPUT_NAMES]
    if scalar_candidates and out_norms:
        named = [p for p in scalar_candidates if _norm(p) in out_norms]
        if named:
            scalar_pos = [p for p in scalar_candidates if p != named[0]]
        elif True:
            n_pos_consts = len(constants) if CONST_PASS == "positional" else 0
            scalar_pos = [p for i, p in enumerate(scalar_candidates) if i != n_pos_consts]
        else:
            scalar_pos = scalar_candidates
    else:
        scalar_pos = scalar_candidates
    bound = [f"{p}<-tensor {t}" for p, t in tensor_pos]
    dropped, unbound = [], []
    if CONST_PASS == "positional":
        for p, k in zip(scalar_pos, constants):
            bound.append(f"{p}<-const {k}={constants[k]}")
        if len(scalar_pos) != len(constants):
            unbound.append(
                f"positional mismatch: kernel scalars {scalar_pos} vs "
                f"constants {list(constants)}")
    else:
        for p in scalar_pos:
            m = [k for k in constants if _norm(k) == _norm(p)]
            if m:
                bound.append(f"{p}<-const {m[0]}={constants[m[0]]}")
            else:
                unbound.append(f"{p} (no matching constant; constants={list(constants)})")
        for k in constants:
            if not any(_norm(k) == _norm(p) for p in PARAM_NAMES):
                dropped.append(f"{k}={constants[k]} (no kernel param matches)")
    return {"bound": bound, "dropped": dropped, "unbound": unbound}

def launch_str(grid, args, kwargs, n_tensors, constants, has_out):
    parts = [f"tensor[{i}]" for i in range(n_tensors)]
    if CONST_PASS == "positional":
        parts += [f"{k}={v}" for k, v in constants.items()]
    parts += [f"{k}={v}" for k, v in kwargs.items()]
    if has_out:
        parts.append("out")
    return f"KERNEL[{tuple(grid)}]({', '.join(parts)})"

def run_case(case):
    dims = case.get("dims", {})
    tensors, labels = build_case(case)
    grid, args, kwargs, constants = build_launch(case, tensors)
    audit = binding_audit(case)
    sig = PARAM_NAMES
    out_spec = [s for s in TENSOR_SPECS if s["name"] in ['y_out']][0]
    out_shape = resolve_shape(out_spec["shape"], dims)
    out_dtype_name = (case.get("dtype_override", {}) or {}).get(out_spec["name"]) or (out_spec["dtypes"][0] if out_spec["dtypes"] else "float32")
    out_dtype = getattr(torch, out_dtype_name)
    out = torch.empty(*out_shape, dtype=out_dtype,
                      device="npu" if hasattr(torch, "npu") else "cpu")
    args_out = list(args) + [out] if True else list(args)
    launch = launch_str(grid, args_out, kwargs, len(INPUT_SPECS), constants, True)
    try:
        if CONST_PASS == "positional":
            KERNEL[tuple(grid)](*args_out)
        else:
            KERNEL[tuple(grid)](*args_out, **kwargs)
        torch.npu.synchronize() if hasattr(torch, "npu") else None
    except Exception as e:
        print(f"CASE {case.get('id')} FAIL — kernel launch crashed: {e}")
        print(f"  launch_call: {launch}")
        print(f"  binding: {json.dumps(audit, ensure_ascii=False)}")
        print(f"  kernel_signature: {sig}")
        print(f"  traceback: {traceback.format_exc()[-600:]}")
        return {"id": case.get("id"), "label": labels, "passed": False,
                 "max_abs_err": float("inf"), "max_rel_err": float("inf"),
                 "cosine_sim": 0.0, "error": str(e)}

    # The reference runs on CPU (may be numpy or torch) — tensors are on NPU.
    ref = reference_impl(*[t.cpu() for t in tensors], dims=dims, constants=constants)
    ref = torch.as_tensor(ref)
    # Quantize the reference to the output dtype before comparing: fp16
    # storage rounding is the kernel's obligation, not compute error —
    # comparing an fp16 out against a raw fp32 reference inflates max_abs_err
    # with pure rounding noise (repl_224: 0.063 error wall from fp16 out).
    ref = ref.to(out.dtype)
    ref = ref.float().cpu().numpy()
    got = out.detach().float().cpu().numpy()
    denom = np.maximum(np.abs(ref), 1e-6)
    max_abs = float(np.max(np.abs(got - ref)))
    max_rel = float(np.max(np.abs(got - ref) / denom))
    flat_g, flat_r = got.ravel(), ref.ravel()
    cos = float(np.dot(flat_g, flat_r) / (np.linalg.norm(flat_g) * np.linalg.norm(flat_r) + 1e-12))
    passed = (max_abs <= TOLERANCE.get("max_abs", 0.02)
              and max_rel <= TOLERANCE.get("max_rel", 0.02))
    if not passed and PASS_CRITERIA == "cosine":
        # attention-class ops: fp16-dot noise at near-zero reference elements
        # explodes max_rel_err (denominator floor 1e-6) — a cosine floor
        # keeps the check meaningful without faking a precision wall.
        passed = cos >= COSINE_MIN
    status = "PASS" if passed else "FAIL"
    print(f"CASE {case.get('id')} {status} max_abs_err={max_abs:.6f} "
          f"max_rel_err={max_rel:.6f} cosine_sim={cos:.6f}")
    print(f"  launch_call: {launch}")
    print(f"  binding: {json.dumps(audit, ensure_ascii=False)}")
    print(f"  kernel_signature: {sig}")
    return {"id": case.get("id"), "label": labels, "passed": passed,
             "max_abs_err": max_abs, "max_rel_err": max_rel, "cosine_sim": cos}

def main():
    results = [run_case(c) for c in CASES]
    report = {"total_count": len(results),
               "pass_count": sum(1 for r in results if r["passed"]),
               "results": results}
    os.makedirs("output", exist_ok=True)
    with open("output/comparison_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"REPORT total={report['total_count']} pass={report['pass_count']}")

if __name__ == "__main__":
    main()
