"""GPU-resident FP8 scaling and quantization kernels for the Qwen FP8 study (no host synchronization).

ScaleBank keeps one amax/scale slot per quantization site (an activation or gradient tensor of one projection, or one
cached weight). A single begin_step() kernel per training step rolls amax history and computes delayed scales, so the
whole step stays capturable by a CUDA Graph.
"""
import torch
import triton
import triton.language as tl

from fp8_cvt import fp8_rn, opaque

try:  # the same rsqrt Liger's RMSNorm uses
    from triton.language.extra.libdevice import rsqrt
except ModuleNotFoundError:
    from triton.language.extra.cuda.libdevice import rsqrt

E4, E5 = torch.float8_e4m3fn, torch.float8_e5m2
LIMIT = {E4: 448.0, E5: 57344.0}
HISTORY = 16


@triton.jit
def _begin_step(amax, hist, scale, step, wamax, wnext, sites: tl.constexpr, weights: tl.constexpr,
                limit, H: tl.constexpr, margin: tl.constexpr, SP: tl.constexpr, WP: tl.constexpr):
    # Activation/gradient sites: push last step's amax into a 16-entry history and set the delayed scale.
    s = tl.arange(0, SP)
    ok = s < sites
    n = tl.load(step)
    slot = n % H
    a = tl.load(amax + s, ok, 0.0)
    h = tl.arange(0, H)
    # Max over the other history entries plus last step's amax; all loads happen before any store.
    window = tl.load(hist + s[:, None] * H + h[None, :], ok[:, None] & (h[None, :] != slot), 0.0)
    peak = tl.max(window, axis=1)
    peak = tl.where(n > 0, tl.maximum(peak, a), peak)
    lim = tl.load(limit + s, ok, 1.0)
    # Weight caches: the next refresh uses the amax of the current weights (written by the last update).
    w = tl.arange(0, WP)
    okw = w < weights
    wa = tl.load(wamax + w, okw, 0.0)
    old = tl.load(wnext + w, okw, 1.0)
    tl.debug_barrier()
    tl.store(hist + s * H + slot, a, ok & (n > 0))
    tl.store(scale + s, tl.where(peak > 0, peak * margin / lim, 1.0), ok)
    tl.store(amax + s, tl.zeros((SP,), tl.float32), ok)
    tl.store(wnext + w, tl.where(wa > 0, wa / 448.0, old), okw)
    tl.store(wamax + w, tl.zeros((WP,), tl.float32), okw)
    tl.store(step, n + 1)


@triton.jit
def _amax_kernel(x, amax, numel, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(x + idx, idx < numel, 0.0).to(tl.float32)
    tl.atomic_max(amax, tl.max(tl.abs(v), axis=0))


@triton.jit
def _cast2d(x, out, out_t, amax, scale_in, scale_out, sat, M, N, T_STRIDE, LIM: tl.constexpr,
            DYN: tl.constexpr, W_N: tl.constexpr, W_T: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    v = tl.load(x + rows[:, None] * N + cols[None, :], mask, 0.0).to(tl.float32)
    if DYN:
        s = tl.maximum(tl.load(amax), 1e-30) / LIM
    else:
        s = tl.load(scale_in)
        tl.atomic_max(amax, tl.max(tl.max(tl.abs(v), axis=1), axis=0))
    q = v / s
    if not DYN:
        over = tl.sum(tl.sum((tl.abs(q) > LIM).to(tl.int32), axis=1), axis=0)
        if over > 0:
            tl.atomic_add(sat, over)
    q = fp8_rn(q, out.dtype.element_ty)
    if W_N:
        tl.store(out + rows[:, None] * N + cols[None, :], q, mask)
    if W_T:
        tl.store(out_t + cols[:, None] * T_STRIDE + rows[None, :], tl.trans(q),
                 (cols[:, None] < N) & (rows[None, :] < T_STRIDE))
    if DYN:
        if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
            tl.store(scale_out, s)


class ScaleBank:
    def __init__(self, margin=2.0, grad_margin=8.0):
        # Delayed scale = max(16-step amax history) * margin / format max. E5M2 gradients get a wider margin: their
        # 32-binade range makes the headroom free, and gradient amax can jump between steps.
        self.names, self.dtypes, self.wnames = [], [], []
        self.margin, self.grad_margin = margin, grad_margin
        self.dynamic = True  # first eager step calibrates every delayed site with real amax
        self.delayed = False

    def site(self, name, dtype):
        self.names.append(name)
        self.dtypes.append(dtype)
        return len(self.names) - 1

    def weight_site(self, name):
        self.wnames.append(name)
        return len(self.wnames) - 1

    def finalize(self, device="cuda"):
        s, w = max(1, len(self.names)), max(1, len(self.wnames))
        f = lambda *shape: torch.zeros(shape, device=device, dtype=torch.float32)
        self.amax, self.hist, self.scale, self.used = f(s), f(s, HISTORY), f(s), f(s)
        self.limit = torch.tensor([LIMIT[d] / (self.grad_margin if d == E5 else self.margin) for d in self.dtypes]
                                  or [1.0], device=device)  # effective limit: format max / margin
        self.sat = torch.zeros(s, device=device, dtype=torch.int32)
        self.step = torch.zeros((), device=device, dtype=torch.int32)
        self.wamax, self.wnext, self.wcache = f(w), f(w), f(w)
        self.py_steps = 0

    def begin_step(self):
        _begin_step[(1,)](self.amax, self.hist, self.scale, self.step, self.wamax, self.wnext, len(self.names),
                          len(self.wnames), self.limit, HISTORY, 1.0,
                          triton.next_power_of_2(max(1, len(self.names))),
                          triton.next_power_of_2(max(1, len(self.wnames))), num_warps=4)
        self.py_steps += 1
        # Delayed scaling only after one full step of real amax (the first eager warmup step).
        self.dynamic = not self.delayed or self.py_steps <= 1

    def quant(self, x, site, normal=True, transposed=False, t_stride=512, dynamic=None, out=None, fixed_scale=None):
        """Quantize a contiguous 2-D BF16 tensor; returns (q [M,N] or None, q_t [N,t_stride] or None, scale).
        dynamic: scale from this tensor's amax (two kernels); delayed: scale from the 16-step history (one kernel).
        fixed_scale: a caller-proven bound (no amax pass)."""
        dtype = self.dtypes[site]
        dyn = (self.dynamic if dynamic is None else dynamic) and fixed_scale is None
        m, n = x.shape
        assert x.is_contiguous() and x.dtype == torch.bfloat16
        if normal and out is None:
            out = torch.empty((m, n), device=x.device, dtype=dtype)
        out_t = torch.empty((n, t_stride), device=x.device, dtype=dtype) if transposed else None
        if transposed:
            assert t_stride >= m
        amax = self.amax[site]
        if dyn:
            _amax_kernel[(triton.cdiv(x.numel(), 8192),)](x, amax, x.numel(), 8192, num_warps=8)
            scale = self.used[site]
        else:
            scale = self.scale[site] if fixed_scale is None else fixed_scale
        rows = max(m, t_stride if transposed else m)
        bm, bn = 64, 64
        _cast2d[(triton.cdiv(rows, bm), triton.cdiv(n, bn))](
            x, out if normal else out_t, out_t if transposed else out, amax, scale, self.used[site],
            self.sat[site], m, n, t_stride, LIMIT[dtype], dyn, normal, transposed, bm, bn, num_warps=4)
        return out, out_t, scale

    def report(self):
        sat = self.sat.cpu().tolist()
        hist = self.hist.cpu()
        bad = {self.names[i]: v for i, v in enumerate(sat) if v and i < len(self.names)}
        return dict(sites=len(self.names), weight_caches=len(self.wnames), saturated_elements=sum(sat),
                    saturated_sites=bad, delayed=self.delayed, finite_history=bool(torch.isfinite(hist).all()),
                    margin_e4m3=self.margin, margin_e5m2=self.grad_margin)


@triton.jit
def _dx_kernel(dy, w, sy, sw, out, M, N: tl.constexpr, K: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
               PROMOTE: tl.constexpr = True, SPLIT: tl.constexpr = 1, A_BF16: tl.constexpr = False):
    # out[M, K] = dy[M, N] @ w[N, K] with FP8 dy and the row-major FP8 weight; FP32 accumulation.
    # A_BF16: dy is BF16 and is quantized to E5M2 in registers with scale sy (must be a power of two, so the
    # multiply by 1/sy equals the reference division). SPLIT > 1 splits the reduction; out then holds FP32
    # partials [SPLIT, M, K] that _split_reduce sums in a fixed order.
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BM)
    tiles_k: tl.constexpr = K // BK
    part = pid // (tiles_m * tiles_k)
    pid = pid % (tiles_m * tiles_k)
    group = pid // (GROUP * tiles_k)
    first = group * GROUP
    size = tl.minimum(tiles_m - first, GROUP)
    pm = first + (pid % (GROUP * tiles_k)) % size
    pk = (pid % (GROUP * tiles_k)) // size
    rows = pm * BM + tl.arange(0, BM)
    cols = pk * BK + tl.arange(0, BK)
    acc = tl.zeros((BM, BK), tl.float32)
    chunks: tl.constexpr = N // BN
    per: tl.constexpr = (chunks + SPLIT - 1) // SPLIT
    start = part * per
    stop = tl.minimum(start + per, chunks)
    if A_BF16:
        inv = 1.0 / tl.load(sy)
    for t in range(start, stop):
        n = t * BN + tl.arange(0, BN)
        a = tl.load(dy + rows[:, None] * N + n[None, :], rows[:, None] < M, 0.0)
        if A_BF16:
            a = fp8_rn(a.to(tl.float32) * inv, tl.float8e5)
        b = tl.load(w + n[:, None] * K + cols[None, :])
        if PROMOTE:
            acc += opaque(tl.dot(a, b))
        else:
            acc = tl.dot(a, b, acc)
    if SPLIT > 1:
        tl.store(out + part * M * K + rows[:, None] * K + cols[None, :], acc, rows[:, None] < M)
    else:
        acc = acc * (tl.load(sy) * tl.load(sw))
        tl.store(out + rows[:, None] * K + cols[None, :], acc.to(tl.bfloat16), rows[:, None] < M)


@triton.jit
def _split_reduce(partial, out, sy, sw, numel, SPLIT: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < numel
    acc = tl.zeros((B,), tl.float32)
    for p in range(SPLIT):
        acc += tl.load(partial + p * numel + i, mask, 0.0)
    tl.store(out + i, (acc * (tl.load(sy) * tl.load(sw))).to(tl.bfloat16), mask)


DX_CFG = {}  # (N, K) -> (BM, BN, BK, stages, warps, group[, split]); filled by tuning, defaults below
DX_DEFAULT = {(151936, 1536): (64, 128, 128, 3, 4, 8, 8)}


def dx_fp8(dy, sy, w8, sw, promote=True, a_bf16=False):
    m, n = dy.shape
    k = w8.shape[1]
    cfg = DX_CFG.get((n, k), DX_DEFAULT.get((n, k), (64, 64, 128, 3, 4, 8)))
    bm, bn, bk, stages, warps, group = cfg[:6]
    split = cfg[6] if len(cfg) > 6 else 1
    assert n % bn == 0 and k % bk == 0
    out = torch.empty((m, k), device=dy.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(m, bm) * (k // bk) * split,)
    target = out if split == 1 else torch.empty((split, m, k), device=dy.device, dtype=torch.float32)
    _dx_kernel[grid](dy, w8, sy, sw, target, m, n, k, bm, bn, bk, group, promote, split, a_bf16,
                     num_stages=stages, num_warps=warps)
    if split > 1:
        _split_reduce[(triton.cdiv(m * k, 1024),)](target, out, sy, sw, m * k, split, 1024, num_warps=4)
    return out


def fw_fp8(x8, sx, w8, sw, bias=None):
    return torch._scaled_mm(x8, w8.T, sx, sw, bias=bias, out_dtype=torch.bfloat16, use_fast_accum=False)


# ---------------------------------------------------------------- fused producers (delayed scaling only)
@triton.jit
def _rmsnorm_quant(x, w, rstd_out, q, q_t, scale, amax, sat, eps, n_cols, N: tl.constexpr, T_STRIDE: tl.constexpr,
                   LIM: tl.constexpr, BM: tl.constexpr, BLOCK: tl.constexpr, BN: tl.constexpr, W_N: tl.constexpr,
                   W_T: tl.constexpr):
    # Liger "llama" RMSNorm forward fused with FP8 quantization. rstd uses Liger's exact 1-D row reduction (same
    # block size and warps) so it is bit-identical; normalization and quantization then run on [BM, BN] tiles.
    first = tl.program_id(0) * BM
    lane = tl.arange(0, BLOCK)
    ids = tl.arange(0, BM)
    rvec = tl.zeros((BM,), tl.float32)
    epsf = tl.cast(eps, tl.float32)
    for i in range(BM):
        xr = tl.load(x + (first + i) * N + lane, lane < n_cols, 0).to(tl.float32)
        r = rsqrt(tl.sum(xr * xr, axis=0) / n_cols + epsf)
        rvec = tl.where(ids == i, r, rvec)
    rows = first + ids
    tl.store(rstd_out + rows, rvec)
    s = tl.load(scale)
    peak = tl.zeros((), tl.float32)
    over = tl.zeros((), tl.int32)
    for c in range(N // BN):
        cols = c * BN + tl.arange(0, BN)
        v = tl.load(x + rows[:, None] * N + cols[None, :]).to(tl.float32)
        y = (v * rvec[:, None]).to(tl.bfloat16) * tl.load(w + cols)[None, :]
        yf = y.to(tl.float32)
        peak = tl.maximum(peak, tl.max(tl.max(tl.abs(yf), axis=1), axis=0))
        z = yf / s
        over += tl.sum(tl.sum((tl.abs(z) > LIM).to(tl.int32), axis=1), axis=0)
        qq = fp8_rn(z, q.dtype.element_ty)
        if W_N:
            tl.store(q + rows[:, None] * N + cols[None, :], qq)
        if W_T:
            tl.store(q_t + cols[:, None] * T_STRIDE + rows[None, :], tl.trans(qq))
    tl.atomic_max(amax, peak)
    if over > 0:
        tl.atomic_add(sat, over)


def rmsnorm_quant(x, norm_w, eps, bank, site, transposed, t_stride=512, bm=16, bn=256):
    """Returns (rstd, q, q_t, scale) using the bank's delayed scale for `site`."""
    m, n = x.shape
    rstd = torch.empty(m, device=x.device, dtype=torch.float32)
    dtype = bank.dtypes[site]
    q = torch.empty((m, n), device=x.device, dtype=dtype)
    q_t = torch.empty((n, t_stride), device=x.device, dtype=dtype) if transposed else None
    assert m % bm == 0 and n % bn == 0
    block = triton.next_power_of_2(n)
    warps = 8 if block >= 2048 else 4  # liger_kernel.ops.utils.calculate_settings
    _rmsnorm_quant[(m // bm,)](x, norm_w, rstd, q, q_t if transposed else q, bank.scale[site], bank.amax[site],
                               bank.sat[site], eps, n, n, t_stride, LIMIT[dtype], bm, block, bn, True, transposed,
                               num_warps=warps)
    return rstd, q, q_t, bank.scale[site]


@triton.jit
def _swiglu_quant(gu, q, q_t, scale, amax, sat, M, W: tl.constexpr, T_STRIDE: tl.constexpr, LIM: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, W_T: tl.constexpr):
    # h = silu(gate) * up exactly as packed_qwen._packed_swiglu (BF16 output), then FP8 quantization.
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    off = rows[:, None] * (2 * W) + cols[None, :]
    gate = tl.load(gu + off).to(tl.float32)
    up = tl.load(gu + off + W)
    h = (gate * tl.sigmoid(gate)).to(up.dtype) * up
    hf = h.to(tl.float32)
    s = tl.load(scale)
    tl.atomic_max(amax, tl.max(tl.max(tl.abs(hf), axis=1), axis=0))
    z = hf / s
    over = tl.sum(tl.sum((tl.abs(z) > LIM).to(tl.int32), axis=1), axis=0)
    if over > 0:
        tl.atomic_add(sat, over)
    qq = fp8_rn(z, q.dtype.element_ty)
    tl.store(q + rows[:, None] * W + cols[None, :], qq)
    if W_T:
        tl.store(q_t + cols[:, None] * T_STRIDE + rows[None, :], tl.trans(qq))


@triton.jit
def _swiglu_back_quant(gu, dh, q, q_t, scale, amax, sat, M, W: tl.constexpr, T_STRIDE: tl.constexpr,
                       LIM: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, W_T: tl.constexpr):
    # d(gate, up) exactly as packed_qwen._packed_swiglu backward (BF16 rounding), then FP8 quantization.
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    off = rows[:, None] * (2 * W) + cols[None, :]
    gate = tl.load(gu + off).to(tl.float32)
    up = tl.load(gu + off + W)
    g = tl.load(dh + rows[:, None] * W + cols[None, :])
    sig = tl.sigmoid(gate)
    silu = gate * sig
    dg = (g * (silu * (1 - sig) + sig) * up).to(tl.bfloat16).to(tl.float32)
    du = (g * silu).to(tl.bfloat16).to(tl.float32)
    s = tl.load(scale)
    tl.atomic_max(amax, tl.maximum(tl.max(tl.max(tl.abs(dg), axis=1), axis=0),
                                   tl.max(tl.max(tl.abs(du), axis=1), axis=0)))
    zg, zu = dg / s, du / s
    over = tl.sum(tl.sum((tl.abs(zg) > LIM).to(tl.int32) + (tl.abs(zu) > LIM).to(tl.int32), axis=1), axis=0)
    if over > 0:
        tl.atomic_add(sat, over)
    qg = fp8_rn(zg, q.dtype.element_ty)
    qu = fp8_rn(zu, q.dtype.element_ty)
    tl.store(q + off, qg)
    tl.store(q + off + W, qu)
    if W_T:
        tl.store(q_t + cols[:, None] * T_STRIDE + rows[None, :], tl.trans(qg))
        tl.store(q_t + (cols[:, None] + W) * T_STRIDE + rows[None, :], tl.trans(qu))
