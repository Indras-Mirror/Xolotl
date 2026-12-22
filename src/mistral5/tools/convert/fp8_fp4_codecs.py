"""Bit-exact IEEE-754 E4M3/UE4M3 rounding and vectorized NVFP4 row quantization helpers."""
from __future__ import annotations

import numpy as np

from checkpoint_file import E4M3

UE4M3 = E4M3[:127].astype(np.float32)     # the finite non-negative E4M3FN codes, ascending
_E4M3_CHUNK = 65536
_FP8_ROW_CHUNK = 131072
FP4Q_STEPS = range(-8, 17)                # UE4M3 codes tried around amax / 6 per group: half to four times that scale
_FP4Q_ORDER = tuple(sorted(FP4Q_STEPS, key=abs))
_FP4Q_CHUNK = 32768


def _e4m3_f32_into(flat: np.ndarray, out: np.ndarray, mag_buf: np.ndarray, tmp_buf: np.ndarray,
                   lsb_buf: np.ndarray, sub_buf: np.ndarray, keep_neg_zero: bool = False) -> None:
    """Native contiguous float32 1D `flat` -> E4M3FN codes in `out` via IEEE-754 RNE bit rounding."""
    n = flat.size
    step = mag_buf.size
    abs_mask = np.uint32(0x7FFFFFFF)
    inf_u = np.uint32(0x7F800000)
    max_u = np.uint32(0x43E00000)      # 448.0
    min_norm = np.uint32(0x3C800000)   # 2^-6: smallest normal E4M3 value
    bias_rne = np.uint32(0x3BF80001)   # (120 << 23) - ((1 << 19) - 1): exponent rebias plus RNE half-ULP - 1
    sh = np.uint32(20)
    sh_s = np.uint32(24)
    one = np.uint32(1)
    sign_u = np.uint32(0x80)
    scale_sub = np.float32(512.0)
    for i in range(0, n, step):
        j = min(i + step, n)
        k = j - i
        u = flat[i:j].view(np.uint32)
        m = mag_buf[:k]
        t = tmp_buf[:k]
        l = lsb_buf[:k]
        b = sub_buf[:k]
        o = out[i:j]
        np.bitwise_and(u, abs_mask, out=m)
        np.minimum(m, max_u, out=t)
        np.right_shift(t, sh, out=l)
        l &= one
        t -= bias_rne
        t += l
        t >>= sh
        np.right_shift(u, sh_s, out=l)
        l &= sign_u
        t |= l
        np.copyto(o, t, casting="unsafe")
        np.less(m, min_norm, out=b)
        if b.any():
            sc = np.rint(m[b].view(np.float32) * scale_sub).astype(np.uint8)
            sb = ((u[b] >> sh_s) & sign_u).astype(np.uint8)
            o[b] = sc | sb if keep_neg_zero else sc | np.where(sc != 0, sb, np.uint8(0))
        np.greater(m, inf_u, out=b)
        if b.any():
            o[b] = np.uint8(0x7D) | ((u[b] >> sh_s) & sign_u).astype(np.uint8) if keep_neg_zero else np.uint8(0x7D)


def _e4m3_f64_into(flat: np.ndarray, out: np.ndarray, mag_buf: np.ndarray, tmp_buf: np.ndarray,
                   lsb_buf: np.ndarray, sub_buf: np.ndarray, keep_neg_zero: bool = False) -> None:
    """Native contiguous float64 1D `flat` -> E4M3FN codes in `out` via IEEE-754 RNE bit rounding."""
    n = flat.size
    step = mag_buf.size
    abs_mask = np.uint64(0x7FFFFFFFFFFFFFFF)
    inf_u = np.uint64(0x7FF0000000000000)
    max_u = np.uint64(0x407C000000000000)      # 448.0
    min_norm = np.uint64(0x3F90000000000000)   # 2^-6: smallest normal E4M3 value
    bias_rne = np.uint64(0x3F7F000000000001)   # (1016 << 52) - ((1 << 48) - 1): exponent rebias plus RNE half-ULP - 1
    sh = np.uint64(49)
    sh_s = np.uint64(56)
    one = np.uint64(1)
    sign_u = np.uint64(0x80)
    for i in range(0, n, step):
        j = min(i + step, n)
        k = j - i
        u = flat[i:j].view(np.uint64)
        m = mag_buf[:k]
        t = tmp_buf[:k]
        l = lsb_buf[:k]
        b = sub_buf[:k]
        o = out[i:j]
        np.bitwise_and(u, abs_mask, out=m)
        np.minimum(m, max_u, out=t)
        np.right_shift(t, sh, out=l)
        l &= one
        t -= bias_rne
        t += l
        t >>= sh
        np.right_shift(u, sh_s, out=l)
        l &= sign_u
        t |= l
        np.copyto(o, t, casting="unsafe")
        np.less(m, min_norm, out=b)
        if b.any():
            sc = np.rint(m[b].view(np.float64) * 512.0).astype(np.uint8)
            sb = ((u[b] >> sh_s) & sign_u).astype(np.uint8)
            o[b] = sc | sb if keep_neg_zero else sc | np.where(sc != 0, sb, np.uint8(0))
        np.greater(m, inf_u, out=b)
        if b.any():
            o[b] = np.uint8(0x7D) | ((u[b] >> sh_s) & sign_u).astype(np.uint8) if keep_neg_zero else np.uint8(0x7D)


def e4m3_round(x: np.ndarray) -> np.ndarray:
    """float32 or float64 values -> E4M3 codes, to nearest with ties to the even code, saturating at 448 (no -0)."""
    arr = np.asarray(x)
    shape = arr.shape
    if arr.size == 0:
        return np.empty(shape, dtype=np.uint8)
    if arr.dtype == np.float32:
        if not arr.dtype.isnative or not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
        flat = arr.reshape(-1)
        out = np.empty(flat.size, dtype=np.uint8)
        step = min(_E4M3_CHUNK, flat.size)
        _e4m3_f32_into(flat, out, np.empty(step, np.uint32), np.empty(step, np.uint32),
                       np.empty(step, np.uint32), np.empty(step, np.bool_), keep_neg_zero=False)
        return out.reshape(shape)
    if arr.dtype != np.float64 or not arr.dtype.isnative or not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
    flat = arr.reshape(-1)
    out = np.empty(flat.size, dtype=np.uint8)
    step = min(_E4M3_CHUNK, flat.size)
    _e4m3_f64_into(flat, out, np.empty(step, np.uint64), np.empty(step, np.uint64),
                   np.empty(step, np.uint64), np.empty(step, np.bool_), keep_neg_zero=False)
    return out.reshape(shape)


def ue4m3_round(x: np.ndarray) -> np.ndarray:
    """Non-negative float32 or float64 values -> UE4M3 codes, to nearest with ties to the even code, saturating at 448."""
    arr = np.asarray(x)
    shape = arr.shape
    if arr.size == 0:
        return np.empty(shape, dtype=np.uint8)
    if arr.dtype == np.float32:
        if not arr.dtype.isnative or not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
        flat = arr.reshape(-1)
        n = flat.size
        out = np.empty(n, dtype=np.uint8)
        step = min(_E4M3_CHUNK, n)
        u_buf = np.empty(step, dtype=np.uint32)
        l_buf = np.empty(step, dtype=np.uint32)
        b_buf = np.empty(step, dtype=np.bool_)
        max_i = np.int32(0x43E00000)       # 448.0
        min_norm = np.int32(0x3C800000)    # 2^-6: smallest normal E4M3 value
        bias_rne = np.uint32(0x3BF80001)   # (120 << 23) - ((1 << 19) - 1)
        sh = np.uint32(20)
        one = np.uint32(1)
        zero_f = np.float32(0.0)
        scale_sub = np.float32(512.0)
        for i in range(0, n, step):
            j = min(i + step, n)
            k = j - i
            xc = flat[i:j]
            s = xc.view(np.int32)
            c = u_buf[:k]
            l = l_buf[:k]
            b = b_buf[:k]
            o = out[i:j]
            np.minimum(s, max_i, out=c.view(np.int32))
            np.right_shift(c, sh, out=l)
            l &= one
            c -= bias_rne
            c += l
            c >>= sh
            np.copyto(o, c, casting="unsafe")
            np.less(s, min_norm, out=b)
            if b.any():
                sub = xc[b]
                nan_sub = np.isnan(sub)
                if nan_sub.any():
                    out_sub = np.empty(sub.size, dtype=np.uint8)
                    fin = ~nan_sub
                    out_sub[fin] = np.rint(np.maximum(sub[fin], zero_f) * scale_sub).astype(np.uint8)
                    out_sub[nan_sub] = np.uint8(0x7D)
                    o[b] = out_sub
                else:
                    o[b] = np.rint(np.maximum(sub, zero_f) * scale_sub).astype(np.uint8)
            np.isnan(xc, out=b)
            if b.any():
                o[b] = np.uint8(0x7D)
        return out.reshape(shape)
    if arr.dtype != np.float64 or not arr.dtype.isnative or not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
    flat = arr.reshape(-1)
    n = flat.size
    out = np.empty(n, dtype=np.uint8)
    step = min(_E4M3_CHUNK, n)
    u_buf = np.empty(step, dtype=np.uint64)
    l_buf = np.empty(step, dtype=np.uint64)
    b_buf = np.empty(step, dtype=np.bool_)
    max_i = np.int64(0x407C000000000000)       # 448.0
    min_norm = np.int64(0x3F90000000000000)    # 2^-6: smallest normal E4M3 value
    bias_rne = np.uint64(0x3F7F000000000001)   # (1016 << 52) - ((1 << 48) - 1)
    sh = np.uint64(49)
    one = np.uint64(1)
    for i in range(0, n, step):
        j = min(i + step, n)
        k = j - i
        xc = flat[i:j]
        s = xc.view(np.int64)
        c = u_buf[:k]
        l = l_buf[:k]
        b = b_buf[:k]
        o = out[i:j]
        np.minimum(s, max_i, out=c.view(np.int64))
        np.right_shift(c, sh, out=l)
        l &= one
        c -= bias_rne
        c += l
        c >>= sh
        np.copyto(o, c, casting="unsafe")
        np.less(s, min_norm, out=b)
        if b.any():
            sub = xc[b]
            nan_sub = np.isnan(sub)
            if nan_sub.any():
                out_sub = np.empty(sub.size, dtype=np.uint8)
                fin = ~nan_sub
                out_sub[fin] = np.rint(np.maximum(sub[fin], 0.0) * 512.0).astype(np.uint8)
                out_sub[nan_sub] = np.uint8(0x7D)
                o[b] = out_sub
            else:
                o[b] = np.rint(np.maximum(sub, 0.0) * 512.0).astype(np.uint8)
        np.isnan(xc, out=b)
        if b.any():
            o[b] = np.uint8(0x7D)
    return out.reshape(shape)


def e2m1_round(x: np.ndarray) -> np.ndarray:
    """float32 values -> E2M1 codes, to nearest with ties to the even code, saturating (as nvfp4_planes.cu rounds)."""
    a = np.abs(x)
    c = ((a > 0.25).astype(np.uint8) + (a >= 0.75) + (a > 1.25) + (a >= 1.75) + (a > 2.5) + (a >= 3.5) + (a > 5.0)).astype(np.uint8)
    return c | np.where((x < 0) & (c > 0), 8, 0).astype(np.uint8)


def fp4q_rows(x: np.ndarray, gs: np.float32, col_weight: np.ndarray | None = None):
    """Rows [rows, K] (float32) -> (E2M1 codes [rows, K / 2], UE4M3 scales [rows, K / 16]): each 16-value group takes the
    scale of least squared error among the UE4M3 codes near amax / (6 gs) (the first such when tied, amax / 6 first).
    `col_weight` [K] (float32), when given, weighs each column's squared error (the mean square of its input)."""
    rows, K = x.shape
    G = K // 16
    if rows == 0 or K == 0:
        return np.empty((rows, K // 2), np.uint8), np.empty((rows, G), np.uint8)
    cw = None if col_weight is None else np.asarray(col_weight, np.float32).reshape(1, G, 16)
    sd_lut = UE4M3 * gs
    inv_lut = np.where(sd_lut > 0, np.float32(1) / np.where(sd_lut > 0, sd_lut, 1), 0).astype(np.float32)
    inv_all_finite = bool(np.isfinite(inv_lut).all())
    scale_div = np.float32(6) * gs
    y_dt = np.result_type(x.dtype, np.float32)
    e2_dt = np.result_type(x.dtype, sd_lut.dtype)
    err_dt = e2_dt if cw is None else np.result_type(e2_dt, cw.dtype)

    out_codes = np.empty((rows, K // 2), dtype=np.uint8)
    out_scales = np.empty((rows, G), dtype=np.uint8)

    chunk_rows = max(1, min(rows, _FP4Q_CHUNK // K))
    ag_buf = np.empty((chunk_rows, G, 16), dtype=x.dtype)
    y_buf = np.empty((chunk_rows, G, 16), dtype=y_dt)
    qv_buf = np.empty((chunk_rows, G, 16), dtype=y_dt)
    tmp_buf = np.empty((chunk_rows, G, 16), dtype=y_dt)
    mask_buf = np.empty((chunk_rows, G, 16), dtype=np.bool_)
    e2_buf = np.empty((chunk_rows, G, 16), dtype=err_dt) if err_dt != y_dt else None
    err_buf = np.empty((chunk_rows, G), dtype=err_dt)
    c_buf = np.empty((chunk_rows, G), dtype=np.int32)
    better_buf = np.empty((chunk_rows, G), dtype=np.bool_)
    ymax_buf = np.empty((chunk_rows, G), dtype=y_dt)

    zero_v = y_dt.type(0.0)
    half_v = y_dt.type(0.5)
    two_v = y_dt.type(2.0)
    four_v = y_dt.type(4.0)
    five_v = y_dt.type(5.0)
    six_v = y_dt.type(6.0)

    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        nr = r1 - r0
        gc = np.ascontiguousarray(x[r0:r1]).reshape(nr, G, 16)
        ag = ag_buf[:nr]
        np.abs(gc, out=ag)
        amax = ag.max(-1)
        c0 = ue4m3_round(amax / scale_div).astype(np.int32)

        y = y_buf[:nr]
        qv0 = qv_buf[:nr]
        tmp = tmp_buf[:nr]
        mask = mask_buf[:nr]
        err = err_buf[:nr]
        c = c_buf[:nr]
        better = better_buf[:nr]
        ym = ymax_buf[:nr]
        best_err = best_code = None

        for d in _FP4Q_ORDER:
            np.add(c0, d, out=c)
            np.clip(c, 0, 126, out=c)
            sd = sd_lut[c]
            inv = inv_lut[c]
            np.multiply(ag, inv[..., None], out=y)

            if inv_all_finite:
                np.multiply(amax, inv, out=ym)
                ymax = float(ym.max())
            else:
                ymax = 6.0

            # Piecewise E2M1 magnitude rounding on y >= 0: 0.5*rint(2y) on [0, 2], rint(y) on (2, 4], 4 or 6 above 4.
            qv = qv0
            if ymax <= 2.0:
                np.add(y, y, out=qv)
                np.rint(qv, out=qv)
                np.multiply(qv, half_v, out=qv)
            else:
                np.minimum(y, two_v, out=qv)
                np.add(qv, qv, out=qv)
                np.rint(qv, out=qv)
                np.multiply(qv, half_v, out=qv)

                np.maximum(y, two_v, out=tmp)
                if ymax > 4.0:
                    np.minimum(tmp, four_v, out=tmp)
                np.rint(tmp, out=tmp)
                np.subtract(tmp, two_v, out=tmp)
                np.add(qv, tmp, out=qv)

                if ymax > 5.0:
                    np.greater(y, five_v, out=mask)
                    qv = np.where(mask, six_v, qv)

            if not inv_all_finite:
                np.isnan(y, out=mask)
                if mask.any():
                    qv = np.where(mask, zero_v, qv)

            e2 = qv if e2_buf is None else e2_buf[:nr]
            np.multiply(qv, sd[..., None], out=e2)
            np.subtract(e2, ag, out=e2)
            np.multiply(e2, e2, out=e2)
            if cw is not None:
                np.multiply(e2, cw, out=e2)
            if best_err is None:
                best_err = np.sum(e2, axis=-1)
                best_code = c.copy()
            else:
                np.sum(e2, axis=-1, out=err)
                np.less(err, best_err, out=better)
                best_err = np.where(better, err, best_err)
                best_code = np.where(better, c, best_code)

        inv = inv_lut[best_code]
        q = e2m1_round(gc * inv[..., None]).reshape(nr, K)
        out_codes[r0:r1] = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
        out_scales[r0:r1] = best_code.astype(np.uint8)

    return out_codes, out_scales
