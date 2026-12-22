"""numpy references of ik_llama.cpp's FP4 and FP8 CPU dequantisers (ik_llama.cpp 789e8921).

* MXFP4 (39): ``dequantize_row_mxfp4`` (iqk_quantize.cpp): d = ggml_e8m0_to_fp32_half(e)
  (2^(e - 128), e = 0 and 1 subnormal, e = 255 is 2^127), y = d * kvalues_mxfp4[nibble].
* NVFP4_KS (168): ``dequantize_row_nvfp4_ks``: d = row_scale * 0.5f * ggml_ue4m3_to_fp32(byte)
  (two fp32 products, left to right; the sign bit of the byte is ignored), y = d * kvalues.
* F8_E4M3_KS (169): ``ggml_fp8_e4m3_ks_to_fp32_row`` (ggml.c): y = e4m3(byte) * row_scale.
* F8_E4M3_B128 (170): ``ggml_fp8_e4m3_b128_to_fp32_row``: y = e4m3(byte) * block_scale.

Every value is one or two fp32 products of exact operands, so numpy's float32
arithmetic gives ik's bits. ``fill_rows`` turns random bytes into valid rows of
these types (finite scales, no E4M3 NaN codes); ``traits_to_float`` is ik's own
CPU function for a type, for the ones ggml.c keeps static.
"""

from __future__ import annotations

import numpy as np

F32 = np.float32
FP_TYPE_IDS = (39, 168, 169, 170)

# kvalues_mxfp4 (ggml-common.h): twice the E2M1 values
KVALUES_MXFP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], F32)


def e8m0_half(e: np.ndarray) -> np.ndarray:
    """ggml_e8m0_to_fp32_half (ggml-impl.h)."""
    e = np.asarray(e, np.uint32)
    u = np.where(e >= 2, (e - 1) << 23, np.where(e == 1, 0x00400000, 0x00200000))
    return u.astype(np.uint32).view(F32)


def ue4m3(x: np.ndarray) -> np.ndarray:
    """ggml_ue4m3_to_fp32 (ggml-impl.h): bits 3-6 exponent, 0-2 mantissa, bit 7 unused."""
    x = np.asarray(x, np.uint32)
    e, m = (x >> 3) & 0xF, x & 7
    normal = ((e + 120) << 23 | m << 20).astype(np.uint32).view(F32)
    return np.where(e == 0, m.astype(F32) * F32(1.0 / 512), normal).astype(F32)


def _e4m3_table() -> np.ndarray:
    """ggml_table_f8_e4m3 (ggml.c): E4M3 with bias 7, 0x7f and 0xff NaN."""
    t = np.empty(256, F32)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 0xF, b & 7
        v = m / 8 * 2.0**-6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = np.nan if (b & 0x7F) == 0x7F else (-v if s else v)
    return t


E4M3 = _e4m3_table()


def _f32(b: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(b).view("<f4")[..., 0].astype(F32)


def dequantize_fp(type_id: int, rows: np.ndarray, k: int) -> np.ndarray:
    """Packed rows uint8 [n, row_bytes] of 39 / 168 / 169 / 170 -> float32 [n, k]."""
    n = rows.shape[0]
    if type_id == 39:
        b = rows.reshape(n, k // 32, 17)
        d = e8m0_half(b[..., 0])[..., None]
        q = b[..., 1:]
        v = np.concatenate([KVALUES_MXFP4[q & 15], KVALUES_MXFP4[q >> 4]], axis=-1)
        return (d * v).astype(F32).reshape(n, k)
    if type_id == 168:
        rs = _f32(rows[:, 0:4].reshape(n, 1, 4))[:, :, None]  # [n, 1, 1]
        b = rows[:, 4:].reshape(n, k // 64, 36)
        d = ((rs * F32(0.5)).astype(F32) * ue4m3(b[..., 0:4])).astype(F32)  # [n, nb, 4]
        q = b[..., 4:].reshape(n, k // 64, 4, 8)
        v = np.concatenate([KVALUES_MXFP4[q & 15], KVALUES_MXFP4[q >> 4]], axis=-1)
        return (d[..., None] * v).astype(F32).reshape(n, k)
    if type_id == 169:
        s = _f32(rows[:, 0:4].reshape(n, 1, 4))
        return (E4M3[rows[:, 16:]] * s).astype(F32)
    if type_id == 170:
        b = rows.reshape(n, k // 128, 132)
        s = _f32(b[..., 0:4].reshape(n, k // 128, 1, 4))
        return (E4M3[b[..., 4:]] * s).astype(F32).reshape(n, k)
    raise ValueError(f"not an FP type: {type_id}")


def _scales(rng, shape, lo, hi):
    mag = np.exp(rng.uniform(np.log(lo), np.log(hi), size=shape))
    return (mag * rng.choice([-1.0, 1.0], size=shape)).astype("<f4")


def _no_nan(codes: np.ndarray) -> None:
    nan = (codes & 0x7F) == 0x7F
    codes[nan] ^= 0x01  # 0x7e / 0xfe: the largest finite magnitude


def fill_rows(
    type_id: int, a: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    """Random bytes uint8 [n, row_bytes] -> valid rows of the type (in place)."""
    n = a.shape[0]
    if type_id == 39:
        b = a.reshape(n, k // 32, 17)
        # exponents around 2^0 keep 12 * d finite; the edge exponents are tested apart
        b[..., 0] = rng.integers(100, 150, size=b.shape[:-1], dtype=np.uint8)
    elif type_id == 168:
        a[:, 0:4] = _scales(rng, (n, 1), 1e-4, 1e-2).view(np.uint8)
    elif type_id == 169:
        a[:, 0:16] = 0
        a[:, 0:4] = _scales(rng, (n, 1), 1e-4, 1e-2).view(np.uint8)
        _no_nan(a[:, 16:])
    elif type_id == 170:
        b = a.reshape(n, k // 128, 132)
        b[..., 0:4] = _scales(rng, (n, k // 128, 1), 1e-4, 1e-2).view(np.uint8)
        _no_nan(b[..., 4:])
    else:
        raise ValueError(f"not an FP type: {type_id}")
    return a


def mxfp4_r8_rows(rows: np.ndarray) -> np.ndarray:
    """MXFP4 rows uint8 [8 g, K / 32 * 17] -> MXFP4_R8 rows (ik's repack_mxfp4), for tests."""
    n, rb = rows.shape
    nb = rb // 17
    x = rows.reshape(n // 8, 8, nb, 17)
    y = np.empty((n // 8, nb, 136), np.uint8)
    y[..., 0:8] = x[..., 0].transpose(0, 2, 1)
    qs = x[..., 1:].reshape(n // 8, 8, nb, 4, 4)  # [g, k, ib, l, i]
    y[..., 8:] = qs.transpose(0, 2, 3, 1, 4).reshape(n // 8, nb, 128)
    return y.reshape(n, rb)
