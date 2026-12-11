"""Fused attention forward kernel for MLX (mx.fast.metal_kernel): softmax(q k^T * scale) v without materialising the
score matrix. One threadgroup = one (batch, head) with its whole K / V in threadgroup memory, one thread = one query;
online softmax with fp32 accumulation. Inputs / outputs in the compute dtype.
Shapes: q, k, v [..., L, D] (same L for q and k), L <= 128, D <= 64 and even.
"""
import mlx.core as mx

_HDR = """
#include <metal_stdlib>
using namespace metal;
"""
_FWD = """
    const uint n = threadgroup_position_in_grid.x;
    const uint i = thread_position_in_threadgroup.x;
    threadgroup T Ks[L * D];
    threadgroup T Vs[L * D];
    const uint base = n * L * D;
    for (uint idx = i; idx < L * D; idx += TPG) { Ks[idx] = k[base + idx]; Vs[idx] = v[base + idx]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= L) return;
    const float sc = scale[0];
    float qr[D], acc[D];
    for (uint d = 0; d < D; d++) { qr[d] = float(q[base + i * D + d]) * sc; acc[d] = 0.f; }
    float m = -INFINITY, l = 0.f;
    for (uint j = 0; j < L; j++) {
        float s = 0.f;
        for (uint d = 0; d < D; d++) s += qr[d] * float(Ks[j * D + d]);
        const float mn = max(m, s);
        const float corr = exp(m - mn);
        const float p = exp(s - mn);
        l = l * corr + p;
        for (uint d = 0; d < D; d++) acc[d] = acc[d] * corr + p * float(Vs[j * D + d]);
        m = mn;
    }
    const float inv = 1.f / l;
    for (uint d = 0; d < D; d++) o[base + i * D + d] = T(acc[d] * inv);
    lse[n * L + i] = m + log(l);
"""

_k_fwd = mx.fast.metal_kernel(name='flash_fwd', input_names=['q', 'k', 'v', 'scale'], output_names=['o', 'lse'],
                              source=_FWD, header=_HDR)


def _cfg(q):
    *lead, L, D = q.shape
    N = 1
    for s in lead:
        N *= s
    assert L <= 128 and D <= 64, (L, D)
    assert D % 2 == 0
    tpg = ((L + 31) // 32) * 32
    return N, L, D, tpg, [('T', q.dtype), ('L', L), ('D', D), ('TPG', tpg)]


@mx.custom_function
def _flash(q, k, v, scale):
    N, L, D, tpg, tmpl = _cfg(q)
    o, lse = _k_fwd(inputs=[q, k, v, scale], template=tmpl, grid=(N * tpg, 1, 1), threadgroup=(tpg, 1, 1),
                    output_shapes=[q.shape, (N * L,)], output_dtypes=[q.dtype, mx.float32])
    return o, lse


def flash_attention(q, k, v, scale):
    """softmax(q k^T * scale) v for q, k, v [..., L, D] (no mask)."""
    return _flash(q, k, v, mx.array([scale], mx.float32))[0]
