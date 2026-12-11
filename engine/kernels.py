"""Fused Metal kernels for the per-frame decoder step (mx.fast.metal_kernel). fp32 throughout, no quantization.

mamba_step: one Mamba-2 residual layer of the recurrent decoder (RMSNorm -> in_proj -> causal conv state shift ->
            SiLU -> SSM state update -> D skip -> gated RMSNorm -> out_proj -> residual) for R rows, one threadgroup
            (256 threads) per row. Replaces ~15 MLX kernels per layer.
lane_ar:    the 16-lane within-frame autoregression + decode rule pick for R
            rows, one threadgroup per row. Replaces ~100 MLX kernels per frame.
"""
import mlx.core as mx

# ------------------------------------------------------------------ Mamba-2 step
_MAMBA_SRC = r"""
    const uint r = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;          // 0..255
    threadgroup float xs[256];
    threadgroup float u[256];
    threadgroup float zx[1160];
    threadgroup float xbc[640];
    threadgroup float y[512];
    threadgroup float red[256];
    threadgroup float dts[8];

    // 1. load x, RMSNorm(x) * nw
    float xv = x[r * 256 + tid];
    xs[tid] = xv;
    red[tid] = xv * xv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float inv = metal::rsqrt(red[0] / 256.0f + 1e-5f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    u[tid] = xv * inv * nw[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. in_proj: zx[o] = sum_i u[i] * win[i, o]   (win [256, 1160] in -> out)
    for (uint o = tid; o < 1160; o += 256) {
        float acc = 0.0f;
        for (uint i = 0; i < 256; ++i) acc += u[i] * win[i * 1160 + o];
        zx[o] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. conv state shift + depthwise conv + SiLU (channels = zx[512 .. 1152))
    for (uint c = tid; c < 640; c += 256) {
        uint b = (r * 640 + c) * 4;
        float s1 = cst[b + 1], s2 = cst[b + 2], s3 = cst[b + 3], s4 = zx[512 + c];
        cnew[b] = s1; cnew[b + 1] = s2; cnew[b + 2] = s3; cnew[b + 3] = s4;
        float v = s1 * cw[c * 4] + s2 * cw[c * 4 + 1] + s3 * cw[c * 4 + 2] + s4 * cw[c * 4 + 3] + cb[c];
        xbc[c] = v / (1.0f + metal::exp(-v));
    }
    if (tid < 8) {
        float d = zx[1152 + tid] + dtb[tid];
        dts[tid] = d > 20.0f ? d : metal::precise::log(1.0f + metal::precise::exp(d));     // softplus (torch threshold 20)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. SSM: S[h,p,n] = S * exp(A_h dt_h) + x[h,p] dt_h B[n];  y[h,p] = sum_n S C[n] + x D_h
    for (uint hp = tid; hp < 512; hp += 256) {
        uint h = hp / 64;
        float dt = dts[h];
        float dA = metal::exp(Aneg[h] * dt);
        float xd = xbc[hp] * dt;
        float acc = 0.0f;
        uint base = (r * 512 + hp) * 64;
        for (uint n = 0; n < 64; ++n) {
            float sv = sst[base + n] * dA + xd * xbc[512 + n];
            snew[base + n] = sv;
            acc += sv * xbc[576 + n];
        }
        y[hp] = acc + xbc[hp] * Dp[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. gated RMSNorm: g = y * silu(z); g * rsqrt(mean g^2 + eps) * gw
    float g0 = y[tid] * (zx[tid] / (1.0f + metal::exp(-zx[tid])));
    float g1 = y[tid + 256] * (zx[tid + 256] / (1.0f + metal::exp(-zx[tid + 256])));
    red[tid] = g0 * g0 + g1 * g1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float ginv = metal::rsqrt(red[0] / 512.0f + 1e-5f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    y[tid] = g0 * ginv * gw[tid];
    y[tid + 256] = g1 * ginv * gw[tid + 256];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. out_proj (wout [512, 256]) + residual
    float acc = 0.0f;
    for (uint i = 0; i < 512; ++i) acc += y[i] * wout[i * 256 + tid];
    xo[r * 256 + tid] = xs[tid] + acc;
"""

_mamba_kernel = mx.fast.metal_kernel(
    name="bms_mamba_step",
    input_names=["x", "nw", "win", "cw", "cb", "dtb", "Aneg", "Dp", "gw", "wout", "cst", "sst"],
    output_names=["xo", "cnew", "snew"],
    source=_MAMBA_SRC,
)


def mamba_step(x, P, cst, sst):
    """x [R, 256]; P layer params dict (see pack_mamba); cst [R, 640, 4]; sst [R, 8, 64, 64] -> (x', cst', sst')."""
    R = x.shape[0]
    xo, cnew, snew = _mamba_kernel(
        inputs=[x, P["nw"], P["win"], P["cw"], P["cb"], P["dtb"], P["Aneg"], P["Dp"], P["gw"], P["wout"], cst, sst],
        grid=(R * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(R, 256), (R, 640, 4), (R, 8, 64, 64)],
        output_dtypes=[mx.float32] * 3)
    return xo, cnew, snew


def pack_mamba(W, stack, i):
    p = f"{stack}.mixers.{i}"
    P = dict(nw=W[f"{stack}.norms.{i}.weight"], win=W[p + ".in_proj.weight"].T, cw=W[p + ".conv.weight"][:, 0],
             cb=W[p + ".conv.bias"], dtb=W[p + ".dt_bias"], Aneg=-mx.exp(W[p + ".A_log"]), Dp=W[p + ".D"],
             gw=W[p + ".norm.weight"], wout=W[p + ".out_proj.weight"].T)
    P = {k: mx.array(v.astype(mx.float32)) for k, v in P.items()}
    P = {k: mx.contiguous(v) for k, v in P.items()}
    mx.eval(list(P.values()))
    return P


# ------------------------------------------------------------------ lane-by-lane AR + pick
_LAR_HDR = r"""
inline float bms_erf(float x) {
    // erf via erfc rational approximation (Numerical Recipes erfcc), |rel err| < 1.2e-7
    float z = metal::fabs(x);
    float t = 1.0f / (1.0f + 0.5f * z);
    float ans = t * metal::exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f +
                t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f +
                t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0.0f ? 1.0f - ans : ans - 1.0f;
}
"""

_LAR_SRC = r"""
    const uint r = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;          // 0..255
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;             // 0..7
    threadgroup float part[8][8];
    threadgroup int pick;
    float exv = ex[r * 256 + tid];
    float acc = 0.0f;
    for (uint j = 0; j < 16; ++j) {
        float hv = exv + acc + lanew[j * 256 + tid];
        hv = 0.5f * hv * (1.0f + bms_erf(hv * 0.70710678118654752f));
        for (uint c = 0; c < 8; ++c) {
            float v = metal::simd_sum(hv * ow[c * 256 + tid]);
            if (lane == 0) part[sg][c] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float lp[4];
            float mx_ = -INFINITY;
            uint gb = (r * 16 + j) * 4;
            for (uint q = 0; q < 4; ++q) {
                int e = grp[gb + q];
                float d = ob[e];
                for (uint s = 0; s < 8; ++s) d += part[s][e];
                float v = raw[(r * 16 + j) * 8 + e] + d + tg[r * 16 + j] * lpr[gb + q];
                if (uns[gb + q]) v = -INFINITY;
                lp[q] = v;
                mx_ = metal::max(mx_, v);
            }
            float se = 0.0f;
            for (uint q = 0; q < 4; ++q) se += metal::exp(lp[q] - mx_);
            float lse = mx_ + metal::log(se);
            int best = 0;
            float bs = -INFINITY;
            for (uint q = 0; q < 4; ++q) {
                float sc = (lp[q] - lse) * itemp[0] + nz[gb + q];
                if (sc > bs) { bs = sc; best = (int)q; }
            }
            int e = grp[gb + best];
            pred[r * 16 + j] = e;
            pick = e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc += E[(pick + 8 * (int)j) * 256 + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_lar_kernel = mx.fast.metal_kernel(
    name="bms_lane_ar",
    input_names=["ex", "raw", "grp", "uns", "lpr", "tg", "nz", "itemp", "lanew", "ow", "ob", "E"],
    output_names=["pred"],
    header=_LAR_HDR,
    source=_LAR_SRC,
)


def lane_ar(ex, raw, group, unseen, lpr, tg, nz, temp, P):
    """ex [R, 256] = lar.x(feat); raw [R, 16, 8]; group [R, 16, 4] int32 edge ids; unseen [R, 16, 4] bool; lpr [R, 16, 4]
    log prior; tg [R, 16] tau; nz [R, 16, 4] noise -> pred [R, 16] int32 edge ids."""
    R = ex.shape[0]
    (pred,) = _lar_kernel(
        inputs=[ex, raw, group.astype(mx.int32), unseen, lpr, tg, nz, mx.array([1.0 / temp], mx.float32),
                P["lanew"], P["ow"], P["ob"], P["E"]],
        grid=(R * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(R, 16)], output_dtypes=[mx.int32])
    return pred


def pack_lar(W):
    P = dict(lanew=W["den.lar.lane.weight"], ow=W["den.lar.o.weight"], ob=W["den.lar.o.bias"], E=W["den.lar.e.weight"])
    P = {k: mx.contiguous(v.astype(mx.float32)) for k, v in P.items()}
    mx.eval(list(P.values()))
    return P
