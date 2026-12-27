// NVFP4 (W4A16) MoE kernels: decode and prefill on mma.sync, Hopper prefill on wgmma.
// Compiled with NVRTC (moe_w4.py), so no headers. Weights go in A, tokens in B ("swap AB").
//
// mma.m16n8k16 fragments, g = lane / 4, t = lane % 4:
//   A: {row g, k 2t..2t+1}, {row g+8, k 2t..2t+1}, {row g, k 2t+8..2t+9}, {row g+8, k 2t+8..2t+9}
//   B: {k 2t..2t+1, col g}, {k 2t+8..2t+9, col g};  C: (g, 2t), (g, 2t+1), (g+8, 2t), (g+8, 2t+1)
// Tiled weights: 1 KB per 16 rows x 128 k; lane reads bytes 16 lane (row g) and 512 + 16 lane (row g + 8).
// k order in each 8 inputs: mma 1 takes (3,7), (2,6), mma 2 takes (1,5), (0,4); activations use the same order.
// Decode is exact in fp16: e2m1 bits give value * 2^-14, times the e4m3 scale; the 2^14 and the global scale
// are applied to the fp32 result.

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

struct __align__(16) Vec4 {
    u32 v[4];
};

__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
    u32 d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ u32 hmul2(u32 a, u32 b) {
    u32 d;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ u32 pack_f16x2(float lo, float hi) {
    u32 d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}

__device__ __forceinline__ u16 to_bf16(float v) {
    u16 h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

__device__ __forceinline__ float round_bf16(float v) { return __uint_as_float((u32)to_bf16(v) << 16); }

// 8 e2m1 codes -> 4 fp16x2 (value * 2^-14): out[j] = codes (3 - j, 7 - j); needs the weights.BIT_POS order.
__device__ __forceinline__ void decode_word(u32 q, u32 out[4]) {
    out[0] = q & 0x8E008E00u;
    out[1] = (q << 3) & 0x8E008E00u;
    out[2] = ((q << 9) & 0x0E000E00u) | ((q << 2) & 0x80008000u);
    out[3] = ((q << 6) & 0x0E000E00u) | ((q << 1) & 0x80008000u);
}

// Two e4m3 scales (low 2 bytes of v) -> (scale 0, scale 0), (scale 1, scale 1) as fp16x2.
__device__ __forceinline__ void decode_scales(u32 v, u32& s_lo, u32& s_hi) {
    const u32 x = prmt(v, 0u, 0x4140u);
    // e4m3 -> fp16 bits = value * 2^-8, exact (subnormals too)
    u32 h = ((x & 0x007F007Fu) << 7) | ((x & 0x00800080u) << 8);
    h = hmul2(h, 0x5C005C00u);         // * 256, exact
    s_lo = prmt(h, 0u, 0x1010u);
    s_hi = prmt(h, 0u, 0x3232u);
}

__device__ __forceinline__ void mma_16816(float c[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float bf16_lo(u32 v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(u32 v) { return __uint_as_float(v & 0xFFFF0000u); }

__device__ __forceinline__ u16 to_f16(float v) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

__device__ __forceinline__ u32 smem_u32(const void* p) {
    u32 a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

__device__ __forceinline__ void cp_async16(u32 dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

// 8 bf16 activations -> fp16 B registers in the order (3,7), (2,6), (1,5), (0,4).
__device__ __forceinline__ Vec4 bf16x8_to_b_frag(Vec4 v) {
    Vec4 o;
    o.v[0] = pack_f16x2(bf16_hi(v.v[1]), bf16_hi(v.v[3]));
    o.v[1] = pack_f16x2(bf16_lo(v.v[1]), bf16_lo(v.v[3]));
    o.v[2] = pack_f16x2(bf16_hi(v.v[0]), bf16_hi(v.v[2]));
    o.v[3] = pack_f16x2(bf16_lo(v.v[0]), bf16_lo(v.v[2]));
    return o;
}

// Decode kernel. Item = (block of <= 8 tokens of one expert, TPI 16-row tiles; gate_up: a gate tile and its up
// tile). Each warp works alone on items w, w + all warps, ..., with its own cp.async pipeline of ST stages.
// Bit-identity: each output is summed by one warp over k in increasing order, independent of the other tokens.
template <int MODE, int K, int NOUT, int NW, int G, int ST, int TPI = 2>
__global__ void __launch_bounds__(NW * 32)
    moe_w4_kernel(const u16* __restrict__ X, const int* __restrict__ IDX, const u8* __restrict__ W,
                  const u8* __restrict__ S, const float* __restrict__ GSCALE, const float* __restrict__ TOPK_W,
                  void* __restrict__ OUT, int M) {
    constexpr int TOPK = 8, E = 128, MAXP = 64 * TOPK;
    constexpr int ROWS = MODE == 0 ? 2 * NOUT : NOUT;
    constexpr int TPE = ROWS / 16;
    constexpr int NSTEP = K / 128, SPI = NSTEP / G;
    constexpr int NP = MODE == 0 ? NOUT / 16 : NOUT / (16 * TPI);
    constexpr int WSTAGE = TPI * G * 1024, SSTAGE = TPI * G * 128;
    static_assert(K % 128 == 0 && NSTEP % G == 0 && ST >= 2, "k must split into whole stages");
    static_assert(TPI == 2 || (TPI == 1 && MODE == 1), "gate_up needs its gate and up tiles in one item");

    // Routing table: s_pairs = (token * 8 + slot) grouped by expert; s_blk[b] = e | first << 8 | count << 20.
    __shared__ int s_cnt[E], s_pos[E];
    __shared__ int s_pairs[MAXP];
    __shared__ int s_blk[E + MAXP / 8];
    __shared__ int s_nblk;
    extern __shared__ __align__(16) u8 smem[];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    for (int i = threadIdx.x; i < E; i += blockDim.x) s_cnt[i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < M * TOPK; i += blockDim.x) atomicAdd(&s_cnt[IDX[i]], 1);
    __syncthreads();
    if (warp == 0) {
        int c[4], pairs = 0, blocks = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c[j] = s_cnt[4 * lane + j];
            pairs += c[j];
            blocks += (c[j] + 7) / 8;
        }
        int pin = pairs, bin = blocks;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int pu = __shfl_up_sync(0xFFFFFFFFu, pin, d), bu = __shfl_up_sync(0xFFFFFFFFu, bin, d);
            if (lane >= d) pin += pu, bin += bu;
        }
        int pbase = pin - pairs, bbase = bin - blocks;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = 4 * lane + j;
            s_pos[e] = pbase;
            for (int i = 0; 8 * i < c[j]; ++i) s_blk[bbase++] = e | ((pbase + 8 * i) << 8) | (min(8, c[j] - 8 * i) << 20);
            pbase += c[j];
        }
        if (lane == 31) s_nblk = bin;
        __syncwarp();
        for (int i0 = 0; i0 < M * TOPK; i0 += 32) {
            const int i = i0 + lane;
            const int e = i < M * TOPK ? IDX[i] : -1 - lane;  // unique dummy past the end
            const u32 peers = __match_any_sync(0xFFFFFFFFu, e);
            const int rank = __popc(peers & ((1u << lane) - 1u));
            if (e >= 0) s_pairs[s_pos[e] + rank] = i;
            __syncwarp();
            if (e >= 0 && rank == 0) s_pos[e] += __popc(peers);
            __syncwarp();
        }
    }
    __syncthreads();
    const int items = s_nblk * NP;
    const int gw = blockIdx.x * NW + warp, TW = gridDim.x * NW;
    if (gw >= items) return;
    const int nitems = (items - gw + TW - 1) / TW;
    const int total = nitems * SPI;

    u8* my_w = smem + warp * ST * (WSTAGE + SSTAGE);
    u8* my_s = my_w + ST * WSTAGE;
    auto item = [&](int n, int& b, int& p) {
        const int i = gw + n * TW;
        b = i / NP;
        p = i % NP;
    };
    auto issue_stage = [&](int Q) {
        if (Q >= total) return;
        int b, p;
        item(Q / SPI, b, p);
        const int e = s_blk[b] & 127, s0 = (Q % SPI) * G;
        const u32 wdst = smem_u32(my_w + (Q % ST) * WSTAGE), sdst = smem_u32(my_s + (Q % ST) * SSTAGE);
#pragma unroll
        for (int a = 0; a < TPI; ++a) {
            const int row0 = MODE == 0 ? (a == 0 ? 16 * p : NOUT + 16 * p) : 16 * TPI * p + 16 * a;
            const size_t blk = ((size_t)e * TPE + row0 / 16) * NSTEP + s0;
#pragma unroll
            for (int i = 0; i < 2 * G; ++i)
                cp_async16(wdst + a * G * 1024 + (i * 32 + lane) * 16, W + blk * 1024 + (i * 32 + lane) * 16);
            if (lane < 8 * G) cp_async16(sdst + a * G * 128 + lane * 16, S + blk * 128 + lane * 16);
        }
    };
    // Lanes without a token load zeros (their result column is never stored).
    auto load_x = [&](int Q, Vec4 (&xr)[G][4]) {
        if (Q >= total) return;
        int b, p;
        item(Q / SPI, b, p);
        const int blk = s_blk[b];
        const int first = (blk >> 8) & 0xFFF, rows = blk >> 20;
        if (g < rows) {
            const int pair = s_pairs[first + g];
            const u16* src = X + (size_t)(MODE == 0 ? pair / TOPK : pair) * K + (Q % SPI) * G * 128 + t * 32;
#pragma unroll
            for (int j = 0; j < G; ++j)
#pragma unroll
                for (int w = 0; w < 4; ++w) xr[j][w] = *reinterpret_cast<const Vec4*>(src + j * 128 + w * 8);
        } else {
#pragma unroll
            for (int j = 0; j < G; ++j)
#pragma unroll
                for (int w = 0; w < 4; ++w) xr[j][w] = Vec4{{0u, 0u, 0u, 0u}};
        }
    };

    for (int Q = 0; Q < ST - 1; ++Q) {
        issue_stage(Q);
        cp_async_commit();  // empty groups too: wait_group counts groups
    }
    Vec4 xn[G][4];
    load_x(0, xn);

    float acc[2][4];
    for (int Q = 0; Q < total; ++Q) {
        if (Q % SPI == 0) {
#pragma unroll
            for (int a = 0; a < TPI; ++a)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[a][i] = 0.0f;
        }
        Vec4 xc[G][4];
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
            for (int w = 0; w < 4; ++w) xc[j][w] = MODE == 0 ? bf16x8_to_b_frag(xn[j][w]) : xn[j][w];
        load_x(Q + 1, xn);
        cp_async_wait<ST - 2>();
        __syncwarp();             // every lane's copies landed (a row's scales come from another lane)
        issue_stage(Q + ST - 1);
        cp_async_commit();

        const u8* ws = my_w + (Q % ST) * WSTAGE + lane * 16;
        const u8* ss = my_s + (Q % ST) * SSTAGE + g * 8 + 2 * t;
#pragma unroll
        for (int a = 0; a < TPI; ++a)
#pragma unroll
            for (int j = 0; j < G; ++j) {
                const Vec4 c0 = *reinterpret_cast<const Vec4*>(ws + (a * G + j) * 1024);
                const Vec4 c1 = *reinterpret_cast<const Vec4*>(ws + (a * G + j) * 1024 + 512);
                u32 sc0[2], sc1[2];
                decode_scales(*reinterpret_cast<const u16*>(ss + (a * G + j) * 128), sc0[0], sc0[1]);
                decode_scales(*reinterpret_cast<const u16*>(ss + (a * G + j) * 128 + 64), sc1[0], sc1[1]);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    u32 P[4], R[4];
                    decode_word(c0.v[w], P);
                    decode_word(c1.v[w], R);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        P[i] = hmul2(P[i], sc0[w >> 1]);
                        R[i] = hmul2(R[i], sc1[w >> 1]);
                    }
                    mma_16816(acc[a], P[0], R[0], P[1], R[1], xc[j][w].v[0], xc[j][w].v[1]);
                    mma_16816(acc[a], P[2], R[2], P[3], R[3], xc[j][w].v[2], xc[j][w].v[3]);
                }
            }
        if (Q % SPI != SPI - 1) continue;

        // Epilogue: acc[a][i] = (row g + 8 (i / 2), token 2t + i % 2).
        int b, p;
        item(Q / SPI, b, p);
        const int blk = s_blk[b];
        const int e = blk & 127, first = (blk >> 8) & 0xFFF, rows = blk >> 20;
        const float out_scale = GSCALE[e] * 16384.0f;  // 2^14 undoes the decode offset
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = g + 8 * (i >> 1);
            const int li = 2 * t + (i & 1);
            if (li < rows) {
                const int pair = s_pairs[first + li];
                if (MODE == 0) {
                    const float gv = round_bf16(acc[0][i] * out_scale);
                    const float uv = round_bf16(acc[1][i] * out_scale);
                    const float h = (tanhf(gv / 4.0f) * 4.0f) * (1.0f / (1.0f + expf(-gv))) *
                                    (tanhf(uv / 25.0f) * 25.0f);
                    // stored as fp16 in the down kernel's B order: 8q + j -> 8q + (6, 4, 2, 0, 7, 5, 3, 1)[j]
                    const int n = 16 * p + row, j = n & 7;
                    reinterpret_cast<u16*>(OUT)[(size_t)pair * NOUT + (n & ~7) + (j < 4 ? 6 - 2 * j : 15 - 2 * j)] =
                        to_f16(round_bf16(h));
                } else {
                    const float wgt = TOPK_W[pair];
#pragma unroll
                    for (int a = 0; a < TPI; ++a)
                        reinterpret_cast<float*>(OUT)[(size_t)pair * NOUT + 16 * TPI * p + 16 * a + row] =
                            round_bf16(acc[a][i] * out_scale) * wgt;
                }
            }
        }
    }
    cp_async_wait<0>();  // no copies in flight at exit
}

// Prefill kernel: pairs sorted by expert into blocks of BM rows (moe.align_by_expert); one CTA = one block x
// NW x TPW x 16 weight rows. Activations (fp16, B order) are shared via smem; empty 8-row groups are skipped.
// Smem chunk c of activation row r is stored at act_chunk(r, c) to avoid bank conflicts.
// Output: MODE 0 h fp16 in down's order; MODE 1 bf16(h W2^T), unweighted. Same sum order as the decode kernel.
__device__ __forceinline__ int act_chunk(int r, int c) { return c ^ (((c >> 3) & 1) << 1) ^ (r & 1); }

__device__ __forceinline__ void cp_async16_zfill(u32 dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}

template <int MODE, int K, int NOUT, int BM, int ST, int NW, int TPW>
__global__ void __launch_bounds__(NW * 32)
    moe_w4_sorted_kernel(const u16* __restrict__ X, const int* __restrict__ ORDER, const int* __restrict__ BLOCKS,
                         int NB, const u8* __restrict__ W, const u8* __restrict__ S, const float* __restrict__ GSCALE,
                         u16* __restrict__ OUT) {
    constexpr int TOPK = 8, NB8 = BM / 8, HALF = TPW / 2;
    constexpr int ROWS = MODE == 0 ? 2 * NOUT : NOUT;
    constexpr int TPE = ROWS / 16, NSTEP = K / 128;
    constexpr int ASTAGE = BM * 256;
    constexpr int WSTAGE = TPW * (1024 + 128);          // per warp: TPW code tiles, then their scales
    static_assert(K % 128 == 0 && BM % 8 == 0 && BM <= NW * 32 && ST >= 2 && TPW % 2 == 0, "shapes");
    static_assert((NOUT / (MODE == 0 ? 16 * HALF : 16 * TPW)) % NW == 0, "row groups must split over the warps");

    const int b = blockIdx.y;
    const int e = BLOCKS[b];
    if (e < 0) return;
    const int first = BLOCKS[NB + b], nrows = BLOCKS[2 * NB + b];
    const int rows8 = (nrows + 7) & ~7;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int p = blockIdx.x * NW + warp;
    // gate_up: gate tiles, then the matching up tiles
    auto tile_row = [&](int a) {
        return MODE == 0 ? (a < HALF ? 16 * (HALF * p + a) : NOUT + 16 * (HALF * p + a - HALF)) : 16 * (TPW * p + a);
    };

    extern __shared__ __align__(16) u8 smem[];
    __shared__ int s_pair[BM], s_src[BM];
    if (threadIdx.x < BM) {
        const int r = threadIdx.x;
        const int pair = r < nrows ? ORDER[first + r] : -1;
        s_pair[r] = pair;
        s_src[r] = pair < 0 ? -1 : (MODE == 0 ? pair / TOPK : pair);
    }
    __syncthreads();
    u8* s_act = smem;
    u8* s_w = smem + ST * ASTAGE + warp * ST * WSTAGE;

    auto issue_stage = [&](int s) {
        if (s >= NSTEP) return;
        // unused rows are zero-filled
        const u32 adst = smem_u32(s_act + (s % ST) * ASTAGE);
        for (int i = threadIdx.x; i < rows8 * 16; i += NW * 32) {
            const int r = i >> 4, c = i & 15, src = s_src[r];
            cp_async16_zfill(adst + r * 256 + act_chunk(r, c) * 16, X + (size_t)max(src, 0) * K + s * 128 + c * 8,
                             src >= 0);
        }
        const u32 wdst = smem_u32(s_w + (s % ST) * WSTAGE);
#pragma unroll
        for (int a = 0; a < TPW; ++a) {
            const size_t blk = ((size_t)e * TPE + tile_row(a) / 16) * NSTEP + s;
            cp_async16(wdst + a * 1024 + lane * 16, W + blk * 1024 + lane * 16);
            cp_async16(wdst + a * 1024 + 512 + lane * 16, W + blk * 1024 + 512 + lane * 16);
            if (lane < 8) cp_async16(wdst + TPW * 1024 + a * 128 + lane * 16, S + blk * 128 + lane * 16);
        }
    };

    float acc[TPW][NB8][4];
#pragma unroll
    for (int a = 0; a < TPW; ++a)
#pragma unroll
        for (int nb = 0; nb < NB8; ++nb)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[a][nb][i] = 0.0f;

    for (int s = 0; s < ST - 1; ++s) {
        issue_stage(s);
        cp_async_commit();
    }
    for (int s = 0; s < NSTEP; ++s) {
        cp_async_wait<ST - 2>();
        __syncthreads();          // all copies landed, and stage s - 1's slot is free
        issue_stage(s + ST - 1);
        cp_async_commit();

        const u8* ws = s_w + (s % ST) * WSTAGE;
        const u8* as = s_act + (s % ST) * ASTAGE;
        u32 sc0[TPW][2], sc1[TPW][2];
#pragma unroll
        for (int a = 0; a < TPW; ++a) {
            const u8* ss = ws + TPW * 1024 + a * 128 + g * 8 + 2 * t;
            decode_scales(*reinterpret_cast<const u16*>(ss), sc0[a][0], sc0[a][1]);
            decode_scales(*reinterpret_cast<const u16*>(ss + 64), sc1[a][0], sc1[a][1]);
        }
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            u32 P[TPW][4], R[TPW][4];
#pragma unroll
            for (int a = 0; a < TPW; ++a) {
                decode_word(*reinterpret_cast<const u32*>(ws + a * 1024 + lane * 16 + 4 * w), P[a]);
                decode_word(*reinterpret_cast<const u32*>(ws + a * 1024 + 512 + lane * 16 + 4 * w), R[a]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    P[a][i] = hmul2(P[a][i], sc0[a][w >> 1]);
                    R[a][i] = hmul2(R[a][i], sc1[a][w >> 1]);
                }
            }
#pragma unroll
            for (int nb = 0; nb < NB8; ++nb) {
                if (nb * 8 >= nrows) break;
                const int r = nb * 8 + g;
                const Vec4 x = *reinterpret_cast<const Vec4*>(as + r * 256 + act_chunk(r, 4 * t + w) * 16);
#pragma unroll
                for (int a = 0; a < TPW; ++a) {
                    mma_16816(acc[a][nb], P[a][0], R[a][0], P[a][1], R[a][1], x.v[0], x.v[1]);
                    mma_16816(acc[a][nb], P[a][2], R[a][2], P[a][3], R[a][3], x.v[2], x.v[3]);
                }
            }
        }
    }
    cp_async_wait<0>();

    const float out_scale = GSCALE[e] * 16384.0f;  // 2^14 undoes the decode offset
#pragma unroll
    for (int nb = 0; nb < NB8; ++nb)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = g + 8 * (i >> 1), li = nb * 8 + 2 * t + (i & 1);
            if (li >= nrows) continue;
            const size_t pair = s_pair[li];
            if (MODE == 0) {
#pragma unroll
                for (int a = 0; a < HALF; ++a) {
                    const float gv = round_bf16(acc[a][nb][i] * out_scale);
                    const float uv = round_bf16(acc[a + HALF][nb][i] * out_scale);
                    const float h = (tanhf(gv / 4.0f) * 4.0f) * (1.0f / (1.0f + expf(-gv))) *
                                    (tanhf(uv / 25.0f) * 25.0f);
                    const int n = 16 * (HALF * p + a) + row, j = n & 7;
                    OUT[pair * NOUT + (n & ~7) + (j < 4 ? 6 - 2 * j : 15 - 2 * j)] = to_f16(round_bf16(h));
                }
            } else {
#pragma unroll
                for (int a = 0; a < TPW; ++a)
                    OUT[pair * NOUT + 16 * (TPW * p + a) + row] = to_bf16(acc[a][nb][i] * out_scale);
            }
        }
}

// Hopper prefill kernel: moe_w4_sorted_kernel on wgmma. A = decoded weights in registers (warp i of a
// warpgroup holds rows 16i.., the mma A layout); B = tokens in smem; D = fp32 in registers (mma C layout per 8 cols).
// B, no swizzle: k16 step m, core matrix (8 rows x 16 B) (rg, u) at m * BN * 32 + rg * 256 + u * 128.
// Activations are permuted per 128 k (wg_pos) to match the k order of the A registers.

#ifdef NANO_WGMMA
typedef unsigned long long u64;

// storage position of input n (0..127) within its k step
__device__ __forceinline__ int wg_pos(int n) {
    const int t = (n >> 5) & 3, w = (n >> 3) & 3, r = n & 7;
    const int half = ((r >> 1) & 1) ^ 1, upper = (r & 1) ^ 1, i = r >> 2;
    return 32 * w + 16 * half + 8 * upper + 2 * t + i;
}

// smem matrix descriptor, no swizzle; fields in 16-byte units
__device__ __forceinline__ u64 smem_desc(u32 addr, u32 lbo, u32 sbo) {
    return (u64)((addr & 0x3FFFF) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32);
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
// orders cp.async writes (generic proxy) before wgmma reads (async proxy)
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// keeps the compiler from moving accumulator accesses across the async wgmma
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }

// D[64 x N] += A[64 x 16] B[16 x N]; one specialization per N is generated by moe_w4.py.
template <int N>
__device__ __forceinline__ void wgmma_m64k16(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc);
// @WGMMA_SPECIALIZATIONS@

template <int MODE, int K, int NOUT, int BN, int ST, int NWG, int EPI>
__global__ void __launch_bounds__(NWG * 128)
    moe_w4_wgmma_kernel(const u16* __restrict__ X, const int* __restrict__ ORDER, const int* __restrict__ BLOCKS,
                        int NB, const u8* __restrict__ W, const u8* __restrict__ S, const float* __restrict__ GSCALE,
                        u16* __restrict__ OUT) {
    constexpr int TOPK = 8;
    constexpr int ROWS = MODE == 0 ? 2 * NOUT : NOUT;
    constexpr int TPE = ROWS / 16, NSTEP = K / 128;
    constexpr int ASTAGE = BN * 256;
    constexpr int WSTAGE = 2 * (1024 + 128);           // per warp: 2 code tiles, then their scales
    constexpr int NACC = BN / 2;
    static_assert(K % 128 == 0 && BN % 16 == 0 && BN <= 256 && ST >= 2, "shapes");

    const int b = blockIdx.y;
    const int e = BLOCKS[b];
    if (e < 0) return;
    const int first = BLOCKS[NB + b], nrows = BLOCKS[2 * NB + b];
    const int rows8 = (nrows + 7) & ~7;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wg = warp >> 2, wiw = warp & 3;  // warpgroup, warp inside it
    const int q = blockIdx.x * NWG + wg;
    // gate_up: gate tile, then the matching up tile
    auto tile_row = [&](int a) {
        return MODE == 0 ? a * NOUT + 64 * q + 16 * wiw : 128 * q + 64 * a + 16 * wiw;
    };

    extern __shared__ __align__(128) u8 smem[];
    __shared__ int s_pair[BN], s_src[BN];
    for (int r = threadIdx.x; r < BN; r += NWG * 128) {
        const int pair = r < nrows ? ORDER[first + r] : -1;
        s_pair[r] = pair;
        s_src[r] = pair < 0 ? -1 : (MODE == 0 ? pair / TOPK : pair);
    }
    __syncthreads();
    u8* s_act = smem;
    u8* s_w = smem + ST * ASTAGE + warp * ST * WSTAGE;

    auto issue_stage = [&](int s) {
        if (s >= NSTEP) return;
        // 8 threads per core matrix; rows without a pair are zero-filled, rows8..BN-1 are never stored
        const u32 adst = smem_u32(s_act + (s % ST) * ASTAGE);
        for (int i = threadIdx.x; i < rows8 * 16; i += NWG * 128) {
            const int r = 8 * (i >> 7) + (i & 7), c = (i >> 3) & 15, src = s_src[r];
            const u32 dst = adst + (c >> 1) * (BN * 32) + (r >> 3) * 256 + (c & 1) * 128 + (r & 7) * 16;
            cp_async16_zfill(dst, X + (size_t)max(src, 0) * K + s * 128 + c * 8, src >= 0);
        }
        const u32 wdst = smem_u32(s_w + (s % ST) * WSTAGE);
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            const size_t blk = ((size_t)e * TPE + tile_row(a) / 16) * NSTEP + s;
            cp_async16(wdst + a * 1024 + lane * 16, W + blk * 1024 + lane * 16);
            cp_async16(wdst + a * 1024 + 512 + lane * 16, W + blk * 1024 + 512 + lane * 16);
            if (lane < 8) cp_async16(wdst + 2048 + a * 128 + lane * 16, S + blk * 128 + lane * 16);
        }
    };

    float acc[2][NACC];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int i = 0; i < NACC; ++i) acc[a][i] = 0.0f;

    for (int s = 0; s < ST - 1; ++s) {
        issue_stage(s);
        cp_async_commit();
    }
    for (int s = 0; s < NSTEP; ++s) {
        cp_async_wait<ST - 2>();
        fence_async_smem();       // make them visible to wgmma (async proxy)
        __syncthreads();
        // Stage s - 1's buffers are refilled after word 0 (below), once their wgmmas are done.

        const u8* ws = s_w + (s % ST) * WSTAGE;
        const u32 abase = smem_u32(s_act + (s % ST) * ASTAGE);
        u32 sc0[2][2], sc1[2][2];
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            const u8* ss = ws + 2048 + a * 128 + g * 8 + 2 * t;
            decode_scales(*reinterpret_cast<const u16*>(ss), sc0[a][0], sc0[a][1]);
            decode_scales(*reinterpret_cast<const u16*>(ss + 64), sc1[a][0], sc1[a][1]);
        }
        u32 P[2][2][4], R[2][2][4];  // [register set][tile]: A fragments of rows g, g + 8
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int z = w & 1;  // decoding word w + 1 overlaps word w's wgmmas
            if (w >= 1) wgmma_wait<1>();
            if (w == 1) {                 // stage s - 1 done by every warpgroup: refill
                __syncthreads();
                issue_stage(s + ST - 1);
                cp_async_commit();
            }
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                decode_word(*reinterpret_cast<const u32*>(ws + a * 1024 + lane * 16 + 4 * w), P[z][a]);
                decode_word(*reinterpret_cast<const u32*>(ws + a * 1024 + 512 + lane * 16 + 4 * w), R[z][a]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    P[z][a][i] = hmul2(P[z][a][i], sc0[a][w >> 1]);
                    R[z][a][i] = hmul2(R[z][a][i], sc1[a][w >> 1]);
                }
            }
            wgmma_fence();
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const u64 desc = smem_desc(abase + (2 * w + half) * (BN * 32), 128, 256);
#pragma unroll
                for (int a = 0; a < 2; ++a)
                    wgmma_m64k16<BN>(acc[a], P[z][a][2 * half], R[z][a][2 * half], P[z][a][2 * half + 1],
                                     R[z][a][2 * half + 1], desc);
            }
            wgmma_commit();
        }
    }
    wgmma_wait<0>();
    cp_async_wait<0>();
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int i = 0; i < NACC; ++i) reg_fence(acc[a][i]);

    // Epilogue: acc[a][4 nb + i] = (row g + 8 (i / 2), token 8 nb + 2t + i % 2). EPI 1 stages the outputs in smem
    // for 16-byte stores (gate_up needs NWG even).
    constexpr bool STAGED = EPI == 1 && (MODE == 1 || NWG % 2 == 0);
    constexpr int COLS = MODE == 0 ? NWG * 64 : NWG * 128;
    constexpr int RSTRIDE = COLS * 2 + 16;                  // +16: banks
    const int base = COLS * blockIdx.x;
    const float out_scale = GSCALE[e] * 16384.0f;  // 2^14 undoes the decode offset
    if (STAGED) __syncthreads();  // pipeline buffers are free
#pragma unroll
    for (int nb = 0; nb < BN / 8; ++nb) {
        if (nb * 8 >= nrows) break;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = 16 * wiw + g + 8 * (i >> 1), li = nb * 8 + 2 * t + (i & 1);
            if (li >= nrows) continue;
            const size_t pair = s_pair[li];
            const float v0 = acc[0][4 * nb + i] * out_scale, v1 = acc[1][4 * nb + i] * out_scale;
            u16* srow = reinterpret_cast<u16*>(smem + li * RSTRIDE);
            if (MODE == 0) {
                const float gv = round_bf16(v0), uv = round_bf16(v1);
                const float h = (tanhf(gv / 4.0f) * 4.0f) * (1.0f / (1.0f + expf(-gv))) * (tanhf(uv / 25.0f) * 25.0f);
                const int n = 64 * q + row;
                const int at = (n & ~127) + wg_pos(n & 127);
                if (STAGED)
                    srow[at - base] = to_f16(round_bf16(h));
                else
                    OUT[pair * NOUT + at] = to_f16(round_bf16(h));
            } else {
                const int r0 = 128 * q + row;
                if (STAGED) {
                    srow[r0 - base] = to_bf16(v0);
                    srow[r0 + 64 - base] = to_bf16(v1);
                } else {
                    OUT[pair * NOUT + r0] = to_bf16(v0);
                    OUT[pair * NOUT + r0 + 64] = to_bf16(v1);
                }
            }
        }
    }
    if (STAGED) {
        __syncthreads();
        constexpr int CH = COLS * 2 / 16;
        for (int idx = threadIdx.x; idx < nrows * CH; idx += NWG * 128) {
            const int li = idx / CH, c = idx - li * CH;
            const Vec4 v = *reinterpret_cast<const Vec4*>(smem + li * RSTRIDE + c * 16);
            *reinterpret_cast<Vec4*>(OUT + (size_t)s_pair[li] * NOUT + base + c * 8) = v;
        }
    }
}
#endif  // NANO_WGMMA
