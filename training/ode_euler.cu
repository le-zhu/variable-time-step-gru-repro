// FP32 fused 1-step explicit Euler ODE-RNN forward and discrete reverse recurrence.
// Architecture matches ODERNN(hidden_size=47, ode_width=68): 15,873 parameters.
// One cooperative block (288 threads = 72 x 4-lane groups) owns one trajectory.
constexpr int H = 47, M = 68;
constexpr int A = 0, AB = A + M * H, C = AB + M, W = C + H * M, B = W + 3 * H * 4, U = B + 3 * H;
constexpr int HEAD = U + 3 * H * H, HB = HEAD + 32 * H, MID = HB + 32, MB = MID + 16 * 32, OUT = MB + 16;

// Forward tape layout per step [batch, width - 1, RECORD]:
constexpr int S0 = 0, ACT = H, END = H + M, Z = 2 * H + M, R = 3 * H + M, G = 4 * H + M;
constexpr int NEXT = 5 * H + M, V = 6 * H + M, Q = V + 32, FEAT = Q + 16, RECORD = FEAT + 4;

// Reverse adjoint layout per step [batch, width - 1, ADW]:
constexpr int ADZ = 0, ADR = H, ADG = 2 * H, ADV = 3 * H, ADQ = ADV + 32, ADY = ADQ + 16;
constexpr int ADA = ADY + 1, ADC = ADA + M, ADW = ADC + H;

__device__ float group(float v) {
    v += __shfl_down_sync(0xffffffff, v, 2, 4);
    v += __shfl_down_sync(0xffffffff, v, 1, 4);
    return v;
}
__device__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float dsilu(float x) {
    float s = sig(x);
    return s * (1.f + x * (1.f - s));
}

template <int N>
struct Dot {
    float w[(N + 3) / 4];
    __device__ void load(const float* p, int id, int lane, int rows, bool transpose = false) {
        #pragma unroll
        for (int j = 0; j < (N + 3) / 4; j++) {
            int i = j * 4 + lane;
            w[j] = (id < rows && i < N) ? p[transpose ? i * rows + id : id * N + i] : 0.f;
        }
    }
    __device__ float eval(const float* x, int lane) const {
        float v = 0.f;
        #pragma unroll
        for (int j = 0; j < (N + 3) / 4; j++) {
            int i = j * 4 + lane;
            if (i < N) v = fmaf(w[j], x[i], v);
        }
        return group(v);
    }
};

struct Scratch {
    float s[H], act[M], reset[H], tmp[H], head[32], mid[16];
};

extern "C" __global__ void euler_solve(
    const float* x, const int* teacher, const float* w, float* pred, float* tape, int width, int record) {
    const int id = threadIdx.x / 4, lane = threadIdx.x % 4, b = blockIdx.x;
    Dot<H> fa;
    Dot<M> fc;
    Dot<H> uz, ur, ug, head;
    Dot<32> mid;
    Dot<16> out;
    fa.load(w + A, id, lane, M);
    fc.load(w + C, id, lane, H);
    uz.load(w + U, id, lane, H);
    ur.load(w + U + H * H, id, lane, H);
    ug.load(w + U + 2 * H * H, id, lane, H);
    head.load(w + HEAD, id, lane, 32);
    mid.load(w + MID, id, lane, 16);
    out.load(w + OUT, id, lane, 1);

    __shared__ Scratch a;
    __shared__ float feedback;
    if (!lane && id < H) a.s[id] = 0.f;
    if (!threadIdx.x) feedback = pred[b * width] = x[b * width * 6 + 4];
    __syncthreads();

    for (int j = 0; j < width - 1; j++) {
        const int index = b * (width - 1) + j;
        const float* o = x + 6 * (b * width + j);
        const float dt = o[5];
        float* rec = record ? tape + index * RECORD : nullptr;

        if (record && !lane && id < H) rec[S0 + id] = a.s[id];
        float av = fa.eval(a.s, lane);
        if (!lane && id < M) {
            float actv = tanhf(av + w[AB + id]);
            a.act[id] = actv;
            if (record) rec[ACT + id] = actv;
        }
        __syncthreads();

        float cv = fc.eval(a.act, lane);
        if (!lane && id < H) a.s[id] = fmaf(dt, cv, a.s[id]);
        __syncthreads();

        float feat[4] = {o[0], o[1], j < teacher[b] ? o[4] : feedback, o[2]};
        float iz = 0.f, ir = 0.f, ig = 0.f;
        if (id < H) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                iz = fmaf(w[W + 4 * id + i], feat[i], iz);
                ir = fmaf(w[W + 4 * (H + id) + i], feat[i], ir);
                ig = fmaf(w[W + 4 * (2 * H + id) + i], feat[i], ig);
            }
        }
        float rz = uz.eval(a.s, lane), rr = ur.eval(a.s, lane);
        float z = id < H ? sig((iz + w[B + id]) + rz) : 0.f;
        float r = id < H ? sig((ir + w[B + H + id]) + rr) : 0.f;
        if (!lane && id < H) {
            a.reset[id] = r * a.s[id];
            if (record) {
                rec[END + id] = a.s[id];
                rec[Z + id] = z;
                rec[R + id] = r;
            }
        }
        __syncthreads();

        float cg = ug.eval(a.reset, lane);
        if (!lane && id < H) {
            float g = tanhf((ig + w[B + 2 * H + id]) + cg);
            a.s[id] += z * (g - a.s[id]);
            if (record) {
                rec[G + id] = g;
                rec[NEXT + id] = a.s[id];
                if (id < 4) rec[FEAT + id] = feat[id];
            }
        }
        __syncthreads();

        float hv = head.eval(a.s, lane);
        if (!lane && id < 32) {
            float v = hv + w[HB + id];
            a.head[id] = v * sig(v);
            if (record) rec[V + id] = v;
        }
        __syncthreads();

        float qv = mid.eval(a.head, lane);
        if (!lane && id < 16) {
            float q = qv + w[MB + id];
            a.mid[id] = q * sig(q);
            if (record) rec[Q + id] = q;
        }
        __syncthreads();

        float y = out.eval(a.mid, lane);
        if (!threadIdx.x) feedback = pred[b * width + j + 1] = y + w[OUT + 16];
        __syncthreads();
    }
}

extern "C" __global__ void euler_reverse(
    const float* x, const int* teacher, const float* w, const float* tape,
    const float* dy, float* adj, int width) {
    const int id = threadIdx.x / 4, lane = threadIdx.x % 4, b = blockIdx.x;
    Dot<M> at;
    Dot<H> ct, uz, ur, ug;
    Dot<32> head;
    Dot<16> mid;
    at.load(w + A, id, lane, H, true);
    ct.load(w + C, id, lane, M, true);
    uz.load(w + U, id, lane, H, true);
    ur.load(w + U + H * H, id, lane, H, true);
    ug.load(w + U + 2 * H * H, id, lane, H, true);
    head.load(w + HEAD, id, lane, H, true);
    mid.load(w + MID, id, lane, 32, true);

    __shared__ Scratch a;
    __shared__ float z[H], r[H], g[H], statebar[H], kbar[H], innerbar[M], feedback;
    if (!lane && id < H) statebar[id] = 0.f;
    if (!threadIdx.x) feedback = 0.f;
    __syncthreads();

    for (int j = width - 2; j >= 0; j--) {
        const int ix = b * (width - 1) + j;
        const float* rec = tape + ix * RECORD;
        float* d = adj + ix * ADW;

        float gy = dy[b * width + j + 1] + feedback;
        if (!threadIdx.x) d[ADY] = gy;
        if (!lane && id < 16) d[ADQ + id] = a.mid[id] = gy * w[OUT + id] * dsilu(rec[Q + id]);
        __syncthreads();

        float v = mid.eval(a.mid, lane);
        if (!lane && id < 32) d[ADV + id] = a.head[id] = v * dsilu(rec[V + id]);
        __syncthreads();

        float hs = head.eval(a.head, lane);
        float total = 0.f;
        if (id < H) {
            total = statebar[id] + hs;
            float zv = rec[Z + id], gv = rec[G + id];
            if (!lane) {
                d[ADZ + id] = z[id] = total * (gv - rec[END + id]) * zv * (1.f - zv);
                d[ADG + id] = g[id] = total * zv * (1.f - gv * gv);
            }
        }
        __syncthreads();

        float resetbar = ug.eval(g, lane);
        if (!lane && id < H) {
            float rv = rec[R + id];
            d[ADR + id] = r[id] = resetbar * rec[END + id] * rv * (1.f - rv);
        }
        __syncthreads();

        float zg = uz.eval(z, lane), rg = ur.eval(r, lane);
        const float dt = x[6 * (b * width + j) + 5];
        if (!lane && id < H) {
            float sb = total * (1.f - rec[Z + id]) + resetbar * rec[R + id] + zg + rg;
            statebar[id] = sb;
            d[ADC + id] = kbar[id] = dt * sb;
            a.tmp[id] = z[id] * w[W + 4 * id + 2] + r[id] * w[W + 4 * (H + id) + 2] + g[id] * w[W + 4 * (2 * H + id) + 2];
        }
        __syncthreads();

        if (!threadIdx.x) {
            feedback = 0.f;
            if (j >= teacher[b]) {
                for (int i = 0; i < H; i++) feedback += a.tmp[i];
            }
        }
        float ck = ct.eval(kbar, lane);
        if (!lane && id < M) {
            float actv = rec[ACT + id];
            d[ADA + id] = innerbar[id] = ck * (1.f - actv * actv);
        }
        __syncthreads();

        float ak = at.eval(innerbar, lane);
        if (!lane && id < H) statebar[id] += ak;
        __syncthreads();
    }
}
