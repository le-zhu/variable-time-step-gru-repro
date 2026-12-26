// FP32 sequence-parallel kernels. Four lanes cooperate on each hidden coordinate.
// The immutable dataset stores B,H in physical units on the original 16 MHz grid.
extern "C" __global__ void gather(const float* raw, const float* temp, const long long* rows,
                                  const float* scales, float* out, int width, int count, int curve) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * width) return;
    const long long* row = rows + 5 * (i / width);
    const int stride = row[2];
    const int last = (row[1] - 1) / stride;
    const int k = min(int(row[3]) + i % width, last);
    const float* origin = raw + 2 * row[0];
    const float B = origin[2*k*stride];
    const float H = origin[2*k*stride+1];
    const float interval = stride * scales[6];
    float slope = 0, second = 0;
    if (k < last) {
        slope = (origin[2*(k+1)*stride]-B) / (scales[3]*interval);
        if (curve && k) {
            const float before = (B-origin[2*(k-1)*stride])/(scales[3]*interval);
            second = (slope-before)/interval;
            slope = (slope+before)*.5f;
        }
    }
    float* p = out + 6*i;
    p[0]=(B-scales[0])/scales[3]; p[1]=slope; p[2]=(temp[row[4]]-scales[2])/scales[5];
    p[3]=second; p[4]=(H-scales[1])/scales[4]; p[5]=stride*scales[7];
}

// Passed by value at graph capture. Replay reads the same parameter gradient buffers as AdamW.
struct GradientList {
    const float* pointers[16];
    int sizes[16], count;
};
extern "C" __global__ void recover_clip_factor(const float* native_norm, float* factor, bool* flags,
                                                GradientList gradients, int max_norm) {
    if (isfinite(*native_norm)) {
        if (threadIdx.x == 0) { flags[0] = false; flags[1] = false; }
        return;
    }
    __shared__ double partial[128];
    double sum = 0.0;
    for (int g = 0; g < gradients.count; ++g) {
        for (int j = threadIdx.x; j < gradients.sizes[g]; j += blockDim.x) {
            const double value = gradients.pointers[g][j];
            sum += value * value;
        }
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 64; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const bool recovered = isfinite(partial[0]);
        flags[0] = !recovered; // gradient contains NaN or Inf
        flags[1] = recovered;
        if (recovered) *factor = (float)fmin(1.0, max_norm / (sqrt(partial[0]) + 1e-6));
    }
}

constexpr int H=HIDDEN_SIZE, L=4, G=3*H, HEAD=32;
enum Tape { OLD=0, RESET=H, CAND=2*H, ALPHA=3*H, LOGIT=4*H, NEXT=5*H,
            V0=6*H, Y0=V0+HEAD, V1=Y0+HEAD, Y1=V1+16, INPUT=Y1+16, TAPE=INPUT+8 };
enum Adjoint { DZ=0, DR=H, DC=2*H, D0=3*H, D1=D0+HEAD, DY=D1+16, ADJ=DY+4 };
enum Kind { EXPCAP, HARDCUT, GLOBALEXP, DTSCALED, DTINPUT, FIXED };
__device__ float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }
__device__ float softplus(float x) { return x>20.f ? x : log1pf(expf(x)); }
__device__ float silu_grad(float v) { float s=sigmoid(v); return s*(1.f+v*(1.f-s)); }

__device__ float coefficient(float z, float dt, int kind) {
    if (kind>=DTSCALED) return sigmoid(z)*(kind==DTSCALED ? dt : 1.f);
    const float q=softplus(z)*dt;
    if (kind==HARDCUT) return fminf(q,1.f);
    if (kind==GLOBALEXP) return -expm1f(-q);
    return q<=.8f ? q : 1.f-.2f*expf(-(q-.8f)/.2f);
}
__device__ float coefficient_grad(float z, float dt, int kind) {
    const float s=sigmoid(z);
    if (kind>=DTSCALED) return (s*(1.f-s))*(kind==DTSCALED ? dt : 1.f);
    const float q=softplus(z)*dt;
    float derivative;
    if (kind==HARDCUT) derivative=float(q<=1.f);
    else if (kind==GLOBALEXP) derivative=expf(-q);
    else derivative=q<=.8f ? 1.f : expf(-(q-.8f)/.2f);
    return derivative*dt*(z>20.f ? 1.f : s);
}
__device__ float sum4(float x) {
    const unsigned mask=__activemask();
    x+=__shfl_down_sync(mask,x,2,L); x+=__shfl_down_sync(mask,x,1,L);
    return __shfl_sync(mask,x,0,L);
}
template<int K> struct Column {
    float w[K/L];
    __device__ void load(const float* p,int pitch,int id,int lane) {
        #pragma unroll
        for(int j=0;j<K/L;++j) w[j]=p[(j*L+lane)*pitch+id];
    }
    __device__ float dot(const float* x,int lane) const {
        float v=0;
        #pragma unroll
        for(int j=0;j<K/L;++j) v=fmaf(w[j],x[j*L+lane],v);
        return sum4(v);
    }
};

template<bool Record>
__device__ void forward(const float* x,const float* wf,float* pred,float* tape,const int* lengths,
                        const int* tf,int width,int kind,int coord,int curve) {
    const int id=threadIdx.x/L,lane=threadIdx.x%L,b=blockIdx.x;
    const int inputs=3+curve+!coord+(kind==DTINPUT);
    const float* bias=wf+inputs*G;
    const float* u=bias+G;
    const float* head=u+G*H;
    Column<H> rz,rr,rc,w0;
    Column<HEAD> w1;
    rz.load(u,G,id,lane); rr.load(u+H,G,id,lane); rc.load(u+2*H,G,id,lane);
    if (!coord) {
        if(id<HEAD) w0.load(head,HEAD,id,lane);
        if(id<16) w1.load(head+H*HEAD+HEAD,16,id,lane);
    }
    __shared__ float state[H], rs[H], y0[HEAD], y1[16], feedback;
    if(!lane) state[id]=0;
    if(!threadIdx.x) pred[b*width]=feedback=x[b*width*6+4];
    __syncthreads();
    const int n=Record ? width : lengths[b];
    for(int t=0;t<n-1;++t) {
        const float* p=x+6*(b*width+t);
        const float obs=t<tf[b] ? p[4] : feedback;
        if(coord && !threadIdx.x) state[0]=obs;
        if(coord) __syncthreads();
        float feat[6]={p[0],p[1],p[2],0,0,0};
        int j=3;
        if(curve) feat[j++]=p[3];
        if(!coord) feat[j++]=obs;
        if(kind==DTINPUT) feat[j]=p[5];
        float iz=0,ir=0,ic=0;
        for(int k=0;k<inputs;++k) {
            iz=fmaf(feat[k],wf[k*G+id],iz); ir=fmaf(feat[k],wf[k*G+H+id],ir);
            ic=fmaf(feat[k],wf[k*G+2*H+id],ic);
        }
        const float old=state[id];
        const float z=(iz+bias[id])+rz.dot(state,lane);
        const float reset=sigmoid((ir+bias[H+id])+rr.dot(state,lane));
        if(!lane) rs[id]=reset*old;
        __syncthreads();
        const float cand=tanhf((ic+bias[2*H+id])+rc.dot(rs,lane));
        const float a=coefficient(z,p[5],kind);
        const float next=__fadd_rn(old,__fmul_rn(a,cand-old));
        float* h=Record ? tape+(b*(width-1)+t)*TAPE : nullptr;
        if(!lane) {
            state[id]=next;
            if(Record) {
                h[OLD+id]=old; h[RESET+id]=reset; h[CAND+id]=cand;
                h[ALPHA+id]=a; h[LOGIT+id]=z; h[NEXT+id]=next;
                if(id<inputs) h[INPUT+id]=feat[id];
            }
        }
        __syncthreads();
        if(coord) {
            if(!threadIdx.x) pred[b*width+t+1]=feedback=state[0];
        } else {
            if(id<HEAD) {
                const float v=w0.dot(state,lane)+head[H*HEAD+id];
                if(!lane) {
                    y0[id]=v*sigmoid(v);
                    if(Record) {h[V0+id]=v; h[Y0+id]=y0[id];}
                }
            }
            __syncthreads();
            const float* second=head+H*HEAD+HEAD;
            if(id<16) {
                const float v=w1.dot(y0,lane)+second[HEAD*16+id];
                if(!lane) {y1[id]=v*sigmoid(v); if(Record){h[V1+id]=v; h[Y1+id]=y1[id];}}
            }
            __syncthreads();
            if(!id) {
                const float* last=second+HEAD*16+16;
                float sum=0;
                for(int k=lane;k<16;k+=L) sum=fmaf(y1[k],last[k],sum);
                sum=sum4(sum);
                if(!lane) pred[b*width+t+1]=feedback=sum+last[16];
            }
        }
        __syncthreads();
    }
    if(!Record) for(int k=n+threadIdx.x;k<width;k+=blockDim.x) pred[b*width+k]=feedback;
}
extern "C" __global__ void rollout(const float* x,const float* w,float* pred,float* tape,
        const int* tf,int width,int kind,int coord,int curve) {
    forward<true>(x,w,pred,tape,nullptr,tf,width,kind,coord,curve);
}
extern "C" __global__ void evaluate(const float* x,const float* w,float* pred,const int* len,
        const int* tf,int width,int kind,int coord,int curve) {
    forward<false>(x,w,pred,nullptr,len,tf,width,kind,coord,curve);
}
extern "C" __global__ void reverse(const float* tape,const float* dy,const float* x,const float* wb,
        float* adj,const int* tf,int width,int kind,int coord,int curve) {
    const int id=threadIdx.x/L,lane=threadIdx.x%L,b=blockIdx.x, n=width-1;
    const int inputs=3+curve+!coord+(kind==DTINPUT), hchannel=3+curve;
    const float* u=wb+inputs*G+G;
    const float* head=u+G*H;
    Column<H> rz,rr,rc;
    Column<HEAD> w0;
    Column<16> w1;
    rz.load(u,H,id,lane); rr.load(u+H*H,H,id,lane); rc.load(u+2*H*H,H,id,lane);
    if(!coord) {
        w0.load(head,H,id,lane);
        if(id<HEAD) w1.load(head+H*HEAD+HEAD,HEAD,id,lane);
    }
    __shared__ float l0[HEAD],l1[16],dc[H],dz[H],dr[H],parts[H],feedback_grad;
    float carry=0;
    if(!threadIdx.x) feedback_grad=0;
    __syncthreads();
    for(int t=n-1;t>=0;--t) {
        const float* h=tape+(b*n+t)*TAPE;
        float* adj_t=adj+(b*n+t)*ADJ;
        const float g=dy[b*width+t+1]+feedback_grad;
        float gs=carry;
        if(coord) {
            if(id==0) gs+=g;
        } else {
            const float* last=head+H*HEAD+HEAD+16*HEAD+16;
            if(!threadIdx.x) adj_t[DY]=g;
            if(id<16 && !lane) adj_t[D1+id]=l1[id]=g*last[id]*silu_grad(h[V1+id]);
            __syncthreads();
            if(id<HEAD) {
                const float grad=w1.dot(l1,lane);
                if(!lane) adj_t[D0+id]=l0[id]=grad*silu_grad(h[V0+id]);
            }
            __syncthreads();
            gs+=w0.dot(l0,lane);
        }
        const float old=h[OLD+id], cand=h[CAND+id], reset=h[RESET+id], a=h[ALPHA+id];
        const float dt=x[6*(b*width+t)+5];
        if(!lane) {
            adj_t[DZ+id]=dz[id]=gs*(cand-old)*coefficient_grad(h[LOGIT+id],dt,kind);
            adj_t[DC+id]=dc[id]=gs*a*(1.f-cand*cand);
        }
        __syncthreads();
        const float rb=rc.dot(dc,lane);
        if(!lane) adj_t[DR+id]=dr[id]=rb*old*(reset*(1.f-reset));
        __syncthreads();
        carry=(gs*(1.f-a)+rb*reset)+(rz.dot(dz,lane)+rr.dot(dr,lane));
        if(coord && id==0 && t<tf[b]) carry=0; // measured H overwrote this coordinate
        if(!coord) {
            if(!lane) parts[id]=(dz[id]*wb[id*inputs+hchannel]+dr[id]*wb[(H+id)*inputs+hchannel])
                                 +dc[id]*wb[(2*H+id)*inputs+hchannel];
            __syncthreads();
            if(!id) {
                float v=0;
                if(t>=tf[b]) {for(int k=lane;k<H;k+=L) v+=parts[k]; v=sum4(v);}
                if(!lane) feedback_grad=v;
            }
        }
        __syncthreads();
    }
}
