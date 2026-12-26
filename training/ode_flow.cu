// One cooperative block owns one trajectory. All controller scalars are private to that row.
constexpr int H=47, M=68;
constexpr int A=0, AB=A+M*H, C=AB+M, W=C+H*M, B=W+3*H*4, U=B+3*H;
constexpr int HEAD=U+3*H*H, HB=HEAD+32*H, MID=HB+32, MB=MID+16*32, OUT=MB+16;
constexpr int S0=0, END=H, Z=2*H, R=3*H, G=4*H, NEXT=5*H, V=6*H, Q=V+32, FEAT=Q+16, RECORD=FEAT+4;
constexpr int ADZ=0, ADR=H, ADG=2*H, ADV=3*H, ADQ=ADV+32, ADY=ADQ+16, ADW=ADY+1;
constexpr int STAGE=2*H+2*M;
__constant__ float tab[7][7]={
 {},{.2f},{3.f/40,9.f/40},{44.f/45,-56.f/15,32.f/9},
 {19372.f/6561,-25360.f/2187,64448.f/6561,-212.f/729},
 {9017.f/3168,-355.f/33,46732.f/5247,49.f/176,-5103.f/18656},
 {35.f/384,0,500.f/1113,125.f/192,-2187.f/6784,11.f/84}};
__constant__ float err[7]={35./384-1951./21600,0,500./1113-22642./50085,125./192-451./720,-2187./6784+12231./42400,11./84-649./6300,-1./60};
__device__ float group(float v) {
 v+=__shfl_down_sync(0xffffffff,v,2,4);v+=__shfl_down_sync(0xffffffff,v,1,4);
 return v; // Only lane zero consumes the group dot product.
}
__device__ float sig(float x){return 1.f/(1.f+expf(-x));}
__device__ float dsilu(float x){float s=sig(x);return s*(1.f+x*(1.f-s));}
template<int N> struct Dot {
 float w[(N+3)/4];
 __device__ void load(const float* p,int id,int lane,int rows,bool transpose=false) {
  #pragma unroll
  for(int j=0;j<(N+3)/4;j++){int i=j*4+lane; w[j]=id<rows && i<N ? p[transpose?i*rows+id:id*N+i]:0;}
 }
 __device__ float eval(const float* x,int lane) const {
  float v=0;
  #pragma unroll
  for(int j=0;j<(N+3)/4;j++){int i=j*4+lane;if(i<N)v=fmaf(w[j],x[i],v);}
  return group(v);
 }
};
struct Field {
 Dot<H> a; Dot<M> c;
 __device__ void load(const float* w,int id,int lane){a.load(w+A,id,lane,M);c.load(w+C,id,lane,H);}
 __device__ void eval(const float* s,float* act,float* k,const float* w,float dt,int id,int lane) const {
  float av=a.eval(s,lane);
  if(!lane && id<M)act[id]=tanhf(av+w[AB+id]);
  __syncthreads();
  float cv=c.eval(act,lane);
  if(!lane && id<H)k[id]=dt*cv;
  __syncthreads();
 }
};
__device__ float rms(const float* q){
 float acc=0;
 for(int i=0;i<H;i++)acc=fmaf(q[i],q[i],acc);
 return sqrtf(acc/H+1e-30f);
}
struct Scratch {float s[H], trial[H], k[7][H], act[M], tmp[H], r0[H], r1[H], reset[H], head[32], mid[16];};
__device__ void candidate(Scratch& a,int j,float h,int id,int lane){
 if(!lane && id<H){
  float v=0;
  for(int i=0;i<j;i++)if(tab[j][i]!=0)v=fmaf(tab[j][i]*h,a.k[i][id],v);
  a.trial[id]=a.s[id]+v;
 }
 __syncthreads();
}
extern "C" __global__ void solve(const float* x,const int* teacher,const float* w,float* pred,
 float* tape,float* arcs,int* stats,int width,int cap,int record,float rtol,float atol) {
 const int id=threadIdx.x/4,lane=threadIdx.x%4,b=blockIdx.x;
 Field f;f.load(w,id,lane);
 Dot<H> uz,ur,ug,head;Dot<32> mid;Dot<16> out;
 uz.load(w+U,id,lane,H);ur.load(w+U+H*H,id,lane,H);ug.load(w+U+2*H*H,id,lane,H);
 head.load(w+HEAD,id,lane,32);mid.load(w+MID,id,lane,16);out.load(w+OUT,id,lane,1);
 __shared__ Scratch a;
 __shared__ float feedback,h0,d1,h,t,proposed,dh,dtan,ptan,ratio;
 __shared__ int accepted,rejected,ok;
 if(!lane && id<H)a.s[id]=0;
 if(!threadIdx.x)feedback=pred[b*width]=x[b*width*6+4];
 __syncthreads();
 for(int j=0;j<width-1;j++){
  int index=b*(width-1)+j;
  const float* o=x+6*(b*width+j);float dt=o[5];
  float* rec=record?tape+index*RECORD:nullptr;
  if(record && !lane && id<H)rec[S0+id]=a.s[id];
  f.eval(a.s,a.act,a.k[0],w,dt,id,lane);
  if(!lane && id<H){
   float scale=atol+rtol*fabsf(a.s[id]);
   a.r0[id]=a.s[id]/scale;a.r1[id]=a.k[0][id]/scale;
  }
  __syncthreads();
  if(!threadIdx.x){
   float d0=rms(a.r0);d1=rms(a.r1);
   h0=(d0<1e-5f||d1<1e-5f)?1e-6f:.01f*d0/fmaxf(d1,1e-20f);
  }
  __syncthreads();
  if(!lane && id<H)a.trial[id]=a.s[id]+h0*a.k[0][id];
  __syncthreads();
  f.eval(a.trial,a.act,a.tmp,w,dt,id,lane);
  if(!lane&&id<H)a.r0[id]=(a.tmp[id]-a.k[0][id])/(atol+rtol*fabsf(a.s[id]));
  __syncthreads();
  if(!threadIdx.x){
   float m=fmaxf(d1,rms(a.r0)/h0);
   float h1=m<=1e-15f?fmaxf(1e-6f,1e-3f*h0):powf(.01f/fmaxf(m,1e-20f),.2f);
   proposed=fminf(100*h0,h1);t=0;dtan=0;ptan=1;accepted=rejected=0;
  }
  __syncthreads();
  for(int n=0;n<cap && t<1;n++){
   if(!threadIdx.x){
    float remaining=1-t;h=fminf(proposed,remaining);
    dh=proposed<remaining?ptan:(proposed>remaining?-dtan:.5f*(ptan-dtan));
   }
   __syncthreads();
   #pragma unroll
   for(int i=1;i<=6;i++){candidate(a,i,h,id,lane);f.eval(a.trial,a.act,a.k[i],w,dt,id,lane);}
   if(!lane && id<H){
    float e=0;
    for(int i=0;i<7;i++)if(err[i]!=0)e=fmaf(err[i]*h,a.k[i][id],e);
    a.r0[id]=e/(atol+rtol*fmaxf(fabsf(a.s[id]),fabsf(a.trial[id])));
   }
   __syncthreads();
   if(!threadIdx.x){ratio=rms(a.r0);ok=ratio<=1;}
   __syncthreads();
   if(ok && !lane && id<H){
    if(record){
     float* p=arcs+(index*cap+accepted)*(H+2);p[id]=a.s[id];
     if(id==0){p[H]=h;p[H+1]=dh;}
    }
    a.s[id]=a.trial[id];a.k[0][id]=a.k[6][id];
   }
   __syncthreads();
   if(!threadIdx.x){
    if(ok){bool last=proposed>=1-t;t=last?1.f:t+h;dtan=last?0.f:dtan+dh;accepted++;}
    else rejected++;
    proposed=h*fminf(10.f,fmaxf(ratio<1?1.f:.2f,.9f/powf(fmaxf(ratio,1e-25f),.2f)));
    ptan=0; // JAX stop_gradient on the controller's next proposal.
   }
   __syncthreads();
  }
  if(!threadIdx.x){stats[3*index]=accepted;stats[3*index+1]=rejected;stats[3*index+2]=int(t<1);}
  float feat[4]={o[0],o[1],j<teacher[b]?o[4]:feedback,o[2]};
  float iz=0,ir=0,ig=0;
  if(id<H)for(int i=0;i<4;i++){
   iz=fmaf(w[W+4*id+i],feat[i],iz);ir=fmaf(w[W+4*(H+id)+i],feat[i],ir);
   ig=fmaf(w[W+4*(2*H+id)+i],feat[i],ig);
  }
  float rz=uz.eval(a.s,lane),rr=ur.eval(a.s,lane);
  float z=id<H?sig((iz+w[B+id])+rz):0,r=id<H?sig((ir+w[B+H+id])+rr):0;
  if(!lane && id<H){a.reset[id]=r*a.s[id];if(record){rec[END+id]=a.s[id];rec[Z+id]=z;rec[R+id]=r;}}
  __syncthreads();
  float cg=ug.eval(a.reset,lane);
  if(!lane && id<H){float g=tanhf((ig+w[B+2*H+id])+cg);a.s[id]+=z*(g-a.s[id]);
   if(record){rec[G+id]=g;rec[NEXT+id]=a.s[id];if(id<4)rec[FEAT+id]=feat[id];}}
  __syncthreads();
  float hv=head.eval(a.s,lane);
  if(!lane && id<32){float v=hv+w[HB+id];a.head[id]=v*sig(v);if(record)rec[V+id]=v;}
  __syncthreads();
  float qv=mid.eval(a.head,lane);
  if(!lane && id<16){float q=qv+w[MB+id];a.mid[id]=q*sig(q);if(record)rec[Q+id]=q;}
  __syncthreads();
  float y=out.eval(a.mid,lane);
  if(!threadIdx.x)feedback=pred[b*width+j+1]=y+w[OUT+16];
  __syncthreads();
 }
}
