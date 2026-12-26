// Compiled with flow.cu. Replay accepted stages while reversing the sequence.
// Rejected proposals leave state unchanged, and their proposed lengths are detached.
// Accepted starting states are known before BPTT. Replay each interval in a separate block.
extern "C" __global__ void replay_stages(const float* x,const float* w,const float* arcs,
 const int* stats,const int* offsets,float* fields,int width,int cap,int lo,int hi,int batch,int capacity){
 const int id=threadIdx.x/4,lane=threadIdx.x%4,length=hi-lo;
 const int row=blockIdx.x/length,t=lo+blockIdx.x%length,ix=row*(width-1)+t;
 if(offsets[batch*length-1]+stats[3*((batch-1)*(width-1)+hi-1)]>capacity)return;
 const float dt=x[6*(row*width+t)+5];
 Field f;f.load(w,id,lane);
 __shared__ Scratch a;
 for(int sub=0;sub<stats[3*ix];sub++){
  const float* arc=arcs+(ix*cap+sub)*(H+2);
  if(!lane&&id<H)a.s[id]=arc[id];
  __syncthreads();
  #pragma unroll
  for(int k=0;k<6;k++){
   candidate(a,k,arc[H],id,lane);
   f.eval(a.trial,a.act,a.k[k],w,dt,id,lane);
   float* rowout=fields+((offsets[blockIdx.x]+sub)*6+k)*STAGE;
   if(!lane){
    if(id<H){rowout[id]=a.trial[id];rowout[H+2*M+id]=a.k[k][id];}
    if(id<M)rowout[H+id]=a.act[id];
   }
  }
 }
}
extern "C" __global__ void reverse(const float* x,const int* teacher,const float* w,
 const float* tape,const float* arcs,const int* stats,const float* dy,const float* init_grad,
 const int* offsets,float* fields,float* adj,float* init_bar,float* carry,int width,int cap,int lo,int hi,int batch,int capacity){
 const int id=threadIdx.x/4,lane=threadIdx.x%4,b=blockIdx.x;
 if(offsets[batch*(hi-lo)-1]+stats[3*((batch-1)*(width-1)+hi-1)]>capacity)return;
 Dot<M> at;Dot<H> ct,uz,ur,ug;Dot<32> head;Dot<16> mid;
 at.load(w+A,id,lane,H,true);ct.load(w+C,id,lane,M,true);
 uz.load(w+U,id,lane,H,true);ur.load(w+U+H*H,id,lane,H,true);ug.load(w+U+2*H*H,id,lane,H,true);
 head.load(w+HEAD,id,lane,H,true);mid.load(w+MID,id,lane,32,true);
 __shared__ Scratch a;
 __shared__ float z[H],r[H],g[H],statebar[H],kbar[H],innerbar[M],feedback;
 __shared__ float barstage[6][H],stepbar[H],alpha;
 if(!lane && id<H)statebar[id]=carry[b*(H+1)+id];
 if(!threadIdx.x)feedback=carry[b*(H+1)+H];
 __syncthreads();
 for(int j=hi-1;j>=lo;j--){
  const int ix=b*(width-1)+j;
  const float* rec=tape+ix*RECORD;float* d=adj+ix*ADW;
  float gy=dy[b*width+j+1]+feedback;
  if(!threadIdx.x)d[ADY]=gy;
  if(!lane && id<16)d[ADQ+id]=a.mid[id]=gy*w[OUT+id]*dsilu(rec[Q+id]);
  __syncthreads();
  float v=mid.eval(a.mid,lane);
  if(!lane && id<32)d[ADV+id]=a.head[id]=v*dsilu(rec[V+id]);
  __syncthreads();
  float hs=head.eval(a.head,lane);float total=0;
  if(id<H){total=statebar[id]+hs;float zv=rec[Z+id],gv=rec[G+id];
   if(!lane){d[ADZ+id]=z[id]=total*(gv-rec[END+id])*zv*(1-zv);
             d[ADG+id]=g[id]=total*zv*(1-gv*gv);}}
  __syncthreads();
  float resetbar=ug.eval(g,lane);
  if(!lane&&id<H){float rv=rec[R+id];d[ADR+id]=r[id]=resetbar*rec[END+id]*rv*(1-rv);}
  __syncthreads();
  float zg=uz.eval(z,lane),rg=ur.eval(r,lane);
  if(!lane&&id<H){
   statebar[id]=total*(1-rec[Z+id])+resetbar*rec[R+id]+zg+rg;
   a.tmp[id]=z[id]*w[W+4*id+2]+r[id]*w[W+4*(H+id)+2]+g[id]*w[W+4*(2*H+id)+2];
   stepbar[id]=0;
  }
  __syncthreads();
  if(!threadIdx.x){feedback=0;if(j>=teacher[b])for(int i=0;i<H;i++)feedback+=a.tmp[i];}
  __syncthreads();
  int cnt=stats[3*ix];float dt=x[6*(b*width+j)+5];
  for(int sub=cnt-1;sub>=0;sub--){
   const float* arc=arcs+(ix*cap+sub)*(H+2);
   float h=arc[H],dh=arc[H+1];
   int slot=offsets[b*(hi-lo)+j-lo]+sub;
   for(int k=5;k>=0;k--){
    float* row=fields+(slot*6+k)*STAGE;
    if(!lane&&id<H){
     float coeff=tab[6][k]*statebar[id];
     for(int l=k+1;l<6;l++)coeff=fmaf(tab[l][k],barstage[l][id],coeff);
     stepbar[id]+=dh*coeff*row[H+2*M+id];
     row[H+2*M+id]=kbar[id]=dt*(h*coeff);
    }
    __syncthreads();
    float ck=ct.eval(kbar,lane);
    if(!lane&&id<M){float v=row[H+id];row[H+M+id]=innerbar[id]=ck*(1-v*v);}
    __syncthreads();
    float ak=at.eval(innerbar,lane);
    if(!lane&&id<H)barstage[k][id]=ak;
    __syncthreads();
   }
   if(!lane&&id<H)for(int k=0;k<6;k++)statebar[id]+=barstage[k][id];
   __syncthreads();
  }
  if(!threadIdx.x){alpha=0;for(int i=0;i<H;i++)alpha+=stepbar[i];init_bar[ix]=alpha;}
  __syncthreads();
  if(!lane&&id<H)statebar[id]+=alpha*init_grad[ix*H+id];
  __syncthreads();
 }
 if(!lane&&id<H)carry[b*(H+1)+id]=statebar[id];
 if(!threadIdx.x)carry[b*(H+1)+H]=feedback;
}
