#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int T=256, Calls=16, Rounds=12;
constexpr float Eps=1.0e-5f;
void ck(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class U> struct Buf {
  U* p=nullptr; explicit Buf(size_t n){ck(cudaMalloc(&p,n*sizeof(U)));} ~Buf(){cudaFree(p);}
  Buf(const Buf&)=delete;
};
struct Stream {
  cudaStream_t s{}; Stream(){ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}
  ~Stream(){cudaStreamDestroy(s);}
};
struct Event { cudaEvent_t e{}; Event(){ck(cudaEventCreate(&e));} ~Event(){cudaEventDestroy(e);} };
struct Graph {
  cudaGraph_t g{}; cudaGraphExec_t e{};
  void ready(cudaStream_t s){ ck(cudaStreamEndCapture(s,&g)); ck(cudaGraphInstantiateWithFlags(&e,g,0)); }
  ~Graph(){if(e)cudaGraphExecDestroy(e); if(g)cudaGraphDestroy(g);}
};
__global__ void add(const __half* x,__half* r,int n){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if(k<n) r[k]=__float2half_rn(__half2float(x[k])+__half2float(r[k]));
}
template<bool Fused> __global__ void norm(__half* x,__half* r,const __half* g,int w){
  __shared__ float sums[T];
  int row=blockIdx.x*w,t=threadIdx.x; float sum=0;
  for(int j=t;j<w;j+=T){
    int k=row+j;
    if constexpr(Fused) r[k]=__float2half_rn(__half2float(x[k])+__half2float(r[k]));
    float v=__half2float(r[k]); sum+=v*v;
  }
  sums[t]=sum; __syncthreads();
  for(int h=T/2;h;h/=2){if(t<h)sums[t]+=sums[t+h];__syncthreads();}
  float inv=rsqrtf(sums[0]/w+Eps);
  for(int j=t;j<w;j+=T){int k=row+j; x[k]=__float2half_rn(__half2float(r[k])*inv*__half2float(g[j]));}
}
int main(int argc,char** argv) try {
  if(argc!=1) throw std::runtime_error("usage: rmsnorm_win_fp16");
  cudaDeviceProp p{}; ck(cudaGetDeviceProperties(&p,0));
  if(std::string(p.name).find("RTX 2070")==std::string::npos || p.major!=7 || p.minor!=5)
    throw std::runtime_error("Windows protocol requires RTX 2070 sm_75");
  int driver=0,runtime=0; ck(cudaDriverGetVersion(&driver));ck(cudaRuntimeGetVersion(&runtime));
  std::cerr<<"device="<<p.name<<"\nsm=75\nprotocol=win-sm75-fp16-v1\nseed=2027\ndriver="<<driver<<"\nruntime="<<runtime<<"\nrounds="<<Rounds<<"\ncalls_per_batch="<<Calls<<"\n";
  std::cout<<std::setprecision(12)<<"rows,width,mode,round,order,path,us_per_call\n";
  Stream stream; Event start,end; std::mt19937 rng(2027);
  auto input=[&]{return __float2half_rn(static_cast<float>(rng()>>8)*0x1p-22f-2.f);};
  double max_error=0; int parity_batches=0;
  for(int rows:{1,16,128}) for(int w:{255,1024,2048,4096}){
    const int n=rows*w; const size_t bytes=n*sizeof(__half);
    std::vector<__half> x(n),r(n),g(w),outX(n),outR(n);
    std::vector<float> refX(n),refR(n);
    for(auto& v:x)v=input(); for(auto& v:r)v=input(); for(auto& v:g)v=input();
    r[0]=__float2half_rn(-__half2float(x[0]));
    for(int i=0;i<rows;++i){
      double ss=0;
      for(int j=0;j<w;++j){int k=i*w+j;float v=__half2float(__float2half_rn(__half2float(x[k])+__half2float(r[k])));refR[k]=v;ss+=double(v)*v;}
      double inv=1.0/std::sqrt(ss/w+Eps);
      for(int j=0;j<w;++j){int k=i*w+j;refX[k]=__half2float(__float2half_rn(float(refR[k]*inv*__half2float(g[j]))));}
    }
    Buf<__half> initialX(n),initialR(n),gamma(w),dx(n*Calls),dr(n*Calls);
    ck(cudaMemcpy(initialX.p,x.data(),bytes,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(initialR.p,r.data(),bytes,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(gamma.p,g.data(),w*sizeof(__half),cudaMemcpyHostToDevice));
    auto reset=[&]{
      for(int k=0;k<Calls;++k){
        ck(cudaMemcpyAsync(dx.p+k*n,initialX.p,bytes,cudaMemcpyDeviceToDevice,stream.s));
        ck(cudaMemcpyAsync(dr.p+k*n,initialR.p,bytes,cudaMemcpyDeviceToDevice,stream.s));
      }
    };
    auto kernels=[&](bool fused){
      for(int k=0;k<Calls;++k){
        __half* a=dx.p+k*n; __half* b=dr.p+k*n;
        if(fused)norm<true><<<rows,T,0,stream.s>>>(a,b,gamma.p,w);
        else {add<<<(n+T-1)/T,T,0,stream.s>>>(a,b,n);norm<false><<<rows,T,0,stream.s>>>(a,b,gamma.p,w);}
      }
    };
    reset(); kernels(false); reset(); kernels(true); ck(cudaGetLastError()); ck(cudaStreamSynchronize(stream.s));
    Graph graphs[2];
    for(int f=0;f<2;++f){ck(cudaStreamBeginCapture(stream.s,cudaStreamCaptureModeThreadLocal));kernels(f);graphs[f].ready(stream.s);}
    auto launch=[&](bool graph,bool f){if(graph)ck(cudaGraphLaunch(graphs[f].e,stream.s));else kernels(f);};
    for(bool graph:{false,true}) for(bool f:{false,true}){
      reset(); launch(graph,f); ck(cudaGetLastError()); ck(cudaStreamSynchronize(stream.s));
      for(int sample:{0,Calls-1}){
        ck(cudaMemcpy(outX.data(),dx.p+sample*n,bytes,cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(outR.data(),dr.p+sample*n,bytes,cudaMemcpyDeviceToHost));
        for(int k=0;k<n;++k){
          const auto a=__half2float(outX[k]), b=__half2float(outR[k]); const double err=std::abs(a-refX[k]);
          if(!std::isfinite(a)||b!=refR[k]||err>0.002+0.001*std::abs(refX[k]))
            throw std::runtime_error("in-place parity failed at "+std::to_string(rows)+"x"+std::to_string(w)+" index="+std::to_string(k));
          max_error=std::max(max_error,err);
        }
        ++parity_batches;
      }
    }
    for(bool graph:{false,true}) for(int round=0;round<Rounds;++round) for(int order=0;order<2;++order){
      bool f=(round+order)%2;
      reset(); ck(cudaStreamSynchronize(stream.s)); // copies excluded; each operation gets its own fresh inputs
      ck(cudaEventRecord(start.e,stream.s)); launch(graph,f); ck(cudaEventRecord(end.e,stream.s));
      ck(cudaGetLastError());ck(cudaEventSynchronize(end.e));
      float ms=0;ck(cudaEventElapsedTime(&ms,start.e,end.e));
      if(!std::isfinite(ms)||ms<=0)throw std::runtime_error("invalid CUDA timing");
      std::cout<<rows<<','<<w<<','<<(graph?"graph":"eager")<<','<<round<<','<<order<<','<<(f?"fused":"split")<<','<<double(ms)*1000/Calls<<'\n';
    }
  }
  std::cout.flush(); if(!std::cout)throw std::runtime_error("CSV output failed");
  std::cerr<<"parity=passed\nparity_buffer_pairs="<<parity_batches<<"\nmax_fp16_output_error="<<max_error<<"\nbenchmark=complete\n";
  return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

