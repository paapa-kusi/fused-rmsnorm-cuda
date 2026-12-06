#include <cuda_runtime.h>
#include "reference.hpp"

#include <iomanip>
#include <limits>
#include <locale>
#include <string>
#include <string_view>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
constexpr int T = 256;
constexpr int warmup = 20, rounds = 10, calls = 100;
constexpr float kAbsoluteTolerance = 2e-5f, kRelativeTolerance = 2e-5f;
void check(cudaError_t s) { if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }

__global__ void residual(const float* x, const float* r, float* z, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) z[i] = x[i] + r[i];
}
template<bool Fused>
__global__ void norm(const float* x, const float* r, const float* g, float* z, float* y, int w) {
  __shared__ float sum[T];
  int row = blockIdx.x * w, t = threadIdx.x;
  float s = 0;
  for (int i = t; i < w; i += T) {
    float v;
    if constexpr (Fused) { v = x[row + i] + r[row + i]; z[row+i] = v; }
    else v = z[row+i];
    s += v*v;
  }
  sum[t] = s; __syncthreads();
  for (int stride = T/2; stride > 0; stride /= 2) {
    if (t < stride) sum[t] += sum[t+stride];
    __syncthreads();
  }
  float a = rsqrtf(sum[0]/w + eps);
  for (int i = t; i < w; i += T) y[row+i] = z[row+i] * a * g[i];
}
template<typename U> struct Device {
  U* p = nullptr;
  explicit Device(size_t n) { check(cudaMalloc(&p, n*sizeof(U))); }
  ~Device() { cudaFree(p); }
  Device(const Device&) = delete;
};
struct Event {
  cudaEvent_t e;
  Event() { check(cudaEventCreate(&e)); }
  ~Event() { cudaEventDestroy(e); }
};
int main(int argc, char** argv) try {
  const bool timing = argc == 2 && std::string_view(argv[1]) == "--bench";
  if (argc != 1 && !timing) {
    std::cerr << "usage: rmsnorm [--bench]\n";
    return 2;
  }
  std::cout.imbue(std::locale::classic());
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  cudaDeviceProp prop{}; int device = 0;
  check(cudaGetDevice(&device)); check(cudaGetDeviceProperties(&prop, device));
  int driver=0, runtime=0;
  check(cudaDriverGetVersion(&driver)); check(cudaRuntimeGetVersion(&runtime));
  std::cerr << "device=" << prop.name << '\n'
            << "sm=" << prop.major << prop.minor << '\n'
            << "driver_api=" << driver << '\n'
            << "runtime=" << runtime << '\n'
            << "toolkit=" << __CUDACC_VER_MAJOR__ << '.' << __CUDACC_VER_MINOR__
            << '.' << __CUDACC_VER_BUILD__ << '\n'
            << "protocol=rmsnorm-v1\nseed=2027\nepsilon=1e-5\natol=2e-5\nrtol=2e-5\n"
            << "warmup_per_path=" << warmup << "\nrounds=" << rounds
            << "\ncalls_per_sample=" << calls << '\n';
  if (timing) std::cout << "rows,width,repeat,order,path,us_per_call\n";
  std::mt19937 rng(2027);
  // Map the standardized MT19937 stream to exactly representable FP32 inputs.
  auto input = [&]() { return static_cast<float>(rng() >> 8) * 0x1p-22f - 2.f; };
  for (int rows : {1, 16, 256}) for (int w : {1, 255, 1024, 4097}) {
    int n=rows*w; size_t bytes=n*sizeof(float);
    std::vector<float> x(n),r(n),g(w),z(n),y(n),ref(n),refz(n);
    for (auto& v : x) v = input();
    for (auto& v : r) v = input();
    for (auto& v : g) v = input();
    r[0] = -x[0];  // Include exact cancellation at every shape.
    reference(x.data(), r.data(), g.data(), refz.data(), ref.data(), rows, w);
    Device<float> dx(n),dr(n),dg(w),dz(n),dy(n);
    check(cudaMemcpy(dx.p,x.data(),bytes,cudaMemcpyHostToDevice));
    check(cudaMemcpy(dr.p,r.data(),bytes,cudaMemcpyHostToDevice));
    check(cudaMemcpy(dg.p,g.data(),w*sizeof(float),cudaMemcpyHostToDevice));
    auto launch=[&](bool f){
      if(f) norm<true><<<rows,T>>>(dx.p,dr.p,dg.p,dz.p,dy.p,w);
      else {
        residual<<<(n+T-1)/T,T>>>(dx.p,dr.p,dz.p,n);
        norm<false><<<rows,T>>>(dx.p,dr.p,dg.p,dz.p,dy.p,w);
      }
    };
    for(bool f:{false,true}){
      // NaN sentinels expose missing writes even on the second path.
      check(cudaMemset(dz.p, 0xff, bytes));
      check(cudaMemset(dy.p, 0xff, bytes));
      launch(f); check(cudaGetLastError());
      check(cudaMemcpy(y.data(),dy.p,bytes,cudaMemcpyDeviceToHost));
      check(cudaMemcpy(z.data(),dz.p,bytes,cudaMemcpyDeviceToHost));
      for(int i=0;i<n;++i)
        if(!std::isfinite(y[i]) || std::abs(y[i]-ref[i]) > kAbsoluteTolerance + kRelativeTolerance*std::abs(ref[i]) || z[i]!=refz[i])
          throw std::runtime_error("numerical parity failed: rows=" + std::to_string(rows) +
                                   " width=" + std::to_string(w) + " index=" +
                                   std::to_string(i) + (f ? " path=fused" : " path=unfused"));
    }
    if(!timing) continue;
    Event start,end;
    for(int i=0;i<warmup;++i){launch(false);launch(true);}
    check(cudaGetLastError()); check(cudaDeviceSynchronize());
    for(int round=0;round<rounds;++round) for(int order=0;order<2;++order){
      bool f=(round+order)%2;
      check(cudaEventRecord(start.e));
      for(int i=0;i<calls;++i) launch(f);
      check(cudaEventRecord(end.e)); check(cudaGetLastError()); check(cudaEventSynchronize(end.e));
      float ms=0; check(cudaEventElapsedTime(&ms,start.e,end.e));
      if (!std::isfinite(ms) || ms <= 0)
        throw std::runtime_error("CUDA event batch time must be finite and positive");
      std::cout << rows << ',' << w << ',' << round << ',' << order << ','
                << (f?"fused":"unfused") << ',' << double(ms)*1000/calls << '\n';
    }
  }
  std::cout.flush();
  if (!std::cout) throw std::runtime_error("failed to write CSV");
  std::cerr << "parity=passed\n";
  if (timing) std::cerr << "benchmark=complete\n";
  return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
