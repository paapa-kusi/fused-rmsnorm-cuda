#pragma once

#include <cmath>

inline constexpr float eps = 1e-5f;

// Round the residual sum to FP32 before accumulating its squared values.
inline void reference(const float* x, const float* residual, const float* gamma,
                      float* z, float* y, int rows, int width) {
  for (int row = 0; row < rows; ++row) {
    const int offset = row * width;
    double squares = 0;
    for (int i = 0; i < width; ++i) {
      const int k = offset + i;
      z[k] = x[k] + residual[k];
      squares += double(z[k]) * z[k];
    }
    const double scale = 1 / std::sqrt(squares / width + eps);
    for (int i = 0; i < width; ++i)
      y[offset + i] = float(z[offset + i] * scale * gamma[i]);
  }
}
