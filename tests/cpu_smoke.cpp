#include "../src/reference.hpp"

#include <iostream>

int main() {
  // First row has RMS 2 before epsilon; the second cancels completely.
  const float x[]{2, 1, 5, -3};
  const float residual[]{0, -3, -5, 3};
  const float gamma[]{2, 0.5f};
  float z[4], y[4];
  reference(x, residual, gamma, z, y, 2, 2);
  const float expected_z[]{2, -2, 0, 0};
  const float expected_y[]{1.9999975f, -0.4999994f, 0, 0};
  for (int i = 0; i < 4; ++i) {
    if (z[i] != expected_z[i] || !std::isfinite(y[i]) ||
        std::abs(y[i] - expected_y[i]) > 2e-7f) {
      std::cerr << "CPU multirow case failed at index " << i << '\n';
      return 1;
    }
  }

  // A small nonzero singleton makes epsilon materially affect the result.
  const float small[]{0.001f}, zero[]{0}, one[]{1};
  reference(small, zero, one, z, y, 1, 1);
  if (z[0] != small[0] || !std::isfinite(y[0]) ||
      std::abs(y[0] - 0.30151135f) > 2e-7f) {
    std::cerr << "CPU singleton case failed\n";
    return 1;
  }
  std::cout << "CPU reference passed 3 synthetic rows\n";
}
