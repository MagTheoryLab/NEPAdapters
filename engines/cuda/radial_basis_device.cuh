#pragma once

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NEPA_RADIAL_HD_INLINE __host__ __device__ __forceinline__
#else
#define NEPA_RADIAL_HD_INLINE inline
#endif

namespace nep_adapters::cuda_backend::radial_basis {

constexpr double kPiDouble = 3.14159265358979323846;
// Split pi/2 = kPiHalfHi + kPiHalfLo so fmaf(kPiHalfHi, s, kPiHalfLo * s)
// eliminates the single-precision pi constant truncation bias.
constexpr float kPiHalfHi = 1.57079637050628662109375f;  // float(pi / 2)
constexpr float kPiHalfLo = -4.3711388286737929e-8f;    // float(pi / 2 - double(kPiHalfHi))

NEPA_RADIAL_HD_INLINE float cospi_f32(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return cospif(x);
#else
  if (x == 0.0f) {
    return 1.0f;
  }
  if (x == 1.0f) {
    return -1.0f;
  }
  return static_cast<float>(std::cos(kPiDouble * static_cast<double>(x)));
#endif
}

NEPA_RADIAL_HD_INLINE void sincospi_f32(float x, float& s, float& c) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  sincospif(x, &s, &c);
#else
  if (x == 0.0f) {
    s = 0.0f;
    c = 1.0f;
    return;
  }
  if (x == 1.0f) {
    s = 0.0f;
    c = -1.0f;
    return;
  }
  const double phase = kPiDouble * static_cast<double>(x);
  s = static_cast<float>(std::sin(phase));
  c = static_cast<float>(std::cos(phase));
#endif
}

NEPA_RADIAL_HD_INLINE float mul_pi_half_f32(float s) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return fmaf(kPiHalfHi, s, kPiHalfLo * s);
#else
  return std::fmaf(kPiHalfHi, s, kPiHalfLo * s);
#endif
}

NEPA_RADIAL_HD_INLINE float cutoff_value_from_scaled(float r_scaled) {
  if (r_scaled >= 1.0f) {
    return 0.0f;
  }
  return 0.5f * cospi_f32(r_scaled) + 0.5f;
}

NEPA_RADIAL_HD_INLINE float cutoff_value(float rc, float r) {
  if (r >= rc) {
    return 0.0f;
  }
  return cutoff_value_from_scaled(r / rc);
}

NEPA_RADIAL_HD_INLINE void cutoff_value_and_scaled_derivative(
    float rc,
    float r,
    float& r_scaled,
    float& fc,
    float& dfc_dx) {
  if (r < rc) {
    r_scaled = r / rc;
    if (r_scaled >= 1.0f) {
      r_scaled = 1.0f;
      fc = 0.0f;
      dfc_dx = 0.0f;
      return;
    }
    float s = 0.0f;
    float c = 0.0f;
    sincospi_f32(r_scaled, s, c);
    fc = 0.5f * c + 0.5f;
    dfc_dx = (s == 0.0f) ? 0.0f : -mul_pi_half_f32(s);
  } else {
    r_scaled = 1.0f;
    fc = 0.0f;
    dfc_dx = 0.0f;
  }
}

NEPA_RADIAL_HD_INLINE void zbl_cutoff_value_and_derivative(
    float inner,
    float outer,
    float r,
    float& fc,
    float& fcp) {
  if (r < inner) {
    fc = 1.0f;
    fcp = 0.0f;
  } else if (r < outer) {
    const float span = outer - inner;
    const float u = (r - inner) / span;
    if (u >= 1.0f) {
      fc = 0.0f;
      fcp = 0.0f;
      return;
    }
    float s = 0.0f;
    float c = 0.0f;
    sincospi_f32(u, s, c);
    fc = 0.5f * c + 0.5f;
    fcp = (s == 0.0f) ? 0.0f : (-mul_pi_half_f32(s) / span);
  } else {
    fc = 0.0f;
    fcp = 0.0f;
  }
}

NEPA_RADIAL_HD_INLINE void chebyshev_basis_scaled(
    int n,
    float r_scaled,
    float fc,
    float dfc_dx,
    float& fn,
    float& dfn_dx) {
  if (n == 0) {
    fn = fc;
    dfn_dx = dfc_dx;
    return;
  }

  const float offset = r_scaled - 1.0f;
  const float x = 2.0f * offset * offset - 1.0f;
  if (n == 1) {
    const float base = (x + 1.0f) * 0.5f;
    dfn_dx = 2.0f * offset * fc + base * dfc_dx;
    fn = base * fc;
    return;
  }

  float t0 = 1.0f;
  float t1 = x;
  float t2 = x;
  float u0 = 1.0f;
  float u1 = 2.0f * x;
  for (int m = 2; m <= n; ++m) {
    t2 = 2.0f * x * t1 - t0;
    t0 = t1;
    t1 = t2;
    const float u2 = 2.0f * x * u1 - u0;
    u0 = u1;
    u1 = u2;
  }
  const float base = (t2 + 1.0f) * 0.5f;
  dfn_dx = (static_cast<float>(n) * u0 * 2.0f * offset) * fc + base * dfc_dx;
  fn = base * fc;
}

}  // namespace nep_adapters::cuda_backend::radial_basis

#undef NEPA_RADIAL_HD_INLINE
