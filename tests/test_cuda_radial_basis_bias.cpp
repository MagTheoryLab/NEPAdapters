#include "radial_basis_device.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>

namespace {

namespace radial_basis = nep_adapters::cuda_backend::radial_basis;

constexpr int kMaxBasis = 8;
constexpr int kSamplesPerCutoff = 1000;
constexpr double kPi = radial_basis::kPiDouble;

struct BasisReference {
  double fc = 0.0;
  double fcp = 0.0;
  std::array<double, kMaxBasis + 1> fn{};
  std::array<double, kMaxBasis + 1> fnp{};
};

BasisReference evaluate_reference_fp64(double rc, double r) {
  BasisReference ref;
  if (r >= rc) {
    return ref;
  }
  const double r_scaled = r / rc;
  const double phase = kPi * r_scaled;
  ref.fc = 0.5 * std::cos(phase) + 0.5;
  ref.fcp = -0.5 * (kPi / rc) * std::sin(phase);

  const double offset = r_scaled - 1.0;
  const double x = 2.0 * offset * offset - 1.0;
  ref.fn[0] = ref.fc;
  ref.fnp[0] = ref.fcp;

  const double base1 = 0.5 * (x + 1.0);
  ref.fn[1] = base1 * ref.fc;
  ref.fnp[1] = (2.0 * offset / rc) * ref.fc + base1 * ref.fcp;

  double t0 = 1.0;
  double t1 = x;
  double u0 = 1.0;
  double u1 = 2.0 * x;
  for (int n = 2; n <= kMaxBasis; ++n) {
    const double t2 = 2.0 * x * t1 - t0;
    t0 = t1;
    t1 = t2;
    const double base = 0.5 * (t2 + 1.0);
    ref.fn[n] = base * ref.fc;
    ref.fnp[n] =
        (static_cast<double>(n) * u1 * 2.0 * offset / rc) * ref.fc +
        base * ref.fcp;
    const double u2 = 2.0 * x * u1 - u0;
    u0 = u1;
    u1 = u2;
  }
  return ref;
}

bool check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    return false;
  }
  return true;
}

bool test_unbiased_across_cutoffs() {
  constexpr std::array<float, 11> kCutoffs = {
      3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f, 8.0f};

  for (const float rc : kCutoffs) {
    double sum_fc_err = 0.0;
    double sum_fcp_err = 0.0;
    double max_fc_err = 0.0;
    double max_fcp_err = 0.0;
    std::array<double, kMaxBasis + 1> sum_fn_err{};
    std::array<double, kMaxBasis + 1> sum_fnp_err{};
    std::array<double, kMaxBasis + 1> max_fn_err{};
    std::array<double, kMaxBasis + 1> max_fnp_err{};

    for (int i = 0; i < kSamplesPerCutoff; ++i) {
      const float r = rc * (0.05f + 0.90f * (static_cast<float>(i) + 0.5f) /
                                        static_cast<float>(kSamplesPerCutoff));
      const BasisReference ref = evaluate_reference_fp64(rc, r);

      const float fc_only = radial_basis::cutoff_value(rc, r);
      float r_scaled = 0.0f;
      float fc = 0.0f;
      float dfc_dx = 0.0f;
      radial_basis::cutoff_value_and_scaled_derivative(
          rc, r, r_scaled, fc, dfc_dx);
      const float fcp = dfc_dx / rc;

      if (fc_only != fc) {
        std::cerr << "FAIL: cutoff_value mismatch at rc=" << rc << " r=" << r
                  << '\n';
        return false;
      }

      const double fc_err = static_cast<double>(fc) - ref.fc;
      const double fcp_err = static_cast<double>(fcp) - ref.fcp;
      sum_fc_err += fc_err;
      sum_fcp_err += fcp_err;
      max_fc_err = std::max(max_fc_err, std::abs(fc_err));
      max_fcp_err = std::max(max_fcp_err, std::abs(fcp_err));

      for (int k = 0; k <= kMaxBasis; ++k) {
        float fn = 0.0f;
        float dfn_dx = 0.0f;
        radial_basis::chebyshev_basis_scaled(
            k, r_scaled, fc, dfc_dx, fn, dfn_dx);
        const float fnp = dfn_dx / rc;
        const double fn_err = static_cast<double>(fn) - ref.fn[k];
        const double fnp_err = static_cast<double>(fnp) - ref.fnp[k];
        sum_fn_err[k] += fn_err;
        sum_fnp_err[k] += fnp_err;
        max_fn_err[k] = std::max(max_fn_err[k], std::abs(fn_err));
        max_fnp_err[k] = std::max(max_fnp_err[k], std::abs(fnp_err));
      }
    }

    const double mean_fc = sum_fc_err / kSamplesPerCutoff;
    const double mean_fcp = sum_fcp_err / kSamplesPerCutoff;
    std::ostringstream prefix;
    prefix << "rc=" << rc << ": ";
    if (!check(std::abs(mean_fc) < 3.0e-9,
               prefix.str() + "mean fc bias=" + std::to_string(mean_fc)) ||
        !check(std::abs(mean_fcp) < 6.0e-9,
               prefix.str() + "mean fcp bias=" + std::to_string(mean_fcp)) ||
        !check(max_fc_err < 2.0e-7,
               prefix.str() + "max fc err=" + std::to_string(max_fc_err)) ||
        !check(max_fcp_err < 6.0e-7,
               prefix.str() + "max fcp err=" + std::to_string(max_fcp_err))) {
      return false;
    }

    for (int k = 0; k <= kMaxBasis; ++k) {
      const double mean_fn = sum_fn_err[k] / kSamplesPerCutoff;
      const double mean_fnp = sum_fnp_err[k] / kSamplesPerCutoff;
      if (!check(std::abs(mean_fn) < 6.0e-9,
                 prefix.str() + "k=" + std::to_string(k) +
                     " mean fn bias=" + std::to_string(mean_fn)) ||
          !check(std::abs(mean_fnp) < 6.0e-8,
                 prefix.str() + "k=" + std::to_string(k) +
                     " mean fnp bias=" + std::to_string(mean_fnp)) ||
          !check(max_fn_err[k] < 1.0e-6,
                 prefix.str() + "k=" + std::to_string(k) +
                     " max fn err=" + std::to_string(max_fn_err[k])) ||
          !check(max_fnp_err[k] < 5.0e-5,
                 prefix.str() + "k=" + std::to_string(k) +
                     " max fnp err=" + std::to_string(max_fnp_err[k]))) {
        return false;
      }
    }
  }
  return true;
}

bool test_legacy_bias_regression() {
  // Legacy formula `r * (1.0f / rc)` + `3.1415927f` shifts fc systematically
  // downward at rc=6.0 due to positive rounding of both `1/6` and `pi`.
  constexpr float rc = 6.0f;
  constexpr float kLegacyPi = 3.1415927f;
  const float rcinv = 1.0f / rc;

  double old_sum = 0.0;
  double new_sum = 0.0;
  for (int i = 0; i < kSamplesPerCutoff; ++i) {
    const float r = rc * (0.05f + 0.90f * (static_cast<float>(i) + 0.5f) /
                                      static_cast<float>(kSamplesPerCutoff));
    const double ref_fc = evaluate_reference_fp64(rc, r).fc;
    const float fc_old = 0.5f * std::cos(kLegacyPi * (r * rcinv)) + 0.5f;
    const float fc_new = radial_basis::cutoff_value(rc, r);
    old_sum += static_cast<double>(fc_old) - ref_fc;
    new_sum += static_cast<double>(fc_new) - ref_fc;
  }
  const double old_mean = old_sum / kSamplesPerCutoff;
  const double new_mean = new_sum / kSamplesPerCutoff;
  return check(old_mean < -2.0e-8,
               "expected legacy formula mean bias < -2e-8, got " +
                   std::to_string(old_mean)) &&
         check(std::abs(new_mean) < 3.0e-9,
               "expected new formula mean bias < 3e-9, got " +
                   std::to_string(new_mean));
}

bool test_boundary_conditions() {
  constexpr std::array<float, 11> kCutoffs = {
      3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f, 8.0f};

  for (const float rc : kCutoffs) {
    // r == 0: fc == 1, dfc_dx == +0, f0 == 1, df0_dx == 0, fk(0) == 1.
    float r_scaled = -1.0f;
    float fc = 0.0f;
    float dfc_dx = -1.0f;
    radial_basis::cutoff_value_and_scaled_derivative(
        rc, 0.0f, r_scaled, fc, dfc_dx);
    if (!check(r_scaled == 0.0f && fc == 1.0f && dfc_dx == 0.0f &&
                   !std::signbit(dfc_dx) &&
                   radial_basis::cutoff_value(rc, 0.0f) == 1.0f,
               "r==0 cutoff check failed")) {
      return false;
    }
    for (int k = 0; k <= kMaxBasis; ++k) {
      float fn = 0.0f;
      float dfn_dx = 0.0f;
      radial_basis::chebyshev_basis_scaled(k, r_scaled, fc, dfc_dx, fn, dfn_dx);
      const float expected_dfn = -2.0f * static_cast<float>(k * k);
      if (!check(fn == 1.0f && std::abs(dfn_dx - expected_dfn) < 1.0e-4f,
                 "r==0 basis check failed")) {
        return false;
      }
    }

    // r == rc and r > rc: exact zero across fc, dfc_dx, fn, dfn_dx.
    for (const float r_out : {rc, rc + 0.5f}) {
      radial_basis::cutoff_value_and_scaled_derivative(
          rc, r_out, r_scaled, fc, dfc_dx);
      if (!check(fc == 0.0f && dfc_dx == 0.0f &&
                     radial_basis::cutoff_value(rc, r_out) == 0.0f,
                 "r>=rc cutoff check failed")) {
        return false;
      }
      for (int k = 0; k <= kMaxBasis; ++k) {
        float fn = 1.0f;
        float dfn_dx = 1.0f;
        radial_basis::chebyshev_basis_scaled(
            k, r_scaled, fc, dfc_dx, fn, dfn_dx);
        if (!check(fn == 0.0f && dfn_dx == 0.0f, "r>=rc basis check failed")) {
          return false;
        }
      }
    }

    // Immediate predecessor below rc: must stay finite, non-negative, non-NaN,
    // and bounded smoothly near zero; clamped branch r_scaled == 1 must return 0.
    const float r_prev = std::nextafter(rc, 0.0f);
    radial_basis::cutoff_value_and_scaled_derivative(
        rc, r_prev, r_scaled, fc, dfc_dx);
    if (!check(std::isfinite(r_scaled) && r_scaled <= 1.0f &&
                   std::isfinite(fc) && fc >= 0.0f && fc <= 1.0e-7f &&
                   std::isfinite(dfc_dx) && dfc_dx <= 0.0f &&
                   dfc_dx >= -1.0e-6f &&
                   radial_basis::cutoff_value_from_scaled(1.0f) == 0.0f,
               "nextafter(rc, 0) cutoff check failed")) {
      return false;
    }
    for (int k = 0; k <= kMaxBasis; ++k) {
      float fn = 0.0f;
      float dfn_dx = 0.0f;
      radial_basis::chebyshev_basis_scaled(k, r_scaled, fc, dfc_dx, fn, dfn_dx);
      if (!check(std::isfinite(fn) && fn >= 0.0f && fn <= 1.0e-7f &&
                     std::isfinite(dfn_dx) && std::abs(dfn_dx) <= 1.0e-6f,
                 "nextafter(rc, 0) basis check failed")) {
        return false;
      }
      radial_basis::chebyshev_basis_scaled(k, 1.0f, 0.0f, 0.0f, fn, dfn_dx);
      if (!check(fn == 0.0f && dfn_dx == 0.0f, "r_scaled==1 basis check")) {
        return false;
      }
    }
  }
  return true;
}

bool test_zbl_cutoff_and_boundaries() {
  for (const auto [inner, outer] :
       std::array<std::pair<float, float>, 2>{{{0.9f, 1.8f}, {1.0f, 2.0f}}}) {
    float fc = -1.0f;
    float fcp = -1.0f;

    radial_basis::zbl_cutoff_value_and_derivative(
        inner, outer, inner * 0.5f, fc, fcp);
    if (!check(fc == 1.0f && fcp == 0.0f, "ZBL r<inner check failed")) {
      return false;
    }

    radial_basis::zbl_cutoff_value_and_derivative(inner, outer, inner, fc, fcp);
    if (!check(fc == 1.0f && fcp == 0.0f && !std::signbit(fcp),
               "ZBL r==inner check failed")) {
      return false;
    }

    radial_basis::zbl_cutoff_value_and_derivative(inner, outer, outer, fc, fcp);
    if (!check(fc == 0.0f && fcp == 0.0f, "ZBL r==outer check failed")) {
      return false;
    }

    const float r_prev = std::nextafter(outer, 0.0f);
    radial_basis::zbl_cutoff_value_and_derivative(
        inner, outer, r_prev, fc, fcp);
    if (!check(std::isfinite(fc) && fc >= 0.0f && fc <= 1.0e-6f &&
                   std::isfinite(fcp) && fcp <= 0.0f,
               "ZBL nextafter(outer, 0) check failed")) {
      return false;
    }

    double sum_fc_err = 0.0;
    double sum_fcp_err = 0.0;
    const double span64 = static_cast<double>(outer) - static_cast<double>(inner);
    for (int i = 0; i < kSamplesPerCutoff; ++i) {
      const float r = inner + (outer - inner) *
                                  (0.05f + 0.90f *
                                               (static_cast<float>(i) + 0.5f) /
                                               static_cast<float>(kSamplesPerCutoff));
      radial_basis::zbl_cutoff_value_and_derivative(inner, outer, r, fc, fcp);
      const double phase = kPi * (static_cast<double>(r) - static_cast<double>(inner)) / span64;
      const double fc64 = 0.5 * std::cos(phase) + 0.5;
      const double fcp64 = -0.5 * (kPi / span64) * std::sin(phase);
      sum_fc_err += static_cast<double>(fc) - fc64;
      sum_fcp_err += static_cast<double>(fcp) - fcp64;
    }
    const double mean_fc = sum_fc_err / kSamplesPerCutoff;
    const double mean_fcp = sum_fcp_err / kSamplesPerCutoff;
    if (!check(std::abs(mean_fc) < 3.0e-9,
               "ZBL mean fc bias=" + std::to_string(mean_fc)) ||
        !check(std::abs(mean_fcp) < 1.5e-8,
               "ZBL mean fcp bias=" + std::to_string(mean_fcp))) {
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  if (!test_unbiased_across_cutoffs()) {
    return EXIT_FAILURE;
  }
  if (!test_legacy_bias_regression()) {
    return EXIT_FAILURE;
  }
  if (!test_boundary_conditions()) {
    return EXIT_FAILURE;
  }
  if (!test_zbl_cutoff_and_boundaries()) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
