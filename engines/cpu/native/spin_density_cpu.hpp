#pragma once

#include "../../common/spin_density_layout.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#ifndef NEP_RESTRICT
#if defined(_MSC_VER)
#define NEP_RESTRICT __restrict
#elif defined(__clang__) || defined(__GNUC__)
#define NEP_RESTRICT __restrict__
#else
#define NEP_RESTRICT
#endif
#endif

#if defined(NEP_ADAPTERS_CPU_USE_CBLAS)
#if defined(NEP_ADAPTERS_CPU_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

namespace nep_adapters::cpu_spin {
using spin_density::Layout;

struct Value {
  double value = 0;
  std::array<double, 3> derivative{};
};

struct PrimitiveTable {
  std::vector<double> val;
  std::vector<double> dx;
  std::vector<double> dy;
  std::vector<double> dz;

  void resize(const std::size_t total_entries) {
    if (val.size() < total_entries) {
      val.resize(total_entries);
      dx.resize(total_entries);
      dy.resize(total_entries);
      dz.resize(total_entries);
    }
  }

  std::size_t size() const { return val.size(); }
};

struct Edge {
  int neighbor = -1;
  double displacement[3]{}, distance = 0;
  double weights[9]{}, derivatives[9]{};
};

struct EdgeGradient {
  int neighbor = -1;
  double displacement[3]{}, position[3]{}, neighbor_spin[3]{};
};

struct CenterScratch {
  std::vector<double> moments, pull;
  // Forward density and backward contraction are never live together.
  // Layout: [S, cmax, G] for NoSOC; [S, G, cmax] for SOC.
  std::vector<double> neighbor_tensor;
  std::vector<double> density_a0;
  std::vector<double> edge_u;  // 4 doubles per edge: inv_d, ux, uy, uz
  std::vector<double> edge_y;
  std::vector<double> edge_yx;
  std::vector<double> edge_yy;
  std::vector<double> edge_yz;
  std::vector<double> edge_phi;  // [E, S]
  std::vector<double> edge_wy;   // [E, cmax*G] (NoSOC: [c, g], SOC: [g, c])
  std::vector<double> t_transposed;
  std::vector<double> p_tile;    // SW[E, S]
  std::vector<double> q_tile;    // Z[E, cmax*G]
  std::vector<double> edge_spin_weights;
  std::vector<EdgeGradient> edge_gradients;
  int cached_atom = -1;
  std::size_t cached_edge_count = 0;
  int cached_lmax = -1;
  bool cached_has_grad = false;
};

struct Batch8Scratch {
  std::vector<double> nt8;       // [S * CG * 8]
  std::vector<double> d0_8;      // [CG * 8]
  std::vector<double> moments8;  // [cmax * components * 8]
  std::vector<double> pull8;     // [cmax * components * 8]
  std::vector<double> cv8;       // [S * 8]
  std::vector<double> csa8;      // [S * 8]
  std::vector<double> q8;        // [layout.dimension * 8]
  std::vector<double> fp8;       // [layout.dimension * 8]
  std::vector<double> m8;        // [81 * cmax * 8] SOC temp
  std::vector<double> ann_q_soa;   // [ann_dim * 8]
  std::vector<double> ann_fp_soa;  // [ann_dim * 8]
};

inline void zero_doubles(std::vector<double>& vec, const std::size_t count) {
  if (vec.size() < count) {
    vec.resize(count);
  }
  if (count > 0) {
    std::memset(vec.data(), 0, count * sizeof(double));
  }
}

inline double power(double x, int n) {
  double result = 1.0;
  for (int i = 0; i < n; ++i) result *= x;
  return result;
}

// Exact closed-form real spherical harmonics matching spin_density::harmonics
// in engines/common/spin_density_tables.hpp for lmax in 0..4.
inline void spherical_planes_closed_form(
    const int lmax,
    const double* NEP_RESTRICT u,
    double* NEP_RESTRICT y,
    double* NEP_RESTRICT yx,
    double* NEP_RESTRICT yy,
    double* NEP_RESTRICT yz,
    const bool compute_grad) {
  const double x = u[0], v = u[1], z = u[2];
  y[0] = 0.99999999999999944;
  if (compute_grad) {
    yx[0] = 0.0;
    yy[0] = 0.0;
    yz[0] = 0.0;
  }
  if (lmax <= 0) return;

  // L = 1
  constexpr double c1_1 = 1.7320508075688779;
  constexpr double c1_2 = 1.732050807568877;
  constexpr double c1_3 = 1.7320508075688763;
  y[1] = c1_1 * x;
  y[2] = c1_2 * v;
  y[3] = c1_3 * z;
  if (compute_grad) {
    yx[1] = c1_1; yy[1] = 0.0;  yz[1] = 0.0;
    yx[2] = 0.0;  yy[2] = c1_2; yz[2] = 0.0;
    yx[3] = 0.0;  yy[3] = 0.0;  yz[3] = c1_3;
  }
  if (lmax <= 1) return;

  // L = 2
  const double x2 = x * x;
  const double v2 = v * v;
  const double z2 = z * z;
  const double xv = x * v;
  const double xz = x * z;
  const double vz = v * z;

  constexpr double c2_4 = 3.8729833462074152;
  constexpr double c2_5 = 3.8729833462074157;
  constexpr double c2_6z = -1.1180339887498949;
  constexpr double c2_6v = 2.2360679774997889;
  constexpr double c2_6x = -1.1180339887498953;
  constexpr double c2_7 = 3.8729833462074188;
  constexpr double c2_8z = 1.9364916731037074;
  constexpr double c2_8x = -1.9364916731037087;

  y[4] = c2_4 * xz;
  y[5] = c2_5 * xv;
  y[6] = c2_6z * z2 + c2_6v * v2 + c2_6x * x2;
  y[7] = c2_7 * vz;
  y[8] = c2_8z * z2 + c2_8x * x2;
  if (compute_grad) {
    yx[4] = c2_4 * z;          yy[4] = 0.0;               yz[4] = c2_4 * x;
    yx[5] = c2_5 * v;          yy[5] = c2_5 * x;          yz[5] = 0.0;
    yx[6] = (2.0 * c2_6x) * x; yy[6] = (2.0 * c2_6v) * v; yz[6] = (2.0 * c2_6z) * z;
    yx[7] = 0.0;               yy[7] = c2_7 * z;          yz[7] = c2_7 * v;
    yx[8] = (2.0 * c2_8x) * x; yy[8] = 0.0;               yz[8] = (2.0 * c2_8z) * z;
  }
  if (lmax <= 2) return;

  // L = 3
  const double x3 = x2 * x;
  const double v3 = v2 * v;
  const double z3 = z2 * z;

  constexpr double c3_9a = 6.2749501990055663;
  constexpr double c3_9b = -2.091650066335188;
  constexpr double c3_10 = 10.246950765959587;
  constexpr double c3_11a = -1.6201851746019649;
  constexpr double c3_11b = 6.4807406984078559;
  constexpr double c3_11c = -1.6201851746019633;
  constexpr double c3_12a = -3.9686269665968879;
  constexpr double c3_12b = 2.6457513110645934;
  constexpr double c3_12c = -3.9686269665968865;
  constexpr double c3_13a = -1.6201851746019647;
  constexpr double c3_13b = 6.4807406984078559;
  constexpr double c3_13c = -1.6201851746019624;
  constexpr double c3_14a = 5.1234753829797963;
  constexpr double c3_14b = -5.1234753829798008;
  constexpr double c3_15a = 2.091650066335188;
  constexpr double c3_15b = -6.2749501990055645;

  y[9]  = x * (c3_9a * z2 + c3_9b * x2);
  y[10] = c3_10 * x * vz;
  y[11] = x * (c3_11a * z2 + c3_11b * v2 + c3_11c * x2);
  y[12] = v * (c3_12a * z2 + c3_12b * v2 + c3_12c * x2);
  y[13] = z * (c3_13a * z2 + c3_13b * v2 + c3_13c * x2);
  y[14] = v * (c3_14a * z2 + c3_14b * x2);
  y[15] = z * (c3_15a * z2 + c3_15b * x2);
  if (compute_grad) {
    yx[9]  = c3_9a * z2 + (3.0 * c3_9b) * x2;
    yy[9]  = 0.0;
    yz[9]  = (2.0 * c3_9a) * xz;

    yx[10] = c3_10 * vz;
    yy[10] = c3_10 * xz;
    yz[10] = c3_10 * xv;

    yx[11] = c3_11a * z2 + c3_11b * v2 + (3.0 * c3_11c) * x2;
    yy[11] = (2.0 * c3_11b) * xv;
    yz[11] = (2.0 * c3_11a) * xz;

    yx[12] = (2.0 * c3_12c) * xv;
    yy[12] = c3_12a * z2 + (3.0 * c3_12b) * v2 + c3_12c * x2;
    yz[12] = (2.0 * c3_12a) * vz;

    yx[13] = (2.0 * c3_13c) * xz;
    yy[13] = (2.0 * c3_13b) * vz;
    yz[13] = (3.0 * c3_13a) * z2 + c3_13b * v2 + c3_13c * x2;

    yx[14] = (2.0 * c3_14b) * xv;
    yy[14] = c3_14a * z2 + c3_14b * x2;
    yz[14] = (2.0 * c3_14a) * vz;

    yx[15] = (2.0 * c3_15b) * xz;
    yy[15] = 0.0;
    yz[15] = (3.0 * c3_15a) * z2 + c3_15b * x2;
  }
  if (lmax <= 3) return;

  // L = 4
  const double x4 = x2 * x2;
  const double v4 = v2 * v2;
  const double z4 = z2 * z2;

  constexpr double c4_16a = 8.8741196746494264;
  constexpr double c4_16b = -8.8741196746494388;
  constexpr double c4_17a = 18.824850597016678;
  constexpr double c4_17b = -6.2749501990055681;
  constexpr double c4_18a = -3.3541019662496834;
  constexpr double c4_18b = 20.124611797498094;
  constexpr double c4_18c = -3.3541019662496856;
  constexpr double c4_19a = -7.1151247353788483;
  constexpr double c4_19b = 9.4868329805051363;
  constexpr double c4_19c = -7.1151247353788518;
  constexpr double c4_20z4 = 1.1250000000000013;
  constexpr double c4_20v2z2 = -9.0000000000000053;
  constexpr double c4_20v4 = 3.0000000000000027;
  constexpr double c4_20x2z2 = 2.2499999999999973;
  constexpr double c4_20x2v2 = -9.0;
  constexpr double c4_20x4 = 1.1249999999999996;
  constexpr double c4_21a = -7.1151247353788563;
  constexpr double c4_21b = 9.4868329805051452;
  constexpr double c4_21c = -7.1151247353788563;
  constexpr double c4_22z4 = -1.677050983124841;
  constexpr double c4_22v2z2 = 10.062305898749043;
  constexpr double c4_22x2v2 = -10.062305898749051;
  constexpr double c4_22x4 = 1.6770509831248412;
  constexpr double c4_23a = 6.2749501990055645;
  constexpr double c4_23b = -18.824850597016713;
  constexpr double c4_24z4 = 2.2185299186623544;
  constexpr double c4_24x2z2 = -13.311179511974146;
  constexpr double c4_24x4 = 2.2185299186623557;

  y[16] = xz * (c4_16a * z2 + c4_16b * x2);
  y[17] = xv * (c4_17a * z2 + c4_17b * x2);
  y[18] = xz * (c4_18a * z2 + c4_18b * v2 + c4_18c * x2);
  y[19] = xv * (c4_19a * z2 + c4_19b * v2 + c4_19c * x2);
  y[20] = c4_20z4 * z4 + c4_20v2z2 * (v2 * z2) + c4_20v4 * v4 +
          c4_20x2z2 * (x2 * z2) + c4_20x2v2 * (x2 * v2) + c4_20x4 * x4;
  y[21] = vz * (c4_21a * z2 + c4_21b * v2 + c4_21c * x2);
  y[22] = c4_22z4 * z4 + c4_22v2z2 * (v2 * z2) + c4_22x2v2 * (x2 * v2) + c4_22x4 * x4;
  y[23] = vz * (c4_23a * z2 + c4_23b * x2);
  y[24] = c4_24z4 * z4 + c4_24x2z2 * (x2 * z2) + c4_24x4 * x4;

  if (compute_grad) {
    yx[16] = z * (c4_16a * z2 + (3.0 * c4_16b) * x2);
    yy[16] = 0.0;
    yz[16] = x * ((3.0 * c4_16a) * z2 + c4_16b * x2);

    yx[17] = v * (c4_17a * z2 + (3.0 * c4_17b) * x2);
    yy[17] = x * (c4_17a * z2 + c4_17b * x2);
    yz[17] = (2.0 * c4_17a) * xv * z;

    yx[18] = z * (c4_18a * z2 + c4_18b * v2 + (3.0 * c4_18c) * x2);
    yy[18] = (2.0 * c4_18b) * xz * v;
    yz[18] = x * ((3.0 * c4_18a) * z2 + c4_18b * v2 + c4_18c * x2);

    yx[19] = v * (c4_19a * z2 + c4_19b * v2 + (3.0 * c4_19c) * x2);
    yy[19] = x * (c4_19a * z2 + (3.0 * c4_19b) * v2 + c4_19c * x2);
    yz[19] = (2.0 * c4_19a) * xv * z;

    yx[20] = x * ((2.0 * c4_20x2z2) * z2 + (2.0 * c4_20x2v2) * v2 + (4.0 * c4_20x4) * x2);
    yy[20] = v * ((2.0 * c4_20v2z2) * z2 + (4.0 * c4_20v4) * v2 + (2.0 * c4_20x2v2) * x2);
    yz[20] = z * ((4.0 * c4_20z4) * z2 + (2.0 * c4_20v2z2) * v2 + (2.0 * c4_20x2z2) * x2);

    yx[21] = (2.0 * c4_21c) * vz * x;
    yy[21] = z * (c4_21a * z2 + (3.0 * c4_21b) * v2 + c4_21c * x2);
    yz[21] = v * ((3.0 * c4_21a) * z2 + c4_21b * v2 + c4_21c * x2);

    yx[22] = x * ((2.0 * c4_22x2v2) * v2 + (4.0 * c4_22x4) * x2);
    yy[22] = v * ((2.0 * c4_22v2z2) * z2 + (2.0 * c4_22x2v2) * x2);
    yz[22] = z * ((4.0 * c4_22z4) * z2 + (2.0 * c4_22v2z2) * v2);

    yx[23] = (2.0 * c4_23b) * vz * x;
    yy[23] = z * (c4_23a * z2 + c4_23b * x2);
    yz[23] = v * ((3.0 * c4_23a) * z2 + c4_23b * x2);

    yx[24] = x * ((2.0 * c4_24x2z2) * z2 + (4.0 * c4_24x4) * x2);
    yy[24] = 0.0;
    yz[24] = z * ((4.0 * c4_24z4) * z2 + (2.0 * c4_24x2z2) * x2);
  }
}

inline void primitives_at(const Layout& layout, const double* s,
                          PrimitiveTable& table, const int atom) {
  double y_val[25], y_dx[25], y_dy[25], y_dz[25];
  spherical_planes_closed_form(layout.lmax, s, y_val, y_dx, y_dy, y_dz, true);
  const double s2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
  const std::size_t row_off = static_cast<std::size_t>(atom) * layout.spin_components;
  double* NEP_RESTRICT out_val = table.val.data() + row_off;
  double* NEP_RESTRICT out_dx = table.dx.data() + row_off;
  double* NEP_RESTRICT out_dy = table.dy.data() + row_off;
  double* NEP_RESTRICT out_dz = table.dz.data() + row_off;
  for (const auto& p : layout.primitives) {
    const int exponent = (p.degree - p.l) / 2;
    const double factor = power(s2, exponent);
    const double gradient = exponent ? 2.0 * exponent * power(s2, exponent - 1) : 0.0;
    const int base = p.l * p.l;
    const int count = 2 * p.l + 1;
    for (int m = 0; m < count; ++m) {
      const int idx = p.offset + m;
      const double hv = y_val[base + m];
      out_val[idx] = factor * hv;
      out_dx[idx] = factor * y_dx[base + m] + gradient * s[0] * hv;
      out_dy[idx] = factor * y_dy[base + m] + gradient * s[1] * hv;
      out_dz[idx] = factor * y_dz[base + m] + gradient * s[2] * hv;
    }
  }
}

// Register-blocked C[M, N] = A[K, M]^T * B[K, N]
inline void small_gemm_tn(
    const int M,
    const int N,
    const int K,
    const double* NEP_RESTRICT A,
    const double* NEP_RESTRICT B,
    double* NEP_RESTRICT C) {
#if defined(NEP_ADAPTERS_CPU_USE_CBLAS)
  if (static_cast<std::int64_t>(M) * N * K >= 1024) {
    cblas_dgemm(
        CblasRowMajor, CblasTrans, CblasNoTrans,
        M, N, K, 1.0, A, M, B, N, 0.0, C, N);
    return;
  }
#endif
  std::fill(C, C + static_cast<std::size_t>(M) * N, 0.0);
  int m = 0;
  for (; m + 3 < M; m += 4) {
    double* NEP_RESTRICT c0 = C + static_cast<std::size_t>(m + 0) * N;
    double* NEP_RESTRICT c1 = C + static_cast<std::size_t>(m + 1) * N;
    double* NEP_RESTRICT c2 = C + static_cast<std::size_t>(m + 2) * N;
    double* NEP_RESTRICT c3 = C + static_cast<std::size_t>(m + 3) * N;
    for (int k = 0; k < K; ++k) {
      const double* NEP_RESTRICT a_row = A + static_cast<std::size_t>(k) * M + m;
      const double a0 = a_row[0];
      const double a1 = a_row[1];
      const double a2 = a_row[2];
      const double a3 = a_row[3];
      const double* NEP_RESTRICT b_row = B + static_cast<std::size_t>(k) * N;
      for (int n = 0; n < N; ++n) {
        const double bv = b_row[n];
        c0[n] += a0 * bv;
        c1[n] += a1 * bv;
        c2[n] += a2 * bv;
        c3[n] += a3 * bv;
      }
    }
  }
  for (; m < M; ++m) {
    double* NEP_RESTRICT c0 = C + static_cast<std::size_t>(m) * N;
    for (int k = 0; k < K; ++k) {
      const double a0 = A[static_cast<std::size_t>(k) * M + m];
      const double* NEP_RESTRICT b_row = B + static_cast<std::size_t>(k) * N;
      for (int n = 0; n < N; ++n) {
        c0[n] += a0 * b_row[n];
      }
    }
  }
}

// Register-blocked C[M, N] = A[M, K] * B[K, N]
inline void small_gemm_nn(
    const int M,
    const int N,
    const int K,
    const double* NEP_RESTRICT A,
    const double* NEP_RESTRICT B,
    double* NEP_RESTRICT C) {
#if defined(NEP_ADAPTERS_CPU_USE_CBLAS)
  if (static_cast<std::int64_t>(M) * N * K >= 1024) {
    cblas_dgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        M, N, K, 1.0, A, K, B, N, 0.0, C, N);
    return;
  }
#endif
  std::fill(C, C + static_cast<std::size_t>(M) * N, 0.0);
  int m = 0;
  for (; m + 3 < M; m += 4) {
    const double* NEP_RESTRICT a0_row = A + static_cast<std::size_t>(m + 0) * K;
    const double* NEP_RESTRICT a1_row = A + static_cast<std::size_t>(m + 1) * K;
    const double* NEP_RESTRICT a2_row = A + static_cast<std::size_t>(m + 2) * K;
    const double* NEP_RESTRICT a3_row = A + static_cast<std::size_t>(m + 3) * K;
    double* NEP_RESTRICT c0 = C + static_cast<std::size_t>(m + 0) * N;
    double* NEP_RESTRICT c1 = C + static_cast<std::size_t>(m + 1) * N;
    double* NEP_RESTRICT c2 = C + static_cast<std::size_t>(m + 2) * N;
    double* NEP_RESTRICT c3 = C + static_cast<std::size_t>(m + 3) * N;
    for (int k = 0; k < K; ++k) {
      const double a0 = a0_row[k];
      const double a1 = a1_row[k];
      const double a2 = a2_row[k];
      const double a3 = a3_row[k];
      const double* NEP_RESTRICT b_row = B + static_cast<std::size_t>(k) * N;
      for (int n = 0; n < N; ++n) {
        const double bv = b_row[n];
        c0[n] += a0 * bv;
        c1[n] += a1 * bv;
        c2[n] += a2 * bv;
        c3[n] += a3 * bv;
      }
    }
  }
  for (; m < M; ++m) {
    const double* NEP_RESTRICT a0_row = A + static_cast<std::size_t>(m) * K;
    double* NEP_RESTRICT c0 = C + static_cast<std::size_t>(m) * N;
    for (int k = 0; k < K; ++k) {
      const double a0 = a0_row[k];
      const double* NEP_RESTRICT b_row = B + static_cast<std::size_t>(k) * N;
      for (int n = 0; n < N; ++n) {
        c0[n] += a0 * b_row[n];
      }
    }
  }
}

inline bool use_c_inner_layout(const Layout& layout) {
  return layout.soc != 0 || layout.channels >= 8;
}

inline void populate_edge_matrices(
    const Layout& layout,
    const PrimitiveTable& primitives,
    const std::vector<Edge>& edges,
    CenterScratch& scratch,
    const bool compute_grad) {
  const int cmax = layout.channels;
  const int S = layout.spin_components;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int CG = cmax * G;
  const std::size_t E = edges.size();
  const double* NEP_RESTRICT prim_val = primitives.val.data();

  scratch.edge_u.resize(E * 4);
  scratch.edge_y.resize(E * static_cast<std::size_t>(G));
  if (compute_grad) {
    scratch.edge_yx.resize(E * static_cast<std::size_t>(G));
    scratch.edge_yy.resize(E * static_cast<std::size_t>(G));
    scratch.edge_yz.resize(E * static_cast<std::size_t>(G));
  }
  scratch.edge_phi.resize(E * static_cast<std::size_t>(S));
  scratch.edge_wy.resize(E * static_cast<std::size_t>(CG));

  const bool c_inner = use_c_inner_layout(layout);
  for (std::size_t e = 0; e < E; ++e) {
    const auto& edge = edges[e];
    const double inv_d = 1.0 / edge.distance;
    const double u[3] = {
        edge.displacement[0] * inv_d,
        edge.displacement[1] * inv_d,
        edge.displacement[2] * inv_d,
    };
    double* NEP_RESTRICT eu = scratch.edge_u.data() + e * 4;
    eu[0] = inv_d;
    eu[1] = u[0];
    eu[2] = u[1];
    eu[3] = u[2];

    const std::size_t g_off = e * static_cast<std::size_t>(G);
    double* NEP_RESTRICT y_row = scratch.edge_y.data() + g_off;
    double* NEP_RESTRICT yx_row = compute_grad ? (scratch.edge_yx.data() + g_off) : nullptr;
    double* NEP_RESTRICT yy_row = compute_grad ? (scratch.edge_yy.data() + g_off) : nullptr;
    double* NEP_RESTRICT yz_row = compute_grad ? (scratch.edge_yz.data() + g_off) : nullptr;
    spherical_planes_closed_form(layout.lmax, u, y_row, yx_row, yy_row, yz_row, compute_grad);

    const double* NEP_RESTRICT phi =
        prim_val + static_cast<std::size_t>(edge.neighbor) * S;
    double* NEP_RESTRICT phi_dst = scratch.edge_phi.data() + e * static_cast<std::size_t>(S);
    phi_dst[0] = 1.0;
    if (S > 1) {
      std::memcpy(phi_dst + 1, phi + 1, static_cast<std::size_t>(S - 1) * sizeof(double));
    }

    double* NEP_RESTRICT wy_row = scratch.edge_wy.data() + e * static_cast<std::size_t>(CG);
    if (G == 1) {
      const double y0 = y_row[0];
      for (int c = 0; c < cmax; ++c) {
        wy_row[c] = edge.weights[c] * y0;
      }
    } else if (!c_inner) {
      for (int c = 0; c < cmax; ++c) {
        const double wc = edge.weights[c];
        double* NEP_RESTRICT dst = wy_row + c * G;
        for (int g = 0; g < G; ++g) {
          dst[g] = wc * y_row[g];
        }
      }
    } else if (cmax == 2) {
      const double w0 = edge.weights[0];
      const double w1 = edge.weights[1];
      for (int g = 0; g < G; ++g) {
        const double yg = y_row[g];
        wy_row[g * 2 + 0] = yg * w0;
        wy_row[g * 2 + 1] = yg * w1;
      }
    } else if (cmax == 3) {
      const double w0 = edge.weights[0];
      const double w1 = edge.weights[1];
      const double w2 = edge.weights[2];
      for (int g = 0; g < G; ++g) {
        const double yg = y_row[g];
        wy_row[g * 3 + 0] = yg * w0;
        wy_row[g * 3 + 1] = yg * w1;
        wy_row[g * 3 + 2] = yg * w2;
      }
    } else {
#if defined(__AVX512F__)
      if (cmax == 9) {
        const __m512d vw = _mm512_loadu_pd(edge.weights);
        const double w8 = edge.weights[8];
        for (int g = 0; g < G; ++g) {
          const double yg = y_row[g];
          double* NEP_RESTRICT dst = wy_row + g * 9;
          _mm512_storeu_pd(dst, _mm512_mul_pd(_mm512_set1_pd(yg), vw));
          dst[8] = yg * w8;
        }
      } else
#endif
      {
        for (int g = 0; g < G; ++g) {
          const double yg = y_row[g];
          double* NEP_RESTRICT dst = wy_row + g * cmax;
          for (int c = 0; c < cmax; ++c) {
            dst[c] = yg * edge.weights[c];
          }
        }
      }
    }
  }
}

template <int DG>
inline void nosoc_forward_group(
    const Layout::NoSocGroup& group,
    const int c,
    const int cmax,
    const int G,
    const double* NEP_RESTRICT center_val,
    const double* NEP_RESTRICT weights,
    const double* NEP_RESTRICT center_weights,
    const double* NEP_RESTRICT nt_c,
    double* NEP_RESTRICT mom,
    double* NEP_RESTRICT q) {
  const int dj = 2 * group.j + 1;
  const int g_base = group.g * group.g;
  const int nc = group.neighbor_count;

  double cv_sum[9];
  {
    const double wp0 = weights[static_cast<std::size_t>(group.center_path[0]) * cmax + c];
    const double* NEP_RESTRICT cv0 = center_val + group.center_prim_offset[0];
    for (int a = 0; a < dj; ++a) {
      cv_sum[a] = wp0 * cv0[a];
    }
    for (int k = 1; k < group.center_count; ++k) {
      const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
      const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
      for (int a = 0; a < dj; ++a) {
        cv_sum[a] += wp * cv[a];
      }
    }
  }

  const double* NEP_RESTRICT nt0 = nt_c + g_base;
  double norm = 0.0;

  if constexpr (DG == 1) {
    const double scale = nt0[0];
    for (int a = 0; a < dj; ++a) {
      mom[a] = scale * cv_sum[a];
    }
    for (int k = 0; k < group.center_count; ++k) {
      const int w_idx = group.center_weight_idx[k];
      if (w_idx >= 0) {
        const double cw = center_weights[static_cast<std::size_t>(w_idx) * cmax + c];
        const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
        for (int a = 0; a < dj; ++a) {
          mom[a] += cw * cv[a];
        }
      }
    }
    if (nc == 1) {
      const double wp0 = weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c];
      const double* NEP_RESTRICT nt_p0 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G;
      for (int a = 0; a < dj; ++a) {
        const double v = mom[a] + wp0 * nt_p0[a * G];
        mom[a] = v;
        norm += v * v;
      }
    } else if (nc == 2) {
      const double wp0 = weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c];
      const double wp1 = weights[static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c];
      const double* NEP_RESTRICT nt_p0 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G;
      const double* NEP_RESTRICT nt_p1 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[1]) * G;
      for (int a = 0; a < dj; ++a) {
        const double v = mom[a] + wp0 * nt_p0[a * G] + wp1 * nt_p1[a * G];
        mom[a] = v;
        norm += v * v;
      }
    } else {
      for (int k = 0; k < nc; ++k) {
        const double wp = weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c];
        const double* NEP_RESTRICT nt_pk =
            nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * G;
        for (int a = 0; a < dj; ++a) {
          mom[a] += wp * nt_pk[a * G];
        }
      }
      for (int a = 0; a < dj; ++a) {
        norm += mom[a] * mom[a];
      }
    }
    q[group.norm_column + c] = norm / static_cast<double>(group.size);
    if (group.scalar_column >= 0) {
      q[group.scalar_column + c] = mom[0];
    }
    return;
  }

#if defined(__AVX512F__)
  if constexpr (DG == 3 || DG == 5 || DG == 7) {
    constexpr __mmask8 kMask = static_cast<__mmask8>((1u << DG) - 1u);
    const __m512d v_nt0 = _mm512_maskz_loadu_pd(kMask, nt0);
    __m512d v_norm = _mm512_setzero_pd();
    if (nc == 1) {
      const __m512d v_wp0 =
          _mm512_set1_pd(weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c]);
      const double* NEP_RESTRICT nt_p0 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G + g_base;
      for (int a = 0; a < dj; ++a) {
        __m512d v = _mm512_mul_pd(_mm512_set1_pd(cv_sum[a]), v_nt0);
        v = _mm512_fmadd_pd(v_wp0, _mm512_maskz_loadu_pd(kMask, nt_p0 + a * G), v);
        _mm512_mask_storeu_pd(mom + a * DG, kMask, v);
        v_norm = _mm512_fmadd_pd(v, v, v_norm);
      }
    } else if (nc == 2) {
      const __m512d v_wp0 =
          _mm512_set1_pd(weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c]);
      const __m512d v_wp1 =
          _mm512_set1_pd(weights[static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c]);
      const double* NEP_RESTRICT nt_p0 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G + g_base;
      const double* NEP_RESTRICT nt_p1 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[1]) * G + g_base;
      for (int a = 0; a < dj; ++a) {
        __m512d v = _mm512_mul_pd(_mm512_set1_pd(cv_sum[a]), v_nt0);
        v = _mm512_fmadd_pd(v_wp0, _mm512_maskz_loadu_pd(kMask, nt_p0 + a * G), v);
        v = _mm512_fmadd_pd(v_wp1, _mm512_maskz_loadu_pd(kMask, nt_p1 + a * G), v);
        _mm512_mask_storeu_pd(mom + a * DG, kMask, v);
        v_norm = _mm512_fmadd_pd(v, v, v_norm);
      }
    } else {
      for (int a = 0; a < dj; ++a) {
        __m512d v = _mm512_mul_pd(_mm512_set1_pd(cv_sum[a]), v_nt0);
        for (int k = 0; k < nc; ++k) {
          const __m512d v_wp =
              _mm512_set1_pd(weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c]);
          const double* NEP_RESTRICT nt_pk =
              nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * G + g_base;
          v = _mm512_fmadd_pd(v_wp, _mm512_maskz_loadu_pd(kMask, nt_pk + a * G), v);
        }
        _mm512_mask_storeu_pd(mom + a * DG, kMask, v);
        v_norm = _mm512_fmadd_pd(v, v, v_norm);
      }
    }
    norm = _mm512_reduce_add_pd(v_norm);
    q[group.norm_column + c] = norm / static_cast<double>(group.size);
    return;
  } else if constexpr (DG == 9) {
    const __m512d v_nt0 = _mm512_loadu_pd(nt0);
    const double s_nt0 = nt0[8];
    __m512d v_norm = _mm512_setzero_pd();
    double s_norm = 0.0;
    if (nc == 1) {
      const double wp0 = weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c];
      const __m512d v_wp0 = _mm512_set1_pd(wp0);
      const double* NEP_RESTRICT nt_p0 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G + g_base;
      for (int a = 0; a < dj; ++a) {
        const double ca = cv_sum[a];
        const double* NEP_RESTRICT row0 = nt_p0 + a * G;
        double* NEP_RESTRICT dst = mom + a * 9;
        __m512d v = _mm512_fmadd_pd(v_wp0, _mm512_loadu_pd(row0), _mm512_mul_pd(_mm512_set1_pd(ca), v_nt0));
        const double vs = ca * s_nt0 + wp0 * row0[8];
        _mm512_storeu_pd(dst, v);
        dst[8] = vs;
        v_norm = _mm512_fmadd_pd(v, v, v_norm);
        s_norm += vs * vs;
      }
    } else if (nc == 2) {
      const double wp0 = weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c];
      const double wp1 = weights[static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c];
      const __m512d v_wp0 = _mm512_set1_pd(wp0);
      const __m512d v_wp1 = _mm512_set1_pd(wp1);
      const double* NEP_RESTRICT nt_p0 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G + g_base;
      const double* NEP_RESTRICT nt_p1 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[1]) * G + g_base;
      for (int a = 0; a < dj; ++a) {
        const double ca = cv_sum[a];
        const double* NEP_RESTRICT row0 = nt_p0 + a * G;
        const double* NEP_RESTRICT row1 = nt_p1 + a * G;
        double* NEP_RESTRICT dst = mom + a * 9;
        __m512d v = _mm512_mul_pd(_mm512_set1_pd(ca), v_nt0);
        v = _mm512_fmadd_pd(v_wp0, _mm512_loadu_pd(row0), v);
        v = _mm512_fmadd_pd(v_wp1, _mm512_loadu_pd(row1), v);
        const double vs = ca * s_nt0 + wp0 * row0[8] + wp1 * row1[8];
        _mm512_storeu_pd(dst, v);
        dst[8] = vs;
        v_norm = _mm512_fmadd_pd(v, v, v_norm);
        s_norm += vs * vs;
      }
    } else {
      for (int a = 0; a < dj; ++a) {
        const double ca = cv_sum[a];
        double* NEP_RESTRICT dst = mom + a * 9;
        __m512d v = _mm512_mul_pd(_mm512_set1_pd(ca), v_nt0);
        double vs = ca * s_nt0;
        for (int k = 0; k < nc; ++k) {
          const double wp = weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c];
          const double* NEP_RESTRICT rowk =
              nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * G + g_base + a * G;
          v = _mm512_fmadd_pd(_mm512_set1_pd(wp), _mm512_loadu_pd(rowk), v);
          vs += wp * rowk[8];
        }
        _mm512_storeu_pd(dst, v);
        dst[8] = vs;
        v_norm = _mm512_fmadd_pd(v, v, v_norm);
        s_norm += vs * vs;
      }
    }
    norm = _mm512_reduce_add_pd(v_norm) + s_norm;
    q[group.norm_column + c] = norm / static_cast<double>(group.size);
    return;
  }
#endif

  if (nc == 1) {
    const double wp0 = weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c];
    const double* NEP_RESTRICT nt_p0 =
        nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G + g_base;
    for (int a = 0; a < dj; ++a) {
      const double ca = cv_sum[a];
      const double* NEP_RESTRICT row0 = nt_p0 + a * G;
      double* NEP_RESTRICT dst = mom + a * DG;
      for (int m = 0; m < DG; ++m) {
        const double v = ca * nt0[m] + wp0 * row0[m];
        dst[m] = v;
        norm += v * v;
      }
    }
  } else if (nc == 2) {
    const double wp0 = weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c];
    const double wp1 = weights[static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c];
    const double* NEP_RESTRICT nt_p0 =
        nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G + g_base;
    const double* NEP_RESTRICT nt_p1 =
        nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[1]) * G + g_base;
    for (int a = 0; a < dj; ++a) {
      const double ca = cv_sum[a];
      const double* NEP_RESTRICT row0 = nt_p0 + a * G;
      const double* NEP_RESTRICT row1 = nt_p1 + a * G;
      double* NEP_RESTRICT dst = mom + a * DG;
      for (int m = 0; m < DG; ++m) {
        const double v = ca * nt0[m] + wp0 * row0[m] + wp1 * row1[m];
        dst[m] = v;
        norm += v * v;
      }
    }
  } else {
    for (int a = 0; a < dj; ++a) {
      const double ca = cv_sum[a];
      double* NEP_RESTRICT dst = mom + a * DG;
      for (int m = 0; m < DG; ++m) {
        dst[m] = ca * nt0[m];
      }
      for (int k = 0; k < nc; ++k) {
        const double wp = weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c];
        const double* NEP_RESTRICT rowk =
            nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * G + g_base + a * G;
        for (int m = 0; m < DG; ++m) {
          dst[m] += wp * rowk[m];
        }
      }
      for (int m = 0; m < DG; ++m) {
        norm += dst[m] * dst[m];
      }
    }
  }
  q[group.norm_column + c] = norm / static_cast<double>(group.size);
}

template <int DG>
inline void nosoc_gradients_group(
    const Layout::NoSocGroup& group,
    const int c,
    const int cmax,
    const int G,
    const int E,
    const double* NEP_RESTRICT center_val,
    const double* NEP_RESTRICT weights,
    const double* NEP_RESTRICT center_weights,
    const double* NEP_RESTRICT fp,
    const double* NEP_RESTRICT mom,
    const double* NEP_RESTRICT d0,
    double* NEP_RESTRICT nt_c,
    double* NEP_RESTRICT center_spin_adj) {
  const int dj = 2 * group.j + 1;
  const int g_base = group.g * group.g;
  const int nc = group.neighbor_count;
  const double scale = fp[group.norm_column + c] * (2.0 / static_cast<double>(group.size));

  if constexpr (DG == 1) {
    double pull_s[9];
    for (int a = 0; a < dj; ++a) {
      pull_s[a] = scale * mom[a];
    }
    if (group.scalar_column >= 0) {
      pull_s[0] += fp[group.scalar_column + c];
    }
    for (int k = 0; k < group.center_count; ++k) {
      const int w_idx = group.center_weight_idx[k];
      if (w_idx >= 0) {
        const double cw = center_weights[static_cast<std::size_t>(w_idx) * cmax + c];
        double* NEP_RESTRICT csa = center_spin_adj + group.center_prim_offset[k];
        for (int a = 0; a < dj; ++a) {
          csa[a] += cw * pull_s[a];
        }
      }
    }
    if (E == 0) {
      return;
    }
    double cv_sum[9];
    {
      const double wp0 = weights[static_cast<std::size_t>(group.center_path[0]) * cmax + c];
      const double* NEP_RESTRICT cv0 = center_val + group.center_prim_offset[0];
      for (int a = 0; a < dj; ++a) {
        cv_sum[a] = wp0 * cv0[a];
      }
      for (int k = 1; k < group.center_count; ++k) {
        const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
        const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
        for (int a = 0; a < dj; ++a) {
          cv_sum[a] += wp * cv[a];
        }
      }
    }
    const double d0_0 = d0[0];
    double t0_acc = 0.0;
    double pd[9];
    if (nc == 1) {
      const double wp0 = weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c];
      double* NEP_RESTRICT nt_p0 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G;
      for (int a = 0; a < dj; ++a) {
        const double pm = pull_s[a];
        t0_acc += cv_sum[a] * pm;
        pd[a] = d0_0 * pm;
        nt_p0[a * G] = wp0 * pm;
      }
    } else if (nc == 2) {
      const double wp0 = weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c];
      const double wp1 = weights[static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c];
      double* NEP_RESTRICT nt_p0 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G;
      double* NEP_RESTRICT nt_p1 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[1]) * G;
      for (int a = 0; a < dj; ++a) {
        const double pm = pull_s[a];
        t0_acc += cv_sum[a] * pm;
        pd[a] = d0_0 * pm;
        nt_p0[a * G] = wp0 * pm;
        nt_p1[a * G] = wp1 * pm;
      }
    } else {
      for (int a = 0; a < dj; ++a) {
        const double pm = pull_s[a];
        t0_acc += cv_sum[a] * pm;
        pd[a] = d0_0 * pm;
      }
      for (int k = 0; k < nc; ++k) {
        const double wp = weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c];
        double* NEP_RESTRICT nt_pk =
            nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * G;
        for (int a = 0; a < dj; ++a) {
          nt_pk[a * G] = wp * pull_s[a];
        }
      }
    }
    nt_c[0] += t0_acc;
    for (int k = 0; k < group.center_count; ++k) {
      const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
      double* NEP_RESTRICT csa = center_spin_adj + group.center_prim_offset[k];
      for (int a = 0; a < dj; ++a) {
        csa[a] += wp * pd[a];
      }
    }
    return;
  }

  double cv_sum[9];
  {
    const double wp0 = weights[static_cast<std::size_t>(group.center_path[0]) * cmax + c];
    const double* NEP_RESTRICT cv0 = center_val + group.center_prim_offset[0];
    for (int a = 0; a < dj; ++a) {
      cv_sum[a] = wp0 * cv0[a];
    }
    for (int k = 1; k < group.center_count; ++k) {
      const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
      const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
      for (int a = 0; a < dj; ++a) {
        cv_sum[a] += wp * cv[a];
      }
    }
  }

  double pd[9];
  double* NEP_RESTRICT t0_g = nt_c + g_base;
  const double* NEP_RESTRICT d0_g = d0 + g_base;

#if defined(__AVX512F__)
  if constexpr (DG == 3 || DG == 5 || DG == 7) {
    constexpr __mmask8 kMask = static_cast<__mmask8>((1u << DG) - 1u);
    const __m512d v_d0 = _mm512_maskz_loadu_pd(kMask, d0_g);
    const __m512d v_scale = _mm512_set1_pd(scale);
    __m512d v_t0 = _mm512_maskz_loadu_pd(kMask, t0_g);
    if (nc == 1) {
      const __m512d v_wp0 =
          _mm512_set1_pd(weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c]);
      double* NEP_RESTRICT nt_p0 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G + g_base;
      for (int a = 0; a < dj; ++a) {
        const __m512d v_pm = _mm512_mul_pd(v_scale, _mm512_maskz_loadu_pd(kMask, mom + a * DG));
        v_t0 = _mm512_fmadd_pd(_mm512_set1_pd(cv_sum[a]), v_pm, v_t0);
        pd[a] = _mm512_reduce_add_pd(_mm512_mul_pd(v_d0, v_pm));
        _mm512_mask_storeu_pd(nt_p0 + a * G, kMask, _mm512_mul_pd(v_wp0, v_pm));
      }
    } else if (nc == 2) {
      const __m512d v_wp0 =
          _mm512_set1_pd(weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c]);
      const __m512d v_wp1 =
          _mm512_set1_pd(weights[static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c]);
      double* NEP_RESTRICT nt_p0 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G + g_base;
      double* NEP_RESTRICT nt_p1 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[1]) * G + g_base;
      for (int a = 0; a < dj; ++a) {
        const __m512d v_pm = _mm512_mul_pd(v_scale, _mm512_maskz_loadu_pd(kMask, mom + a * DG));
        v_t0 = _mm512_fmadd_pd(_mm512_set1_pd(cv_sum[a]), v_pm, v_t0);
        pd[a] = _mm512_reduce_add_pd(_mm512_mul_pd(v_d0, v_pm));
        _mm512_mask_storeu_pd(nt_p0 + a * G, kMask, _mm512_mul_pd(v_wp0, v_pm));
        _mm512_mask_storeu_pd(nt_p1 + a * G, kMask, _mm512_mul_pd(v_wp1, v_pm));
      }
    } else {
      for (int a = 0; a < dj; ++a) {
        const __m512d v_pm = _mm512_mul_pd(v_scale, _mm512_maskz_loadu_pd(kMask, mom + a * DG));
        v_t0 = _mm512_fmadd_pd(_mm512_set1_pd(cv_sum[a]), v_pm, v_t0);
        pd[a] = _mm512_reduce_add_pd(_mm512_mul_pd(v_d0, v_pm));
        for (int k = 0; k < nc; ++k) {
          const __m512d v_wp =
              _mm512_set1_pd(weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c]);
          double* NEP_RESTRICT nt_pk =
              nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * G + g_base;
          _mm512_mask_storeu_pd(nt_pk + a * G, kMask, _mm512_mul_pd(v_wp, v_pm));
        }
      }
    }
    _mm512_mask_storeu_pd(t0_g, kMask, v_t0);
    for (int k = 0; k < group.center_count; ++k) {
      const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
      double* NEP_RESTRICT csa = center_spin_adj + group.center_prim_offset[k];
      for (int a = 0; a < dj; ++a) {
        csa[a] += wp * pd[a];
      }
    }
    return;
  } else if constexpr (DG == 9) {
    const __m512d v_d0 = _mm512_loadu_pd(d0_g);
    const double s_d0 = d0_g[8];
    const __m512d v_scale = _mm512_set1_pd(scale);
    __m512d v_t0 = _mm512_loadu_pd(t0_g);
    double s_t0 = t0_g[8];
    if (nc == 1) {
      const double wp0 = weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c];
      const __m512d v_wp0 = _mm512_set1_pd(wp0);
      double* NEP_RESTRICT nt_p0 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G + g_base;
      for (int a = 0; a < dj; ++a) {
        const double ca = cv_sum[a];
        const double* NEP_RESTRICT ma = mom + a * 9;
        const __m512d v_pm = _mm512_mul_pd(v_scale, _mm512_loadu_pd(ma));
        const double s_pm = scale * ma[8];
        v_t0 = _mm512_fmadd_pd(_mm512_set1_pd(ca), v_pm, v_t0);
        s_t0 += ca * s_pm;
        pd[a] = _mm512_reduce_add_pd(_mm512_mul_pd(v_d0, v_pm)) + s_d0 * s_pm;
        double* NEP_RESTRICT row0 = nt_p0 + a * G;
        _mm512_storeu_pd(row0, _mm512_mul_pd(v_wp0, v_pm));
        row0[8] = wp0 * s_pm;
      }
    } else if (nc == 2) {
      const double wp0 = weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c];
      const double wp1 = weights[static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c];
      const __m512d v_wp0 = _mm512_set1_pd(wp0);
      const __m512d v_wp1 = _mm512_set1_pd(wp1);
      double* NEP_RESTRICT nt_p0 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G + g_base;
      double* NEP_RESTRICT nt_p1 =
          nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[1]) * G + g_base;
      for (int a = 0; a < dj; ++a) {
        const double ca = cv_sum[a];
        const double* NEP_RESTRICT ma = mom + a * 9;
        const __m512d v_pm = _mm512_mul_pd(v_scale, _mm512_loadu_pd(ma));
        const double s_pm = scale * ma[8];
        v_t0 = _mm512_fmadd_pd(_mm512_set1_pd(ca), v_pm, v_t0);
        s_t0 += ca * s_pm;
        pd[a] = _mm512_reduce_add_pd(_mm512_mul_pd(v_d0, v_pm)) + s_d0 * s_pm;
        double* NEP_RESTRICT row0 = nt_p0 + a * G;
        double* NEP_RESTRICT row1 = nt_p1 + a * G;
        _mm512_storeu_pd(row0, _mm512_mul_pd(v_wp0, v_pm));
        row0[8] = wp0 * s_pm;
        _mm512_storeu_pd(row1, _mm512_mul_pd(v_wp1, v_pm));
        row1[8] = wp1 * s_pm;
      }
    } else {
      for (int a = 0; a < dj; ++a) {
        const double ca = cv_sum[a];
        const double* NEP_RESTRICT ma = mom + a * 9;
        const __m512d v_pm = _mm512_mul_pd(v_scale, _mm512_loadu_pd(ma));
        const double s_pm = scale * ma[8];
        v_t0 = _mm512_fmadd_pd(_mm512_set1_pd(ca), v_pm, v_t0);
        s_t0 += ca * s_pm;
        pd[a] = _mm512_reduce_add_pd(_mm512_mul_pd(v_d0, v_pm)) + s_d0 * s_pm;
        for (int k = 0; k < nc; ++k) {
          const double wp = weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c];
          double* NEP_RESTRICT rowk =
              nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * G + g_base + a * G;
          _mm512_storeu_pd(rowk, _mm512_mul_pd(_mm512_set1_pd(wp), v_pm));
          rowk[8] = wp * s_pm;
        }
      }
    }
    _mm512_storeu_pd(t0_g, v_t0);
    t0_g[8] = s_t0;
    for (int k = 0; k < group.center_count; ++k) {
      const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
      double* NEP_RESTRICT csa = center_spin_adj + group.center_prim_offset[k];
      for (int a = 0; a < dj; ++a) {
        csa[a] += wp * pd[a];
      }
    }
    return;
  }
#endif

  double t0_acc[9];
  for (int m = 0; m < DG; ++m) {
    t0_acc[m] = t0_g[m];
  }
  if (nc == 1) {
    const double wp0 = weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c];
    double* NEP_RESTRICT nt_p0 =
        nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G + g_base;
    for (int a = 0; a < dj; ++a) {
      const double* NEP_RESTRICT ma = mom + a * DG;
      double* NEP_RESTRICT row0 = nt_p0 + a * G;
      const double ca = cv_sum[a];
      double pda = 0.0;
      for (int m = 0; m < DG; ++m) {
        const double pm = scale * ma[m];
        t0_acc[m] += ca * pm;
        pda += d0_g[m] * pm;
        row0[m] = wp0 * pm;
      }
      pd[a] = pda;
    }
  } else if (nc == 2) {
    const double wp0 = weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c];
    const double wp1 = weights[static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c];
    double* NEP_RESTRICT nt_p0 =
        nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * G + g_base;
    double* NEP_RESTRICT nt_p1 =
        nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[1]) * G + g_base;
    for (int a = 0; a < dj; ++a) {
      const double* NEP_RESTRICT ma = mom + a * DG;
      double* NEP_RESTRICT row0 = nt_p0 + a * G;
      double* NEP_RESTRICT row1 = nt_p1 + a * G;
      const double ca = cv_sum[a];
      double pda = 0.0;
      for (int m = 0; m < DG; ++m) {
        const double pm = scale * ma[m];
        t0_acc[m] += ca * pm;
        pda += d0_g[m] * pm;
        row0[m] = wp0 * pm;
        row1[m] = wp1 * pm;
      }
      pd[a] = pda;
    }
  } else {
    for (int a = 0; a < dj; ++a) {
      const double* NEP_RESTRICT ma = mom + a * DG;
      const double ca = cv_sum[a];
      double pda = 0.0;
      for (int m = 0; m < DG; ++m) {
        const double pm = scale * ma[m];
        t0_acc[m] += ca * pm;
        pda += d0_g[m] * pm;
      }
      pd[a] = pda;
      for (int k = 0; k < nc; ++k) {
        const double wp = weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c];
        double* NEP_RESTRICT rowk =
            nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * G + g_base + a * G;
        for (int m = 0; m < DG; ++m) {
          rowk[m] = wp * (scale * ma[m]);
        }
      }
    }
  }
  for (int m = 0; m < DG; ++m) {
    t0_g[m] = t0_acc[m];
  }
  for (int k = 0; k < group.center_count; ++k) {
    const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
    double* NEP_RESTRICT csa = center_spin_adj + group.center_prim_offset[k];
    for (int a = 0; a < dj; ++a) {
      csa[a] += wp * pd[a];
    }
  }
}

template <int CMAX_STATIC>
inline void soc_forward_impl(
    const Layout& layout,
    const int cmax_runtime,
    const double* NEP_RESTRICT center_val,
    const double* NEP_RESTRICT weights,
    const double* NEP_RESTRICT center_weights,
    const double* NEP_RESTRICT nt_packed,  // [S, G, cmax] unit-stride in (a, c)
    double* NEP_RESTRICT moments,
    double* NEP_RESTRICT q) {
  const int cmax = CMAX_STATIC > 0 ? CMAX_STATIC : cmax_runtime;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int gc = G * cmax;
  const auto* cg_entries = layout.soc_cg_entries.data();

  // Block-outer SOC forward: computes M[b, a, c] (b in 0..2j, a in 0..2g, c in 0..cmax-1)
  // once per block, then contracts all sparse CG entries into moments[sec_offset + m, c].
  for (const auto& blk : layout.soc_blocks) {
    const int dg = 2 * blk.g + 1;
    const int dj = 2 * blk.j + 1;
    const int g_base_c = (blk.g * blk.g) * cmax;
    const int dgc = dg * cmax;

    double cv_sum[9 * 9];  // [b * cmax + c]
    {
      const double* NEP_RESTRICT w0 =
          weights + static_cast<std::size_t>(blk.center_path[0]) * cmax;
      const double* NEP_RESTRICT cv0 = center_val + blk.center_prim_offset[0];
      for (int b = 0; b < dj; ++b) {
        const double cb = cv0[b];
        double* NEP_RESTRICT dst = cv_sum + b * cmax;
        for (int c = 0; c < cmax; ++c) {
          dst[c] = w0[c] * cb;
        }
      }
      for (int k = 1; k < blk.center_count; ++k) {
        const double* NEP_RESTRICT wk =
            weights + static_cast<std::size_t>(blk.center_path[k]) * cmax;
        const double* NEP_RESTRICT cv = center_val + blk.center_prim_offset[k];
        for (int b = 0; b < dj; ++b) {
          const double cb = cv[b];
          double* NEP_RESTRICT dst = cv_sum + b * cmax;
          for (int c = 0; c < cmax; ++c) {
            dst[c] += wk[c] * cb;
          }
        }
      }
    }

    double M[81 * 9];  // [b * dgc + a * cmax + c], max dj=9, dg=9, cmax<=9
    const double* NEP_RESTRICT nt0_g = nt_packed + g_base_c;
    const int nc = blk.neighbor_count;
    if (nc == 1) {
      const double* NEP_RESTRICT wk0 =
          weights + static_cast<std::size_t>(blk.neighbor_path[0]) * cmax;
      const double* NEP_RESTRICT nt_k0 =
          nt_packed + static_cast<std::size_t>(blk.neighbor_prim_offset[0]) * gc + g_base_c;
      for (int b = 0; b < dj; ++b) {
        const double* NEP_RESTRICT cb = cv_sum + b * cmax;
        const double* NEP_RESTRICT nt_row0 = nt_k0 + static_cast<std::size_t>(b) * gc;
        double* NEP_RESTRICT m_row = M + b * dgc;
        for (int a = 0; a < dg; ++a) {
          const int ac = a * cmax;
          for (int c = 0; c < cmax; ++c) {
            m_row[ac + c] = cb[c] * nt0_g[ac + c] + wk0[c] * nt_row0[ac + c];
          }
        }
      }
    } else if (nc == 2) {
      const double* NEP_RESTRICT wk0 =
          weights + static_cast<std::size_t>(blk.neighbor_path[0]) * cmax;
      const double* NEP_RESTRICT wk1 =
          weights + static_cast<std::size_t>(blk.neighbor_path[1]) * cmax;
      const double* NEP_RESTRICT nt_k0 =
          nt_packed + static_cast<std::size_t>(blk.neighbor_prim_offset[0]) * gc + g_base_c;
      const double* NEP_RESTRICT nt_k1 =
          nt_packed + static_cast<std::size_t>(blk.neighbor_prim_offset[1]) * gc + g_base_c;
      for (int b = 0; b < dj; ++b) {
        const double* NEP_RESTRICT cb = cv_sum + b * cmax;
        const double* NEP_RESTRICT nt_row0 = nt_k0 + static_cast<std::size_t>(b) * gc;
        const double* NEP_RESTRICT nt_row1 = nt_k1 + static_cast<std::size_t>(b) * gc;
        double* NEP_RESTRICT m_row = M + b * dgc;
        for (int a = 0; a < dg; ++a) {
          const int ac = a * cmax;
          for (int c = 0; c < cmax; ++c) {
            m_row[ac + c] = cb[c] * nt0_g[ac + c]
                          + wk0[c] * nt_row0[ac + c]
                          + wk1[c] * nt_row1[ac + c];
          }
        }
      }
    } else {
      for (int b = 0; b < dj; ++b) {
        const double* NEP_RESTRICT cb = cv_sum + b * cmax;
        double* NEP_RESTRICT m_row = M + b * dgc;
        for (int a = 0; a < dg; ++a) {
          const int ac = a * cmax;
          for (int c = 0; c < cmax; ++c) {
            m_row[ac + c] = cb[c] * nt0_g[ac + c];
          }
        }
      }
      for (int k = 0; k < nc; ++k) {
        const double* NEP_RESTRICT wk =
            weights + static_cast<std::size_t>(blk.neighbor_path[k]) * cmax;
        const double* NEP_RESTRICT nt_k =
            nt_packed + static_cast<std::size_t>(blk.neighbor_prim_offset[k]) * gc + g_base_c;
        for (int b = 0; b < dj; ++b) {
          const double* NEP_RESTRICT nt_row = nt_k + static_cast<std::size_t>(b) * gc;
          double* NEP_RESTRICT m_row = M + b * dgc;
          for (int a = 0; a < dg; ++a) {
            const int ac = a * cmax;
            for (int c = 0; c < cmax; ++c) {
              m_row[ac + c] += wk[c] * nt_row[ac + c];
            }
          }
        }
      }
    }

    double* NEP_RESTRICT mom_sec =
        moments + static_cast<std::size_t>(blk.sec_offset) * cmax;
    for (int idx = blk.cg_begin; idx < blk.cg_end; ) {
      const int m = static_cast<int>(cg_entries[idx].m);
      double acc[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
      {
        const double val0 = cg_entries[idx].value;
        const double* NEP_RESTRICT src0 = M + static_cast<int>(cg_entries[idx].ba) * cmax;
        for (int c = 0; c < cmax; ++c) {
          acc[c] = val0 * src0[c];
        }
        ++idx;
      }
      while (idx < blk.cg_end && static_cast<int>(cg_entries[idx].m) == m) {
        const double val = cg_entries[idx].value;
        const double* NEP_RESTRICT src = M + static_cast<int>(cg_entries[idx].ba) * cmax;
        for (int c = 0; c < cmax; ++c) {
          acc[c] += val * src[c];
        }
        ++idx;
      }
      double* NEP_RESTRICT dst = mom_sec + m * cmax;
      for (int c = 0; c < cmax; ++c) {
        dst[c] += acc[c];
      }
    }
  }

  for (const auto& term : layout.centers) {
    const double cv = center_val[term.primitive];
    const double* NEP_RESTRICT cw =
        center_weights + static_cast<std::size_t>(term.weight) * cmax;
    double* NEP_RESTRICT dst = moments + static_cast<std::size_t>(term.output) * cmax;
    for (int c = 0; c < cmax; ++c) {
      dst[c] += cw[c] * cv;
    }
  }

  for (const auto& sector : layout.sectors) {
    const double inv_size = 1.0 / static_cast<double>(sector.size);
    const double* NEP_RESTRICT h =
        moments + static_cast<std::size_t>(sector.offset) * cmax;
    double norm[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
    for (int c = 0; c < cmax; ++c) {
      norm[c] = 0.0;
    }
    for (int m = 0; m < sector.size; ++m) {
      const double* NEP_RESTRICT hm = h + m * cmax;
      for (int c = 0; c < cmax; ++c) {
        norm[c] += hm[c] * hm[c];
      }
    }
    for (int c = 0; c < cmax; ++c) {
      q[sector.norm_column + c] = norm[c] * inv_size;
    }
    if (sector.scalar_column >= 0) {
      for (int c = 0; c < cmax; ++c) {
        q[sector.scalar_column + c] = h[c];
      }
    }
  }
}

template <int CMAX_STATIC>
inline void soc_gradients_impl(
    const Layout& layout,
    const int cmax_runtime,
    const int E,
    const double* NEP_RESTRICT center_val,
    const double* NEP_RESTRICT weights,
    const double* NEP_RESTRICT center_weights,
    const double* NEP_RESTRICT fp,
    const double* NEP_RESTRICT moments,
    const double* NEP_RESTRICT d0_packed,  // [G, cmax]
    double* NEP_RESTRICT pull,
    double* NEP_RESTRICT nt_packed,        // [S, G, cmax]
    double* NEP_RESTRICT center_spin_adj) {
  const int cmax = CMAX_STATIC > 0 ? CMAX_STATIC : cmax_runtime;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int gc = G * cmax;
  const auto* cg_by_ba = layout.soc_cg_entries_by_ba.data();

  for (const auto& sector : layout.sectors) {
    const double two_inv = 2.0 / static_cast<double>(sector.size);
    double scale[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
    for (int c = 0; c < cmax; ++c) {
      scale[c] = fp[sector.norm_column + c] * two_inv;
    }
    const double* NEP_RESTRICT mom =
        moments + static_cast<std::size_t>(sector.offset) * cmax;
    double* NEP_RESTRICT dst =
        pull + static_cast<std::size_t>(sector.offset) * cmax;
    for (int m = 0; m < sector.size; ++m) {
      const double* NEP_RESTRICT mm = mom + m * cmax;
      double* NEP_RESTRICT dm = dst + m * cmax;
      for (int c = 0; c < cmax; ++c) {
        dm[c] = scale[c] * mm[c];
      }
    }
    if (sector.scalar_column >= 0) {
      for (int c = 0; c < cmax; ++c) {
        dst[c] += fp[sector.scalar_column + c];
      }
    }
  }

  for (const auto& term : layout.centers) {
    const double* NEP_RESTRICT cw =
        center_weights + static_cast<std::size_t>(term.weight) * cmax;
    const double* NEP_RESTRICT p_out =
        pull + static_cast<std::size_t>(term.output) * cmax;
    double sum = 0.0;
    for (int c = 0; c < cmax; ++c) {
      sum += p_out[c] * cw[c];
    }
    center_spin_adj[term.primitive] += sum;
  }

  if (E == 0) {
    return;
  }

  // Block-outer SOC backward: builds M_adj[b, a, c] using entries sorted by ba,
  // then scatters into nt_packed[0], md[b, c], and nt_packed[neighbor_prim].
  for (const auto& blk : layout.soc_blocks) {
    const int dg = 2 * blk.g + 1;
    const int dj = 2 * blk.j + 1;
    const int g_base_c = (blk.g * blk.g) * cmax;
    const int dgc = dg * cmax;
    const int block_elems = dg * dj * cmax;
    const double* NEP_RESTRICT pull_sec =
        pull + static_cast<std::size_t>(blk.sec_offset) * cmax;

    double M_adj[81 * 9];
    std::memset(M_adj, 0, static_cast<std::size_t>(block_elems) * sizeof(double));
    for (int idx = blk.cg_begin; idx < blk.cg_end; ) {
      const int ba = static_cast<int>(cg_by_ba[idx].ba);
      double acc[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
      {
        const double val0 = cg_by_ba[idx].value;
        const double* NEP_RESTRICT src0 =
            pull_sec + static_cast<int>(cg_by_ba[idx].m) * cmax;
        for (int c = 0; c < cmax; ++c) {
          acc[c] = val0 * src0[c];
        }
        ++idx;
      }
      while (idx < blk.cg_end && static_cast<int>(cg_by_ba[idx].ba) == ba) {
        const double val = cg_by_ba[idx].value;
        const double* NEP_RESTRICT src =
            pull_sec + static_cast<int>(cg_by_ba[idx].m) * cmax;
        for (int c = 0; c < cmax; ++c) {
          acc[c] += val * src[c];
        }
        ++idx;
      }
      double* NEP_RESTRICT dst = M_adj + ba * cmax;
      for (int c = 0; c < cmax; ++c) {
        dst[c] = acc[c];
      }
    }

    double cv_sum[9 * 9];  // [b * cmax + c]
    {
      const double* NEP_RESTRICT w0 =
          weights + static_cast<std::size_t>(blk.center_path[0]) * cmax;
      const double* NEP_RESTRICT cv0 = center_val + blk.center_prim_offset[0];
      for (int b = 0; b < dj; ++b) {
        const double cb = cv0[b];
        double* NEP_RESTRICT dst = cv_sum + b * cmax;
        for (int c = 0; c < cmax; ++c) {
          dst[c] = w0[c] * cb;
        }
      }
      for (int k = 1; k < blk.center_count; ++k) {
        const double* NEP_RESTRICT wk =
            weights + static_cast<std::size_t>(blk.center_path[k]) * cmax;
        const double* NEP_RESTRICT cv = center_val + blk.center_prim_offset[k];
        for (int b = 0; b < dj; ++b) {
          const double cb = cv[b];
          double* NEP_RESTRICT dst = cv_sum + b * cmax;
          for (int c = 0; c < cmax; ++c) {
            dst[c] += wk[c] * cb;
          }
        }
      }
    }

    double md[9 * 9];  // [b * cmax + c]
    double* NEP_RESTRICT t0_g = nt_packed + g_base_c;
    const double* NEP_RESTRICT d0_g = d0_packed + g_base_c;
    const int nc = blk.neighbor_count;
    if (nc == 1) {
      const double* NEP_RESTRICT wk0 =
          weights + static_cast<std::size_t>(blk.neighbor_path[0]) * cmax;
      double* NEP_RESTRICT nt_k0 =
          nt_packed + static_cast<std::size_t>(blk.neighbor_prim_offset[0]) * gc + g_base_c;
      for (int b = 0; b < dj; ++b) {
        const double* NEP_RESTRICT cb = cv_sum + b * cmax;
        const double* NEP_RESTRICT m_row = M_adj + b * dgc;
        double* NEP_RESTRICT nt_row0 = nt_k0 + static_cast<std::size_t>(b) * gc;
        double acc[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
        for (int c = 0; c < cmax; ++c) {
          acc[c] = 0.0;
        }
        for (int a = 0; a < dg; ++a) {
          const int ac = a * cmax;
          for (int c = 0; c < cmax; ++c) {
            const double mv = m_row[ac + c];
            t0_g[ac + c] += cb[c] * mv;
            acc[c] += d0_g[ac + c] * mv;
            nt_row0[ac + c] += wk0[c] * mv;
          }
        }
        double* NEP_RESTRICT mdb = md + b * cmax;
        for (int c = 0; c < cmax; ++c) {
          mdb[c] = acc[c];
        }
      }
    } else if (nc == 2) {
      const double* NEP_RESTRICT wk0 =
          weights + static_cast<std::size_t>(blk.neighbor_path[0]) * cmax;
      const double* NEP_RESTRICT wk1 =
          weights + static_cast<std::size_t>(blk.neighbor_path[1]) * cmax;
      double* NEP_RESTRICT nt_k0 =
          nt_packed + static_cast<std::size_t>(blk.neighbor_prim_offset[0]) * gc + g_base_c;
      double* NEP_RESTRICT nt_k1 =
          nt_packed + static_cast<std::size_t>(blk.neighbor_prim_offset[1]) * gc + g_base_c;
      for (int b = 0; b < dj; ++b) {
        const double* NEP_RESTRICT cb = cv_sum + b * cmax;
        const double* NEP_RESTRICT m_row = M_adj + b * dgc;
        double* NEP_RESTRICT nt_row0 = nt_k0 + static_cast<std::size_t>(b) * gc;
        double* NEP_RESTRICT nt_row1 = nt_k1 + static_cast<std::size_t>(b) * gc;
        double acc[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
        for (int c = 0; c < cmax; ++c) {
          acc[c] = 0.0;
        }
        for (int a = 0; a < dg; ++a) {
          const int ac = a * cmax;
          for (int c = 0; c < cmax; ++c) {
            const double mv = m_row[ac + c];
            t0_g[ac + c] += cb[c] * mv;
            acc[c] += d0_g[ac + c] * mv;
            nt_row0[ac + c] += wk0[c] * mv;
            nt_row1[ac + c] += wk1[c] * mv;
          }
        }
        double* NEP_RESTRICT mdb = md + b * cmax;
        for (int c = 0; c < cmax; ++c) {
          mdb[c] = acc[c];
        }
      }
    } else {
      for (int b = 0; b < dj; ++b) {
        const double* NEP_RESTRICT cb = cv_sum + b * cmax;
        const double* NEP_RESTRICT m_row = M_adj + b * dgc;
        double acc[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
        for (int c = 0; c < cmax; ++c) {
          acc[c] = 0.0;
        }
        for (int a = 0; a < dg; ++a) {
          const int ac = a * cmax;
          for (int c = 0; c < cmax; ++c) {
            const double mv = m_row[ac + c];
            t0_g[ac + c] += cb[c] * mv;
            acc[c] += d0_g[ac + c] * mv;
          }
        }
        double* NEP_RESTRICT mdb = md + b * cmax;
        for (int c = 0; c < cmax; ++c) {
          mdb[c] = acc[c];
        }
      }
      for (int k = 0; k < nc; ++k) {
        const double* NEP_RESTRICT wk =
            weights + static_cast<std::size_t>(blk.neighbor_path[k]) * cmax;
        double* NEP_RESTRICT nt_k =
            nt_packed + static_cast<std::size_t>(blk.neighbor_prim_offset[k]) * gc + g_base_c;
        for (int b = 0; b < dj; ++b) {
          double* NEP_RESTRICT nt_row = nt_k + static_cast<std::size_t>(b) * gc;
          const double* NEP_RESTRICT m_row = M_adj + b * dgc;
          for (int a = 0; a < dg; ++a) {
            const int ac = a * cmax;
            for (int c = 0; c < cmax; ++c) {
              nt_row[ac + c] += wk[c] * m_row[ac + c];
            }
          }
        }
      }
    }

    for (int k = 0; k < blk.center_count; ++k) {
      const double* NEP_RESTRICT wk =
          weights + static_cast<std::size_t>(blk.center_path[k]) * cmax;
      double* NEP_RESTRICT csa = center_spin_adj + blk.center_prim_offset[k];
      for (int b = 0; b < dj; ++b) {
        const double* NEP_RESTRICT mdb = md + b * cmax;
        double sum = 0.0;
        for (int c = 0; c < cmax; ++c) {
          sum += wk[c] * mdb[c];
        }
        csa[b] += sum;
      }
    }
  }
}

// 1-atom c-vectorized NoSOC forward on NT[S, G, cmax] for cmax >= 8 (e.g. c9l4s4-Bi):
// Keeps full single-atom L1/L2 locality while running 100% 8-wide AVX-512 across c
// with ZERO masks and ZERO horizontal reductions!
inline void nosoc_forward_c_inner(
    const Layout& layout,
    const double* NEP_RESTRICT center_val,
    const double* NEP_RESTRICT weights,
    const double* NEP_RESTRICT center_weights,
    const double* NEP_RESTRICT nt,       // [S, G, cmax]
    double* NEP_RESTRICT moments,        // [components, cmax]
    double* NEP_RESTRICT q) {
  const int cmax = layout.channels;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int gc = G * cmax;

  for (const auto& group : layout.nosoc_groups) {
    const int dg = 2 * group.g + 1;
    const int dj = 2 * group.j + 1;
    const int g_base_c = (group.g * group.g) * cmax;
    const int nc = group.neighbor_count;
    const double inv_size = 1.0 / static_cast<double>(group.size);
    double* NEP_RESTRICT mom = moments + static_cast<std::size_t>(group.sec_offset) * cmax;
    const double* NEP_RESTRICT nt0 = nt + g_base_c;

    int c0 = 0;
#if defined(__AVX512F__)
    for (; c0 + 7 < cmax; c0 += 8) {
      __m512d cv_sum[9];
      {
        const __m512d wp0 = _mm512_loadu_pd(
            weights + static_cast<std::size_t>(group.center_path[0]) * cmax + c0);
        const double* NEP_RESTRICT cv0 = center_val + group.center_prim_offset[0];
        for (int a = 0; a < dj; ++a) {
          cv_sum[a] = _mm512_mul_pd(wp0, _mm512_set1_pd(cv0[a]));
        }
        for (int k = 1; k < group.center_count; ++k) {
          const __m512d wp = _mm512_loadu_pd(
              weights + static_cast<std::size_t>(group.center_path[k]) * cmax + c0);
          const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
          for (int a = 0; a < dj; ++a) {
            cv_sum[a] = _mm512_fmadd_pd(wp, _mm512_set1_pd(cv[a]), cv_sum[a]);
          }
        }
      }
      __m512d v_norm = _mm512_setzero_pd();
      if (dg == 1) {
        const __m512d v_nt0 = _mm512_loadu_pd(nt0 + c0);
        __m512d acc[9];
        for (int a = 0; a < dj; ++a) {
          acc[a] = _mm512_mul_pd(cv_sum[a], v_nt0);
        }
        for (int k = 0; k < group.center_count; ++k) {
          const int w_idx = group.center_weight_idx[k];
          if (w_idx >= 0) {
            const __m512d cw = _mm512_loadu_pd(
                center_weights + static_cast<std::size_t>(w_idx) * cmax + c0);
            const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
            for (int a = 0; a < dj; ++a) {
              acc[a] = _mm512_fmadd_pd(cw, _mm512_set1_pd(cv[a]), acc[a]);
            }
          }
        }
        for (int k = 0; k < nc; ++k) {
          const __m512d wp = _mm512_loadu_pd(
              weights + static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c0);
          const double* NEP_RESTRICT nt_pk =
              nt + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * gc + c0;
          for (int a = 0; a < dj; ++a) {
            acc[a] = _mm512_fmadd_pd(wp, _mm512_loadu_pd(nt_pk + static_cast<std::size_t>(a) * gc), acc[a]);
          }
        }
        for (int a = 0; a < dj; ++a) {
          _mm512_storeu_pd(mom + a * cmax + c0, acc[a]);
          v_norm = _mm512_fmadd_pd(acc[a], acc[a], v_norm);
        }
        _mm512_storeu_pd(q + group.norm_column + c0, _mm512_mul_pd(v_norm, _mm512_set1_pd(inv_size)));
        if (group.scalar_column >= 0) {
          _mm512_storeu_pd(q + group.scalar_column + c0, acc[0]);
        }
        continue;
      }
      if (nc == 1) {
        const __m512d wp0 = _mm512_loadu_pd(
            weights + static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c0);
        const double* NEP_RESTRICT nt_p0 =
            nt + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * gc + g_base_c + c0;
        for (int a = 0; a < dj; ++a) {
          const __m512d ca = cv_sum[a];
          const double* NEP_RESTRICT row0 = nt_p0 + static_cast<std::size_t>(a) * gc;
          double* NEP_RESTRICT dst = mom + static_cast<std::size_t>(a * dg) * cmax + c0;
          for (int m = 0; m < dg; ++m) {
            const __m512d v = _mm512_fmadd_pd(
                wp0, _mm512_loadu_pd(row0 + m * cmax),
                _mm512_mul_pd(ca, _mm512_loadu_pd(nt0 + m * cmax + c0)));
            _mm512_storeu_pd(dst + m * cmax, v);
            v_norm = _mm512_fmadd_pd(v, v, v_norm);
          }
        }
      } else if (nc == 2) {
        const __m512d wp0 = _mm512_loadu_pd(
            weights + static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c0);
        const __m512d wp1 = _mm512_loadu_pd(
            weights + static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c0);
        const double* NEP_RESTRICT nt_p0 =
            nt + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * gc + g_base_c + c0;
        const double* NEP_RESTRICT nt_p1 =
            nt + static_cast<std::size_t>(group.neighbor_prim_offset[1]) * gc + g_base_c + c0;
        for (int a = 0; a < dj; ++a) {
          const __m512d ca = cv_sum[a];
          const double* NEP_RESTRICT row0 = nt_p0 + static_cast<std::size_t>(a) * gc;
          const double* NEP_RESTRICT row1 = nt_p1 + static_cast<std::size_t>(a) * gc;
          double* NEP_RESTRICT dst = mom + static_cast<std::size_t>(a * dg) * cmax + c0;
          for (int m = 0; m < dg; ++m) {
            __m512d v = _mm512_mul_pd(ca, _mm512_loadu_pd(nt0 + m * cmax + c0));
            v = _mm512_fmadd_pd(wp0, _mm512_loadu_pd(row0 + m * cmax), v);
            v = _mm512_fmadd_pd(wp1, _mm512_loadu_pd(row1 + m * cmax), v);
            _mm512_storeu_pd(dst + m * cmax, v);
            v_norm = _mm512_fmadd_pd(v, v, v_norm);
          }
        }
      } else {
        for (int a = 0; a < dj; ++a) {
          const __m512d ca = cv_sum[a];
          double* NEP_RESTRICT dst = mom + static_cast<std::size_t>(a * dg) * cmax + c0;
          for (int m = 0; m < dg; ++m) {
            __m512d v = _mm512_mul_pd(ca, _mm512_loadu_pd(nt0 + m * cmax + c0));
            for (int k = 0; k < nc; ++k) {
              const __m512d wp = _mm512_loadu_pd(
                  weights + static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c0);
              const double* NEP_RESTRICT rowk =
                  nt + static_cast<std::size_t>(group.neighbor_prim_offset[k] + a) * gc + g_base_c + c0;
              v = _mm512_fmadd_pd(wp, _mm512_loadu_pd(rowk + m * cmax), v);
            }
            _mm512_storeu_pd(dst + m * cmax, v);
            v_norm = _mm512_fmadd_pd(v, v, v_norm);
          }
        }
      }
      _mm512_storeu_pd(q + group.norm_column + c0, _mm512_mul_pd(v_norm, _mm512_set1_pd(inv_size)));
    }
#endif
    for (int c = c0; c < cmax; ++c) {
      double cv_sum[9];
      {
        const double wp0 = weights[static_cast<std::size_t>(group.center_path[0]) * cmax + c];
        const double* NEP_RESTRICT cv0 = center_val + group.center_prim_offset[0];
        for (int a = 0; a < dj; ++a) cv_sum[a] = wp0 * cv0[a];
        for (int k = 1; k < group.center_count; ++k) {
          const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
          const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
          for (int a = 0; a < dj; ++a) cv_sum[a] += wp * cv[a];
        }
      }
      double norm = 0.0;
      if (dg == 1) {
        const double s0 = nt0[c];
        double acc[9];
        for (int a = 0; a < dj; ++a) acc[a] = cv_sum[a] * s0;
        for (int k = 0; k < group.center_count; ++k) {
          const int w_idx = group.center_weight_idx[k];
          if (w_idx >= 0) {
            const double cw = center_weights[static_cast<std::size_t>(w_idx) * cmax + c];
            const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
            for (int a = 0; a < dj; ++a) acc[a] += cw * cv[a];
          }
        }
        for (int k = 0; k < nc; ++k) {
          const double wp = weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c];
          const double* NEP_RESTRICT nt_pk =
              nt + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * gc + c;
          for (int a = 0; a < dj; ++a) acc[a] += wp * nt_pk[static_cast<std::size_t>(a) * gc];
        }
        for (int a = 0; a < dj; ++a) {
          mom[a * cmax + c] = acc[a];
          norm += acc[a] * acc[a];
        }
        q[group.norm_column + c] = norm * inv_size;
        if (group.scalar_column >= 0) q[group.scalar_column + c] = acc[0];
        continue;
      }
      for (int a = 0; a < dj; ++a) {
        const double ca = cv_sum[a];
        for (int m = 0; m < dg; ++m) {
          double v = ca * nt0[m * cmax + c];
          for (int k = 0; k < nc; ++k) {
            const double wp = weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c];
            const double* NEP_RESTRICT rowk =
                nt + static_cast<std::size_t>(group.neighbor_prim_offset[k] + a) * gc + g_base_c + c;
            v += wp * rowk[m * cmax];
          }
          mom[(a * dg + m) * cmax + c] = v;
          norm += v * v;
        }
      }
      q[group.norm_column + c] = norm * inv_size;
    }
  }
}

// 1-atom c-vectorized NoSOC backward on NT[S, G, cmax] for cmax >= 8:
// Eliminates 89% of horizontal reductions while staying 1-atom L1/L2 resident!
inline void nosoc_gradients_c_inner(
    const Layout& layout,
    const int E,
    const double* NEP_RESTRICT center_val,
    const double* NEP_RESTRICT weights,
    const double* NEP_RESTRICT center_weights,
    const double* NEP_RESTRICT fp,
    const double* NEP_RESTRICT moments,  // [components, cmax]
    const double* NEP_RESTRICT d0,       // [G, cmax]
    double* NEP_RESTRICT nt,             // [S, G, cmax] (row s=0 pre-zeroed)
    double* NEP_RESTRICT center_spin_adj) {
  const int cmax = layout.channels;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int gc = G * cmax;

  for (const auto& group : layout.nosoc_groups) {
    if (E == 0 && group.g > 0) {
      continue;
    }
    const int dg = 2 * group.g + 1;
    const int dj = 2 * group.j + 1;
    const int g_base_c = (group.g * group.g) * cmax;
    const int nc = group.neighbor_count;
    const double two_inv = 2.0 / static_cast<double>(group.size);
    const double* NEP_RESTRICT mom = moments + static_cast<std::size_t>(group.sec_offset) * cmax;

    int c0 = 0;
#if defined(__AVX512F__)
    for (; c0 + 7 < cmax; c0 += 8) {
      const __m512d v_scale = _mm512_mul_pd(
          _mm512_loadu_pd(fp + group.norm_column + c0), _mm512_set1_pd(two_inv));
      if (dg == 1) {
        __m512d pull_s[9];
        for (int a = 0; a < dj; ++a) {
          pull_s[a] = _mm512_mul_pd(v_scale, _mm512_loadu_pd(mom + a * cmax + c0));
        }
        if (group.scalar_column >= 0) {
          pull_s[0] = _mm512_add_pd(pull_s[0], _mm512_loadu_pd(fp + group.scalar_column + c0));
        }
        for (int k = 0; k < group.center_count; ++k) {
          const int w_idx = group.center_weight_idx[k];
          if (w_idx >= 0) {
            const __m512d cw = _mm512_loadu_pd(
                center_weights + static_cast<std::size_t>(w_idx) * cmax + c0);
            double* NEP_RESTRICT csa = center_spin_adj + group.center_prim_offset[k];
            for (int a = 0; a < dj; ++a) {
              csa[a] += _mm512_reduce_add_pd(_mm512_mul_pd(cw, pull_s[a]));
            }
          }
        }
        if (E == 0) continue;
        __m512d cv_sum[9];
        {
          const __m512d wp0 = _mm512_loadu_pd(
              weights + static_cast<std::size_t>(group.center_path[0]) * cmax + c0);
          const double* NEP_RESTRICT cv0 = center_val + group.center_prim_offset[0];
          for (int a = 0; a < dj; ++a) cv_sum[a] = _mm512_mul_pd(wp0, _mm512_set1_pd(cv0[a]));
          for (int k = 1; k < group.center_count; ++k) {
            const __m512d wp = _mm512_loadu_pd(
                weights + static_cast<std::size_t>(group.center_path[k]) * cmax + c0);
            const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
            for (int a = 0; a < dj; ++a) {
              cv_sum[a] = _mm512_fmadd_pd(wp, _mm512_set1_pd(cv[a]), cv_sum[a]);
            }
          }
        }
        const __m512d v_d0 = _mm512_loadu_pd(d0 + c0);
        __m512d v_t0 = _mm512_loadu_pd(nt + c0);
        __m512d v_pd[9];
        for (int a = 0; a < dj; ++a) {
          v_t0 = _mm512_fmadd_pd(cv_sum[a], pull_s[a], v_t0);
          v_pd[a] = _mm512_mul_pd(v_d0, pull_s[a]);
        }
        _mm512_storeu_pd(nt + c0, v_t0);
        for (int k = 0; k < nc; ++k) {
          const __m512d wp = _mm512_loadu_pd(
              weights + static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c0);
          double* NEP_RESTRICT nt_pk =
              nt + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * gc + c0;
          for (int a = 0; a < dj; ++a) {
            _mm512_storeu_pd(nt_pk + static_cast<std::size_t>(a) * gc, _mm512_mul_pd(wp, pull_s[a]));
          }
        }
        for (int k = 0; k < group.center_count; ++k) {
          const __m512d wp = _mm512_loadu_pd(
              weights + static_cast<std::size_t>(group.center_path[k]) * cmax + c0);
          double* NEP_RESTRICT csa = center_spin_adj + group.center_prim_offset[k];
          for (int a = 0; a < dj; ++a) {
            csa[a] += _mm512_reduce_add_pd(_mm512_mul_pd(wp, v_pd[a]));
          }
        }
        continue;
      }

      __m512d cv_sum[9];
      {
        const __m512d wp0 = _mm512_loadu_pd(
            weights + static_cast<std::size_t>(group.center_path[0]) * cmax + c0);
        const double* NEP_RESTRICT cv0 = center_val + group.center_prim_offset[0];
        for (int a = 0; a < dj; ++a) cv_sum[a] = _mm512_mul_pd(wp0, _mm512_set1_pd(cv0[a]));
        for (int k = 1; k < group.center_count; ++k) {
          const __m512d wp = _mm512_loadu_pd(
              weights + static_cast<std::size_t>(group.center_path[k]) * cmax + c0);
          const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
          for (int a = 0; a < dj; ++a) {
            cv_sum[a] = _mm512_fmadd_pd(wp, _mm512_set1_pd(cv[a]), cv_sum[a]);
          }
        }
      }

      double* NEP_RESTRICT t0_g = nt + g_base_c + c0;
      const double* NEP_RESTRICT d0_g = d0 + g_base_c + c0;
      __m512d t0_acc[9];
      __m512d d0_reg[9];
      for (int m = 0; m < dg; ++m) {
        t0_acc[m] = _mm512_loadu_pd(t0_g + m * cmax);
        d0_reg[m] = _mm512_loadu_pd(d0_g + m * cmax);
      }
      __m512d v_pd[9];
      if (nc == 1) {
        const __m512d wp0 = _mm512_loadu_pd(
            weights + static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c0);
        double* NEP_RESTRICT nt_p0 =
            nt + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * gc + g_base_c + c0;
        for (int a = 0; a < dj; ++a) {
          const __m512d ca = cv_sum[a];
          const double* NEP_RESTRICT ma = mom + static_cast<std::size_t>(a * dg) * cmax + c0;
          double* NEP_RESTRICT row0 = nt_p0 + static_cast<std::size_t>(a) * gc;
          __m512d pda = _mm512_setzero_pd();
          for (int m = 0; m < dg; ++m) {
            const __m512d pm = _mm512_mul_pd(v_scale, _mm512_loadu_pd(ma + m * cmax));
            t0_acc[m] = _mm512_fmadd_pd(ca, pm, t0_acc[m]);
            pda = _mm512_fmadd_pd(d0_reg[m], pm, pda);
            _mm512_storeu_pd(row0 + m * cmax, _mm512_mul_pd(wp0, pm));
          }
          v_pd[a] = pda;
        }
      } else if (nc == 2) {
        const __m512d wp0 = _mm512_loadu_pd(
            weights + static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c0);
        const __m512d wp1 = _mm512_loadu_pd(
            weights + static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c0);
        double* NEP_RESTRICT nt_p0 =
            nt + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * gc + g_base_c + c0;
        double* NEP_RESTRICT nt_p1 =
            nt + static_cast<std::size_t>(group.neighbor_prim_offset[1]) * gc + g_base_c + c0;
        for (int a = 0; a < dj; ++a) {
          const __m512d ca = cv_sum[a];
          const double* NEP_RESTRICT ma = mom + static_cast<std::size_t>(a * dg) * cmax + c0;
          double* NEP_RESTRICT row0 = nt_p0 + static_cast<std::size_t>(a) * gc;
          double* NEP_RESTRICT row1 = nt_p1 + static_cast<std::size_t>(a) * gc;
          __m512d pda = _mm512_setzero_pd();
          for (int m = 0; m < dg; ++m) {
            const __m512d pm = _mm512_mul_pd(v_scale, _mm512_loadu_pd(ma + m * cmax));
            t0_acc[m] = _mm512_fmadd_pd(ca, pm, t0_acc[m]);
            pda = _mm512_fmadd_pd(d0_reg[m], pm, pda);
            _mm512_storeu_pd(row0 + m * cmax, _mm512_mul_pd(wp0, pm));
            _mm512_storeu_pd(row1 + m * cmax, _mm512_mul_pd(wp1, pm));
          }
          v_pd[a] = pda;
        }
      } else {
        for (int a = 0; a < dj; ++a) {
          const __m512d ca = cv_sum[a];
          const double* NEP_RESTRICT ma = mom + static_cast<std::size_t>(a * dg) * cmax + c0;
          __m512d pda = _mm512_setzero_pd();
          for (int m = 0; m < dg; ++m) {
            const __m512d pm = _mm512_mul_pd(v_scale, _mm512_loadu_pd(ma + m * cmax));
            t0_acc[m] = _mm512_fmadd_pd(ca, pm, t0_acc[m]);
            pda = _mm512_fmadd_pd(d0_reg[m], pm, pda);
            for (int k = 0; k < nc; ++k) {
              const __m512d wp = _mm512_loadu_pd(
                  weights + static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c0);
              double* NEP_RESTRICT rowk =
                  nt + static_cast<std::size_t>(group.neighbor_prim_offset[k] + a) * gc + g_base_c + c0;
              _mm512_storeu_pd(rowk + m * cmax, _mm512_mul_pd(wp, pm));
            }
          }
          v_pd[a] = pda;
        }
      }
      for (int m = 0; m < dg; ++m) {
        _mm512_storeu_pd(t0_g + m * cmax, t0_acc[m]);
      }
      for (int k = 0; k < group.center_count; ++k) {
        const __m512d wp = _mm512_loadu_pd(
            weights + static_cast<std::size_t>(group.center_path[k]) * cmax + c0);
        double* NEP_RESTRICT csa = center_spin_adj + group.center_prim_offset[k];
        for (int a = 0; a < dj; ++a) {
          csa[a] += _mm512_reduce_add_pd(_mm512_mul_pd(wp, v_pd[a]));
        }
      }
    }
#endif
    for (int c = c0; c < cmax; ++c) {
      const double scale = fp[group.norm_column + c] * two_inv;
      if (dg == 1) {
        double pull_s[9];
        for (int a = 0; a < dj; ++a) pull_s[a] = scale * mom[a * cmax + c];
        if (group.scalar_column >= 0) pull_s[0] += fp[group.scalar_column + c];
        for (int k = 0; k < group.center_count; ++k) {
          const int w_idx = group.center_weight_idx[k];
          if (w_idx >= 0) {
            const double cw = center_weights[static_cast<std::size_t>(w_idx) * cmax + c];
            double* NEP_RESTRICT csa = center_spin_adj + group.center_prim_offset[k];
            for (int a = 0; a < dj; ++a) csa[a] += cw * pull_s[a];
          }
        }
        if (E == 0) continue;
        double cv_sum[9];
        {
          const double wp0 = weights[static_cast<std::size_t>(group.center_path[0]) * cmax + c];
          const double* NEP_RESTRICT cv0 = center_val + group.center_prim_offset[0];
          for (int a = 0; a < dj; ++a) cv_sum[a] = wp0 * cv0[a];
          for (int k = 1; k < group.center_count; ++k) {
            const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
            const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
            for (int a = 0; a < dj; ++a) cv_sum[a] += wp * cv[a];
          }
        }
        const double d0_0 = d0[c];
        double t0_acc = nt[c];
        double pd[9];
        for (int a = 0; a < dj; ++a) {
          t0_acc += cv_sum[a] * pull_s[a];
          pd[a] = d0_0 * pull_s[a];
        }
        nt[c] = t0_acc;
        for (int k = 0; k < nc; ++k) {
          const double wp = weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c];
          double* NEP_RESTRICT nt_pk =
              nt + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * gc + c;
          for (int a = 0; a < dj; ++a) nt_pk[static_cast<std::size_t>(a) * gc] = wp * pull_s[a];
        }
        for (int k = 0; k < group.center_count; ++k) {
          const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
          double* NEP_RESTRICT csa = center_spin_adj + group.center_prim_offset[k];
          for (int a = 0; a < dj; ++a) csa[a] += wp * pd[a];
        }
        continue;
      }
      double cv_sum[9];
      {
        const double wp0 = weights[static_cast<std::size_t>(group.center_path[0]) * cmax + c];
        const double* NEP_RESTRICT cv0 = center_val + group.center_prim_offset[0];
        for (int a = 0; a < dj; ++a) cv_sum[a] = wp0 * cv0[a];
        for (int k = 1; k < group.center_count; ++k) {
          const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
          const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
          for (int a = 0; a < dj; ++a) cv_sum[a] += wp * cv[a];
        }
      }
      double* NEP_RESTRICT t0_g = nt + g_base_c + c;
      const double* NEP_RESTRICT d0_g = d0 + g_base_c + c;
      double pd[9];
      for (int a = 0; a < dj; ++a) {
        const double ca = cv_sum[a];
        double pda = 0.0;
        for (int m = 0; m < dg; ++m) {
          const double pm = scale * mom[(a * dg + m) * cmax + c];
          t0_g[m * cmax] += ca * pm;
          pda += d0_g[m * cmax] * pm;
          for (int k = 0; k < nc; ++k) {
            const double wp = weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c];
            double* NEP_RESTRICT rowk =
                nt + static_cast<std::size_t>(group.neighbor_prim_offset[k] + a) * gc + g_base_c + c;
            rowk[m * cmax] = wp * pm;
          }
        }
        pd[a] = pda;
      }
      for (int k = 0; k < group.center_count; ++k) {
        const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
        double* NEP_RESTRICT csa = center_spin_adj + group.center_prim_offset[k];
        for (int a = 0; a < dj; ++a) csa[a] += wp * pd[a];
      }
    }
  }
}

// Parameters here start at the path weights; radial mixing has already been
// contracted with the structural angular coefficients by the caller.
inline void forward(const Layout& layout, int atom, const PrimitiveTable& primitives,
                    const double* weights, const std::vector<Edge>& edges,
                    CenterScratch& scratch, double* q,
                    const bool prepare_for_gradients = true) {
  const int cmax = layout.channels;
  const int S = layout.spin_components;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int CG = cmax * G;
  const int E = static_cast<int>(edges.size());

  const std::size_t moments_size = static_cast<std::size_t>(cmax) * layout.components;
  if (scratch.moments.size() < moments_size) {
    scratch.moments.resize(moments_size);
  }
  const std::size_t nt_size = static_cast<std::size_t>(S) * CG;
  if (scratch.neighbor_tensor.size() < nt_size) {
    scratch.neighbor_tensor.resize(nt_size);
  }

  if (E == 0) {
    zero_doubles(scratch.neighbor_tensor, nt_size);
    zero_doubles(scratch.density_a0, static_cast<std::size_t>(CG));
    scratch.cached_atom = atom;
    scratch.cached_edge_count = 0;
    scratch.cached_lmax = layout.lmax;
    scratch.cached_has_grad = prepare_for_gradients;
  } else {
    populate_edge_matrices(layout, primitives, edges, scratch, prepare_for_gradients);
    small_gemm_tn(
        S, CG, E,
        scratch.edge_phi.data(),
        scratch.edge_wy.data(),
        scratch.neighbor_tensor.data());
    if (scratch.density_a0.size() < static_cast<std::size_t>(CG)) {
      scratch.density_a0.resize(static_cast<std::size_t>(CG));
    }
    // Row s=0 of NT[S, CG] is already density_a0 ([c, g] for NoSOC, [g, c] for SOC).
    std::copy_n(scratch.neighbor_tensor.data(), CG, scratch.density_a0.data());
    scratch.cached_atom = atom;
    scratch.cached_edge_count = edges.size();
    scratch.cached_lmax = layout.lmax;
    scratch.cached_has_grad = prepare_for_gradients;
  }

  const double* NEP_RESTRICT center_val =
      primitives.val.data() + static_cast<std::size_t>(atom) * S;

  int column = 0;
  for (std::size_t p = 1; p < layout.primitives.size(); ++p) {
    if (layout.primitives[p].l == 0) {
      q[column++] = center_val[layout.primitives[p].offset];
    }
  }

  const double* center_weights = weights + static_cast<std::size_t>(layout.path_count) * cmax;
  if (!layout.soc) {
    if (use_c_inner_layout(layout)) {
      nosoc_forward_c_inner(
          layout, center_val, weights, center_weights,
          scratch.neighbor_tensor.data(), scratch.moments.data(), q);
      return;
    }
    // Channel-outer NoSOC coupling directly on NT[S, cmax, G]:
    // for a fixed channel c, NT[s, c, g] is contiguous in g = 0..G-1 with row stride CG.
    for (int c = 0; c < cmax; ++c) {
      double* NEP_RESTRICT mom_c =
          scratch.moments.data() + static_cast<std::size_t>(c) * layout.components;
      const double* NEP_RESTRICT nt_c =
          scratch.neighbor_tensor.data() + static_cast<std::size_t>(c) * G;
      for (const auto& group : layout.nosoc_groups) {
        double* NEP_RESTRICT mom = mom_c + group.sec_offset;
        switch (group.g) {
          case 0:
            nosoc_forward_group<1>(
                group, c, cmax, CG, center_val, weights, center_weights, nt_c, mom, q);
            break;
          case 1:
            nosoc_forward_group<3>(
                group, c, cmax, CG, center_val, weights, center_weights, nt_c, mom, q);
            break;
          case 2:
            nosoc_forward_group<5>(
                group, c, cmax, CG, center_val, weights, center_weights, nt_c, mom, q);
            break;
          case 3:
            nosoc_forward_group<7>(
                group, c, cmax, CG, center_val, weights, center_weights, nt_c, mom, q);
            break;
          case 4:
            nosoc_forward_group<9>(
                group, c, cmax, CG, center_val, weights, center_weights, nt_c, mom, q);
            break;
          default: {
            const int dg = 2 * group.g + 1;
            const int dj = 2 * group.j + 1;
            const int g_base = group.g * group.g;
            double cv_sum[9];
            const double wp0 = weights[static_cast<std::size_t>(group.center_path[0]) * cmax + c];
            const double* NEP_RESTRICT cv0 = center_val + group.center_prim_offset[0];
            for (int a = 0; a < dj; ++a) cv_sum[a] = wp0 * cv0[a];
            for (int k = 1; k < group.center_count; ++k) {
              const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
              const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
              for (int a = 0; a < dj; ++a) cv_sum[a] += wp * cv[a];
            }
            const double* NEP_RESTRICT nt0 = nt_c + g_base;
            for (int a = 0; a < dj; ++a) {
              for (int m = 0; m < dg; ++m) mom[a * dg + m] = cv_sum[a] * nt0[m];
            }
            for (int k = 0; k < group.neighbor_count; ++k) {
              const double wp = weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c];
              const double* NEP_RESTRICT nt =
                  nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * CG + g_base;
              for (int a = 0; a < dj; ++a) {
                for (int m = 0; m < dg; ++m) mom[a * dg + m] += wp * nt[a * CG + m];
              }
            }
            double norm = 0.0;
            for (int idx = 0; idx < group.size; ++idx) norm += mom[idx] * mom[idx];
            q[group.norm_column + c] = norm / static_cast<double>(group.size);
            break;
          }
        }
      }
    }
    return;
  }

  // SOC: neighbor_tensor is already natively [S, G, cmax] — zero pack/transpose needed!
  zero_doubles(scratch.moments, moments_size);
  switch (cmax) {
    case 1:
      soc_forward_impl<1>(
          layout, cmax, center_val, weights, center_weights,
          scratch.neighbor_tensor.data(), scratch.moments.data(), q);
      break;
    case 2:
      soc_forward_impl<2>(
          layout, cmax, center_val, weights, center_weights,
          scratch.neighbor_tensor.data(), scratch.moments.data(), q);
      break;
    case 3:
      soc_forward_impl<3>(
          layout, cmax, center_val, weights, center_weights,
          scratch.neighbor_tensor.data(), scratch.moments.data(), q);
      break;
    case 4:
      soc_forward_impl<4>(
          layout, cmax, center_val, weights, center_weights,
          scratch.neighbor_tensor.data(), scratch.moments.data(), q);
      break;
    default:
      soc_forward_impl<0>(
          layout, cmax, center_val, weights, center_weights,
          scratch.neighbor_tensor.data(), scratch.moments.data(), q);
      break;
  }
}

inline void gradients_edges_from_nt(
    const Layout& layout,
    const PrimitiveTable& primitives,
    const std::vector<Edge>& edges,
    CenterScratch& scratch);

inline void gradients(const Layout& layout, int atom, const PrimitiveTable& primitives,
                      const double* weights, const std::vector<Edge>& edges,
                      const double* fp, CenterScratch& scratch, double* center_gradient) {
  const int cmax = layout.channels;
  const int S = layout.spin_components;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int CG = cmax * G;
  const int E = static_cast<int>(edges.size());
  const std::size_t center_off = static_cast<std::size_t>(atom) * S;
  const double* NEP_RESTRICT center_val = primitives.val.data() + center_off;
  const double* NEP_RESTRICT center_dx = primitives.dx.data() + center_off;
  const double* NEP_RESTRICT center_dy = primitives.dy.data() + center_off;
  const double* NEP_RESTRICT center_dz = primitives.dz.data() + center_off;

  double center_spin_adj[64];
  std::memset(center_spin_adj, 0, static_cast<std::size_t>(S) * sizeof(double));

  int column = 0;
  for (std::size_t p = 1; p < layout.primitives.size(); ++p) {
    if (layout.primitives[p].l == 0) {
      center_spin_adj[layout.primitives[p].offset] += fp[column++];
    }
  }

  if (E > 0) {
    const bool reuse_cached_edges =
        scratch.cached_atom == atom &&
        scratch.cached_edge_count == edges.size() &&
        scratch.cached_lmax == layout.lmax &&
        scratch.cached_has_grad;
    if (!reuse_cached_edges) {
      populate_edge_matrices(layout, primitives, edges, scratch, true);
      zero_doubles(scratch.density_a0, static_cast<std::size_t>(CG));
      double* NEP_RESTRICT dst = scratch.density_a0.data();
      for (int e = 0; e < E; ++e) {
        const double* NEP_RESTRICT wy_row =
            scratch.edge_wy.data() + static_cast<std::size_t>(e) * CG;
        for (int idx = 0; idx < CG; ++idx) {
          dst[idx] += wy_row[idx];
        }
      }
    }
  }

  const double* center_weights = weights + static_cast<std::size_t>(layout.path_count) * cmax;
  const std::size_t nt_size = static_cast<std::size_t>(S) * CG;

  if (!layout.soc) {
    if (E > 0) {
      if (scratch.neighbor_tensor.size() < nt_size) {
        scratch.neighbor_tensor.resize(nt_size);
      }
      // Zero row s=0 (all channels) in one contiguous memset.
      std::memset(scratch.neighbor_tensor.data(), 0, static_cast<std::size_t>(CG) * sizeof(double));
    }
    if (use_c_inner_layout(layout)) {
      nosoc_gradients_c_inner(
          layout, E, center_val, weights, center_weights, fp,
          scratch.moments.data(),
          E > 0 ? scratch.density_a0.data() : nullptr,
          E > 0 ? scratch.neighbor_tensor.data() : nullptr,
          center_spin_adj);
    } else {
      for (int c = 0; c < cmax; ++c) {
      const double* NEP_RESTRICT mom_c =
          scratch.moments.data() + static_cast<std::size_t>(c) * layout.components;
      const double* NEP_RESTRICT d0 =
          E > 0 ? scratch.density_a0.data() + static_cast<std::size_t>(c) * G : nullptr;
      double* NEP_RESTRICT nt_c =
          E > 0 ? scratch.neighbor_tensor.data() + static_cast<std::size_t>(c) * G : nullptr;
      for (const auto& group : layout.nosoc_groups) {
        if (E == 0 && group.g > 0) {
          continue;
        }
        const double* NEP_RESTRICT mom = mom_c + group.sec_offset;
        switch (group.g) {
          case 0:
            nosoc_gradients_group<1>(
                group, c, cmax, CG, E, center_val, weights, center_weights, fp,
                mom, d0, nt_c, center_spin_adj);
            break;
          case 1:
            nosoc_gradients_group<3>(
                group, c, cmax, CG, E, center_val, weights, center_weights, fp,
                mom, d0, nt_c, center_spin_adj);
            break;
          case 2:
            nosoc_gradients_group<5>(
                group, c, cmax, CG, E, center_val, weights, center_weights, fp,
                mom, d0, nt_c, center_spin_adj);
            break;
          case 3:
            nosoc_gradients_group<7>(
                group, c, cmax, CG, E, center_val, weights, center_weights, fp,
                mom, d0, nt_c, center_spin_adj);
            break;
          case 4:
            nosoc_gradients_group<9>(
                group, c, cmax, CG, E, center_val, weights, center_weights, fp,
                mom, d0, nt_c, center_spin_adj);
            break;
          default: {
            const int dg = 2 * group.g + 1;
            const int dj = 2 * group.j + 1;
            const int g_base = group.g * group.g;
            const double scale =
                fp[group.norm_column + c] * (2.0 / static_cast<double>(group.size));
            double cv_sum[9];
            const double wp0 = weights[static_cast<std::size_t>(group.center_path[0]) * cmax + c];
            const double* NEP_RESTRICT cv0 = center_val + group.center_prim_offset[0];
            for (int a = 0; a < dj; ++a) cv_sum[a] = wp0 * cv0[a];
            for (int k = 1; k < group.center_count; ++k) {
              const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
              const double* NEP_RESTRICT cv = center_val + group.center_prim_offset[k];
              for (int a = 0; a < dj; ++a) cv_sum[a] += wp * cv[a];
            }
            double pd[9];
            double* NEP_RESTRICT t0_g = nt_c + g_base;
            const double* NEP_RESTRICT d0_g = d0 + g_base;
            for (int a = 0; a < dj; ++a) {
              double pda = 0.0;
              for (int m = 0; m < dg; ++m) {
                const double pm = scale * mom[a * dg + m];
                t0_g[m] += cv_sum[a] * pm;
                pda += d0_g[m] * pm;
              }
              pd[a] = pda;
            }
            for (int k = 0; k < group.center_count; ++k) {
              const double wp = weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c];
              double* NEP_RESTRICT csa = center_spin_adj + group.center_prim_offset[k];
              for (int a = 0; a < dj; ++a) csa[a] += wp * pd[a];
            }
            for (int k = 0; k < group.neighbor_count; ++k) {
              const double wp = weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c];
              double* NEP_RESTRICT nt =
                  nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * CG + g_base;
              for (int a = 0; a < dj; ++a) {
                for (int m = 0; m < dg; ++m) nt[a * CG + m] = wp * (scale * mom[a * dg + m]);
              }
            }
            break;
          }
        }
      }
      }
    }
  } else {
    const std::size_t pull_size = static_cast<std::size_t>(cmax) * layout.components;
    if (scratch.pull.size() < pull_size) {
      scratch.pull.resize(pull_size);
    }
    const double* d0_ptr = nullptr;
    double* nt_ptr = nullptr;
    if (E > 0) {
      zero_doubles(scratch.neighbor_tensor, nt_size);
      d0_ptr = scratch.density_a0.data();
      nt_ptr = scratch.neighbor_tensor.data();
    }
    switch (cmax) {
      case 1:
        soc_gradients_impl<1>(
            layout, cmax, E, center_val, weights, center_weights, fp,
            scratch.moments.data(), d0_ptr, scratch.pull.data(), nt_ptr, center_spin_adj);
        break;
      case 2:
        soc_gradients_impl<2>(
            layout, cmax, E, center_val, weights, center_weights, fp,
            scratch.moments.data(), d0_ptr, scratch.pull.data(), nt_ptr, center_spin_adj);
        break;
      case 3:
        soc_gradients_impl<3>(
            layout, cmax, E, center_val, weights, center_weights, fp,
            scratch.moments.data(), d0_ptr, scratch.pull.data(), nt_ptr, center_spin_adj);
        break;
      case 4:
        soc_gradients_impl<4>(
            layout, cmax, E, center_val, weights, center_weights, fp,
            scratch.moments.data(), d0_ptr, scratch.pull.data(), nt_ptr, center_spin_adj);
        break;
      default:
        soc_gradients_impl<0>(
            layout, cmax, E, center_val, weights, center_weights, fp,
            scratch.moments.data(), d0_ptr, scratch.pull.data(), nt_ptr, center_spin_adj);
        break;
    }
  }

  double cg0 = 0.0, cg1 = 0.0, cg2 = 0.0;
  for (int a = 0; a < S; ++a) {
    const double adj = center_spin_adj[a];
    cg0 += adj * center_dx[a];
    cg1 += adj * center_dy[a];
    cg2 += adj * center_dz[a];
  }
  center_gradient[0] += cg0;
  center_gradient[1] += cg1;
  center_gradient[2] += cg2;

  gradients_edges_from_nt(layout, primitives, edges, scratch);
}

inline void forward_prepare_nt(
    const Layout& layout,
    const int atom,
    const PrimitiveTable& primitives,
    const std::vector<Edge>& edges,
    CenterScratch& scratch,
    const bool prepare_for_gradients = true) {
  const int cmax = layout.channels;
  const int S = layout.spin_components;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int CG = cmax * G;
  const int E = static_cast<int>(edges.size());
  const std::size_t nt_size = static_cast<std::size_t>(S) * CG;
  if (scratch.neighbor_tensor.size() < nt_size) {
    scratch.neighbor_tensor.resize(nt_size);
  }
  if (E == 0) {
    zero_doubles(scratch.neighbor_tensor, nt_size);
    scratch.cached_atom = atom;
    scratch.cached_edge_count = 0;
    scratch.cached_lmax = layout.lmax;
    scratch.cached_has_grad = prepare_for_gradients;
  } else {
    populate_edge_matrices(layout, primitives, edges, scratch, prepare_for_gradients);
    small_gemm_tn(
        S, CG, E,
        scratch.edge_phi.data(),
        scratch.edge_wy.data(),
        scratch.neighbor_tensor.data());
    scratch.cached_atom = atom;
    scratch.cached_edge_count = edges.size();
    scratch.cached_lmax = layout.lmax;
    scratch.cached_has_grad = prepare_for_gradients;
  }
}

// Portable 8-wide SIMD vector wrapper: native __m512d on AVX-512, auto-vectorizable
// 8-double struct on ARM64 NEON / AVX2 so the exact same batch8 kernels compile and
// pass all unit/oracle tests across every architecture.
struct Vec8 {
#if defined(__AVX512F__)
  __m512d v;
  static inline Vec8 zero() { return Vec8{_mm512_setzero_pd()}; }
  static inline Vec8 bcast(const double x) { return Vec8{_mm512_set1_pd(x)}; }
  static inline Vec8 load(const double* p) { return Vec8{_mm512_loadu_pd(p)}; }
  inline void store(double* p) const { _mm512_storeu_pd(p, v); }
  static inline Vec8 mul(const Vec8 a, const Vec8 b) { return Vec8{_mm512_mul_pd(a.v, b.v)}; }
  static inline Vec8 add(const Vec8 a, const Vec8 b) { return Vec8{_mm512_add_pd(a.v, b.v)}; }
  static inline Vec8 fmadd(const Vec8 a, const Vec8 b, const Vec8 c) {
    return Vec8{_mm512_fmadd_pd(a.v, b.v, c.v)};
  }
#else
  double d[8];
  static inline Vec8 zero() { return Vec8{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}}; }
  static inline Vec8 bcast(const double x) { return Vec8{{x, x, x, x, x, x, x, x}}; }
  static inline Vec8 load(const double* p) {
    Vec8 r;
    for (int i = 0; i < 8; ++i) r.d[i] = p[i];
    return r;
  }
  inline void store(double* p) const {
    for (int i = 0; i < 8; ++i) p[i] = d[i];
  }
  static inline Vec8 mul(const Vec8 a, const Vec8 b) {
    Vec8 r;
    for (int i = 0; i < 8; ++i) r.d[i] = a.d[i] * b.d[i];
    return r;
  }
  static inline Vec8 add(const Vec8 a, const Vec8 b) {
    Vec8 r;
    for (int i = 0; i < 8; ++i) r.d[i] = a.d[i] + b.d[i];
    return r;
  }
  static inline Vec8 fmadd(const Vec8 a, const Vec8 b, const Vec8 c) {
    Vec8 r;
    for (int i = 0; i < 8; ++i) r.d[i] = a.d[i] * b.d[i] + c.d[i];
    return r;
  }
#endif
};

// Pack count (<= 8) row arrays src[b][0..K-1] into dst8[K][8] (zero-padded for b >= count).
inline void transpose_pack8(
    const double* const src[8],
    const int count,
    const int K,
    double* NEP_RESTRICT dst8) {
#if defined(__AVX512F__)
  if (count == 8) {
    const double* p0 = src[0]; const double* p1 = src[1];
    const double* p2 = src[2]; const double* p3 = src[3];
    const double* p4 = src[4]; const double* p5 = src[5];
    const double* p6 = src[6]; const double* p7 = src[7];
    int k = 0;
    for (; k + 7 < K; k += 8) {
      const __m512d r0 = _mm512_loadu_pd(p0 + k);
      const __m512d r1 = _mm512_loadu_pd(p1 + k);
      const __m512d r2 = _mm512_loadu_pd(p2 + k);
      const __m512d r3 = _mm512_loadu_pd(p3 + k);
      const __m512d r4 = _mm512_loadu_pd(p4 + k);
      const __m512d r5 = _mm512_loadu_pd(p5 + k);
      const __m512d r6 = _mm512_loadu_pd(p6 + k);
      const __m512d r7 = _mm512_loadu_pd(p7 + k);
      const __m512d t0 = _mm512_unpacklo_pd(r0, r1);
      const __m512d t1 = _mm512_unpackhi_pd(r0, r1);
      const __m512d t2 = _mm512_unpacklo_pd(r2, r3);
      const __m512d t3 = _mm512_unpackhi_pd(r2, r3);
      const __m512d t4 = _mm512_unpacklo_pd(r4, r5);
      const __m512d t5 = _mm512_unpackhi_pd(r4, r5);
      const __m512d t6 = _mm512_unpacklo_pd(r6, r7);
      const __m512d t7 = _mm512_unpackhi_pd(r6, r7);
      const __m512d s0 = _mm512_shuffle_f64x2(t0, t2, 0x88);
      const __m512d s1 = _mm512_shuffle_f64x2(t1, t3, 0x88);
      const __m512d s2 = _mm512_shuffle_f64x2(t0, t2, 0xDD);
      const __m512d s3 = _mm512_shuffle_f64x2(t1, t3, 0xDD);
      const __m512d s4 = _mm512_shuffle_f64x2(t4, t6, 0x88);
      const __m512d s5 = _mm512_shuffle_f64x2(t5, t7, 0x88);
      const __m512d s6 = _mm512_shuffle_f64x2(t4, t6, 0xDD);
      const __m512d s7 = _mm512_shuffle_f64x2(t5, t7, 0xDD);
      double* out = dst8 + static_cast<std::size_t>(k) * 8;
      _mm512_storeu_pd(out +  0, _mm512_shuffle_f64x2(s0, s4, 0x88));
      _mm512_storeu_pd(out +  8, _mm512_shuffle_f64x2(s1, s5, 0x88));
      _mm512_storeu_pd(out + 16, _mm512_shuffle_f64x2(s2, s6, 0x88));
      _mm512_storeu_pd(out + 24, _mm512_shuffle_f64x2(s3, s7, 0x88));
      _mm512_storeu_pd(out + 32, _mm512_shuffle_f64x2(s0, s4, 0xDD));
      _mm512_storeu_pd(out + 40, _mm512_shuffle_f64x2(s1, s5, 0xDD));
      _mm512_storeu_pd(out + 48, _mm512_shuffle_f64x2(s2, s6, 0xDD));
      _mm512_storeu_pd(out + 56, _mm512_shuffle_f64x2(s3, s7, 0xDD));
    }
    for (; k < K; ++k) {
      double* out = dst8 + static_cast<std::size_t>(k) * 8;
      out[0] = p0[k]; out[1] = p1[k]; out[2] = p2[k]; out[3] = p3[k];
      out[4] = p4[k]; out[5] = p5[k]; out[6] = p6[k]; out[7] = p7[k];
    }
    return;
  }
#endif
  for (int k = 0; k < K; ++k) {
    double* out = dst8 + static_cast<std::size_t>(k) * 8;
    for (int b = 0; b < count; ++b) out[b] = src[b][k];
    for (int b = count; b < 8; ++b) out[b] = 0.0;
  }
}

// Unpack src8[K][8] back into count (<= 8) row arrays dst[b][0..K-1].
inline void transpose_unpack8(
    const double* NEP_RESTRICT src8,
    const int count,
    const int K,
    double* const dst[8]) {
#if defined(__AVX512F__)
  if (count == 8) {
    double* p0 = dst[0]; double* p1 = dst[1];
    double* p2 = dst[2]; double* p3 = dst[3];
    double* p4 = dst[4]; double* p5 = dst[5];
    double* p6 = dst[6]; double* p7 = dst[7];
    int k = 0;
    for (; k + 7 < K; k += 8) {
      const double* in = src8 + static_cast<std::size_t>(k) * 8;
      const __m512d r0 = _mm512_loadu_pd(in +  0);
      const __m512d r1 = _mm512_loadu_pd(in +  8);
      const __m512d r2 = _mm512_loadu_pd(in + 16);
      const __m512d r3 = _mm512_loadu_pd(in + 24);
      const __m512d r4 = _mm512_loadu_pd(in + 32);
      const __m512d r5 = _mm512_loadu_pd(in + 40);
      const __m512d r6 = _mm512_loadu_pd(in + 48);
      const __m512d r7 = _mm512_loadu_pd(in + 56);
      const __m512d t0 = _mm512_unpacklo_pd(r0, r1);
      const __m512d t1 = _mm512_unpackhi_pd(r0, r1);
      const __m512d t2 = _mm512_unpacklo_pd(r2, r3);
      const __m512d t3 = _mm512_unpackhi_pd(r2, r3);
      const __m512d t4 = _mm512_unpacklo_pd(r4, r5);
      const __m512d t5 = _mm512_unpackhi_pd(r4, r5);
      const __m512d t6 = _mm512_unpacklo_pd(r6, r7);
      const __m512d t7 = _mm512_unpackhi_pd(r6, r7);
      const __m512d s0 = _mm512_shuffle_f64x2(t0, t2, 0x88);
      const __m512d s1 = _mm512_shuffle_f64x2(t1, t3, 0x88);
      const __m512d s2 = _mm512_shuffle_f64x2(t0, t2, 0xDD);
      const __m512d s3 = _mm512_shuffle_f64x2(t1, t3, 0xDD);
      const __m512d s4 = _mm512_shuffle_f64x2(t4, t6, 0x88);
      const __m512d s5 = _mm512_shuffle_f64x2(t5, t7, 0x88);
      const __m512d s6 = _mm512_shuffle_f64x2(t4, t6, 0xDD);
      const __m512d s7 = _mm512_shuffle_f64x2(t5, t7, 0xDD);
      _mm512_storeu_pd(p0 + k, _mm512_shuffle_f64x2(s0, s4, 0x88));
      _mm512_storeu_pd(p1 + k, _mm512_shuffle_f64x2(s1, s5, 0x88));
      _mm512_storeu_pd(p2 + k, _mm512_shuffle_f64x2(s2, s6, 0x88));
      _mm512_storeu_pd(p3 + k, _mm512_shuffle_f64x2(s3, s7, 0x88));
      _mm512_storeu_pd(p4 + k, _mm512_shuffle_f64x2(s0, s4, 0xDD));
      _mm512_storeu_pd(p5 + k, _mm512_shuffle_f64x2(s1, s5, 0xDD));
      _mm512_storeu_pd(p6 + k, _mm512_shuffle_f64x2(s2, s6, 0xDD));
      _mm512_storeu_pd(p7 + k, _mm512_shuffle_f64x2(s3, s7, 0xDD));
    }
    for (; k < K; ++k) {
      const double* in = src8 + static_cast<std::size_t>(k) * 8;
      p0[k] = in[0]; p1[k] = in[1]; p2[k] = in[2]; p3[k] = in[3];
      p4[k] = in[4]; p5[k] = in[5]; p6[k] = in[6]; p7[k] = in[7];
    }
    return;
  }
#endif
  for (int k = 0; k < K; ++k) {
    const double* in = src8 + static_cast<std::size_t>(k) * 8;
    for (int b = 0; b < count; ++b) dst[b][k] = in[b];
  }
}

// 8-atom vertical SIMD NoSOC forward coupling:
// Full 8-wide Vec8 across atoms -> 100% SIMD width for ALL DG (1,3,5,7,9) and ZERO horizontal reductions.
inline void nosoc_forward_batch8(
    const Layout& layout,
    const double* NEP_RESTRICT cv8,       // [S][8]
    const double* NEP_RESTRICT weights,
    const double* NEP_RESTRICT center_weights,
    const double* NEP_RESTRICT nt8,       // [S][cmax][G][8]
    double* NEP_RESTRICT moments8,        // [cmax][components][8]
    double* NEP_RESTRICT q8) {            // [dimension][8]
  const int cmax = layout.channels;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int CG = cmax * G;
  for (int c = 0; c < cmax; ++c) {
    double* NEP_RESTRICT mom_c =
        moments8 + static_cast<std::size_t>(c) * layout.components * 8;
    const double* NEP_RESTRICT nt_c = nt8 + static_cast<std::size_t>(c) * G * 8;
    for (const auto& group : layout.nosoc_groups) {
      const int dg = 2 * group.g + 1;
      const int dj = 2 * group.j + 1;
      const int g_base = group.g * group.g;
      const int nc = group.neighbor_count;
      double* NEP_RESTRICT mom = mom_c + static_cast<std::size_t>(group.sec_offset) * 8;

      Vec8 cv_sum[9];
      {
        const Vec8 wp0 = Vec8::bcast(weights[static_cast<std::size_t>(group.center_path[0]) * cmax + c]);
        const double* NEP_RESTRICT cv0 = cv8 + static_cast<std::size_t>(group.center_prim_offset[0]) * 8;
        for (int a = 0; a < dj; ++a) {
          cv_sum[a] = Vec8::mul(wp0, Vec8::load(cv0 + a * 8));
        }
        for (int k = 1; k < group.center_count; ++k) {
          const Vec8 wp = Vec8::bcast(weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c]);
          const double* NEP_RESTRICT cv = cv8 + static_cast<std::size_t>(group.center_prim_offset[k]) * 8;
          for (int a = 0; a < dj; ++a) {
            cv_sum[a] = Vec8::fmadd(wp, Vec8::load(cv + a * 8), cv_sum[a]);
          }
        }
      }

      const double* NEP_RESTRICT nt0 = nt_c + static_cast<std::size_t>(g_base) * 8;
      Vec8 v_norm = Vec8::zero();

      if (dg == 1) {
        const Vec8 scale = Vec8::load(nt0);
        Vec8 acc[9];
        for (int a = 0; a < dj; ++a) {
          acc[a] = Vec8::mul(scale, cv_sum[a]);
        }
        for (int k = 0; k < group.center_count; ++k) {
          const int w_idx = group.center_weight_idx[k];
          if (w_idx >= 0) {
            const Vec8 cw = Vec8::bcast(center_weights[static_cast<std::size_t>(w_idx) * cmax + c]);
            const double* NEP_RESTRICT cv = cv8 + static_cast<std::size_t>(group.center_prim_offset[k]) * 8;
            for (int a = 0; a < dj; ++a) {
              acc[a] = Vec8::fmadd(cw, Vec8::load(cv + a * 8), acc[a]);
            }
          }
        }
        if (nc == 1) {
          const Vec8 wp0 = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c]);
          const double* NEP_RESTRICT nt_p0 =
              nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * CG * 8;
          for (int a = 0; a < dj; ++a) {
            const Vec8 v = Vec8::fmadd(wp0, Vec8::load(nt_p0 + static_cast<std::size_t>(a) * CG * 8), acc[a]);
            v.store(mom + a * 8);
            v_norm = Vec8::fmadd(v, v, v_norm);
          }
        } else if (nc == 2) {
          const Vec8 wp0 = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c]);
          const Vec8 wp1 = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c]);
          const double* NEP_RESTRICT nt_p0 =
              nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * CG * 8;
          const double* NEP_RESTRICT nt_p1 =
              nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[1]) * CG * 8;
          for (int a = 0; a < dj; ++a) {
            Vec8 v = Vec8::fmadd(wp0, Vec8::load(nt_p0 + static_cast<std::size_t>(a) * CG * 8), acc[a]);
            v = Vec8::fmadd(wp1, Vec8::load(nt_p1 + static_cast<std::size_t>(a) * CG * 8), v);
            v.store(mom + a * 8);
            v_norm = Vec8::fmadd(v, v, v_norm);
          }
        } else {
          for (int k = 0; k < nc; ++k) {
            const Vec8 wp = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c]);
            const double* NEP_RESTRICT nt_pk =
                nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * CG * 8;
            for (int a = 0; a < dj; ++a) {
              acc[a] = Vec8::fmadd(wp, Vec8::load(nt_pk + static_cast<std::size_t>(a) * CG * 8), acc[a]);
            }
          }
          for (int a = 0; a < dj; ++a) {
            acc[a].store(mom + a * 8);
            v_norm = Vec8::fmadd(acc[a], acc[a], v_norm);
          }
        }
        Vec8::mul(v_norm, Vec8::bcast(1.0 / static_cast<double>(group.size)))
            .store(q8 + static_cast<std::size_t>(group.norm_column + c) * 8);
        if (group.scalar_column >= 0) {
          Vec8::load(mom).store(q8 + static_cast<std::size_t>(group.scalar_column + c) * 8);
        }
        continue;
      }

      if (nc == 1) {
        const Vec8 wp0 = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c]);
        const double* NEP_RESTRICT nt_p0 =
            nt_c + (static_cast<std::size_t>(group.neighbor_prim_offset[0]) * CG + g_base) * 8;
        for (int a = 0; a < dj; ++a) {
          const Vec8 ca = cv_sum[a];
          const double* NEP_RESTRICT row0 = nt_p0 + static_cast<std::size_t>(a) * CG * 8;
          double* NEP_RESTRICT dst = mom + static_cast<std::size_t>(a * dg) * 8;
          for (int m = 0; m < dg; ++m) {
            const Vec8 v = Vec8::fmadd(wp0, Vec8::load(row0 + m * 8), Vec8::mul(ca, Vec8::load(nt0 + m * 8)));
            v.store(dst + m * 8);
            v_norm = Vec8::fmadd(v, v, v_norm);
          }
        }
      } else if (nc == 2) {
        const Vec8 wp0 = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c]);
        const Vec8 wp1 = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c]);
        const double* NEP_RESTRICT nt_p0 =
            nt_c + (static_cast<std::size_t>(group.neighbor_prim_offset[0]) * CG + g_base) * 8;
        const double* NEP_RESTRICT nt_p1 =
            nt_c + (static_cast<std::size_t>(group.neighbor_prim_offset[1]) * CG + g_base) * 8;
        for (int a = 0; a < dj; ++a) {
          const Vec8 ca = cv_sum[a];
          const double* NEP_RESTRICT row0 = nt_p0 + static_cast<std::size_t>(a) * CG * 8;
          const double* NEP_RESTRICT row1 = nt_p1 + static_cast<std::size_t>(a) * CG * 8;
          double* NEP_RESTRICT dst = mom + static_cast<std::size_t>(a * dg) * 8;
          for (int m = 0; m < dg; ++m) {
            Vec8 v = Vec8::mul(ca, Vec8::load(nt0 + m * 8));
            v = Vec8::fmadd(wp0, Vec8::load(row0 + m * 8), v);
            v = Vec8::fmadd(wp1, Vec8::load(row1 + m * 8), v);
            v.store(dst + m * 8);
            v_norm = Vec8::fmadd(v, v, v_norm);
          }
        }
      } else {
        for (int a = 0; a < dj; ++a) {
          const Vec8 ca = cv_sum[a];
          double* NEP_RESTRICT dst = mom + static_cast<std::size_t>(a * dg) * 8;
          for (int m = 0; m < dg; ++m) {
            Vec8 v = Vec8::mul(ca, Vec8::load(nt0 + m * 8));
            for (int k = 0; k < nc; ++k) {
              const Vec8 wp = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c]);
              const double* NEP_RESTRICT rowk =
                  nt_c + (static_cast<std::size_t>(group.neighbor_prim_offset[k] + a) * CG + g_base) * 8;
              v = Vec8::fmadd(wp, Vec8::load(rowk + m * 8), v);
            }
            v.store(dst + m * 8);
            v_norm = Vec8::fmadd(v, v, v_norm);
          }
        }
      }
      Vec8::mul(v_norm, Vec8::bcast(1.0 / static_cast<double>(group.size)))
          .store(q8 + static_cast<std::size_t>(group.norm_column + c) * 8);
    }
  }
}

// 8-atom vertical SIMD NoSOC backward coupling: ZERO horizontal reductions!
inline void nosoc_gradients_batch8(
    const Layout& layout,
    const double* NEP_RESTRICT cv8,       // [S][8]
    const double* NEP_RESTRICT weights,
    const double* NEP_RESTRICT center_weights,
    const double* NEP_RESTRICT fp8,       // [dimension][8]
    const double* NEP_RESTRICT moments8,  // [cmax][components][8]
    const double* NEP_RESTRICT d0_8,      // [cmax][G][8]
    double* NEP_RESTRICT nt8,             // [S][cmax][G][8] (row s=0 pre-zeroed)
    double* NEP_RESTRICT csa8) {          // [S][8]
  const int cmax = layout.channels;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int CG = cmax * G;
  for (int c = 0; c < cmax; ++c) {
    const double* NEP_RESTRICT mom_c =
        moments8 + static_cast<std::size_t>(c) * layout.components * 8;
    const double* NEP_RESTRICT d0_c = d0_8 + static_cast<std::size_t>(c) * G * 8;
    double* NEP_RESTRICT nt_c = nt8 + static_cast<std::size_t>(c) * G * 8;
    for (const auto& group : layout.nosoc_groups) {
      const int dg = 2 * group.g + 1;
      const int dj = 2 * group.j + 1;
      const int g_base = group.g * group.g;
      const int nc = group.neighbor_count;
      const double* NEP_RESTRICT mom = mom_c + static_cast<std::size_t>(group.sec_offset) * 8;
      const Vec8 scale = Vec8::mul(
          Vec8::load(fp8 + static_cast<std::size_t>(group.norm_column + c) * 8),
          Vec8::bcast(2.0 / static_cast<double>(group.size)));

      Vec8 cv_sum[9];
      {
        const Vec8 wp0 = Vec8::bcast(weights[static_cast<std::size_t>(group.center_path[0]) * cmax + c]);
        const double* NEP_RESTRICT cv0 = cv8 + static_cast<std::size_t>(group.center_prim_offset[0]) * 8;
        for (int a = 0; a < dj; ++a) {
          cv_sum[a] = Vec8::mul(wp0, Vec8::load(cv0 + a * 8));
        }
        for (int k = 1; k < group.center_count; ++k) {
          const Vec8 wp = Vec8::bcast(weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c]);
          const double* NEP_RESTRICT cv = cv8 + static_cast<std::size_t>(group.center_prim_offset[k]) * 8;
          for (int a = 0; a < dj; ++a) {
            cv_sum[a] = Vec8::fmadd(wp, Vec8::load(cv + a * 8), cv_sum[a]);
          }
        }
      }

      if (dg == 1) {
        Vec8 pull_s[9];
        for (int a = 0; a < dj; ++a) {
          pull_s[a] = Vec8::mul(scale, Vec8::load(mom + a * 8));
        }
        if (group.scalar_column >= 0) {
          pull_s[0] = Vec8::add(pull_s[0], Vec8::load(fp8 + static_cast<std::size_t>(group.scalar_column + c) * 8));
        }
        for (int k = 0; k < group.center_count; ++k) {
          const int w_idx = group.center_weight_idx[k];
          if (w_idx >= 0) {
            const Vec8 cw = Vec8::bcast(center_weights[static_cast<std::size_t>(w_idx) * cmax + c]);
            double* NEP_RESTRICT csa = csa8 + static_cast<std::size_t>(group.center_prim_offset[k]) * 8;
            for (int a = 0; a < dj; ++a) {
              Vec8::fmadd(cw, pull_s[a], Vec8::load(csa + a * 8)).store(csa + a * 8);
            }
          }
        }
        const Vec8 d0_0 = Vec8::load(d0_c);
        Vec8 t0_acc = Vec8::load(nt_c);
        Vec8 pd[9];
        if (nc == 1) {
          const Vec8 wp0 = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c]);
          double* NEP_RESTRICT nt_p0 =
              nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * CG * 8;
          for (int a = 0; a < dj; ++a) {
            const Vec8 pm = pull_s[a];
            t0_acc = Vec8::fmadd(cv_sum[a], pm, t0_acc);
            pd[a] = Vec8::mul(d0_0, pm);
            Vec8::mul(wp0, pm).store(nt_p0 + static_cast<std::size_t>(a) * CG * 8);
          }
        } else if (nc == 2) {
          const Vec8 wp0 = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c]);
          const Vec8 wp1 = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c]);
          double* NEP_RESTRICT nt_p0 =
              nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[0]) * CG * 8;
          double* NEP_RESTRICT nt_p1 =
              nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[1]) * CG * 8;
          for (int a = 0; a < dj; ++a) {
            const Vec8 pm = pull_s[a];
            t0_acc = Vec8::fmadd(cv_sum[a], pm, t0_acc);
            pd[a] = Vec8::mul(d0_0, pm);
            Vec8::mul(wp0, pm).store(nt_p0 + static_cast<std::size_t>(a) * CG * 8);
            Vec8::mul(wp1, pm).store(nt_p1 + static_cast<std::size_t>(a) * CG * 8);
          }
        } else {
          for (int a = 0; a < dj; ++a) {
            const Vec8 pm = pull_s[a];
            t0_acc = Vec8::fmadd(cv_sum[a], pm, t0_acc);
            pd[a] = Vec8::mul(d0_0, pm);
          }
          for (int k = 0; k < nc; ++k) {
            const Vec8 wp = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c]);
            double* NEP_RESTRICT nt_pk =
                nt_c + static_cast<std::size_t>(group.neighbor_prim_offset[k]) * CG * 8;
            for (int a = 0; a < dj; ++a) {
              Vec8::mul(wp, pull_s[a]).store(nt_pk + static_cast<std::size_t>(a) * CG * 8);
            }
          }
        }
        t0_acc.store(nt_c);
        for (int k = 0; k < group.center_count; ++k) {
          const Vec8 wp = Vec8::bcast(weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c]);
          double* NEP_RESTRICT csa = csa8 + static_cast<std::size_t>(group.center_prim_offset[k]) * 8;
          for (int a = 0; a < dj; ++a) {
            Vec8::fmadd(wp, pd[a], Vec8::load(csa + a * 8)).store(csa + a * 8);
          }
        }
        continue;
      }

      double* NEP_RESTRICT t0_g = nt_c + static_cast<std::size_t>(g_base) * 8;
      const double* NEP_RESTRICT d0_g = d0_c + static_cast<std::size_t>(g_base) * 8;
      Vec8 t0_acc[9];
      Vec8 d0_reg[9];
      for (int m = 0; m < dg; ++m) {
        t0_acc[m] = Vec8::load(t0_g + m * 8);
        d0_reg[m] = Vec8::load(d0_g + m * 8);
      }
      Vec8 pd[9];
      if (nc == 1) {
        const Vec8 wp0 = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c]);
        double* NEP_RESTRICT nt_p0 =
            nt_c + (static_cast<std::size_t>(group.neighbor_prim_offset[0]) * CG + g_base) * 8;
        for (int a = 0; a < dj; ++a) {
          const Vec8 ca = cv_sum[a];
          const double* NEP_RESTRICT ma = mom + static_cast<std::size_t>(a * dg) * 8;
          double* NEP_RESTRICT row0 = nt_p0 + static_cast<std::size_t>(a) * CG * 8;
          Vec8 pda = Vec8::zero();
          for (int m = 0; m < dg; ++m) {
            const Vec8 pm = Vec8::mul(scale, Vec8::load(ma + m * 8));
            t0_acc[m] = Vec8::fmadd(ca, pm, t0_acc[m]);
            pda = Vec8::fmadd(d0_reg[m], pm, pda);
            Vec8::mul(wp0, pm).store(row0 + m * 8);
          }
          pd[a] = pda;
        }
      } else if (nc == 2) {
        const Vec8 wp0 = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[0]) * cmax + c]);
        const Vec8 wp1 = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[1]) * cmax + c]);
        double* NEP_RESTRICT nt_p0 =
            nt_c + (static_cast<std::size_t>(group.neighbor_prim_offset[0]) * CG + g_base) * 8;
        double* NEP_RESTRICT nt_p1 =
            nt_c + (static_cast<std::size_t>(group.neighbor_prim_offset[1]) * CG + g_base) * 8;
        for (int a = 0; a < dj; ++a) {
          const Vec8 ca = cv_sum[a];
          const double* NEP_RESTRICT ma = mom + static_cast<std::size_t>(a * dg) * 8;
          double* NEP_RESTRICT row0 = nt_p0 + static_cast<std::size_t>(a) * CG * 8;
          double* NEP_RESTRICT row1 = nt_p1 + static_cast<std::size_t>(a) * CG * 8;
          Vec8 pda = Vec8::zero();
          for (int m = 0; m < dg; ++m) {
            const Vec8 pm = Vec8::mul(scale, Vec8::load(ma + m * 8));
            t0_acc[m] = Vec8::fmadd(ca, pm, t0_acc[m]);
            pda = Vec8::fmadd(d0_reg[m], pm, pda);
            Vec8::mul(wp0, pm).store(row0 + m * 8);
            Vec8::mul(wp1, pm).store(row1 + m * 8);
          }
          pd[a] = pda;
        }
      } else {
        for (int a = 0; a < dj; ++a) {
          const Vec8 ca = cv_sum[a];
          const double* NEP_RESTRICT ma = mom + static_cast<std::size_t>(a * dg) * 8;
          Vec8 pda = Vec8::zero();
          for (int m = 0; m < dg; ++m) {
            const Vec8 pm = Vec8::mul(scale, Vec8::load(ma + m * 8));
            t0_acc[m] = Vec8::fmadd(ca, pm, t0_acc[m]);
            pda = Vec8::fmadd(d0_reg[m], pm, pda);
            for (int k = 0; k < nc; ++k) {
              const Vec8 wp = Vec8::bcast(weights[static_cast<std::size_t>(group.neighbor_path[k]) * cmax + c]);
              double* NEP_RESTRICT rowk =
                  nt_c + (static_cast<std::size_t>(group.neighbor_prim_offset[k] + a) * CG + g_base) * 8;
              Vec8::mul(wp, pm).store(rowk + m * 8);
            }
          }
          pd[a] = pda;
        }
      }
      for (int m = 0; m < dg; ++m) {
        t0_acc[m].store(t0_g + m * 8);
      }
      for (int k = 0; k < group.center_count; ++k) {
        const Vec8 wp = Vec8::bcast(weights[static_cast<std::size_t>(group.center_path[k]) * cmax + c]);
        double* NEP_RESTRICT csa = csa8 + static_cast<std::size_t>(group.center_prim_offset[k]) * 8;
        for (int a = 0; a < dj; ++a) {
          Vec8::fmadd(wp, pd[a], Vec8::load(csa + a * 8)).store(csa + a * 8);
        }
      }
    }
  }
}

// 8-atom vertical SIMD SOC forward coupling:
// Every FMA processes 8 atoms in lockstep; CG branch overhead is amortized 8x!
template <int CMAX_STATIC>
inline void soc_forward_batch8_impl(
    const Layout& layout,
    const int cmax_runtime,
    const double* NEP_RESTRICT cv8,       // [S][8]
    const double* NEP_RESTRICT weights,
    const double* NEP_RESTRICT center_weights,
    const double* NEP_RESTRICT nt8,       // [S][G][cmax][8]
    double* NEP_RESTRICT m8,              // [81][cmax][8]
    double* NEP_RESTRICT moments8,        // [components][cmax][8]
    double* NEP_RESTRICT q8) {            // [dimension][8]
  const int cmax = CMAX_STATIC > 0 ? CMAX_STATIC : cmax_runtime;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int gc = G * cmax;
  const auto* cg_entries = layout.soc_cg_entries.data();

  for (const auto& blk : layout.soc_blocks) {
    const int dg = 2 * blk.g + 1;
    const int dj = 2 * blk.j + 1;
    const int g_base_c = (blk.g * blk.g) * cmax;
    const int dgc = dg * cmax;

    Vec8 cv_sum[9 * (CMAX_STATIC > 0 ? CMAX_STATIC : 9)];
    {
      const double* NEP_RESTRICT w0 =
          weights + static_cast<std::size_t>(blk.center_path[0]) * cmax;
      const double* NEP_RESTRICT cv0 = cv8 + static_cast<std::size_t>(blk.center_prim_offset[0]) * 8;
      for (int b = 0; b < dj; ++b) {
        const Vec8 cb = Vec8::load(cv0 + b * 8);
        for (int c = 0; c < cmax; ++c) {
          cv_sum[b * cmax + c] = Vec8::mul(Vec8::bcast(w0[c]), cb);
        }
      }
      for (int k = 1; k < blk.center_count; ++k) {
        const double* NEP_RESTRICT wk =
            weights + static_cast<std::size_t>(blk.center_path[k]) * cmax;
        const double* NEP_RESTRICT cv = cv8 + static_cast<std::size_t>(blk.center_prim_offset[k]) * 8;
        for (int b = 0; b < dj; ++b) {
          const Vec8 cb = Vec8::load(cv + b * 8);
          for (int c = 0; c < cmax; ++c) {
            cv_sum[b * cmax + c] = Vec8::fmadd(Vec8::bcast(wk[c]), cb, cv_sum[b * cmax + c]);
          }
        }
      }
    }

    const double* NEP_RESTRICT nt0_g = nt8 + static_cast<std::size_t>(g_base_c) * 8;
    const int nc = blk.neighbor_count;
    if (nc == 1) {
      const double* NEP_RESTRICT wk0 =
          weights + static_cast<std::size_t>(blk.neighbor_path[0]) * cmax;
      const double* NEP_RESTRICT nt_k0 =
          nt8 + (static_cast<std::size_t>(blk.neighbor_prim_offset[0]) * gc + g_base_c) * 8;
      for (int b = 0; b < dj; ++b) {
        const double* NEP_RESTRICT nt_row0 = nt_k0 + static_cast<std::size_t>(b) * gc * 8;
        double* NEP_RESTRICT m_row = m8 + static_cast<std::size_t>(b * dgc) * 8;
        for (int a = 0; a < dg; ++a) {
          const int ac = a * cmax;
          for (int c = 0; c < cmax; ++c) {
            const std::size_t off = static_cast<std::size_t>(ac + c) * 8;
            const Vec8 v = Vec8::fmadd(
                Vec8::bcast(wk0[c]), Vec8::load(nt_row0 + off),
                Vec8::mul(cv_sum[b * cmax + c], Vec8::load(nt0_g + off)));
            v.store(m_row + off);
          }
        }
      }
    } else if (nc == 2) {
      const double* NEP_RESTRICT wk0 =
          weights + static_cast<std::size_t>(blk.neighbor_path[0]) * cmax;
      const double* NEP_RESTRICT wk1 =
          weights + static_cast<std::size_t>(blk.neighbor_path[1]) * cmax;
      const double* NEP_RESTRICT nt_k0 =
          nt8 + (static_cast<std::size_t>(blk.neighbor_prim_offset[0]) * gc + g_base_c) * 8;
      const double* NEP_RESTRICT nt_k1 =
          nt8 + (static_cast<std::size_t>(blk.neighbor_prim_offset[1]) * gc + g_base_c) * 8;
      for (int b = 0; b < dj; ++b) {
        const double* NEP_RESTRICT nt_row0 = nt_k0 + static_cast<std::size_t>(b) * gc * 8;
        const double* NEP_RESTRICT nt_row1 = nt_k1 + static_cast<std::size_t>(b) * gc * 8;
        double* NEP_RESTRICT m_row = m8 + static_cast<std::size_t>(b * dgc) * 8;
        for (int a = 0; a < dg; ++a) {
          const int ac = a * cmax;
          for (int c = 0; c < cmax; ++c) {
            const std::size_t off = static_cast<std::size_t>(ac + c) * 8;
            Vec8 v = Vec8::mul(cv_sum[b * cmax + c], Vec8::load(nt0_g + off));
            v = Vec8::fmadd(Vec8::bcast(wk0[c]), Vec8::load(nt_row0 + off), v);
            v = Vec8::fmadd(Vec8::bcast(wk1[c]), Vec8::load(nt_row1 + off), v);
            v.store(m_row + off);
          }
        }
      }
    } else {
      for (int b = 0; b < dj; ++b) {
        double* NEP_RESTRICT m_row = m8 + static_cast<std::size_t>(b * dgc) * 8;
        for (int a = 0; a < dg; ++a) {
          const int ac = a * cmax;
          for (int c = 0; c < cmax; ++c) {
            const std::size_t off = static_cast<std::size_t>(ac + c) * 8;
            Vec8::mul(cv_sum[b * cmax + c], Vec8::load(nt0_g + off)).store(m_row + off);
          }
        }
      }
      for (int k = 0; k < nc; ++k) {
        const double* NEP_RESTRICT wk =
            weights + static_cast<std::size_t>(blk.neighbor_path[k]) * cmax;
        const double* NEP_RESTRICT nt_k =
            nt8 + (static_cast<std::size_t>(blk.neighbor_prim_offset[k]) * gc + g_base_c) * 8;
        for (int b = 0; b < dj; ++b) {
          const double* NEP_RESTRICT nt_row = nt_k + static_cast<std::size_t>(b) * gc * 8;
          double* NEP_RESTRICT m_row = m8 + static_cast<std::size_t>(b * dgc) * 8;
          for (int a = 0; a < dg; ++a) {
            const int ac = a * cmax;
            for (int c = 0; c < cmax; ++c) {
              const std::size_t off = static_cast<std::size_t>(ac + c) * 8;
              Vec8::fmadd(Vec8::bcast(wk[c]), Vec8::load(nt_row + off), Vec8::load(m_row + off))
                  .store(m_row + off);
            }
          }
        }
      }
    }

    double* NEP_RESTRICT mom_sec =
        moments8 + static_cast<std::size_t>(blk.sec_offset) * cmax * 8;
    for (int idx = blk.cg_begin; idx < blk.cg_end; ) {
      const int m = static_cast<int>(cg_entries[idx].m);
      Vec8 acc[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
      {
        const Vec8 val0 = Vec8::bcast(cg_entries[idx].value);
        const double* NEP_RESTRICT src0 =
            m8 + static_cast<std::size_t>(cg_entries[idx].ba) * cmax * 8;
        for (int c = 0; c < cmax; ++c) {
          acc[c] = Vec8::mul(val0, Vec8::load(src0 + c * 8));
        }
        ++idx;
      }
      while (idx < blk.cg_end && static_cast<int>(cg_entries[idx].m) == m) {
        const Vec8 val = Vec8::bcast(cg_entries[idx].value);
        const double* NEP_RESTRICT src =
            m8 + static_cast<std::size_t>(cg_entries[idx].ba) * cmax * 8;
        for (int c = 0; c < cmax; ++c) {
          acc[c] = Vec8::fmadd(val, Vec8::load(src + c * 8), acc[c]);
        }
        ++idx;
      }
      double* NEP_RESTRICT dst = mom_sec + static_cast<std::size_t>(m) * cmax * 8;
      for (int c = 0; c < cmax; ++c) {
        Vec8::add(Vec8::load(dst + c * 8), acc[c]).store(dst + c * 8);
      }
    }
  }

  for (const auto& term : layout.centers) {
    const Vec8 cv = Vec8::load(cv8 + static_cast<std::size_t>(term.primitive) * 8);
    const double* NEP_RESTRICT cw =
        center_weights + static_cast<std::size_t>(term.weight) * cmax;
    double* NEP_RESTRICT dst = moments8 + static_cast<std::size_t>(term.output) * cmax * 8;
    for (int c = 0; c < cmax; ++c) {
      Vec8::fmadd(Vec8::bcast(cw[c]), cv, Vec8::load(dst + c * 8)).store(dst + c * 8);
    }
  }

  for (const auto& sector : layout.sectors) {
    const Vec8 inv_size = Vec8::bcast(1.0 / static_cast<double>(sector.size));
    const double* NEP_RESTRICT h =
        moments8 + static_cast<std::size_t>(sector.offset) * cmax * 8;
    Vec8 norm[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
    for (int c = 0; c < cmax; ++c) norm[c] = Vec8::zero();
    for (int m = 0; m < sector.size; ++m) {
      const double* NEP_RESTRICT hm = h + static_cast<std::size_t>(m) * cmax * 8;
      for (int c = 0; c < cmax; ++c) {
        const Vec8 hv = Vec8::load(hm + c * 8);
        norm[c] = Vec8::fmadd(hv, hv, norm[c]);
      }
    }
    for (int c = 0; c < cmax; ++c) {
      Vec8::mul(norm[c], inv_size)
          .store(q8 + static_cast<std::size_t>(sector.norm_column + c) * 8);
    }
    if (sector.scalar_column >= 0) {
      for (int c = 0; c < cmax; ++c) {
        Vec8::load(h + c * 8)
            .store(q8 + static_cast<std::size_t>(sector.scalar_column + c) * 8);
      }
    }
  }
}

// 8-atom vertical SIMD SOC backward coupling.
template <int CMAX_STATIC>
inline void soc_gradients_batch8_impl(
    const Layout& layout,
    const int cmax_runtime,
    const double* NEP_RESTRICT cv8,       // [S][8]
    const double* NEP_RESTRICT weights,
    const double* NEP_RESTRICT center_weights,
    const double* NEP_RESTRICT fp8,       // [dimension][8]
    const double* NEP_RESTRICT moments8,  // [components][cmax][8]
    const double* NEP_RESTRICT d0_8,      // [G][cmax][8]
    double* NEP_RESTRICT pull8,           // [components][cmax][8]
    double* NEP_RESTRICT m8,              // [81][cmax][8]
    double* NEP_RESTRICT nt8,             // [S][G][cmax][8] (pre-zeroed)
    double* NEP_RESTRICT csa8) {          // [S][8]
  const int cmax = CMAX_STATIC > 0 ? CMAX_STATIC : cmax_runtime;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int gc = G * cmax;
  const auto* cg_by_ba = layout.soc_cg_entries_by_ba.data();

  for (const auto& sector : layout.sectors) {
    const Vec8 two_inv = Vec8::bcast(2.0 / static_cast<double>(sector.size));
    Vec8 scale[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
    for (int c = 0; c < cmax; ++c) {
      scale[c] = Vec8::mul(
          Vec8::load(fp8 + static_cast<std::size_t>(sector.norm_column + c) * 8), two_inv);
    }
    const double* NEP_RESTRICT mom =
        moments8 + static_cast<std::size_t>(sector.offset) * cmax * 8;
    double* NEP_RESTRICT dst =
        pull8 + static_cast<std::size_t>(sector.offset) * cmax * 8;
    for (int m = 0; m < sector.size; ++m) {
      const double* NEP_RESTRICT mm = mom + static_cast<std::size_t>(m) * cmax * 8;
      double* NEP_RESTRICT dm = dst + static_cast<std::size_t>(m) * cmax * 8;
      for (int c = 0; c < cmax; ++c) {
        Vec8::mul(scale[c], Vec8::load(mm + c * 8)).store(dm + c * 8);
      }
    }
    if (sector.scalar_column >= 0) {
      for (int c = 0; c < cmax; ++c) {
        Vec8::add(
            Vec8::load(dst + c * 8),
            Vec8::load(fp8 + static_cast<std::size_t>(sector.scalar_column + c) * 8))
            .store(dst + c * 8);
      }
    }
  }

  for (const auto& term : layout.centers) {
    const double* NEP_RESTRICT cw =
        center_weights + static_cast<std::size_t>(term.weight) * cmax;
    const double* NEP_RESTRICT p_out =
        pull8 + static_cast<std::size_t>(term.output) * cmax * 8;
    double* NEP_RESTRICT csa = csa8 + static_cast<std::size_t>(term.primitive) * 8;
    Vec8 sum = Vec8::load(csa);
    for (int c = 0; c < cmax; ++c) {
      sum = Vec8::fmadd(Vec8::bcast(cw[c]), Vec8::load(p_out + c * 8), sum);
    }
    sum.store(csa);
  }

  for (const auto& blk : layout.soc_blocks) {
    const int dg = 2 * blk.g + 1;
    const int dj = 2 * blk.j + 1;
    const int g_base_c = (blk.g * blk.g) * cmax;
    const int dgc = dg * cmax;
    const int block_elems8 = dg * dj * cmax * 8;
    const double* NEP_RESTRICT pull_sec =
        pull8 + static_cast<std::size_t>(blk.sec_offset) * cmax * 8;

    std::memset(m8, 0, static_cast<std::size_t>(block_elems8) * sizeof(double));
    for (int idx = blk.cg_begin; idx < blk.cg_end; ) {
      const int ba = static_cast<int>(cg_by_ba[idx].ba);
      Vec8 acc[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
      {
        const Vec8 val0 = Vec8::bcast(cg_by_ba[idx].value);
        const double* NEP_RESTRICT src0 =
            pull_sec + static_cast<std::size_t>(cg_by_ba[idx].m) * cmax * 8;
        for (int c = 0; c < cmax; ++c) {
          acc[c] = Vec8::mul(val0, Vec8::load(src0 + c * 8));
        }
        ++idx;
      }
      while (idx < blk.cg_end && static_cast<int>(cg_by_ba[idx].ba) == ba) {
        const Vec8 val = Vec8::bcast(cg_by_ba[idx].value);
        const double* NEP_RESTRICT src =
            pull_sec + static_cast<std::size_t>(cg_by_ba[idx].m) * cmax * 8;
        for (int c = 0; c < cmax; ++c) {
          acc[c] = Vec8::fmadd(val, Vec8::load(src + c * 8), acc[c]);
        }
        ++idx;
      }
      double* NEP_RESTRICT dst = m8 + static_cast<std::size_t>(ba) * cmax * 8;
      for (int c = 0; c < cmax; ++c) {
        acc[c].store(dst + c * 8);
      }
    }

    Vec8 cv_sum[9 * (CMAX_STATIC > 0 ? CMAX_STATIC : 9)];
    {
      const double* NEP_RESTRICT w0 =
          weights + static_cast<std::size_t>(blk.center_path[0]) * cmax;
      const double* NEP_RESTRICT cv0 = cv8 + static_cast<std::size_t>(blk.center_prim_offset[0]) * 8;
      for (int b = 0; b < dj; ++b) {
        const Vec8 cb = Vec8::load(cv0 + b * 8);
        for (int c = 0; c < cmax; ++c) {
          cv_sum[b * cmax + c] = Vec8::mul(Vec8::bcast(w0[c]), cb);
        }
      }
      for (int k = 1; k < blk.center_count; ++k) {
        const double* NEP_RESTRICT wk =
            weights + static_cast<std::size_t>(blk.center_path[k]) * cmax;
        const double* NEP_RESTRICT cv = cv8 + static_cast<std::size_t>(blk.center_prim_offset[k]) * 8;
        for (int b = 0; b < dj; ++b) {
          const Vec8 cb = Vec8::load(cv + b * 8);
          for (int c = 0; c < cmax; ++c) {
            cv_sum[b * cmax + c] = Vec8::fmadd(Vec8::bcast(wk[c]), cb, cv_sum[b * cmax + c]);
          }
        }
      }
    }

    Vec8 md[9 * (CMAX_STATIC > 0 ? CMAX_STATIC : 9)];
    double* NEP_RESTRICT t0_g = nt8 + static_cast<std::size_t>(g_base_c) * 8;
    const double* NEP_RESTRICT d0_g = d0_8 + static_cast<std::size_t>(g_base_c) * 8;
    const int nc = blk.neighbor_count;
    if (nc == 1) {
      const double* NEP_RESTRICT wk0 =
          weights + static_cast<std::size_t>(blk.neighbor_path[0]) * cmax;
      double* NEP_RESTRICT nt_k0 =
          nt8 + (static_cast<std::size_t>(blk.neighbor_prim_offset[0]) * gc + g_base_c) * 8;
      for (int b = 0; b < dj; ++b) {
        const double* NEP_RESTRICT m_row = m8 + static_cast<std::size_t>(b * dgc) * 8;
        double* NEP_RESTRICT nt_row0 = nt_k0 + static_cast<std::size_t>(b) * gc * 8;
        Vec8 acc[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
        for (int c = 0; c < cmax; ++c) acc[c] = Vec8::zero();
        for (int a = 0; a < dg; ++a) {
          const int ac = a * cmax;
          for (int c = 0; c < cmax; ++c) {
            const std::size_t off = static_cast<std::size_t>(ac + c) * 8;
            const Vec8 mv = Vec8::load(m_row + off);
            Vec8::fmadd(cv_sum[b * cmax + c], mv, Vec8::load(t0_g + off)).store(t0_g + off);
            acc[c] = Vec8::fmadd(Vec8::load(d0_g + off), mv, acc[c]);
            Vec8::fmadd(Vec8::bcast(wk0[c]), mv, Vec8::load(nt_row0 + off)).store(nt_row0 + off);
          }
        }
        for (int c = 0; c < cmax; ++c) md[b * cmax + c] = acc[c];
      }
    } else if (nc == 2) {
      const double* NEP_RESTRICT wk0 =
          weights + static_cast<std::size_t>(blk.neighbor_path[0]) * cmax;
      const double* NEP_RESTRICT wk1 =
          weights + static_cast<std::size_t>(blk.neighbor_path[1]) * cmax;
      double* NEP_RESTRICT nt_k0 =
          nt8 + (static_cast<std::size_t>(blk.neighbor_prim_offset[0]) * gc + g_base_c) * 8;
      double* NEP_RESTRICT nt_k1 =
          nt8 + (static_cast<std::size_t>(blk.neighbor_prim_offset[1]) * gc + g_base_c) * 8;
      for (int b = 0; b < dj; ++b) {
        const double* NEP_RESTRICT m_row = m8 + static_cast<std::size_t>(b * dgc) * 8;
        double* NEP_RESTRICT nt_row0 = nt_k0 + static_cast<std::size_t>(b) * gc * 8;
        double* NEP_RESTRICT nt_row1 = nt_k1 + static_cast<std::size_t>(b) * gc * 8;
        Vec8 acc[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
        for (int c = 0; c < cmax; ++c) acc[c] = Vec8::zero();
        for (int a = 0; a < dg; ++a) {
          const int ac = a * cmax;
          for (int c = 0; c < cmax; ++c) {
            const std::size_t off = static_cast<std::size_t>(ac + c) * 8;
            const Vec8 mv = Vec8::load(m_row + off);
            Vec8::fmadd(cv_sum[b * cmax + c], mv, Vec8::load(t0_g + off)).store(t0_g + off);
            acc[c] = Vec8::fmadd(Vec8::load(d0_g + off), mv, acc[c]);
            Vec8::fmadd(Vec8::bcast(wk0[c]), mv, Vec8::load(nt_row0 + off)).store(nt_row0 + off);
            Vec8::fmadd(Vec8::bcast(wk1[c]), mv, Vec8::load(nt_row1 + off)).store(nt_row1 + off);
          }
        }
        for (int c = 0; c < cmax; ++c) md[b * cmax + c] = acc[c];
      }
    } else {
      for (int b = 0; b < dj; ++b) {
        const double* NEP_RESTRICT m_row = m8 + static_cast<std::size_t>(b * dgc) * 8;
        Vec8 acc[CMAX_STATIC > 0 ? CMAX_STATIC : 9];
        for (int c = 0; c < cmax; ++c) acc[c] = Vec8::zero();
        for (int a = 0; a < dg; ++a) {
          const int ac = a * cmax;
          for (int c = 0; c < cmax; ++c) {
            const std::size_t off = static_cast<std::size_t>(ac + c) * 8;
            const Vec8 mv = Vec8::load(m_row + off);
            Vec8::fmadd(cv_sum[b * cmax + c], mv, Vec8::load(t0_g + off)).store(t0_g + off);
            acc[c] = Vec8::fmadd(Vec8::load(d0_g + off), mv, acc[c]);
          }
        }
        for (int c = 0; c < cmax; ++c) md[b * cmax + c] = acc[c];
      }
      for (int k = 0; k < nc; ++k) {
        const double* NEP_RESTRICT wk =
            weights + static_cast<std::size_t>(blk.neighbor_path[k]) * cmax;
        double* NEP_RESTRICT nt_k =
            nt8 + (static_cast<std::size_t>(blk.neighbor_prim_offset[k]) * gc + g_base_c) * 8;
        for (int b = 0; b < dj; ++b) {
          double* NEP_RESTRICT nt_row = nt_k + static_cast<std::size_t>(b) * gc * 8;
          const double* NEP_RESTRICT m_row = m8 + static_cast<std::size_t>(b * dgc) * 8;
          for (int a = 0; a < dg; ++a) {
            const int ac = a * cmax;
            for (int c = 0; c < cmax; ++c) {
              const std::size_t off = static_cast<std::size_t>(ac + c) * 8;
              Vec8::fmadd(Vec8::bcast(wk[c]), Vec8::load(m_row + off), Vec8::load(nt_row + off))
                  .store(nt_row + off);
            }
          }
        }
      }
    }

    for (int k = 0; k < blk.center_count; ++k) {
      const double* NEP_RESTRICT wk =
          weights + static_cast<std::size_t>(blk.center_path[k]) * cmax;
      double* NEP_RESTRICT csa = csa8 + static_cast<std::size_t>(blk.center_prim_offset[k]) * 8;
      for (int b = 0; b < dj; ++b) {
        Vec8 sum = Vec8::load(csa + b * 8);
        for (int c = 0; c < cmax; ++c) {
          sum = Vec8::fmadd(Vec8::bcast(wk[c]), md[b * cmax + c], sum);
        }
        sum.store(csa + b * 8);
      }
    }
  }
}

inline void forward_batch8(
    const Layout& layout,
    const int count,
    const int atoms[8],
    const PrimitiveTable& primitives,
    const double* weights,
    CenterScratch* const scratches[8],
    Batch8Scratch& batch8) {
  const int cmax = layout.channels;
  const int S = layout.spin_components;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int CG = cmax * G;
  const int SCG = S * CG;

  const std::size_t nt8_size = static_cast<std::size_t>(SCG) * 8;
  const std::size_t d0_8_size = static_cast<std::size_t>(CG) * 8;
  const std::size_t mom8_size = static_cast<std::size_t>(cmax) * layout.components * 8;
  const std::size_t cv8_size = static_cast<std::size_t>(S) * 8;
  const std::size_t q8_size = static_cast<std::size_t>(layout.dimension) * 8;
  if (batch8.nt8.size() < nt8_size) batch8.nt8.resize(nt8_size);
  if (batch8.d0_8.size() < d0_8_size) batch8.d0_8.resize(d0_8_size);
  if (batch8.moments8.size() < mom8_size) batch8.moments8.resize(mom8_size);
  if (batch8.cv8.size() < cv8_size) batch8.cv8.resize(cv8_size);
  zero_doubles(batch8.q8, q8_size);

  const double* nt_ptrs[8];
  const double* cv_ptrs[8];
  for (int b = 0; b < count; ++b) {
    nt_ptrs[b] = scratches[b]->neighbor_tensor.data();
    cv_ptrs[b] = primitives.val.data() + static_cast<std::size_t>(atoms[b]) * S;
  }
  transpose_pack8(nt_ptrs, count, SCG, batch8.nt8.data());
  transpose_pack8(cv_ptrs, count, S, batch8.cv8.data());
  std::copy_n(batch8.nt8.data(), d0_8_size, batch8.d0_8.data());

  int column = 0;
  for (std::size_t p = 1; p < layout.primitives.size(); ++p) {
    if (layout.primitives[p].l == 0) {
      std::copy_n(
          batch8.cv8.data() + static_cast<std::size_t>(layout.primitives[p].offset) * 8,
          8,
          batch8.q8.data() + static_cast<std::size_t>(column++) * 8);
    }
  }

  const double* center_weights = weights + static_cast<std::size_t>(layout.path_count) * cmax;
  if (!layout.soc) {
    nosoc_forward_batch8(
        layout, batch8.cv8.data(), weights, center_weights,
        batch8.nt8.data(), batch8.moments8.data(), batch8.q8.data());
    return;
  }

  const std::size_t m8_size = static_cast<std::size_t>(81) * cmax * 8;
  if (batch8.m8.size() < m8_size) batch8.m8.resize(m8_size);
  zero_doubles(batch8.moments8, mom8_size);
  switch (cmax) {
    case 1:
      soc_forward_batch8_impl<1>(
          layout, cmax, batch8.cv8.data(), weights, center_weights,
          batch8.nt8.data(), batch8.m8.data(), batch8.moments8.data(), batch8.q8.data());
      break;
    case 2:
      soc_forward_batch8_impl<2>(
          layout, cmax, batch8.cv8.data(), weights, center_weights,
          batch8.nt8.data(), batch8.m8.data(), batch8.moments8.data(), batch8.q8.data());
      break;
    case 3:
      soc_forward_batch8_impl<3>(
          layout, cmax, batch8.cv8.data(), weights, center_weights,
          batch8.nt8.data(), batch8.m8.data(), batch8.moments8.data(), batch8.q8.data());
      break;
    case 4:
      soc_forward_batch8_impl<4>(
          layout, cmax, batch8.cv8.data(), weights, center_weights,
          batch8.nt8.data(), batch8.m8.data(), batch8.moments8.data(), batch8.q8.data());
      break;
    default:
      soc_forward_batch8_impl<0>(
          layout, cmax, batch8.cv8.data(), weights, center_weights,
          batch8.nt8.data(), batch8.m8.data(), batch8.moments8.data(), batch8.q8.data());
      break;
  }
}

inline void gradients_batch8(
    const Layout& layout,
    const int count,
    const int atoms[8],
    const PrimitiveTable& primitives,
    const double* weights,
    Batch8Scratch& batch8,
    CenterScratch* const scratches[8],
    double center_gradients[8][3]) {
  const int cmax = layout.channels;
  const int S = layout.spin_components;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int CG = cmax * G;
  const int SCG = S * CG;
  const std::size_t nt8_size = static_cast<std::size_t>(SCG) * 8;
  const std::size_t csa8_size = static_cast<std::size_t>(S) * 8;
  zero_doubles(batch8.csa8, csa8_size);

  int column = 0;
  for (std::size_t p = 1; p < layout.primitives.size(); ++p) {
    if (layout.primitives[p].l == 0) {
      double* NEP_RESTRICT dst =
          batch8.csa8.data() + static_cast<std::size_t>(layout.primitives[p].offset) * 8;
      const double* NEP_RESTRICT src =
          batch8.fp8.data() + static_cast<std::size_t>(column++) * 8;
      Vec8::add(Vec8::load(dst), Vec8::load(src)).store(dst);
    }
  }

  const double* center_weights = weights + static_cast<std::size_t>(layout.path_count) * cmax;
  if (!layout.soc) {
    std::memset(batch8.nt8.data(), 0, static_cast<std::size_t>(CG) * 8 * sizeof(double));
    nosoc_gradients_batch8(
        layout, batch8.cv8.data(), weights, center_weights,
        batch8.fp8.data(), batch8.moments8.data(), batch8.d0_8.data(),
        batch8.nt8.data(), batch8.csa8.data());
  } else {
    const std::size_t pull8_size = static_cast<std::size_t>(cmax) * layout.components * 8;
    if (batch8.pull8.size() < pull8_size) batch8.pull8.resize(pull8_size);
    zero_doubles(batch8.nt8, nt8_size);
    switch (cmax) {
      case 1:
        soc_gradients_batch8_impl<1>(
            layout, cmax, batch8.cv8.data(), weights, center_weights,
            batch8.fp8.data(), batch8.moments8.data(), batch8.d0_8.data(),
            batch8.pull8.data(), batch8.m8.data(), batch8.nt8.data(), batch8.csa8.data());
        break;
      case 2:
        soc_gradients_batch8_impl<2>(
            layout, cmax, batch8.cv8.data(), weights, center_weights,
            batch8.fp8.data(), batch8.moments8.data(), batch8.d0_8.data(),
            batch8.pull8.data(), batch8.m8.data(), batch8.nt8.data(), batch8.csa8.data());
        break;
      case 3:
        soc_gradients_batch8_impl<3>(
            layout, cmax, batch8.cv8.data(), weights, center_weights,
            batch8.fp8.data(), batch8.moments8.data(), batch8.d0_8.data(),
            batch8.pull8.data(), batch8.m8.data(), batch8.nt8.data(), batch8.csa8.data());
        break;
      case 4:
        soc_gradients_batch8_impl<4>(
            layout, cmax, batch8.cv8.data(), weights, center_weights,
            batch8.fp8.data(), batch8.moments8.data(), batch8.d0_8.data(),
            batch8.pull8.data(), batch8.m8.data(), batch8.nt8.data(), batch8.csa8.data());
        break;
      default:
        soc_gradients_batch8_impl<0>(
            layout, cmax, batch8.cv8.data(), weights, center_weights,
            batch8.fp8.data(), batch8.moments8.data(), batch8.d0_8.data(),
            batch8.pull8.data(), batch8.m8.data(), batch8.nt8.data(), batch8.csa8.data());
        break;
    }
  }

  // Unpack NT8_adj back into per-atom scratch.neighbor_tensor.
  double* nt_dst[8];
  for (int b = 0; b < count; ++b) {
    nt_dst[b] = scratches[b]->neighbor_tensor.data();
  }
  transpose_unpack8(batch8.nt8.data(), count, SCG, nt_dst);

  // Contract csa8[S][8] with per-atom primitives.dx/dy/dz.
  for (int b = 0; b < count; ++b) {
    const std::size_t off = static_cast<std::size_t>(atoms[b]) * S;
    const double* NEP_RESTRICT dx = primitives.dx.data() + off;
    const double* NEP_RESTRICT dy = primitives.dy.data() + off;
    const double* NEP_RESTRICT dz = primitives.dz.data() + off;
    double cg0 = 0.0, cg1 = 0.0, cg2 = 0.0;
    for (int a = 0; a < S; ++a) {
      const double adj = batch8.csa8[static_cast<std::size_t>(a) * 8 + b];
      cg0 += adj * dx[a];
      cg1 += adj * dy[a];
      cg2 += adj * dz[a];
    }
    center_gradients[b][0] = cg0;
    center_gradients[b][1] = cg1;
    center_gradients[b][2] = cg2;
  }
}

inline void gradients_edges_from_nt(
    const Layout& layout,
    const PrimitiveTable& primitives,
    const std::vector<Edge>& edges,
    CenterScratch& scratch) {
  const int cmax = layout.channels;
  const int S = layout.spin_components;
  const int G = (layout.lmax + 1) * (layout.lmax + 1);
  const int CG = cmax * G;
  const int E = static_cast<int>(edges.size());
  scratch.edge_gradients.clear();
  if (E == 0) {
    return;
  }

  scratch.edge_gradients.resize(static_cast<std::size_t>(E));
  const double* NEP_RESTRICT T = scratch.neighbor_tensor.data();

  // L = 0 fast path: G == 1, angular derivatives are identically zero.
  // T has layout [S, cmax] for both NoSOC and SOC.
  if (G == 1) {
    const double y0 = 0.99999999999999944;
    for (int e = 0; e < E; ++e) {
      const auto& edge = edges[static_cast<std::size_t>(e)];
      const std::size_t n_off = static_cast<std::size_t>(edge.neighbor) * S;
      const double* NEP_RESTRICT n_val = primitives.val.data() + n_off;
      const double* NEP_RESTRICT n_dx = primitives.dx.data() + n_off;
      const double* NEP_RESTRICT n_dy = primitives.dy.data() + n_off;
      const double* NEP_RESTRICT n_dz = primitives.dz.data() + n_off;
      double radial = 0.0;
      for (int c = 0; c < cmax; ++c) {
        radial += edge.derivatives[c] * T[c];
      }
      double ns0 = 0.0, ns1 = 0.0, ns2 = 0.0;
      for (int a = 1; a < S; ++a) {
        const double* NEP_RESTRICT ta = T + static_cast<std::size_t>(a) * cmax;
        double sw_a = 0.0;
        double dw_a = 0.0;
        for (int c = 0; c < cmax; ++c) {
          const double tv = ta[c];
          sw_a += edge.weights[c] * tv;
          dw_a += edge.derivatives[c] * tv;
        }
        radial += n_val[a] * dw_a;
        const double s_coeff = sw_a * y0;
        ns0 += s_coeff * n_dx[a];
        ns1 += s_coeff * n_dy[a];
        ns2 += s_coeff * n_dz[a];
      }
      radial *= y0;
      const double scale = radial / edge.distance;
      auto& grad = scratch.edge_gradients[static_cast<std::size_t>(e)];
      grad.neighbor = edge.neighbor;
      grad.displacement[0] = edge.displacement[0];
      grad.displacement[1] = edge.displacement[1];
      grad.displacement[2] = edge.displacement[2];
      grad.position[0] = scale * edge.displacement[0];
      grad.position[1] = scale * edge.displacement[1];
      grad.position[2] = scale * edge.displacement[2];
      grad.neighbor_spin[0] = ns0;
      grad.neighbor_spin[1] = ns1;
      grad.neighbor_spin[2] = ns2;
    }
    return;
  }

  // Order-2 backward GEMMs on T[S, CG]:
  // 1) SW[E, S] = edge_wy[E, CG] * T[S, CG]^T  (direct neighbor spin weights, 9x smaller than P!)
  // 2) Z[E, CG] = edge_phi[E, S] * T[S, CG]    (feeds both Q[g] and radial directly!)
  scratch.p_tile.resize(static_cast<std::size_t>(E) * S);
  scratch.q_tile.resize(static_cast<std::size_t>(E) * CG);
  double* NEP_RESTRICT sw_mat = scratch.p_tile.data();
  double* NEP_RESTRICT z_mat = scratch.q_tile.data();

#if defined(NEP_ADAPTERS_CPU_USE_CBLAS)
  if (static_cast<std::int64_t>(E) * S * CG >= 2048) {
    cblas_dgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        E, S, CG, 1.0,
        scratch.edge_wy.data(), CG,
        T, CG,
        0.0, sw_mat, S);
    cblas_dgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        E, CG, S, 1.0,
        scratch.edge_phi.data(), S,
        T, CG,
        0.0, z_mat, CG);
  } else
#endif
  {
    scratch.t_transposed.resize(static_cast<std::size_t>(CG) * S);
    double* NEP_RESTRICT T_t = scratch.t_transposed.data();
    for (int a = 0; a < S; ++a) {
      const double* NEP_RESTRICT src = T + static_cast<std::size_t>(a) * CG;
      for (int idx = 0; idx < CG; ++idx) {
        T_t[static_cast<std::size_t>(idx) * S + a] = src[idx];
      }
    }
    small_gemm_nn(E, S, CG, scratch.edge_wy.data(), T_t, sw_mat);
    small_gemm_nn(E, CG, S, scratch.edge_phi.data(), T, z_mat);
  }

  if (!use_c_inner_layout(layout)) {
    for (int e = 0; e < E; ++e) {
      const auto& edge = edges[static_cast<std::size_t>(e)];
      const std::size_t n_off = static_cast<std::size_t>(edge.neighbor) * S;
      const double* NEP_RESTRICT n_dx = primitives.dx.data() + n_off;
      const double* NEP_RESTRICT n_dy = primitives.dy.data() + n_off;
      const double* NEP_RESTRICT n_dz = primitives.dz.data() + n_off;
      const double* NEP_RESTRICT sw = sw_mat + static_cast<std::size_t>(e) * S;
      double ns0 = 0.0, ns1 = 0.0, ns2 = 0.0;
      for (int a = 1; a < S; ++a) {
        const double sc = sw[a];
        ns0 += sc * n_dx[a];
        ns1 += sc * n_dy[a];
        ns2 += sc * n_dz[a];
      }

      const std::size_t g_off = static_cast<std::size_t>(e) * G;
      const double* NEP_RESTRICT y_row = scratch.edge_y.data() + g_off;
      const double* NEP_RESTRICT yx = scratch.edge_yx.data() + g_off;
      const double* NEP_RESTRICT yy = scratch.edge_yy.data() + g_off;
      const double* NEP_RESTRICT yz = scratch.edge_yz.data() + g_off;
      const double* NEP_RESTRICT z_row = z_mat + static_cast<std::size_t>(e) * CG;

      double radial = 0.0, ang0 = 0.0, ang1 = 0.0, ang2 = 0.0;
#if defined(__AVX512F__)
      if (G == 25) {
        // Hold q[0..24] and r[0..24] entirely in 6 ZMM + 2 scalar registers across all c!
        const double wc0 = edge.weights[0];
        const double dw0 = edge.derivatives[0];
        const __m512d vw0 = _mm512_set1_pd(wc0);
        const __m512d vdw0 = _mm512_set1_pd(dw0);
        const __m512d z0_0 = _mm512_loadu_pd(z_row + 0);
        const __m512d z0_1 = _mm512_loadu_pd(z_row + 8);
        const __m512d z0_2 = _mm512_loadu_pd(z_row + 16);
        const double z0_s = z_row[24];
        __m512d q0 = _mm512_mul_pd(vw0, z0_0), r0 = _mm512_mul_pd(vdw0, z0_0);
        __m512d q1 = _mm512_mul_pd(vw0, z0_1), r1 = _mm512_mul_pd(vdw0, z0_1);
        __m512d q2 = _mm512_mul_pd(vw0, z0_2), r2 = _mm512_mul_pd(vdw0, z0_2);
        double qs = wc0 * z0_s, rs = dw0 * z0_s;
        for (int c = 1; c < cmax; ++c) {
          const double* NEP_RESTRICT zc = z_row + c * 25;
          const double wc = edge.weights[c];
          const double dw = edge.derivatives[c];
          const __m512d vw = _mm512_set1_pd(wc);
          const __m512d vdw = _mm512_set1_pd(dw);
          const __m512d v0 = _mm512_loadu_pd(zc + 0);
          const __m512d v1 = _mm512_loadu_pd(zc + 8);
          const __m512d v2 = _mm512_loadu_pd(zc + 16);
          const double vs = zc[24];
          q0 = _mm512_fmadd_pd(vw, v0, q0); r0 = _mm512_fmadd_pd(vdw, v0, r0);
          q1 = _mm512_fmadd_pd(vw, v1, q1); r1 = _mm512_fmadd_pd(vdw, v1, r1);
          q2 = _mm512_fmadd_pd(vw, v2, q2); r2 = _mm512_fmadd_pd(vdw, v2, r2);
          qs += wc * vs; rs += dw * vs;
        }
        __m512d vr = _mm512_mul_pd(r0, _mm512_loadu_pd(y_row + 0));
        vr = _mm512_fmadd_pd(r1, _mm512_loadu_pd(y_row + 8), vr);
        vr = _mm512_fmadd_pd(r2, _mm512_loadu_pd(y_row + 16), vr);
        radial = _mm512_reduce_add_pd(vr) + rs * y_row[24];

        __m512d va0 = _mm512_mul_pd(q0, _mm512_loadu_pd(yx + 0));
        va0 = _mm512_fmadd_pd(q1, _mm512_loadu_pd(yx + 8), va0);
        va0 = _mm512_fmadd_pd(q2, _mm512_loadu_pd(yx + 16), va0);
        ang0 = _mm512_reduce_add_pd(va0) + qs * yx[24];

        __m512d va1 = _mm512_mul_pd(q0, _mm512_loadu_pd(yy + 0));
        va1 = _mm512_fmadd_pd(q1, _mm512_loadu_pd(yy + 8), va1);
        va1 = _mm512_fmadd_pd(q2, _mm512_loadu_pd(yy + 16), va1);
        ang1 = _mm512_reduce_add_pd(va1) + qs * yy[24];

        __m512d va2 = _mm512_mul_pd(q0, _mm512_loadu_pd(yz + 0));
        va2 = _mm512_fmadd_pd(q1, _mm512_loadu_pd(yz + 8), va2);
        va2 = _mm512_fmadd_pd(q2, _mm512_loadu_pd(yz + 16), va2);
        ang2 = _mm512_reduce_add_pd(va2) + qs * yz[24];
      } else
#endif
      {
        double q_g[25];
        double r_g[25];
        {
          const double wc0 = edge.weights[0];
          const double dw0 = edge.derivatives[0];
          for (int g = 0; g < G; ++g) {
            const double zv = z_row[g];
            q_g[g] = wc0 * zv;
            r_g[g] = dw0 * zv;
          }
        }
        for (int c = 1; c < cmax; ++c) {
          const double* NEP_RESTRICT zc = z_row + c * G;
          const double wc = edge.weights[c];
          const double dw = edge.derivatives[c];
          for (int g = 0; g < G; ++g) {
            const double zv = zc[g];
            q_g[g] += wc * zv;
            r_g[g] += dw * zv;
          }
        }
        for (int g = 0; g < G; ++g) {
          const double qg = q_g[g];
          radial += y_row[g] * r_g[g];
          ang0 += qg * yx[g];
          ang1 += qg * yy[g];
          ang2 += qg * yz[g];
        }
      }

      const double* NEP_RESTRICT eu = scratch.edge_u.data() + static_cast<std::size_t>(e) * 4;
      const double inv_d = eu[0];
      const double u0 = eu[1];
      const double u1 = eu[2];
      const double u2 = eu[3];
      const double longitudinal = ang0 * u0 + ang1 * u1 + ang2 * u2;

      auto& grad = scratch.edge_gradients[static_cast<std::size_t>(e)];
      grad.neighbor = edge.neighbor;
      grad.displacement[0] = edge.displacement[0];
      grad.displacement[1] = edge.displacement[1];
      grad.displacement[2] = edge.displacement[2];
      grad.position[0] = radial * u0 + (ang0 - longitudinal * u0) * inv_d;
      grad.position[1] = radial * u1 + (ang1 - longitudinal * u1) * inv_d;
      grad.position[2] = radial * u2 + (ang2 - longitudinal * u2) * inv_d;
      grad.neighbor_spin[0] = ns0;
      grad.neighbor_spin[1] = ns1;
      grad.neighbor_spin[2] = ns2;
    }
  } else {
#if defined(__AVX512F__)
    const __m512i idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
#endif
    for (int e = 0; e < E; ++e) {
      const auto& edge = edges[static_cast<std::size_t>(e)];
      const std::size_t n_off = static_cast<std::size_t>(edge.neighbor) * S;
      const double* NEP_RESTRICT n_dx = primitives.dx.data() + n_off;
      const double* NEP_RESTRICT n_dy = primitives.dy.data() + n_off;
      const double* NEP_RESTRICT n_dz = primitives.dz.data() + n_off;
      const double* NEP_RESTRICT sw = sw_mat + static_cast<std::size_t>(e) * S;
      double ns0 = 0.0, ns1 = 0.0, ns2 = 0.0;
      for (int a = 1; a < S; ++a) {
        const double sc = sw[a];
        ns0 += sc * n_dx[a];
        ns1 += sc * n_dy[a];
        ns2 += sc * n_dz[a];
      }

      const std::size_t g_off = static_cast<std::size_t>(e) * G;
      const double* NEP_RESTRICT y_row = scratch.edge_y.data() + g_off;
      const double* NEP_RESTRICT yx = scratch.edge_yx.data() + g_off;
      const double* NEP_RESTRICT yy = scratch.edge_yy.data() + g_off;
      const double* NEP_RESTRICT yz = scratch.edge_yz.data() + g_off;
      const double* NEP_RESTRICT z_row = z_mat + static_cast<std::size_t>(e) * CG;

      double radial = 0.0, ang0 = 0.0, ang1 = 0.0, ang2 = 0.0;
      if (cmax == 2) {
        const double w0 = edge.weights[0], w1 = edge.weights[1];
        const double dw0 = edge.derivatives[0], dw1 = edge.derivatives[1];
#if defined(__AVX512F__)
        if (G == 25) {
          const __m512d vw0 = _mm512_set1_pd(w0), vw1 = _mm512_set1_pd(w1);
          const __m512d vdw0 = _mm512_set1_pd(dw0), vdw1 = _mm512_set1_pd(dw1);
          __m512d vr = _mm512_setzero_pd();
          __m512d va0 = _mm512_setzero_pd(), va1 = _mm512_setzero_pd(), va2 = _mm512_setzero_pd();
          for (int g = 0; g < 24; g += 8) {
            const __m512d lo = _mm512_loadu_pd(z_row + g * 2);
            const __m512d hi = _mm512_loadu_pd(z_row + g * 2 + 8);
            const __m512d z0 = _mm512_permutex2var_pd(lo, idx_even, hi);
            const __m512d z1 = _mm512_permutex2var_pd(lo, idx_odd, hi);
            const __m512d qv = _mm512_fmadd_pd(vw1, z1, _mm512_mul_pd(vw0, z0));
            const __m512d rv = _mm512_fmadd_pd(vdw1, z1, _mm512_mul_pd(vdw0, z0));
            vr = _mm512_fmadd_pd(rv, _mm512_loadu_pd(y_row + g), vr);
            va0 = _mm512_fmadd_pd(qv, _mm512_loadu_pd(yx + g), va0);
            va1 = _mm512_fmadd_pd(qv, _mm512_loadu_pd(yy + g), va1);
            va2 = _mm512_fmadd_pd(qv, _mm512_loadu_pd(yz + g), va2);
          }
          const double z0_s = z_row[48], z1_s = z_row[49];
          const double q_s = w0 * z0_s + w1 * z1_s;
          const double r_s = dw0 * z0_s + dw1 * z1_s;
          radial = _mm512_reduce_add_pd(vr) + y_row[24] * r_s;
          ang0 = _mm512_reduce_add_pd(va0) + q_s * yx[24];
          ang1 = _mm512_reduce_add_pd(va1) + q_s * yy[24];
          ang2 = _mm512_reduce_add_pd(va2) + q_s * yz[24];
        } else
#endif
        {
          for (int g = 0; g < G; ++g) {
            const double z0 = z_row[g * 2 + 0];
            const double z1 = z_row[g * 2 + 1];
            const double qg = w0 * z0 + w1 * z1;
            const double rg = dw0 * z0 + dw1 * z1;
            radial += y_row[g] * rg;
            ang0 += qg * yx[g];
            ang1 += qg * yy[g];
            ang2 += qg * yz[g];
          }
        }
      } else if (cmax == 3) {
        const double w0 = edge.weights[0], w1 = edge.weights[1], w2 = edge.weights[2];
        const double dw0 = edge.derivatives[0], dw1 = edge.derivatives[1], dw2 = edge.derivatives[2];
        for (int g = 0; g < G; ++g) {
          const double z0 = z_row[g * 3 + 0];
          const double z1 = z_row[g * 3 + 1];
          const double z2 = z_row[g * 3 + 2];
          const double qg = w0 * z0 + w1 * z1 + w2 * z2;
          const double rg = dw0 * z0 + dw1 * z1 + dw2 * z2;
          radial += y_row[g] * rg;
          ang0 += qg * yx[g];
          ang1 += qg * yy[g];
          ang2 += qg * yz[g];
        }
      } else {
#if defined(__AVX512F__)
        if (cmax == 9) {
          // Distribute sum over g first into 4 ZMM + 4 scalar channel accumulators,
          // then contract with edge.weights / edge.derivatives once (only 4 reduce_add/edge!).
          __m512d vr = _mm512_setzero_pd();
          __m512d vx = _mm512_setzero_pd(), vy = _mm512_setzero_pd(), vz = _mm512_setzero_pd();
          double sr = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
          for (int g = 0; g < G; ++g) {
            const double* NEP_RESTRICT zg = z_row + g * 9;
            const __m512d vzg = _mm512_loadu_pd(zg);
            const double z8 = zg[8];
            const double yg = y_row[g], xg = yx[g], yyg = yy[g], zgg = yz[g];
            vr = _mm512_fmadd_pd(_mm512_set1_pd(yg), vzg, vr);
            vx = _mm512_fmadd_pd(_mm512_set1_pd(xg), vzg, vx);
            vy = _mm512_fmadd_pd(_mm512_set1_pd(yyg), vzg, vy);
            vz = _mm512_fmadd_pd(_mm512_set1_pd(zgg), vzg, vz);
            sr += yg * z8;
            sx += xg * z8;
            sy += yyg * z8;
            sz += zgg * z8;
          }
          const __m512d vw = _mm512_loadu_pd(edge.weights);
          const __m512d vdw = _mm512_loadu_pd(edge.derivatives);
          radial = _mm512_reduce_add_pd(_mm512_mul_pd(vdw, vr)) + edge.derivatives[8] * sr;
          ang0 = _mm512_reduce_add_pd(_mm512_mul_pd(vw, vx)) + edge.weights[8] * sx;
          ang1 = _mm512_reduce_add_pd(_mm512_mul_pd(vw, vy)) + edge.weights[8] * sy;
          ang2 = _mm512_reduce_add_pd(_mm512_mul_pd(vw, vz)) + edge.weights[8] * sz;
        } else
#endif
        {
          for (int g = 0; g < G; ++g) {
            const double* NEP_RESTRICT zg = z_row + g * cmax;
            double qg = 0.0, rg = 0.0;
            for (int c = 0; c < cmax; ++c) {
              const double zv = zg[c];
              qg += edge.weights[c] * zv;
              rg += edge.derivatives[c] * zv;
            }
            radial += y_row[g] * rg;
            ang0 += qg * yx[g];
            ang1 += qg * yy[g];
            ang2 += qg * yz[g];
          }
        }
      }

      const double* NEP_RESTRICT eu = scratch.edge_u.data() + static_cast<std::size_t>(e) * 4;
      const double inv_d = eu[0];
      const double u0 = eu[1];
      const double u1 = eu[2];
      const double u2 = eu[3];
      const double longitudinal = ang0 * u0 + ang1 * u1 + ang2 * u2;

      auto& grad = scratch.edge_gradients[static_cast<std::size_t>(e)];
      grad.neighbor = edge.neighbor;
      grad.displacement[0] = edge.displacement[0];
      grad.displacement[1] = edge.displacement[1];
      grad.displacement[2] = edge.displacement[2];
      grad.position[0] = radial * u0 + (ang0 - longitudinal * u0) * inv_d;
      grad.position[1] = radial * u1 + (ang1 - longitudinal * u1) * inv_d;
      grad.position[2] = radial * u2 + (ang2 - longitudinal * u2) * inv_d;
      grad.neighbor_spin[0] = ns0;
      grad.neighbor_spin[1] = ns1;
      grad.neighbor_spin[2] = ns2;
    }
  }
}

}  // namespace nep_adapters::cpu_spin
