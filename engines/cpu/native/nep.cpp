/*
    Copyright 2022 Zheyong Fan, Junjie Wang, Eric Lindgren
    This file is part of NEP_CPU.
    NEP_CPU is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    NEP_CPU is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.
    You should have received a copy of the GNU General Public License
    along with NEP_CPU.  If not, see <http://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
A CPU implementation of the neuroevolution potential (NEP)
Ref: Zheyong Fan et al., Neuroevolution machine learning potentials:
Combining high accuracy and low cost in atomistic simulations and application to
heat transport, Phys. Rev. B. 104, 104309 (2021).
------------------------------------------------------------------------------*/

#include "nep_adapters/detail/model_file.hpp"

#include "nep.h"
#include "dftd3para.h"
#include "nep_utilities.h"
#include "neighbor_nep.h"
#include "spin_density_cpu.hpp"

#ifndef NEP_RESTRICT
#if defined(_MSC_VER)
#define NEP_RESTRICT __restrict
#elif defined(__clang__) || defined(__GNUC__)
#define NEP_RESTRICT __restrict__
#else
#define NEP_RESTRICT
#endif
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <unordered_set>
#include <vector>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#if defined(NEP_ADAPTERS_CPU_USE_CBLAS)
#if defined(NEP_ADAPTERS_CPU_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace
{

using NepPhaseClock = std::chrono::steady_clock;

struct NepPhaseTotals {
  long long calls = 0;
  long long active_atoms = 0;
  long long centers = 0;
  long long neighbors = 0;
  double setup = 0.0;
  double neighbor = 0.0;
  double cache = 0.0;
  double table = 0.0;
  double descriptor = 0.0;
  double descriptor_core = 0.0;
  double ann = 0.0;
  double scratch = 0.0;
  double radial = 0.0;
  double angular = 0.0;
  double force_fused = 0.0;
  double reduce = 0.0;
  double zbl = 0.0;
  double spin_setup = 0.0;
  double spin_edges = 0.0;
  double spin_unpack = 0.0;
  double spin_merge = 0.0;
  double spin_contract = 0.0;
  double spin_chiral = 0.0;
  double spin_copy = 0.0;
  double spin_ann = 0.0;
  double spin_gradient = 0.0;
  double spin_gradient_nonchiral = 0.0;
  double spin_gradient_chiral = 0.0;
};

struct NepPhaseTimerState {
  NepPhaseTotals batch;
  NepPhaseTotals lammps;

  ~NepPhaseTimerState()
  {
    print("batch", batch);
    print("lammps", lammps);
  }

  static void print(const char* mode, const NepPhaseTotals& totals)
  {
    if (totals.calls == 0) {
      return;
    }
    const double total =
      totals.setup + totals.neighbor + totals.cache + totals.table + totals.descriptor +
      totals.scratch + totals.radial + totals.angular + totals.force_fused + totals.reduce +
      totals.zbl +
      totals.spin_setup + totals.spin_edges + totals.spin_unpack + totals.spin_merge +
      totals.spin_contract + totals.spin_chiral + totals.spin_copy + totals.spin_ann +
      totals.spin_gradient;
    std::cerr << "{\"phase_timer\":\"nep_cpu\","
              << "\"mode\":\"" << mode << "\","
              << "\"calls\":" << totals.calls << ','
              << "\"active_atoms\":" << totals.active_atoms << ','
              << "\"centers\":" << totals.centers << ','
              << "\"neighbors\":" << totals.neighbors << ','
              << "\"total_seconds\":" << total << ','
              << "\"phase_seconds\":{"
              << "\"setup\":" << totals.setup << ','
              << "\"neighbor\":" << totals.neighbor << ','
              << "\"cache\":" << totals.cache << ','
              << "\"table\":" << totals.table << ','
              << "\"descriptor\":" << totals.descriptor << ','
              << "\"descriptor_core\":" << totals.descriptor_core << ','
              << "\"ann\":" << totals.ann << ','
              << "\"scratch\":" << totals.scratch << ','
              << "\"radial\":" << totals.radial << ','
              << "\"angular\":" << totals.angular << ','
              << "\"force_fused\":" << totals.force_fused << ','
              << "\"reduce\":" << totals.reduce << ','
              << "\"zbl\":" << totals.zbl << ','
              << "\"spin_setup\":" << totals.spin_setup << ','
              << "\"spin_edges\":" << totals.spin_edges << ','
              << "\"spin_unpack\":" << totals.spin_unpack << ','
              << "\"spin_merge\":" << totals.spin_merge << ','
              << "\"spin_contract\":" << totals.spin_contract << ','
              << "\"spin_chiral\":" << totals.spin_chiral << ','
              << "\"spin_copy\":" << totals.spin_copy << ','
              << "\"spin_ann\":" << totals.spin_ann << ','
              << "\"spin_gradient\":" << totals.spin_gradient << ','
              << "\"spin_gradient_nonchiral\":" << totals.spin_gradient_nonchiral << ','
              << "\"spin_gradient_chiral\":" << totals.spin_gradient_chiral
              << "}}\n";
  }
};

NepPhaseTimerState& nep_phase_timer_state()
{
  static NepPhaseTimerState state;
  return state;
}

bool nep_phase_timer_enabled()
{
  const char* value = std::getenv("NEP_CPU_PHASE_TIMER");
  return value != nullptr && value[0] != '\0' && !(value[0] == '0' && value[1] == '\0');
}

int effective_lammps_openmp_threads()
{
#if defined(_OPENMP)
  int threads = omp_get_max_threads();
#if _OPENMP >= 200805
  const int limit = omp_get_thread_limit();
  if (limit > 0 && limit < threads) {
    threads = limit;
  }
#endif
  if (omp_in_parallel()) {
#if _OPENMP >= 200805
    if (omp_get_active_level() >= omp_get_max_active_levels()) {
      return 1;
    }
#else
    if (!omp_get_nested()) {
      return 1;
    }
#endif
  }
  return std::max(1, threads);
#else
  return 1;
#endif
}

double nep_phase_elapsed(NepPhaseClock::time_point& mark)
{
  const auto now = NepPhaseClock::now();
  const double seconds = std::chrono::duration<double>(now - mark).count();
  mark = now;
  return seconds;
}

void cache_type_pair_constants(NEP::ParaMB& paramb, const NEP::ZBL& zbl)
{
  const std::size_t num_types = paramb.num_types;
  const std::size_t num_types_sq = paramb.num_types_sq;
  paramb.rc_radial_pair.resize(num_types_sq);
  paramb.rcinv_radial_pair.resize(num_types_sq);
  paramb.rc_angular_pair.resize(num_types_sq);
  paramb.rcinv_angular_pair.resize(num_types_sq);
  paramb.zbl_zizj_pair.resize(num_types_sq);
  paramb.zbl_a_inv_pair.resize(num_types_sq);
  paramb.zbl_rc_inner_pair.resize(num_types_sq);
  paramb.zbl_rc_outer_pair.resize(num_types_sq);

  std::vector<double> z_pow(num_types);
  for (std::size_t t = 0; t < num_types; ++t) {
    z_pow[t] = pow(double(paramb.atomic_numbers[t] + 1), 0.23);
  }

  for (std::size_t t1 = 0; t1 < num_types; ++t1) {
    const int zi = paramb.atomic_numbers[t1] + 1;
    for (std::size_t t2 = 0; t2 < num_types; ++t2) {
      const std::size_t t12 = t1 * num_types + t2;
      const int zj = paramb.atomic_numbers[t2] + 1;

      const double rc_radial = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5;
      const double rc_angular = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5;
      paramb.rc_radial_pair[t12] = rc_radial;
      paramb.rcinv_radial_pair[t12] = 1.0 / rc_radial;
      paramb.rc_angular_pair[t12] = rc_angular;
      paramb.rcinv_angular_pair[t12] = 1.0 / rc_angular;

      paramb.zbl_zizj_pair[t12] = K_C_SP * zi * zj;
      paramb.zbl_a_inv_pair[t12] = (z_pow[t1] + z_pow[t2]) * 2.134563;

      double rc_inner = zbl.rc_inner;
      double rc_outer = zbl.rc_outer;
      if (zbl.flexibled) {
        const std::size_t low = std::min(t1, t2);
        const std::size_t high = std::max(t1, t2);
        const std::size_t pair =
          low * num_types - low * (low - 1) / 2 + (high - low);
        rc_inner = zbl.para[10 * pair];
        rc_outer = zbl.para[10 * pair + 1];
      } else if (paramb.use_typewise_cutoff_zbl) {
        rc_outer = std::min(
          (COVALENT_RADIUS[zi - 1] + COVALENT_RADIUS[zj - 1]) * paramb.typewise_cutoff_zbl_factor,
          rc_outer);
        rc_inner = 0.0;
      }
      paramb.zbl_rc_inner_pair[t12] = rc_inner;
      paramb.zbl_rc_outer_pair[t12] = rc_outer;
      paramb.zbl_rc_outer_max =
        std::max(paramb.zbl_rc_outer_max, rc_outer);
    }
  }

  if (paramb.spin_mode > 0) {
    paramb.spin_cutoff_pair.resize(num_types_sq);
    paramb.spin_cutoff_inv_pair.resize(num_types_sq);
    paramb.spin_cutoff_sq_pair.resize(num_types_sq);
    for (std::size_t t1 = 0; t1 < num_types; ++t1) {
      for (std::size_t t2 = 0; t2 < num_types; ++t2) {
        const std::size_t t12 = t1 * num_types + t2;
        const double rc = paramb.spin_cutoff_by_type.empty()
          ? paramb.spin_cutoff_radial
          : 0.5 * (paramb.spin_cutoff_by_type[t1] + paramb.spin_cutoff_by_type[t2]);
        paramb.spin_cutoff_pair[t12] = rc;
        paramb.spin_cutoff_inv_pair[t12] = rc > 0.0 ? 1.0 / rc : 0.0;
        paramb.spin_cutoff_sq_pair[t12] = rc * rc;
      }
    }
  }
}

void cache_descriptor_coefficients(const NEP::ParaMB& paramb, NEP::ANN& annmb)
{
  const std::size_t radial_basis = static_cast<std::size_t>(paramb.basis_size_radial + 1);
  const std::size_t radial_n = static_cast<std::size_t>(paramb.n_max_radial + 1);
  const std::size_t angular_basis = static_cast<std::size_t>(paramb.basis_size_angular + 1);
  const std::size_t angular_n = static_cast<std::size_t>(paramb.n_max_angular + 1);

  annmb.c_radial_pair.resize(paramb.num_types_sq * radial_n * radial_basis);
  annmb.c_angular_pair.resize(paramb.num_types_sq * angular_n * angular_basis);

  for (std::size_t t12 = 0; t12 < paramb.num_types_sq; ++t12) {
    double* radial_pair = annmb.c_radial_pair.data() + t12 * radial_n * radial_basis;
    for (std::size_t n = 0; n < radial_n; ++n) {
      for (std::size_t k = 0; k < radial_basis; ++k) {
        radial_pair[n * radial_basis + k] =
          annmb.c[(n * radial_basis + k) * paramb.num_types_sq + t12];
      }
    }

    double* angular_pair = annmb.c_angular_pair.data() + t12 * angular_n * angular_basis;
    for (std::size_t n = 0; n < angular_n; ++n) {
      for (std::size_t k = 0; k < angular_basis; ++k) {
        angular_pair[n * angular_basis + k] =
          annmb.c[paramb.num_c_radial + (n * angular_basis + k) * paramb.num_types_sq + t12];
      }
    }
  }

  if (paramb.spin_mode > 0 && annmb.c_spin != nullptr && paramb.spin_compress > 0) {
    const std::size_t spin_basis = static_cast<std::size_t>(paramb.spin_basis_size + 1);
    const std::size_t spin_c = static_cast<std::size_t>(paramb.spin_compress);
    annmb.c_spin_radial_pair.assign(paramb.num_types_sq * spin_c * spin_basis, 0.0);
    for (std::size_t t12 = 0; t12 < paramb.num_types_sq; ++t12) {
      double* dst_pair = annmb.c_spin_radial_pair.data() + t12 * spin_c * spin_basis;
      for (std::size_t c = 0; c < spin_c; ++c) {
        double* dst_c = dst_pair + c * spin_basis;
        for (std::size_t a = 0; a < angular_n; ++a) {
          const double cs = annmb.c_spin[a * spin_c + c];
          const double* src_a =
            annmb.c_angular_pair.data() + (t12 * angular_n + a) * spin_basis;
          for (std::size_t k = 0; k < spin_basis; ++k) {
            dst_c[k] += src_a[k] * cs;
          }
        }
      }
    }
  }
}

#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
std::size_t table_pair_slot(const NEP::ParaMB& paramb, const int t12)
{
  if (t12 < 0 || static_cast<std::size_t>(t12) >= paramb.table_pair_to_slot.size()) {
    throw std::out_of_range("invalid table type-pair index");
  }
  const int slot = paramb.table_pair_to_slot[static_cast<std::size_t>(t12)];
  if (slot < 0) {
    throw std::runtime_error(
      "missing tabulated radial function for an active type pair");
  }
  return static_cast<std::size_t>(slot);
}

std::size_t table_lookup_index(
  const NEP::ParaMB& paramb,
  const int table_index,
  const int t12,
  const int n_count,
  const int n)
{
  return (table_pair_slot(paramb, t12) * static_cast<std::size_t>(table_length) +
          static_cast<std::size_t>(table_index)) *
    static_cast<std::size_t>(2 * n_count) +
    n;
}

inline const double* table_gnp_ptr(const std::vector<double>& table, const int n_max)
{
  return table.empty() ? nullptr : table.data() + (n_max + 1);
}

std::size_t table_pair_slot_unchecked(const NEP::ParaMB& paramb, const int t12)
{
  return static_cast<std::size_t>(paramb.table_pair_to_slot[static_cast<std::size_t>(t12)]);
}
#endif

#if defined(__AVX512F__)
#define NEP_CPU_HAS_LMAX4_EDGE_SIMD 1
using Lmax4EdgeVec = __m512d;
constexpr int lmax4_num_terms = 24;
constexpr int lmax4_edge_simd_width = 8;

inline Lmax4EdgeVec vec_set1_f64(const double value)
{
  return _mm512_set1_pd(value);
}

inline Lmax4EdgeVec vec_load_f64(const double* values)
{
  return _mm512_loadu_pd(values);
}

inline void vec_store_f64(double* values, const Lmax4EdgeVec v)
{
  _mm512_storeu_pd(values, v);
}

inline Lmax4EdgeVec vec_add_f64(const Lmax4EdgeVec a, const Lmax4EdgeVec b)
{
  return _mm512_add_pd(a, b);
}

inline Lmax4EdgeVec vec_sub_f64(const Lmax4EdgeVec a, const Lmax4EdgeVec b)
{
  return _mm512_sub_pd(a, b);
}

inline Lmax4EdgeVec vec_mul_f64(const Lmax4EdgeVec a, const Lmax4EdgeVec b)
{
  return _mm512_mul_pd(a, b);
}

inline Lmax4EdgeVec vec_fmadd_f64(
  const Lmax4EdgeVec a, const Lmax4EdgeVec b, const Lmax4EdgeVec c)
{
  return _mm512_fmadd_pd(a, b, c);
}

inline Lmax4EdgeVec vec_div_f64(const Lmax4EdgeVec a, const Lmax4EdgeVec b)
{
  return _mm512_div_pd(a, b);
}

inline Lmax4EdgeVec vec_sqrt_f64(const Lmax4EdgeVec a)
{
  return _mm512_sqrt_pd(a);
}

inline double horizontal_add_f64(const Lmax4EdgeVec v)
{
  return _mm512_reduce_add_pd(v);
}
#elif defined(__AVX2__)
#define NEP_CPU_HAS_LMAX4_EDGE_SIMD 1
using Lmax4EdgeVec = __m256d;
constexpr int lmax4_num_terms = 24;
constexpr int lmax4_edge_simd_width = 4;

inline Lmax4EdgeVec vec_set1_f64(const double value)
{
  return _mm256_set1_pd(value);
}

inline Lmax4EdgeVec vec_load_f64(const double* values)
{
  return _mm256_loadu_pd(values);
}

inline void vec_store_f64(double* values, const Lmax4EdgeVec v)
{
  _mm256_storeu_pd(values, v);
}

inline Lmax4EdgeVec vec_add_f64(const Lmax4EdgeVec a, const Lmax4EdgeVec b)
{
  return _mm256_add_pd(a, b);
}

inline Lmax4EdgeVec vec_sub_f64(const Lmax4EdgeVec a, const Lmax4EdgeVec b)
{
  return _mm256_sub_pd(a, b);
}

inline Lmax4EdgeVec vec_mul_f64(const Lmax4EdgeVec a, const Lmax4EdgeVec b)
{
  return _mm256_mul_pd(a, b);
}

inline Lmax4EdgeVec vec_fmadd_f64(
  const Lmax4EdgeVec a, const Lmax4EdgeVec b, const Lmax4EdgeVec c)
{
#if defined(__FMA__)
  return _mm256_fmadd_pd(a, b, c);
#else
  return _mm256_add_pd(_mm256_mul_pd(a, b), c);
#endif
}

inline Lmax4EdgeVec vec_div_f64(const Lmax4EdgeVec a, const Lmax4EdgeVec b)
{
  return _mm256_div_pd(a, b);
}

inline Lmax4EdgeVec vec_sqrt_f64(const Lmax4EdgeVec a)
{
  return _mm256_sqrt_pd(a);
}

inline double horizontal_add_f64(const Lmax4EdgeVec v)
{
  double values[4];
  _mm256_storeu_pd(values, v);
  return values[0] + values[1] + values[2] + values[3];
}
#elif defined(__aarch64__) || defined(_M_ARM64)
#define NEP_CPU_HAS_LMAX4_EDGE_SIMD 1
struct Lmax4EdgeVec {
  float64x2_t lo;
  float64x2_t hi;
};
constexpr int lmax4_num_terms = 24;
constexpr int lmax4_edge_simd_width = 4;

inline Lmax4EdgeVec vec_set1_f64(const double value)
{
  const float64x2_t v = vdupq_n_f64(value);
  return {v, v};
}

inline Lmax4EdgeVec vec_load_f64(const double* values)
{
  return {vld1q_f64(values), vld1q_f64(values + 2)};
}

inline void vec_store_f64(double* values, const Lmax4EdgeVec v)
{
  vst1q_f64(values, v.lo);
  vst1q_f64(values + 2, v.hi);
}

inline Lmax4EdgeVec vec_add_f64(const Lmax4EdgeVec a, const Lmax4EdgeVec b)
{
  return {vaddq_f64(a.lo, b.lo), vaddq_f64(a.hi, b.hi)};
}

inline Lmax4EdgeVec vec_sub_f64(const Lmax4EdgeVec a, const Lmax4EdgeVec b)
{
  return {vsubq_f64(a.lo, b.lo), vsubq_f64(a.hi, b.hi)};
}

inline Lmax4EdgeVec vec_mul_f64(const Lmax4EdgeVec a, const Lmax4EdgeVec b)
{
  return {vmulq_f64(a.lo, b.lo), vmulq_f64(a.hi, b.hi)};
}

inline Lmax4EdgeVec vec_fmadd_f64(
  const Lmax4EdgeVec a, const Lmax4EdgeVec b, const Lmax4EdgeVec c)
{
  return {vfmaq_f64(c.lo, a.lo, b.lo), vfmaq_f64(c.hi, a.hi, b.hi)};
}

inline Lmax4EdgeVec vec_div_f64(const Lmax4EdgeVec a, const Lmax4EdgeVec b)
{
  return {vdivq_f64(a.lo, b.lo), vdivq_f64(a.hi, b.hi)};
}

inline Lmax4EdgeVec vec_sqrt_f64(const Lmax4EdgeVec a)
{
  return {vsqrtq_f64(a.lo), vsqrtq_f64(a.hi)};
}

inline double horizontal_add_f64(const Lmax4EdgeVec v)
{
  const float64x2_t sum = vaddq_f64(v.lo, v.hi);
  return vgetq_lane_f64(sum, 0) + vgetq_lane_f64(sum, 1);
}
#endif

#if defined(NEP_CPU_HAS_LMAX4_EDGE_SIMD)
void compute_s_lmax4_edge_terms(
  const double* x12,
  const double* y12,
  const double* z12,
  const double* d12,
  Lmax4EdgeVec* s_terms)
{
  const Lmax4EdgeVec d = vec_load_f64(d12);
  const Lmax4EdgeVec inv_d = vec_div_f64(vec_set1_f64(1.0), d);
  const Lmax4EdgeVec x = vec_mul_f64(vec_load_f64(x12), inv_d);
  const Lmax4EdgeVec y = vec_mul_f64(vec_load_f64(y12), inv_d);
  const Lmax4EdgeVec z = vec_mul_f64(vec_load_f64(z12), inv_d);

  const Lmax4EdgeVec x2 = vec_mul_f64(x, x);
  const Lmax4EdgeVec y2 = vec_mul_f64(y, y);
  const Lmax4EdgeVec z2 = vec_mul_f64(z, z);
  const Lmax4EdgeVec z3 = vec_mul_f64(z2, z);
  const Lmax4EdgeVec z4 = vec_mul_f64(z2, z2);
  const Lmax4EdgeVec real2 = vec_sub_f64(x2, y2);
  const Lmax4EdgeVec imag2 = vec_mul_f64(vec_set1_f64(2.0), vec_mul_f64(x, y));
  const Lmax4EdgeVec real3 = vec_sub_f64(vec_mul_f64(x, real2), vec_mul_f64(y, imag2));
  const Lmax4EdgeVec imag3 = vec_add_f64(vec_mul_f64(x, imag2), vec_mul_f64(y, real2));
  const Lmax4EdgeVec real4 = vec_sub_f64(vec_mul_f64(x, real3), vec_mul_f64(y, imag3));
  const Lmax4EdgeVec imag4 = vec_add_f64(vec_mul_f64(x, imag3), vec_mul_f64(y, real3));

  s_terms[0] = z;
  s_terms[1] = x;
  s_terms[2] = y;

  s_terms[3] = vec_add_f64(vec_set1_f64(-1.0), vec_mul_f64(vec_set1_f64(3.0), z2));
  s_terms[4] = vec_mul_f64(z, x);
  s_terms[5] = vec_mul_f64(z, y);
  s_terms[6] = real2;
  s_terms[7] = imag2;

  const Lmax4EdgeVec l3_z0 =
    vec_add_f64(vec_mul_f64(vec_set1_f64(-3.0), z), vec_mul_f64(vec_set1_f64(5.0), z3));
  const Lmax4EdgeVec l3_z1 =
    vec_add_f64(vec_set1_f64(-1.0), vec_mul_f64(vec_set1_f64(5.0), z2));
  s_terms[8] = l3_z0;
  s_terms[9] = vec_mul_f64(l3_z1, x);
  s_terms[10] = vec_mul_f64(l3_z1, y);
  s_terms[11] = vec_mul_f64(z, real2);
  s_terms[12] = vec_mul_f64(z, imag2);
  s_terms[13] = real3;
  s_terms[14] = imag3;

  const Lmax4EdgeVec l4_z0 = vec_add_f64(
    vec_add_f64(vec_set1_f64(3.0), vec_mul_f64(vec_set1_f64(-30.0), z2)),
    vec_mul_f64(vec_set1_f64(35.0), z4));
  const Lmax4EdgeVec l4_z1 = vec_add_f64(
    vec_mul_f64(vec_set1_f64(-3.0), z), vec_mul_f64(vec_set1_f64(7.0), z3));
  const Lmax4EdgeVec l4_z2 =
    vec_add_f64(vec_set1_f64(-1.0), vec_mul_f64(vec_set1_f64(7.0), z2));
  s_terms[15] = l4_z0;
  s_terms[16] = vec_mul_f64(l4_z1, x);
  s_terms[17] = vec_mul_f64(l4_z1, y);
  s_terms[18] = vec_mul_f64(l4_z2, real2);
  s_terms[19] = vec_mul_f64(l4_z2, imag2);
  s_terms[20] = vec_mul_f64(z, real3);
  s_terms[21] = vec_mul_f64(z, imag3);
  s_terms[22] = real4;
  s_terms[23] = imag4;
}

void accumulate_s_lmax4_edge_terms(
  const Lmax4EdgeVec* s_terms,
  const double* gn12,
  double* s)
{
  const Lmax4EdgeVec fn = vec_load_f64(gn12);
  for (int abc = 0; abc < lmax4_num_terms; ++abc) {
    s[abc] += horizontal_add_f64(vec_mul_f64(fn, s_terms[abc]));
  }
}

void accumulate_s_lmax4_edge_terms_vec(
  const Lmax4EdgeVec* s_terms,
  const double* gn12,
  Lmax4EdgeVec* s)
{
  const Lmax4EdgeVec fn = vec_load_f64(gn12);
  for (int abc = 0; abc < lmax4_num_terms; ++abc) {
    s[abc] = vec_fmadd_f64(fn, s_terms[abc], s[abc]);
  }
}

void accumulate_s_lmax4_edges(
  const double* x12,
  const double* y12,
  const double* z12,
  const double* d12,
  const double* gn12,
  double* s)
{
  Lmax4EdgeVec s_terms[lmax4_num_terms];
  compute_s_lmax4_edge_terms(x12, y12, z12, d12, s_terms);
  accumulate_s_lmax4_edge_terms(s_terms, gn12, s);
}

template <int L>
inline void compute_s_one_simd(
  const Lmax4EdgeVec* z_pow,
  const Lmax4EdgeVec* re,
  const Lmax4EdgeVec* im,
  Lmax4EdgeVec* s_terms)
{
  int s_index = L * L - 1;
  {
    constexpr int n2_start = (L % 2 == 0) ? 0 : 1;
    Lmax4EdgeVec z_factor = vec_set1_f64(0.0);
    for (int n2 = n2_start; n2 <= L; n2 += 2) {
      z_factor = vec_fmadd_f64(vec_set1_f64(z_coefficient<L>(0, n2)), z_pow[n2], z_factor);
    }
    s_terms[s_index++] = z_factor;
  }
  for (int n1 = 1; n1 <= L; ++n1) {
    const int n2_start = ((L + n1) % 2 == 0) ? 0 : 1;
    Lmax4EdgeVec z_factor = vec_set1_f64(0.0);
    for (int n2 = n2_start; n2 <= L - n1; n2 += 2) {
      z_factor = vec_fmadd_f64(vec_set1_f64(z_coefficient<L>(n1, n2)), z_pow[n2], z_factor);
    }
    s_terms[s_index++] = vec_mul_f64(z_factor, re[n1]);
    s_terms[s_index++] = vec_mul_f64(z_factor, im[n1]);
  }
}

void compute_s_edge_terms_simd(
  const int L_max,
  const double* x12,
  const double* y12,
  const double* z12,
  const double* d12,
  Lmax4EdgeVec* s_terms)
{
  if (L_max == 4) {
    compute_s_lmax4_edge_terms(x12, y12, z12, d12, s_terms);
    return;
  }
  const Lmax4EdgeVec d = vec_load_f64(d12);
  const Lmax4EdgeVec inv_d = vec_div_f64(vec_set1_f64(1.0), d);
  const Lmax4EdgeVec x = vec_mul_f64(vec_load_f64(x12), inv_d);
  const Lmax4EdgeVec y = vec_mul_f64(vec_load_f64(y12), inv_d);
  const Lmax4EdgeVec z = vec_mul_f64(vec_load_f64(z12), inv_d);

  Lmax4EdgeVec z_pow[9];
  Lmax4EdgeVec re[9];
  Lmax4EdgeVec im[9];
  z_pow[0] = vec_set1_f64(1.0);
  re[0] = vec_set1_f64(1.0);
  im[0] = vec_set1_f64(0.0);
  const int L_stop = L_max < 8 ? L_max : 8;
  for (int k = 1; k <= L_stop; ++k) {
    z_pow[k] = vec_mul_f64(z, z_pow[k - 1]);
    re[k] = vec_sub_f64(vec_mul_f64(x, re[k - 1]), vec_mul_f64(y, im[k - 1]));
    im[k] = vec_fmadd_f64(x, im[k - 1], vec_mul_f64(y, re[k - 1]));
  }
  if (L_stop >= 1) compute_s_one_simd<1>(z_pow, re, im, s_terms);
  if (L_stop >= 2) compute_s_one_simd<2>(z_pow, re, im, s_terms);
  if (L_stop >= 3) compute_s_one_simd<3>(z_pow, re, im, s_terms);
  if (L_stop >= 4) compute_s_one_simd<4>(z_pow, re, im, s_terms);
  if (L_stop >= 5) compute_s_one_simd<5>(z_pow, re, im, s_terms);
  if (L_stop >= 6) compute_s_one_simd<6>(z_pow, re, im, s_terms);
  if (L_stop >= 7) compute_s_one_simd<7>(z_pow, re, im, s_terms);
  if (L_stop >= 8) compute_s_one_simd<8>(z_pow, re, im, s_terms);
}

inline void accumulate_s_edge_terms_vec(
  const int abc_count,
  const Lmax4EdgeVec* s_terms,
  const double* gn12,
  Lmax4EdgeVec* s)
{
  const Lmax4EdgeVec fn = vec_load_f64(gn12);
  for (int abc = 0; abc < abc_count; ++abc) {
    s[abc] = vec_fmadd_f64(fn, s_terms[abc], s[abc]);
  }
}

template <int L>
inline void accumulate_grad_u_one_simd(
  const Lmax4EdgeVec* z_pow,
  const Lmax4EdgeVec* re,
  const Lmax4EdgeVec* im,
  const Lmax4EdgeVec* c_fn,
  const Lmax4EdgeVec* c_fnp,
  Lmax4EdgeVec& fr,
  Lmax4EdgeVec& gux,
  Lmax4EdgeVec& guy,
  Lmax4EdgeVec& guz)
{
  constexpr int s_index = L * L - 1;
  {
    constexpr int n2_start = (L % 2 == 0) ? 0 : 1;
    Lmax4EdgeVec z_factor = vec_set1_f64(0.0);
    Lmax4EdgeVec dz_factor = vec_set1_f64(0.0);
    for (int n2 = n2_start; n2 <= L; n2 += 2) {
      const double coeff = z_coefficient<L>(0, n2);
      z_factor = vec_fmadd_f64(vec_set1_f64(coeff), z_pow[n2], z_factor);
      if (n2 > 0) {
        dz_factor = vec_fmadd_f64(vec_set1_f64(coeff * n2), z_pow[n2 - 1], dz_factor);
      }
    }
    fr = vec_fmadd_f64(c_fnp[s_index], z_factor, fr);
    guz = vec_fmadd_f64(c_fn[s_index], dz_factor, guz);
  }
  for (int n1 = 1; n1 <= L; ++n1) {
    const int n2_start = ((L + n1) % 2 == 0) ? 0 : 1;
    Lmax4EdgeVec z_factor = vec_set1_f64(0.0);
    Lmax4EdgeVec dz_factor = vec_set1_f64(0.0);
    for (int n2 = n2_start; n2 <= L - n1; n2 += 2) {
      const double coeff = z_coefficient<L>(n1, n2);
      z_factor = vec_fmadd_f64(vec_set1_f64(coeff), z_pow[n2], z_factor);
      if (n2 > 0) {
        dz_factor = vec_fmadd_f64(vec_set1_f64(coeff * n2), z_pow[n2 - 1], dz_factor);
      }
    }
    const int sa = s_index + 2 * n1 - 1;
    const int sb = s_index + 2 * n1;
    const Lmax4EdgeVec sa_fn = c_fn[sa];
    const Lmax4EdgeVec sb_fn = c_fn[sb];
    const Lmax4EdgeVec sa_fnp = c_fnp[sa];
    const Lmax4EdgeVec sb_fnp = c_fnp[sb];
    const Lmax4EdgeVec xy_fnp = vec_fmadd_f64(sa_fnp, re[n1], vec_mul_f64(sb_fnp, im[n1]));
    const Lmax4EdgeVec xy_fn = vec_fmadd_f64(sa_fn, re[n1], vec_mul_f64(sb_fn, im[n1]));
    fr = vec_fmadd_f64(z_factor, xy_fnp, fr);
    guz = vec_fmadd_f64(dz_factor, xy_fn, guz);
    const Lmax4EdgeVec m_z = vec_mul_f64(vec_set1_f64(static_cast<double>(n1)), z_factor);
    const Lmax4EdgeVec dx_term = vec_fmadd_f64(sa_fn, re[n1 - 1], vec_mul_f64(sb_fn, im[n1 - 1]));
    const Lmax4EdgeVec dy_term = vec_sub_f64(vec_mul_f64(sb_fn, re[n1 - 1]), vec_mul_f64(sa_fn, im[n1 - 1]));
    gux = vec_fmadd_f64(m_z, dx_term, gux);
    guy = vec_fmadd_f64(m_z, dy_term, guy);
  }
}

template <int L_MAX>
inline void accumulate_f12_packed_simd_block(
  const int n_max_angular_plus_1,
  const double* x12_ptr,
  const double* y12_ptr,
  const double* z12_ptr,
  const double* d12_ptr,
  const double* gn_base,
  const double* gnp_base,
  const double* scaled_packed,
  double* fx_out,
  double* fy_out,
  double* fz_out)
{
  constexpr int abc_count = L_MAX * (L_MAX + 2);
  Lmax4EdgeVec fn_vec[MAX_NUM_N];
  Lmax4EdgeVec fnp_vec[MAX_NUM_N];
  for (int n = 0; n < n_max_angular_plus_1; ++n) {
    double fn_tmp[lmax4_edge_simd_width];
    double fnp_tmp[lmax4_edge_simd_width];
    for (int lane = 0; lane < lmax4_edge_simd_width; ++lane) {
      fn_tmp[lane] = gn_base[lane * n_max_angular_plus_1 + n];
      fnp_tmp[lane] = gnp_base[lane * n_max_angular_plus_1 + n];
    }
    fn_vec[n] = vec_load_f64(fn_tmp);
    fnp_vec[n] = vec_load_f64(fnp_tmp);
  }

  Lmax4EdgeVec c_fn[abc_count];
  Lmax4EdgeVec c_fnp[abc_count];
  {
    const double* row0 = scaled_packed;
    const Lmax4EdgeVec fn0 = fn_vec[0];
    const Lmax4EdgeVec fnp0 = fnp_vec[0];
    for (int abc = 0; abc < abc_count; ++abc) {
      const Lmax4EdgeVec s = vec_set1_f64(row0[abc]);
      c_fn[abc] = vec_mul_f64(s, fn0);
      c_fnp[abc] = vec_mul_f64(s, fnp0);
    }
  }
  for (int n = 1; n < n_max_angular_plus_1; ++n) {
    const double* row = scaled_packed + n * abc_count;
    const Lmax4EdgeVec fn_n = fn_vec[n];
    const Lmax4EdgeVec fnp_n = fnp_vec[n];
    for (int abc = 0; abc < abc_count; ++abc) {
      const Lmax4EdgeVec s = vec_set1_f64(row[abc]);
      c_fn[abc] = vec_fmadd_f64(s, fn_n, c_fn[abc]);
      c_fnp[abc] = vec_fmadd_f64(s, fnp_n, c_fnp[abc]);
    }
  }

  const Lmax4EdgeVec inv_d = vec_div_f64(vec_set1_f64(1.0), vec_load_f64(d12_ptr));
  const Lmax4EdgeVec x = vec_mul_f64(vec_load_f64(x12_ptr), inv_d);
  const Lmax4EdgeVec y = vec_mul_f64(vec_load_f64(y12_ptr), inv_d);
  const Lmax4EdgeVec z = vec_mul_f64(vec_load_f64(z12_ptr), inv_d);

  Lmax4EdgeVec fr = vec_set1_f64(0.0);
  Lmax4EdgeVec gux = vec_set1_f64(0.0);
  Lmax4EdgeVec guy = vec_set1_f64(0.0);
  Lmax4EdgeVec guz = vec_set1_f64(0.0);

  if constexpr (L_MAX == 4) {
    const Lmax4EdgeVec x2 = vec_mul_f64(x, x);
    const Lmax4EdgeVec y2 = vec_mul_f64(y, y);
    const Lmax4EdgeVec z2 = vec_mul_f64(z, z);
    const Lmax4EdgeVec z3 = vec_mul_f64(z2, z);
    const Lmax4EdgeVec z4 = vec_mul_f64(z2, z2);
    const Lmax4EdgeVec re2 = vec_sub_f64(x2, y2);
    const Lmax4EdgeVec im2 = vec_mul_f64(vec_set1_f64(2.0), vec_mul_f64(x, y));
    const Lmax4EdgeVec re3 = vec_sub_f64(vec_mul_f64(x, re2), vec_mul_f64(y, im2));
    const Lmax4EdgeVec im3 = vec_fmadd_f64(x, im2, vec_mul_f64(y, re2));
    const Lmax4EdgeVec re4 = vec_sub_f64(vec_mul_f64(x, re3), vec_mul_f64(y, im3));
    const Lmax4EdgeVec im4 = vec_fmadd_f64(x, im3, vec_mul_f64(y, re3));
    const Lmax4EdgeVec c2 = vec_set1_f64(2.0);
    const Lmax4EdgeVec c3 = vec_set1_f64(3.0);
    const Lmax4EdgeVec c4 = vec_set1_f64(4.0);

    // L = 1
    fr = vec_fmadd_f64(c_fnp[0], z, vec_fmadd_f64(c_fnp[1], x, vec_mul_f64(c_fnp[2], y)));
    gux = c_fn[1];
    guy = c_fn[2];
    guz = c_fn[0];

    // L = 2
    fr = vec_fmadd_f64(c_fnp[3], vec_fmadd_f64(c3, z2, vec_set1_f64(-1.0)), fr);
    guz = vec_fmadd_f64(c_fn[3], vec_mul_f64(vec_set1_f64(6.0), z), guz);
    fr = vec_fmadd_f64(z, vec_fmadd_f64(c_fnp[4], x, vec_mul_f64(c_fnp[5], y)), fr);
    guz = vec_fmadd_f64(c_fn[4], x, vec_fmadd_f64(c_fn[5], y, guz));
    gux = vec_fmadd_f64(z, c_fn[4], gux);
    guy = vec_fmadd_f64(z, c_fn[5], guy);
    fr = vec_fmadd_f64(c_fnp[6], re2, vec_fmadd_f64(c_fnp[7], im2, fr));
    gux = vec_fmadd_f64(c2, vec_fmadd_f64(c_fn[6], x, vec_mul_f64(c_fn[7], y)), gux);
    guy = vec_fmadd_f64(c2, vec_sub_f64(vec_mul_f64(c_fn[7], x), vec_mul_f64(c_fn[6], y)), guy);

    // L = 3
    fr = vec_fmadd_f64(
      c_fnp[8], vec_fmadd_f64(vec_set1_f64(5.0), z3, vec_mul_f64(vec_set1_f64(-3.0), z)), fr);
    guz = vec_fmadd_f64(
      c_fn[8], vec_fmadd_f64(vec_set1_f64(15.0), z2, vec_set1_f64(-3.0)), guz);
    {
      const Lmax4EdgeVec zf = vec_fmadd_f64(vec_set1_f64(5.0), z2, vec_set1_f64(-1.0));
      const Lmax4EdgeVec dzf = vec_mul_f64(vec_set1_f64(10.0), z);
      fr = vec_fmadd_f64(zf, vec_fmadd_f64(c_fnp[9], x, vec_mul_f64(c_fnp[10], y)), fr);
      guz = vec_fmadd_f64(dzf, vec_fmadd_f64(c_fn[9], x, vec_mul_f64(c_fn[10], y)), guz);
      gux = vec_fmadd_f64(zf, c_fn[9], gux);
      guy = vec_fmadd_f64(zf, c_fn[10], guy);
    }
    fr = vec_fmadd_f64(z, vec_fmadd_f64(c_fnp[11], re2, vec_mul_f64(c_fnp[12], im2)), fr);
    guz = vec_fmadd_f64(c_fn[11], re2, vec_fmadd_f64(c_fn[12], im2, guz));
    {
      const Lmax4EdgeVec z2x = vec_mul_f64(c2, z);
      gux = vec_fmadd_f64(z2x, vec_fmadd_f64(c_fn[11], x, vec_mul_f64(c_fn[12], y)), gux);
      guy = vec_fmadd_f64(z2x, vec_sub_f64(vec_mul_f64(c_fn[12], x), vec_mul_f64(c_fn[11], y)), guy);
    }
    fr = vec_fmadd_f64(c_fnp[13], re3, vec_fmadd_f64(c_fnp[14], im3, fr));
    gux = vec_fmadd_f64(c3, vec_fmadd_f64(c_fn[13], re2, vec_mul_f64(c_fn[14], im2)), gux);
    guy = vec_fmadd_f64(c3, vec_sub_f64(vec_mul_f64(c_fn[14], re2), vec_mul_f64(c_fn[13], im2)), guy);

    // L = 4
    fr = vec_fmadd_f64(
      c_fnp[15],
      vec_fmadd_f64(
        vec_set1_f64(35.0), z4, vec_fmadd_f64(vec_set1_f64(-30.0), z2, vec_set1_f64(3.0))),
      fr);
    guz = vec_fmadd_f64(
      c_fn[15], vec_fmadd_f64(vec_set1_f64(140.0), z3, vec_mul_f64(vec_set1_f64(-60.0), z)), guz);
    {
      const Lmax4EdgeVec zf = vec_fmadd_f64(vec_set1_f64(7.0), z3, vec_mul_f64(vec_set1_f64(-3.0), z));
      const Lmax4EdgeVec dzf = vec_fmadd_f64(vec_set1_f64(21.0), z2, vec_set1_f64(-3.0));
      fr = vec_fmadd_f64(zf, vec_fmadd_f64(c_fnp[16], x, vec_mul_f64(c_fnp[17], y)), fr);
      guz = vec_fmadd_f64(dzf, vec_fmadd_f64(c_fn[16], x, vec_mul_f64(c_fn[17], y)), guz);
      gux = vec_fmadd_f64(zf, c_fn[16], gux);
      guy = vec_fmadd_f64(zf, c_fn[17], guy);
    }
    {
      const Lmax4EdgeVec zf = vec_fmadd_f64(vec_set1_f64(7.0), z2, vec_set1_f64(-1.0));
      const Lmax4EdgeVec dzf = vec_mul_f64(vec_set1_f64(14.0), z);
      fr = vec_fmadd_f64(zf, vec_fmadd_f64(c_fnp[18], re2, vec_mul_f64(c_fnp[19], im2)), fr);
      guz = vec_fmadd_f64(dzf, vec_fmadd_f64(c_fn[18], re2, vec_mul_f64(c_fn[19], im2)), guz);
      const Lmax4EdgeVec m_z = vec_mul_f64(c2, zf);
      gux = vec_fmadd_f64(m_z, vec_fmadd_f64(c_fn[18], x, vec_mul_f64(c_fn[19], y)), gux);
      guy = vec_fmadd_f64(m_z, vec_sub_f64(vec_mul_f64(c_fn[19], x), vec_mul_f64(c_fn[18], y)), guy);
    }
    fr = vec_fmadd_f64(z, vec_fmadd_f64(c_fnp[20], re3, vec_mul_f64(c_fnp[21], im3)), fr);
    guz = vec_fmadd_f64(c_fn[20], re3, vec_fmadd_f64(c_fn[21], im3, guz));
    {
      const Lmax4EdgeVec z3x = vec_mul_f64(c3, z);
      gux = vec_fmadd_f64(z3x, vec_fmadd_f64(c_fn[20], re2, vec_mul_f64(c_fn[21], im2)), gux);
      guy = vec_fmadd_f64(z3x, vec_sub_f64(vec_mul_f64(c_fn[21], re2), vec_mul_f64(c_fn[20], im2)), guy);
    }
    fr = vec_fmadd_f64(c_fnp[22], re4, vec_fmadd_f64(c_fnp[23], im4, fr));
    gux = vec_fmadd_f64(c4, vec_fmadd_f64(c_fn[22], re3, vec_mul_f64(c_fn[23], im3)), gux);
    guy = vec_fmadd_f64(c4, vec_sub_f64(vec_mul_f64(c_fn[23], re3), vec_mul_f64(c_fn[22], im3)), guy);
  } else {
    Lmax4EdgeVec z_pow[L_MAX + 1];
    Lmax4EdgeVec re[L_MAX + 1];
    Lmax4EdgeVec im[L_MAX + 1];
    z_pow[0] = vec_set1_f64(1.0);
    re[0] = vec_set1_f64(1.0);
    im[0] = vec_set1_f64(0.0);
    for (int k = 1; k <= L_MAX; ++k) {
      z_pow[k] = vec_mul_f64(z, z_pow[k - 1]);
      re[k] = vec_sub_f64(vec_mul_f64(x, re[k - 1]), vec_mul_f64(y, im[k - 1]));
      im[k] = vec_fmadd_f64(x, im[k - 1], vec_mul_f64(y, re[k - 1]));
    }
    if constexpr (L_MAX >= 1) accumulate_grad_u_one_simd<1>(z_pow, re, im, c_fn, c_fnp, fr, gux, guy, guz);
    if constexpr (L_MAX >= 2) accumulate_grad_u_one_simd<2>(z_pow, re, im, c_fn, c_fnp, fr, gux, guy, guz);
    if constexpr (L_MAX >= 3) accumulate_grad_u_one_simd<3>(z_pow, re, im, c_fn, c_fnp, fr, gux, guy, guz);
    if constexpr (L_MAX >= 4) accumulate_grad_u_one_simd<4>(z_pow, re, im, c_fn, c_fnp, fr, gux, guy, guz);
    if constexpr (L_MAX >= 5) accumulate_grad_u_one_simd<5>(z_pow, re, im, c_fn, c_fnp, fr, gux, guy, guz);
    if constexpr (L_MAX >= 6) accumulate_grad_u_one_simd<6>(z_pow, re, im, c_fn, c_fnp, fr, gux, guy, guz);
    if constexpr (L_MAX >= 7) accumulate_grad_u_one_simd<7>(z_pow, re, im, c_fn, c_fnp, fr, gux, guy, guz);
    if constexpr (L_MAX >= 8) accumulate_grad_u_one_simd<8>(z_pow, re, im, c_fn, c_fnp, fr, gux, guy, guz);
  }

  const Lmax4EdgeVec udotg = vec_fmadd_f64(x, gux, vec_fmadd_f64(y, guy, vec_mul_f64(z, guz)));
  const Lmax4EdgeVec rad = vec_sub_f64(fr, vec_mul_f64(udotg, inv_d));
  vec_store_f64(fx_out, vec_fmadd_f64(rad, x, vec_mul_f64(gux, inv_d)));
  vec_store_f64(fy_out, vec_fmadd_f64(rad, y, vec_mul_f64(guy, inv_d)));
  vec_store_f64(fz_out, vec_fmadd_f64(rad, z, vec_mul_f64(guz, inv_d)));
}
#endif

void apply_ann_model(
  const NEP::ANN& annmb,
  const int type,
  double* q,
  double& energy,
  double* energy_derivative,
  double* latent_space,
  const bool need_B_projection = false,
  double* B_projection = nullptr)
{
  if (annmb.num_neurons2 > 0) {
    if (need_B_projection) {
      throw std::runtime_error(
        "B projection is not defined for two-hidden-layer ANN models");
    }
    apply_ann_two_layers(
      annmb.dim,
      annmb.num_neurons1,
      annmb.num_neurons2,
      annmb.w0[type],
      annmb.b0[type],
      annmb.w1[type],
      annmb.b1_hidden[type],
      annmb.w2[type],
      annmb.b1,
      q,
      energy,
      energy_derivative,
      latent_space);
    return;
  }
  apply_ann_one_layer(
    annmb.dim,
    annmb.num_neurons1,
    annmb.w0[type],
    annmb.b0[type],
    annmb.w1[type],
    annmb.b1,
    q,
    energy,
    energy_derivative,
    latent_space,
    need_B_projection,
    B_projection);
}

#if defined(NEP_ADAPTERS_CPU_USE_CBLAS)
void apply_ann_one_layer_batched_by_type(
  const NEP::ParaMB& paramb,
  const NEP::ANN& annmb,
  const int N,
  const int* g_type,
  double* q_and_Fp,
  double* g_potential,
  std::vector<double>& q_group,
  std::vector<double>& hidden,
  std::vector<double>& coeff,
  std::vector<double>& fp_group)
{
  const int dim = annmb.dim;
  const int num_neurons = annmb.num_neurons1;
  std::vector<std::vector<int>> atoms_by_type(paramb.num_types);
  for (int n = 0; n < N; ++n) {
    atoms_by_type[g_type[n]].push_back(n);
  }

  for (std::size_t t = 0; t < paramb.num_types; ++t) {
    const std::vector<int>& atoms = atoms_by_type[t];
    const int atom_count = static_cast<int>(atoms.size());
    if (atom_count == 0) {
      continue;
    }

    if (atom_count < 16 || annmb.num_neurons2 > 0) {
      double q[MAX_DIM];
      double Fp[MAX_DIM];
      double latent_space[MAX_NEURON];
      for (int atom : atoms) {
        for (int d = 0; d < dim; ++d) {
          q[d] = q_and_Fp[static_cast<std::size_t>(atom) * dim + d];
          Fp[d] = 0.0;
        }
        for (int n = 0; n < num_neurons; ++n) {
          latent_space[n] = 0.0;
        }
        double F = 0.0;
        apply_ann_model(annmb, static_cast<int>(t), q, F, Fp, latent_space);
        g_potential[atom] += F;
        for (int d = 0; d < dim; ++d) {
          q_and_Fp[static_cast<std::size_t>(atom) * dim + d] = Fp[d] * paramb.q_scaler[d];
        }
      }
      continue;
    }

    q_group.resize(static_cast<std::size_t>(atom_count) * dim);
    for (int a = 0; a < atom_count; ++a) {
      const int atom = atoms[a];
      const double* q_src = q_and_Fp + static_cast<std::size_t>(atom) * dim;
      double* q_dst = q_group.data() + static_cast<std::size_t>(a) * dim;
      for (int d = 0; d < dim; ++d) {
        q_dst[d] = q_src[d];
      }
    }

    hidden.resize(static_cast<std::size_t>(num_neurons) * atom_count);
    cblas_dgemm(
      CblasRowMajor, CblasNoTrans, CblasTrans, num_neurons, atom_count, dim, 1.0,
      annmb.w0[t], dim, q_group.data(), dim, 0.0, hidden.data(), atom_count);

    coeff.resize(static_cast<std::size_t>(num_neurons) * atom_count);
    for (int a = 0; a < atom_count; ++a) {
      g_potential[atoms[a]] -= annmb.b1[0];
    }

    for (int n = 0; n < num_neurons; ++n) {
      const double b0 = annmb.b0[t][n];
      const double w1 = annmb.w1[t][n];
      double* hidden_row = hidden.data() + static_cast<std::size_t>(n) * atom_count;
      double* coeff_row = coeff.data() + static_cast<std::size_t>(n) * atom_count;
      for (int a = 0; a < atom_count; ++a) {
        const double x1 = tanh(hidden_row[a] - b0);
        g_potential[atoms[a]] += w1 * x1;
        coeff_row[a] = w1 * (1.0 - x1 * x1);
      }
    }

    fp_group.resize(static_cast<std::size_t>(atom_count) * dim);
    cblas_dgemm(
      CblasRowMajor, CblasTrans, CblasNoTrans, atom_count, dim, num_neurons, 1.0,
      coeff.data(), atom_count, annmb.w0[t], dim, 0.0, fp_group.data(), dim);

    for (int a = 0; a < atom_count; ++a) {
      const int atom = atoms[a];
      const double* fp_src = fp_group.data() + static_cast<std::size_t>(a) * dim;
      double* fp_dst = q_and_Fp + static_cast<std::size_t>(atom) * dim;
      for (int d = 0; d < dim; ++d) {
        fp_dst[d] = fp_src[d] * paramb.q_scaler[d];
      }
    }
  }
}

void apply_ann_one_layer_batched_for_lammps(
  const NEP::ParaMB& paramb,
  const NEP::ANN& annmb,
  const int nlocal,
  const int N,
  int* g_ilist,
  int* g_type,
  int* type_map,
  double* q_and_Fp,
  double& g_total_potential,
  double* g_potential,
  std::vector<double>& q_group,
  std::vector<double>& hidden,
  std::vector<double>& coeff,
  std::vector<double>& fp_group)
{
  (void)nlocal;
  (void)coeff;
  const int dim = annmb.dim;
  const int num_neurons = annmb.num_neurons1;
  if (N <= 0) {
    return;
  }

  // Fast path: check if all atoms share one type and ilist is contiguous base..base+N-1.
  bool single_type_contiguous = (annmb.num_neurons2 == 0 && N >= 16);
  const int base_atom = g_ilist[0];
  const int first_type = type_map[g_type[base_atom]];
  if (single_type_contiguous) {
    for (int ii = 0; ii < N; ++ii) {
      if (g_ilist[ii] != base_atom + ii || type_map[g_type[base_atom + ii]] != first_type) {
        single_type_contiguous = false;
        break;
      }
    }
  }

  constexpr int kAnnTile = 64;
  struct AnnTile {
    int type;
    int begin;
    int count;
    const int* atoms;
    bool contiguous_identity;
  };
  std::vector<AnnTile> tiles;
  std::vector<std::vector<int>> atoms_by_type;
  double total_potential = 0.0;

  auto run_small_scalar = [&](const int t, const int atom_count, const int* atoms, const bool contiguous_identity) {
    double q[MAX_DIM];
    double Fp[MAX_DIM];
    double latent_space[MAX_NEURON];
    for (int a = 0; a < atom_count; ++a) {
      const int atom = contiguous_identity ? a : atoms[a];
      for (int d = 0; d < dim; ++d) {
        q[d] = q_and_Fp[static_cast<std::size_t>(atom) * dim + d];
        Fp[d] = 0.0;
      }
      for (int n = 0; n < num_neurons; ++n) {
        latent_space[n] = 0.0;
      }
      double F = 0.0;
      apply_ann_model(annmb, t, q, F, Fp, latent_space);
      total_potential += F;
      if (g_potential) {
        g_potential[atom] += F;
      }
      for (int d = 0; d < dim; ++d) {
        q_and_Fp[static_cast<std::size_t>(atom) * dim + d] = Fp[d] * paramb.q_scaler[d];
      }
    }
  };

  bool any_non_contiguous = false;
  if (single_type_contiguous) {
    for (int a0 = 0; a0 < N; a0 += kAnnTile) {
      tiles.push_back({first_type, base_atom + a0, std::min(kAnnTile, N - a0), nullptr, true});
    }
  } else {
    atoms_by_type.resize(paramb.num_types);
    for (int ii = 0; ii < N; ++ii) {
      const int n1 = g_ilist[ii];
      atoms_by_type[type_map[g_type[n1]]].push_back(n1);
    }
    for (std::size_t t = 0; t < atoms_by_type.size(); ++t) {
      const std::vector<int>& atoms = atoms_by_type[t];
      const int atom_count = static_cast<int>(atoms.size());
      if (atom_count == 0) {
        continue;
      }
      if (atom_count < 16 || annmb.num_neurons2 > 0) {
        run_small_scalar(static_cast<int>(t), atom_count, atoms.data(), false);
        continue;
      }
      any_non_contiguous = true;
      for (int a0 = 0; a0 < atom_count; a0 += kAnnTile) {
        tiles.push_back(
          {static_cast<int>(t), a0, std::min(kAnnTile, atom_count - a0), atoms.data(), false});
      }
    }
  }

  if (!tiles.empty()) {
    const int avail_threads = effective_lammps_openmp_threads();
    const int num_threads =
      (tiles.size() > 1) ? std::min<int>(avail_threads, static_cast<int>(tiles.size())) : 1;
    const std::size_t h_stride = static_cast<std::size_t>(kAnnTile) * num_neurons;
    const std::size_t q_stride = static_cast<std::size_t>(kAnnTile) * dim;
    if (hidden.size() < static_cast<std::size_t>(num_threads) * h_stride) {
      hidden.resize(static_cast<std::size_t>(num_threads) * h_stride);
    }
    if (any_non_contiguous) {
      if (q_group.size() < static_cast<std::size_t>(num_threads) * q_stride) {
        q_group.resize(static_cast<std::size_t>(num_threads) * q_stride);
      }
      if (fp_group.size() < static_cast<std::size_t>(num_threads) * q_stride) {
        fp_group.resize(static_cast<std::size_t>(num_threads) * q_stride);
      }
    }

    const int num_tiles = static_cast<int>(tiles.size());
    const double b1_0 = annmb.b1[0];
    double batched_potential = 0.0;

#if defined(_OPENMP)
#pragma omp parallel num_threads(num_threads) if (num_threads > 1) reduction(+:batched_potential)
#endif
    {
#if defined(_OPENMP)
      const int tid = (num_threads > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      double* h_tile = hidden.data() + static_cast<std::size_t>(tid) * h_stride;
      double* q_tile = any_non_contiguous
        ? q_group.data() + static_cast<std::size_t>(tid) * q_stride
        : nullptr;
      double* fp_tile = any_non_contiguous
        ? fp_group.data() + static_cast<std::size_t>(tid) * q_stride
        : nullptr;

#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
      for (int ti = 0; ti < num_tiles; ++ti) {
        const AnnTile& tile = tiles[static_cast<std::size_t>(ti)];
        const int t = tile.type;
        const int a0 = tile.begin;
        const int m = tile.count;
        const double* w0 = annmb.w0[t];
        const double* b0 = annmb.b0[t];
        const double* w1 = annmb.w1[t];

        const double* q_src = nullptr;
        if (tile.contiguous_identity) {
          q_src = q_and_Fp + static_cast<std::size_t>(a0) * dim;
        } else {
          for (int a = 0; a < m; ++a) {
            const int atom = tile.atoms[a0 + a];
            const double* src = q_and_Fp + static_cast<std::size_t>(atom) * dim;
            double* dst = q_tile + static_cast<std::size_t>(a) * dim;
            std::copy_n(src, dim, dst);
          }
          q_src = q_tile;
        }

        // H[m, num_neurons] = Q[m, dim] * W0[num_neurons, dim]^T
        cblas_dgemm(
          CblasRowMajor, CblasNoTrans, CblasTrans, m, num_neurons, dim, 1.0,
          q_src, dim, w0, dim, 0.0, h_tile, num_neurons);

        for (int a = 0; a < m; ++a) {
          double* h_row = h_tile + static_cast<std::size_t>(a) * num_neurons;
          for (int n = 0; n < num_neurons; ++n) {
            h_row[n] -= b0[n];
          }
        }
#if defined(NEP_ADAPTERS_CPU_USE_ACCELERATE)
        {
          int count = m * num_neurons;
          vvtanh(h_tile, h_tile, &count);
        }
#else
        {
          const int count = m * num_neurons;
          for (int idx = 0; idx < count; ++idx) {
            h_tile[idx] = tanh(h_tile[idx]);
          }
        }
#endif
        for (int a = 0; a < m; ++a) {
          double* h_row = h_tile + static_cast<std::size_t>(a) * num_neurons;
          double atom_energy = -b1_0;
          for (int n = 0; n < num_neurons; ++n) {
            const double x1 = h_row[n];
            const double w1n = w1[n];
            atom_energy += w1n * x1;
            h_row[n] = w1n * (1.0 - x1 * x1);
          }
          batched_potential += atom_energy;
          if (g_potential) {
            const int atom = tile.contiguous_identity ? (a0 + a) : tile.atoms[a0 + a];
            g_potential[atom] += atom_energy;
          }
        }

        // Fp[m, dim] = Coeff[m, num_neurons] * W0[num_neurons, dim]
        if (tile.contiguous_identity) {
          double* fp_dst_base = q_and_Fp + static_cast<std::size_t>(a0) * dim;
          cblas_dgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans, m, dim, num_neurons, 1.0,
            h_tile, num_neurons, w0, dim, 0.0, fp_dst_base, dim);
          for (int a = 0; a < m; ++a) {
            double* fp_dst = fp_dst_base + static_cast<std::size_t>(a) * dim;
            for (int d = 0; d < dim; ++d) {
              fp_dst[d] *= paramb.q_scaler[d];
            }
          }
        } else {
          cblas_dgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans, m, dim, num_neurons, 1.0,
            h_tile, num_neurons, w0, dim, 0.0, fp_tile, dim);
          for (int a = 0; a < m; ++a) {
            const int atom = tile.atoms[a0 + a];
            const double* fp_src = fp_tile + static_cast<std::size_t>(a) * dim;
            double* fp_dst = q_and_Fp + static_cast<std::size_t>(atom) * dim;
            for (int d = 0; d < dim; ++d) {
              fp_dst[d] = fp_src[d] * paramb.q_scaler[d];
            }
          }
        }
      }
    }
    total_potential += batched_potential;
  }
  g_total_potential += total_potential;
}
#endif

void find_descriptor_small_box(
  const bool calculating_potential,
  const bool calculating_descriptor,
  const bool calculating_latent_space,
  const bool calculating_polarizability,
  NEP::ParaMB& paramb,
  NEP::ANN& annmb,
  const int N,
  const int* g_NN_radial,
  const int* g_NL_radial,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* g_type,
  const double* g_x12_radial,
  const double* g_y12_radial,
  const double* g_z12_radial,
  const double* g_x12_angular,
  const double* g_y12_angular,
  const double* g_z12_angular,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  const double* g_gn_radial,
  const double* g_gnp_radial,
  const double* g_gn_angular,
  const double* g_gnp_angular,
#endif
  double* g_Fp,
  double* g_sum_fxyz,
  double* g_potential,
  double* g_descriptor,
  double* g_latent_space,
  double* g_virial,
  bool calculating_B_projection,
  double* g_B_projection,
  std::vector<double>& ann_q_group_workspace,
  std::vector<double>& ann_hidden_workspace,
  std::vector<double>& ann_coeff_workspace,
  std::vector<double>& ann_fp_group_workspace,
  const int* radial_edge_offsets = nullptr,
  double* radial_gnp_cache = nullptr,
  const int* angular_edge_offsets = nullptr,
  double* angular_gn_cache = nullptr,
  double* angular_gnp_cache = nullptr)
{
#if defined(NEP_ADAPTERS_CPU_USE_CBLAS)
  const bool use_batched_ann =
    calculating_potential && !calculating_latent_space && !calculating_polarizability &&
    !calculating_B_projection && paramb.version != 5;
#else
  const bool use_batched_ann = false;
#endif

#if defined(_OPENMP)
#pragma omp parallel for
#endif
  for (int n1 = 0; n1 < N; ++n1) {
    int t1 = g_type[n1];
    std::array<double, MAX_DIM> q = {};

    for (int i1 = 0; i1 < g_NN_radial[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL_radial[index];
      int t2 = g_type[n2];
      int t12 = t1 * paramb.num_types + t2;
      double r12[3] = {g_x12_radial[index], g_y12_radial[index], g_z12_radial[index]};
      double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);

#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      int index_left, index_right;
      double weight_left, weight_right;
      double rcinv = paramb.rcinv_radial_pair[t12];
      find_index_and_weight(
        d12 * rcinv, index_left, index_right, weight_left, weight_right);
      double table_step = paramb.rc_radial_pair[t12] * table_resolution;
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        std::size_t index_left_all =
          table_lookup_index(paramb, index_left, t12, paramb.n_max_radial + 1, n);
        std::size_t index_right_all =
          table_lookup_index(paramb, index_right, t12, paramb.n_max_radial + 1, n);
        q[n] += interpolate_table_value(
          g_gn_radial, g_gnp_radial, index_left_all, index_right_all, weight_right, table_step);
      }
#else
      double rc = paramb.rc_radial_pair[t12];
      double rcinv = paramb.rcinv_radial_pair[t12];
      double fc12;
      double fcp12 = 0.0;
      double fn12[MAX_NUM_N];
      double fnp12[MAX_NUM_N];
      if (radial_gnp_cache) {
        find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
        find_fn_and_fnp(
          paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      } else {
        find_fc(rc, rcinv, d12, fc12);
        find_fn(paramb.basis_size_radial, rcinv, d12, fc12, fn12);
      }
      const double* c_pair =
        annmb.c_radial_pair.data() + static_cast<std::size_t>(t12) *
                                      (paramb.n_max_radial + 1) *
                                      (paramb.basis_size_radial + 1);
      const std::size_t cache_base = radial_gnp_cache
        ? static_cast<std::size_t>(radial_edge_offsets[n1] + i1) *
            (paramb.n_max_radial + 1)
        : 0;
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        double gn12 = 0.0;
        double gnp12 = 0.0;
        const double* c_n = c_pair + n * (paramb.basis_size_radial + 1);
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          gn12 += fn12[k] * c_n[k];
          if (radial_gnp_cache) {
            gnp12 += fnp12[k] * c_n[k];
          }
        }
        q[n] += gn12;
        if (radial_gnp_cache) {
          radial_gnp_cache[cache_base + n] = gnp12;
        }
      }
#endif
    }

#if defined(USE_TABLE_FOR_RADIAL_FUNCTIONS) && defined(NEP_CPU_HAS_LMAX4_EDGE_SIMD)
    if (paramb.L_max == 4) {
      double s_all[MAX_NUM_N * NUM_OF_ABC];
      std::fill(
        s_all, s_all + static_cast<std::size_t>(paramb.n_max_angular + 1) * NUM_OF_ABC, 0.0);
      Lmax4EdgeVec s_vec[MAX_NUM_N * lmax4_num_terms];
      std::fill(
        s_vec, s_vec + static_cast<std::size_t>(paramb.n_max_angular + 1) * lmax4_num_terms,
        vec_set1_f64(0.0));
      int i1 = 0;
      for (; i1 + lmax4_edge_simd_width - 1 < g_NN_angular[n1];
           i1 += lmax4_edge_simd_width) {
        double x12_block[lmax4_edge_simd_width];
        double y12_block[lmax4_edge_simd_width];
        double z12_block[lmax4_edge_simd_width];
        double d12_block[lmax4_edge_simd_width];
        int t12_block[lmax4_edge_simd_width];
        int index_left_block[lmax4_edge_simd_width];
        int index_right_block[lmax4_edge_simd_width];
        double weight_right_block[lmax4_edge_simd_width];
        double table_step_block[lmax4_edge_simd_width];
        for (int lane = 0; lane < lmax4_edge_simd_width; ++lane) {
          const int index = (i1 + lane) * N + n1;
          const int n2 = g_NL_angular[index];
          const int t2 = g_type[n2];
          const int t12 = t1 * paramb.num_types + t2;
          t12_block[lane] = t12;
          x12_block[lane] = g_x12_angular[index];
          y12_block[lane] = g_y12_angular[index];
          z12_block[lane] = g_z12_angular[index];
          const double d12 = sqrt(
            x12_block[lane] * x12_block[lane] + y12_block[lane] * y12_block[lane] +
            z12_block[lane] * z12_block[lane]);
          d12_block[lane] = d12;
          double weight_left;
          find_index_and_weight(
            d12 * paramb.rcinv_angular_pair[t12], index_left_block[lane],
            index_right_block[lane], weight_left, weight_right_block[lane]);
          table_step_block[lane] = paramb.rc_angular_pair[t12] * table_resolution;
        }
        Lmax4EdgeVec s_terms[lmax4_num_terms];
        compute_s_lmax4_edge_terms(x12_block, y12_block, z12_block, d12_block, s_terms);
        for (int n = 0; n <= paramb.n_max_angular; ++n) {
          double gn12_block[lmax4_edge_simd_width];
          for (int lane = 0; lane < lmax4_edge_simd_width; ++lane) {
            std::size_t index_left_all =
              table_lookup_index(paramb, index_left_block[lane], t12_block[lane], paramb.n_max_angular + 1, n);
            std::size_t index_right_all =
              table_lookup_index(paramb, index_right_block[lane], t12_block[lane], paramb.n_max_angular + 1, n);
            gn12_block[lane] = interpolate_table_value(
              g_gn_angular, g_gnp_angular, index_left_all, index_right_all,
              weight_right_block[lane], table_step_block[lane]);
          }
          accumulate_s_lmax4_edge_terms_vec(s_terms, gn12_block, s_vec + n * lmax4_num_terms);
        }
      }
      for (int n = 0; n <= paramb.n_max_angular; ++n) {
        for (int abc = 0; abc < lmax4_num_terms; ++abc) {
          s_all[n * NUM_OF_ABC + abc] += horizontal_add_f64(s_vec[n * lmax4_num_terms + abc]);
        }
      }
      for (; i1 < g_NN_angular[n1]; ++i1) {
        int index = i1 * N + n1;
        int n2 = g_NL_angular[index];
        int t2 = g_type[n2];
        int t12 = t1 * paramb.num_types + t2;
        double r12[3] = {g_x12_angular[index], g_y12_angular[index], g_z12_angular[index]};
        double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
        int index_left, index_right;
        double weight_left, weight_right;
        double rcinv = paramb.rcinv_angular_pair[t12];
        find_index_and_weight(
          d12 * rcinv, index_left, index_right, weight_left, weight_right);
        double table_step = paramb.rc_angular_pair[t12] * table_resolution;
        for (int n = 0; n <= paramb.n_max_angular; ++n) {
          std::size_t index_left_all =
            table_lookup_index(paramb, index_left, t12, paramb.n_max_angular + 1, n);
          std::size_t index_right_all =
            table_lookup_index(paramb, index_right, t12, paramb.n_max_angular + 1, n);
          double gn12 = interpolate_table_value(
            g_gn_angular, g_gnp_angular, index_left_all, index_right_all, weight_right, table_step);
          accumulate_s(paramb.L_max, d12, r12[0], r12[1], r12[2], gn12, s_all + n * NUM_OF_ABC);
        }
      }
      for (int n = 0; n <= paramb.n_max_angular; ++n) {
        double* s = s_all + n * NUM_OF_ABC;
        find_q(
          paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123,
          paramb.has_q_233, paramb.has_q_134, paramb.n_max_angular + 1, n,
          s, q.data() + (paramb.n_max_radial + 1));
        for (int abc = 0; abc < NUM_OF_ABC; ++abc) {
          const int d = n * NUM_OF_ABC + abc;
          g_sum_fxyz[
            static_cast<std::size_t>(n1) * (paramb.n_max_angular + 1) * NUM_OF_ABC + d] =
            s[abc];
        }
      }
    } else
#endif
#ifndef USE_TABLE_FOR_RADIAL_FUNCTIONS
    {
      double s_all[MAX_NUM_N * NUM_OF_ABC];
      std::fill(
        s_all, s_all + static_cast<std::size_t>(paramb.n_max_angular + 1) * NUM_OF_ABC, 0.0);
      for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
        const int index = i1 * N + n1;
        const int n2 = g_NL_angular[index];
        const int t2 = g_type[n2];
        const int t12 = t1 * paramb.num_types + t2;
        const double r12[3] = {
          g_x12_angular[index], g_y12_angular[index], g_z12_angular[index]};
        const double d12 =
          sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
        const double rc = paramb.rc_angular_pair[t12];
        const double rcinv = paramb.rcinv_angular_pair[t12];
        double fc12;
        double fcp12 = 0.0;
        double fn12[MAX_NUM_N];
        double fnp12[MAX_NUM_N];
        if (angular_gnp_cache) {
          find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
          find_fn_and_fnp(
            paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
        } else {
          find_fc(rc, rcinv, d12, fc12);
          find_fn(paramb.basis_size_angular, rcinv, d12, fc12, fn12);
        }
        const double* c_pair =
          annmb.c_angular_pair.data() + static_cast<std::size_t>(t12) *
                                           (paramb.n_max_angular + 1) *
                                           (paramb.basis_size_angular + 1);
        const std::size_t cache_base = angular_gnp_cache
          ? static_cast<std::size_t>(angular_edge_offsets[n1] + i1) *
              (paramb.n_max_angular + 1)
          : 0;
        for (int n = 0; n <= paramb.n_max_angular; ++n) {
          double gn12 = 0.0;
          double gnp12 = 0.0;
          const double* c_n = c_pair + n * (paramb.basis_size_angular + 1);
          for (int k = 0; k <= paramb.basis_size_angular; ++k) {
            gn12 += fn12[k] * c_n[k];
            if (angular_gnp_cache) {
              gnp12 += fnp12[k] * c_n[k];
            }
          }
          if (angular_gnp_cache) {
            angular_gn_cache[cache_base + n] = gn12;
            angular_gnp_cache[cache_base + n] = gnp12;
          }
          accumulate_s(
            paramb.L_max, d12, r12[0], r12[1], r12[2], gn12,
            s_all + n * NUM_OF_ABC);
        }
      }
      for (int n = 0; n <= paramb.n_max_angular; ++n) {
        double* s = s_all + n * NUM_OF_ABC;
        find_q(
          paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112,
          paramb.has_q_123, paramb.has_q_233, paramb.has_q_134,
          paramb.n_max_angular + 1, n, s, q.data() + (paramb.n_max_radial + 1));
        for (int abc = 0; abc < NUM_OF_ABC; ++abc) {
          const int d = n * NUM_OF_ABC + abc;
          g_sum_fxyz[
            static_cast<std::size_t>(n1) * (paramb.n_max_angular + 1) * NUM_OF_ABC + d] =
            s[abc];
        }
      }
    }
#else
    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      double s[NUM_OF_ABC] = {0.0};
      for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
        int index = i1 * N + n1;
        int n2 = g_NL_angular[index];
        int t2 = g_type[n2];
        int t12 = t1 * paramb.num_types + t2;
        double r12[3] = {g_x12_angular[index], g_y12_angular[index], g_z12_angular[index]};
        double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
        int index_left, index_right;
        double weight_left, weight_right;
        double rcinv = paramb.rcinv_angular_pair[t12];
        find_index_and_weight(
          d12 * rcinv, index_left, index_right, weight_left, weight_right);
        double table_step = paramb.rc_angular_pair[t12] * table_resolution;
        std::size_t index_left_all =
          table_lookup_index(paramb, index_left, t12, paramb.n_max_angular + 1, n);
        std::size_t index_right_all =
          table_lookup_index(paramb, index_right, t12, paramb.n_max_angular + 1, n);
        double gn12 = interpolate_table_value(
          g_gn_angular, g_gnp_angular, index_left_all, index_right_all, weight_right, table_step);
        accumulate_s(paramb.L_max, d12, r12[0], r12[1], r12[2], gn12, s);
      }
      find_q(
        paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123,
        paramb.has_q_233, paramb.has_q_134, paramb.n_max_angular + 1, n, s,
        q.data() + (paramb.n_max_radial + 1));
      for (int abc = 0; abc < NUM_OF_ABC; ++abc) {
        const int d = n * NUM_OF_ABC + abc;
        g_sum_fxyz[
          static_cast<std::size_t>(n1) * (paramb.n_max_angular + 1) * NUM_OF_ABC + d] =
          s[abc];
      }
    }
#endif

    if (calculating_descriptor) {
      for (int d = 0; d < annmb.dim; ++d) {
        g_descriptor[d * N + n1] = q[d] * paramb.q_scaler[d];
      }
    }

    if (
      calculating_potential || calculating_latent_space || calculating_polarizability ||
      calculating_B_projection) {
      for (int d = 0; d < annmb.dim; ++d) {
        q[d] = q[d] * paramb.q_scaler[d];
      }

      if (use_batched_ann) {
        for (int d = 0; d < annmb.dim; ++d) {
          g_Fp[static_cast<std::size_t>(n1) * annmb.dim + d] = q[d];
        }
        continue;
      }

      double F = 0.0;
      std::array<double, MAX_DIM> Fp = {};
      std::array<double, MAX_NEURON> latent_space = {};

      if (calculating_polarizability) {
        apply_ann_one_layer(
          annmb.dim, annmb.num_neurons1, annmb.w0_pol[t1], annmb.b0_pol[t1], annmb.w1_pol[t1],
          annmb.b1_pol, q.data(), F, Fp.data(), latent_space.data(), false, nullptr);
        g_virial[n1] = F;
        g_virial[n1 + N * 4] = F;
        g_virial[n1 + N * 8] = F;

        for (int d = 0; d < annmb.dim; ++d) {
          Fp[d] = 0.0;
        }
        for (int d = 0; d < annmb.num_neurons1; ++d) {
          latent_space[d] = 0.0;
        }
      }

      if (paramb.version == 5) {
        apply_ann_one_layer_nep5(
          annmb.dim, annmb.num_neurons1, annmb.w0[t1], annmb.b0[t1], annmb.w1[t1], annmb.b1,
          q.data(), F, Fp.data(), latent_space.data());
      } else {
        double* atom_B_projection = calculating_B_projection
          ? g_B_projection + n1 * (annmb.num_neurons1 * (annmb.dim + 2))
          : nullptr;
        apply_ann_model(
          annmb, t1, q.data(), F, Fp.data(), latent_space.data(),
          calculating_B_projection, atom_B_projection);
      }

      if (calculating_latent_space) {
        for (int n = 0; n < annmb.num_neurons1; ++n) {
          g_latent_space[n * N + n1] = latent_space[n];
        }
      }

      if (calculating_potential) {
        g_potential[n1] += F;
      }

      for (int d = 0; d < annmb.dim; ++d) {
        g_Fp[static_cast<std::size_t>(n1) * annmb.dim + d] = Fp[d] * paramb.q_scaler[d];
      }
    }
  }

  if (use_batched_ann) {
#if defined(NEP_ADAPTERS_CPU_USE_CBLAS)
    apply_ann_one_layer_batched_by_type(
      paramb, annmb, N, g_type, g_Fp, g_potential,
      ann_q_group_workspace, ann_hidden_workspace, ann_coeff_workspace, ann_fp_group_workspace);
#endif
  }
}

struct LammpsThreadLocalScratchView {
  int force_rows = 0;
  int num_threads = 1;
  bool dense_rows = false;
  const std::vector<int>* touched_rows = nullptr;
  double* force_private = nullptr;
  double* mforce_private = nullptr;
  double* spin_transfer_private = nullptr;
  double* total_virial_private = nullptr;
  double* virial_private = nullptr;
};

constexpr int kLammpsTotalVirialStride = 8;

inline std::size_t lammps_vector_index(const int row, const int d, const int stride)
{
  (void)stride;
  return static_cast<std::size_t>(row) * 3 + d;
}

inline std::size_t lammps_virial_index(const int row, const int d, const int stride)
{
  (void)stride;
  return static_cast<std::size_t>(row) * 9 + d;
}

inline void add_spin_transfer_soa9(
  const int atom_count,
  const int atom,
  const std::array<double, 3>& rhat,
  const double dist,
  const std::array<double, 3>& grad_sj,
  double* spin_transfer)
{
  if (!spin_transfer) {
    return;
  }
  for (int a = 0; a < 3; ++a) {
    const double rij_a = rhat[a] * dist;
    for (int b = 0; b < 3; ++b) {
      spin_transfer[static_cast<std::size_t>(3 * a + b) * atom_count + atom] -=
        rij_a * grad_sj[b];
    }
  }
}

inline void add_lammps_force3(
  double* force, const int row, const int stride, const double fx, const double fy, const double fz)
{
  force[lammps_vector_index(row, 0, stride)] += fx;
  force[lammps_vector_index(row, 1, stride)] += fy;
  force[lammps_vector_index(row, 2, stride)] += fz;
}

inline void add_lammps_virial9(
  double* virial,
  const int row,
  const int stride,
  const double v00,
  const double v11,
  const double v22,
  const double v01,
  const double v02,
  const double v12,
  const double v10,
  const double v20,
  const double v21)
{
  virial[lammps_virial_index(row, 0, stride)] += v00;
  virial[lammps_virial_index(row, 1, stride)] += v11;
  virial[lammps_virial_index(row, 2, stride)] += v22;
  virial[lammps_virial_index(row, 3, stride)] += v01;
  virial[lammps_virial_index(row, 4, stride)] += v02;
  virial[lammps_virial_index(row, 5, stride)] += v12;
  virial[lammps_virial_index(row, 6, stride)] += v10;
  virial[lammps_virial_index(row, 7, stride)] += v20;
  virial[lammps_virial_index(row, 8, stride)] += v21;
}

struct LammpsAngularEdgeCacheView {
  int num_centers = 0;
  int n_max_angular_plus_1 = 0;
  int* offsets = nullptr;
  int* counts = nullptr;
  int* neighbors = nullptr;
  double* x12 = nullptr;
  double* y12 = nullptr;
  double* z12 = nullptr;
  double* d12 = nullptr;
  double* gn = nullptr;
  double* gnp = nullptr;
};

struct LammpsRadialEdgeCacheView {
  int num_centers = 0;
  int n_max_radial_plus_1 = 0;
  int* offsets = nullptr;
  int* counts = nullptr;
  int* neighbors = nullptr;
  double* x12 = nullptr;
  double* y12 = nullptr;
  double* z12 = nullptr;
  double* d12 = nullptr;
  double* gnp = nullptr;
};

bool lammps_thread_scratch_active(const LammpsThreadLocalScratchView* scratch)
{
  return scratch && scratch->num_threads >= 1 && scratch->force_rows > 0 &&
         scratch->touched_rows && scratch->force_private && scratch->total_virial_private;
}

bool lammps_spin_scratch_active(const LammpsThreadLocalScratchView* scratch)
{
  return lammps_thread_scratch_active(scratch) && scratch->mforce_private;
}

bool lammps_angular_edge_cache_active(const LammpsAngularEdgeCacheView* cache)
{
  return cache && cache->num_centers > 0 && cache->n_max_angular_plus_1 > 0 &&
         cache->offsets && cache->counts && cache->neighbors && cache->x12 && cache->y12 &&
         cache->z12 && cache->d12 && cache->gn && cache->gnp;
}

bool lammps_radial_edge_cache_active(const LammpsRadialEdgeCacheView* cache)
{
  return cache && cache->num_centers > 0 && cache->n_max_radial_plus_1 > 0 &&
         cache->offsets && cache->counts && cache->neighbors && cache->x12 && cache->y12 &&
         cache->z12 && cache->d12 && cache->gnp;
}

bool use_parallel_lammps_scratch_reduce(const LammpsThreadLocalScratchView& scratch)
{
  return scratch.num_threads > 1 && scratch.force_rows >= 256;
}

int angular_sum_fxyz_abc_count(const NEP::ParaMB& paramb)
{
  int count = paramb.L_max * (paramb.L_max + 2);
  if (paramb.has_q_1111) {
    count = std::max(count, 3);
  }
  if (paramb.has_q_222 || paramb.has_q_112) {
    count = std::max(count, 8);
  }
  if (paramb.has_q_123 || paramb.has_q_233) {
    count = std::max(count, 15);
  }
  if (paramb.has_q_134) {
    count = std::max(count, 24);
  }
  return std::min(count, NUM_OF_ABC);
}

#if defined(_OPENMP)
void reduce_thread_local_force_virial(
  const int N,
  const int num_threads,
  const int virial_components,
  const std::vector<double>& fx_private,
  const std::vector<double>& fy_private,
  const std::vector<double>& fz_private,
  const std::vector<double>& virial_private,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  if (g_fx) {
    for (int n = 0; n < N; ++n) {
      double sum = 0.0;
      for (int tid = 0; tid < num_threads; ++tid) {
        sum += fx_private[static_cast<size_t>(tid) * N + n];
      }
      g_fx[n] += sum;
    }
  }

  if (g_fy) {
    for (int n = 0; n < N; ++n) {
      double sum = 0.0;
      for (int tid = 0; tid < num_threads; ++tid) {
        sum += fy_private[static_cast<size_t>(tid) * N + n];
      }
      g_fy[n] += sum;
    }
  }

  if (g_fz) {
    for (int n = 0; n < N; ++n) {
      double sum = 0.0;
      for (int tid = 0; tid < num_threads; ++tid) {
        sum += fz_private[static_cast<size_t>(tid) * N + n];
      }
      g_fz[n] += sum;
    }
  }

  for (int component = 0; component < virial_components; ++component) {
    double* g_virial_component = g_virial + static_cast<size_t>(component) * N;
    for (int n = 0; n < N; ++n) {
      double sum = 0.0;
      for (int tid = 0; tid < num_threads; ++tid) {
        sum += virial_private[
          (static_cast<size_t>(tid) * virial_components + component) * N + n];
      }
      g_virial_component[n] += sum;
    }
  }
}

int infer_lammps_touched_rows(
  const int N,
  int* g_ilist,
  int* g_NN,
  int** g_NL,
  std::vector<int>& touched_rows,
  std::vector<int>& touched_marks,
  int& touched_stamp)
{
  touched_rows.clear();
  if (touched_stamp == std::numeric_limits<int>::max()) {
    std::fill(touched_marks.begin(), touched_marks.end(), 0);
    touched_stamp = 0;
  }
  ++touched_stamp;

  int force_rows = 0;
  auto touch_row = [&](const int row) {
    force_rows = std::max(force_rows, row + 1);
    if (row >= static_cast<int>(touched_marks.size())) {
      touched_marks.resize(row + 1, 0);
    }
    if (touched_marks[row] != touched_stamp) {
      touched_marks[row] = touched_stamp;
      touched_rows.push_back(row);
    }
  };

  for (int ii = 0; ii < N; ++ii) {
    int n1 = g_ilist[ii];
    touch_row(n1);
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      touch_row(g_NL[n1][i1]);
    }
  }
  return force_rows;
}

void zero_lammps_thread_local_scratch(
  const LammpsThreadLocalScratchView& scratch,
  const bool use_virial)
{
  const int force_rows = scratch.force_rows;
  const int num_threads = scratch.num_threads;
  const std::vector<int>& touched_rows = *scratch.touched_rows;

  std::fill(
    scratch.total_virial_private,
    scratch.total_virial_private + static_cast<std::size_t>(num_threads) * kLammpsTotalVirialStride,
    0.0);

  const bool parallel_rows = use_parallel_lammps_scratch_reduce(scratch);
#pragma omp parallel for schedule(static) if (parallel_rows)
  for (int tid = 0; tid < num_threads; ++tid) {
    double* local_force = scratch.force_private + static_cast<std::size_t>(tid) * 3 * force_rows;
    if (scratch.dense_rows) {
      std::fill(local_force, local_force + static_cast<std::size_t>(3) * force_rows, 0.0);
    } else {
      for (int row : touched_rows) {
        local_force[lammps_vector_index(row, 0, force_rows)] = 0.0;
        local_force[lammps_vector_index(row, 1, force_rows)] = 0.0;
        local_force[lammps_vector_index(row, 2, force_rows)] = 0.0;
      }
    }

    if (scratch.mforce_private) {
      double* local_mforce =
        scratch.mforce_private + static_cast<std::size_t>(tid) * 3 * force_rows;
      if (scratch.dense_rows) {
        std::fill(local_mforce, local_mforce + static_cast<std::size_t>(3) * force_rows, 0.0);
      } else {
        for (int row : touched_rows) {
          local_mforce[lammps_vector_index(row, 0, force_rows)] = 0.0;
          local_mforce[lammps_vector_index(row, 1, force_rows)] = 0.0;
          local_mforce[lammps_vector_index(row, 2, force_rows)] = 0.0;
        }
      }
    }

    if (scratch.spin_transfer_private) {
      double* local_spin_transfer =
        scratch.spin_transfer_private + static_cast<std::size_t>(tid) * 9 * force_rows;
      if (scratch.dense_rows) {
        std::fill(
          local_spin_transfer,
          local_spin_transfer + static_cast<std::size_t>(9) * force_rows,
          0.0);
      } else {
        for (int row : touched_rows) {
          for (int d = 0; d < 9; ++d) {
            local_spin_transfer[lammps_virial_index(row, d, force_rows)] = 0.0;
          }
        }
      }
    }

    if (use_virial && scratch.virial_private) {
      double* local_virial = scratch.virial_private + static_cast<std::size_t>(tid) * 9 * force_rows;
      if (scratch.dense_rows) {
        std::fill(local_virial, local_virial + static_cast<std::size_t>(9) * force_rows, 0.0);
      } else {
        for (int row : touched_rows) {
          for (int d = 0; d < 9; ++d) {
            local_virial[lammps_virial_index(row, d, force_rows)] = 0.0;
          }
        }
      }
    }
  }
}

void reduce_lammps_thread_local_force_virial(
  const LammpsThreadLocalScratchView& scratch,
  double** g_force,
  double g_total_virial[6],
  double** g_virial,
  double** g_mforce = nullptr,
  double** g_spin_transfer = nullptr)
{
  const int force_rows = scratch.force_rows;
  const int num_threads = scratch.num_threads;
  const std::vector<int>& touched_rows = *scratch.touched_rows;

  const int rows_to_reduce = scratch.dense_rows ? force_rows : static_cast<int>(touched_rows.size());
  const bool parallel_rows = use_parallel_lammps_scratch_reduce(scratch);
#pragma omp parallel for schedule(static) if (parallel_rows)
  for (int i = 0; i < rows_to_reduce; ++i) {
    const int n = scratch.dense_rows ? i : touched_rows[i];
    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    for (int tid = 0; tid < num_threads; ++tid) {
      const std::size_t base = static_cast<std::size_t>(tid) * 3 * force_rows;
      fx += scratch.force_private[base + lammps_vector_index(n, 0, force_rows)];
      fy += scratch.force_private[base + lammps_vector_index(n, 1, force_rows)];
      fz += scratch.force_private[base + lammps_vector_index(n, 2, force_rows)];
    }
    g_force[n][0] += fx;
    g_force[n][1] += fy;
    g_force[n][2] += fz;
    if (g_mforce && scratch.mforce_private) {
      double mx = 0.0;
      double my = 0.0;
      double mz = 0.0;
      for (int tid = 0; tid < num_threads; ++tid) {
        const std::size_t base = static_cast<std::size_t>(tid) * 3 * force_rows;
        mx += scratch.mforce_private[base + lammps_vector_index(n, 0, force_rows)];
        my += scratch.mforce_private[base + lammps_vector_index(n, 1, force_rows)];
        mz += scratch.mforce_private[base + lammps_vector_index(n, 2, force_rows)];
      }
      g_mforce[n][0] -= mx;
      g_mforce[n][1] -= my;
      g_mforce[n][2] -= mz;
    }
  }

  for (int d = 0; d < 6; ++d) {
    double sum = 0.0;
    for (int tid = 0; tid < num_threads; ++tid) {
      sum += scratch.total_virial_private[
        static_cast<std::size_t>(tid) * kLammpsTotalVirialStride + d];
    }
    g_total_virial[d] += sum;
  }

  if (g_virial && scratch.virial_private) {
#pragma omp parallel for schedule(static) if (parallel_rows)
    for (int i = 0; i < rows_to_reduce; ++i) {
      const int n = scratch.dense_rows ? i : touched_rows[i];
      for (int d = 0; d < 9; ++d) {
        double sum = 0.0;
        for (int tid = 0; tid < num_threads; ++tid) {
          const std::size_t base = static_cast<std::size_t>(tid) * 9 * force_rows;
          sum += scratch.virial_private[base + lammps_virial_index(n, d, force_rows)];
        }
        g_virial[n][d] += sum;
      }
    }
  }

  if (g_spin_transfer && scratch.spin_transfer_private) {
#pragma omp parallel for schedule(static) if (parallel_rows)
    for (int i = 0; i < rows_to_reduce; ++i) {
      const int n = scratch.dense_rows ? i : touched_rows[i];
      for (int d = 0; d < 9; ++d) {
        double sum = 0.0;
        for (int tid = 0; tid < num_threads; ++tid) {
          const std::size_t base = static_cast<std::size_t>(tid) * 9 * force_rows;
          sum += scratch.spin_transfer_private[
            base + lammps_virial_index(n, d, force_rows)];
        }
        g_spin_transfer[n][d] += sum;
      }
    }
  }
}
#endif

void find_force_radial_small_box(
  const bool is_dipole,
  NEP::ParaMB& paramb,
  NEP::ANN& annmb,
  const int N,
  const int* g_NN,
  const int* g_NL,
  const int* g_type,
  const double* g_x12,
  const double* g_y12,
  const double* g_z12,
  const double* g_Fp,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  const double* g_gn_radial,
  const double* g_gnp_radial,
#endif
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  const int* edge_offsets = nullptr,
  const double* gnp_cache = nullptr)
{
  auto evaluate_n1 = [&](
                       const int n1,
                       double* local_fx,
                       double* local_fy,
                       double* local_fz,
                       double* local_virial) {
    int t1 = g_type[n1];
    const double* fp_center = g_Fp + static_cast<std::size_t>(n1) * annmb.dim;
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL[index];
      int t2 = g_type[n2];
      int t12 = t1 * paramb.num_types + t2;
      std::array<double, 3> r12 = {g_x12[index], g_y12[index], g_z12[index]};
      double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      double d12inv = 1.0 / d12;
      std::array<double, 3> f12 = {0.0, 0.0, 0.0};
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      int index_left, index_right;
      double weight_left, weight_right;
      double rcinv = paramb.rcinv_radial_pair[t12];
      find_index_and_weight(
        d12 * rcinv, index_left, index_right, weight_left, weight_right);
      double table_step = paramb.rc_radial_pair[t12] * table_resolution;
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        std::size_t index_left_all =
          table_lookup_index(paramb, index_left, t12, paramb.n_max_radial + 1, n);
        std::size_t index_right_all =
          table_lookup_index(paramb, index_right, t12, paramb.n_max_radial + 1, n);
        double gnp12 = interpolate_table_derivative(
          g_gn_radial, g_gnp_radial, index_left_all, index_right_all, weight_right, table_step);
        double tmp12 = fp_center[n] * gnp12 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
        }
      }
#else
      const double* cached_gnp = gnp_cache
        ? gnp_cache + static_cast<std::size_t>(edge_offsets[n1] + i1) *
                        (paramb.n_max_radial + 1)
        : nullptr;
      std::array<double, MAX_NUM_N> computed_gnp;
      if (!cached_gnp) {
        double fc12, fcp12;
        double rc = paramb.rc_radial_pair[t12];
        double rcinv = paramb.rcinv_radial_pair[t12];
        find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
        std::array<double, MAX_NUM_N> fn12;
        std::array<double, MAX_NUM_N> fnp12;
        find_fn_and_fnp(
          paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12.data(), fnp12.data());
        const double* c_pair =
          annmb.c_radial_pair.data() + static_cast<std::size_t>(t12) *
                                        (paramb.n_max_radial + 1) *
                                        (paramb.basis_size_radial + 1);
        for (int n = 0; n <= paramb.n_max_radial; ++n) {
          double gnp12 = 0.0;
          const double* c_n = c_pair + n * (paramb.basis_size_radial + 1);
          for (int k = 0; k <= paramb.basis_size_radial; ++k) {
            gnp12 += fnp12[k] * c_n[k];
          }
          computed_gnp[n] = gnp12;
        }
        cached_gnp = computed_gnp.data();
      }
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        double tmp12 = fp_center[n] * cached_gnp[n] * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
        }
      }
#endif

      if (local_fx) {
        local_fx[n1] += f12[0];
        local_fx[n2] -= f12[0];
      }

      if (local_fy) {
        local_fy[n1] += f12[1];
        local_fy[n2] -= f12[1];
      }

      if (local_fz) {
        local_fz[n1] += f12[2];
        local_fz[n2] -= f12[2];
      }

      if (!is_dipole) {
        local_virial[n2 + 0 * N] -= r12[0] * f12[0];
        local_virial[n2 + 1 * N] -= r12[0] * f12[1];
        local_virial[n2 + 2 * N] -= r12[0] * f12[2];
        local_virial[n2 + 3 * N] -= r12[1] * f12[0];
        local_virial[n2 + 4 * N] -= r12[1] * f12[1];
        local_virial[n2 + 5 * N] -= r12[1] * f12[2];
        local_virial[n2 + 6 * N] -= r12[2] * f12[0];
        local_virial[n2 + 7 * N] -= r12[2] * f12[1];
        local_virial[n2 + 8 * N] -= r12[2] * f12[2];
      } else {
        double r12_square = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
        local_virial[n2 + 0 * N] -= r12_square * f12[0];
        local_virial[n2 + 1 * N] -= r12_square * f12[1];
        local_virial[n2 + 2 * N] -= r12_square * f12[2];
      }
    }
  };

#if defined(_OPENMP)
  const int num_threads = omp_get_max_threads();
  if (num_threads > 1 && N > 0) {
    const int virial_components = is_dipole ? 3 : 9;
    std::vector<double> fx_private(g_fx ? static_cast<size_t>(num_threads) * N : 0, 0.0);
    std::vector<double> fy_private(g_fy ? static_cast<size_t>(num_threads) * N : 0, 0.0);
    std::vector<double> fz_private(g_fz ? static_cast<size_t>(num_threads) * N : 0, 0.0);
    std::vector<double> virial_private(
      static_cast<size_t>(num_threads) * virial_components * N, 0.0);

#pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      double* local_fx = g_fx ? fx_private.data() + static_cast<size_t>(tid) * N : nullptr;
      double* local_fy = g_fy ? fy_private.data() + static_cast<size_t>(tid) * N : nullptr;
      double* local_fz = g_fz ? fz_private.data() + static_cast<size_t>(tid) * N : nullptr;
      double* local_virial =
        virial_private.data() + static_cast<size_t>(tid) * virial_components * N;
#pragma omp for schedule(static)
      for (int n1 = 0; n1 < N; ++n1) {
        evaluate_n1(n1, local_fx, local_fy, local_fz, local_virial);
      }
    }

    reduce_thread_local_force_virial(
      N, num_threads, virial_components, fx_private, fy_private, fz_private, virial_private, g_fx,
      g_fy, g_fz, g_virial);
    return;
  }
#endif

  for (int n1 = 0; n1 < N; ++n1) {
    evaluate_n1(n1, g_fx, g_fy, g_fz, g_virial);
  }
}

void find_force_angular_small_box(
  const bool is_dipole,
  NEP::ParaMB& paramb,
  NEP::ANN& annmb,
  const int N,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* g_type,
  const double* g_x12,
  const double* g_y12,
  const double* g_z12,
  const double* g_Fp,
  const double* g_sum_fxyz,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  const double* g_gn_angular,
  const double* g_gnp_angular,
#endif
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  const int* edge_offsets = nullptr,
  const double* gn_cache = nullptr,
  const double* gnp_cache = nullptr)
{
  const int angular_sum_stride = (paramb.n_max_angular + 1) * NUM_OF_ABC;
  auto evaluate_n1 = [&](
                       const int n1,
                       double* local_fx,
                       double* local_fy,
                       double* local_fz,
                       double* local_virial) {

    const double* fp_center = g_Fp + static_cast<std::size_t>(n1) * annmb.dim;
    const double* Fp = fp_center + paramb.n_max_radial + 1;
    const double* sum_fxyz = g_sum_fxyz + static_cast<std::size_t>(n1) * angular_sum_stride;
    std::array<double, NUM_OF_ABC * MAX_NUM_N> scaled_sum_fxyz;
    std::array<double, 5 * MAX_NUM_N> q222_derivatives;
    std::array<double, 3 * MAX_NUM_N> q1111_derivatives;
    scale_sum_fxyz_3body_all_n(
      paramb.L_max, paramb.n_max_angular + 1, Fp, sum_fxyz, scaled_sum_fxyz.data());
    scale_f12_q222_q1111_all_n(
      paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.n_max_angular + 1,
      Fp, sum_fxyz, q222_derivatives.data(), q1111_derivatives.data());

    int t1 = g_type[n1];

    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL_angular[n1 + N * i1];
      int t2 = g_type[n2];
      int t12 = t1 * paramb.num_types + t2;
      std::array<double, 3> r12 = {g_x12[index], g_y12[index], g_z12[index]};
      double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      std::array<double, 3> f12 = {0.0, 0.0, 0.0};
      std::array<double, MAX_NUM_N> gn12_all;
      std::array<double, MAX_NUM_N> gnp12_all;
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      int index_left, index_right;
      double weight_left, weight_right;
      double rcinv = paramb.rcinv_angular_pair[t12];
      find_index_and_weight(
        d12 * rcinv, index_left, index_right, weight_left, weight_right);
      double table_step = paramb.rc_angular_pair[t12] * table_resolution;
      for (int n = 0; n <= paramb.n_max_angular; ++n) {
        std::size_t index_left_all =
          table_lookup_index(paramb, index_left, t12, paramb.n_max_angular + 1, n);
        std::size_t index_right_all =
          table_lookup_index(paramb, index_right, t12, paramb.n_max_angular + 1, n);
        double gn12 = interpolate_table_value(
          g_gn_angular, g_gnp_angular, index_left_all, index_right_all, weight_right, table_step);
        double gnp12 = interpolate_table_derivative(
          g_gn_angular, g_gnp_angular, index_left_all, index_right_all, weight_right, table_step);
        gn12_all[n] = gn12;
        gnp12_all[n] = gnp12;
      }
#else
      if (gn_cache) {
        const std::size_t cache_base =
          static_cast<std::size_t>(edge_offsets[n1] + i1) *
          (paramb.n_max_angular + 1);
        for (int n = 0; n <= paramb.n_max_angular; ++n) {
          gn12_all[n] = gn_cache[cache_base + n];
          gnp12_all[n] = gnp_cache[cache_base + n];
        }
      } else {
        double fc12, fcp12;
        double rc = paramb.rc_angular_pair[t12];
        double rcinv = paramb.rcinv_angular_pair[t12];
        find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);

        std::array<double, MAX_NUM_N> fn12;
        std::array<double, MAX_NUM_N> fnp12;
        find_fn_and_fnp(
          paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12.data(), fnp12.data());
        const double* c_pair =
          annmb.c_angular_pair.data() + static_cast<std::size_t>(t12) *
                                         (paramb.n_max_angular + 1) *
                                         (paramb.basis_size_angular + 1);
        for (int n = 0; n <= paramb.n_max_angular; ++n) {
          double gn12 = 0.0;
          double gnp12 = 0.0;
          const double* c_n = c_pair + n * (paramb.basis_size_angular + 1);
          for (int k = 0; k <= paramb.basis_size_angular; ++k) {
            gn12 += fn12[k] * c_n[k];
            gnp12 += fnp12[k] * c_n[k];
          }
          gn12_all[n] = gn12;
          gnp12_all[n] = gnp12;
        }
      }
#endif
      accumulate_f12_contracted_all_n(
        paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112,
        paramb.has_q_123, paramb.has_q_233, paramb.has_q_134, paramb.num_L,
        paramb.n_max_angular + 1, d12, r12.data(), gn12_all.data(), gnp12_all.data(), Fp, sum_fxyz,
        scaled_sum_fxyz.data(), q222_derivatives.data(), q1111_derivatives.data(), f12.data());

      if (local_fx) {
        local_fx[n1] += f12[0];
        local_fx[n2] -= f12[0];
      }

      if (local_fy) {
        local_fy[n1] += f12[1];
        local_fy[n2] -= f12[1];
      }

      if (local_fz) {
        local_fz[n1] += f12[2];
        local_fz[n2] -= f12[2];
      }

      if (!is_dipole) {
        local_virial[n2 + 0 * N] -= r12[0] * f12[0];
        local_virial[n2 + 1 * N] -= r12[0] * f12[1];
        local_virial[n2 + 2 * N] -= r12[0] * f12[2];
        local_virial[n2 + 3 * N] -= r12[1] * f12[0];
        local_virial[n2 + 4 * N] -= r12[1] * f12[1];
        local_virial[n2 + 5 * N] -= r12[1] * f12[2];
        local_virial[n2 + 6 * N] -= r12[2] * f12[0];
        local_virial[n2 + 7 * N] -= r12[2] * f12[1];
        local_virial[n2 + 8 * N] -= r12[2] * f12[2];
      } else {
        double r12_square = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
        local_virial[n2 + 0 * N] -= r12_square * f12[0];
        local_virial[n2 + 1 * N] -= r12_square * f12[1];
        local_virial[n2 + 2 * N] -= r12_square * f12[2];
      }
    }
  };

#if defined(_OPENMP)
  const int num_threads = omp_get_max_threads();
  if (num_threads > 1 && N > 0) {
    const int virial_components = is_dipole ? 3 : 9;
    std::vector<double> fx_private(g_fx ? static_cast<size_t>(num_threads) * N : 0, 0.0);
    std::vector<double> fy_private(g_fy ? static_cast<size_t>(num_threads) * N : 0, 0.0);
    std::vector<double> fz_private(g_fz ? static_cast<size_t>(num_threads) * N : 0, 0.0);
    std::vector<double> virial_private(
      static_cast<size_t>(num_threads) * virial_components * N, 0.0);

#pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      double* local_fx = g_fx ? fx_private.data() + static_cast<size_t>(tid) * N : nullptr;
      double* local_fy = g_fy ? fy_private.data() + static_cast<size_t>(tid) * N : nullptr;
      double* local_fz = g_fz ? fz_private.data() + static_cast<size_t>(tid) * N : nullptr;
      double* local_virial =
        virial_private.data() + static_cast<size_t>(tid) * virial_components * N;
#pragma omp for schedule(static)
      for (int n1 = 0; n1 < N; ++n1) {
        evaluate_n1(n1, local_fx, local_fy, local_fz, local_virial);
      }
    }

    reduce_thread_local_force_virial(
      N, num_threads, virial_components, fx_private, fy_private, fz_private, virial_private, g_fx,
      g_fy, g_fz, g_virial);
    return;
  }
#endif

  for (int n1 = 0; n1 < N; ++n1) {
    evaluate_n1(n1, g_fx, g_fy, g_fz, g_virial);
  }
}

void find_force_ZBL_small_box(
  const int N,
  NEP::ParaMB& paramb,
  const NEP::ZBL& zbl,
  const int* g_NN,
  const int* g_NL,
  const int* g_type,
  const double* g_x12,
  const double* g_y12,
  const double* g_z12,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe)
{
  for (int n1 = 0; n1 < N; ++n1) {
    int type1 = g_type[n1];
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL[index];
      double r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      double d12inv = 1.0 / d12;
      double f, fp;
      int type2 = g_type[n2];
      int t12 = type1 * paramb.num_types + type2;
      double a_inv = paramb.zbl_a_inv_pair[t12];
      double zizj = paramb.zbl_zizj_pair[t12];
      if (zbl.flexibled) {
        int t1, t2;
        if (type1 < type2) {
          t1 = type1;
          t2 = type2;
        } else {
          t1 = type2;
          t2 = type1;
        }
        int zbl_index = t1 * zbl.num_types - (t1 * (t1 - 1)) / 2 + (t2 - t1);
        double ZBL_para[10];
        for (int i = 0; i < 10; ++i) {
          ZBL_para[i] = zbl.para[10 * zbl_index + i];
        }
        find_f_and_fp_zbl(ZBL_para, zizj, a_inv, d12, d12inv, f, fp);
      } else {
        double rc_inner = paramb.zbl_rc_inner_pair[t12];
        double rc_outer = paramb.zbl_rc_outer_pair[t12];
        find_f_and_fp_zbl(zizj, a_inv, rc_inner, rc_outer, d12, d12inv, f, fp);
      }
      double f2 = fp * d12inv * 0.5;
      double f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};
      g_fx[n1] += f12[0];
      g_fy[n1] += f12[1];
      g_fz[n1] += f12[2];
      g_fx[n2] -= f12[0];
      g_fy[n2] -= f12[1];
      g_fz[n2] -= f12[2];
      g_virial[n2 + 0 * N] -= r12[0] * f12[0];
      g_virial[n2 + 1 * N] -= r12[0] * f12[1];
      g_virial[n2 + 2 * N] -= r12[0] * f12[2];
      g_virial[n2 + 3 * N] -= r12[1] * f12[0];
      g_virial[n2 + 4 * N] -= r12[1] * f12[1];
      g_virial[n2 + 5 * N] -= r12[1] * f12[2];
      g_virial[n2 + 6 * N] -= r12[2] * f12[0];
      g_virial[n2 + 7 * N] -= r12[2] * f12[1];
      g_virial[n2 + 8 * N] -= r12[2] * f12[2];
      g_pe[n1] += f * 0.5;
    }
  }
}

void find_descriptor_small_box(
  const bool calculating_potential,
  const bool calculating_descriptor,
  NEP::ParaMB& paramb,
  NEP::ANN& annmb,
  const int N,
  const int* g_NN_radial,
  const int* g_NL_radial,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* g_type,
  const double* g_x12_radial,
  const double* g_y12_radial,
  const double* g_z12_radial,
  const double* g_x12_angular,
  const double* g_y12_angular,
  const double* g_z12_angular,
  double* g_Fp,
  double* g_sum_fxyz,
  double* g_charge,
  double* g_charge_derivative,
  double* g_potential,
  double* g_descriptor)
{
#if defined(_OPENMP)
#pragma omp parallel for
#endif
  for (int n1 = 0; n1 < N; ++n1) {
    int t1 = g_type[n1];
    double q[MAX_DIM] = {0.0};

    for (int i1 = 0; i1 < g_NN_radial[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL_radial[index];
      double r12[3] = {g_x12_radial[index], g_y12_radial[index], g_z12_radial[index]};
      double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);

      double fc12;
      int t2 = g_type[n2];
      double rc = paramb.rc_radial_max;
      double rcinv = 1.0 / rc;
      find_fc(rc, rcinv, d12, fc12);
      double fn12[MAX_NUM_N];
      find_fn(paramb.basis_size_radial, rcinv, d12, fc12, fn12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        double gn12 = 0.0;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index = (n * (paramb.basis_size_radial + 1) + k) * paramb.num_types_sq;
          c_index += t1 * paramb.num_types + t2;
          gn12 += fn12[k] * annmb.c[c_index];
        }
        q[n] += gn12;
      }
    }

    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      double s[NUM_OF_ABC] = {0.0};
      for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
        int index = i1 * N + n1;
        int n2 = g_NL_angular[index];
        double r12[3] = {g_x12_angular[index], g_y12_angular[index], g_z12_angular[index]};
        double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
        int t2 = g_type[n2];
        double fc12;
        double rc = paramb.rc_angular_max;
        double rcinv = 1.0 / rc;
        find_fc(rc, rcinv, d12, fc12);
        double fn12[MAX_NUM_N];
        find_fn(paramb.basis_size_angular, rcinv, d12, fc12, fn12);
        double gn12 = 0.0;
        for (int k = 0; k <= paramb.basis_size_angular; ++k) {
          int c_index = (n * (paramb.basis_size_angular + 1) + k) * paramb.num_types_sq;
          c_index += t1 * paramb.num_types + t2 + paramb.num_c_radial;
          gn12 += fn12[k] * annmb.c[c_index];
        }
        accumulate_s(paramb.L_max, d12, r12[0], r12[1], r12[2], gn12, s);
      }
      find_q(
        paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123,
        paramb.has_q_233, paramb.has_q_134, paramb.n_max_angular + 1, n, s, q + (paramb.n_max_radial + 1));
      for (int abc = 0; abc < NUM_OF_ABC; ++abc) {
        const int d = n * NUM_OF_ABC + abc;
        g_sum_fxyz[
          static_cast<std::size_t>(n1) * (paramb.n_max_angular + 1) * NUM_OF_ABC + d] =
          s[abc];
      }
    }

    if (calculating_descriptor) {
      for (int d = 0; d < annmb.dim; ++d) {
        g_descriptor[d * N + n1] = q[d] * paramb.q_scaler[d];
      }
    }

    if (calculating_potential) {
      for (int d = 0; d < annmb.dim; ++d) {
        q[d] = q[d] * paramb.q_scaler[d];
      }

      double F = 0.0, Fp[MAX_DIM] = {0.0};
      double charge = 0.0;
      double charge_derivative[MAX_DIM] = {0.0};

      apply_ann_one_layer_charge(
        annmb.dim,
        annmb.num_neurons1,
        annmb.w0[t1],
        annmb.b0[t1],
        annmb.w1[t1],
        annmb.b1,
        q,
        F,
        Fp,
        charge,
        charge_derivative);

      if (calculating_potential) {
        g_potential[n1] += F;
        g_charge[n1] = charge;
      }

      for (int d = 0; d < annmb.dim; ++d) {
        g_Fp[static_cast<std::size_t>(n1) * annmb.dim + d] = Fp[d] * paramb.q_scaler[d];
        g_charge_derivative[static_cast<std::size_t>(n1) * annmb.dim + d] =
          charge_derivative[d] * paramb.q_scaler[d];
      }
    }
  }
}

void subtract_mean(const int N, double* values)
{
  double mean = 0.0;
  for (int n = 0; n < N; ++n) {
    mean += values[n];
  }
  mean /= N;
  for (int n = 0; n < N; ++n) {
    values[n] -= mean;
  }
}

void find_force_radial_small_box(
  NEP::ParaMB& paramb,
  NEP::ANN& annmb,
  const int N,
  const int* g_NN,
  const int* g_NL,
  const int* g_type,
  const double* g_x12,
  const double* g_y12,
  const double* g_z12,
  const double* g_Fp,
  const double* g_charge_derivative,
  const double* g_D_real, 
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  for (int n1 = 0; n1 < N; ++n1) {
    int t1 = g_type[n1];
    const double* fp_center = g_Fp + static_cast<std::size_t>(n1) * annmb.dim;
    const double* charge_derivative_center =
      g_charge_derivative + static_cast<std::size_t>(n1) * annmb.dim;
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL[index];
      int t2 = g_type[n2];
      double r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      double d12inv = 1.0 / d12;
      double f12[3] = {0.0};
      double fc12, fcp12;
      double rc = paramb.rc_radial_max;
      double rcinv = 1.0 / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      double fn12[MAX_NUM_N];
      double fnp12[MAX_NUM_N];
      find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        double gnp12 = 0.0;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index = (n * (paramb.basis_size_radial + 1) + k) * paramb.num_types_sq;
          c_index += t1 * paramb.num_types + t2;
          gnp12 += fnp12[k] * annmb.c[c_index];
        }
        const double fp = fp_center[n];
        const double charge_derivative = charge_derivative_center[n];
        double tmp12 = (fp + charge_derivative * g_D_real[n1]) * gnp12 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
        }
      }

      if (g_fx) {
        g_fx[n1] += f12[0];
        g_fx[n2] -= f12[0];
      }

      if (g_fy) {
        g_fy[n1] += f12[1];
        g_fy[n2] -= f12[1];
      }

      if (g_fz) {
        g_fz[n1] += f12[2];
        g_fz[n2] -= f12[2];
      }

      g_virial[n2 + 0 * N] -= r12[0] * f12[0];
      g_virial[n2 + 1 * N] -= r12[0] * f12[1];
      g_virial[n2 + 2 * N] -= r12[0] * f12[2];
      g_virial[n2 + 3 * N] -= r12[1] * f12[0];
      g_virial[n2 + 4 * N] -= r12[1] * f12[1];
      g_virial[n2 + 5 * N] -= r12[1] * f12[2];
      g_virial[n2 + 6 * N] -= r12[2] * f12[0];
      g_virial[n2 + 7 * N] -= r12[2] * f12[1];
      g_virial[n2 + 8 * N] -= r12[2] * f12[2];
    }
  }
}

void find_force_angular_small_box(
  NEP::ParaMB& paramb,
  NEP::ANN& annmb,
  const int N,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* g_type,
  const double* g_x12,
  const double* g_y12,
  const double* g_z12,
  const double* g_Fp,
  const double* g_charge_derivative,
  const double* g_D_real, 
  const double* g_sum_fxyz,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  const int angular_sum_stride = (paramb.n_max_angular + 1) * NUM_OF_ABC;
  for (int n1 = 0; n1 < N; ++n1) {

    double Fp[MAX_DIM_ANGULAR] = {0.0};
    const double* fp_center = g_Fp + static_cast<std::size_t>(n1) * annmb.dim;
    const double* charge_derivative_center =
      g_charge_derivative + static_cast<std::size_t>(n1) * annmb.dim;
    const double* sum_fxyz = g_sum_fxyz + static_cast<std::size_t>(n1) * angular_sum_stride;
    for (int d = 0; d < paramb.dim_angular; ++d) {
      const int fp_index = paramb.n_max_radial + 1 + d;
      Fp[d] = fp_center[fp_index] + charge_derivative_center[fp_index] * g_D_real[n1];
    }

    int t1 = g_type[n1];

    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL_angular[n1 + N * i1];
      double r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      double f12[3] = {0.0};
      int t2 = g_type[n2];
      double fc12, fcp12;
      double rc = paramb.rc_angular_max;
      double rcinv = 1.0 / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);

      double fn12[MAX_NUM_N];
      double fnp12[MAX_NUM_N];
      find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_angular; ++n) {
        double gn12 = 0.0;
        double gnp12 = 0.0;
        for (int k = 0; k <= paramb.basis_size_angular; ++k) {
          int c_index = (n * (paramb.basis_size_angular + 1) + k) * paramb.num_types_sq;
          c_index += t1 * paramb.num_types + t2 + paramb.num_c_radial;
          gn12 += fn12[k] * annmb.c[c_index];
          gnp12 += fnp12[k] * annmb.c[c_index];
        }
        accumulate_f12(
          paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123,
          paramb.has_q_233, paramb.has_q_134, paramb.num_L, n, paramb.n_max_angular + 1, d12, r12, gn12, gnp12,
          Fp, sum_fxyz, f12);
      }

      if (g_fx) {
        g_fx[n1] += f12[0];
        g_fx[n2] -= f12[0];
      }

      if (g_fy) {
        g_fy[n1] += f12[1];
        g_fy[n2] -= f12[1];
      }

      if (g_fz) {
        g_fz[n1] += f12[2];
        g_fz[n2] -= f12[2];
      }

      g_virial[n2 + 0 * N] -= r12[0] * f12[0];
      g_virial[n2 + 1 * N] -= r12[0] * f12[1];
      g_virial[n2 + 2 * N] -= r12[0] * f12[2];
      g_virial[n2 + 3 * N] -= r12[1] * f12[0];
      g_virial[n2 + 4 * N] -= r12[1] * f12[1];
      g_virial[n2 + 5 * N] -= r12[1] * f12[2];
      g_virial[n2 + 6 * N] -= r12[2] * f12[0];
      g_virial[n2 + 7 * N] -= r12[2] * f12[1];
      g_virial[n2 + 8 * N] -= r12[2] * f12[2];
    }
  }
}

void find_bec_diagonal(const int N, const double* g_q, double* g_bec)
{
  for (int n1 = 0; n1 < N; ++n1) {
    g_bec[n1 + N * 0] = g_q[n1];
    g_bec[n1 + N * 1] = 0.0;
    g_bec[n1 + N * 2] = 0.0;
    g_bec[n1 + N * 3] = 0.0;
    g_bec[n1 + N * 4] = g_q[n1];
    g_bec[n1 + N * 5] = 0.0;
    g_bec[n1 + N * 6] = 0.0;
    g_bec[n1 + N * 7] = 0.0;
    g_bec[n1 + N * 8] = g_q[n1];
  }
}

void find_bec_radial_small_box(
  const NEP::ParaMB paramb,
  const NEP::ANN annmb,
  const int N,
  const int* g_NN,
  const int* g_NL,
  const int* g_type,
  const double* g_x12,
  const double* g_y12,
  const double* g_z12,
  const double* g_charge_derivative,
  double* g_bec)
{
  for (int n1 = 0; n1 < N; ++n1) {
    int t1 = g_type[n1];
    const double* charge_derivative_center =
      g_charge_derivative + static_cast<std::size_t>(n1) * annmb.dim;
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL[index];
      int t2 = g_type[n2];
      double r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      double d12inv = 1.0 / d12;
      double fc12, fcp12;
      double rc = paramb.rc_radial_max;
      double rcinv = 1.0 / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      double fn12[MAX_NUM_N];
      double fnp12[MAX_NUM_N];
      double f12[3] = {0.0};

      find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        double gnp12 = 0.0;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index = (n * (paramb.basis_size_radial + 1) + k) * paramb.num_types_sq;
          c_index += t1 * paramb.num_types + t2;
          gnp12 += fnp12[k] * annmb.c[c_index];
        }
        const double charge_derivative = charge_derivative_center[n];
        const double tmp12 = charge_derivative * gnp12 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
        }
      }

      double bec_xx = 0.5* (r12[0] * f12[0]);
      double bec_xy = 0.5* (r12[0] * f12[1]);
      double bec_xz = 0.5* (r12[0] * f12[2]);
      double bec_yx = 0.5* (r12[1] * f12[0]);
      double bec_yy = 0.5* (r12[1] * f12[1]);
      double bec_yz = 0.5* (r12[1] * f12[2]);
      double bec_zx = 0.5* (r12[2] * f12[0]);
      double bec_zy = 0.5* (r12[2] * f12[1]);
      double bec_zz = 0.5* (r12[2] * f12[2]);

      g_bec[n1] += bec_xx;
      g_bec[n1 + N] += bec_xy;
      g_bec[n1 + N * 2] += bec_xz;
      g_bec[n1 + N * 3] += bec_yx;
      g_bec[n1 + N * 4] += bec_yy;
      g_bec[n1 + N * 5] += bec_yz;
      g_bec[n1 + N * 6] += bec_zx;
      g_bec[n1 + N * 7] += bec_zy;
      g_bec[n1 + N * 8] += bec_zz;

      g_bec[n2] -= bec_xx;
      g_bec[n2 + N] -= bec_xy;
      g_bec[n2 + N * 2] -= bec_xz;
      g_bec[n2 + N * 3] -= bec_yx;
      g_bec[n2 + N * 4] -= bec_yy;
      g_bec[n2 + N * 5] -= bec_yz;
      g_bec[n2 + N * 6] -= bec_zx;
      g_bec[n2 + N * 7] -= bec_zy;
      g_bec[n2 + N * 8] -= bec_zz;
    }
  }
}

void find_bec_angular_small_box(
  NEP::ParaMB paramb,
  NEP::ANN annmb,
  const int N,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* g_type,
  const double* g_x12,
  const double* g_y12,
  const double* g_z12,
  const double* g_charge_derivative,
  const double* g_sum_fxyz,
  double* g_bec)
{
  const int angular_sum_stride = (paramb.n_max_angular + 1) * NUM_OF_ABC;
  for (int n1 = 0; n1 < N; ++n1) {
    const double* charge_derivative_center =
      g_charge_derivative + static_cast<std::size_t>(n1) * annmb.dim;
    const double* Fp = charge_derivative_center + paramb.n_max_radial + 1;
    const double* sum_fxyz = g_sum_fxyz + static_cast<std::size_t>(n1) * angular_sum_stride;
    int t1 = g_type[n1];
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL_angular[index];
      double r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      double f12[3] = {0.0};
      double fc12, fcp12;
      int t2 = g_type[n2];
      double rc = paramb.rc_angular_max;
      double rcinv = 1.0 / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);

      double fn12[MAX_NUM_N];
      double fnp12[MAX_NUM_N];
      find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_angular; ++n) {
        double gn12 = 0.0;
        double gnp12 = 0.0;
        for (int k = 0; k <= paramb.basis_size_angular; ++k) {
          int c_index = (n * (paramb.basis_size_angular + 1) + k) * paramb.num_types_sq;
          c_index += t1 * paramb.num_types + t2 + paramb.num_c_radial;
          gn12 += fn12[k] * annmb.c[c_index];
          gnp12 += fnp12[k] * annmb.c[c_index];
        }
        accumulate_f12(
          paramb.L_max,
          paramb.num_L,
          n,
          paramb.n_max_angular + 1,
          d12,
          r12,
          gn12,
          gnp12,
          Fp,
          sum_fxyz,
          f12);
      }

      double bec_xx = 0.5* (r12[0] * f12[0]);
      double bec_xy = 0.5* (r12[0] * f12[1]);
      double bec_xz = 0.5* (r12[0] * f12[2]);
      double bec_yx = 0.5* (r12[1] * f12[0]);
      double bec_yy = 0.5* (r12[1] * f12[1]);
      double bec_yz = 0.5* (r12[1] * f12[2]);
      double bec_zx = 0.5* (r12[2] * f12[0]);
      double bec_zy = 0.5* (r12[2] * f12[1]);
      double bec_zz = 0.5* (r12[2] * f12[2]);

      g_bec[n1] += bec_xx;
      g_bec[n1 + N] += bec_xy;
      g_bec[n1 + N * 2] += bec_xz;
      g_bec[n1 + N * 3] += bec_yx;
      g_bec[n1 + N * 4] += bec_yy;
      g_bec[n1 + N * 5] += bec_yz;
      g_bec[n1 + N * 6] += bec_zx;
      g_bec[n1 + N * 7] += bec_zy;
      g_bec[n1 + N * 8] += bec_zz;

      g_bec[n2] -= bec_xx;
      g_bec[n2 + N] -= bec_xy;
      g_bec[n2 + N * 2] -= bec_xz;
      g_bec[n2 + N * 3] -= bec_yx;
      g_bec[n2 + N * 4] -= bec_yy;
      g_bec[n2 + N * 5] -= bec_yz;
      g_bec[n2 + N * 6] -= bec_zx;
      g_bec[n2 + N * 7] -= bec_zy;
      g_bec[n2 + N * 8] -= bec_zz;
    }
  }
}

void scale_bec(const int N, const double* sqrt_epsilon_inf, double* g_bec)
{
  for (int n1 = 0; n1 < N; ++n1) {
    for (int d = 0; d < 9; ++d) {
      g_bec[n1 + N * d] *= sqrt_epsilon_inf[0];
    }
  }
}

void find_force_charge_real_space_only_small_box(
  const int N,
  const NEP::Charge_Para charge_para,
  const int* g_NN,
  const int* g_NL,
  const double* g_charge,
  const double* g_x12,
  const double* g_y12,
  const double* g_z12,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe,
  double* g_D_real)
{
  for (int n1 = 0; n1 < N; ++n1) {
    double s_fx = 0.0;
    double s_fy = 0.0;
    double s_fz = 0.0;
    double s_sxx = 0.0;
    double s_sxy = 0.0;
    double s_sxz = 0.0;
    double s_syx = 0.0;
    double s_syy = 0.0;
    double s_syz = 0.0;
    double s_szx = 0.0;
    double s_szy = 0.0;
    double s_szz = 0.0;
    double q1 = g_charge[n1];
    double s_pe = 0; // no self energy
    double D_real = 0; // no self energy

    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL[index];
      double q2 = g_charge[n2];
      double qq = q1 * q2;
      double r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      double d12inv = 1.0 / d12;

      double erfc_r = erfc(charge_para.alpha * d12) * d12inv;
      D_real += q2 * (erfc_r + charge_para.A * d12 + charge_para.B);
      s_pe += 0.5 * qq * (erfc_r + charge_para.A * d12 + charge_para.B);
      double f2 = erfc_r + charge_para.two_alpha_over_sqrt_pi * exp(-charge_para.alpha * charge_para.alpha * d12 * d12);
      f2 = -0.5 * K_C_SP * qq * (f2 * d12inv * d12inv - charge_para.A * d12inv);
      double f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};
      double f21[3] = {-r12[0] * f2, -r12[1] * f2, -r12[2] * f2};

      s_fx += f12[0] - f21[0];
      s_fy += f12[1] - f21[1];
      s_fz += f12[2] - f21[2];
      s_sxx -= r12[0] * f12[0];
      s_sxy -= r12[0] * f12[1];
      s_sxz -= r12[0] * f12[2];
      s_syx -= r12[1] * f12[0];
      s_syy -= r12[1] * f12[1];
      s_syz -= r12[1] * f12[2];
      s_szx -= r12[2] * f12[0];
      s_szy -= r12[2] * f12[1];
      s_szz -= r12[2] * f12[2];
    }
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    g_virial[n1 + 0 * N] += s_sxx;
    g_virial[n1 + 1 * N] += s_sxy;
    g_virial[n1 + 2 * N] += s_sxz;
    g_virial[n1 + 3 * N] += s_syx;
    g_virial[n1 + 4 * N] += s_syy;
    g_virial[n1 + 5 * N] += s_syz;
    g_virial[n1 + 6 * N] += s_szx;
    g_virial[n1 + 7 * N] += s_szy;
    g_virial[n1 + 8 * N] += s_szz;
    g_D_real[n1] = K_C_SP * D_real;
    g_pe[n1] += K_C_SP * s_pe;
  }
}

void find_force_charge_real_space_small_box(
  const int N,
  const NEP::Charge_Para charge_para,
  const int* g_NN,
  const int* g_NL,
  const double* g_charge,
  const double* g_x12,
  const double* g_y12,
  const double* g_z12,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe,
  double* g_D_real)
{
  for (int n1 = 0; n1 < N; ++n1) {
    double s_fx = 0.0;
    double s_fy = 0.0;
    double s_fz = 0.0;
    double s_sxx = 0.0;
    double s_sxy = 0.0;
    double s_sxz = 0.0;
    double s_syx = 0.0;
    double s_syy = 0.0;
    double s_syz = 0.0;
    double s_szx = 0.0;
    double s_szy = 0.0;
    double s_szz = 0.0;
    double q1 = g_charge[n1];
    double s_pe = -charge_para.two_alpha_over_sqrt_pi * 0.5 * q1 * q1; // self energy part
    double D_real = -q1 * charge_para.two_alpha_over_sqrt_pi; // self energy part

    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL[index];
      double q2 = g_charge[n2];
      double qq = q1 * q2;
      double r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      double d12inv = 1.0 / d12;

      double erfc_r = erfc(charge_para.alpha * d12) * d12inv;
      D_real += q2 * erfc_r;
      s_pe += 0.5 * qq * erfc_r;
      double f2 = erfc_r + charge_para.two_alpha_over_sqrt_pi * exp(-charge_para.alpha * charge_para.alpha * d12 * d12);
      f2 *= -0.5 * K_C_SP * qq * d12inv * d12inv;
      double f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};
      double f21[3] = {-r12[0] * f2, -r12[1] * f2, -r12[2] * f2};

      s_fx += f12[0] - f21[0];
      s_fy += f12[1] - f21[1];
      s_fz += f12[2] - f21[2];
      s_sxx -= r12[0] * f12[0];
      s_sxy -= r12[0] * f12[1];
      s_sxz -= r12[0] * f12[2];
      s_syx -= r12[1] * f12[0];
      s_syy -= r12[1] * f12[1];
      s_syz -= r12[1] * f12[2];
      s_szx -= r12[2] * f12[0];
      s_szy -= r12[2] * f12[1];
      s_szz -= r12[2] * f12[2];
    }
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    g_virial[n1 + 0 * N] += s_sxx;
    g_virial[n1 + 1 * N] += s_sxy;
    g_virial[n1 + 2 * N] += s_sxz;
    g_virial[n1 + 3 * N] += s_syx;
    g_virial[n1 + 4 * N] += s_syy;
    g_virial[n1 + 5 * N] += s_syz;
    g_virial[n1 + 6 * N] += s_szx;
    g_virial[n1 + 7 * N] += s_szy;
    g_virial[n1 + 8 * N] += s_szz;
    g_D_real[n1] += K_C_SP * D_real;
    g_pe[n1] += K_C_SP * s_pe;
  }
}

void find_dftd3_coordination_number(
  NEP::DFTD3& dftd3,
  const int N,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* g_type,
  const double* g_x12,
  const double* g_y12,
  const double* g_z12)
{
#if defined(_OPENMP)
#pragma omp parallel for
#endif
  for (int n1 = 0; n1 < N; ++n1) {
    int z1 = dftd3.atomic_number[g_type[n1]];
    double R_cov_1 = dftd3para::Bohr * dftd3para::covalent_radius[z1];
    double cn_temp = 0.0;
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL_angular[index];
      int z2 = dftd3.atomic_number[g_type[n2]];
      double R_cov_2 = dftd3para::Bohr * dftd3para::covalent_radius[z2];
      double r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      double d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      cn_temp += 1.0 / (exp(-16.0 * ((R_cov_1 + R_cov_2) / d12 - 1.0)) + 1.0);
    }
    dftd3.cn[n1] = cn_temp;
  }
}

void add_dftd3_force(
  NEP::DFTD3& dftd3,
  const int N,
  const int* g_NN_radial,
  const int* g_NL_radial,
  const int* g_type,
  const double* g_x12,
  const double* g_y12,
  const double* g_z12,
  double* g_potential,
  double* g_force,
  double* g_virial)
{
  for (int n1 = 0; n1 < N; ++n1) {
    int z1 = dftd3.atomic_number[g_type[n1]];
    int num_cn_1 = dftd3para::num_cn[z1];
    double dc6_sum = 0.0;
    double dc8_sum = 0.0;
    for (int i1 = 0; i1 < g_NN_radial[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL_radial[index];
      int z2 = dftd3.atomic_number[g_type[n2]];
      int z_small = z1, z_large = z2;
      if (z1 > z2) {
        z_small = z2;
        z_large = z1;
      }
      int z12 = z_small * dftd3para::max_elem - (z_small * (z_small - 1)) / 2 + (z_large - z_small);
      double r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      double d12_2 = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
      double d12_4 = d12_2 * d12_2;
      double d12_6 = d12_4 * d12_2;
      double d12_8 = d12_6 * d12_2;
      double c6 = 0.0;
      double dc6 = 0.0;
      int num_cn_2 = dftd3para::num_cn[z2];
      if (num_cn_1 == 1 && num_cn_2 == 1) {
        c6 = dftd3para::c6_ref[z12 * dftd3para::max_cn2];
      } else {
        double W = 0.0;
        double dW = 0.0;
        double Z = 0.0;
        double dZ = 0.0;
        for (int i = 0; i < num_cn_1; ++i) {
          for (int j = 0; j < num_cn_2; ++j) {
            double diff_i = dftd3.cn[n1] - dftd3para::cn_ref[z1 * dftd3para::max_cn + i];
            double diff_j = dftd3.cn[n2] - dftd3para::cn_ref[z2 * dftd3para::max_cn + j];
            double L_ij = exp(-4.0 * (diff_i * diff_i + diff_j * diff_j));
            W += L_ij;
            dW += L_ij * (-8.0 * diff_i);
            double c6_ref_ij =
              (z1 < z2) ? dftd3para::c6_ref[z12 * dftd3para::max_cn2 + i * dftd3para::max_cn + j]
                        : dftd3para::c6_ref[z12 * dftd3para::max_cn2 + j * dftd3para::max_cn + i];
            Z += c6_ref_ij * L_ij;
            dZ += c6_ref_ij * L_ij * (-8.0 * diff_i);
          }
        }
        if (W < 1.0e-30) {
          int i = num_cn_1 - 1;
          int j = num_cn_2 - 1;
          c6 = (z1 < z2) ? dftd3para::c6_ref[z12 * dftd3para::max_cn2 + i * dftd3para::max_cn + j]
                         : dftd3para::c6_ref[z12 * dftd3para::max_cn2 + j * dftd3para::max_cn + i];
        } else {
          W = 1.0 / W;
          c6 = Z * W;
          dc6 = dZ * W - c6 * dW * W;
        }
      }

      c6 *= dftd3para::HartreeBohr6;
      dc6 *= dftd3para::HartreeBohr6;
      double c8_over_c6 = 3.0 * dftd3para::r2r4[z1] * dftd3para::r2r4[z2] * dftd3para::Bohr2;
      double c8 = c6 * c8_over_c6;
      double damp = dftd3.a1 * sqrt(c8_over_c6) + dftd3.a2;
      double damp_2 = damp * damp;
      double damp_4 = damp_2 * damp_2;
      double damp_6 = 1.0 / (d12_6 + damp_4 * damp_2);
      double damp_8 = 1.0 / (d12_8 + damp_4 * damp_4);
      g_potential[n1] -= (dftd3.s6 * c6 * damp_6 + dftd3.s8 * c8 * damp_8) * 0.5;
      double f2 = dftd3.s6 * c6 * 3.0 * d12_4 * (damp_6 * damp_6) +
                  dftd3.s8 * c8 * 4.0 * d12_6 * (damp_8 * damp_8);
      double f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};
      g_force[n1 + 0 * N] += f12[0];
      g_force[n1 + 1 * N] += f12[1];
      g_force[n1 + 2 * N] += f12[2];
      g_force[n2 + 0 * N] -= f12[0];
      g_force[n2 + 1 * N] -= f12[1];
      g_force[n2 + 2 * N] -= f12[2];
      g_virial[n2 + 0 * N] -= r12[0] * f12[0];
      g_virial[n2 + 1 * N] -= r12[0] * f12[1];
      g_virial[n2 + 2 * N] -= r12[0] * f12[2];
      g_virial[n2 + 3 * N] -= r12[1] * f12[0];
      g_virial[n2 + 4 * N] -= r12[1] * f12[1];
      g_virial[n2 + 5 * N] -= r12[1] * f12[2];
      g_virial[n2 + 6 * N] -= r12[2] * f12[0];
      g_virial[n2 + 7 * N] -= r12[2] * f12[1];
      g_virial[n2 + 8 * N] -= r12[2] * f12[2];
      dc6_sum += dc6 * dftd3.s6 * damp_6;
      dc8_sum += dc6 * c8_over_c6 * dftd3.s8 * damp_8;
    }
    dftd3.dc6_sum[n1] = dc6_sum;
    dftd3.dc8_sum[n1] = dc8_sum;
  }
}

void add_dftd3_force_extra(
  const NEP::DFTD3& dftd3,
  const int N,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* g_type,
  const double* g_x12,
  const double* g_y12,
  const double* g_z12,
  double* g_force,
  double* g_virial)
{
  for (int n1 = 0; n1 < N; ++n1) {
    int z1 = dftd3.atomic_number[g_type[n1]];
    double R_cov_1 = dftd3para::Bohr * dftd3para::covalent_radius[z1];
    double dc6_sum = dftd3.dc6_sum[n1];
    double dc8_sum = dftd3.dc8_sum[n1];
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      int index = i1 * N + n1;
      int n2 = g_NL_angular[index];
      int z2 = dftd3.atomic_number[g_type[n2]];
      double R_cov_2 = dftd3para::Bohr * dftd3para::covalent_radius[z2];
      double r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      double d12_2 = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
      double d12 = sqrt(d12_2);
      double cn_exp_factor = exp(-16.0 * ((R_cov_1 + R_cov_2) / d12 - 1.0));
      double f2 = cn_exp_factor * 16.0 * (R_cov_1 + R_cov_2) * (dc6_sum + dc8_sum); // not 8.0
      f2 /= (cn_exp_factor + 1.0) * (cn_exp_factor + 1.0) * d12 * d12_2;
      double f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};
      g_force[n1 + 0 * N] += f12[0];
      g_force[n1 + 1 * N] += f12[1];
      g_force[n1 + 2 * N] += f12[2];
      g_force[n2 + 0 * N] -= f12[0];
      g_force[n2 + 1 * N] -= f12[1];
      g_force[n2 + 2 * N] -= f12[2];
      g_virial[n2 + 0 * N] -= r12[0] * f12[0];
      g_virial[n2 + 1 * N] -= r12[0] * f12[1];
      g_virial[n2 + 2 * N] -= r12[0] * f12[2];
      g_virial[n2 + 3 * N] -= r12[1] * f12[0];
      g_virial[n2 + 4 * N] -= r12[1] * f12[1];
      g_virial[n2 + 5 * N] -= r12[1] * f12[2];
      g_virial[n2 + 6 * N] -= r12[2] * f12[0];
      g_virial[n2 + 7 * N] -= r12[2] * f12[1];
      g_virial[n2 + 8 * N] -= r12[2] * f12[2];
    }
  }
}

void find_descriptor_for_lammps(
  NEP::ParaMB& paramb,
  NEP::ANN& annmb,
  int nlocal,
  int N,
  int* g_ilist,
  int* g_NN,
  int** g_NL,
  int* g_type,
  int* type_map,
  double** g_pos,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  const double* g_gn_radial,
  const double* g_gnp_radial,
  const double* g_gn_angular,
  const double* g_gnp_angular,
#endif
  double* g_Fp,
  double* g_sum_fxyz,
  double& g_total_potential,
  double* g_potential,
  LammpsRadialEdgeCacheView* radial_cache,
  LammpsAngularEdgeCacheView* angular_cache,
  std::vector<double>& ann_q_group_workspace,
  std::vector<double>& ann_hidden_workspace,
  std::vector<double>& ann_coeff_workspace,
  std::vector<double>& ann_fp_group_workspace,
  double* g_descriptor = nullptr,
  bool skip_ann = false,
  double* g_descriptor_aos = nullptr,
  int* max_touched_row_out = nullptr,
  bool* missing_table_pair_out = nullptr)
{
  double total_potential = 0.0;
  int max_touched_row = -1;
  std::atomic<bool> missing_table_pair{false};
  const int n_max_radial_plus_1 = paramb.n_max_radial + 1;
  const int n_max_angular_plus_1 = paramb.n_max_angular + 1;
  const int angular_abc_count = angular_sum_fxyz_abc_count(paramb);
  const int lmax_abc_count =
    paramb.L_max > 0 ? std::min(paramb.L_max * (paramb.L_max + 2), NUM_OF_ABC) : 0;
  const bool use_radial_cache =
    lammps_radial_edge_cache_active(radial_cache) &&
    radial_cache->num_centers == N &&
    radial_cache->n_max_radial_plus_1 == n_max_radial_plus_1;
  const bool use_angular_cache =
    lammps_angular_edge_cache_active(angular_cache) &&
    angular_cache->num_centers == N &&
    angular_cache->n_max_angular_plus_1 == n_max_angular_plus_1;
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  (void)g_gnp_radial;
  (void)g_gnp_angular;
  const bool check_missing_table_pair =
    missing_table_pair_out != nullptr &&
    paramb.table_pair_count < paramb.num_types_sq;
#else
  (void)missing_table_pair_out;
#endif
#if defined(NEP_ADAPTERS_CPU_USE_CBLAS)
  const bool use_batched_ann = !skip_ann && paramb.version != 5;
#else
  const bool use_batched_ann = false;
#endif
  // Defer per-atom potential accumulation when a missing radial-table pair can trigger
  // a full retry, so partially evaluated centers never double-accumulate g_potential.
  const bool defer_scalar_potential =
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    check_missing_table_pair && !skip_ann && !use_batched_ann && g_potential != nullptr;
#else
    false;
#endif
  std::vector<double> deferred_potential(
    defer_scalar_potential ? static_cast<std::size_t>(N) : 0, 0.0);
  const bool phase_timing = nep_phase_timer_enabled();
  auto phase_mark = NepPhaseClock::now();
#if defined(_OPENMP)
#pragma omp parallel reduction(+:total_potential)
#endif
  {
    int local_max_touched_row = -1;
#if defined(_OPENMP)
#pragma omp for
#endif
    for (int ii = 0; ii < N; ++ii) {
      const int n1 = g_ilist[ii];
      if (n1 > local_max_touched_row) {
        local_max_touched_row = n1;
      }
      const int t1 = type_map[g_type[n1]]; // from LAMMPS to NEP convention
      const int t1_base = t1 * static_cast<int>(paramb.num_types);
      const double x1 = g_pos[n1][0];
      const double y1 = g_pos[n1][1];
      const double z1 = g_pos[n1][2];
      const int nn = g_NN[n1];
      const int* nl = g_NL[n1];
      double q[MAX_DIM] = {0.0};

      const int radial_begin = use_radial_cache ? radial_cache->offsets[ii] : 0;
      const int angular_begin = use_angular_cache ? angular_cache->offsets[ii] : 0;
      int radial_out = radial_begin;
      int angular_out = angular_begin;

      double s_all[MAX_NUM_N * NUM_OF_ABC];
      std::fill(s_all, s_all + static_cast<std::size_t>(n_max_angular_plus_1) * NUM_OF_ABC, 0.0);

#if defined(NEP_CPU_HAS_LMAX4_EDGE_SIMD)
      const bool use_edge_simd = (paramb.L_max >= 1 && paramb.L_max <= 8);
      Lmax4EdgeVec s_vec[MAX_NUM_N * NUM_OF_ABC];
      double x12_block[lmax4_edge_simd_width];
      double y12_block[lmax4_edge_simd_width];
      double z12_block[lmax4_edge_simd_width];
      double d12_block[lmax4_edge_simd_width];
      double gn_block[MAX_NUM_N][lmax4_edge_simd_width];
      int lanes = 0;
      if (use_edge_simd) {
        std::fill(
          s_vec, s_vec + static_cast<std::size_t>(n_max_angular_plus_1) * lmax_abc_count,
          vec_set1_f64(0.0));
      }
      auto flush_edge_block = [&]() {
        if (lanes == lmax4_edge_simd_width) {
          Lmax4EdgeVec s_terms[NUM_OF_ABC];
          compute_s_edge_terms_simd(
            paramb.L_max, x12_block, y12_block, z12_block, d12_block, s_terms);
          for (int n = 0; n < n_max_angular_plus_1; ++n) {
            accumulate_s_edge_terms_vec(
              lmax_abc_count, s_terms, gn_block[n], s_vec + n * lmax_abc_count);
          }
        } else {
          for (int lane = 0; lane < lanes; ++lane) {
            double s_unit[NUM_OF_ABC];
            compute_s_unit(
              paramb.L_max, d12_block[lane], x12_block[lane], y12_block[lane], z12_block[lane],
              s_unit);
            for (int n = 0; n < n_max_angular_plus_1; ++n) {
              const double gn12 = gn_block[n][lane];
              double* s_row = s_all + n * NUM_OF_ABC;
              for (int abc = 0; abc < lmax_abc_count; ++abc) {
                s_row[abc] += gn12 * s_unit[abc];
              }
            }
          }
        }
        lanes = 0;
      };
#endif

    constexpr int kEdgeChunk = 64;
    int c_n2[kEdgeChunk];
    int c_t12[kEdgeChunk];
    unsigned char c_flags[kEdgeChunk];
    double c_dx[kEdgeChunk];
    double c_dy[kEdgeChunk];
    double c_dz[kEdgeChunk];
    double c_d12sq[kEdgeChunk];
    double c_d12[kEdgeChunk];
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    std::size_t c_tpair[kEdgeChunk];
    std::size_t c_rad_base[kEdgeChunk];
    std::size_t c_ang_base[kEdgeChunk];
    double c_rad_w[kEdgeChunk];
    double c_ang_w[kEdgeChunk];
    const std::size_t rad_stride = static_cast<std::size_t>(2 * n_max_radial_plus_1);
    const std::size_t ang_stride = static_cast<std::size_t>(2 * n_max_angular_plus_1);
    const bool rad_prefetch_second = (4 * n_max_radial_plus_1 > 8);
    const bool ang_prefetch_second = (4 * n_max_angular_plus_1 > 8);
#endif

    auto process_active_chunk = [&](const int active_count) {
      if (active_count <= 0) {
        return;
      }
      int k = 0;
#if defined(NEP_CPU_HAS_LMAX4_EDGE_SIMD)
      for (; k + lmax4_edge_simd_width <= active_count; k += lmax4_edge_simd_width) {
        vec_store_f64(c_d12 + k, vec_sqrt_f64(vec_load_f64(c_d12sq + k)));
      }
#endif
      for (; k < active_count; ++k) {
        c_d12[k] = sqrt(c_d12sq[k]);
      }

#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      for (int e = 0; e < active_count; ++e) {
        const unsigned char fl = c_flags[e];
        const int t12 = c_t12[e];
        const double d12 = c_d12[e];
        const std::size_t table_pair_off = c_tpair[e] * static_cast<std::size_t>(table_length);
        if (fl & 1u) {
          int index_left, index_right;
          double weight_left, weight_right;
          find_index_and_weight(
            d12 * paramb.rcinv_radial_pair[t12], index_left, index_right, weight_left,
            weight_right);
          c_rad_base[e] = (table_pair_off + static_cast<std::size_t>(index_left)) * rad_stride;
          c_rad_w[e] = weight_right;
        }
        if (fl & 2u) {
          int index_left, index_right;
          double weight_left, weight_right;
          find_index_and_weight(
            d12 * paramb.rcinv_angular_pair[t12], index_left, index_right, weight_left,
            weight_right);
          c_ang_base[e] = (table_pair_off + static_cast<std::size_t>(index_left)) * ang_stride;
          c_ang_w[e] = weight_right;
        }
      }
#if defined(__GNUC__) || defined(__clang__)
      constexpr int kPrefetchDist = 4;
      const int pf_init = active_count < kPrefetchDist ? active_count : kPrefetchDist;
      for (int e = 0; e < pf_init; ++e) {
        if (c_flags[e] & 1u) {
          __builtin_prefetch(g_gn_radial + c_rad_base[e], 0, 1);
          if (rad_prefetch_second) {
            __builtin_prefetch(g_gn_radial + c_rad_base[e] + 8, 0, 1);
          }
        }
        if (c_flags[e] & 2u) {
          __builtin_prefetch(g_gn_angular + c_ang_base[e], 0, 1);
          if (ang_prefetch_second) {
            __builtin_prefetch(g_gn_angular + c_ang_base[e] + 8, 0, 1);
          }
        }
      }
#endif
#endif

      for (int e = 0; e < active_count; ++e) {
#if defined(USE_TABLE_FOR_RADIAL_FUNCTIONS) && (defined(__GNUC__) || defined(__clang__))
        const int pf = e + kPrefetchDist;
        if (pf < active_count) {
          if (c_flags[pf] & 1u) {
            __builtin_prefetch(g_gn_radial + c_rad_base[pf], 0, 1);
            if (rad_prefetch_second) {
              __builtin_prefetch(g_gn_radial + c_rad_base[pf] + 8, 0, 1);
            }
          }
          if (c_flags[pf] & 2u) {
            __builtin_prefetch(g_gn_angular + c_ang_base[pf], 0, 1);
            if (ang_prefetch_second) {
              __builtin_prefetch(g_gn_angular + c_ang_base[pf] + 8, 0, 1);
            }
          }
        }
#endif
        const int n2 = c_n2[e];
        const int t12 = c_t12[e];
        const unsigned char fl = c_flags[e];
        const double dx = c_dx[e];
        const double dy = c_dy[e];
        const double dz = c_dz[e];
        const double d12 = c_d12[e];

        if (fl & 1u) {
          const double rc_rad = paramb.rc_radial_pair[t12];
          const int edge_index = radial_out;
          if (use_radial_cache) {
            radial_cache->neighbors[edge_index] = n2;
            radial_cache->x12[edge_index] = dx;
            radial_cache->y12[edge_index] = dy;
            radial_cache->z12[edge_index] = dz;
            radial_cache->d12[edge_index] = d12;
            ++radial_out;
          }
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
          const HermiteTableWeights hw = make_hermite_weights(c_rad_w[e], rc_rad * table_resolution);
          const double* gn_l = g_gn_radial + c_rad_base[e];
          const double* gnp_l = gn_l + n_max_radial_plus_1;
          const double* gn_r = gnp_l + n_max_radial_plus_1;
          const double* gnp_r = gn_r + n_max_radial_plus_1;
          if (use_radial_cache) {
            double* gnp_dst =
              radial_cache->gnp + static_cast<std::size_t>(edge_index) * n_max_radial_plus_1;
            for (int n = 0; n < n_max_radial_plus_1; ++n) {
              const double y0 = gn_l[n];
              const double y1 = gn_r[n];
              const double yp0 = gnp_l[n];
              const double yp1 = gnp_r[n];
              q[n] += hw.h00 * y0 + hw.h10_step * yp0 + hw.h01 * y1 + hw.h11_step * yp1;
              gnp_dst[n] =
                hw.dh00_inv_step * y0 + hw.dh10 * yp0 + hw.dh01_inv_step * y1 + hw.dh11 * yp1;
            }
          } else {
            for (int n = 0; n < n_max_radial_plus_1; ++n) {
              q[n] += hw.h00 * gn_l[n] + hw.h10_step * gnp_l[n] +
                      hw.h01 * gn_r[n] + hw.h11_step * gnp_r[n];
            }
          }
#else
          const double rcinv = paramb.rcinv_radial_pair[t12];
          double fc12;
          double fn12[MAX_NUM_N];
          double fnp12[MAX_NUM_N];
          if (use_radial_cache) {
            double fcp12;
            find_fc_and_fcp(rc_rad, rcinv, d12, fc12, fcp12);
            find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
          } else {
            find_fc(rc_rad, rcinv, d12, fc12);
            find_fn(paramb.basis_size_radial, rcinv, d12, fc12, fn12);
          }
          const double* c_pair = annmb.c_radial_pair.data() + static_cast<std::size_t>(t12) *
            n_max_radial_plus_1 * (paramb.basis_size_radial + 1);
          double* gnp_dst = use_radial_cache
            ? radial_cache->gnp + static_cast<std::size_t>(edge_index) * n_max_radial_plus_1
            : nullptr;
          for (int n = 0; n < n_max_radial_plus_1; ++n) {
            double gn12 = 0.0;
            double gnp12 = 0.0;
            const double* c_n =
              c_pair + static_cast<std::size_t>(n) * (paramb.basis_size_radial + 1);
            for (int kk = 0; kk <= paramb.basis_size_radial; ++kk) {
              gn12 += fn12[kk] * c_n[kk];
              if (use_radial_cache) {
                gnp12 += fnp12[kk] * c_n[kk];
              }
            }
            q[n] += gn12;
            if (gnp_dst) {
              gnp_dst[n] = gnp12;
            }
          }
#endif
        }

        if (fl & 2u) {
          const double rc_ang = paramb.rc_angular_pair[t12];
          const int edge_index = angular_out;
          if (use_angular_cache) {
            angular_cache->neighbors[edge_index] = n2;
            angular_cache->x12[edge_index] = dx;
            angular_cache->y12[edge_index] = dy;
            angular_cache->z12[edge_index] = dz;
            angular_cache->d12[edge_index] = d12;
            ++angular_out;
          }
          double gn_local[MAX_NUM_N];
          double* gn_dst = use_angular_cache
            ? angular_cache->gn + static_cast<std::size_t>(edge_index) * n_max_angular_plus_1
            : gn_local;
          double* gnp_dst = use_angular_cache
            ? angular_cache->gnp + static_cast<std::size_t>(edge_index) * n_max_angular_plus_1
            : nullptr;
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
          const HermiteTableWeights hw = make_hermite_weights(c_ang_w[e], rc_ang * table_resolution);
          const double* gn_l = g_gn_angular + c_ang_base[e];
          const double* gnp_l = gn_l + n_max_angular_plus_1;
          const double* gn_r = gnp_l + n_max_angular_plus_1;
          const double* gnp_r = gn_r + n_max_angular_plus_1;
          if (gnp_dst) {
            for (int n = 0; n < n_max_angular_plus_1; ++n) {
              const double y0 = gn_l[n];
              const double y1 = gn_r[n];
              const double yp0 = gnp_l[n];
              const double yp1 = gnp_r[n];
              gn_dst[n] = hw.h00 * y0 + hw.h10_step * yp0 + hw.h01 * y1 + hw.h11_step * yp1;
              gnp_dst[n] =
                hw.dh00_inv_step * y0 + hw.dh10 * yp0 + hw.dh01_inv_step * y1 + hw.dh11 * yp1;
            }
          } else {
            for (int n = 0; n < n_max_angular_plus_1; ++n) {
              gn_dst[n] = hw.h00 * gn_l[n] + hw.h10_step * gnp_l[n] +
                          hw.h01 * gn_r[n] + hw.h11_step * gnp_r[n];
            }
          }
#else
          const double rcinv = paramb.rcinv_angular_pair[t12];
          double fc12;
          double fn12[MAX_NUM_N];
          double fnp12[MAX_NUM_N];
          if (gnp_dst) {
            double fcp12;
            find_fc_and_fcp(rc_ang, rcinv, d12, fc12, fcp12);
            find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
          } else {
            find_fc(rc_ang, rcinv, d12, fc12);
            find_fn(paramb.basis_size_angular, rcinv, d12, fc12, fn12);
          }
          const double* c_pair = annmb.c_angular_pair.data() + static_cast<std::size_t>(t12) *
            n_max_angular_plus_1 * (paramb.basis_size_angular + 1);
          for (int n = 0; n < n_max_angular_plus_1; ++n) {
            double gn12 = 0.0;
            double gnp12 = 0.0;
            const double* c_n =
              c_pair + static_cast<std::size_t>(n) * (paramb.basis_size_angular + 1);
            for (int kk = 0; kk <= paramb.basis_size_angular; ++kk) {
              gn12 += fn12[kk] * c_n[kk];
              if (gnp_dst) {
                gnp12 += fnp12[kk] * c_n[kk];
              }
            }
            gn_dst[n] = gn12;
            if (gnp_dst) {
              gnp_dst[n] = gnp12;
            }
          }
#endif

#if defined(NEP_CPU_HAS_LMAX4_EDGE_SIMD)
          if (use_edge_simd) {
            x12_block[lanes] = dx;
            y12_block[lanes] = dy;
            z12_block[lanes] = dz;
            d12_block[lanes] = d12;
            for (int n = 0; n < n_max_angular_plus_1; ++n) {
              gn_block[n][lanes] = gn_dst[n];
            }
            ++lanes;
            if (lanes == lmax4_edge_simd_width) {
              flush_edge_block();
            }
          } else
#endif
          {
            double s_unit[NUM_OF_ABC];
            compute_s_unit(paramb.L_max, d12, dx, dy, dz, s_unit);
            for (int n = 0; n < n_max_angular_plus_1; ++n) {
              const double gn12 = gn_dst[n];
              double* s_row = s_all + n * NUM_OF_ABC;
              for (int abc = 0; abc < lmax_abc_count; ++abc) {
                s_row[abc] += gn12 * s_unit[abc];
              }
            }
          }
        }
      }
    };

    int active_count = 0;
    for (int i1 = 0; i1 < nn; ++i1) {
      const int n2 = nl[i1];
      if (n2 > local_max_touched_row) {
        local_max_touched_row = n2;
      }
      const int t2 = type_map[g_type[n2]]; // from LAMMPS to NEP convention
      const int t12 = t1_base + t2;
      const double rc_rad = paramb.rc_radial_pair[t12];
      const double rc_ang = paramb.rc_angular_pair[t12];
      const double dx = g_pos[n2][0] - x1;
      const double dy = g_pos[n2][1] - y1;
      const double dz = g_pos[n2][2] - z1;
      const double d12sq = dx * dx + dy * dy + dz * dz;
      const unsigned char fl =
        static_cast<unsigned char>((d12sq < rc_rad * rc_rad ? 1u : 0u) |
                                   (d12sq < rc_ang * rc_ang ? 2u : 0u));
      if (fl == 0u) {
        continue;
      }
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      const int table_pair_signed = paramb.table_pair_to_slot[static_cast<std::size_t>(t12)];
      if (check_missing_table_pair && table_pair_signed < 0) {
        missing_table_pair.store(true, std::memory_order_relaxed);
        continue;
      }
      c_tpair[active_count] = static_cast<std::size_t>(table_pair_signed);
#endif
      c_n2[active_count] = n2;
      c_t12[active_count] = t12;
      c_flags[active_count] = fl;
      c_dx[active_count] = dx;
      c_dy[active_count] = dy;
      c_dz[active_count] = dz;
      c_d12sq[active_count] = d12sq;
      ++active_count;
      if (active_count == kEdgeChunk) {
        process_active_chunk(active_count);
        active_count = 0;
      }
    }
    if (active_count > 0) {
      process_active_chunk(active_count);
    }

    if (use_radial_cache) {
      radial_cache->counts[ii] = radial_out - radial_begin;
    }
    if (use_angular_cache) {
      angular_cache->counts[ii] = angular_out - angular_begin;
    }
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    if (check_missing_table_pair && missing_table_pair.load(std::memory_order_relaxed)) {
      continue;
    }
#endif
#if defined(NEP_CPU_HAS_LMAX4_EDGE_SIMD)
    if (use_edge_simd) {
      if (lanes > 0) {
        flush_edge_block();
      }
      for (int n = 0; n < n_max_angular_plus_1; ++n) {
        for (int abc = 0; abc < lmax_abc_count; ++abc) {
          s_all[n * NUM_OF_ABC + abc] += horizontal_add_f64(s_vec[n * lmax_abc_count + abc]);
        }
      }
    }
#endif

    for (int n = 0; n < n_max_angular_plus_1; ++n) {
      double* s = s_all + n * NUM_OF_ABC;
      find_q(
        paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123,
        paramb.has_q_233, paramb.has_q_134, n_max_angular_plus_1, n, s, q + (paramb.n_max_radial + 1));
      for (int abc = 0; abc < angular_abc_count; ++abc) {
        const int d = n * NUM_OF_ABC + abc;
        g_sum_fxyz[static_cast<std::size_t>(n1) * n_max_angular_plus_1 * NUM_OF_ABC + d] =
          s[abc];
      }
    }

    for (int d = 0; d < annmb.dim; ++d) {
      q[d] = q[d] * paramb.q_scaler[d];
    }
    if (g_descriptor || g_descriptor_aos) {
      for (int d = 0; d < annmb.dim; ++d) {
        if (g_descriptor) {
          g_descriptor[static_cast<std::size_t>(d) * nlocal + n1] = q[d];
        }
        if (g_descriptor_aos) {
          g_descriptor_aos[static_cast<std::size_t>(ii) * annmb.dim + d] = q[d];
        }
      }
    }
    if (skip_ann) {
      continue;
    }

    if (use_batched_ann) {
      for (int d = 0; d < annmb.dim; ++d) {
        g_Fp[static_cast<std::size_t>(n1) * annmb.dim + d] = q[d];
      }
      continue;
    }

    double F = 0.0, Fp[MAX_DIM] = {0.0}, latent_space[MAX_NEURON] = {0.0};

    if (paramb.version == 5) {
      apply_ann_one_layer_nep5(
        annmb.dim, annmb.num_neurons1, annmb.w0[t1], annmb.b0[t1], annmb.w1[t1], annmb.b1, q, F, Fp,
        latent_space);
    } else {
      apply_ann_model(annmb, t1, q, F, Fp, latent_space);
    }

    total_potential += F; // always calculate this
    if (defer_scalar_potential) {
      deferred_potential[static_cast<std::size_t>(ii)] = F;
    } else if (g_potential) { // only calculate when required
      g_potential[n1] += F;
    }

    for (int d = 0; d < annmb.dim; ++d) {
      g_Fp[static_cast<std::size_t>(n1) * annmb.dim + d] = Fp[d] * paramb.q_scaler[d];
    }
  }
#if defined(_OPENMP)
#pragma omp critical
#endif
  {
    if (local_max_touched_row > max_touched_row) {
      max_touched_row = local_max_touched_row;
    }
  }
  }
  if (max_touched_row_out) {
    *max_touched_row_out = max_touched_row;
  }
  if (missing_table_pair_out) {
    *missing_table_pair_out = missing_table_pair.load(std::memory_order_relaxed);
    if (*missing_table_pair_out) {
      return;
    }
  }
  if (phase_timing) {
    nep_phase_timer_state().lammps.descriptor_core += nep_phase_elapsed(phase_mark);
  }
  if (use_batched_ann) {
    phase_mark = NepPhaseClock::now();
#if defined(NEP_ADAPTERS_CPU_USE_CBLAS)
    apply_ann_one_layer_batched_for_lammps(
      paramb, annmb, nlocal, N, g_ilist, g_type, type_map,
      g_Fp, g_total_potential, g_potential,
      ann_q_group_workspace, ann_hidden_workspace, ann_coeff_workspace, ann_fp_group_workspace);
    if (phase_timing) {
      nep_phase_timer_state().lammps.ann += nep_phase_elapsed(phase_mark);
    }
    return;
#endif
  }
  if (defer_scalar_potential) {
    for (int ii = 0; ii < N; ++ii) {
      g_potential[g_ilist[ii]] += deferred_potential[static_cast<std::size_t>(ii)];
    }
  }
  g_total_potential += total_potential;
}

void find_force_radial_for_lammps(
  NEP::ParaMB& paramb,
  NEP::ANN& annmb,
  int nlocal,
  int N,
  int* g_ilist,
  int* g_NN,
  int** g_NL,
  int* g_type,
  int* type_map,
  double** g_pos,
  double* g_Fp,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  const double* g_gn_radial,
  const double* g_gnp_radial,
#endif
  LammpsRadialEdgeCacheView* radial_cache,
  double** g_force,
  double g_total_virial[6],
  double** g_virial,
  LammpsThreadLocalScratchView* scratch)
{
  const int n_max_radial_plus_1 = paramb.n_max_radial + 1;
  const bool use_radial_cache =
    lammps_radial_edge_cache_active(radial_cache) &&
    radial_cache->num_centers == N &&
    radial_cache->n_max_radial_plus_1 == n_max_radial_plus_1;
#if defined(_OPENMP)
  if (lammps_thread_scratch_active(scratch) && N > 0) {
    const int force_rows = scratch->force_rows;

#pragma omp parallel num_threads(scratch->num_threads)
    {
      const int tid = omp_get_thread_num();
      double* local_force =
        scratch->force_private + static_cast<std::size_t>(tid) * 3 * force_rows;
      double* local_total_virial =
        scratch->total_virial_private +
        static_cast<std::size_t>(tid) * kLammpsTotalVirialStride;
      double* local_virial = scratch->virial_private
        ? scratch->virial_private + static_cast<std::size_t>(tid) * 9 * force_rows
        : nullptr;

      if (use_radial_cache) {
#pragma omp for schedule(static)
        for (int ii = 0; ii < N; ++ii) {
          const int n1 = g_ilist[ii];
          const double* fp_center = g_Fp + static_cast<std::size_t>(n1) * annmb.dim;
          const int edge_begin = radial_cache->offsets[ii];
          const int edge_end = edge_begin + radial_cache->counts[ii];
          double center_fx = 0.0;
          double center_fy = 0.0;
          double center_fz = 0.0;
          double center_virial[6] = {0.0};
          for (int edge_index = edge_begin; edge_index < edge_end; ++edge_index) {
            const int n2 = radial_cache->neighbors[edge_index];
            const double rx = radial_cache->x12[edge_index];
            const double ry = radial_cache->y12[edge_index];
            const double rz = radial_cache->z12[edge_index];
            const double* gnp_edge =
              radial_cache->gnp + static_cast<std::size_t>(edge_index) * n_max_radial_plus_1;
            double radial_scale = 0.0;
            for (int n = 0; n < n_max_radial_plus_1; ++n) {
              radial_scale += fp_center[n] * gnp_edge[n];
            }
            radial_scale /= radial_cache->d12[edge_index];
            const double fx = radial_scale * rx;
            const double fy = radial_scale * ry;
            const double fz = radial_scale * rz;

            center_fx += fx;
            center_fy += fy;
            center_fz += fz;
            add_lammps_force3(local_force, n2, force_rows, -fx, -fy, -fz);

            center_virial[0] -= rx * fx; // xx
            center_virial[1] -= ry * fy; // yy
            center_virial[2] -= rz * fz; // zz
            center_virial[3] -= rx * fy; // xy
            center_virial[4] -= rx * fz; // xz
            center_virial[5] -= ry * fz; // yz
            if (local_virial) {
              add_lammps_virial9(
                local_virial, n2, force_rows,
                -rx * fx, -ry * fy, -rz * fz,
                -rx * fy, -rx * fz, -ry * fz,
                -ry * fx, -rz * fx, -rz * fy);
            }
          }
          add_lammps_force3(local_force, n1, force_rows, center_fx, center_fy, center_fz);
          for (int d = 0; d < 6; ++d) {
            local_total_virial[d] += center_virial[d];
          }
        }
      } else {
#pragma omp for schedule(static)
        for (int ii = 0; ii < N; ++ii) {
          int n1 = g_ilist[ii];
          const double* fp_center = g_Fp + static_cast<std::size_t>(n1) * annmb.dim;
          int t1 = type_map[g_type[n1]]; // from LAMMPS to NEP convention
          for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
            int n2 = g_NL[n1][i1];
            int t2 = type_map[g_type[n2]]; // from LAMMPS to NEP convention
            int t12 = t1 * paramb.num_types + t2;
            double rc = paramb.rc_radial_pair[t12];
            double rcinv = paramb.rcinv_radial_pair[t12];
            double r12[3] = {
              g_pos[n2][0] - g_pos[n1][0],
              g_pos[n2][1] - g_pos[n1][1],
              g_pos[n2][2] - g_pos[n1][2]};

            double d12sq = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
            if (d12sq >= rc * rc) {
              continue;
            }
            double d12 = sqrt(d12sq);
            double d12inv = 1.0 / d12;
            double f12[3] = {0.0};
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
            int index_left, index_right;
            double weight_left, weight_right;
            find_index_and_weight(
              d12 * rcinv, index_left, index_right, weight_left, weight_right);
            double table_step = rc * table_resolution;
            for (int n = 0; n <= paramb.n_max_radial; ++n) {
              std::size_t index_left_all =
                table_lookup_index(paramb, index_left, t12, paramb.n_max_radial + 1, n);
              std::size_t index_right_all =
                table_lookup_index(paramb, index_right, t12, paramb.n_max_radial + 1, n);
              double gnp12 = interpolate_table_derivative(
                g_gn_radial, g_gnp_radial, index_left_all, index_right_all, weight_right, table_step);
              double tmp12 = fp_center[n] * gnp12 * d12inv;
              for (int d = 0; d < 3; ++d) {
                f12[d] += tmp12 * r12[d];
              }
            }
#else
            double fc12, fcp12;
            find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
            double fn12[MAX_NUM_N];
            double fnp12[MAX_NUM_N];
            find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
            const double* c_pair = annmb.c_radial_pair.data() + static_cast<std::size_t>(t12) *
              (paramb.n_max_radial + 1) * (paramb.basis_size_radial + 1);
            for (int n = 0; n <= paramb.n_max_radial; ++n) {
              double gnp12 = 0.0;
              const double* c_n = c_pair + static_cast<std::size_t>(n) * (paramb.basis_size_radial + 1);
              for (int k = 0; k <= paramb.basis_size_radial; ++k) {
                gnp12 += fnp12[k] * c_n[k];
              }
              double tmp12 = fp_center[n] * gnp12 * d12inv;
              for (int d = 0; d < 3; ++d) {
                f12[d] += tmp12 * r12[d];
              }
            }
#endif

            add_lammps_force3(local_force, n1, force_rows, f12[0], f12[1], f12[2]);
            add_lammps_force3(local_force, n2, force_rows, -f12[0], -f12[1], -f12[2]);

            local_total_virial[0] -= r12[0] * f12[0]; // xx
            local_total_virial[1] -= r12[1] * f12[1]; // yy
            local_total_virial[2] -= r12[2] * f12[2]; // zz
            local_total_virial[3] -= r12[0] * f12[1]; // xy
            local_total_virial[4] -= r12[0] * f12[2]; // xz
            local_total_virial[5] -= r12[1] * f12[2]; // yz
            if (local_virial) {
              add_lammps_virial9(
                local_virial, n2, force_rows,
                -r12[0] * f12[0], -r12[1] * f12[1], -r12[2] * f12[2],
                -r12[0] * f12[1], -r12[0] * f12[2], -r12[1] * f12[2],
                -r12[1] * f12[0], -r12[2] * f12[0], -r12[2] * f12[1]);
            }
          }
        }
      }
    }
    return;
  }
#endif

  if (use_radial_cache) {
    for (int ii = 0; ii < N; ++ii) {
      const int n1 = g_ilist[ii];
      const double* fp_center = g_Fp + static_cast<std::size_t>(n1) * annmb.dim;
      const int edge_begin = radial_cache->offsets[ii];
      const int edge_end = edge_begin + radial_cache->counts[ii];
      double center_fx = 0.0;
      double center_fy = 0.0;
      double center_fz = 0.0;
      double center_virial[6] = {0.0};
      for (int edge_index = edge_begin; edge_index < edge_end; ++edge_index) {
        const int n2 = radial_cache->neighbors[edge_index];
        const double rx = radial_cache->x12[edge_index];
        const double ry = radial_cache->y12[edge_index];
        const double rz = radial_cache->z12[edge_index];
        const double* gnp_edge =
          radial_cache->gnp + static_cast<std::size_t>(edge_index) * n_max_radial_plus_1;
        double radial_scale = 0.0;
        for (int n = 0; n < n_max_radial_plus_1; ++n) {
          radial_scale += fp_center[n] * gnp_edge[n];
        }
        radial_scale /= radial_cache->d12[edge_index];
        const double fx = radial_scale * rx;
        const double fy = radial_scale * ry;
        const double fz = radial_scale * rz;

        center_fx += fx;
        center_fy += fy;
        center_fz += fz;
        g_force[n2][0] -= fx;
        g_force[n2][1] -= fy;
        g_force[n2][2] -= fz;

        center_virial[0] -= rx * fx;
        center_virial[1] -= ry * fy;
        center_virial[2] -= rz * fz;
        center_virial[3] -= rx * fy;
        center_virial[4] -= rx * fz;
        center_virial[5] -= ry * fz;
        if (g_virial) {
          g_virial[n2][0] -= rx * fx;
          g_virial[n2][1] -= ry * fy;
          g_virial[n2][2] -= rz * fz;
          g_virial[n2][3] -= rx * fy;
          g_virial[n2][4] -= rx * fz;
          g_virial[n2][5] -= ry * fz;
          g_virial[n2][6] -= ry * fx;
          g_virial[n2][7] -= rz * fx;
          g_virial[n2][8] -= rz * fy;
        }
      }
      g_force[n1][0] += center_fx;
      g_force[n1][1] += center_fy;
      g_force[n1][2] += center_fz;
      for (int d = 0; d < 6; ++d) {
        g_total_virial[d] += center_virial[d];
      }
    }
    return;
  }

  for (int ii = 0; ii < N; ++ii) {
    int n1 = g_ilist[ii];
    const double* fp_center = g_Fp + static_cast<std::size_t>(n1) * annmb.dim;
    int t1 = type_map[g_type[n1]]; // from LAMMPS to NEP convention
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1][i1];
      int t2 = type_map[g_type[n2]]; // from LAMMPS to NEP convention
      int t12 = t1 * paramb.num_types + t2;
      double rc = paramb.rc_radial_pair[t12];
      double rcinv = paramb.rcinv_radial_pair[t12];
      double r12[3] = {
        g_pos[n2][0] - g_pos[n1][0], g_pos[n2][1] - g_pos[n1][1], g_pos[n2][2] - g_pos[n1][2]};

      double d12sq = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
      if (d12sq >= rc * rc) {
        continue;
      }
      double d12 = sqrt(d12sq);
      double d12inv = 1.0 / d12;
      double f12[3] = {0.0};
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      int index_left, index_right;
      double weight_left, weight_right;
      find_index_and_weight(
        d12 * rcinv, index_left, index_right, weight_left, weight_right);
      double table_step = rc * table_resolution;
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        std::size_t index_left_all =
          table_lookup_index(paramb, index_left, t12, paramb.n_max_radial + 1, n);
        std::size_t index_right_all =
          table_lookup_index(paramb, index_right, t12, paramb.n_max_radial + 1, n);
        double gnp12 = interpolate_table_derivative(
          g_gn_radial, g_gnp_radial, index_left_all, index_right_all, weight_right, table_step);
        double tmp12 = fp_center[n] * gnp12 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
        }
      }
#else
      double fc12, fcp12;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      double fn12[MAX_NUM_N];
      double fnp12[MAX_NUM_N];
      find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      const double* c_pair = annmb.c_radial_pair.data() + static_cast<std::size_t>(t12) *
        (paramb.n_max_radial + 1) * (paramb.basis_size_radial + 1);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        double gnp12 = 0.0;
        const double* c_n = c_pair + static_cast<std::size_t>(n) * (paramb.basis_size_radial + 1);
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          gnp12 += fnp12[k] * c_n[k];
        }
        double tmp12 = fp_center[n] * gnp12 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
        }
      }
#endif

      g_force[n1][0] += f12[0];
      g_force[n1][1] += f12[1];
      g_force[n1][2] += f12[2];
      g_force[n2][0] -= f12[0];
      g_force[n2][1] -= f12[1];
      g_force[n2][2] -= f12[2];

      // always calculate the total virial:
      g_total_virial[0] -= r12[0] * f12[0]; // xx
      g_total_virial[1] -= r12[1] * f12[1]; // yy
      g_total_virial[2] -= r12[2] * f12[2]; // zz
      g_total_virial[3] -= r12[0] * f12[1]; // xy
      g_total_virial[4] -= r12[0] * f12[2]; // xz
      g_total_virial[5] -= r12[1] * f12[2]; // yz
      if (g_virial) {                       // only calculate the per-atom virial when required
        g_virial[n2][0] -= r12[0] * f12[0]; // xx
        g_virial[n2][1] -= r12[1] * f12[1]; // yy
        g_virial[n2][2] -= r12[2] * f12[2]; // zz
        g_virial[n2][3] -= r12[0] * f12[1]; // xy
        g_virial[n2][4] -= r12[0] * f12[2]; // xz
        g_virial[n2][5] -= r12[1] * f12[2]; // yz
        g_virial[n2][6] -= r12[1] * f12[0]; // yx
        g_virial[n2][7] -= r12[2] * f12[0]; // zx
        g_virial[n2][8] -= r12[2] * f12[1]; // zy
      }
    }
  }
}

template <int L_MAX, typename EmitEdgeForce>
inline void accumulate_lammps_angular_edges_one_lmax(
  const int n_max_angular_plus_1,
  const int edge_begin,
  const int edge_end,
  const LammpsAngularEdgeCacheView* angular_cache,
  const double* scaled_packed,
  EmitEdgeForce&& emit_edge)
{
  int edge_index = edge_begin;
#if defined(NEP_CPU_HAS_LMAX4_EDGE_SIMD)
  for (; edge_index + lmax4_edge_simd_width <= edge_end; edge_index += lmax4_edge_simd_width) {
    double fx_block[lmax4_edge_simd_width];
    double fy_block[lmax4_edge_simd_width];
    double fz_block[lmax4_edge_simd_width];
    accumulate_f12_packed_simd_block<L_MAX>(
      n_max_angular_plus_1,
      angular_cache->x12 + edge_index,
      angular_cache->y12 + edge_index,
      angular_cache->z12 + edge_index,
      angular_cache->d12 + edge_index,
      angular_cache->gn + static_cast<std::size_t>(edge_index) * n_max_angular_plus_1,
      angular_cache->gnp + static_cast<std::size_t>(edge_index) * n_max_angular_plus_1,
      scaled_packed,
      fx_block, fy_block, fz_block);
    for (int lane = 0; lane < lmax4_edge_simd_width; ++lane) {
      const int e = edge_index + lane;
      emit_edge(
        angular_cache->neighbors[e],
        angular_cache->x12[e], angular_cache->y12[e], angular_cache->z12[e],
        fx_block[lane], fy_block[lane], fz_block[lane]);
    }
  }
#endif
  for (; edge_index < edge_end; ++edge_index) {
    double f12[3] = {0.0, 0.0, 0.0};
    accumulate_f12_packed_one_lmax<L_MAX>(
      n_max_angular_plus_1,
      angular_cache->d12[edge_index],
      angular_cache->x12[edge_index],
      angular_cache->y12[edge_index],
      angular_cache->z12[edge_index],
      angular_cache->gn + static_cast<std::size_t>(edge_index) * n_max_angular_plus_1,
      angular_cache->gnp + static_cast<std::size_t>(edge_index) * n_max_angular_plus_1,
      scaled_packed,
      f12);
    emit_edge(
      angular_cache->neighbors[edge_index],
      angular_cache->x12[edge_index],
      angular_cache->y12[edge_index],
      angular_cache->z12[edge_index],
      f12[0], f12[1], f12[2]);
  }
}

template <typename EmitEdgeForce>
inline void accumulate_lammps_angular_center_edges(
  const NEP::ParaMB& paramb,
  const int n_max_angular_plus_1,
  const int edge_begin,
  const int edge_end,
  const double* Fp,
  const double* sum_fxyz,
  const LammpsAngularEdgeCacheView* angular_cache,
  EmitEdgeForce&& emit_edge)
{
  if (edge_end <= edge_begin || paramb.L_max <= 0) {
    return;
  }
  double scaled_packed[NUM_OF_ABC * MAX_NUM_N];
  scale_sum_fxyz_total_packed(
    paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112,
    paramb.has_q_123, paramb.has_q_233, paramb.has_q_134, paramb.num_L,
    n_max_angular_plus_1, Fp, sum_fxyz, scaled_packed);
  switch (paramb.L_max) {
    case 1:
      accumulate_lammps_angular_edges_one_lmax<1>(
        n_max_angular_plus_1, edge_begin, edge_end, angular_cache, scaled_packed, emit_edge);
      break;
    case 2:
      accumulate_lammps_angular_edges_one_lmax<2>(
        n_max_angular_plus_1, edge_begin, edge_end, angular_cache, scaled_packed, emit_edge);
      break;
    case 3:
      accumulate_lammps_angular_edges_one_lmax<3>(
        n_max_angular_plus_1, edge_begin, edge_end, angular_cache, scaled_packed, emit_edge);
      break;
    case 4:
      accumulate_lammps_angular_edges_one_lmax<4>(
        n_max_angular_plus_1, edge_begin, edge_end, angular_cache, scaled_packed, emit_edge);
      break;
    case 5:
      accumulate_lammps_angular_edges_one_lmax<5>(
        n_max_angular_plus_1, edge_begin, edge_end, angular_cache, scaled_packed, emit_edge);
      break;
    case 6:
      accumulate_lammps_angular_edges_one_lmax<6>(
        n_max_angular_plus_1, edge_begin, edge_end, angular_cache, scaled_packed, emit_edge);
      break;
    case 7:
      accumulate_lammps_angular_edges_one_lmax<7>(
        n_max_angular_plus_1, edge_begin, edge_end, angular_cache, scaled_packed, emit_edge);
      break;
    default:
      accumulate_lammps_angular_edges_one_lmax<8>(
        n_max_angular_plus_1, edge_begin, edge_end, angular_cache, scaled_packed, emit_edge);
      break;
  }
}

void find_force_angular_for_lammps(
  NEP::ParaMB& paramb,
  NEP::ANN& annmb,
  int nlocal,
  int N,
  int* g_ilist,
  int* g_NN,
  int** g_NL,
  int* g_type,
  int* type_map,
  double** g_pos,
  double* g_Fp,
  double* g_sum_fxyz,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  const double* g_gn_angular,
  const double* g_gnp_angular,
#endif
  double** g_force,
  double g_total_virial[6],
  double** g_virial,
  LammpsAngularEdgeCacheView* angular_cache,
  LammpsThreadLocalScratchView* scratch)
{
  const int n_max_angular_plus_1 = paramb.n_max_angular + 1;
  const int angular_sum_stride = n_max_angular_plus_1 * NUM_OF_ABC;
  const bool use_angular_cache =
    lammps_angular_edge_cache_active(angular_cache) &&
    angular_cache->num_centers == N &&
    angular_cache->n_max_angular_plus_1 == n_max_angular_plus_1;
#if defined(_OPENMP)
  if (lammps_thread_scratch_active(scratch) && N > 0) {
    const int force_rows = scratch->force_rows;

#pragma omp parallel num_threads(scratch->num_threads)
    {
      const int tid = omp_get_thread_num();
      double* local_force =
        scratch->force_private + static_cast<std::size_t>(tid) * 3 * force_rows;
      double* local_total_virial =
        scratch->total_virial_private +
        static_cast<std::size_t>(tid) * kLammpsTotalVirialStride;
      double* local_virial = scratch->virial_private
        ? scratch->virial_private + static_cast<std::size_t>(tid) * 9 * force_rows
        : nullptr;

#pragma omp for schedule(static)
      for (int ii = 0; ii < N; ++ii) {
        int n1 = g_ilist[ii];
        const double* fp_center = g_Fp + static_cast<std::size_t>(n1) * annmb.dim;
        const double* Fp = fp_center + paramb.n_max_radial + 1;
        const double* sum_fxyz =
          g_sum_fxyz + static_cast<std::size_t>(n1) * angular_sum_stride;

        if (use_angular_cache) {
          const int edge_begin = angular_cache->offsets[ii];
          const int edge_end = edge_begin + angular_cache->counts[ii];
          double center_fx = 0.0;
          double center_fy = 0.0;
          double center_fz = 0.0;
          double center_virial[6] = {0.0};
          accumulate_lammps_angular_center_edges(
            paramb, n_max_angular_plus_1, edge_begin, edge_end, Fp, sum_fxyz, angular_cache,
            [&](const int n2, const double rx, const double ry, const double rz,
                const double fx, const double fy, const double fz) {
              center_fx += fx;
              center_fy += fy;
              center_fz += fz;
              add_lammps_force3(local_force, n2, force_rows, -fx, -fy, -fz);

              center_virial[0] -= rx * fx; // xx
              center_virial[1] -= ry * fy; // yy
              center_virial[2] -= rz * fz; // zz
              center_virial[3] -= rx * fy; // xy
              center_virial[4] -= rx * fz; // xz
              center_virial[5] -= ry * fz; // yz
              if (local_virial) {
                add_lammps_virial9(
                  local_virial, n2, force_rows,
                  -rx * fx, -ry * fy, -rz * fz,
                  -rx * fy, -rx * fz, -ry * fz,
                  -ry * fx, -rz * fx, -rz * fy);
              }
            });
          add_lammps_force3(local_force, n1, force_rows, center_fx, center_fy, center_fz);
          for (int d = 0; d < 6; ++d) {
            local_total_virial[d] += center_virial[d];
          }
          continue;
        }

        int t1 = type_map[g_type[n1]]; // from LAMMPS to NEP convention
        for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
          int n2 = g_NL[n1][i1];
          int t2 = type_map[g_type[n2]]; // from LAMMPS to NEP convention
          int t12 = t1 * paramb.num_types + t2;
          double rc = paramb.rc_angular_pair[t12];
          double rcinv = paramb.rcinv_angular_pair[t12];
          double r12[3] = {
            g_pos[n2][0] - g_pos[n1][0],
            g_pos[n2][1] - g_pos[n1][1],
            g_pos[n2][2] - g_pos[n1][2]};

          double d12sq = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
          if (d12sq >= rc * rc) {
            continue;
          }
          double d12 = sqrt(d12sq);
          double f12[3] = {0.0};

#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
          int index_left, index_right;
          double weight_left, weight_right;
          find_index_and_weight(
            d12 * rcinv, index_left, index_right, weight_left, weight_right);
          double table_step = rc * table_resolution;
          for (int n = 0; n <= paramb.n_max_angular; ++n) {
            std::size_t index_left_all =
              table_lookup_index(paramb, index_left, t12, paramb.n_max_angular + 1, n);
            std::size_t index_right_all =
              table_lookup_index(paramb, index_right, t12, paramb.n_max_angular + 1, n);
            double gn12 = interpolate_table_value(
              g_gn_angular, g_gnp_angular, index_left_all, index_right_all, weight_right, table_step);
            double gnp12 = interpolate_table_derivative(
              g_gn_angular, g_gnp_angular, index_left_all, index_right_all, weight_right, table_step);
            accumulate_f12(
              paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123,
              paramb.has_q_233, paramb.has_q_134, paramb.num_L, n, paramb.n_max_angular + 1, d12, r12, gn12, gnp12,
              Fp, sum_fxyz, f12);
          }
#else
          double fc12, fcp12;
          find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
          double fn12[MAX_NUM_N];
          double fnp12[MAX_NUM_N];
          find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
          const double* c_pair = annmb.c_angular_pair.data() + static_cast<std::size_t>(t12) *
            (paramb.n_max_angular + 1) * (paramb.basis_size_angular + 1);
          for (int n = 0; n <= paramb.n_max_angular; ++n) {
            double gn12 = 0.0;
            double gnp12 = 0.0;
            const double* c_n = c_pair + static_cast<std::size_t>(n) * (paramb.basis_size_angular + 1);
            for (int k = 0; k <= paramb.basis_size_angular; ++k) {
              gn12 += fn12[k] * c_n[k];
              gnp12 += fnp12[k] * c_n[k];
            }
            accumulate_f12(
              paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123,
              paramb.has_q_233, paramb.has_q_134, paramb.num_L, n, paramb.n_max_angular + 1, d12, r12, gn12, gnp12,
              Fp, sum_fxyz, f12);
          }
#endif

          add_lammps_force3(local_force, n1, force_rows, f12[0], f12[1], f12[2]);
          add_lammps_force3(local_force, n2, force_rows, -f12[0], -f12[1], -f12[2]);

          local_total_virial[0] -= r12[0] * f12[0]; // xx
          local_total_virial[1] -= r12[1] * f12[1]; // yy
          local_total_virial[2] -= r12[2] * f12[2]; // zz
          local_total_virial[3] -= r12[0] * f12[1]; // xy
          local_total_virial[4] -= r12[0] * f12[2]; // xz
          local_total_virial[5] -= r12[1] * f12[2]; // yz
          if (local_virial) {
            add_lammps_virial9(
              local_virial, n2, force_rows,
              -r12[0] * f12[0], -r12[1] * f12[1], -r12[2] * f12[2],
              -r12[0] * f12[1], -r12[0] * f12[2], -r12[1] * f12[2],
              -r12[1] * f12[0], -r12[2] * f12[0], -r12[2] * f12[1]);
          }
        }
      }
    }
    return;
  }
#endif

  if (use_angular_cache) {
    for (int ii = 0; ii < N; ++ii) {
      const int n1 = g_ilist[ii];
      const double* fp_center = g_Fp + static_cast<std::size_t>(n1) * annmb.dim;
      const double* Fp = fp_center + paramb.n_max_radial + 1;
      const double* sum_fxyz = g_sum_fxyz + static_cast<std::size_t>(n1) * angular_sum_stride;
      const int edge_begin = angular_cache->offsets[ii];
      const int edge_end = edge_begin + angular_cache->counts[ii];
      double center_fx = 0.0;
      double center_fy = 0.0;
      double center_fz = 0.0;
      double center_virial[6] = {0.0};
      accumulate_lammps_angular_center_edges(
        paramb, n_max_angular_plus_1, edge_begin, edge_end, Fp, sum_fxyz, angular_cache,
        [&](const int n2, const double rx, const double ry, const double rz,
            const double fx, const double fy, const double fz) {
          center_fx += fx;
          center_fy += fy;
          center_fz += fz;
          g_force[n2][0] -= fx;
          g_force[n2][1] -= fy;
          g_force[n2][2] -= fz;

          center_virial[0] -= rx * fx;
          center_virial[1] -= ry * fy;
          center_virial[2] -= rz * fz;
          center_virial[3] -= rx * fy;
          center_virial[4] -= rx * fz;
          center_virial[5] -= ry * fz;
          if (g_virial) {
            g_virial[n2][0] -= rx * fx;
            g_virial[n2][1] -= ry * fy;
            g_virial[n2][2] -= rz * fz;
            g_virial[n2][3] -= rx * fy;
            g_virial[n2][4] -= rx * fz;
            g_virial[n2][5] -= ry * fz;
            g_virial[n2][6] -= ry * fx;
            g_virial[n2][7] -= rz * fx;
            g_virial[n2][8] -= rz * fy;
          }
        });
      g_force[n1][0] += center_fx;
      g_force[n1][1] += center_fy;
      g_force[n1][2] += center_fz;
      for (int d = 0; d < 6; ++d) {
        g_total_virial[d] += center_virial[d];
      }
    }
    return;
  }

  for (int ii = 0; ii < N; ++ii) {
    int n1 = g_ilist[ii];
    const double* fp_center = g_Fp + static_cast<std::size_t>(n1) * annmb.dim;
    const double* Fp = fp_center + paramb.n_max_radial + 1;
    const double* sum_fxyz = g_sum_fxyz + static_cast<std::size_t>(n1) * angular_sum_stride;

    int t1 = type_map[g_type[n1]]; // from LAMMPS to NEP convention

    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1][i1];
      int t2 = type_map[g_type[n2]]; // from LAMMPS to NEP convention
      int t12 = t1 * paramb.num_types + t2;
      double rc = paramb.rc_angular_pair[t12];
      double rcinv = paramb.rcinv_angular_pair[t12];
      double r12[3] = {
        g_pos[n2][0] - g_pos[n1][0], g_pos[n2][1] - g_pos[n1][1], g_pos[n2][2] - g_pos[n1][2]};

      double d12sq = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
      if (d12sq >= rc * rc) {
        continue;
      }
      double d12 = sqrt(d12sq);
      double f12[3] = {0.0};

#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      int index_left, index_right;
      double weight_left, weight_right;
      find_index_and_weight(
        d12 * rcinv, index_left, index_right, weight_left, weight_right);
      double table_step = rc * table_resolution;
      for (int n = 0; n <= paramb.n_max_angular; ++n) {
        std::size_t index_left_all =
          table_lookup_index(paramb, index_left, t12, paramb.n_max_angular + 1, n);
        std::size_t index_right_all =
          table_lookup_index(paramb, index_right, t12, paramb.n_max_angular + 1, n);
        double gn12 = interpolate_table_value(
          g_gn_angular, g_gnp_angular, index_left_all, index_right_all, weight_right, table_step);
        double gnp12 = interpolate_table_derivative(
          g_gn_angular, g_gnp_angular, index_left_all, index_right_all, weight_right, table_step);
        accumulate_f12(
          paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123,
          paramb.has_q_233, paramb.has_q_134, paramb.num_L, n, paramb.n_max_angular + 1, d12, r12, gn12, gnp12,
          Fp, sum_fxyz, f12);
      }
#else
      double fc12, fcp12;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      double fn12[MAX_NUM_N];
      double fnp12[MAX_NUM_N];
      find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
      const double* c_pair = annmb.c_angular_pair.data() + static_cast<std::size_t>(t12) *
        (paramb.n_max_angular + 1) * (paramb.basis_size_angular + 1);
      for (int n = 0; n <= paramb.n_max_angular; ++n) {
        double gn12 = 0.0;
        double gnp12 = 0.0;
        const double* c_n = c_pair + static_cast<std::size_t>(n) * (paramb.basis_size_angular + 1);
        for (int k = 0; k <= paramb.basis_size_angular; ++k) {
          gn12 += fn12[k] * c_n[k];
          gnp12 += fnp12[k] * c_n[k];
        }
        accumulate_f12(
          paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123,
          paramb.has_q_233, paramb.has_q_134, paramb.num_L, n, paramb.n_max_angular + 1, d12, r12, gn12, gnp12,
          Fp, sum_fxyz, f12);
      }
#endif

      g_force[n1][0] += f12[0];
      g_force[n1][1] += f12[1];
      g_force[n1][2] += f12[2];
      g_force[n2][0] -= f12[0];
      g_force[n2][1] -= f12[1];
      g_force[n2][2] -= f12[2];
      // always calculate the total virial:
      g_total_virial[0] -= r12[0] * f12[0]; // xx
      g_total_virial[1] -= r12[1] * f12[1]; // yy
      g_total_virial[2] -= r12[2] * f12[2]; // zz
      g_total_virial[3] -= r12[0] * f12[1]; // xy
      g_total_virial[4] -= r12[0] * f12[2]; // xz
      g_total_virial[5] -= r12[1] * f12[2]; // yz
      if (g_virial) {                       // only calculate the per-atom virial when required
        g_virial[n2][0] -= r12[0] * f12[0]; // xx
        g_virial[n2][1] -= r12[1] * f12[1]; // yy
        g_virial[n2][2] -= r12[2] * f12[2]; // zz
        g_virial[n2][3] -= r12[0] * f12[1]; // xy
        g_virial[n2][4] -= r12[0] * f12[2]; // xz
        g_virial[n2][5] -= r12[1] * f12[2]; // yz
        g_virial[n2][6] -= r12[1] * f12[0]; // yx
        g_virial[n2][7] -= r12[2] * f12[0]; // zx
        g_virial[n2][8] -= r12[2] * f12[1]; // zy
      }
    }
  }
}

void find_force_ZBL_for_lammps(
  NEP::ParaMB& paramb,
  const NEP::ZBL& zbl,
  int N,
  int* g_ilist,
  int* g_NN,
  int** g_NL,
  int* g_type,
  int* type_map,
  double** g_pos,
  double** g_force,
  double g_total_virial[6],
  double** g_virial,
  double& g_total_potential,
  double* g_potential,
  LammpsThreadLocalScratchView* scratch)
{
#if defined(_OPENMP)
  if (lammps_thread_scratch_active(scratch) && N > 0) {
    const int force_rows = scratch->force_rows;
    double total_potential = 0.0;

#pragma omp parallel num_threads(scratch->num_threads) reduction(+:total_potential)
    {
      const int tid = omp_get_thread_num();
      double* local_force =
        scratch->force_private + static_cast<std::size_t>(tid) * 3 * force_rows;
      double* local_total_virial =
        scratch->total_virial_private +
        static_cast<std::size_t>(tid) * kLammpsTotalVirialStride;
      double* local_virial = scratch->virial_private
        ? scratch->virial_private + static_cast<std::size_t>(tid) * 9 * force_rows
        : nullptr;

#pragma omp for schedule(static)
      for (int ii = 0; ii < N; ++ii) {
        int n1 = g_ilist[ii];
        int type1 = type_map[g_type[n1]]; // from LAMMPS to NEP convention
        for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
          int n2 = g_NL[n1][i1];
          double r12[3] = {
            g_pos[n2][0] - g_pos[n1][0], g_pos[n2][1] - g_pos[n1][1], g_pos[n2][2] - g_pos[n1][2]};

          double d12sq = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
          const double max_rc_outer = paramb.zbl_rc_outer_max;
          if (d12sq >= max_rc_outer * max_rc_outer) {
            continue;
          }
          double d12 = sqrt(d12sq);

          double d12inv = 1.0 / d12;
          double f, fp;
          int type2 = type_map[g_type[n2]]; // from LAMMPS to NEP convention
          int t12 = type1 * paramb.num_types + type2;
          double a_inv = paramb.zbl_a_inv_pair[t12];
          double zizj = paramb.zbl_zizj_pair[t12];
          if (zbl.flexibled) {
            int t1, t2;
            if (type1 < type2) {
              t1 = type1;
              t2 = type2;
            } else {
              t1 = type2;
              t2 = type1;
            }
            int zbl_index = t1 * zbl.num_types - (t1 * (t1 - 1)) / 2 + (t2 - t1);
            double ZBL_para[10];
            for (int i = 0; i < 10; ++i) {
              ZBL_para[i] = zbl.para[10 * zbl_index + i];
            }
            find_f_and_fp_zbl(ZBL_para, zizj, a_inv, d12, d12inv, f, fp);
          } else {
            double rc_inner = paramb.zbl_rc_inner_pair[t12];
            double rc_outer = paramb.zbl_rc_outer_pair[t12];
            find_f_and_fp_zbl(zizj, a_inv, rc_inner, rc_outer, d12, d12inv, f, fp);
          }
          double f2 = fp * d12inv * 0.5;
          double f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};
          add_lammps_force3(local_force, n1, force_rows, f12[0], f12[1], f12[2]);
          add_lammps_force3(local_force, n2, force_rows, -f12[0], -f12[1], -f12[2]);
          local_total_virial[0] -= r12[0] * f12[0]; // xx
          local_total_virial[1] -= r12[1] * f12[1]; // yy
          local_total_virial[2] -= r12[2] * f12[2]; // zz
          local_total_virial[3] -= r12[0] * f12[1]; // xy
          local_total_virial[4] -= r12[0] * f12[2]; // xz
          local_total_virial[5] -= r12[1] * f12[2]; // yz
          if (local_virial) {
            add_lammps_virial9(
              local_virial, n2, force_rows,
              -r12[0] * f12[0], -r12[1] * f12[1], -r12[2] * f12[2],
              -r12[0] * f12[1], -r12[0] * f12[2], -r12[1] * f12[2],
              -r12[1] * f12[0], -r12[2] * f12[0], -r12[2] * f12[1]);
          }
          total_potential += f * 0.5;
          if (g_potential) {
            g_potential[n1] += f * 0.5;
          }
        }
      }
    }
    g_total_potential += total_potential;
    return;
  }
#endif

  for (int ii = 0; ii < N; ++ii) {
    int n1 = g_ilist[ii];
    int type1 = type_map[g_type[n1]]; // from LAMMPS to NEP convention
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1][i1];
      double r12[3] = {
        g_pos[n2][0] - g_pos[n1][0], g_pos[n2][1] - g_pos[n1][1], g_pos[n2][2] - g_pos[n1][2]};

      double d12sq = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
      const double max_rc_outer = paramb.zbl_rc_outer_max;
      if (d12sq >= max_rc_outer * max_rc_outer) {
        continue;
      }
      double d12 = sqrt(d12sq);

      double d12inv = 1.0 / d12;
      double f, fp;
      int type2 = type_map[g_type[n2]]; // from LAMMPS to NEP convention
      int t12 = type1 * paramb.num_types + type2;
      double a_inv = paramb.zbl_a_inv_pair[t12];
      double zizj = paramb.zbl_zizj_pair[t12];
      if (zbl.flexibled) {
        int t1, t2;
        if (type1 < type2) {
          t1 = type1;
          t2 = type2;
        } else {
          t1 = type2;
          t2 = type1;
        }
        int zbl_index = t1 * zbl.num_types - (t1 * (t1 - 1)) / 2 + (t2 - t1);
        double ZBL_para[10];
        for (int i = 0; i < 10; ++i) {
          ZBL_para[i] = zbl.para[10 * zbl_index + i];
        }
        find_f_and_fp_zbl(ZBL_para, zizj, a_inv, d12, d12inv, f, fp);
      } else {
        double rc_inner = paramb.zbl_rc_inner_pair[t12];
        double rc_outer = paramb.zbl_rc_outer_pair[t12];
        find_f_and_fp_zbl(zizj, a_inv, rc_inner, rc_outer, d12, d12inv, f, fp);
      }
      double f2 = fp * d12inv * 0.5;
      double f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};
      g_force[n1][0] += f12[0]; // accumulation here
      g_force[n1][1] += f12[1];
      g_force[n1][2] += f12[2];
      g_force[n2][0] -= f12[0];
      g_force[n2][1] -= f12[1];
      g_force[n2][2] -= f12[2];
      // always calculate the total virial:
      g_total_virial[0] -= r12[0] * f12[0]; // xx
      g_total_virial[1] -= r12[1] * f12[1]; // yy
      g_total_virial[2] -= r12[2] * f12[2]; // zz
      g_total_virial[3] -= r12[0] * f12[1]; // xy
      g_total_virial[4] -= r12[0] * f12[2]; // xz
      g_total_virial[5] -= r12[1] * f12[2]; // yz
      if (g_virial) {                       // only calculate the per-atom virial when required
        g_virial[n2][0] -= r12[0] * f12[0]; // xx
        g_virial[n2][1] -= r12[1] * f12[1]; // yy
        g_virial[n2][2] -= r12[2] * f12[2]; // zz
        g_virial[n2][3] -= r12[0] * f12[1]; // xy
        g_virial[n2][4] -= r12[0] * f12[2]; // xz
        g_virial[n2][5] -= r12[1] * f12[2]; // yz
        g_virial[n2][6] -= r12[1] * f12[0]; // yx
        g_virial[n2][7] -= r12[2] * f12[0]; // zx
        g_virial[n2][8] -= r12[2] * f12[1]; // zy
      }
      g_total_potential += f * 0.5; // always calculate this
      if (g_potential) {            // only calculate when required
        g_potential[n1] += f * 0.5;
      }
    }
  }
}

#if defined(_OPENMP)
void find_force_fused_for_lammps(
  const NEP::ParaMB& paramb,
  const NEP::ANN& annmb,
  const NEP::ZBL& zbl,
  const int N,
  const int* g_ilist,
  const int* g_NN,
  int** g_NL,
  const int* g_type,
  const int* type_map,
  double** g_pos,
  const double* g_Fp,
  const double* g_sum_fxyz,
  const LammpsRadialEdgeCacheView* radial_cache,
  const LammpsAngularEdgeCacheView* angular_cache,
  double** g_force,
  double g_total_virial[6],
  double** g_virial,
  double& g_total_potential,
  double* g_potential,
  LammpsThreadLocalScratchView* scratch,
  double* phase_fused_out = nullptr,
  double* phase_reduce_out = nullptr)
{
  const int force_rows = scratch->force_rows;
  const int num_threads = scratch->num_threads;
  const std::vector<int>& touched_rows = *scratch->touched_rows;
  const int rows_to_reduce =
    scratch->dense_rows ? force_rows : static_cast<int>(touched_rows.size());
  const int n_max_radial_plus_1 = paramb.n_max_radial + 1;
  const int n_max_angular_plus_1 = paramb.n_max_angular + 1;
  const int angular_sum_stride = n_max_angular_plus_1 * NUM_OF_ABC;
  double zbl_total_potential = 0.0;
  const bool phase_timing = (phase_fused_out != nullptr && phase_reduce_out != nullptr);
  const auto t_start = phase_timing ? NepPhaseClock::now() : NepPhaseClock::time_point{};
  auto t_after_force = t_start;

#pragma omp parallel num_threads(num_threads) reduction(+:zbl_total_potential)
  {
    const int tid = omp_get_thread_num();
    const int actual_threads = omp_get_num_threads();
    double* local_force =
      scratch->force_private + static_cast<std::size_t>(tid) * 3 * force_rows;
    double* local_total_virial =
      scratch->total_virial_private +
      static_cast<std::size_t>(tid) * kLammpsTotalVirialStride;
    double* local_virial = scratch->virial_private
      ? scratch->virial_private + static_cast<std::size_t>(tid) * 9 * force_rows
      : nullptr;

    // First-touch parallel zeroing in each thread's own cache slice.
    for (int d = 0; d < 6; ++d) {
      local_total_virial[d] = 0.0;
    }
    if (scratch->dense_rows) {
      std::fill(local_force, local_force + static_cast<std::size_t>(3) * force_rows, 0.0);
      if (local_virial) {
        std::fill(local_virial, local_virial + static_cast<std::size_t>(9) * force_rows, 0.0);
      }
    } else {
      for (int row : touched_rows) {
        local_force[lammps_vector_index(row, 0, force_rows)] = 0.0;
        local_force[lammps_vector_index(row, 1, force_rows)] = 0.0;
        local_force[lammps_vector_index(row, 2, force_rows)] = 0.0;
        if (local_virial) {
          for (int d = 0; d < 9; ++d) {
            local_virial[lammps_virial_index(row, d, force_rows)] = 0.0;
          }
        }
      }
    }

#pragma omp for schedule(static)
    for (int ii = 0; ii < N; ++ii) {
      const int n1 = g_ilist[ii];
      const double* fp_center = g_Fp + static_cast<std::size_t>(n1) * annmb.dim;
      double center_fx = 0.0;
      double center_fy = 0.0;
      double center_fz = 0.0;
      double center_virial[6] = {0.0};

      // Radial contribution
      if (radial_cache && radial_cache->counts) {
        const int edge_begin = radial_cache->offsets[ii];
        const int edge_end = edge_begin + radial_cache->counts[ii];
        for (int edge_index = edge_begin; edge_index < edge_end; ++edge_index) {
          const int n2 = radial_cache->neighbors[edge_index];
          const double rx = radial_cache->x12[edge_index];
          const double ry = radial_cache->y12[edge_index];
          const double rz = radial_cache->z12[edge_index];
          const double* gnp_edge =
            radial_cache->gnp + static_cast<std::size_t>(edge_index) * n_max_radial_plus_1;
          double radial_scale = 0.0;
          for (int n = 0; n < n_max_radial_plus_1; ++n) {
            radial_scale += fp_center[n] * gnp_edge[n];
          }
          radial_scale /= radial_cache->d12[edge_index];
          const double fx = radial_scale * rx;
          const double fy = radial_scale * ry;
          const double fz = radial_scale * rz;

          center_fx += fx;
          center_fy += fy;
          center_fz += fz;
          add_lammps_force3(local_force, n2, force_rows, -fx, -fy, -fz);

          center_virial[0] -= rx * fx;
          center_virial[1] -= ry * fy;
          center_virial[2] -= rz * fz;
          center_virial[3] -= rx * fy;
          center_virial[4] -= rx * fz;
          center_virial[5] -= ry * fz;
          if (local_virial) {
            add_lammps_virial9(
              local_virial, n2, force_rows,
              -rx * fx, -ry * fy, -rz * fz,
              -rx * fy, -rx * fz, -ry * fz,
              -ry * fx, -rz * fx, -rz * fy);
          }
        }
      }

      // Angular contribution
      if (angular_cache && angular_cache->counts) {
        const int edge_begin = angular_cache->offsets[ii];
        const int edge_end = edge_begin + angular_cache->counts[ii];
        if (edge_end > edge_begin) {
          const double* Fp = fp_center + paramb.n_max_radial + 1;
          const double* sum_fxyz =
            g_sum_fxyz + static_cast<std::size_t>(n1) * angular_sum_stride;
          accumulate_lammps_angular_center_edges(
            paramb, n_max_angular_plus_1, edge_begin, edge_end, Fp, sum_fxyz, angular_cache,
            [&](const int n2, const double rx, const double ry, const double rz,
                const double fx, const double fy, const double fz) {
              center_fx += fx;
              center_fy += fy;
              center_fz += fz;
              add_lammps_force3(local_force, n2, force_rows, -fx, -fy, -fz);

              center_virial[0] -= rx * fx;
              center_virial[1] -= ry * fy;
              center_virial[2] -= rz * fz;
              center_virial[3] -= rx * fy;
              center_virial[4] -= rx * fz;
              center_virial[5] -= ry * fz;
              if (local_virial) {
                add_lammps_virial9(
                  local_virial, n2, force_rows,
                  -rx * fx, -ry * fy, -rz * fz,
                  -rx * fy, -rx * fz, -ry * fz,
                  -ry * fx, -rz * fx, -rz * fy);
              }
            });
        }
      }

      // ZBL contribution
      if (zbl.enabled) {
        const int type1 = type_map[g_type[n1]];
        const double max_rc_outer_sq = paramb.zbl_rc_outer_max * paramb.zbl_rc_outer_max;
        const int nn = g_NN[n1];
        const int* nl = g_NL[n1];
        for (int i1 = 0; i1 < nn; ++i1) {
          const int n2 = nl[i1];
          const double r12[3] = {
            g_pos[n2][0] - g_pos[n1][0],
            g_pos[n2][1] - g_pos[n1][1],
            g_pos[n2][2] - g_pos[n1][2]};
          const double d12sq = r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2];
          if (d12sq >= max_rc_outer_sq) {
            continue;
          }
          const double d12 = sqrt(d12sq);
          const double d12inv = 1.0 / d12;
          double f, fp;
          const int type2 = type_map[g_type[n2]];
          const int t12 = type1 * static_cast<int>(paramb.num_types) + type2;
          const double a_inv = paramb.zbl_a_inv_pair[t12];
          const double zizj = paramb.zbl_zizj_pair[t12];
          if (zbl.flexibled) {
            const int t1 = type1 < type2 ? type1 : type2;
            const int t2 = type1 < type2 ? type2 : type1;
            const int zbl_index = t1 * zbl.num_types - (t1 * (t1 - 1)) / 2 + (t2 - t1);
            double ZBL_para[10];
            for (int k = 0; k < 10; ++k) {
              ZBL_para[k] = zbl.para[10 * zbl_index + k];
            }
            find_f_and_fp_zbl(ZBL_para, zizj, a_inv, d12, d12inv, f, fp);
          } else {
            find_f_and_fp_zbl(
              zizj, a_inv, paramb.zbl_rc_inner_pair[t12], paramb.zbl_rc_outer_pair[t12],
              d12, d12inv, f, fp);
          }
          const double f2 = fp * d12inv * 0.5;
          const double f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};
          center_fx += f12[0];
          center_fy += f12[1];
          center_fz += f12[2];
          add_lammps_force3(local_force, n2, force_rows, -f12[0], -f12[1], -f12[2]);
          center_virial[0] -= r12[0] * f12[0];
          center_virial[1] -= r12[1] * f12[1];
          center_virial[2] -= r12[2] * f12[2];
          center_virial[3] -= r12[0] * f12[1];
          center_virial[4] -= r12[0] * f12[2];
          center_virial[5] -= r12[1] * f12[2];
          if (local_virial) {
            add_lammps_virial9(
              local_virial, n2, force_rows,
              -r12[0] * f12[0], -r12[1] * f12[1], -r12[2] * f12[2],
              -r12[0] * f12[1], -r12[0] * f12[2], -r12[1] * f12[2],
              -r12[1] * f12[0], -r12[2] * f12[0], -r12[2] * f12[1]);
          }
          zbl_total_potential += f * 0.5;
          if (g_potential) {
            g_potential[n1] += f * 0.5;
          }
        }
      }

      add_lammps_force3(local_force, n1, force_rows, center_fx, center_fy, center_fz);
      for (int d = 0; d < 6; ++d) {
        local_total_virial[d] += center_virial[d];
      }
    }

    // Parallel reduction of thread-local forces and per-atom virials inside the same region.
    if (phase_timing && tid == 0) {
      t_after_force = NepPhaseClock::now();
    }
#pragma omp for schedule(static) nowait
    for (int i = 0; i < rows_to_reduce; ++i) {
      const int n = scratch->dense_rows ? i : touched_rows[i];
      double fx = 0.0;
      double fy = 0.0;
      double fz = 0.0;
      for (int t = 0; t < actual_threads; ++t) {
        const std::size_t base = static_cast<std::size_t>(t) * 3 * force_rows;
        fx += scratch->force_private[base + lammps_vector_index(n, 0, force_rows)];
        fy += scratch->force_private[base + lammps_vector_index(n, 1, force_rows)];
        fz += scratch->force_private[base + lammps_vector_index(n, 2, force_rows)];
      }
      g_force[n][0] += fx;
      g_force[n][1] += fy;
      g_force[n][2] += fz;
      if (g_virial && scratch->virial_private) {
        for (int d = 0; d < 9; ++d) {
          double sum = 0.0;
          for (int t = 0; t < actual_threads; ++t) {
            const std::size_t base = static_cast<std::size_t>(t) * 9 * force_rows;
            sum += scratch->virial_private[base + lammps_virial_index(n, d, force_rows)];
          }
          g_virial[n][d] += sum;
        }
      }
    }

#pragma omp single nowait
    {
      for (int d = 0; d < 6; ++d) {
        double sum = 0.0;
        for (int t = 0; t < actual_threads; ++t) {
          sum += scratch->total_virial_private[
            static_cast<std::size_t>(t) * kLammpsTotalVirialStride + d];
        }
        g_total_virial[d] += sum;
      }
    }
  }
  if (phase_timing) {
    const auto t_end = NepPhaseClock::now();
    *phase_fused_out = std::chrono::duration<double>(t_after_force - t_start).count();
    *phase_reduce_out = std::chrono::duration<double>(t_end - t_after_force).count();
  }
  g_total_potential += zbl_total_potential;
}
#endif

std::vector<std::string> get_tokens(std::istream& input)
{
  std::string line;
  std::getline(input, line);
  std::istringstream iss(line);
  std::vector<std::string> tokens{
    std::istream_iterator<std::string>{iss}, std::istream_iterator<std::string>{}};
  return tokens;
}

void print_tokens(const std::vector<std::string>& tokens)
{
  std::cout << "Line:";
  for (const auto& token : tokens) {
    std::cout << " " << token;
  }
  std::cout << std::endl;
}

int get_int_from_token(const std::string& token, const char* filename, const int line)
{
  int value = 0;
  try {
    value = std::stoi(token);
  } catch (const std::exception& e) {
    throw std::invalid_argument(
      "invalid integer token '" + token + "' at " + filename + ":" + std::to_string(line));
  }
  return value;
}

double get_double_from_token(const std::string& token, const char* filename, const int line)
{
  double value = 0;
  try {
    value = std::stod(token);
  } catch (const std::exception& e) {
    throw std::invalid_argument(
      "invalid floating-point token '" + token + "' at " + filename + ":" + std::to_string(line));
  }
  return value;
}

struct SpinPhaseBreakdown {
  double setup = 0.0;
  double edges = 0.0;
  double unpack = 0.0;
  double merge = 0.0;
  double contract = 0.0;
  double chiral = 0.0;
  double copy = 0.0;
  double ann = 0.0;
  double gradient_nonchiral = 0.0;
  double gradient_chiral = 0.0;
};

bool spin_type_active(
  const std::vector<int>& mask,
  const int type)
{
  return mask.empty() || mask[static_cast<std::size_t>(type)] != 0;
}

double spin_pair_cutoff(
  const NEP::ParaMB& paramb,
  const int type_pair)
{
  if (paramb.spin_cutoff_by_type.empty()) {
    return paramb.spin_cutoff_radial;
  }
  const int center_type = type_pair / paramb.num_types;
  const int neighbor_type = type_pair % paramb.num_types;
  return 0.5 * (
    paramb.spin_cutoff_by_type[static_cast<std::size_t>(center_type)] +
    paramb.spin_cutoff_by_type[static_cast<std::size_t>(neighbor_type)]);
}

void make_spin_edge_weights(
  const NEP::ParaMB& p, const NEP::ANN& ann, int pair, double distance,
  nep_adapters::cpu_spin::Edge& edge)
{
  const double cutoff = !p.spin_cutoff_pair.empty()
    ? p.spin_cutoff_pair[static_cast<std::size_t>(pair)]
    : spin_pair_cutoff(p, pair);
  const double inv_cutoff = !p.spin_cutoff_inv_pair.empty()
    ? p.spin_cutoff_inv_pair[static_cast<std::size_t>(pair)]
    : 1.0 / cutoff;
  double fc, fcp, fn[MAX_NUM_N], fnp[MAX_NUM_N];
  find_fc_and_fcp(cutoff, inv_cutoff, distance, fc, fcp);
  find_fn_and_fnp(p.spin_basis_size, inv_cutoff, distance, fc, fcp, fn, fnp);
  const int basis = p.spin_basis_size + 1;
  if (!ann.c_spin_radial_pair.empty()) {
    const double* pair_coeff =
      ann.c_spin_radial_pair.data() +
      static_cast<std::size_t>(pair) * static_cast<std::size_t>(p.spin_compress) *
        static_cast<std::size_t>(basis);
    for (int c = 0; c < p.spin_compress; ++c) {
      const double* coeff_c = pair_coeff + static_cast<std::size_t>(c) * basis;
      double w = 0.0;
      double dw = 0.0;
      for (int k = 0; k < basis; ++k) {
        w += coeff_c[k] * fn[k];
        dw += coeff_c[k] * fnp[k];
      }
      edge.weights[c] = w;
      edge.derivatives[c] = dw;
    }
    return;
  }
  for (int c = 0; c < p.spin_compress; ++c) {
    edge.weights[c] = 0.0;
    edge.derivatives[c] = 0.0;
  }
  for (int a = 0; a <= p.n_max_angular; ++a) {
    double value = 0.0, derivative = 0.0;
    const double* coefficients = ann.c_angular_pair.data() +
      (static_cast<std::size_t>(pair) * (p.n_max_angular + 1) + a) * basis;
    for (int k = 0; k < basis; ++k) {
      value += coefficients[k] * fn[k];
      derivative += coefficients[k] * fnp[k];
    }
    for (int c = 0; c < p.spin_compress; ++c) {
      const double cs = ann.c_spin[a * p.spin_compress + c];
      edge.weights[c] += value * cs;
      edge.derivatives[c] += derivative * cs;
    }
  }
}

inline void find_fc_and_fcp_unit_poly(
  const double u, const double inv_rc, double& fc, double& fcp)
{
  // Exact half-angle Taylor polynomial for u in [0, 1]:
  // t = (PI/2) * (u - 0.5) in [-PI/4, PI/4], truncation error < 2e-14 (full FP64 accuracy).
  const double t = PI_HALF * (u - 0.5);
  const double t2 = t * t;
  const double s = t * (1.0 + t2 * (
    -1.0 / 6.0 + t2 * (
     1.0 / 120.0 + t2 * (
    -1.0 / 5040.0 + t2 * (
     1.0 / 362880.0 + t2 * (
    -1.0 / 39916800.0 + t2 * (
     1.0 / 6227020800.0)))))));
  const double c = 1.0 + t2 * (
    -0.5 + t2 * (
     1.0 / 24.0 + t2 * (
    -1.0 / 720.0 + t2 * (
     1.0 / 40320.0 + t2 * (
    -1.0 / 3628800.0 + t2 * (
     1.0 / 479001600.0 + t2 * (
    -1.0 / 87178291200.0)))))));
  fc = 0.5 - s * c;
  fcp = -PI_HALF * inv_rc * (1.0 - 2.0 * s * s);
}

void fill_spin_edge_weights_batch(
  const NEP::ParaMB& p,
  const NEP::ANN& ann,
  const int* edge_pairs,
  nep_adapters::cpu_spin::Edge* edges,
  const int count)
{
  if (count <= 0) {
    return;
  }
  const int basis = p.spin_basis_size + 1;
  const int cmax = p.spin_compress;
  const bool use_precomputed_cutoffs = !p.spin_cutoff_inv_pair.empty();
  const bool use_pair_coeff = !ann.c_spin_radial_pair.empty();
  if (!use_precomputed_cutoffs || !use_pair_coeff || p.spin_basis_size < 1) {
    for (int e = 0; e < count; ++e) {
      make_spin_edge_weights(p, ann, edge_pairs[e], edges[e].distance, edges[e]);
    }
    return;
  }

  constexpr int kVec = 8;
  const double* NEP_RESTRICT inv_rc_table = p.spin_cutoff_inv_pair.data();
  const double* NEP_RESTRICT pair_coeff_all = ann.c_spin_radial_pair.data();
  const std::size_t pair_stride = static_cast<std::size_t>(cmax) * static_cast<std::size_t>(basis);

  for (int e0 = 0; e0 < count; e0 += kVec) {
    const int n = std::min(kVec, count - e0);
    alignas(64) double dist_v[kVec];
    alignas(64) double inv_rc_v[kVec];
    alignas(64) double fc_v[kVec];
    alignas(64) double fcp_v[kVec];
    alignas(64) double x_v[kVec];
    alignas(64) double dxd_v[kVec];
    alignas(64) double fn_v[MAX_NUM_N][kVec];
    alignas(64) double fnp_v[MAX_NUM_N][kVec];

    for (int b = 0; b < n; ++b) {
      dist_v[b] = edges[e0 + b].distance;
      inv_rc_v[b] = inv_rc_table[static_cast<std::size_t>(edge_pairs[e0 + b])];
    }
    for (int b = n; b < kVec; ++b) {
      dist_v[b] = dist_v[0];
      inv_rc_v[b] = inv_rc_v[0];
    }

    // Vectorized 8-wide exact cutoff polynomial + Chebyshev basis evaluation.
    for (int b = 0; b < kVec; ++b) {
      const double inv_rc = inv_rc_v[b];
      const double u = dist_v[b] * inv_rc;
      double fc, fcp;
      find_fc_and_fcp_unit_poly(u, inv_rc, fc, fcp);
      fc_v[b] = fc;
      fcp_v[b] = fcp;
      const double um1 = u - 1.0;
      const double x = 2.0 * um1 * um1 - 1.0;
      x_v[b] = x;
      dxd_v[b] = 2.0 * um1 * inv_rc;
      fn_v[0][b] = 1.0;
      fnp_v[0][b] = 0.0;
      fn_v[1][b] = x;
      fnp_v[1][b] = 1.0;
    }

    alignas(64) double u0_v[kVec];
    alignas(64) double u1_v[kVec];
    for (int b = 0; b < kVec; ++b) {
      u0_v[b] = 1.0;
      u1_v[b] = 2.0 * x_v[b];
    }
    for (int m = 2; m <= p.spin_basis_size; ++m) {
      const double dm = static_cast<double>(m);
      for (int b = 0; b < kVec; ++b) {
        const double two_x = 2.0 * x_v[b];
        fn_v[m][b] = two_x * fn_v[m - 1][b] - fn_v[m - 2][b];
        fnp_v[m][b] = dm * u1_v[b];
        const double u2 = two_x * u1_v[b] - u0_v[b];
        u0_v[b] = u1_v[b];
        u1_v[b] = u2;
      }
    }
    for (int m = 0; m < basis; ++m) {
      for (int b = 0; b < kVec; ++b) {
        const double fn_half = (fn_v[m][b] + 1.0) * 0.5;
        const double fnp_raw = fnp_v[m][b] * dxd_v[b];
        fnp_v[m][b] = fnp_raw * fc_v[b] + fn_half * fcp_v[b];
        fn_v[m][b] = fn_half * fc_v[b];
      }
    }

    for (int b = 0; b < n; ++b) {
      double fn_e[MAX_NUM_N];
      double fnp_e[MAX_NUM_N];
      for (int m = 0; m < basis; ++m) {
        fn_e[m] = fn_v[m][b];
        fnp_e[m] = fnp_v[m][b];
      }
      const double* NEP_RESTRICT pair_coeff =
        pair_coeff_all + static_cast<std::size_t>(edge_pairs[e0 + b]) * pair_stride;
      auto& edge = edges[e0 + b];
      for (int c = 0; c < cmax; ++c) {
        const double* NEP_RESTRICT coeff_c = pair_coeff + static_cast<std::size_t>(c) * basis;
        double w = 0.0;
        double dw = 0.0;
        for (int k = 0; k < basis; ++k) {
          w += coeff_c[k] * fn_e[k];
          dw += coeff_c[k] * fnp_e[k];
        }
        edge.weights[c] = w;
        edge.derivatives[c] = dw;
      }
    }
  }
}

void make_spin_batch_edges(
  const NEP::ParaMB& paramb,
  const NEP::ANN& annmb,
  const int atom_count,
  const int center,
  const int* neighbor_count,
  const int* neighbors,
  const int* types,
  const double* x12,
  const double* y12,
  const double* z12,
  std::vector<nep_adapters::cpu_spin::Edge>& edges)
{
  edges.clear();
  edges.reserve(static_cast<std::size_t>(neighbor_count[center]));
  for (int slot = 0; slot < neighbor_count[center]; ++slot) {
    const std::size_t index = static_cast<std::size_t>(slot) * atom_count + center;
    const int neighbor = neighbors[index];
    if (neighbor < 0) {
      continue;
    }
    const double dx = x12[index];
    const double dy = y12[index];
    const double dz = z12[index];
    const double distance = std::sqrt(dx * dx + dy * dy + dz * dz);
    const int type_pair =
      types[center] * static_cast<int>(paramb.num_types) + types[neighbor];
    if (!(distance > 1.0e-12 &&
          distance < spin_pair_cutoff(paramb, type_pair))) {
      continue;
    }
    nep_adapters::cpu_spin::Edge edge;
    edge.neighbor = neighbor;
    edge.displacement[0] = dx;
    edge.displacement[1] = dy;
    edge.displacement[2] = dz;
    edge.distance = distance;
    make_spin_edge_weights(
      paramb, annmb,
      type_pair,
      distance, edge);
    edges.push_back(edge);
  }
}

void fill_spin_batch_descriptor(
  const NEP::ParaMB& paramb,
  const NEP::ANN& annmb,
  const int atom_count,
  const int* neighbor_count,
  const int* neighbors,
  const int* types,
  const double* x12,
  const double* y12,
  const double* z12,
  const double* spins_soa3,
  double* descriptor_soa,
  nep_adapters::cpu_spin::PrimitiveTable& primitives,
  std::vector<double>* saved_moments = nullptr)
{
  const auto layout = nep_adapters::spin_density::Layout(paramb.spin_compress, paramb.spin_l_max, paramb.spin_order, paramb.spin_soc);
  const std::size_t moment_count = layout.channels * layout.components;
  if (saved_moments) saved_moments->resize(static_cast<std::size_t>(atom_count) * moment_count);
  primitives.resize(static_cast<std::size_t>(atom_count) * layout.spin_components);
  for (int atom = 0; atom < atom_count; ++atom) {
    double s[3];
    for (int d = 0; d < 3; ++d) s[d] = spins_soa3[static_cast<std::size_t>(d) * atom_count + atom];
    nep_adapters::cpu_spin::primitives_at(layout, s, primitives, atom);
  }
  std::vector<nep_adapters::cpu_spin::Edge> edges;
  nep_adapters::cpu_spin::CenterScratch scratch;
  std::vector<double> raw(static_cast<std::size_t>(layout.dimension));
  for (int atom = 0; atom < atom_count; ++atom) {
    std::fill(raw.begin(), raw.end(), 0.0);
    {
      make_spin_batch_edges(
        paramb, annmb, atom_count, atom, neighbor_count, neighbors, types,
        x12, y12, z12, edges);
      nep_adapters::cpu_spin::forward(layout, atom, primitives,
        annmb.c_spin + (paramb.n_max_angular + 1) * paramb.spin_compress, edges, scratch, raw.data());
    }
    if (saved_moments)
      std::copy_n(scratch.moments.data(), moment_count,
                  saved_moments->data() + static_cast<std::size_t>(atom) * moment_count);
    for (int d = 0; d < layout.dimension; ++d) {
      descriptor_soa[
        static_cast<std::size_t>(paramb.struct_dim + d) * atom_count + atom] =
        raw[d] * paramb.q_scaler[paramb.struct_dim + d];
    }
  }
}

void add_spin_batch_gradient(
  const NEP::ParaMB& paramb,
  const NEP::ANN& annmb,
  const int atom_count,
  const int* neighbor_count,
  const int* neighbors,
  const int* types,
  const double* x12,
  const double* y12,
  const double* z12,
  const double* descriptor_gradient,
  double* force_soa3,
  double* virial_soa9,
  double* mforce_soa3,
  double* spin_transfer_soa9,
  const std::vector<double>& saved_moments,
  const nep_adapters::cpu_spin::PrimitiveTable& primitives)
{
  const auto layout = nep_adapters::spin_density::Layout(paramb.spin_compress, paramb.spin_l_max, paramb.spin_order, paramb.spin_soc);
  const std::size_t moment_count = layout.channels * layout.components;
  if (saved_moments.size() != static_cast<std::size_t>(atom_count) * moment_count)
    throw std::logic_error("spin forward moment cache size mismatch");
  if (primitives.size() != static_cast<std::size_t>(atom_count) * layout.spin_components)
    throw std::logic_error("spin primitive cache size mismatch");
  std::vector<double> spin_gradient(static_cast<std::size_t>(atom_count) * 3, 0.0);
  std::vector<nep_adapters::cpu_spin::Edge> edges;
  nep_adapters::cpu_spin::CenterScratch scratch;
  for (int atom = 0; atom < atom_count; ++atom) {
    make_spin_batch_edges(
      paramb, annmb, atom_count, atom, neighbor_count, neighbors, types,
      x12, y12, z12, edges);
    const double* moments = saved_moments.data() + static_cast<std::size_t>(atom) * moment_count;
    scratch.moments.assign(moments, moments + moment_count);
    double center_spin_gradient[3] = {};
    nep_adapters::cpu_spin::gradients(
      layout, atom, primitives, annmb.c_spin + (paramb.n_max_angular + 1) * paramb.spin_compress, edges,
      descriptor_gradient + static_cast<std::size_t>(atom) * annmb.dim + paramb.struct_dim,
      scratch, center_spin_gradient);
    for (int d = 0; d < 3; ++d) {
      spin_gradient[static_cast<std::size_t>(atom) * 3 + d] += center_spin_gradient[d];
    }
    for (const auto& edge : scratch.edge_gradients) {
      const int neighbor = edge.neighbor;
      for (int d = 0; d < 3; ++d) {
        force_soa3[static_cast<std::size_t>(d) * atom_count + atom] += edge.position[d];
        force_soa3[static_cast<std::size_t>(d) * atom_count + neighbor] -= edge.position[d];
        spin_gradient[static_cast<std::size_t>(neighbor) * 3 + d] += edge.neighbor_spin[d];
      }
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          const int component = 3 * a + b;
          virial_soa9[static_cast<std::size_t>(component) * atom_count + neighbor] -=
            edge.displacement[a] * edge.position[b];
          if (spin_transfer_soa9 &&
              spin_type_active(paramb.spin_dof_type_active, types[neighbor])) {
            spin_transfer_soa9[
              static_cast<std::size_t>(component) * atom_count + neighbor] -=
              edge.displacement[a] * edge.neighbor_spin[b];
          }
        }
      }
    }
  }
  for (int atom = 0; atom < atom_count; ++atom) {
    const bool active = spin_type_active(paramb.spin_dof_type_active, types[atom]);
    for (int d = 0; d < 3; ++d) {
      mforce_soa3[static_cast<std::size_t>(d) * atom_count + atom] = active
        ? -spin_gradient[static_cast<std::size_t>(atom) * 3 + d]
        : 0.0;
    }
  }
}

bool compute_spin_lammps_centers(
  const NEP::ParaMB& paramb,
  const NEP::ANN& annmb,
  const nep_adapters::spin_density::Layout& layout,
  const int atom_capacity,
  const int inum,
  const int* ilist,
  const int* NN,
  int** NL,
  const int* lammps_type,
  const int* type_map,
  double** positions,
  double** lammps_spins,
  int* spin_types,
  double* spins_aos3,
  const std::vector<double>& spin_baseline,
  const std::vector<nep_adapters::detail::SpinWall>& spin_walls,
  double* descriptor_aos,
  double* Fp,
  const double* sum_fxyz,
  const LammpsRadialEdgeCacheView* radial_cache,
  const LammpsAngularEdgeCacheView* angular_cache,
  double& total_potential,
  double* potential,
  double** force,
  double** mforce,
  double total_virial[6],
  double** virial,
  double** spin_transfer,
  LammpsThreadLocalScratchView* lammps_scratch,
  const bool fuse_scratch_lifecycle,
  nep_adapters::cpu_spin::PrimitiveTable& primitives,
  std::vector<std::vector<nep_adapters::cpu_spin::Edge>>& thread_edges,
  std::vector<nep_adapters::cpu_spin::CenterScratch>& thread_scratch,
  std::vector<nep_adapters::cpu_spin::Batch8Scratch>& thread_batch8,
  const bool build_primitives = true)
{
  const bool use_private = lammps_spin_scratch_active(lammps_scratch);
#if defined(_OPENMP)
  const int num_threads = use_private ? lammps_scratch->num_threads : 1;
  const bool use_parallel = use_private && num_threads > 1 && inum > 0;
#else
  const int num_threads = 1;
  const bool use_parallel = false;
#endif
  double reduced_potential = 0.0;
  // Rebuild from masked spins each call, including ghosts, then share read-only.
  if (build_primitives) {
    const std::size_t needed_primitives =
      static_cast<std::size_t>(atom_capacity) * layout.spin_components;
    if (primitives.size() < needed_primitives) {
      primitives.resize(needed_primitives);
    }
  }
  const int worker_slots = use_parallel ? num_threads : 1;
  if (static_cast<int>(thread_edges.size()) < worker_slots * 8) {
    thread_edges.resize(static_cast<std::size_t>(worker_slots) * 8);
  }
  if (static_cast<int>(thread_scratch.size()) < worker_slots * 8) {
    thread_scratch.resize(static_cast<std::size_t>(worker_slots) * 8);
  }
  if (static_cast<int>(thread_batch8.size()) < worker_slots) {
    thread_batch8.resize(static_cast<std::size_t>(worker_slots));
  }
  const double* path_weights =
    annmb.c_spin + (paramb.n_max_angular + 1) * paramb.spin_compress;
  const bool has_spin_walls = !spin_walls.empty();
  const bool use_precomputed_cutoffs = !paramb.spin_cutoff_sq_pair.empty();
  const int num_types = static_cast<int>(paramb.num_types);
  const int n_max_radial_plus_1 = paramb.n_max_radial + 1;
  const int n_max_angular_plus_1 = paramb.n_max_angular + 1;
  const int angular_sum_stride = n_max_angular_plus_1 * NUM_OF_ABC;
  const bool fuse_radial =
    lammps_radial_edge_cache_active(radial_cache) &&
    radial_cache->num_centers == inum &&
    radial_cache->n_max_radial_plus_1 == n_max_radial_plus_1;
  const bool fuse_angular =
    lammps_angular_edge_cache_active(angular_cache) &&
    angular_cache->num_centers == inum &&
    angular_cache->n_max_angular_plus_1 == n_max_angular_plus_1;
  const bool mask_spin_types = paramb.spin_type_semantics != 0;
  bool spin_reuse_radial_cache =
    fuse_radial && use_precomputed_cutoffs && !paramb.rc_radial_pair.empty();
  if (spin_reuse_radial_cache) {
    for (std::size_t t12 = 0; t12 < paramb.num_types_sq; ++t12) {
      if (paramb.spin_cutoff_pair[t12] > paramb.rc_radial_pair[t12]) {
        spin_reuse_radial_cache = false;
        break;
      }
    }
  }

#if defined(_OPENMP)
#pragma omp parallel num_threads(num_threads) if(use_parallel) reduction(+:reduced_potential)
#endif
  {
#if defined(_OPENMP)
    const int tid = use_parallel ? omp_get_thread_num() : 0;
    const int actual_threads = use_parallel ? omp_get_num_threads() : 1;
#else
    const int tid = 0;
    const int actual_threads = 1;
#endif
    const int force_rows = use_private ? lammps_scratch->force_rows : atom_capacity;
    double* local_force = use_private
      ? lammps_scratch->force_private + static_cast<std::size_t>(tid) * 3 * force_rows
      : nullptr;
    double* local_mforce = use_private
      ? lammps_scratch->mforce_private + static_cast<std::size_t>(tid) * 3 * force_rows
      : nullptr;
    double* local_total_virial = use_private
      ? lammps_scratch->total_virial_private +
          static_cast<std::size_t>(tid) * kLammpsTotalVirialStride
      : total_virial;
    double* local_virial = use_private && lammps_scratch->virial_private
      ? lammps_scratch->virial_private + static_cast<std::size_t>(tid) * 9 * force_rows
      : nullptr;
    double* local_spin_transfer = use_private && lammps_scratch->spin_transfer_private
      ? lammps_scratch->spin_transfer_private + static_cast<std::size_t>(tid) * 9 * force_rows
      : nullptr;

    // First-touch per-thread zeroing of private scratch slice.
    if (use_private && fuse_scratch_lifecycle) {
      for (int d = 0; d < 6; ++d) {
        local_total_virial[d] = 0.0;
      }
      if (lammps_scratch->dense_rows) {
        std::fill(local_force, local_force + static_cast<std::size_t>(3) * force_rows, 0.0);
        std::fill(local_mforce, local_mforce + static_cast<std::size_t>(3) * force_rows, 0.0);
        if (local_virial) {
          std::fill(local_virial, local_virial + static_cast<std::size_t>(9) * force_rows, 0.0);
        }
        if (local_spin_transfer) {
          std::fill(
            local_spin_transfer,
            local_spin_transfer + static_cast<std::size_t>(9) * force_rows, 0.0);
        }
      } else {
        const std::vector<int>& touched_rows = *lammps_scratch->touched_rows;
        for (int n : touched_rows) {
          for (int d = 0; d < 3; ++d) {
            local_force[lammps_vector_index(n, d, force_rows)] = 0.0;
            local_mforce[lammps_vector_index(n, d, force_rows)] = 0.0;
          }
          if (local_virial) {
            for (int d = 0; d < 9; ++d) {
              local_virial[lammps_virial_index(n, d, force_rows)] = 0.0;
            }
          }
          if (local_spin_transfer) {
            for (int d = 0; d < 9; ++d) {
              local_spin_transfer[lammps_virial_index(n, d, force_rows)] = 0.0;
            }
          }
        }
      }
    }

    std::vector<nep_adapters::cpu_spin::Edge>* edges_slots =
      thread_edges.data() + static_cast<std::size_t>(tid) * 8;
    nep_adapters::cpu_spin::CenterScratch* scratch_slots =
      thread_scratch.data() + static_cast<std::size_t>(tid) * 8;
    nep_adapters::cpu_spin::Batch8Scratch& batch8 =
      thread_batch8[static_cast<std::size_t>(tid)];
    std::vector<int> edge_pairs;
    double raw[MAX_DIM];
    if (build_primitives) {
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
      for (int atom = 0; atom < atom_capacity; ++atom) {
        const int mapped_type = type_map[lammps_type[atom]];
        spin_types[atom] = mapped_type;
        double* s_dst = spins_aos3 + static_cast<std::size_t>(atom) * 3;
        if (mask_spin_types && !paramb.spin_dof_type_active[static_cast<std::size_t>(mapped_type)]) {
          s_dst[0] = 0.0;
          s_dst[1] = 0.0;
          s_dst[2] = 0.0;
        } else {
          const double mu = lammps_spins[atom][3];
          s_dst[0] = mu * lammps_spins[atom][0];
          s_dst[1] = mu * lammps_spins[atom][1];
          s_dst[2] = mu * lammps_spins[atom][2];
        }
        nep_adapters::cpu_spin::primitives_at(layout, s_dst, primitives, atom);
      }
    }

    auto build_spin_edges = [&](
        const int ii,
        const int atom,
        const int atom_type,
        std::vector<nep_adapters::cpu_spin::Edge>& edges_out) {
      const int type_base = atom_type * num_types;
      edges_out.clear();
      edge_pairs.clear();
      if (spin_reuse_radial_cache) {
        const int edge_begin = radial_cache->offsets[ii];
        const int edge_end = edge_begin + radial_cache->counts[ii];
        const int cand_count = edge_end - edge_begin;
        if (static_cast<int>(edges_out.capacity()) < cand_count) {
          edges_out.reserve(static_cast<std::size_t>(cand_count));
        }
        if (static_cast<int>(edge_pairs.capacity()) < cand_count) {
          edge_pairs.reserve(static_cast<std::size_t>(cand_count));
        }
        const int* NEP_RESTRICT r_neighbors = radial_cache->neighbors;
        const double* NEP_RESTRICT r_x12 = radial_cache->x12;
        const double* NEP_RESTRICT r_y12 = radial_cache->y12;
        const double* NEP_RESTRICT r_z12 = radial_cache->z12;
        const double* NEP_RESTRICT r_d12 = radial_cache->d12;
        const double* NEP_RESTRICT spin_rc_pair = paramb.spin_cutoff_pair.data();
        for (int e_idx = edge_begin; e_idx < edge_end; ++e_idx) {
          const int neighbor = r_neighbors[e_idx];
          const int type_pair = type_base + spin_types[neighbor];
          const double distance = r_d12[e_idx];
          if (!(distance > 1.0e-12 && distance < spin_rc_pair[static_cast<std::size_t>(type_pair)])) {
            continue;
          }
          edges_out.emplace_back();
          auto& edge = edges_out.back();
          edge.neighbor = neighbor;
          edge.displacement[0] = r_x12[e_idx];
          edge.displacement[1] = r_y12[e_idx];
          edge.displacement[2] = r_z12[e_idx];
          edge.distance = distance;
          edge_pairs.push_back(type_pair);
        }
      } else {
        const double ax = positions[atom][0];
        const double ay = positions[atom][1];
        const double az = positions[atom][2];
        const int nn = NN[atom];
        const int* nl = NL[atom];
        if (static_cast<int>(edges_out.capacity()) < nn) {
          edges_out.reserve(static_cast<std::size_t>(nn));
        }
        if (static_cast<int>(edge_pairs.capacity()) < nn) {
          edge_pairs.reserve(static_cast<std::size_t>(nn));
        }
        for (int slot = 0; slot < nn; ++slot) {
          const int neighbor = nl[slot];
          if (neighbor < 0) {
            continue;
          }
          const double dx = positions[neighbor][0] - ax;
          const double dy = positions[neighbor][1] - ay;
          const double dz = positions[neighbor][2] - az;
          const double d2 = dx * dx + dy * dy + dz * dz;
          const int type_pair = type_base + spin_types[neighbor];
          const double rc_sq = use_precomputed_cutoffs
            ? paramb.spin_cutoff_sq_pair[static_cast<std::size_t>(type_pair)]
            : spin_pair_cutoff(paramb, type_pair) * spin_pair_cutoff(paramb, type_pair);
          if (!(d2 > 1.0e-24 && d2 < rc_sq)) {
            continue;
          }
          const double distance = std::sqrt(d2);
          edges_out.emplace_back();
          auto& edge = edges_out.back();
          edge.neighbor = neighbor;
          edge.displacement[0] = dx;
          edge.displacement[1] = dy;
          edge.displacement[2] = dz;
          edge.distance = distance;
          edge_pairs.push_back(type_pair);
        }
      }
      fill_spin_edge_weights_batch(
        paramb, annmb, edge_pairs.data(), edges_out.data(), static_cast<int>(edges_out.size()));
    };

    auto scatter_atom_outputs = [&](
        const int ii,
        const int atom,
        const double* fp_atom,
        const double center_spin_gradient[3],
        const nep_adapters::cpu_spin::CenterScratch& scratch_atom) {
      if (use_private) {
        local_mforce[lammps_vector_index(atom, 0, force_rows)] += center_spin_gradient[0];
        local_mforce[lammps_vector_index(atom, 1, force_rows)] += center_spin_gradient[1];
        local_mforce[lammps_vector_index(atom, 2, force_rows)] += center_spin_gradient[2];
      } else {
        mforce[atom][0] -= center_spin_gradient[0];
        mforce[atom][1] -= center_spin_gradient[1];
        mforce[atom][2] -= center_spin_gradient[2];
      }

      double center_fx = 0.0, center_fy = 0.0, center_fz = 0.0;
      double cv0 = 0.0, cv1 = 0.0, cv2 = 0.0, cv3 = 0.0, cv4 = 0.0, cv5 = 0.0;
      for (const auto& edge : scratch_atom.edge_gradients) {
        const int neighbor = edge.neighbor;
        const double rx = edge.displacement[0];
        const double ry = edge.displacement[1];
        const double rz = edge.displacement[2];
        const double px = edge.position[0];
        const double py = edge.position[1];
        const double pz = edge.position[2];

        center_fx += px;
        center_fy += py;
        center_fz += pz;

        const double v00 = -rx * px;
        const double v11 = -ry * py;
        const double v22 = -rz * pz;
        const double v01 = -rx * py;
        const double v02 = -rx * pz;
        const double v12 = -ry * pz;
        const double v10 = -ry * px;
        const double v20 = -rz * px;
        const double v21 = -rz * py;

        cv0 += v00;
        cv1 += v11;
        cv2 += v22;
        cv3 += 0.5 * (v01 + v10);
        cv4 += 0.5 * (v02 + v20);
        cv5 += 0.5 * (v12 + v21);

        if (use_private) {
          add_lammps_force3(local_force, neighbor, force_rows, -px, -py, -pz);
          add_lammps_force3(
            local_mforce, neighbor, force_rows,
            edge.neighbor_spin[0], edge.neighbor_spin[1], edge.neighbor_spin[2]);
          if (local_virial) {
            add_lammps_virial9(
              local_virial, neighbor, force_rows,
              v00, v11, v22, v01, v02, v12, v10, v20, v21);
          }
          if (local_spin_transfer &&
              spin_type_active(paramb.spin_dof_type_active, spin_types[neighbor])) {
            add_lammps_virial9(
              local_spin_transfer, neighbor, force_rows,
              -rx * edge.neighbor_spin[0], -rx * edge.neighbor_spin[1], -rx * edge.neighbor_spin[2],
              -ry * edge.neighbor_spin[0], -ry * edge.neighbor_spin[1], -ry * edge.neighbor_spin[2],
              -rz * edge.neighbor_spin[0], -rz * edge.neighbor_spin[1], -rz * edge.neighbor_spin[2]);
          }
        } else {
          force[neighbor][0] -= px;
          force[neighbor][1] -= py;
          force[neighbor][2] -= pz;
          mforce[neighbor][0] -= edge.neighbor_spin[0];
          mforce[neighbor][1] -= edge.neighbor_spin[1];
          mforce[neighbor][2] -= edge.neighbor_spin[2];
          if (virial) {
            virial[neighbor][0] += v00;
            virial[neighbor][1] += v11;
            virial[neighbor][2] += v22;
            virial[neighbor][3] += v01;
            virial[neighbor][4] += v02;
            virial[neighbor][5] += v12;
            virial[neighbor][6] += v10;
            virial[neighbor][7] += v20;
            virial[neighbor][8] += v21;
          }
          if (spin_transfer &&
              spin_type_active(paramb.spin_dof_type_active, spin_types[neighbor])) {
            spin_transfer[neighbor][0] -= rx * edge.neighbor_spin[0];
            spin_transfer[neighbor][1] -= rx * edge.neighbor_spin[1];
            spin_transfer[neighbor][2] -= rx * edge.neighbor_spin[2];
            spin_transfer[neighbor][3] -= ry * edge.neighbor_spin[0];
            spin_transfer[neighbor][4] -= ry * edge.neighbor_spin[1];
            spin_transfer[neighbor][5] -= ry * edge.neighbor_spin[2];
            spin_transfer[neighbor][6] -= rz * edge.neighbor_spin[0];
            spin_transfer[neighbor][7] -= rz * edge.neighbor_spin[1];
            spin_transfer[neighbor][8] -= rz * edge.neighbor_spin[2];
          }
        }
      }
      if (fuse_radial) {
        const int edge_begin = radial_cache->offsets[ii];
        const int edge_end = edge_begin + radial_cache->counts[ii];
        for (int edge_index = edge_begin; edge_index < edge_end; ++edge_index) {
          const int n2 = radial_cache->neighbors[edge_index];
          const double rx = radial_cache->x12[edge_index];
          const double ry = radial_cache->y12[edge_index];
          const double rz = radial_cache->z12[edge_index];
          const double inv_d = 1.0 / radial_cache->d12[edge_index];
          const double* gnp_edge =
            radial_cache->gnp + static_cast<std::size_t>(edge_index) * n_max_radial_plus_1;
          double dot_val = 0.0;
          for (int n = 0; n < n_max_radial_plus_1; ++n) {
            dot_val += fp_atom[n] * gnp_edge[n];
          }
          const double factor = dot_val * inv_d;
          const double fx = factor * rx;
          const double fy = factor * ry;
          const double fz = factor * rz;
          center_fx += fx;
          center_fy += fy;
          center_fz += fz;
          cv0 -= rx * fx;
          cv1 -= ry * fy;
          cv2 -= rz * fz;
          cv3 -= rx * fy;
          cv4 -= rx * fz;
          cv5 -= ry * fz;
          if (use_private) {
            add_lammps_force3(local_force, n2, force_rows, -fx, -fy, -fz);
            if (local_virial) {
              add_lammps_virial9(
                local_virial, n2, force_rows,
                -rx * fx, -ry * fy, -rz * fz,
                -rx * fy, -rx * fz, -ry * fz,
                -ry * fx, -rz * fx, -rz * fy);
            }
          } else {
            force[n2][0] -= fx;
            force[n2][1] -= fy;
            force[n2][2] -= fz;
            if (virial) {
              virial[n2][0] -= rx * fx;
              virial[n2][1] -= ry * fy;
              virial[n2][2] -= rz * fz;
              virial[n2][3] -= rx * fy;
              virial[n2][4] -= rx * fz;
              virial[n2][5] -= ry * fz;
              virial[n2][6] -= ry * fx;
              virial[n2][7] -= rz * fx;
              virial[n2][8] -= rz * fy;
            }
          }
        }
      }
      if (fuse_angular) {
        const int edge_begin = angular_cache->offsets[ii];
        const int edge_end = edge_begin + angular_cache->counts[ii];
        if (edge_end > edge_begin) {
          const double* fp_ang = fp_atom + n_max_radial_plus_1;
          const double* atom_sum_fxyz =
            sum_fxyz + static_cast<std::size_t>(atom) * angular_sum_stride;
          accumulate_lammps_angular_center_edges(
            paramb, n_max_angular_plus_1, edge_begin, edge_end, fp_ang, atom_sum_fxyz,
            angular_cache,
            [&](const int n2, const double rx, const double ry, const double rz,
                const double fx, const double fy, const double fz) {
              center_fx += fx;
              center_fy += fy;
              center_fz += fz;
              cv0 -= rx * fx;
              cv1 -= ry * fy;
              cv2 -= rz * fz;
              cv3 -= rx * fy;
              cv4 -= rx * fz;
              cv5 -= ry * fz;
              if (use_private) {
                add_lammps_force3(local_force, n2, force_rows, -fx, -fy, -fz);
                if (local_virial) {
                  add_lammps_virial9(
                    local_virial, n2, force_rows,
                    -rx * fx, -ry * fy, -rz * fz,
                    -rx * fy, -rx * fz, -ry * fz,
                    -ry * fx, -rz * fx, -rz * fy);
                }
              } else {
                force[n2][0] -= fx;
                force[n2][1] -= fy;
                force[n2][2] -= fz;
                if (virial) {
                  virial[n2][0] -= rx * fx;
                  virial[n2][1] -= ry * fy;
                  virial[n2][2] -= rz * fz;
                  virial[n2][3] -= rx * fy;
                  virial[n2][4] -= rx * fz;
                  virial[n2][5] -= ry * fz;
                  virial[n2][6] -= ry * fx;
                  virial[n2][7] -= rz * fx;
                  virial[n2][8] -= rz * fy;
                }
              }
            });
        }
      }
      if (use_private) {
        add_lammps_force3(local_force, atom, force_rows, center_fx, center_fy, center_fz);
      } else {
        force[atom][0] += center_fx;
        force[atom][1] += center_fy;
        force[atom][2] += center_fz;
      }
      local_total_virial[0] += cv0;
      local_total_virial[1] += cv1;
      local_total_virial[2] += cv2;
      local_total_virial[3] += cv3;
      local_total_virial[4] += cv4;
      local_total_virial[5] += cv5;
    };

    // Static chunk partitioning per active OpenMP team thread + species bucketing
    // so every B <= 8 tile shares identical ANN weights while running 8-wide SIMD.
    const int chunk_q = inum / actual_threads;
    const int chunk_r = inum % actual_threads;
    const int ii_begin = tid * chunk_q + (tid < chunk_r ? tid : chunk_r);
    const int ii_end = ii_begin + chunk_q + (tid < chunk_r ? 1 : 0);

    const int dim = annmb.dim;
    const int struct_dim = paramb.struct_dim;
    const int spin_dim = layout.dimension;

    auto run_single_atom = [&](const int ii) {
      const int atom = ilist[ii];
      const int atom_type = spin_types[atom];
      auto& edges = edges_slots[0];
      auto& scratch = scratch_slots[0];
      build_spin_edges(ii, atom, atom_type, edges);

      std::fill_n(raw, spin_dim, 0.0);
      nep_adapters::cpu_spin::forward(
        layout, atom, primitives, path_weights, edges, scratch, raw, true);

      double* q = descriptor_aos + static_cast<std::size_t>(ii) * dim;
      for (int d = 0; d < spin_dim; ++d) {
        q[struct_dim + d] = raw[d] * paramb.q_scaler[struct_dim + d];
      }
      double energy = 0.0;
      double fp_local[MAX_DIM] = {};
      double latent[MAX_NEURON] = {};
      if (paramb.version == 5) {
        apply_ann_one_layer_nep5(
          annmb.dim, annmb.num_neurons1, annmb.w0[atom_type], annmb.b0[atom_type],
          annmb.w1[atom_type], annmb.b1, q, energy, fp_local, latent);
      } else {
        apply_ann_model(annmb, atom_type, q, energy, fp_local, latent);
      }
      energy += spin_baseline[static_cast<std::size_t>(atom_type)];
      if (has_spin_walls && spin_walls[atom_type].enabled()) {
        const double* center_spin = spins_aos3 + 3 * static_cast<std::size_t>(atom);
        double field[3];
        energy += evaluate_spin_wall(spin_walls[atom_type], center_spin, field);
        for (int d = 0; d < 3; ++d) {
          if (use_private) {
            local_mforce[lammps_vector_index(atom, d, force_rows)] -= field[d];
          } else {
            mforce[atom][d] += field[d];
          }
        }
      }
      reduced_potential += energy;
      if (potential) potential[atom] += energy;
      double* fp_atom = Fp + static_cast<std::size_t>(atom) * dim;
      for (int d = 0; d < dim; ++d) {
        fp_atom[d] = fp_local[d] * paramb.q_scaler[d];
      }
      double center_spin_gradient[3] = {};
      nep_adapters::cpu_spin::gradients(
        layout, atom, primitives, path_weights, edges,
        fp_atom + struct_dim, scratch, center_spin_gradient);
      scatter_atom_outputs(ii, atom, fp_atom, center_spin_gradient, scratch);
    };

    if (!layout.soc) {
      // NoSOC: 1-atom L1/L2-resident path (with AVX-512 DG or c-inner vectorization).
      for (int ii = ii_begin; ii < ii_end; ++ii) {
        run_single_atom(ii);
      }
    } else {
      // SOC: 8-atom vertical SIMD coupling + same-species batched ANN.
      // First process full 8-atom same-species batches, then pool all species remainders
      // into full 8-atom tiles so SOC coupling runs at 100% SIMD width even at high threads.
      std::vector<std::vector<int>> by_type(static_cast<std::size_t>(num_types));
      for (int ii = ii_begin; ii < ii_end; ++ii) {
        by_type[static_cast<std::size_t>(spin_types[ilist[ii]])].push_back(ii);
      }

      const bool use_batch8_ann = (annmb.num_neurons2 == 0 && paramb.version != 5);
      if (batch8.ann_q_soa.size() < static_cast<std::size_t>(dim) * 8) {
        batch8.ann_q_soa.resize(static_cast<std::size_t>(dim) * 8);
      }
      if (batch8.ann_fp_soa.size() < static_cast<std::size_t>(dim) * 8) {
        batch8.ann_fp_soa.resize(static_cast<std::size_t>(dim) * 8);
      }
      if (batch8.fp8.size() < static_cast<std::size_t>(spin_dim) * 8) {
        batch8.fp8.resize(static_cast<std::size_t>(spin_dim) * 8);
      }

      auto run_soc_tile = [&](const int* tile_iis, const int B, const bool uniform_type) {
        if (B == 1) {
          run_single_atom(tile_iis[0]);
          return;
        }
        int atoms[8];
        int types_b[8];
        nep_adapters::cpu_spin::CenterScratch* scratches[8];
        for (int b = 0; b < B; ++b) {
          atoms[b] = ilist[tile_iis[b]];
          types_b[b] = spin_types[atoms[b]];
          scratches[b] = &scratch_slots[b];
          build_spin_edges(tile_iis[b], atoms[b], types_b[b], edges_slots[b]);
          nep_adapters::cpu_spin::forward_prepare_nt(
            layout, atoms[b], primitives, edges_slots[b], scratch_slots[b], true);
        }

        nep_adapters::cpu_spin::forward_batch8(
          layout, B, atoms, primitives, path_weights, scratches, batch8);

        double energies[8] = {};
        if (uniform_type && use_batch8_ann) {
          const int atom_type = types_b[0];
          double* NEP_RESTRICT q_soa = batch8.ann_q_soa.data();
          const double* q_struct_ptrs[8];
          for (int b = 0; b < B; ++b) {
            q_struct_ptrs[b] = descriptor_aos + static_cast<std::size_t>(tile_iis[b]) * dim;
          }
          nep_adapters::cpu_spin::transpose_pack8(q_struct_ptrs, B, struct_dim, q_soa);
          for (int d = 0; d < spin_dim; ++d) {
            const double sc = paramb.q_scaler[struct_dim + d];
            const double* NEP_RESTRICT src = batch8.q8.data() + static_cast<std::size_t>(d) * 8;
            double* NEP_RESTRICT dst = q_soa + static_cast<std::size_t>(struct_dim + d) * 8;
            for (int b = 0; b < B; ++b) dst[b] = src[b] * sc;
            for (int b = B; b < 8; ++b) dst[b] = 0.0;
          }
          apply_ann_one_layer_batch8(
            B, dim, annmb.num_neurons1,
            annmb.w0[atom_type], annmb.b0[atom_type],
            annmb.w1[atom_type], annmb.b1,
            q_soa, energies, batch8.ann_fp_soa.data());

          double* NEP_RESTRICT fp_soa = batch8.ann_fp_soa.data();
          for (int d = 0; d < dim; ++d) {
            const double sc = paramb.q_scaler[d];
            double* NEP_RESTRICT row = fp_soa + static_cast<std::size_t>(d) * 8;
            for (int b = 0; b < B; ++b) row[b] *= sc;
            for (int b = B; b < 8; ++b) row[b] = 0.0;
          }
          double* fp_struct_dst[8];
          for (int b = 0; b < B; ++b) {
            fp_struct_dst[b] = Fp + static_cast<std::size_t>(atoms[b]) * dim;
          }
          nep_adapters::cpu_spin::transpose_unpack8(fp_soa, B, struct_dim, fp_struct_dst);
          std::copy_n(
            fp_soa + static_cast<std::size_t>(struct_dim) * 8,
            static_cast<std::size_t>(spin_dim) * 8,
            batch8.fp8.data());
        } else {
          for (int b = 0; b < B; ++b) {
            double* q = descriptor_aos + static_cast<std::size_t>(tile_iis[b]) * dim;
            for (int d = 0; d < spin_dim; ++d) {
              q[struct_dim + d] =
                batch8.q8[static_cast<std::size_t>(d) * 8 + b] * paramb.q_scaler[struct_dim + d];
            }
            double fp_local[MAX_DIM] = {};
            double latent[MAX_NEURON] = {};
            if (paramb.version == 5) {
              apply_ann_one_layer_nep5(
                annmb.dim, annmb.num_neurons1, annmb.w0[types_b[b]], annmb.b0[types_b[b]],
                annmb.w1[types_b[b]], annmb.b1, q, energies[b], fp_local, latent);
            } else {
              apply_ann_model(annmb, types_b[b], q, energies[b], fp_local, latent);
            }
            double* fp_atom = Fp + static_cast<std::size_t>(atoms[b]) * dim;
            for (int d = 0; d < dim; ++d) {
              fp_atom[d] = fp_local[d] * paramb.q_scaler[d];
            }
          }
          const double* fp_spin_ptrs[8];
          for (int b = 0; b < B; ++b) {
            fp_spin_ptrs[b] = Fp + static_cast<std::size_t>(atoms[b]) * dim + struct_dim;
          }
          nep_adapters::cpu_spin::transpose_pack8(fp_spin_ptrs, B, spin_dim, batch8.fp8.data());
        }

        for (int b = 0; b < B; ++b) {
          const int atom = atoms[b];
          const int atom_type = types_b[b];
          double energy = energies[b] + spin_baseline[static_cast<std::size_t>(atom_type)];
          if (has_spin_walls && spin_walls[atom_type].enabled()) {
            const double* center_spin = spins_aos3 + 3 * static_cast<std::size_t>(atom);
            double field[3];
            energy += evaluate_spin_wall(spin_walls[atom_type], center_spin, field);
            for (int d = 0; d < 3; ++d) {
              if (use_private) {
                local_mforce[lammps_vector_index(atom, d, force_rows)] -= field[d];
              } else {
                mforce[atom][d] += field[d];
              }
            }
          }
          reduced_potential += energy;
          if (potential) potential[atom] += energy;
        }

        double center_spin_grads[8][3];
        nep_adapters::cpu_spin::gradients_batch8(
          layout, B, atoms, primitives, path_weights, batch8, scratches, center_spin_grads);

        for (int b = 0; b < B; ++b) {
          nep_adapters::cpu_spin::gradients_edges_from_nt(
            layout, primitives, edges_slots[b], scratch_slots[b]);
          const double* fp_atom = Fp + static_cast<std::size_t>(atoms[b]) * dim;
          scatter_atom_outputs(
            tile_iis[b], atoms[b], fp_atom, center_spin_grads[b], scratch_slots[b]);
        }
      };

      std::vector<int> pooled_rem;
      for (int atom_type = 0; atom_type < num_types; ++atom_type) {
        const auto& bucket = by_type[static_cast<std::size_t>(atom_type)];
        const int bucket_size = static_cast<int>(bucket.size());
        int pos_idx = 0;
        for (; pos_idx + 8 <= bucket_size; pos_idx += 8) {
          run_soc_tile(bucket.data() + pos_idx, 8, true);
        }
        for (; pos_idx < bucket_size; ++pos_idx) {
          pooled_rem.push_back(bucket[static_cast<std::size_t>(pos_idx)]);
        }
      }
      const int rem_size = static_cast<int>(pooled_rem.size());
      for (int pos_idx = 0; pos_idx < rem_size; pos_idx += 8) {
        const int B = std::min(8, rem_size - pos_idx);
        bool uniform = true;
        const int t0 = spin_types[ilist[pooled_rem[static_cast<std::size_t>(pos_idx)]]];
        for (int b = 1; b < B; ++b) {
          if (spin_types[ilist[pooled_rem[static_cast<std::size_t>(pos_idx + b)]]] != t0) {
            uniform = false;
            break;
          }
        }
        run_soc_tile(pooled_rem.data() + pos_idx, B, uniform);
      }
    }
#if defined(_OPENMP)
    if (use_parallel) {
#pragma omp barrier
    }
#endif

    // Fused parallel reduction inside the same OpenMP region when ZBL is not enabled.
    if (use_private && fuse_scratch_lifecycle) {
      const std::vector<int>& touched_rows = *lammps_scratch->touched_rows;
      const int rows_to_reduce =
        lammps_scratch->dense_rows ? force_rows : static_cast<int>(touched_rows.size());
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
      for (int i = 0; i < rows_to_reduce; ++i) {
        const int n = lammps_scratch->dense_rows ? i : touched_rows[i];
        double fx = 0.0, fy = 0.0, fz = 0.0;
        double mx = 0.0, my = 0.0, mz = 0.0;
        for (int t = 0; t < actual_threads; ++t) {
          const std::size_t base = static_cast<std::size_t>(t) * 3 * force_rows;
          fx += lammps_scratch->force_private[base + lammps_vector_index(n, 0, force_rows)];
          fy += lammps_scratch->force_private[base + lammps_vector_index(n, 1, force_rows)];
          fz += lammps_scratch->force_private[base + lammps_vector_index(n, 2, force_rows)];
          mx += lammps_scratch->mforce_private[base + lammps_vector_index(n, 0, force_rows)];
          my += lammps_scratch->mforce_private[base + lammps_vector_index(n, 1, force_rows)];
          mz += lammps_scratch->mforce_private[base + lammps_vector_index(n, 2, force_rows)];
        }
        force[n][0] += fx;
        force[n][1] += fy;
        force[n][2] += fz;
        mforce[n][0] -= mx;
        mforce[n][1] -= my;
        mforce[n][2] -= mz;
        if (virial && lammps_scratch->virial_private) {
          for (int d = 0; d < 9; ++d) {
            double sum = 0.0;
            for (int t = 0; t < actual_threads; ++t) {
              const std::size_t base = static_cast<std::size_t>(t) * 9 * force_rows;
              sum += lammps_scratch->virial_private[base + lammps_virial_index(n, d, force_rows)];
            }
            virial[n][d] += sum;
          }
        }
        if (spin_transfer && lammps_scratch->spin_transfer_private) {
          for (int d = 0; d < 9; ++d) {
            double sum = 0.0;
            for (int t = 0; t < actual_threads; ++t) {
              const std::size_t base = static_cast<std::size_t>(t) * 9 * force_rows;
              sum +=
                lammps_scratch->spin_transfer_private[base + lammps_virial_index(n, d, force_rows)];
            }
            spin_transfer[n][d] += sum;
          }
        }
      }
#if defined(_OPENMP)
#pragma omp single nowait
#endif
      {
        for (int d = 0; d < 6; ++d) {
          double sum = 0.0;
          for (int t = 0; t < actual_threads; ++t) {
            sum += lammps_scratch->total_virial_private[
              static_cast<std::size_t>(t) * kLammpsTotalVirialStride + d];
          }
          total_virial[d] += sum;
        }
      }
    }
  }
  total_potential += reduced_potential;
  return true;
}

} // namespace

NEP::NEP() {}

NEP::NEP(const std::string& potential_filename) { init_from_file(potential_filename, true); }

void NEP::init_from_file(const std::string& potential_filename, const bool is_rank_0)
{
  nep_adapters::detail::ModelInput model_input(potential_filename, &spin_walls);
  std::istream& input = model_input.stream();
  energy_reference = model_input.energy_reference();
  paramb.spin_type_semantics = model_input.spin_type_semantics();

  std::vector<std::string> tokens = get_tokens(input);
  if (tokens.size() < 3) {
    throw std::invalid_argument("the first line of a NEP model must contain at least 3 fields");
  }
  if (tokens[0].rfind("nep3", 0) == 0) {
    throw std::invalid_argument(
      "NEP3 is no longer supported; export the model as NEP4 or newer");
  } else if (tokens[0] == "nep4") {
    paramb.model_type = 0;
    paramb.version = 4;
    zbl.enabled = false;
  } else if (tokens[0] == "nep4_spin_density" || tokens[0] == "nep4_spin_density_zbl") {
    paramb.model_type = 0;
    paramb.version = 4;
    paramb.spin_mode = 1;
    zbl.enabled = tokens[0] == "nep4_spin_density_zbl";
  } else if (tokens[0] == "nep4_zbl") {
    paramb.model_type = 0;
    paramb.version = 4;
    zbl.enabled = true;
  } else if (tokens[0] == "nep4_dipole") {
    paramb.model_type = 1;
    paramb.version = 4;
    zbl.enabled = false;
  } else if (tokens[0] == "nep4_polarizability") {
    paramb.model_type = 2;
    paramb.version = 4;
    zbl.enabled = false;
  } else if (tokens[0] == "nep5") {
    paramb.model_type = 0;
    paramb.version = 5;
    zbl.enabled = false;
  } else if (tokens[0] == "nep5_zbl") {
    paramb.model_type = 0;
    paramb.version = 5;
    zbl.enabled = true;
  } else if (tokens[0] == "nep4_charge1") {
    paramb.model_type = 0;
    paramb.version = 4;
    zbl.enabled = false;
    paramb.charge_mode = 1;
  } else if (tokens[0] == "nep4_zbl_charge1") {
    paramb.model_type = 0;
    paramb.version = 4;
    zbl.enabled = true;
    paramb.charge_mode = 1;
  } else if (tokens[0] == "nep4_charge2") {
    paramb.model_type = 0;
    paramb.version = 4;
    zbl.enabled = false;
    paramb.charge_mode = 2;
  } else if (tokens[0] == "nep4_zbl_charge2") {
    paramb.model_type = 0;
    paramb.version = 4;
    zbl.enabled = true;
    paramb.charge_mode = 2;
  } else if (tokens[0] == "nep4_charge3") {
    paramb.model_type = 0;
    paramb.version = 4;
    zbl.enabled = false;
    paramb.charge_mode = 3;
  } else if (tokens[0] == "nep4_zbl_charge3") {
    paramb.model_type = 0;
    paramb.version = 4;
    zbl.enabled = true;
    paramb.charge_mode = 3;
  } else {
    throw std::invalid_argument(tokens[0] + " is an unsupported NEP model");
  }

  paramb.num_types = get_int_from_token(tokens[1], __FILE__, __LINE__);
  if (paramb.num_types == 0 ||
      paramb.num_types > std::size(paramb.atomic_numbers)) {
    throw std::invalid_argument(
      "the number of atom types must be between 1 and " +
      std::to_string(std::size(paramb.atomic_numbers)));
  }
  if (tokens.size() != 2 + paramb.num_types) {
    throw std::invalid_argument(
      "the first line of a NEP model has the wrong number of atom symbols");
  }

  element_list.resize(paramb.num_types);
  for (std::size_t n = 0; n < paramb.num_types; ++n) {
    int atomic_number = 0;
    bool found_element = false;
    element_list[n] = tokens[2 + n];
    for (int m = 0; m < NUM_ELEMENTS; ++m) {
      if (tokens[2 + n] == ELEMENTS[m]) {
        atomic_number = m;
        found_element = true;
        break;
      }
    }
    if (!found_element) {
      throw std::invalid_argument(
        "unknown element symbol in NEP model header: " + tokens[2 + n]);
    }
    paramb.atomic_numbers[n] = atomic_number;
    dftd3.atomic_number[n] = atomic_number;
  }

  tokens = get_tokens(input);
  if (tokens.empty()) {
    throw std::invalid_argument("unexpected end of NEP model after header");
  }
  spin_baseline.clear();
  spin_baseline.assign(paramb.num_types, 0.0);
  if (paramb.spin_mode) {
    if (tokens.size() != 3 || tokens[0] != "spin_mode" || tokens[1] != "1")
      throw std::runtime_error("expected density spin metadata");
    const int count = get_int_from_token(tokens[2], __FILE__, __LINE__);
    paramb.spin_dof_type_active.assign(paramb.num_types, 1);
    for (int line = 0; line < count; ++line) {
      const auto values = get_tokens(input);
      if (values.size() < 2) throw std::runtime_error("truncated spin metadata");
      const auto& key = values[0];
      auto integer = [&] { return get_int_from_token(values[1], __FILE__, __LINE__); };
      if (key == "spin_baseline") {
        for (std::size_t t = 0; t < paramb.num_types; ++t)
          spin_baseline[t] = get_double_from_token(values[t+1], __FILE__, __LINE__);
      } else if (key == "spin_basis_size") paramb.spin_basis_size = integer();
      else if (key == "spin_compress") paramb.spin_compress = integer();
      else if (key == "spin_l_max") paramb.spin_l_max = integer();
      else if (key == "spin_order") paramb.spin_order = integer();
      else if (key == "spin_soc") paramb.spin_soc = integer();
      else if (key == "spin_scaler") {} // Validated by ModelInput.
      else if (key == "spin_cutoff") {
        paramb.spin_cutoff_by_type.resize(paramb.num_types);
        for (std::size_t t = 0; t < paramb.num_types; ++t)
          paramb.spin_cutoff_by_type[t] = get_double_from_token(values[values.size() == 2 ? 1 : t+1], __FILE__, __LINE__);
        paramb.spin_cutoff_radial = *std::max_element(paramb.spin_cutoff_by_type.begin(), paramb.spin_cutoff_by_type.end());
      } else if (key == "spin_type") {
        paramb.spin_dof_type_active.assign(paramb.num_types, 0);
        for (std::size_t t = 1; t < values.size(); ++t) {
          auto found = std::find(element_list.begin(), element_list.end(), values[t]);
          paramb.spin_dof_type_active[found - element_list.begin()] = 1;
        }
      } else throw std::runtime_error("unexpected spin metadata: " + key);
    }
    tokens = get_tokens(input);
  }

  // zbl
  if (zbl.enabled) {
    if (tokens.size() != 3 && tokens.size() != 4) {
      throw std::invalid_argument("expected: zbl rc_inner rc_outer [zbl_factor]");
    }
    zbl.rc_inner = get_double_from_token(tokens[1], __FILE__, __LINE__);
    zbl.rc_outer = get_double_from_token(tokens[2], __FILE__, __LINE__);
    if (zbl.rc_inner == 0 && zbl.rc_outer == 0) {
      if (tokens.size() != 3) {
        throw std::invalid_argument(
          "flexible ZBL does not accept a typewise cutoff factor");
      }
      zbl.flexibled = true;
    } else {
      if (zbl.rc_inner < 0.0 || zbl.rc_outer <= zbl.rc_inner) {
        throw std::invalid_argument(
          "ZBL requires 0 <= inner cutoff < outer cutoff");
      }
      if (tokens.size() == 4) {
        paramb.typewise_cutoff_zbl_factor = get_double_from_token(tokens[3], __FILE__, __LINE__);
        if (paramb.typewise_cutoff_zbl_factor <= 0.0) {
          throw std::invalid_argument(
            "typewise ZBL cutoff factor must be positive");
        }
        paramb.use_typewise_cutoff_zbl = true;
      }
    }
    tokens = get_tokens(input);
  }

  // cutoff
  if (tokens.size() != 5 && tokens.size() != paramb.num_types * 2 + 3) {
    throw std::invalid_argument("cutoff has the wrong number of parameters");
  }
  if (tokens.size() == 5) {
    paramb.rc_radial[0] = get_double_from_token(tokens[1], __FILE__, __LINE__);
    paramb.rc_angular[0] = get_double_from_token(tokens[2], __FILE__, __LINE__);
    for (std::size_t n = 0; n < paramb.num_types; ++n) {
      paramb.rc_radial[n] = paramb.rc_radial[0];
      paramb.rc_angular[n] = paramb.rc_angular[0];
    }
  } else {
    if (paramb.spin_mode) {
      throw std::invalid_argument(
        "Spin Lite does not support type-dependent structural cutoffs");
    }
    for (std::size_t n = 0; n < paramb.num_types; ++n) {
      paramb.rc_radial[n] = get_double_from_token(tokens[1 + n * 2], __FILE__, __LINE__);
      paramb.rc_angular[n] = get_double_from_token(tokens[2 + n * 2], __FILE__, __LINE__);
    }
  }
  for (std::size_t n = 0; n < paramb.num_types; ++n) {
    if (paramb.rc_radial[n] <= 0.0 || paramb.rc_radial[n] > 100.0 ||
        paramb.rc_angular[n] <= 0.0 || paramb.rc_angular[n] > 100.0) {
      throw std::invalid_argument("cutoffs must be within (0, 100]");
    }
    if (paramb.rc_radial[n] > paramb.rc_radial_max) {
      paramb.rc_radial_max = paramb.rc_radial[n];
    }
    if (paramb.rc_angular[n] > paramb.rc_angular_max) {
      paramb.rc_angular_max = paramb.rc_angular[n];
    }
  }
  int MN_radial = get_int_from_token(tokens[tokens.size() - 2], __FILE__, __LINE__);
  int MN_angular = get_int_from_token(tokens[tokens.size() - 1], __FILE__, __LINE__);
  if (MN_radial <= 0 || MN_angular <= 0) {
    throw std::invalid_argument("neighbor capacities must be positive");
  }
  batch_neighbor_capacity = std::max(MN_radial, MN_angular);

  // n_max 10 8
  tokens = get_tokens(input);
  if (tokens.size() != 3) {
    throw std::invalid_argument("expected: n_max n_max_radial n_max_angular");
  }
  paramb.n_max_radial = get_int_from_token(tokens[1], __FILE__, __LINE__);
  paramb.n_max_angular = get_int_from_token(tokens[2], __FILE__, __LINE__);
  if (paramb.n_max_radial < 0 || paramb.n_max_radial > 12 ||
      paramb.n_max_angular < 0 || paramb.n_max_angular > 8) {
    throw std::invalid_argument(
      "n_max must be within radial=0..12 and angular=0..8");
  }

  // basis_size 10 8
  tokens = get_tokens(input);
  if (tokens.size() != 3) {
    throw std::invalid_argument(
      "expected: basis_size basis_size_radial basis_size_angular");
  }
  paramb.basis_size_radial = get_int_from_token(tokens[1], __FILE__, __LINE__);
  paramb.basis_size_angular = get_int_from_token(tokens[2], __FILE__, __LINE__);
  if (paramb.basis_size_radial < 0 || paramb.basis_size_radial > 16 ||
      paramb.basis_size_angular < 0 || paramb.basis_size_angular > 12) {
    throw std::invalid_argument(
      "basis_size must be within radial=0..16 and angular=0..12");
  }

  // l_max
  tokens = get_tokens(input);
  if (tokens.size() < 4) {
    throw std::invalid_argument("l_max line has too few parameters");
  }

  paramb.L_max = get_int_from_token(tokens[1], __FILE__, __LINE__);
  if (paramb.L_max < 0 || paramb.L_max > 8) {
    throw std::invalid_argument("l_max 3body must be within 0..8");
  }
  paramb.num_L = paramb.L_max;

  paramb.has_q_222 =
      get_int_from_token(tokens[2], __FILE__, __LINE__) != 0;
  paramb.has_q_1111 =
      get_int_from_token(tokens[3], __FILE__, __LINE__) != 0;
  if (tokens.size() >= 5)
    paramb.has_q_112 =
        get_int_from_token(tokens[4], __FILE__, __LINE__) != 0;
  if (tokens.size() >= 6)
    paramb.has_q_123 =
        get_int_from_token(tokens[5], __FILE__, __LINE__) != 0;
  if (tokens.size() >= 7)
    paramb.has_q_233 =
        get_int_from_token(tokens[6], __FILE__, __LINE__) != 0;
  if (tokens.size() >= 8)
    paramb.has_q_134 =
        get_int_from_token(tokens[7], __FILE__, __LINE__) != 0;
  paramb.num_L += paramb.has_q_222 + paramb.has_q_1111 + paramb.has_q_112
                + paramb.has_q_123 + paramb.has_q_233 + paramb.has_q_134;

  paramb.dim_angular = (paramb.n_max_angular + 1) * paramb.num_L;

  // ANN
  tokens = get_tokens(input);
  if (tokens.size() != 3) {
    throw std::invalid_argument("expected: ANN num_neurons 0");
  }
  annmb.num_neurons1 = get_int_from_token(tokens[1], __FILE__, __LINE__);
  annmb.num_neurons2 = get_int_from_token(tokens[2], __FILE__, __LINE__);
  if (annmb.num_neurons1 <= 0 || annmb.num_neurons1 > MAX_NEURON ||
      annmb.num_neurons2 < 0 || annmb.num_neurons2 > MAX_NEURON) {
    throw std::invalid_argument(
      "ANN hidden layer sizes must be within first=1..120, second=0..120");
  }
  if (annmb.num_neurons2 > 0 &&
      (paramb.version != 4 || paramb.model_type != 0 ||
       paramb.charge_mode != 0 || paramb.spin_mode != 0)) {
    throw std::invalid_argument(
      "two-hidden-layer ANN is supported only for ordinary NEP4 models");
  }
  paramb.struct_dim = (paramb.n_max_radial + 1) + paramb.dim_angular;
  paramb.spin_dim = paramb.spin_mode ? nep_adapters::spin_density::Layout(
    paramb.spin_compress, paramb.spin_l_max, paramb.spin_order, paramb.spin_soc).dimension : 0;
  paramb.spin_parameter_count = paramb.spin_mode ? nep_adapters::spin_density::Layout(
    paramb.spin_compress, paramb.spin_l_max, paramb.spin_order, paramb.spin_soc).parameter_count(paramb.n_max_angular + 1) : 0;
  annmb.dim = paramb.struct_dim + paramb.spin_dim;

  // calculated parameters:
  paramb.num_types_sq = paramb.num_types * paramb.num_types;
  if (annmb.num_neurons2 > 0) {
    annmb.num_para_ann =
      ((annmb.dim + 1) * annmb.num_neurons1 +
       (annmb.num_neurons1 + 2) * annmb.num_neurons2) *
        paramb.num_types +
      1;
  } else if (paramb.version == 3) {
    annmb.num_para_ann = (annmb.dim + 2) * annmb.num_neurons1 + 1;
  } else if (paramb.version == 4) {
    annmb.num_para_ann = (annmb.dim + 2) * annmb.num_neurons1 * paramb.num_types + 1;
  } else {
    annmb.num_para_ann = ((annmb.dim + 2) * annmb.num_neurons1 + 1) * paramb.num_types + 1;
  }
  if (paramb.model_type == 2) {
    annmb.num_para_ann *= 2;
  }
  if (paramb.charge_mode > 0) {
    annmb.num_para_ann += annmb.num_neurons1 * paramb.num_types + 1;
  }
  int num_para_descriptor =
    paramb.num_types_sq * ((paramb.n_max_radial + 1) * (paramb.basis_size_radial + 1) +
                           (paramb.n_max_angular + 1) * (paramb.basis_size_angular + 1));
  annmb.num_para = annmb.num_para_ann + num_para_descriptor + paramb.spin_parameter_count;

  paramb.num_c_radial =
    paramb.num_types_sq * (paramb.n_max_radial + 1) * (paramb.basis_size_radial + 1);

  // NN and descriptor parameters
  parameters.resize(annmb.num_para);
  for (int n = 0; n < annmb.num_para; ++n) {
    tokens = get_tokens(input);
    parameters[n] = get_double_from_token(tokens[0], __FILE__, __LINE__);
  }
  update_potential(parameters.data(), annmb);
  cache_descriptor_coefficients(paramb, annmb);
  if (paramb.spin_mode > 0) {
    spin_layout = std::make_shared<nep_adapters::spin_density::Layout>(
      paramb.spin_compress, paramb.spin_l_max, paramb.spin_order, paramb.spin_soc);
  }
  for (int d = 0; d < annmb.dim; ++d) {
    tokens = get_tokens(input);
    paramb.q_scaler[d] = get_double_from_token(tokens[0], __FILE__, __LINE__);
  }
  // flexible zbl potential parameters if (zbl.flexibled)
  if (zbl.flexibled) {
    int num_type_zbl = (paramb.num_types * (paramb.num_types + 1)) / 2;
    if (10 * num_type_zbl > static_cast<int>(std::size(zbl.para))) {
      throw std::invalid_argument(
        "flexible ZBL parameter block exceeds the supported type count");
    }
    for (int d = 0; d < 10 * num_type_zbl; ++d) {
      tokens = get_tokens(input);
      if (tokens.size() != 1) {
        throw std::invalid_argument(
          "flexible ZBL parameter lines must contain exactly one value");
      }
      zbl.para[d] = get_double_from_token(tokens[0], __FILE__, __LINE__);
    }
    for (int pair = 0; pair < num_type_zbl; ++pair) {
      if (zbl.para[10 * pair] < 0.0 ||
          zbl.para[10 * pair + 1] <= zbl.para[10 * pair]) {
        throw std::invalid_argument(
          "invalid flexible ZBL cutoff range");
      }
    }
    zbl.num_types = paramb.num_types;
  }
  cache_type_pair_constants(paramb, zbl);
  paramb.rc_neighbor_max = std::max(
    paramb.rc_radial_max,
    paramb.spin_mode ? paramb.spin_cutoff_radial : 0.0);
  if (zbl.enabled && !paramb.zbl_rc_outer_pair.empty()) {
    paramb.rc_neighbor_max = std::max(
      paramb.rc_neighbor_max,
      *std::max_element(
        paramb.zbl_rc_outer_pair.begin(),
        paramb.zbl_rc_outer_pair.end()));
  }

  // charge related parameters and data
  if (paramb.charge_mode > 0) {
    charge_para.alpha = PI / paramb.rc_radial_max; // a good value
    ewald.initialize(charge_para.alpha);
    charge_para.two_alpha_over_sqrt_pi = 2.0 * charge_para.alpha / sqrt(PI);
    charge_para.A = erfc(PI) / (paramb.rc_radial_max * paramb.rc_radial_max);
    charge_para.A += charge_para.two_alpha_over_sqrt_pi * exp(-PI * PI) / paramb.rc_radial_max;
    charge_para.B = - erfc(PI) / paramb.rc_radial_max - charge_para.A * paramb.rc_radial_max;
  }

  // only report for rank_0
  if (is_rank_0) {

    if (paramb.charge_mode > 0) {
      if (paramb.num_types == 1) {
        std::cout << "Use the NEP4-Charge" << paramb.charge_mode << " potential with " << paramb.num_types
                  << " atom type.\n";
      } else {
        std::cout << "Use the NEP4-Charge" << paramb.charge_mode << " potential with " << paramb.num_types
                  << " atom types.\n";
      }
    } else {
      if (paramb.num_types == 1) {
        std::cout << "Use the NEP" << paramb.version << " potential with " << paramb.num_types
                  << " atom type.\n";
      } else {
        std::cout << "Use the NEP" << paramb.version << " potential with " << paramb.num_types
                  << " atom types.\n";
      }
    }

    for (std::size_t n = 0; n < paramb.num_types; ++n) {
      std::cout << "    type " << n << " (" << element_list[n]
                << " with Z = " << paramb.atomic_numbers[n] + 1 << ")"
                << " has cutoffs " << "(" << paramb.rc_radial[n] << " A, "
                << paramb.rc_angular[n] << " A).\n";
    }

    if (zbl.enabled) {
      if (zbl.flexibled) {
        std::cout << "    has flexible ZBL.\n";
      } else {
        std::cout << "    has universal ZBL with inner cutoff " << zbl.rc_inner
                  << " A and outer cutoff " << zbl.rc_outer << " A.\n";
        if (paramb.use_typewise_cutoff_zbl) {
          std::cout << "    ZBL typewise cutoff is enabled with factor "
                    << paramb.typewise_cutoff_zbl_factor << ".\n";
        }
      }
    }

    std::cout << "    n_max_radial = " << paramb.n_max_radial << ".\n";
    std::cout << "    n_max_angular = " << paramb.n_max_angular << ".\n";
    std::cout << "    basis_size_radial = " << paramb.basis_size_radial << ".\n";
    std::cout << "    basis_size_angular = " << paramb.basis_size_angular << ".\n";
    std::cout << "    l_max_3body = " << paramb.L_max << ".\n";
    std::cout << "    has_q_222 = " << paramb.has_q_222 << ".\n";
    std::cout << "    has_q_1111 = " << paramb.has_q_1111 << ".\n";
    std::cout << "    has_q_112 = " << paramb.has_q_112 << ".\n";
    std::cout << "    has_q_123 = " << paramb.has_q_123 << ".\n";
    std::cout << "    has_q_233 = " << paramb.has_q_233 << ".\n";
    std::cout << "    ANN = " << annmb.dim << "-" << annmb.num_neurons1 << "-1.\n";
    std::cout << "    number of neural network parameters = " << annmb.num_para_ann << ".\n";
    std::cout << "    number of descriptor parameters = " << num_para_descriptor << ".\n";
    std::cout << "    total number of parameters = " << annmb.num_para << ".\n";
  }
}

void NEP::update_type_map(const int ntype, int* type_map, char** elements)
{
  std::size_t n = 0;
  for (int itype = 0; itype < ntype + 1; ++itype) {
    // check if set NULL in lammps input file
    if (type_map[itype] == -1) {
      continue;
    }

    // find the same element name in potential file
    std::string element_name = elements[type_map[itype]];
    for (n = 0; n < paramb.num_types; ++n) {
      if (element_name == element_list[n]) {
        type_map[itype] = n;
        break;
      }
    }

    // check if no corresponding element
    if (n == paramb.num_types) {
      std::cout << "There is no element " << element_name << " in the potential file." << std::endl;
      exit(1);
    }
  }
}

void NEP::update_potential(double* parameters, ANN& ann)
{
  double* pointer = parameters;
  for (std::size_t t = 0; t < paramb.num_types; ++t) {
    if (t > 0 && paramb.version == 3) { // Use the same set of NN parameters for NEP3
      pointer -= (ann.dim + 2) * ann.num_neurons1;
    }
    ann.w0[t] = pointer;
    pointer += ann.num_neurons1 * ann.dim;
    ann.b0[t] = pointer;
    pointer += ann.num_neurons1;
    ann.w1[t] = pointer;
    if (ann.num_neurons2 > 0) {
      pointer += ann.num_neurons1 * ann.num_neurons2;
      ann.b1_hidden[t] = pointer;
      pointer += ann.num_neurons2;
      ann.w2[t] = pointer;
      pointer += ann.num_neurons2;
    } else if (paramb.charge_mode > 0) {
      pointer += ann.num_neurons1 * 2;
    } else {
      pointer += ann.num_neurons1;
    }
    
    if (paramb.version == 5) {
      pointer += 1; // one extra bias for NEP5 stored in ann.w1[t]
    }
  }

  if (paramb.charge_mode > 0) {
    ann.sqrt_epsilon_inf = pointer;
    pointer += 1;
  }

  ann.b1 = pointer;
  pointer += 1;

  if (paramb.model_type == 2) {
    for (std::size_t t = 0; t < paramb.num_types; ++t) {
      if (t > 0 && paramb.version == 3) { // Use the same set of NN parameters for NEP3
        pointer -= (ann.dim + 2) * ann.num_neurons1;
      }
      ann.w0_pol[t] = pointer;
      pointer += ann.num_neurons1 * ann.dim;
      ann.b0_pol[t] = pointer;
      pointer += ann.num_neurons1;
      ann.w1_pol[t] = pointer;
      pointer += ann.num_neurons1;
    }
    ann.b1_pol = pointer;
    pointer += 1;
  }

  ann.c = pointer;
  const std::size_t ordinary_descriptor_count =
    paramb.num_types_sq * ((paramb.n_max_radial + 1) * (paramb.basis_size_radial + 1) +
                           (paramb.n_max_angular + 1) * (paramb.basis_size_angular + 1));
  pointer += ordinary_descriptor_count;
  ann.c_spin = paramb.spin_mode ? pointer : nullptr;
}

#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
void NEP::construct_table(const std::vector<char>& active_pairs)
{
  std::size_t active_count = 0;
  for (char active : active_pairs) {
    active_count += active ? 1 : 0;
  }

  bool unchanged =
    paramb.table_pair_to_slot.size() == paramb.num_types_sq &&
    paramb.table_pair_count == active_count;
  if (unchanged) {
    for (std::size_t t12 = 0; t12 < paramb.num_types_sq; ++t12) {
      if ((paramb.table_pair_to_slot[t12] >= 0) != (active_pairs[t12] != 0)) {
        unchanged = false;
        break;
      }
    }
  }
  if (unchanged) {
    return;
  }

  std::vector<int> slot_to_pair;
  slot_to_pair.reserve(active_count);
  paramb.table_pair_to_slot.assign(paramb.num_types_sq, -1);
  for (std::size_t t12 = 0; t12 < paramb.num_types_sq; ++t12) {
    if (!active_pairs[t12]) {
      continue;
    }
    paramb.table_pair_to_slot[t12] = static_cast<int>(slot_to_pair.size());
    slot_to_pair.push_back(static_cast<int>(t12));
  }

  paramb.table_pair_count = slot_to_pair.size();
  gn_radial.resize(
    static_cast<std::size_t>(table_length) * paramb.table_pair_count *
    static_cast<std::size_t>(2 * (paramb.n_max_radial + 1)));
  gnp_radial.clear();
  gn_angular.resize(
    static_cast<std::size_t>(table_length) * paramb.table_pair_count *
    static_cast<std::size_t>(2 * (paramb.n_max_angular + 1)));
  gnp_angular.clear();
  if (paramb.table_pair_count == 0) {
    return;
  }
  construct_table_radial_or_angular(
    slot_to_pair.data(), paramb.table_pair_count, paramb.n_max_radial, paramb.basis_size_radial,
    paramb.rc_radial_pair.data(), paramb.rcinv_radial_pair.data(), annmb.c_radial_pair.data(),
    gn_radial.data());
  construct_table_radial_or_angular(
    slot_to_pair.data(), paramb.table_pair_count, paramb.n_max_angular, paramb.basis_size_angular,
    paramb.rc_angular_pair.data(), paramb.rcinv_angular_pair.data(), annmb.c_angular_pair.data(),
    gn_angular.data());
}

void NEP::prepare_table_small_box(
  const int N,
  const int* g_NN_radial,
  const int* g_NL_radial,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* g_type)
{
  std::vector<char> active_pairs(paramb.num_types_sq, 0);
  for (int n1 = 0; n1 < N; ++n1) {
    const int t1 = g_type[n1];
    for (int i1 = 0; i1 < g_NN_radial[n1]; ++i1) {
      const int n2 = g_NL_radial[i1 * N + n1];
      active_pairs[static_cast<std::size_t>(t1) * paramb.num_types + g_type[n2]] = 1;
    }
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      const int n2 = g_NL_angular[i1 * N + n1];
      active_pairs[static_cast<std::size_t>(t1) * paramb.num_types + g_type[n2]] = 1;
    }
  }
  construct_table(active_pairs);
}

void NEP::prepare_table_for_lammps(
  const int N,
  const int* g_ilist,
  const int* g_NN,
  int** g_NL,
  const int* g_type,
  const int* type_map,
  const bool force_scan)
{
  if (!force_scan && paramb.table_pair_to_slot.size() == paramb.num_types_sq &&
      paramb.table_pair_count > 0) {
    return;
  }

  if (paramb.num_types_sq <= 16) {
    std::vector<char> active_pairs(paramb.num_types_sq, 1);
    construct_table(active_pairs);
    return;
  }

  // Only retain pairs active in the current call so multi-element models (e.g. NEP89)
  // do not monotonically accumulate historical tables across unrelated structures.
  std::vector<char> active_pairs(paramb.num_types_sq, 0);

#if defined(_OPENMP)
#pragma omp parallel if (N >= 64)
  {
    std::vector<char> local_pairs(paramb.num_types_sq, 0);
#pragma omp for schedule(static)
    for (int ii = 0; ii < N; ++ii) {
      const int n1 = g_ilist[ii];
      const int t1 = type_map[g_type[n1]];
      const std::size_t t1_base = static_cast<std::size_t>(t1) * paramb.num_types;
      const int nn = g_NN[n1];
      const int* nl = g_NL[n1];
      for (int i1 = 0; i1 < nn; ++i1) {
        const int n2 = nl[i1];
        const int t2 = type_map[g_type[n2]];
        local_pairs[t1_base + static_cast<std::size_t>(t2)] = 1;
      }
    }
#pragma omp critical
    {
      for (std::size_t t12 = 0; t12 < paramb.num_types_sq; ++t12) {
        active_pairs[t12] = active_pairs[t12] || local_pairs[t12];
      }
    }
  }
#else
  for (int ii = 0; ii < N; ++ii) {
    const int n1 = g_ilist[ii];
    const int t1 = type_map[g_type[n1]];
    const std::size_t t1_base = static_cast<std::size_t>(t1) * paramb.num_types;
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      const int n2 = g_NL[n1][i1];
      const int t2 = type_map[g_type[n2]];
      active_pairs[t1_base + static_cast<std::size_t>(t2)] = 1;
    }
  }
#endif
  construct_table(active_pairs);
}
#endif

void NEP::allocate_memory(const int N)
{
  const std::size_t capacity =
    static_cast<std::size_t>(batch_neighbor_capacity);
  const std::size_t atom_count = static_cast<std::size_t>(N);
  if (capacity == 0 ||
      atom_count > std::numeric_limits<std::size_t>::max() / capacity) {
    throw std::overflow_error("batch neighbor workspace size overflow");
  }
  const std::size_t edge_capacity = atom_count * capacity;
  if (edge_capacity > std::numeric_limits<std::size_t>::max() / 6) {
    throw std::overflow_error("batch displacement workspace size overflow");
  }
  if (num_atoms < N || NN_radial.size() < static_cast<std::size_t>(N) ||
      NL_radial.size() < edge_capacity ||
      NN_angular.size() < static_cast<std::size_t>(N) ||
      NL_angular.size() < edge_capacity ||
      r12.size() < edge_capacity * 6) {
    NN_radial.resize(N);
    NL_radial.resize(edge_capacity);
    NN_angular.resize(N);
    NL_angular.resize(edge_capacity);
    r12.resize(edge_capacity * 6);
    Fp.resize(N * annmb.dim);
    sum_fxyz.resize(N * (paramb.n_max_angular + 1) * NUM_OF_ABC);
    if (paramb.charge_mode > 0) {
      D_real.resize(N);
      charge_derivative.resize(N * annmb.dim);
    }
    dftd3.cn.resize(N);
    dftd3.dc6_sum.resize(N);
    dftd3.dc8_sum.resize(N);
    num_atoms = N;
  }
}

std::size_t NEP::build_batch_neighbor_list(
  const int N,
  const std::vector<double>& box,
  const std::vector<double>& position)
{
  allocate_memory(N);
  while (true) {
    const int required_capacity = find_neighbor_list_small_box(
      paramb.rc_neighbor_max, paramb.rc_angular_max, N, batch_neighbor_capacity,
      box, position, num_cells, ebox, NN_radial, NL_radial,
      NN_angular, NL_angular, r12, true);
    if (required_capacity <= batch_neighbor_capacity) {
      return static_cast<std::size_t>(N) *
        static_cast<std::size_t>(batch_neighbor_capacity);
    }
    batch_neighbor_capacity = required_capacity;
    allocate_memory(N);
  }
}

int NEP::build_dftd3_neighbor_list(
  const int N,
  const std::vector<double>& box,
  const std::vector<double>& position)
{
  int capacity = dftd3_neighbor_capacity > 0
    ? dftd3_neighbor_capacity
    : MN;
  while (true) {
    const std::size_t atom_count = static_cast<std::size_t>(N);
    if (atom_count > std::numeric_limits<std::size_t>::max() /
                       static_cast<std::size_t>(capacity)) {
      throw std::overflow_error("DFT-D3 neighbor workspace size overflow");
    }
    const std::size_t edge_capacity = atom_count * static_cast<std::size_t>(capacity);
    if (edge_capacity > std::numeric_limits<std::size_t>::max() / 6) {
      throw std::overflow_error("DFT-D3 displacement workspace size overflow");
    }

    NN_radial.resize(atom_count);
    NL_radial.resize(edge_capacity);
    NN_angular.resize(atom_count);
    NL_angular.resize(edge_capacity);
    r12.resize(edge_capacity * 6);

    const int required_capacity = find_neighbor_list_small_box(
      dftd3.rc_radial, dftd3.rc_angular, N, capacity, box, position, num_cells, ebox,
      NN_radial, NL_radial, NN_angular, NL_angular, r12, true);
    if (required_capacity <= capacity) {
      dftd3_neighbor_capacity = capacity;
      return capacity;
    }
    capacity = required_capacity;
  }
}

void NEP::compute(
  const std::vector<int>& type,
  const std::vector<double>& box,
  const std::vector<double>& position,
  std::vector<double>& potential,
  std::vector<double>& force,
  std::vector<double>& virial,
  std::vector<double>* descriptor)
{
  if (paramb.model_type != 0) {
    std::cout << "Cannot compute potential using a non-potential NEP model.\n";
    exit(1);
  }

  if (paramb.charge_mode != 0) {
    std::cout << "Cannot use this compute for a qNEP model.\n";
    exit(1);
  }

  const std::size_t N = type.size();

  if (N * 3 != position.size()) {
    std::cout << "Type and position sizes are inconsistent.\n";
    exit(1);
  }
  if (N != potential.size()) {
    std::cout << "Type and potential sizes are inconsistent.\n";
    exit(1);
  }
  if (N * 3 != force.size()) {
    std::cout << "Type and force sizes are inconsistent.\n";
    exit(1);
  }
  if (N * 9 != virial.size()) {
    std::cout << "Type and virial sizes are inconsistent.\n";
    exit(1);
  }
  if (descriptor != nullptr && N * annmb.dim != descriptor->size()) {
    throw std::runtime_error("type and descriptor sizes are inconsistent");
  }

  const bool phase_timing = nep_phase_timer_enabled();
  auto phase_mark = NepPhaseClock::now();
  double phase_setup = 0.0;
  double phase_neighbor = 0.0;
  double phase_table = 0.0;
  double phase_descriptor = 0.0;
  double phase_radial = 0.0;
  double phase_angular = 0.0;
  double phase_zbl = 0.0;

  allocate_memory(N);

  for (std::size_t n = 0; n < potential.size(); ++n) {
    potential[n] = energy_reference.empty() ? 0.0 : energy_reference[type[n]];
  }
  for (std::size_t n = 0; n < force.size(); ++n) {
    force[n] = 0.0;
  }
  for (std::size_t n = 0; n < virial.size(); ++n) {
    virial[n] = 0.0;
  }
  if (phase_timing) {
    phase_setup = nep_phase_elapsed(phase_mark);
  }

  const std::size_t size_x12 =
    build_batch_neighbor_list(static_cast<int>(N), box, position);
  if (phase_timing) {
    phase_neighbor = nep_phase_elapsed(phase_mark);
  }
#ifndef USE_TABLE_FOR_RADIAL_FUNCTIONS
  small_box_radial_edge_offsets.resize(N + 1);
  small_box_angular_edge_offsets.resize(N + 1);
  small_box_radial_edge_offsets[0] = 0;
  small_box_angular_edge_offsets[0] = 0;
  for (std::size_t n = 0; n < N; ++n) {
    small_box_radial_edge_offsets[n + 1] =
      small_box_radial_edge_offsets[n] + NN_radial[n];
    small_box_angular_edge_offsets[n + 1] =
      small_box_angular_edge_offsets[n] + NN_angular[n];
  }
  small_box_radial_gnp.resize(
    static_cast<std::size_t>(small_box_radial_edge_offsets[N]) *
    (paramb.n_max_radial + 1));
  const std::size_t angular_cache_size =
    static_cast<std::size_t>(small_box_angular_edge_offsets[N]) *
    (paramb.n_max_angular + 1);
  small_box_angular_gn.resize(angular_cache_size);
  small_box_angular_gnp.resize(angular_cache_size);
#endif
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  prepare_table_small_box(
    N, NN_radial.data(), NL_radial.data(), NN_angular.data(), NL_angular.data(), type.data());
  if (phase_timing) {
    phase_table = nep_phase_elapsed(phase_mark);
  }
#endif

  find_descriptor_small_box(
    true, descriptor != nullptr, false, false, paramb, annmb, N, NN_radial.data(), NL_radial.data(),
    NN_angular.data(), NL_angular.data(), type.data(), r12.data(), r12.data() + size_x12,
    r12.data() + size_x12 * 2, r12.data() + size_x12 * 3, r12.data() + size_x12 * 4,
    r12.data() + size_x12 * 5,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial), gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
    Fp.data(), sum_fxyz.data(), potential.data(), descriptor ? descriptor->data() : nullptr,
    nullptr, nullptr, false, nullptr,
    ann_q_group, ann_hidden, ann_coeff, ann_fp_group
#ifndef USE_TABLE_FOR_RADIAL_FUNCTIONS
    , small_box_radial_edge_offsets.data(), small_box_radial_gnp.data(),
    small_box_angular_edge_offsets.data(), small_box_angular_gn.data(),
    small_box_angular_gnp.data()
#endif
    );
  if (phase_timing) {
    phase_descriptor = nep_phase_elapsed(phase_mark);
  }

  find_force_radial_small_box(
    false, paramb, annmb, N, NN_radial.data(), NL_radial.data(), type.data(), r12.data(),
    r12.data() + size_x12, r12.data() + size_x12 * 2, Fp.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial),
#endif
    force.data(), force.data() + N, force.data() + N * 2, virial.data()
#ifndef USE_TABLE_FOR_RADIAL_FUNCTIONS
    , small_box_radial_edge_offsets.data(), small_box_radial_gnp.data()
#endif
    );
  if (phase_timing) {
    phase_radial = nep_phase_elapsed(phase_mark);
  }

  find_force_angular_small_box(
    false, paramb, annmb, N, NN_angular.data(), NL_angular.data(), type.data(),
    r12.data() + size_x12 * 3, r12.data() + size_x12 * 4, r12.data() + size_x12 * 5,
    Fp.data(), sum_fxyz.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
    force.data(), force.data() + N, force.data() + N * 2, virial.data()
#ifndef USE_TABLE_FOR_RADIAL_FUNCTIONS
    , small_box_angular_edge_offsets.data(), small_box_angular_gn.data(),
    small_box_angular_gnp.data()
#endif
    );
  if (phase_timing) {
    phase_angular = nep_phase_elapsed(phase_mark);
  }

  if (zbl.enabled) {
    find_force_ZBL_small_box(
      N, paramb, zbl, NN_angular.data(), NL_angular.data(), type.data(), r12.data() + size_x12 * 3,
      r12.data() + size_x12 * 4, r12.data() + size_x12 * 5, force.data(), force.data() + N,
      force.data() + N * 2, virial.data(), potential.data());
  }
  if (phase_timing) {
    phase_zbl = nep_phase_elapsed(phase_mark);
    NepPhaseTotals& totals = nep_phase_timer_state().batch;
    ++totals.calls;
    totals.active_atoms += static_cast<long long>(N);
    totals.centers += static_cast<long long>(N);
    for (std::size_t n = 0; n < N; ++n) {
      totals.neighbors += NN_radial[n];
    }
    totals.setup += phase_setup;
    totals.neighbor += phase_neighbor;
    totals.table += phase_table;
    totals.descriptor += phase_descriptor;
    totals.radial += phase_radial;
    totals.angular += phase_angular;
    totals.zbl += phase_zbl;
  }
}

namespace {
void mask_spin_type_input(const NEP::ParaMB& param, const std::vector<int>& types,
                          std::vector<double>& spins, bool soa = true) {
  if (!param.spin_type_semantics) return;
  const auto count = types.size();
  if (spins.size() != 3 * count) throw std::invalid_argument("spin input size mismatch");
  for (std::size_t atom = 0; atom < count; ++atom) {
    if (param.spin_dof_type_active.at(types[atom])) continue;
    for (std::size_t d = 0; d < 3; ++d)
      spins[soa ? d * count + atom : 3 * atom + d] = 0.0;
  }
}

const std::vector<double>& effective_spin_input(
    const NEP::ParaMB& param, const std::vector<int>& types,
    const std::vector<double>& input, std::vector<double>& masked) {
  if (!param.spin_type_semantics) return input;
  masked = input;
  mask_spin_type_input(param, types, masked);
  return masked;
}
}  // namespace

void NEP::find_descriptor(
  const std::vector<int>& type,
  const std::vector<double>& box,
  const std::vector<double>& position,
  const std::vector<double>& input_spins,
  std::vector<double>& descriptor)
{
  std::vector<double> masked_spins;
  const auto& spins = effective_spin_input(paramb, type, input_spins, masked_spins);
  const std::size_t N = type.size();
  if (!paramb.spin_mode) {
    throw std::runtime_error("spin descriptor requested for a non-spin model");
  }
  if (N * 3 != position.size() || N * 3 != spins.size() ||
      N * annmb.dim != descriptor.size()) {
    throw std::runtime_error("spin input sizes are inconsistent");
  }

  allocate_memory(N);
  const std::size_t size_x12 =
    build_batch_neighbor_list(static_cast<int>(N), box, position);
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  prepare_table_small_box(
    N, NN_radial.data(), NL_radial.data(), NN_angular.data(), NL_angular.data(), type.data());
#endif
  find_descriptor_small_box(
    false, true, false, false, paramb, annmb, N, NN_radial.data(), NL_radial.data(),
    NN_angular.data(), NL_angular.data(), type.data(), r12.data(), r12.data() + size_x12,
    r12.data() + size_x12 * 2, r12.data() + size_x12 * 3, r12.data() + size_x12 * 4,
    r12.data() + size_x12 * 5,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial), gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
    Fp.data(), sum_fxyz.data(), nullptr, descriptor.data(), nullptr, nullptr, false, nullptr,
    ann_q_group, ann_hidden, ann_coeff, ann_fp_group);
  nep_adapters::cpu_spin::PrimitiveTable spin_primitives;
  fill_spin_batch_descriptor(
      paramb, annmb, static_cast<int>(N), NN_radial.data(), NL_radial.data(), type.data(),
      r12.data(), r12.data() + size_x12, r12.data() + size_x12 * 2, spins.data(),
      descriptor.data(), spin_primitives);
}

void NEP::compute(
  const std::vector<int>& type,
  const std::vector<double>& box,
  const std::vector<double>& position,
  const std::vector<double>& input_spins,
  std::vector<double>& potential,
  std::vector<double>& force,
  std::vector<double>& virial,
  std::vector<double>& descriptor,
  std::vector<double>& mforce,
  std::vector<double>* spin_transfer)
{
  std::vector<double> masked_spins;
  const auto& spins = effective_spin_input(paramb, type, input_spins, masked_spins);
  const std::size_t N = type.size();
  if (N != potential.size() || N * 3 != force.size() || N * 9 != virial.size() ||
      N * annmb.dim != descriptor.size() || N * 3 != mforce.size()) {
    throw std::runtime_error("spin output sizes are inconsistent");
  }
  if (spin_transfer && spin_transfer->size() != N * 9) {
    throw std::runtime_error("spin-transfer output size is inconsistent");
  }

  const bool phase_timing = nep_phase_timer_enabled();
  auto phase_mark = NepPhaseClock::now();
  double phase_setup = 0.0;
  double phase_neighbor = 0.0;
  double phase_table = 0.0;
  double phase_descriptor = 0.0;
  double phase_ann = 0.0;
  double phase_radial = 0.0;
  double phase_angular = 0.0;
  double phase_zbl = 0.0;
  double phase_spin_gradient = 0.0;
  SpinPhaseBreakdown spin_phase;

  allocate_memory(N);
  std::fill(force.begin(), force.end(), 0.0);
  std::fill(virial.begin(), virial.end(), 0.0);
  std::fill(mforce.begin(), mforce.end(), 0.0);
  if (spin_transfer) {
    std::fill(spin_transfer->begin(), spin_transfer->end(), 0.0);
  }
  std::fill(potential.begin(), potential.end(), 0.0);
  if (phase_timing) {
    phase_setup = nep_phase_elapsed(phase_mark);
  }

  const std::size_t size_x12 =
    build_batch_neighbor_list(static_cast<int>(N), box, position);
  if (phase_timing) {
    phase_neighbor = nep_phase_elapsed(phase_mark);
  }
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  prepare_table_small_box(
    N, NN_radial.data(), NL_radial.data(), NN_angular.data(), NL_angular.data(), type.data());
#endif
  if (phase_timing) {
    phase_table = nep_phase_elapsed(phase_mark);
  }

  find_descriptor_small_box(
    false, true, false, false, paramb, annmb, N, NN_radial.data(), NL_radial.data(),
    NN_angular.data(), NL_angular.data(), type.data(), r12.data(), r12.data() + size_x12,
    r12.data() + size_x12 * 2, r12.data() + size_x12 * 3, r12.data() + size_x12 * 4,
    r12.data() + size_x12 * 5,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial), gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
    Fp.data(), sum_fxyz.data(), nullptr, descriptor.data(), nullptr, nullptr, false, nullptr,
    ann_q_group, ann_hidden, ann_coeff, ann_fp_group);
  if (phase_timing) {
    phase_descriptor = nep_phase_elapsed(phase_mark);
  }

  // Reuse the unscaled forward moments instead of evaluating forward again for forces.
  std::vector<double> saved_spin_moments;
  nep_adapters::cpu_spin::PrimitiveTable spin_primitives;
  fill_spin_batch_descriptor(
      paramb, annmb, static_cast<int>(N), NN_radial.data(), NL_radial.data(), type.data(),
      r12.data(), r12.data() + size_x12, r12.data() + size_x12 * 2, spins.data(),
      descriptor.data(), spin_primitives, &saved_spin_moments);
  if (phase_timing) {
    phase_mark = NepPhaseClock::now();
  }

  for (std::size_t atom = 0; atom < N; ++atom) {
    double q[MAX_DIM] = {0.0};
    double F = 0.0;
    double Fp_local[MAX_DIM] = {0.0};
    double latent[MAX_NEURON] = {0.0};
    for (int d = 0; d < annmb.dim; ++d) {
      q[d] = descriptor[static_cast<std::size_t>(d) * N + atom];
    }
    apply_ann_model(
      annmb, type[atom], q, F, Fp_local, latent);
    potential[atom] = F + spin_baseline[static_cast<std::size_t>(type[atom])];
    for (int d = 0; d < annmb.dim; ++d) {
      Fp[atom * annmb.dim + d] = Fp_local[d] * paramb.q_scaler[d];
    }
  }
  if (phase_timing) {
    phase_ann = nep_phase_elapsed(phase_mark);
  }

  find_force_radial_small_box(
    false, paramb, annmb, static_cast<int>(N), NN_radial.data(), NL_radial.data(), type.data(),
    r12.data(), r12.data() + size_x12, r12.data() + size_x12 * 2, Fp.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial),
#endif
    force.data(), force.data() + N, force.data() + N * 2, virial.data());
  if (phase_timing) {
    phase_radial = nep_phase_elapsed(phase_mark);
  }
  find_force_angular_small_box(
    false, paramb, annmb, static_cast<int>(N), NN_angular.data(), NL_angular.data(), type.data(),
    r12.data() + size_x12 * 3, r12.data() + size_x12 * 4, r12.data() + size_x12 * 5,
    Fp.data(), sum_fxyz.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
    force.data(), force.data() + N, force.data() + N * 2, virial.data());
  if (phase_timing) {
    phase_angular = nep_phase_elapsed(phase_mark);
  }
  if (zbl.enabled) {
    find_force_ZBL_small_box(
      static_cast<int>(N), paramb, zbl, NN_angular.data(), NL_angular.data(), type.data(),
      r12.data() + size_x12 * 3, r12.data() + size_x12 * 4, r12.data() + size_x12 * 5,
      force.data(), force.data() + N, force.data() + N * 2, virial.data(), potential.data());
  }
  if (phase_timing) {
    phase_zbl = nep_phase_elapsed(phase_mark);
  }
  add_spin_batch_gradient(
      paramb, annmb, static_cast<int>(N), NN_radial.data(), NL_radial.data(), type.data(),
      r12.data(), r12.data() + size_x12, r12.data() + size_x12 * 2,
      Fp.data(), force.data(), virial.data(), mforce.data(),
      spin_transfer ? spin_transfer->data() : nullptr, saved_spin_moments, spin_primitives);
  if (!spin_walls.empty()) {
    for (std::size_t atom = 0; atom < N; ++atom) {
      const auto& wall = spin_walls[type[atom]];
      if (!wall.enabled()) continue;
      double field[3];
      const double spin[3] = {spins[atom], spins[N + atom], spins[2 * N + atom]};
      potential[atom] += evaluate_spin_wall(wall, spin, field);
      for (int d = 0; d < 3; ++d) {
        mforce[d * N + atom] += field[d];
      }
    }
  }
  if (phase_timing) {
    phase_spin_gradient = nep_phase_elapsed(phase_mark);
    NepPhaseTotals& totals = nep_phase_timer_state().batch;
    ++totals.calls;
    totals.active_atoms += static_cast<long long>(N);
    totals.centers += static_cast<long long>(N);
    for (std::size_t n = 0; n < N; ++n) {
      totals.neighbors += NN_radial[n];
    }
    totals.setup += phase_setup;
    totals.neighbor += phase_neighbor;
    totals.table += phase_table;
    totals.descriptor += phase_descriptor;
    totals.ann += phase_ann;
    totals.radial += phase_radial;
    totals.angular += phase_angular;
    totals.zbl += phase_zbl;
    totals.spin_setup += spin_phase.setup;
    totals.spin_edges += spin_phase.edges;
    totals.spin_unpack += spin_phase.unpack;
    totals.spin_merge += spin_phase.merge;
    totals.spin_contract += spin_phase.contract;
    totals.spin_chiral += spin_phase.chiral;
    totals.spin_copy += spin_phase.copy;
    totals.spin_gradient += phase_spin_gradient;
    totals.spin_gradient_nonchiral += spin_phase.gradient_nonchiral;
    totals.spin_gradient_chiral += spin_phase.gradient_chiral;
  }
}

void NEP::compute(
  const std::vector<int>& type,
  const std::vector<double>& box,
  const std::vector<double>& position,
  std::vector<double>& potential,
  std::vector<double>& force,
  std::vector<double>& virial,
  std::vector<double>& charge,
  std::vector<double>& bec)
{
  if (paramb.charge_mode == 0) {
    std::cout << "Can only use this compute for a qNEP model.\n";
    exit(1);
  }

  const std::size_t N = type.size();

  if (N * 3 != position.size()) {
    std::cout << "Type and position sizes are inconsistent.\n";
    exit(1);
  }
  if (N != potential.size()) {
    std::cout << "Type and potential sizes are inconsistent.\n";
    exit(1);
  }
  if (N * 3 != force.size()) {
    std::cout << "Type and force sizes are inconsistent.\n";
    exit(1);
  }
  if (N * 9 != virial.size()) {
    std::cout << "Type and virial sizes are inconsistent.\n";
    exit(1);
  }
  if (N != charge.size()) {
    std::cout << "Type and charge sizes are inconsistent.\n";
    exit(1);
  }
  if (N * 9 != bec.size()) {
    std::cout << "Type and BEC sizes are inconsistent.\n";
    exit(1);
  }

  allocate_memory(N);

  for (std::size_t n = 0; n < potential.size(); ++n) {
    potential[n] = energy_reference.empty() ? 0.0 : energy_reference[type[n]];
  }
  for (std::size_t n = 0; n < force.size(); ++n) {
    force[n] = 0.0;
  }
  for (std::size_t n = 0; n < virial.size(); ++n) {
    virial[n] = 0.0;
  }
  for (std::size_t n = 0; n < charge.size(); ++n) {
    charge[n] = 0.0;
  }
  for (std::size_t n = 0; n < bec.size(); ++n) {
    bec[n] = 0.0;
  }

  const std::size_t size_x12 =
    build_batch_neighbor_list(static_cast<int>(N), box, position);

  find_descriptor_small_box(
    true, false, paramb, annmb, N, NN_radial.data(), NL_radial.data(),
    NN_angular.data(), NL_angular.data(), type.data(), r12.data(), r12.data() + size_x12,
    r12.data() + size_x12 * 2, r12.data() + size_x12 * 3, r12.data() + size_x12 * 4,
    r12.data() + size_x12 * 5,
    Fp.data(), sum_fxyz.data(), charge.data(), charge_derivative.data(), potential.data(), nullptr);

  subtract_mean(N, charge.data());

  find_bec_diagonal(N, charge.data(), bec.data());
  find_bec_radial_small_box(
    paramb,
    annmb,
    N,
    NN_radial.data(),
    NL_radial.data(),
    type.data(),
    r12.data(),
    r12.data() + size_x12,
    r12.data() + size_x12 * 2,
    charge_derivative.data(),
    bec.data());
  find_bec_angular_small_box(
    paramb,
    annmb,
    N,
    NN_angular.data(),
    NL_angular.data(),
    type.data(),
    r12.data() + size_x12 * 3,
    r12.data() + size_x12 * 4,
    r12.data() + size_x12 * 5,
    charge_derivative.data(),
    sum_fxyz.data(),
    bec.data());
  scale_bec(N, annmb.sqrt_epsilon_inf, bec.data());

  if (paramb.charge_mode == 1 || paramb.charge_mode == 2) {
    ewald.find_force(
      N,
      box.data(),
      charge,
      position,
      D_real,
      force,
      virial,
      potential);
  }

  if (paramb.charge_mode == 1) {
    find_force_charge_real_space_small_box(
      N,
      charge_para,
      NN_radial.data(),
      NL_radial.data(),
      charge.data(),
      r12.data(),
      r12.data() + size_x12,
      r12.data() + size_x12 * 2,
      force.data(),
      force.data() + N,
      force.data() + N * 2,
      virial.data(),
      potential.data(),
      D_real.data());
  }

  if (paramb.charge_mode == 3) {
    find_force_charge_real_space_only_small_box(
      N,
      charge_para,
      NN_radial.data(),
      NL_radial.data(),
      charge.data(),
      r12.data(),
      r12.data() + size_x12,
      r12.data() + size_x12 * 2,
      force.data(),
      force.data() + N,
      force.data() + N * 2,
      virial.data(),
      potential.data(),
      D_real.data());
  }

  // The predicted charges are projected onto the zero-sum subspace above.
  // Apply the transpose of the same projection to dE/dq before propagating it
  // through the charge network: P is symmetric and P^T D = D - mean(D).
  subtract_mean(N, D_real.data());

  find_force_radial_small_box(
    paramb, annmb, N, NN_radial.data(), NL_radial.data(), type.data(), r12.data(),
    r12.data() + size_x12, r12.data() + size_x12 * 2, Fp.data(),
    charge_derivative.data(), D_real.data(),
    force.data(), force.data() + N, force.data() + N * 2, virial.data());

  find_force_angular_small_box(
    paramb, annmb, N, NN_angular.data(), NL_angular.data(), type.data(),
    r12.data() + size_x12 * 3, r12.data() + size_x12 * 4, r12.data() + size_x12 * 5,
    Fp.data(), charge_derivative.data(), D_real.data(),
    sum_fxyz.data(), force.data(), force.data() + N, force.data() + N * 2,
    virial.data());

  if (zbl.enabled) {
    find_force_ZBL_small_box(
      N, paramb, zbl, NN_angular.data(), NL_angular.data(), type.data(), r12.data() + size_x12 * 3,
      r12.data() + size_x12 * 4, r12.data() + size_x12 * 5, force.data(), force.data() + N,
      force.data() + N * 2, virial.data(), potential.data());
  }
}

void NEP::compute_with_dftd3(
  const std::string& xc,
  const double rc_potential,
  const double rc_coordination_number,
  const std::vector<int>& type,
  const std::vector<double>& box,
  const std::vector<double>& position,
  std::vector<double>& potential,
  std::vector<double>& force,
  std::vector<double>& virial)
{
  compute(type, box, position, potential, force, virial);
  const std::size_t N = type.size();
  set_dftd3_para_all(xc, rc_potential, rc_coordination_number);

  const int neighbor_capacity =
    build_dftd3_neighbor_list(static_cast<int>(N), box, position);
  const std::size_t size_x12 = N * static_cast<std::size_t>(neighbor_capacity);
  find_dftd3_coordination_number(
    dftd3, N, NN_angular.data(), NL_angular.data(), type.data(), r12.data() + size_x12 * 3,
    r12.data() + size_x12 * 4, r12.data() + size_x12 * 5);
  add_dftd3_force(
    dftd3, N, NN_radial.data(), NL_radial.data(), type.data(), r12.data() + size_x12 * 0,
    r12.data() + size_x12 * 1, r12.data() + size_x12 * 2, potential.data(), force.data(),
    virial.data());
  add_dftd3_force_extra(
    dftd3, N, NN_angular.data(), NL_angular.data(), type.data(), r12.data() + size_x12 * 3,
    r12.data() + size_x12 * 4, r12.data() + size_x12 * 5, force.data(), virial.data());
}

void NEP::compute_dftd3(
  const std::string& xc,
  const double rc_potential,
  const double rc_coordination_number,
  const std::vector<int>& type,
  const std::vector<double>& box,
  const std::vector<double>& position,
  std::vector<double>& potential,
  std::vector<double>& force,
  std::vector<double>& virial)
{
  if (paramb.model_type != 0) {
    std::cout << "Cannot compute potential using a non-potential NEP model.\n";
    exit(1);
  }

  const std::size_t N = type.size();

  if (N * 3 != position.size()) {
    std::cout << "Type and position sizes are inconsistent.\n";
    exit(1);
  }
  if (N != potential.size()) {
    std::cout << "Type and potential sizes are inconsistent.\n";
    exit(1);
  }
  if (N * 3 != force.size()) {
    std::cout << "Type and force sizes are inconsistent.\n";
    exit(1);
  }
  if (N * 9 != virial.size()) {
    std::cout << "Type and virial sizes are inconsistent.\n";
    exit(1);
  }

  allocate_memory(N);

  for (std::size_t n = 0; n < potential.size(); ++n) {
    potential[n] = 0.0;
  }
  for (std::size_t n = 0; n < force.size(); ++n) {
    force[n] = 0.0;
  }
  for (std::size_t n = 0; n < virial.size(); ++n) {
    virial[n] = 0.0;
  }

  set_dftd3_para_all(xc, rc_potential, rc_coordination_number);

  const int neighbor_capacity =
    build_dftd3_neighbor_list(static_cast<int>(N), box, position);
  const std::size_t size_x12 = N * static_cast<std::size_t>(neighbor_capacity);
  find_dftd3_coordination_number(
    dftd3, N, NN_angular.data(), NL_angular.data(), type.data(), r12.data() + size_x12 * 3,
    r12.data() + size_x12 * 4, r12.data() + size_x12 * 5);
  add_dftd3_force(
    dftd3, N, NN_radial.data(), NL_radial.data(), type.data(), r12.data() + size_x12 * 0,
    r12.data() + size_x12 * 1, r12.data() + size_x12 * 2, potential.data(), force.data(),
    virial.data());
  add_dftd3_force_extra(
    dftd3, N, NN_angular.data(), NL_angular.data(), type.data(), r12.data() + size_x12 * 3,
    r12.data() + size_x12 * 4, r12.data() + size_x12 * 5, force.data(), virial.data());
}

void NEP::find_descriptor(
  const std::vector<int>& type,
  const std::vector<double>& box,
  const std::vector<double>& position,
  std::vector<double>& descriptor)
{
  const std::size_t N = type.size();

  if (N * 3 != position.size()) {
    std::cout << "Type and position sizes are inconsistent.\n";
    exit(1);
  }
  if (N * annmb.dim != descriptor.size()) {
    std::cout << "Type and descriptor sizes are inconsistent.\n";
    exit(1);
  }

  allocate_memory(N);

  const std::size_t size_x12 =
    build_batch_neighbor_list(static_cast<int>(N), box, position);
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  prepare_table_small_box(
    N, NN_radial.data(), NL_radial.data(), NN_angular.data(), NL_angular.data(), type.data());
#endif

  if (paramb.charge_mode > 0) {
    find_descriptor_small_box(
      false, true, paramb, annmb, N, NN_radial.data(), NL_radial.data(),
      NN_angular.data(), NL_angular.data(), type.data(), r12.data(), r12.data() + size_x12,
      r12.data() + size_x12 * 2, r12.data() + size_x12 * 3, r12.data() + size_x12 * 4,
      r12.data() + size_x12 * 5,
      Fp.data(), sum_fxyz.data(), nullptr, nullptr, nullptr, descriptor.data());
  } else {
    find_descriptor_small_box(
      false, true, false, false, paramb, annmb, N, NN_radial.data(), NL_radial.data(),
      NN_angular.data(), NL_angular.data(), type.data(), r12.data(), r12.data() + size_x12,
      r12.data() + size_x12 * 2, r12.data() + size_x12 * 3, r12.data() + size_x12 * 4,
      r12.data() + size_x12 * 5,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial), gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
      Fp.data(), sum_fxyz.data(), nullptr, descriptor.data(), nullptr, nullptr, false, nullptr,
      ann_q_group, ann_hidden, ann_coeff, ann_fp_group);
  }
}

void NEP::find_latent_space(
  const std::vector<int>& type,
  const std::vector<double>& box,
  const std::vector<double>& position,
  std::vector<double>& latent_space)
{
  const std::size_t N = type.size();

  if (N * 3 != position.size()) {
    std::cout << "Type and position sizes are inconsistent.\n";
    exit(1);
  }
  if (N * annmb.num_neurons1 != latent_space.size()) {
    std::cout << "Type and latent_space sizes are inconsistent.\n";
    exit(1);
  }

  allocate_memory(N);

  const std::size_t size_x12 =
    build_batch_neighbor_list(static_cast<int>(N), box, position);
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  prepare_table_small_box(
    N, NN_radial.data(), NL_radial.data(), NN_angular.data(), NL_angular.data(), type.data());
#endif

  find_descriptor_small_box(
    false, false, true, false, paramb, annmb, N, NN_radial.data(), NL_radial.data(),
    NN_angular.data(), NL_angular.data(), type.data(), r12.data(), r12.data() + size_x12,
    r12.data() + size_x12 * 2, r12.data() + size_x12 * 3, r12.data() + size_x12 * 4,
    r12.data() + size_x12 * 5,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial), gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
    Fp.data(), sum_fxyz.data(), nullptr, nullptr, latent_space.data(), nullptr, false, nullptr,
    ann_q_group, ann_hidden, ann_coeff, ann_fp_group);
}

void NEP::find_B_projection(
  const std::vector<int>& type,
  const std::vector<double>& box,
  const std::vector<double>& position,
  std::vector<double>& B_projection)
{
  const std::size_t N = type.size();

  if (N * 3 != position.size()) {
    std::cout << "Type and position sizes are inconsistent.\n";
    exit(1);
  }
  if (N * annmb.num_neurons1 * (annmb.dim + 2) != B_projection.size()) {
    std::cout << "Type and B_projection sizes are inconsistent.\n";
    exit(1);
  }

  allocate_memory(N);
  const std::size_t size_x12 =
    build_batch_neighbor_list(static_cast<int>(N), box, position);
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  prepare_table_small_box(
    N, NN_radial.data(), NL_radial.data(), NN_angular.data(), NL_angular.data(), type.data());
#endif

  find_descriptor_small_box(
    false, false, false, false, paramb, annmb, N, NN_radial.data(), NL_radial.data(),
    NN_angular.data(), NL_angular.data(), type.data(), r12.data(), r12.data() + size_x12,
    r12.data() + size_x12 * 2, r12.data() + size_x12 * 3, r12.data() + size_x12 * 4,
    r12.data() + size_x12 * 5,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial), gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
    Fp.data(), sum_fxyz.data(), nullptr, nullptr, nullptr, nullptr, true, B_projection.data(),
    ann_q_group, ann_hidden, ann_coeff, ann_fp_group);
}

void NEP::find_dipole(
  const std::vector<int>& type,
  const std::vector<double>& box,
  const std::vector<double>& position,
  std::vector<double>& dipole)
{
  if (paramb.model_type != 1) {
    std::cout << "Cannot compute dipole using a non-dipole NEP model.\n";
    exit(1);
  }

  const std::size_t N = type.size();

  if (N * 3 != position.size()) {
    std::cout << "Type and position sizes are inconsistent.\n";
    exit(1);
  }

  allocate_memory(N);
  std::vector<double> potential(N);  // not used but needed for find_descriptor_small_box
  std::vector<double> virial(N * 3); // need the 3 diagonal components only

  for (std::size_t n = 0; n < potential.size(); ++n) {
    potential[n] = 0.0;
  }
  for (std::size_t n = 0; n < virial.size(); ++n) {
    virial[n] = 0.0;
  }

  const std::size_t size_x12 =
    build_batch_neighbor_list(static_cast<int>(N), box, position);
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  prepare_table_small_box(
    N, NN_radial.data(), NL_radial.data(), NN_angular.data(), NL_angular.data(), type.data());
#endif

  find_descriptor_small_box(
    true, false, false, false, paramb, annmb, N, NN_radial.data(), NL_radial.data(),
    NN_angular.data(), NL_angular.data(), type.data(), r12.data(), r12.data() + size_x12,
    r12.data() + size_x12 * 2, r12.data() + size_x12 * 3, r12.data() + size_x12 * 4,
    r12.data() + size_x12 * 5,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial), gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
    Fp.data(), sum_fxyz.data(), potential.data(), nullptr, nullptr, nullptr, false, nullptr,
    ann_q_group, ann_hidden, ann_coeff, ann_fp_group);

  find_force_radial_small_box(
    true, paramb, annmb, N, NN_radial.data(), NL_radial.data(), type.data(), r12.data(),
    r12.data() + size_x12, r12.data() + size_x12 * 2, Fp.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial),
#endif
    nullptr, nullptr, nullptr, virial.data());

  find_force_angular_small_box(
    true, paramb, annmb, N, NN_angular.data(), NL_angular.data(), type.data(),
    r12.data() + size_x12 * 3, r12.data() + size_x12 * 4, r12.data() + size_x12 * 5,
    Fp.data(), sum_fxyz.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
    nullptr, nullptr, nullptr, virial.data());

  for (int d = 0; d < 3; ++d) {
    dipole[d] = 0.0;
    for (std::size_t n = 0; n < N; ++n) {
      dipole[d] += virial[d * N + n];
    }
  }
}

void NEP::find_polarizability(
  const std::vector<int>& type,
  const std::vector<double>& box,
  const std::vector<double>& position,
  std::vector<double>& polarizability)
{
  if (paramb.model_type != 2) {
    std::cout << "Cannot compute polarizability using a non-polarizability NEP model.\n";
    exit(1);
  }

  const std::size_t N = type.size();

  if (N * 3 != position.size()) {
    std::cout << "Type and position sizes are inconsistent.\n";
    exit(1);
  }

  allocate_memory(N);
  std::vector<double> potential(N);  // not used but needed for find_descriptor_small_box
  std::vector<double> virial(N * 9); // per-atom polarizability

  for (std::size_t n = 0; n < potential.size(); ++n) {
    potential[n] = 0.0;
  }
  for (std::size_t n = 0; n < virial.size(); ++n) {
    virial[n] = 0.0;
  }

  const std::size_t size_x12 =
    build_batch_neighbor_list(static_cast<int>(N), box, position);
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  prepare_table_small_box(
    N, NN_radial.data(), NL_radial.data(), NN_angular.data(), NL_angular.data(), type.data());
#endif

  find_descriptor_small_box(
    true, false, false, true, paramb, annmb, N, NN_radial.data(), NL_radial.data(),
    NN_angular.data(), NL_angular.data(), type.data(), r12.data(), r12.data() + size_x12,
    r12.data() + size_x12 * 2, r12.data() + size_x12 * 3, r12.data() + size_x12 * 4,
    r12.data() + size_x12 * 5,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial), gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
    Fp.data(), sum_fxyz.data(), potential.data(), nullptr, nullptr, virial.data(), false, nullptr,
    ann_q_group, ann_hidden, ann_coeff, ann_fp_group);

  find_force_radial_small_box(
    false, paramb, annmb, N, NN_radial.data(), NL_radial.data(), type.data(), r12.data(),
    r12.data() + size_x12, r12.data() + size_x12 * 2, Fp.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial),
#endif
    nullptr, nullptr, nullptr, virial.data());

  find_force_angular_small_box(
    false, paramb, annmb, N, NN_angular.data(), NL_angular.data(), type.data(),
    r12.data() + size_x12 * 3, r12.data() + size_x12 * 4, r12.data() + size_x12 * 5,
    Fp.data(), sum_fxyz.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
    nullptr, nullptr, nullptr, virial.data());

  for (int d = 0; d < 6; ++d) {
    polarizability[d] = 0.0;
  }
  for (std::size_t n = 0; n < N; ++n) {
    polarizability[0] += virial[0 * N + n]; // xx
    polarizability[1] += virial[4 * N + n]; // yy
    polarizability[2] += virial[8 * N + n]; // zz
    polarizability[3] += virial[1 * N + n]; // xy
    polarizability[4] += virial[5 * N + n]; // yz
    polarizability[5] += virial[6 * N + n]; // zx
  }
}

void NEP::compute_for_lammps(
  int nlocal,
  int N,
  int* ilist,
  int* NN,
  int** NL,
  int* type,
  int* type_map,
  double** pos,
  double& total_potential,
  double total_virial[6],
  double* potential,
  double** force,
  double** virial)
{
  const bool phase_timing = nep_phase_timer_enabled();
  auto phase_mark = NepPhaseClock::now();
  double phase_setup = 0.0;
  double phase_cache = 0.0;
  double phase_table = 0.0;
  double phase_descriptor = 0.0;
  double phase_scratch = 0.0;
  double phase_radial = 0.0;
  double phase_angular = 0.0;
  double phase_force_fused = 0.0;
  double phase_reduce = 0.0;
  double phase_zbl = 0.0;

  if (num_atoms < nlocal) {
    Fp.resize(nlocal * annmb.dim);
    sum_fxyz.resize(nlocal * (paramb.n_max_angular + 1) * NUM_OF_ABC);
    num_atoms = nlocal;
  }
  if (phase_timing) {
    phase_setup = nep_phase_elapsed(phase_mark);
  }

  const int n_max_radial_plus_1 = paramb.n_max_radial + 1;
  const int n_max_angular_plus_1 = paramb.n_max_angular + 1;
  auto ensure_capacity = [](auto& vec, const std::size_t needed) {
    if (vec.size() < needed) {
      vec.resize(needed);
    }
  };
  auto bind_edge_caches = [&](const int center_count,
                              int* chunk_ilist,
                              LammpsRadialEdgeCacheView& radial_view,
                              LammpsAngularEdgeCacheView& angular_view) {
    radial_view = LammpsRadialEdgeCacheView{};
    angular_view = LammpsAngularEdgeCacheView{};
    const bool use_radial = center_count > 0 && n_max_radial_plus_1 > 0;
    const bool use_angular = center_count > 0 && n_max_angular_plus_1 > 0;
    int edge_slots = 0;
    if (use_radial || use_angular) {
      ensure_capacity(lammps_radial_edge_offsets, static_cast<std::size_t>(center_count) + 1);
      for (int ii = 0; ii < center_count; ++ii) {
        lammps_radial_edge_offsets[ii] = edge_slots;
        edge_slots += NN[chunk_ilist[ii]];
      }
      lammps_radial_edge_offsets[center_count] = edge_slots;
    }
    if (use_radial && edge_slots > 0) {
      const std::size_t edge_count_size = static_cast<std::size_t>(edge_slots);
      const std::size_t coefficient_count =
        edge_count_size * static_cast<std::size_t>(n_max_radial_plus_1);
      ensure_capacity(lammps_radial_edge_counts, static_cast<std::size_t>(center_count));
      ensure_capacity(lammps_radial_edge_neighbors, edge_count_size);
      ensure_capacity(lammps_radial_edge_x12, edge_count_size);
      ensure_capacity(lammps_radial_edge_y12, edge_count_size);
      ensure_capacity(lammps_radial_edge_z12, edge_count_size);
      ensure_capacity(lammps_radial_edge_d12, edge_count_size);
      ensure_capacity(lammps_radial_edge_gnp, coefficient_count);

      radial_view.num_centers = center_count;
      radial_view.n_max_radial_plus_1 = n_max_radial_plus_1;
      radial_view.offsets = lammps_radial_edge_offsets.data();
      radial_view.counts = lammps_radial_edge_counts.data();
      radial_view.neighbors = lammps_radial_edge_neighbors.data();
      radial_view.x12 = lammps_radial_edge_x12.data();
      radial_view.y12 = lammps_radial_edge_y12.data();
      radial_view.z12 = lammps_radial_edge_z12.data();
      radial_view.d12 = lammps_radial_edge_d12.data();
      radial_view.gnp = lammps_radial_edge_gnp.data();
    }
    if (use_angular && edge_slots > 0) {
      const std::size_t edge_count_size = static_cast<std::size_t>(edge_slots);
      const std::size_t coefficient_count =
        edge_count_size * static_cast<std::size_t>(n_max_angular_plus_1);
      ensure_capacity(lammps_angular_edge_counts, static_cast<std::size_t>(center_count));
      ensure_capacity(lammps_angular_edge_neighbors, edge_count_size);
      ensure_capacity(lammps_angular_edge_x12, edge_count_size);
      ensure_capacity(lammps_angular_edge_y12, edge_count_size);
      ensure_capacity(lammps_angular_edge_z12, edge_count_size);
      ensure_capacity(lammps_angular_edge_d12, edge_count_size);
      ensure_capacity(lammps_angular_edge_gn, coefficient_count);
      ensure_capacity(lammps_angular_edge_gnp, coefficient_count);

      angular_view.num_centers = center_count;
      angular_view.n_max_angular_plus_1 = n_max_angular_plus_1;
      angular_view.offsets = lammps_radial_edge_offsets.data();
      angular_view.counts = lammps_angular_edge_counts.data();
      angular_view.neighbors = lammps_angular_edge_neighbors.data();
      angular_view.x12 = lammps_angular_edge_x12.data();
      angular_view.y12 = lammps_angular_edge_y12.data();
      angular_view.z12 = lammps_angular_edge_z12.data();
      angular_view.d12 = lammps_angular_edge_d12.data();
      angular_view.gn = lammps_angular_edge_gn.data();
      angular_view.gnp = lammps_angular_edge_gnp.data();
    }
  };

#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  prepare_table_for_lammps(N, ilist, NN, NL, type, type_map);
  if (phase_timing) {
    phase_table = nep_phase_elapsed(phase_mark);
  }
#endif

  const int num_threads = effective_lammps_openmp_threads();

  if (num_threads <= 1) {
    // Bound single-thread edge caches (~1.8 MiB) by processing centers in neighbor-budget chunks,
    // preserving cache reuse and L2/L3 locality without O(total_neighbors) peak RSS growth.
    constexpr int kSingleThreadChunkEdgeBudget = 8192;
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    bool table_rebuilt = false;
#endif
    for (int chunk_begin = 0; chunk_begin < N; ) {
      int chunk_end = chunk_begin;
      int chunk_edges = 0;
      while (chunk_end < N) {
        const int nn = NN[ilist[chunk_end]];
        if (chunk_end > chunk_begin && chunk_edges + nn > kSingleThreadChunkEdgeBudget) {
          break;
        }
        chunk_edges += nn;
        ++chunk_end;
      }
      const int chunk_N = chunk_end - chunk_begin;
      int* chunk_ilist = ilist + chunk_begin;

      LammpsRadialEdgeCacheView chunk_radial_cache;
      LammpsAngularEdgeCacheView chunk_angular_cache;
      bind_edge_caches(chunk_N, chunk_ilist, chunk_radial_cache, chunk_angular_cache);
      if (phase_timing) {
        phase_cache += nep_phase_elapsed(phase_mark);
      }

#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      bool missing_table_pair = false;
      bool* missing_table_pair_ptr = table_rebuilt ? nullptr : &missing_table_pair;
#else
      bool* missing_table_pair_ptr = nullptr;
#endif
      find_descriptor_for_lammps(
        paramb, annmb, nlocal, chunk_N, chunk_ilist, NN, NL, type, type_map, pos,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
        gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial),
        gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
        Fp.data(), sum_fxyz.data(), total_potential, potential, &chunk_radial_cache,
        &chunk_angular_cache, ann_q_group, ann_hidden, ann_coeff, ann_fp_group,
        nullptr, false, nullptr, nullptr, missing_table_pair_ptr);
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      if (!table_rebuilt && missing_table_pair) {
        prepare_table_for_lammps(N, ilist, NN, NL, type, type_map, true);
        table_rebuilt = true;
        if (phase_timing) {
          phase_table += nep_phase_elapsed(phase_mark);
        }
        find_descriptor_for_lammps(
          paramb, annmb, nlocal, chunk_N, chunk_ilist, NN, NL, type, type_map, pos,
          gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial),
          gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
          Fp.data(), sum_fxyz.data(), total_potential, potential, &chunk_radial_cache,
          &chunk_angular_cache, ann_q_group, ann_hidden, ann_coeff, ann_fp_group,
          nullptr, false, nullptr, nullptr, nullptr);
      }
#endif
      if (phase_timing) {
        phase_descriptor += nep_phase_elapsed(phase_mark);
      }

      find_force_radial_for_lammps(
        paramb, annmb, nlocal, chunk_N, chunk_ilist, NN, NL, type, type_map, pos, Fp.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
        gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial),
#endif
        &chunk_radial_cache, force, total_virial, virial, nullptr);
      if (phase_timing) {
        phase_radial += nep_phase_elapsed(phase_mark);
      }

      find_force_angular_for_lammps(
        paramb, annmb, nlocal, chunk_N, chunk_ilist, NN, NL, type, type_map, pos, Fp.data(),
        sum_fxyz.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
        gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
        force, total_virial, virial, &chunk_angular_cache, nullptr);
      if (phase_timing) {
        phase_angular += nep_phase_elapsed(phase_mark);
      }

      if (zbl.enabled) {
        find_force_ZBL_for_lammps(
          paramb, zbl, chunk_N, chunk_ilist, NN, NL, type, type_map, pos, force, total_virial,
          virial, total_potential, potential, nullptr);
      }
      if (phase_timing) {
        phase_zbl += nep_phase_elapsed(phase_mark);
      }

      chunk_begin = chunk_end;
    }
    if (!energy_reference.empty()) {
      for (int index = 0; index < N; ++index) {
        const int atom = ilist[index];
        const int mapped_type = type_map[type[atom]];
        if (mapped_type < 0) continue;
        const double reference = energy_reference[mapped_type];
        total_potential += reference;
        if (potential) potential[atom] += reference;
      }
    }
  } else {
    LammpsRadialEdgeCacheView lammps_radial_cache;
    LammpsAngularEdgeCacheView lammps_angular_cache;
    bind_edge_caches(N, ilist, lammps_radial_cache, lammps_angular_cache);
    if (phase_timing) {
      phase_cache = nep_phase_elapsed(phase_mark);
    }

    int max_touched_row = -1;
    bool missing_table_pair = false;
    find_descriptor_for_lammps(
      paramb, annmb, nlocal, N, ilist, NN, NL, type, type_map, pos,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial), gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
      Fp.data(), sum_fxyz.data(), total_potential, potential, &lammps_radial_cache,
      &lammps_angular_cache, ann_q_group, ann_hidden, ann_coeff, ann_fp_group,
      nullptr, false, nullptr, &max_touched_row, &missing_table_pair);
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    if (missing_table_pair) {
      prepare_table_for_lammps(N, ilist, NN, NL, type, type_map, true);
      missing_table_pair = false;
      find_descriptor_for_lammps(
        paramb, annmb, nlocal, N, ilist, NN, NL, type, type_map, pos,
        gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial), gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
        Fp.data(), sum_fxyz.data(), total_potential, potential, &lammps_radial_cache,
        &lammps_angular_cache, ann_q_group, ann_hidden, ann_coeff, ann_fp_group,
        nullptr, false, nullptr, &max_touched_row, nullptr);
    }
#endif
    if (!energy_reference.empty()) {
      for (int index = 0; index < N; ++index) {
        const int atom = ilist[index];
        const int mapped_type = type_map[type[atom]];
        if (mapped_type < 0) continue;
        const double reference = energy_reference[mapped_type];
        total_potential += reference;
        if (potential) potential[atom] += reference;
      }
    }
    if (phase_timing) {
      phase_descriptor = nep_phase_elapsed(phase_mark);
    }

    LammpsThreadLocalScratchView lammps_scratch;
#if defined(_OPENMP)
    const bool use_fused_mt =
      num_threads > 1 && N > 0 &&
      lammps_radial_edge_cache_active(&lammps_radial_cache) &&
      lammps_angular_edge_cache_active(&lammps_angular_cache);
    if (num_threads > 1 && N > 0) {
      int force_rows = max_touched_row + 1;
      bool dense_rows =
        force_rows > 0 &&
        force_rows <= std::max(4096, 8 * std::max(nlocal, N));
      if (!dense_rows) {
        force_rows = infer_lammps_touched_rows(
          N, ilist, NN, NL, lammps_touched_rows, lammps_touched_marks, lammps_touched_stamp);
        dense_rows =
          static_cast<std::size_t>(force_rows) * 3 <= lammps_touched_rows.size() * 4;
      }
      if (force_rows > 0) {
        const std::size_t force_size = static_cast<std::size_t>(num_threads) * 3 * force_rows;
        const std::size_t total_virial_size =
          static_cast<std::size_t>(num_threads) * kLammpsTotalVirialStride;
        const std::size_t virial_size = static_cast<std::size_t>(num_threads) * 9 * force_rows;
        if (lammps_force_private.size() < force_size) {
          lammps_force_private.resize(force_size);
        }
        if (lammps_total_virial_private.size() < total_virial_size) {
          lammps_total_virial_private.resize(total_virial_size);
        }
        if (virial && lammps_virial_private.size() < virial_size) {
          lammps_virial_private.resize(virial_size);
        }

        lammps_scratch.force_rows = force_rows;
        lammps_scratch.num_threads = num_threads;
        lammps_scratch.dense_rows = dense_rows;
        lammps_scratch.touched_rows = &lammps_touched_rows;
        lammps_scratch.force_private = lammps_force_private.data();
        lammps_scratch.total_virial_private = lammps_total_virial_private.data();
        lammps_scratch.virial_private = virial ? lammps_virial_private.data() : nullptr;
        if (!use_fused_mt) {
          zero_lammps_thread_local_scratch(lammps_scratch, virial != nullptr);
        }
      }
    }
#endif
    if (phase_timing) {
      phase_scratch = nep_phase_elapsed(phase_mark);
    }

#if defined(_OPENMP)
    if (use_fused_mt && lammps_thread_scratch_active(&lammps_scratch)) {
      find_force_fused_for_lammps(
        paramb, annmb, zbl, N, ilist, NN, NL, type, type_map, pos, Fp.data(), sum_fxyz.data(),
        &lammps_radial_cache, &lammps_angular_cache, force, total_virial, virial,
        total_potential, potential, &lammps_scratch,
        phase_timing ? &phase_force_fused : nullptr,
        phase_timing ? &phase_reduce : nullptr);
    } else
#endif
    {
      find_force_radial_for_lammps(
        paramb, annmb, nlocal, N, ilist, NN, NL, type, type_map, pos, Fp.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
        gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial),
#endif
        &lammps_radial_cache, force, total_virial, virial, &lammps_scratch);
      if (phase_timing) {
        phase_radial = nep_phase_elapsed(phase_mark);
      }
      find_force_angular_for_lammps(
        paramb, annmb, nlocal, N, ilist, NN, NL, type, type_map, pos, Fp.data(),
        sum_fxyz.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
        gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
        force, total_virial, virial, &lammps_angular_cache, &lammps_scratch);
      if (phase_timing) {
        phase_angular = nep_phase_elapsed(phase_mark);
      }
      if (zbl.enabled) {
        find_force_ZBL_for_lammps(
          paramb, zbl, N, ilist, NN, NL, type, type_map, pos, force, total_virial, virial,
          total_potential, potential, &lammps_scratch);
      }
      if (phase_timing) {
        phase_zbl = nep_phase_elapsed(phase_mark);
      }
#if defined(_OPENMP)
      if (lammps_thread_scratch_active(&lammps_scratch)) {
        reduce_lammps_thread_local_force_virial(lammps_scratch, force, total_virial, virial);
      }
#endif
      if (phase_timing) {
        phase_reduce = nep_phase_elapsed(phase_mark);
      }
    }
  }
  if (phase_timing) {
    NepPhaseTotals& totals = nep_phase_timer_state().lammps;
    ++totals.calls;
    totals.active_atoms += nlocal;
    totals.centers += N;
    for (int ii = 0; ii < N; ++ii) {
      totals.neighbors += NN[ilist[ii]];
    }
    totals.setup += phase_setup;
    totals.cache += phase_cache;
    totals.table += phase_table;
    totals.descriptor += phase_descriptor;
    totals.scratch += phase_scratch;
    totals.radial += phase_radial;
    totals.angular += phase_angular;
    totals.force_fused += phase_force_fused;
    totals.reduce += phase_reduce;
    totals.zbl += phase_zbl;
  }
}

void NEP::compute_for_lammps(
  int nlocal,
  int inum,
  int* ilist,
  int* NN,
  int** NL,
  int* type,
  int* type_map,
  double** pos,
  double** spins,
  double& total_potential,
  double total_virial[6],
  double* potential,
  double** force,
  double** mforce,
  double** virial,
  double** spin_transfer)
{
  const bool phase_timing = nep_phase_timer_enabled();
  SpinPhaseBreakdown spin_phase;

  if (!spins) {
    throw std::runtime_error("spin LAMMPS path requires spins");
  }
  if (!mforce) {
    throw std::runtime_error("spin LAMMPS path requires magnetic-force output");
  }

  int center_capacity = nlocal;
  for (int ii = 0; ii < inum; ++ii) {
    if (ilist[ii] + 1 > center_capacity) {
      center_capacity = ilist[ii] + 1;
    }
  }

  if (num_atoms < center_capacity) {
    Fp.resize(static_cast<std::size_t>(center_capacity) * annmb.dim);
    sum_fxyz.resize(
      static_cast<std::size_t>(center_capacity) * (paramb.n_max_angular + 1) * NUM_OF_ABC);
    num_atoms = center_capacity;
  }

  const int num_threads = effective_lammps_openmp_threads();

  total_potential = 0.0;
  std::fill(total_virial, total_virial + 6, 0.0);

  const int n_max_radial_plus_1 = paramb.n_max_radial + 1;
  const int n_max_angular_plus_1 = paramb.n_max_angular + 1;
  auto ensure_capacity = [](auto& vec, const std::size_t needed) {
    if (vec.size() < needed) {
      vec.resize(needed);
    }
  };
  auto bind_edge_caches = [&](const int center_count,
                              int* chunk_ilist,
                              LammpsRadialEdgeCacheView& radial_view,
                              LammpsAngularEdgeCacheView& angular_view) {
    radial_view = LammpsRadialEdgeCacheView{};
    angular_view = LammpsAngularEdgeCacheView{};
    const bool use_radial = center_count > 0 && n_max_radial_plus_1 > 0;
    const bool use_angular = center_count > 0 && n_max_angular_plus_1 > 0;
    int edge_slots = 0;
    if (use_radial || use_angular) {
      ensure_capacity(lammps_radial_edge_offsets, static_cast<std::size_t>(center_count) + 1);
      for (int ii = 0; ii < center_count; ++ii) {
        lammps_radial_edge_offsets[ii] = edge_slots;
        edge_slots += NN[chunk_ilist[ii]];
      }
      lammps_radial_edge_offsets[center_count] = edge_slots;
    }
    if (use_radial && edge_slots > 0) {
      const std::size_t edge_count_size = static_cast<std::size_t>(edge_slots);
      const std::size_t coefficient_count =
        edge_count_size * static_cast<std::size_t>(n_max_radial_plus_1);
      ensure_capacity(lammps_radial_edge_counts, static_cast<std::size_t>(center_count));
      ensure_capacity(lammps_radial_edge_neighbors, edge_count_size);
      ensure_capacity(lammps_radial_edge_x12, edge_count_size);
      ensure_capacity(lammps_radial_edge_y12, edge_count_size);
      ensure_capacity(lammps_radial_edge_z12, edge_count_size);
      ensure_capacity(lammps_radial_edge_d12, edge_count_size);
      ensure_capacity(lammps_radial_edge_gnp, coefficient_count);

      radial_view.num_centers = center_count;
      radial_view.n_max_radial_plus_1 = n_max_radial_plus_1;
      radial_view.offsets = lammps_radial_edge_offsets.data();
      radial_view.counts = lammps_radial_edge_counts.data();
      radial_view.neighbors = lammps_radial_edge_neighbors.data();
      radial_view.x12 = lammps_radial_edge_x12.data();
      radial_view.y12 = lammps_radial_edge_y12.data();
      radial_view.z12 = lammps_radial_edge_z12.data();
      radial_view.d12 = lammps_radial_edge_d12.data();
      radial_view.gnp = lammps_radial_edge_gnp.data();
    }
    if (use_angular && edge_slots > 0) {
      const std::size_t edge_count_size = static_cast<std::size_t>(edge_slots);
      const std::size_t coefficient_count =
        edge_count_size * static_cast<std::size_t>(n_max_angular_plus_1);
      ensure_capacity(lammps_angular_edge_counts, static_cast<std::size_t>(center_count));
      ensure_capacity(lammps_angular_edge_neighbors, edge_count_size);
      ensure_capacity(lammps_angular_edge_x12, edge_count_size);
      ensure_capacity(lammps_angular_edge_y12, edge_count_size);
      ensure_capacity(lammps_angular_edge_z12, edge_count_size);
      ensure_capacity(lammps_angular_edge_d12, edge_count_size);
      ensure_capacity(lammps_angular_edge_gn, coefficient_count);
      ensure_capacity(lammps_angular_edge_gnp, coefficient_count);

      angular_view.num_centers = center_count;
      angular_view.n_max_angular_plus_1 = n_max_angular_plus_1;
      angular_view.offsets = lammps_radial_edge_offsets.data();
      angular_view.counts = lammps_angular_edge_counts.data();
      angular_view.neighbors = lammps_angular_edge_neighbors.data();
      angular_view.x12 = lammps_angular_edge_x12.data();
      angular_view.y12 = lammps_angular_edge_y12.data();
      angular_view.z12 = lammps_angular_edge_z12.data();
      angular_view.d12 = lammps_angular_edge_d12.data();
      angular_view.gn = lammps_angular_edge_gn.data();
      angular_view.gnp = lammps_angular_edge_gnp.data();
    }
  };

#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
  prepare_table_for_lammps(inum, ilist, NN, NL, type, type_map);
#endif

  if (!spin_layout) {
    spin_layout = std::make_shared<nep_adapters::spin_density::Layout>(
      paramb.spin_compress, paramb.spin_l_max, paramb.spin_order, paramb.spin_soc);
  }

  int atom_capacity = center_capacity;
  if (num_threads <= 1) {
    // Bound single-thread spin edge caches (~1.8 MiB) by processing centers in neighbor-budget
    // chunks, while building per-atom spin primitives once up front for all touched atoms.
    constexpr int kSingleThreadChunkEdgeBudget = 8192;
    int max_touched_row = -1;
    for (int ii = 0; ii < inum; ++ii) {
      const int n1 = ilist[ii];
      if (n1 > max_touched_row) {
        max_touched_row = n1;
      }
      const int nn = NN[n1];
      const int* nl = NL[n1];
      for (int jj = 0; jj < nn; ++jj) {
        if (nl[jj] > max_touched_row) {
          max_touched_row = nl[jj];
        }
      }
    }
    atom_capacity = std::max(center_capacity, max_touched_row + 1);
    lammps_spin_types.resize(static_cast<std::size_t>(atom_capacity));
    lammps_spin_spins_aos.resize(static_cast<std::size_t>(atom_capacity) * 3);

    LammpsThreadLocalScratchView empty_scratch;
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    bool table_rebuilt = false;
#endif
    for (int chunk_begin = 0; chunk_begin < inum; ) {
      int chunk_end = chunk_begin;
      int chunk_edges = 0;
      while (chunk_end < inum) {
        const int nn = NN[ilist[chunk_end]];
        if (chunk_end > chunk_begin && chunk_edges + nn > kSingleThreadChunkEdgeBudget) {
          break;
        }
        chunk_edges += nn;
        ++chunk_end;
      }
      const int chunk_N = chunk_end - chunk_begin;
      int* chunk_ilist = ilist + chunk_begin;

      ensure_capacity(
        lammps_spin_descriptor, static_cast<std::size_t>(chunk_N) * annmb.dim);
      LammpsRadialEdgeCacheView chunk_radial_cache;
      LammpsAngularEdgeCacheView chunk_angular_cache;
      bind_edge_caches(chunk_N, chunk_ilist, chunk_radial_cache, chunk_angular_cache);

#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      bool missing_table_pair = false;
      bool* missing_table_pair_ptr = table_rebuilt ? nullptr : &missing_table_pair;
#else
      bool* missing_table_pair_ptr = nullptr;
#endif
      find_descriptor_for_lammps(
        paramb, annmb, center_capacity, chunk_N, chunk_ilist, NN, NL, type, type_map, pos,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
        gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial),
        gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
        Fp.data(), sum_fxyz.data(), total_potential, potential, &chunk_radial_cache,
        &chunk_angular_cache, ann_q_group, ann_hidden, ann_coeff, ann_fp_group,
        nullptr, true, lammps_spin_descriptor.data(), nullptr, missing_table_pair_ptr);
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      if (!table_rebuilt && missing_table_pair) {
        prepare_table_for_lammps(inum, ilist, NN, NL, type, type_map, true);
        table_rebuilt = true;
        find_descriptor_for_lammps(
          paramb, annmb, center_capacity, chunk_N, chunk_ilist, NN, NL, type, type_map, pos,
          gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial),
          gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
          Fp.data(), sum_fxyz.data(), total_potential, potential, &chunk_radial_cache,
          &chunk_angular_cache, ann_q_group, ann_hidden, ann_coeff, ann_fp_group,
          nullptr, true, lammps_spin_descriptor.data(), nullptr, nullptr);
      }
#endif

      const bool fuse_radial_in_spin =
        lammps_radial_edge_cache_active(&chunk_radial_cache) &&
        chunk_radial_cache.num_centers == chunk_N;
      const bool fuse_angular_in_spin =
        lammps_angular_edge_cache_active(&chunk_angular_cache) &&
        chunk_angular_cache.num_centers == chunk_N;

      compute_spin_lammps_centers(
        paramb, annmb, *spin_layout, atom_capacity, chunk_N, chunk_ilist, NN, NL,
        type, type_map, pos, spins,
        lammps_spin_types.data(), lammps_spin_spins_aos.data(), spin_baseline, spin_walls,
        lammps_spin_descriptor.data(), Fp.data(), sum_fxyz.data(),
        fuse_radial_in_spin ? &chunk_radial_cache : nullptr,
        fuse_angular_in_spin ? &chunk_angular_cache : nullptr,
        total_potential, potential,
        force, mforce, total_virial, virial, spin_transfer, &empty_scratch,
        false,
        lammps_spin_primitives, lammps_spin_thread_edges, lammps_spin_thread_scratch,
        lammps_spin_thread_batch8,
        chunk_begin == 0);

      if (!fuse_radial_in_spin) {
        find_force_radial_for_lammps(
          paramb, annmb, nlocal, chunk_N, chunk_ilist, NN, NL, type, type_map, pos, Fp.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
          gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial),
#endif
          &chunk_radial_cache, force, total_virial, virial, nullptr);
      }
      if (!fuse_angular_in_spin) {
        find_force_angular_for_lammps(
          paramb, annmb, nlocal, chunk_N, chunk_ilist, NN, NL, type, type_map, pos, Fp.data(),
          sum_fxyz.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
          gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
          force, total_virial, virial, &chunk_angular_cache, nullptr);
      }
      if (zbl.enabled) {
        find_force_ZBL_for_lammps(
          paramb, zbl, chunk_N, chunk_ilist, NN, NL, type, type_map, pos, force, total_virial,
          virial, total_potential, potential, nullptr);
      }
      chunk_begin = chunk_end;
    }
  } else {
    lammps_spin_descriptor.resize(static_cast<std::size_t>(inum) * annmb.dim);
    LammpsRadialEdgeCacheView lammps_radial_cache;
    LammpsAngularEdgeCacheView lammps_angular_cache;
    bind_edge_caches(inum, ilist, lammps_radial_cache, lammps_angular_cache);

    int max_touched_row = -1;
    bool missing_table_pair = false;
    find_descriptor_for_lammps(
      paramb, annmb, center_capacity, inum, ilist, NN, NL, type, type_map, pos,
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
      gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial), gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
      Fp.data(), sum_fxyz.data(), total_potential, potential, &lammps_radial_cache,
      &lammps_angular_cache, ann_q_group, ann_hidden, ann_coeff, ann_fp_group,
      nullptr, true, lammps_spin_descriptor.data(), &max_touched_row, &missing_table_pair);
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
    if (missing_table_pair) {
      prepare_table_for_lammps(inum, ilist, NN, NL, type, type_map, true);
      find_descriptor_for_lammps(
        paramb, annmb, center_capacity, inum, ilist, NN, NL, type, type_map, pos,
        gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial), gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
        Fp.data(), sum_fxyz.data(), total_potential, potential, &lammps_radial_cache,
        &lammps_angular_cache, ann_q_group, ann_hidden, ann_coeff, ann_fp_group,
        nullptr, true, lammps_spin_descriptor.data(), &max_touched_row, nullptr);
    }
#endif

    atom_capacity = std::max(center_capacity, max_touched_row + 1);
    lammps_spin_types.resize(static_cast<std::size_t>(atom_capacity));
    lammps_spin_spins_aos.resize(static_cast<std::size_t>(atom_capacity) * 3);

    LammpsThreadLocalScratchView lammps_scratch;
    const bool fuse_radial_in_spin =
      lammps_radial_edge_cache_active(&lammps_radial_cache) &&
      lammps_radial_cache.num_centers == inum;
    const bool fuse_angular_in_spin =
      lammps_angular_edge_cache_active(&lammps_angular_cache) &&
      lammps_angular_cache.num_centers == inum;
    const bool fuse_scratch_lifecycle =
      !zbl.enabled && fuse_radial_in_spin && fuse_angular_in_spin;
#if defined(_OPENMP)
    if (num_threads > 1 && inum > 0) {
      int force_rows = max_touched_row + 1;
      bool dense_rows =
        force_rows > 0 &&
        force_rows <= std::max(4096, 8 * std::max(nlocal, inum));
      if (!dense_rows) {
        force_rows = infer_lammps_touched_rows(
          inum, ilist, NN, NL, lammps_touched_rows, lammps_touched_marks,
          lammps_touched_stamp);
        dense_rows =
          static_cast<std::size_t>(force_rows) * 3 <= lammps_touched_rows.size() * 4;
      }
      if (force_rows > 0) {
        const std::size_t force_size = static_cast<std::size_t>(num_threads) * 3 * force_rows;
        const std::size_t total_virial_size =
          static_cast<std::size_t>(num_threads) * kLammpsTotalVirialStride;
        const std::size_t virial_size = static_cast<std::size_t>(num_threads) * 9 * force_rows;
        const std::size_t mforce_size = static_cast<std::size_t>(num_threads) * 3 * force_rows;
        const std::size_t spin_transfer_size =
          static_cast<std::size_t>(num_threads) * 9 * force_rows;
        if (lammps_force_private.size() < force_size) {
          lammps_force_private.resize(force_size);
        }
        if (lammps_total_virial_private.size() < total_virial_size) {
          lammps_total_virial_private.resize(total_virial_size);
        }
        if (virial && lammps_virial_private.size() < virial_size) {
          lammps_virial_private.resize(virial_size);
        }
        if (lammps_mforce_private.size() < mforce_size) {
          lammps_mforce_private.resize(mforce_size);
        }
        if (spin_transfer && lammps_spin_transfer_private.size() < spin_transfer_size) {
          lammps_spin_transfer_private.resize(spin_transfer_size);
        }

        lammps_scratch.force_rows = force_rows;
        lammps_scratch.num_threads = num_threads;
        lammps_scratch.dense_rows = dense_rows;
        lammps_scratch.touched_rows = &lammps_touched_rows;
        lammps_scratch.force_private = lammps_force_private.data();
        lammps_scratch.total_virial_private = lammps_total_virial_private.data();
        lammps_scratch.virial_private = virial ? lammps_virial_private.data() : nullptr;
        lammps_scratch.mforce_private = lammps_mforce_private.data();
        lammps_scratch.spin_transfer_private = spin_transfer
          ? lammps_spin_transfer_private.data()
          : nullptr;
        if (!fuse_scratch_lifecycle) {
          zero_lammps_thread_local_scratch(lammps_scratch, virial != nullptr);
        }
      }
    }
#endif

    compute_spin_lammps_centers(
      paramb, annmb, *spin_layout, atom_capacity, inum, ilist, NN, NL,
      type, type_map, pos, spins,
      lammps_spin_types.data(), lammps_spin_spins_aos.data(), spin_baseline, spin_walls,
      lammps_spin_descriptor.data(), Fp.data(), sum_fxyz.data(),
      fuse_radial_in_spin ? &lammps_radial_cache : nullptr,
      fuse_angular_in_spin ? &lammps_angular_cache : nullptr,
      total_potential, potential,
      force, mforce, total_virial, virial, spin_transfer, &lammps_scratch,
      fuse_scratch_lifecycle,
      lammps_spin_primitives, lammps_spin_thread_edges, lammps_spin_thread_scratch,
      lammps_spin_thread_batch8);

    if (!fuse_radial_in_spin) {
      find_force_radial_for_lammps(
        paramb, annmb, nlocal, inum, ilist, NN, NL, type, type_map, pos, Fp.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
        gn_radial.data(), table_gnp_ptr(gn_radial, paramb.n_max_radial),
#endif
        &lammps_radial_cache, force, total_virial, virial, &lammps_scratch);
    }
    if (!fuse_angular_in_spin) {
      find_force_angular_for_lammps(
        paramb, annmb, nlocal, inum, ilist, NN, NL, type, type_map, pos, Fp.data(),
        sum_fxyz.data(),
#ifdef USE_TABLE_FOR_RADIAL_FUNCTIONS
        gn_angular.data(), table_gnp_ptr(gn_angular, paramb.n_max_angular),
#endif
        force, total_virial, virial, &lammps_angular_cache, &lammps_scratch);
    }
    if (zbl.enabled) {
      find_force_ZBL_for_lammps(
        paramb, zbl, inum, ilist, NN, NL, type, type_map, pos, force, total_virial, virial,
        total_potential, potential, &lammps_scratch);
    }

#if defined(_OPENMP)
    if (lammps_spin_scratch_active(&lammps_scratch) && !fuse_scratch_lifecycle) {
      reduce_lammps_thread_local_force_virial(
        lammps_scratch, force, total_virial, virial, mforce, spin_transfer);
    }
#endif
  }

  const bool spin_dof_all_active =
    paramb.spin_dof_type_active.empty() ||
    std::all_of(
      paramb.spin_dof_type_active.begin(),
      paramb.spin_dof_type_active.end(),
      [](const int value) { return value != 0; });
  if (!spin_dof_all_active && inum > 0) {
    for (int atom = 0; atom < atom_capacity; ++atom) {
      const int atom_type = lammps_spin_types[static_cast<std::size_t>(atom)];
      if (paramb.spin_dof_type_active[static_cast<std::size_t>(atom_type)] == 0) {
        mforce[atom][0] = 0.0;
        mforce[atom][1] = 0.0;
        mforce[atom][2] = 0.0;
      }
    }
  }

  if (phase_timing) {
    NepPhaseTotals& totals = nep_phase_timer_state().lammps;
    ++totals.calls;
    totals.active_atoms += nlocal;
    totals.centers += inum;
    for (int ii = 0; ii < inum; ++ii) {
      totals.neighbors += NN[ilist[ii]];
    }
    totals.spin_setup += spin_phase.setup;
    totals.spin_edges += spin_phase.edges;
    totals.spin_unpack += spin_phase.unpack;
    totals.spin_merge += spin_phase.merge;
    totals.spin_contract += spin_phase.contract;
    totals.spin_chiral += spin_phase.chiral;
    totals.spin_copy += spin_phase.copy;
    totals.spin_ann += spin_phase.ann;
    totals.spin_gradient += spin_phase.gradient_nonchiral + spin_phase.gradient_chiral;
    totals.spin_gradient_nonchiral += spin_phase.gradient_nonchiral;
    totals.spin_gradient_chiral += spin_phase.gradient_chiral;
  }
}

bool NEP::set_dftd3_para_one(
  const std::string& functional_input,
  const std::string& functional_library,
  const double s6,
  const double a1,
  const double s8,
  const double a2)
{
  if (functional_input == functional_library) {
    dftd3.s6 = s6;
    dftd3.a1 = a1;
    dftd3.s8 = s8;
    dftd3.a2 = a2 * dftd3para::Bohr;
    return true;
  }
  return false;
}

void NEP::set_dftd3_para_all(
  const std::string& functional_input,
  const double rc_potential,
  const double rc_coordination_number)
{

  dftd3.rc_radial = rc_potential;
  dftd3.rc_angular = rc_coordination_number;

  std::string functional = functional_input;
  std::transform(functional.begin(), functional.end(), functional.begin(), [](unsigned char c) {
    return std::tolower(c);
  });

  bool valid = false;
  valid = valid || set_dftd3_para_one(functional, "b1b95", 1.000, 0.2092, 1.4507, 5.5545);
  valid = valid || set_dftd3_para_one(functional, "b2gpplyp", 0.560, 0.0000, 0.2597, 6.3332);
  valid = valid || set_dftd3_para_one(functional, "b2plyp", 0.640, 0.3065, 0.9147, 5.0570);
  valid = valid || set_dftd3_para_one(functional, "b3lyp", 1.000, 0.3981, 1.9889, 4.4211);
  valid = valid || set_dftd3_para_one(functional, "b3pw91", 1.000, 0.4312, 2.8524, 4.4693);
  valid = valid || set_dftd3_para_one(functional, "b97d", 1.000, 0.5545, 2.2609, 3.2297);
  valid = valid || set_dftd3_para_one(functional, "bhlyp", 1.000, 0.2793, 1.0354, 4.9615);
  valid = valid || set_dftd3_para_one(functional, "blyp", 1.000, 0.4298, 2.6996, 4.2359);
  valid = valid || set_dftd3_para_one(functional, "bmk", 1.000, 0.1940, 2.0860, 5.9197);
  valid = valid || set_dftd3_para_one(functional, "bop", 1.000, 0.4870, 3.295, 3.5043);
  valid = valid || set_dftd3_para_one(functional, "bp86", 1.000, 0.3946, 3.2822, 4.8516);
  valid = valid || set_dftd3_para_one(functional, "bpbe", 1.000, 0.4567, 4.0728, 4.3908);
  valid = valid || set_dftd3_para_one(functional, "camb3lyp", 1.000, 0.3708, 2.0674, 5.4743);
  valid = valid || set_dftd3_para_one(functional, "dsdblyp", 0.500, 0.0000, 0.2130, 6.0519);
  valid = valid || set_dftd3_para_one(functional, "hcth120", 1.000, 0.3563, 1.0821, 4.3359);
  valid = valid || set_dftd3_para_one(functional, "hf", 1.000, 0.3385, 0.9171, 2.883);
  valid = valid || set_dftd3_para_one(functional, "hse-hjs", 1.000, 0.3830, 2.3100, 5.685);
  valid = valid || set_dftd3_para_one(functional, "lc-wpbe08", 1.000, 0.3919, 1.8541, 5.0897);
  valid = valid || set_dftd3_para_one(functional, "lcwpbe", 1.000, 0.3919, 1.8541, 5.0897);
  valid = valid || set_dftd3_para_one(functional, "m11", 1.000, 0.0000, 2.8112, 10.1389);
  valid = valid || set_dftd3_para_one(functional, "mn12l", 1.000, 0.0000, 2.2674, 9.1494);
  valid = valid || set_dftd3_para_one(functional, "mn12sx", 1.000, 0.0983, 1.1674, 8.0259);
  valid = valid || set_dftd3_para_one(functional, "mpw1b95", 1.000, 0.1955, 1.0508, 6.4177);
  valid = valid || set_dftd3_para_one(functional, "mpwb1k", 1.000, 0.1474, 0.9499, 6.6223);
  valid = valid || set_dftd3_para_one(functional, "mpwlyp", 1.000, 0.4831, 2.0077, 4.5323);
  valid = valid || set_dftd3_para_one(functional, "n12sx", 1.000, 0.3283, 2.4900, 5.7898);
  valid = valid || set_dftd3_para_one(functional, "olyp", 1.000, 0.5299, 2.6205, 2.8065);
  valid = valid || set_dftd3_para_one(functional, "opbe", 1.000, 0.5512, 3.3816, 2.9444);
  valid = valid || set_dftd3_para_one(functional, "otpss", 1.000, 0.4634, 2.7495, 4.3153);
  valid = valid || set_dftd3_para_one(functional, "pbe", 1.000, 0.4289, 0.7875, 4.4407);
  valid = valid || set_dftd3_para_one(functional, "pbe0", 1.000, 0.4145, 1.2177, 4.8593);
  valid = valid || set_dftd3_para_one(functional, "pbe38", 1.000, 0.3995, 1.4623, 5.1405);
  valid = valid || set_dftd3_para_one(functional, "pbesol", 1.000, 0.4466, 2.9491, 6.1742);
  valid = valid || set_dftd3_para_one(functional, "ptpss", 0.750, 0.000, 0.2804, 6.5745);
  valid = valid || set_dftd3_para_one(functional, "pw6b95", 1.000, 0.2076, 0.7257, 6.375);
  valid = valid || set_dftd3_para_one(functional, "pwb6k", 1.000, 0.1805, 0.9383, 7.7627);
  valid = valid || set_dftd3_para_one(functional, "pwpb95", 0.820, 0.0000, 0.2904, 7.3141);
  valid = valid || set_dftd3_para_one(functional, "revpbe", 1.000, 0.5238, 2.3550, 3.5016);
  valid = valid || set_dftd3_para_one(functional, "revpbe0", 1.000, 0.4679, 1.7588, 3.7619);
  valid = valid || set_dftd3_para_one(functional, "revpbe38", 1.000, 0.4309, 1.4760, 3.9446);
  valid = valid || set_dftd3_para_one(functional, "revssb", 1.000, 0.4720, 0.4389, 4.0986);
  valid = valid || set_dftd3_para_one(functional, "rpbe", 1.000, 0.1820, 0.8318, 4.0094);
  valid = valid || set_dftd3_para_one(functional, "rpw86pbe", 1.000, 0.4613, 1.3845, 4.5062);
  valid = valid || set_dftd3_para_one(functional, "scan", 1.000, 0.5380, 0.0000, 5.42);
  valid = valid || set_dftd3_para_one(functional, "sogga11x", 1.000, 0.1330, 1.1426, 5.7381);
  valid = valid || set_dftd3_para_one(functional, "ssb", 1.000, -0.0952, -0.1744, 5.2170);
  valid = valid || set_dftd3_para_one(functional, "tpss", 1.000, 0.4535, 1.9435, 4.4752);
  valid = valid || set_dftd3_para_one(functional, "tpss0", 1.000, 0.3768, 1.2576, 4.5865);
  valid = valid || set_dftd3_para_one(functional, "tpssh", 1.000, 0.4529, 2.2382, 4.6550);
  valid = valid || set_dftd3_para_one(functional, "b2kplyp", 0.64, 0.0000, 0.1521, 7.1916);
  valid = valid || set_dftd3_para_one(functional, "dsd-pbep86", 0.418, 0.0000, 0.0000, 5.6500);
  valid = valid || set_dftd3_para_one(functional, "b97m", 1.0000, -0.0780, 0.1384, 5.5946);
  valid = valid || set_dftd3_para_one(functional, "wb97x", 1.0000, 0.0000, 0.2641, 5.4959);
  valid = valid || set_dftd3_para_one(functional, "wb97m", 1.0000, 0.5660, 0.3908, 3.1280);

  if (!valid) {
    throw std::invalid_argument(
      "The " + functional +
      " functional is not supported for DFT-D3 with BJ damping.");
  }
};
