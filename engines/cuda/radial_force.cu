#include "device_operations.hpp"
#include "structure_dispatch.hpp"
#include "radial_basis_device.cuh"
#include "simulation_box_device.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace nep_adapters::cuda_backend {
namespace {

constexpr float kCoulomb = 14.399645f;
constexpr int kMaxCachedRadialBasisDerivatives = 16;

void check_cuda(cudaError_t status, const char* message) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(message) + ": " + cudaGetErrorString(status));
  }
}

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

struct RadialDerivativeLadder {
  float fc = 0.0f;
  float dfc_dx = 0.0f;
  float radial_shift = 0.0f;
  float x = 0.0f;
  float t_minus_2 = 1.0f;
  float t_minus_1 = 0.0f;
  float u_minus_2 = 1.0f;
  float u_minus_1 = 0.0f;

  __device__ __forceinline__ RadialDerivativeLadder(float cutoff, float r) {
    float r_scaled = 0.0f;
    radial_basis::cutoff_value_and_scaled_derivative(
        cutoff, r, r_scaled, fc, dfc_dx);
    radial_shift = r_scaled - 1.0f;
    x = 2.0f * radial_shift * radial_shift - 1.0f;
    t_minus_1 = x;
    u_minus_1 = 2.0f * x;
  }

  __device__ __forceinline__ float next(int k) {
    if (k == 0) {
      return dfc_dx;
    }
    if (k == 1) {
      const float base = (x + 1.0f) * 0.5f;
      return 2.0f * radial_shift * fc + base * dfc_dx;
    }

    const float t = 2.0f * x * t_minus_1 - t_minus_2;
    t_minus_2 = t_minus_1;
    t_minus_1 = t;
    const float base = (t + 1.0f) * 0.5f;
    float derivative =
        static_cast<float>(k) * u_minus_1 * 2.0f * radial_shift;
    derivative = derivative * fc + base * dfc_dx;

    const float u = 2.0f * x * u_minus_1 - u_minus_2;
    u_minus_2 = u_minus_1;
    u_minus_1 = u;
    return derivative;
  }
};

__device__ __forceinline__ void find_fc_and_fcp_zbl(
    float inner,
    float outer,
    float r,
    float& fc,
    float& fcp) {
  radial_basis::zbl_cutoff_value_and_derivative(inner, outer, r, fc, fcp);
}

__device__ __forceinline__ void add_phi_zbl(
    float a,
    float b,
    float x,
    float& phi,
    float& phip) {
  const float value = a * expf(-b * x);
  phi += value;
  phip -= b * value;
}

__device__ __forceinline__ void find_f_and_fp_zbl(
    float zizj,
    float a_inv,
    float inner,
    float outer,
    float r,
    float rinv,
    float& f,
    float& fp) {
  const float x = r * a_inv;
  f = 0.0f;
  fp = 0.0f;
  add_phi_zbl(0.18175f, 3.1998f, x, f, fp);
  add_phi_zbl(0.50986f, 0.94229f, x, f, fp);
  add_phi_zbl(0.28022f, 0.4029f, x, f, fp);
  add_phi_zbl(0.02817f, 0.20162f, x, f, fp);

  f *= zizj;
  fp *= zizj * a_inv;
  fp = fp * rinv - f * rinv * rinv;
  f *= rinv;

  float fc = 0.0f;
  float fcp = 0.0f;
  find_fc_and_fcp_zbl(inner, outer, r, fc, fcp);
  fp = fp * fc + f * fcp;
  f *= fc;
}

template <bool IncludeZblForce, bool VirialToNeighbor>
__global__ void accumulate_radial_forces(
    int atom_count,
    int atom_stride,
    int num_types,
    int n_max_radial,
    int basis_size_radial,
    int radial_capacity,
    const float* __restrict__ cutoff_radial_pair,
    float zbl_inner,
    float zbl_outer,
    SimulationBox box,
    const int* __restrict__ types,
    const int* __restrict__ atomic_numbers,
    const double* __restrict__ positions_soa3,
    const int* __restrict__ nn_radial,
    const int* __restrict__ nl_radial,
    const float* __restrict__ fp,
    const float* __restrict__ descriptor_coefficients,
    double* __restrict__ force_soa3,
    double* __restrict__ virial_soa9,
    int accumulate_virial) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= atom_count) {
    return;
  }

  const int type1 = types[atom];
  const double x1 = positions_soa3[atom];
  const double y1 = positions_soa3[atom_stride + atom];
  const double z1 = positions_soa3[2 * atom_stride + atom];
  const int radial_basis_count =
      (n_max_radial + 1) * (basis_size_radial + 1);
  float pow_zi = 0.0f;
  float zbl_outer_squared = 0.0f;
  int zi = 0;
  if constexpr (IncludeZblForce) {
    zi = atomic_numbers[type1];
    pow_zi = powf(static_cast<float>(zi), 0.23f);
    zbl_outer_squared = zbl_outer * zbl_outer;
  }

  float s_fx = 0.0f;
  float s_fy = 0.0f;
  float s_fz = 0.0f;
  float s_sxx = 0.0f;
  float s_sxy = 0.0f;
  float s_sxz = 0.0f;
  float s_syx = 0.0f;
  float s_syy = 0.0f;
  float s_syz = 0.0f;
  float s_szx = 0.0f;
  float s_szy = 0.0f;
  float s_szz = 0.0f;

  for (int slot = 0; slot < nn_radial[atom]; ++slot) {
    const int neighbor = nl_radial[atom + atom_stride * slot];
    const int type2 = types[neighbor];
    const float cutoff_radial =
        cutoff_radial_pair[type1 * num_types + type2];
    float x12 = 0.0f;
    float y12 = 0.0f;
    float z12 = 0.0f;
    minimum_image_delta(
        box,
        positions_soa3[neighbor] - x1,
        positions_soa3[atom_stride + neighbor] - y1,
        positions_soa3[2 * atom_stride + neighbor] - z1,
        x12,
        y12,
        z12);
    const float r2 = x12 * x12 + y12 * y12 + z12 * z12;
    const float r = sqrtf(r2);
    if (r <= 0.0f || r >= cutoff_radial) {
      continue;
    }

    float r_scaled = 0.0f;
    float fc = 0.0f;
    float dfc_dx = 0.0f;
    radial_basis::cutoff_value_and_scaled_derivative(
        cutoff_radial, r, r_scaled, fc, dfc_dx);
    float fnp_cache[kMaxCachedRadialBasisDerivatives];
    const bool cache_basis =
        basis_size_radial + 1 <= kMaxCachedRadialBasisDerivatives;
    if (cache_basis) {
      for (int k = 0; k <= basis_size_radial; ++k) {
        float fn = 0.0f;
        float dfn_dx = 0.0f;
        radial_basis::chebyshev_basis_scaled(
            k, r_scaled, fc, dfc_dx, fn, dfn_dx);
        fnp_cache[k] = dfn_dx;
      }
    }
    const float rinv = 1.0f / r;
    float radial_scale12 = 0.0f;
    float radial_scale21 = 0.0f;

    for (int n = 0; n <= n_max_radial; ++n) {
      float gnp12 = 0.0f;
      float gnp21 = 0.0f;
      for (int k = 0; k <= basis_size_radial; ++k) {
        float dfn_dx = 0.0f;
        if (cache_basis) {
          dfn_dx = fnp_cache[k];
        } else {
          float fn = 0.0f;
          radial_basis::chebyshev_basis_scaled(
              k, r_scaled, fc, dfc_dx, fn, dfn_dx);
        }
        const int coefficient_base = n * (basis_size_radial + 1) + k;
        gnp12 += dfn_dx * descriptor_coefficients[
                              (type1 * num_types + type2) * radial_basis_count +
                              coefficient_base];
        gnp21 += dfn_dx * descriptor_coefficients[
                              (type2 * num_types + type1) * radial_basis_count +
                              coefficient_base];
      }
      radial_scale12 += fp[atom + atom_stride * n] * gnp12;
      radial_scale21 += fp[neighbor + atom_stride * n] * gnp21;
    }

    const float scale12 = (radial_scale12 / cutoff_radial) * rinv;
    const float scale21 = (radial_scale21 / cutoff_radial) * rinv;
    float f12x = scale12 * x12;
    float f12y = scale12 * y12;
    float f12z = scale12 * z12;
    float f21x = -scale21 * x12;
    float f21y = -scale21 * y12;
    float f21z = -scale21 * z12;

    s_fx += f12x - f21x;
    s_fy += f12y - f21y;
    s_fz += f12z - f21z;
    if constexpr (IncludeZblForce) {
      if (r2 < zbl_outer_squared) {
        const int zj = atomic_numbers[type2];
        const float a_inv =
            (pow_zi + powf(static_cast<float>(zj), 0.23f)) * 2.134563f;
        const float zizj = kCoulomb * static_cast<float>(zi * zj);
        float zbl_f = 0.0f;
        float zbl_fp = 0.0f;
        find_f_and_fp_zbl(
            zizj,
            a_inv,
            zbl_inner,
            zbl_outer,
            r,
            rinv,
            zbl_f,
            zbl_fp);
        const float zbl_force_scale = zbl_fp * rinv;
        s_fx += x12 * zbl_force_scale;
        s_fy += y12 * zbl_force_scale;
        s_fz += z12 * zbl_force_scale;
      }
    }
    if (accumulate_virial) {
      if constexpr (VirialToNeighbor) {
        atomicAdd(&virial_soa9[neighbor], -static_cast<double>(x12 * f12x));
        atomicAdd(
            &virial_soa9[atom_stride + neighbor],
            -static_cast<double>(y12 * f12y));
        atomicAdd(
            &virial_soa9[2 * atom_stride + neighbor],
            -static_cast<double>(z12 * f12z));
        atomicAdd(
            &virial_soa9[3 * atom_stride + neighbor],
            -static_cast<double>(x12 * f12y));
        atomicAdd(
            &virial_soa9[4 * atom_stride + neighbor],
            -static_cast<double>(x12 * f12z));
        atomicAdd(
            &virial_soa9[5 * atom_stride + neighbor],
            -static_cast<double>(y12 * f12z));
        atomicAdd(
            &virial_soa9[6 * atom_stride + neighbor],
            -static_cast<double>(y12 * f12x));
        atomicAdd(
            &virial_soa9[7 * atom_stride + neighbor],
            -static_cast<double>(z12 * f12x));
        atomicAdd(
            &virial_soa9[8 * atom_stride + neighbor],
            -static_cast<double>(z12 * f12y));
      } else {
      s_sxx += x12 * f21x;
      s_syy += y12 * f21y;
      s_szz += z12 * f21z;
      s_sxy += x12 * f21y;
      s_sxz += x12 * f21z;
      s_syx += y12 * f21x;
      s_syz += y12 * f21z;
      s_szx += z12 * f21x;
      s_szy += z12 * f21y;
      }
    }
  }

  force_soa3[atom] += static_cast<double>(s_fx);
  force_soa3[atom_stride + atom] += static_cast<double>(s_fy);
  force_soa3[2 * atom_stride + atom] += static_cast<double>(s_fz);
  if (!accumulate_virial) {
    return;
  }
  if constexpr (VirialToNeighbor) {
    return;
  }
  virial_soa9[atom] += static_cast<double>(s_sxx);
  virial_soa9[atom_stride + atom] += static_cast<double>(s_syy);
  virial_soa9[2 * atom_stride + atom] += static_cast<double>(s_szz);
  virial_soa9[3 * atom_stride + atom] += static_cast<double>(s_sxy);
  virial_soa9[4 * atom_stride + atom] += static_cast<double>(s_sxz);
  virial_soa9[5 * atom_stride + atom] += static_cast<double>(s_syz);
  virial_soa9[6 * atom_stride + atom] += static_cast<double>(s_syx);
  virial_soa9[7 * atom_stride + atom] += static_cast<double>(s_szx);
  virial_soa9[8 * atom_stride + atom] += static_cast<double>(s_szy);
}

__device__ __forceinline__ void add_bec_edge(
    int atom,
    int neighbor,
    int atom_stride,
    float x12,
    float y12,
    float z12,
    float fx,
    float fy,
    float fz,
    double* bec_soa9) {
  const double values[9] = {
      0.5 * static_cast<double>(x12 * fx),
      0.5 * static_cast<double>(x12 * fy),
      0.5 * static_cast<double>(x12 * fz),
      0.5 * static_cast<double>(y12 * fx),
      0.5 * static_cast<double>(y12 * fy),
      0.5 * static_cast<double>(y12 * fz),
      0.5 * static_cast<double>(z12 * fx),
      0.5 * static_cast<double>(z12 * fy),
      0.5 * static_cast<double>(z12 * fz)};
#pragma unroll
  for (int component = 0; component < 9; ++component) {
    atomicAdd(&bec_soa9[component * atom_stride + atom], values[component]);
    atomicAdd(&bec_soa9[component * atom_stride + neighbor], -values[component]);
  }
}

__global__ void accumulate_qnep_radial_bec(
    int atom_count,
    int atom_stride,
    int num_types,
    int n_max_radial,
    int basis_size_radial,
    const float* __restrict__ cutoff_radial_pair,
    SimulationBox box,
    const int* __restrict__ types,
    const double* __restrict__ positions_soa3,
    const int* __restrict__ nn_radial,
    const int* __restrict__ nl_radial,
    const float* __restrict__ charge_derivative,
    const float* __restrict__ descriptor_coefficients,
    double* __restrict__ bec_soa9) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= atom_count) {
    return;
  }
  const int type1 = types[atom];
  const double x1 = positions_soa3[atom];
  const double y1 = positions_soa3[atom_stride + atom];
  const double z1 = positions_soa3[2 * atom_stride + atom];
  const int radial_basis_count =
      (n_max_radial + 1) * (basis_size_radial + 1);
  for (int slot = 0; slot < nn_radial[atom]; ++slot) {
    const int neighbor = nl_radial[atom + atom_stride * slot];
    const int type2 = types[neighbor];
    const float cutoff_radial =
        cutoff_radial_pair[type1 * num_types + type2];
    float x12 = 0.0f;
    float y12 = 0.0f;
    float z12 = 0.0f;
    minimum_image_delta(
        box,
        positions_soa3[neighbor] - x1,
        positions_soa3[atom_stride + neighbor] - y1,
        positions_soa3[2 * atom_stride + neighbor] - z1,
        x12,
        y12,
        z12);
    const float r = sqrtf(x12 * x12 + y12 * y12 + z12 * z12);
    if (r <= 0.0f || r >= cutoff_radial) {
      continue;
    }
    float r_scaled = 0.0f;
    float fc = 0.0f;
    float dfc_dx = 0.0f;
    radial_basis::cutoff_value_and_scaled_derivative(
        cutoff_radial, r, r_scaled, fc, dfc_dx);
    const float rinv = 1.0f / r;
    float radial_scale = 0.0f;
    for (int n = 0; n <= n_max_radial; ++n) {
      float gnp = 0.0f;
      for (int k = 0; k <= basis_size_radial; ++k) {
        float fn = 0.0f;
        float dfn_dx = 0.0f;
        radial_basis::chebyshev_basis_scaled(
            k, r_scaled, fc, dfc_dx, fn, dfn_dx);
        const int coefficient = n * (basis_size_radial + 1) + k;
        gnp += dfn_dx * descriptor_coefficients[
            (type1 * num_types + type2) * radial_basis_count + coefficient];
      }
      radial_scale += charge_derivative[atom + atom_stride * n] * gnp;
    }
    const float scale = (radial_scale / cutoff_radial) * rinv;
    const float fx = scale * x12;
    const float fy = scale * y12;
    const float fz = scale * z12;
    add_bec_edge(
        atom, neighbor, atom_stride, x12, y12, z12, fx, fy, fz, bec_soa9);
  }
}

constexpr int kRadialSubwarpEdges = 4;
constexpr int kRadialSubwarpAtomsPerWarp = 8;
constexpr int kRadialSubwarpWarpsPerBlock = 4;
constexpr int kRadialSubwarpBlockSize = kRadialSubwarpWarpsPerBlock * 32;
constexpr int kRadialSubwarpAtomsPerBlock =
    kRadialSubwarpWarpsPerBlock * kRadialSubwarpAtomsPerWarp;

__device__ __forceinline__ float radial_subwarp4_sum(unsigned mask, float val) {
  val += __shfl_down_sync(mask, val, 16);
  val += __shfl_down_sync(mask, val, 8);
  return val;
}

template <bool IncludeZbl, VirialTarget Output, class Tile>
__global__ void accumulate_lammps_radial_forces(
    int atom_count,
    int atom_stride,
    int num_types,
    int n_max_radial,
    int basis_size_radial,
    const float* __restrict__ cutoff_radial_pair,
    float zbl_inner,
    float zbl_outer,
    SimulationBox box,
    const int* __restrict__ types,
    const int* __restrict__ atomic_numbers,
    const double* __restrict__ positions_soa3,
    const int* __restrict__ nn_radial,
    const int* __restrict__ nl_radial,
    const float* __restrict__ fp,
    const float* __restrict__ descriptor_coefficients,
    double* __restrict__ potential,
    float* __restrict__ virial_float_soa9,
    double* __restrict__ force_soa3,
    double* __restrict__ virial_soa9) {
  constexpr bool to_neighbor = Output == VirialTarget::neighbor_atom;
  constexpr bool per_atom = Output == VirialTarget::center_and_neighbor_float_sink;
  constexpr bool to_center = Output == VirialTarget::center_atom || per_atom;
  constexpr int kNRadCap = Tile::orders;
  constexpr int kBasisCap = Tile::basis;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  // 8 consecutive atoms across lanes 0..7 => exact 32-byte sector coalescing.
  const int atom_in_warp = lane & 7;
  const int edge_lane = lane >> 3;
  const int atom =
      blockIdx.x * kRadialSubwarpAtomsPerBlock +
      warp * kRadialSubwarpAtomsPerWarp + atom_in_warp;
  const unsigned subwarp_mask = __ballot_sync(0xffffffffu, atom < atom_count);

  if (atom >= atom_count) {
    return;
  }

  const int type1 = types[atom];
  const double x1 = positions_soa3[atom];
  const double y1 = positions_soa3[atom_stride + atom];
  const double z1 = positions_soa3[2 * atom_stride + atom];
  const int n_rad_count = n_max_radial + 1;
  const int basis_count = basis_size_radial + 1;
  const int radial_basis_count = n_rad_count * basis_count;
  const int radial_count = nn_radial[atom];

  float fp_center[kNRadCap];
#pragma unroll
  for (int n = 0; n < kNRadCap; ++n) {
    if (n < n_rad_count) {
      fp_center[n] = fp[atom + atom_stride * n];
    } else {
      fp_center[n] = 0.0f;
    }
  }
  float radial_pull[kBasisCap];
#pragma unroll
  for (int k = 0; k < kBasisCap; ++k) {
    radial_pull[k] = 0.0f;
  }
  int pull_type = -1;

  int zi = 0;
  float pow_zi = 0.0f;
  bool zbl_center_initialized = false;
  float s_pe = 0.0f;
  const float zbl_outer_squared = zbl_outer * zbl_outer;

  float s_fx = 0.0f;
  float s_fy = 0.0f;
  float s_fz = 0.0f;
  float virial[9] = {};

  for (int slot = edge_lane; slot < radial_count; slot += kRadialSubwarpEdges) {
    const int pair_offset = atom + atom_stride * slot;
    const int neighbor = nl_radial[pair_offset];
    const int type2 = types[neighbor];
    const float cutoff_radial = cutoff_radial_pair[type1 * num_types + type2];
    if (type2 != pull_type) {
#pragma unroll
      for (int k = 0; k < kBasisCap; ++k) {
        radial_pull[k] = 0.0f;
      }
      const int coefficient_base =
          (type1 * num_types + type2) * radial_basis_count;
#pragma unroll
      for (int n = 0; n < kNRadCap; ++n) {
        if (n < n_rad_count) {
          const float center_pull = fp_center[n];
          const int coefficient_row = coefficient_base + n * basis_count;
#pragma unroll
          for (int k = 0; k < kBasisCap; ++k) {
            if (k < basis_count) {
              radial_pull[k] +=
                  center_pull * descriptor_coefficients[coefficient_row + k];
            }
          }
        }
      }
      pull_type = type2;
    }

    float x12 = 0.0f;
    float y12 = 0.0f;
    float z12 = 0.0f;
    minimum_image_delta(
        box,
        positions_soa3[neighbor] - x1,
        positions_soa3[atom_stride + neighbor] - y1,
        positions_soa3[2 * atom_stride + neighbor] - z1,
        x12,
        y12,
        z12);
    const float r2 = x12 * x12 + y12 * y12 + z12 * z12;
    const float r = sqrtf(r2);
    if (r <= 0.0f || r >= cutoff_radial) {
      continue;
    }

    const float rinv = 1.0f / r;
    RadialDerivativeLadder ladder(cutoff_radial, r);
    float radial_scale = 0.0f;
#pragma unroll
    for (int k = 0; k < kBasisCap; ++k) {
      if (k < basis_count) {
        radial_scale += ladder.next(k) * radial_pull[k];
      }
    }
    radial_scale = (radial_scale / cutoff_radial) * rinv;
    const float f12x = radial_scale * x12;
    const float f12y = radial_scale * y12;
    const float f12z = radial_scale * z12;

    s_fx += f12x;
    s_fy += f12y;
    s_fz += f12z;
    atomicAdd(&force_soa3[neighbor], -static_cast<double>(f12x));
    atomicAdd(
        &force_soa3[atom_stride + neighbor],
        -static_cast<double>(f12y));
    atomicAdd(
        &force_soa3[2 * atom_stride + neighbor],
        -static_cast<double>(f12z));

    // LAMMPS can request both center totals and neighbor-resolved stress.
    const auto add_virial = [&](float fx, float fy, float fz) {
      if constexpr (per_atom) {
        atomic_add_per_atom_virial_float(
            atom_stride, neighbor, x12, y12, z12, fx, fy, fz, virial_float_soa9);
      }
      if constexpr (to_neighbor) {
        atomic_add_per_atom_virial_double(
            atom_stride, neighbor, x12, y12, z12, fx, fy, fz, virial_soa9);
      }
      if constexpr (to_center) {
        virial[0] -= x12 * fx;
        virial[1] -= y12 * fy;
        virial[2] -= z12 * fz;
        virial[3] -= x12 * fy;
        virial[4] -= x12 * fz;
        virial[5] -= y12 * fz;
        virial[6] -= y12 * fx;
        virial[7] -= z12 * fx;
        virial[8] -= z12 * fy;
      }
    };
    add_virial(f12x, f12y, f12z);
    if constexpr (IncludeZbl) {
      if (r2 < zbl_outer_squared) {
        if (!zbl_center_initialized) {
          zi = atomic_numbers[type1];
          pow_zi = powf(static_cast<float>(zi), 0.23f);
          zbl_center_initialized = true;
        }
        const int zj = atomic_numbers[type2];
        const float a_inv =
            (pow_zi + powf(static_cast<float>(zj), 0.23f)) * 2.134563f;
        const float zizj = kCoulomb * static_cast<float>(zi * zj);
        float zbl_f = 0.0f;
        float zbl_fp = 0.0f;
        find_f_and_fp_zbl(
            zizj,
            a_inv,
            zbl_inner,
            zbl_outer,
            r,
            rinv,
            zbl_f,
            zbl_fp);
        const float zbl_force_scale = 0.5f * zbl_fp * rinv;
        const float zx = x12 * zbl_force_scale;
        const float zy = y12 * zbl_force_scale;
        const float zz = z12 * zbl_force_scale;
        s_fx += 2.0f * zx;
        s_fy += 2.0f * zy;
        s_fz += 2.0f * zz;
        if (potential) s_pe += 0.5f * zbl_f;
        add_virial(zx, zy, zz);
      }
    }
  }

  s_fx = radial_subwarp4_sum(subwarp_mask, s_fx);
  s_fy = radial_subwarp4_sum(subwarp_mask, s_fy);
  s_fz = radial_subwarp4_sum(subwarp_mask, s_fz);
  if (IncludeZbl && potential) {
    s_pe = radial_subwarp4_sum(subwarp_mask, s_pe);
  }
  if constexpr (to_center) {
#pragma unroll
    for (int c = 0; c < 9; ++c) {
      virial[c] = radial_subwarp4_sum(subwarp_mask, virial[c]);
    }
  }

  if (edge_lane == 0) {
    atomicAdd(&force_soa3[atom], static_cast<double>(s_fx));
    atomicAdd(&force_soa3[atom_stride + atom], static_cast<double>(s_fy));
    atomicAdd(&force_soa3[2 * atom_stride + atom], static_cast<double>(s_fz));
    if (IncludeZbl && potential) {
      potential[atom] += static_cast<double>(s_pe);
    }
    if constexpr (to_center) {
#pragma unroll
      for (int c = 0; c < 9; ++c) {
        virial_soa9[c * atom_stride + atom] += static_cast<double>(virial[c]);
      }
    }
  }
}

template <bool VirialToNeighbor>
__global__ void accumulate_radial_forces_batched(
    int atom_count,
    int atom_stride,
    int num_types,
    int n_max_radial,
    int basis_size_radial,
    int radial_capacity,
    const float* __restrict__ cutoff_radial_pair,
    const int* __restrict__ atom_to_structure,
    const double* __restrict__ boxes_row_major9,
    const double* __restrict__ box_inverse_row_major9,
    const int* __restrict__ pbc_flags3,
    const int* __restrict__ types,
    const double* __restrict__ positions_soa3,
    const int* __restrict__ nn_radial,
    const int* __restrict__ nl_radial,
    const float* __restrict__ fp,
    const float* __restrict__ descriptor_coefficients,
    double* __restrict__ force_soa3,
    double* __restrict__ virial_soa9) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= atom_count) {
    return;
  }

  const SimulationBox box = load_structure_box(
      atom_to_structure[atom],
      boxes_row_major9,
      box_inverse_row_major9,
      pbc_flags3);
  const int type1 = types[atom];
  const double x1 = positions_soa3[atom];
  const double y1 = positions_soa3[atom_stride + atom];
  const double z1 = positions_soa3[2 * atom_stride + atom];
  const int type_pairs = num_types * num_types;

  float s_fx = 0.0f;
  float s_fy = 0.0f;
  float s_fz = 0.0f;
  float s_sxx = 0.0f;
  float s_sxy = 0.0f;
  float s_sxz = 0.0f;
  float s_syx = 0.0f;
  float s_syy = 0.0f;
  float s_syz = 0.0f;
  float s_szx = 0.0f;
  float s_szy = 0.0f;
  float s_szz = 0.0f;

  for (int slot = 0; slot < nn_radial[atom]; ++slot) {
    const int neighbor = nl_radial[atom + atom_stride * slot];
    const int type2 = types[neighbor];
    const float cutoff_radial =
        cutoff_radial_pair[type1 * num_types + type2];
    float x12 = 0.0f;
    float y12 = 0.0f;
    float z12 = 0.0f;
    minimum_image_delta(
        box,
        positions_soa3[neighbor] - x1,
        positions_soa3[atom_stride + neighbor] - y1,
        positions_soa3[2 * atom_stride + neighbor] - z1,
        x12,
        y12,
        z12);
    const float r = sqrtf(x12 * x12 + y12 * y12 + z12 * z12);
    if (r <= 0.0f || r >= cutoff_radial) {
      continue;
    }

    float r_scaled = 0.0f;
    float fc = 0.0f;
    float dfc_dx = 0.0f;
    radial_basis::cutoff_value_and_scaled_derivative(
        cutoff_radial, r, r_scaled, fc, dfc_dx);
    const float rinv = 1.0f / r;
    float radial_scale12 = 0.0f;
    float radial_scale21 = 0.0f;

    for (int n = 0; n <= n_max_radial; ++n) {
      float gnp12 = 0.0f;
      float gnp21 = 0.0f;
      for (int k = 0; k <= basis_size_radial; ++k) {
        float fn = 0.0f;
        float dfn_dx = 0.0f;
        radial_basis::chebyshev_basis_scaled(
            k, r_scaled, fc, dfc_dx, fn, dfn_dx);
        const int coefficient_base =
            (n * (basis_size_radial + 1) + k) * type_pairs;
        gnp12 += dfn_dx * descriptor_coefficients[
                              coefficient_base + type1 * num_types + type2];
        gnp21 += dfn_dx * descriptor_coefficients[
                              coefficient_base + type2 * num_types + type1];
      }
      radial_scale12 += fp[atom + atom_stride * n] * gnp12;
      radial_scale21 += fp[neighbor + atom_stride * n] * gnp21;
    }

    const float scale12 = (radial_scale12 / cutoff_radial) * rinv;
    const float scale21 = (radial_scale21 / cutoff_radial) * rinv;
    const float f12x = scale12 * x12;
    const float f12y = scale12 * y12;
    const float f12z = scale12 * z12;
    const float f21x = -scale21 * x12;
    const float f21y = -scale21 * y12;
    const float f21z = -scale21 * z12;

    s_fx += f12x - f21x;
    s_fy += f12y - f21y;
    s_fz += f12z - f21z;
    if constexpr (VirialToNeighbor) {
      atomicAdd(&virial_soa9[neighbor], -static_cast<double>(x12 * f12x));
      atomicAdd(
          &virial_soa9[atom_stride + neighbor],
          -static_cast<double>(y12 * f12y));
      atomicAdd(
          &virial_soa9[2 * atom_stride + neighbor],
          -static_cast<double>(z12 * f12z));
      atomicAdd(
          &virial_soa9[3 * atom_stride + neighbor],
          -static_cast<double>(x12 * f12y));
      atomicAdd(
          &virial_soa9[4 * atom_stride + neighbor],
          -static_cast<double>(x12 * f12z));
      atomicAdd(
          &virial_soa9[5 * atom_stride + neighbor],
          -static_cast<double>(y12 * f12z));
      atomicAdd(
          &virial_soa9[6 * atom_stride + neighbor],
          -static_cast<double>(y12 * f12x));
      atomicAdd(
          &virial_soa9[7 * atom_stride + neighbor],
          -static_cast<double>(z12 * f12x));
      atomicAdd(
          &virial_soa9[8 * atom_stride + neighbor],
          -static_cast<double>(z12 * f12y));
    } else {
      s_sxx += x12 * f21x;
      s_syy += y12 * f21y;
      s_szz += z12 * f21z;
      s_sxy += x12 * f21y;
      s_sxz += x12 * f21z;
      s_syx += y12 * f21x;
      s_syz += y12 * f21z;
      s_szx += z12 * f21x;
      s_szy += z12 * f21y;
    }
  }

  force_soa3[atom] += static_cast<double>(s_fx);
  force_soa3[atom_stride + atom] += static_cast<double>(s_fy);
  force_soa3[2 * atom_stride + atom] += static_cast<double>(s_fz);
  if constexpr (VirialToNeighbor) {
    return;
  }
  virial_soa9[atom] += static_cast<double>(s_sxx);
  virial_soa9[atom_stride + atom] += static_cast<double>(s_syy);
  virial_soa9[2 * atom_stride + atom] += static_cast<double>(s_szz);
  virial_soa9[3 * atom_stride + atom] += static_cast<double>(s_sxy);
  virial_soa9[4 * atom_stride + atom] += static_cast<double>(s_sxz);
  virial_soa9[5 * atom_stride + atom] += static_cast<double>(s_syz);
  virial_soa9[6 * atom_stride + atom] += static_cast<double>(s_syx);
  virial_soa9[7 * atom_stride + atom] += static_cast<double>(s_szx);
  virial_soa9[8 * atom_stride + atom] += static_cast<double>(s_szy);
}

}  // namespace

void accumulate_radial_forces_on_device(
    const ModelProtocol& protocol,
    int atom_count,
    const SimulationBox& box,
    const DeviceModel& model,
    DeviceWorkspace& workspace,
    VirialTarget virial_target,
    bool clear_outputs) {
  require(
      virial_target != VirialTarget::center_and_neighbor_float_sink,
      "internal radial forces do not support the float virial sink");
  const bool accumulate_virial = accumulates_virial(virial_target);
  const bool virial_to_neighbor =
      virial_target == VirialTarget::neighbor_atom;
  require(atom_count >= 0, "atom_count must be non-negative");
  require(protocol.num_types > 0, "num_types must be positive");
  require(protocol.n_max_radial >= 0, "n_max_radial must be non-negative");
  require(protocol.basis_size_radial >= 0, "basis_size_radial must be non-negative");
  require(protocol.cutoff_radial > 0.0, "radial cutoff must be positive");

  const DeviceModelView model_view = model.view();
  const DeviceWorkspaceView view = workspace.view();
  require(static_cast<std::size_t>(atom_count) <= view.atom_capacity,
          "atom_count exceeds workspace atom capacity");
  require(view.types != nullptr, "workspace missing atom types");
  require(view.positions_soa3 != nullptr, "workspace missing positions");
  require(view.nn_radial != nullptr, "workspace missing radial counts");
  require(
      view.nl_radial_slot_major != nullptr,
      "workspace missing radial neighbors");
  require(view.fp != nullptr, "workspace missing descriptor derivatives");
  require(view.force_soa3 != nullptr, "workspace missing force output");
  if (accumulate_virial) {
    require(view.virial_soa9 != nullptr, "workspace missing virial output");
  }
  require(model_view.descriptor_coefficients != nullptr,
          "model missing descriptor coefficients");
  require(model_view.descriptor_coefficients_type_pair_major != nullptr,
          "model missing type-pair-major descriptor coefficients");

  if (clear_outputs) {
    check_cuda(
        cudaMemset(
            view.force_soa3,
            0,
            view.atom_capacity * 3 * sizeof(double)),
        "clear force output");
  }
  if (accumulate_virial && clear_outputs) {
    check_cuda(
        cudaMemset(
            view.virial_soa9,
            0,
            view.atom_capacity * 9 * sizeof(double)),
        "clear virial output");
  }

  const int threads = 32;
  const int blocks = (atom_count + threads - 1) / threads;
  if (blocks > 0) {
    if (virial_to_neighbor) {
      accumulate_radial_forces<false, true><<<blocks, threads>>>(
        atom_count,
        static_cast<int>(view.atom_capacity),
        protocol.num_types,
        protocol.n_max_radial,
        protocol.basis_size_radial,
        protocol.neighbor_capacity_radial,
        model_view.cutoff_radial_pair,
        0.0f,
        0.0f,
        box,
        view.types,
        nullptr,
        view.positions_soa3,
        view.nn_radial,
        view.nl_radial_slot_major,
        view.fp,
        model_view.descriptor_coefficients_type_pair_major,
        view.force_soa3,
        view.virial_soa9,
        accumulate_virial ? 1 : 0);
    } else {
      accumulate_radial_forces<false, false><<<blocks, threads>>>(
          atom_count,
          static_cast<int>(view.atom_capacity),
          protocol.num_types,
          protocol.n_max_radial,
          protocol.basis_size_radial,
          protocol.neighbor_capacity_radial,
          model_view.cutoff_radial_pair,
          0.0f,
          0.0f,
          box,
          view.types,
          nullptr,
          view.positions_soa3,
          view.nn_radial,
          view.nl_radial_slot_major,
          view.fp,
          model_view.descriptor_coefficients_type_pair_major,
          view.force_soa3,
          view.virial_soa9,
          accumulate_virial ? 1 : 0);
    }
  }
  check_cuda(cudaGetLastError(), "accumulate radial forces kernel launch failed");
}

void accumulate_qnep_radial_bec_on_device(
    const ModelProtocol& protocol,
    int atom_count,
    const SimulationBox& box,
    const DeviceModel& model,
    DeviceWorkspace& workspace) {
  require(protocol.charge_mode > 0, "qNEP BEC requires a charge model");
  const DeviceModelView model_view = model.view();
  const DeviceWorkspaceView view = workspace.view();
  require(view.bec_soa9 != nullptr, "workspace missing BEC output");
  require(view.charge_derivative != nullptr,
          "workspace missing charge derivative cache");
  require(model_view.descriptor_coefficients_type_pair_major != nullptr,
          "model missing type-pair-major descriptor coefficients");
  const int threads = 32;
  const int blocks = (atom_count + threads - 1) / threads;
  if (blocks > 0) {
    accumulate_qnep_radial_bec<<<blocks, threads>>>(
        atom_count,
        static_cast<int>(view.atom_capacity),
        protocol.num_types,
        protocol.n_max_radial,
        protocol.basis_size_radial,
        model_view.cutoff_radial_pair,
        box,
        view.types,
        view.positions_soa3,
        view.nn_radial,
        view.nl_radial_slot_major,
        view.charge_derivative,
        model_view.descriptor_coefficients_type_pair_major,
        view.bec_soa9);
  }
  check_cuda(cudaGetLastError(), "accumulate qNEP radial BEC kernel failed");
}

void accumulate_lammps_radial_forces_on_device(
    const ModelProtocol& protocol,
    int atom_count,
    const SimulationBox& box,
    const DeviceModel& model,
    DeviceWorkspace& workspace,
    VirialTarget virial_target,
    bool include_zbl,
    bool accumulate_zbl_energy,
    cudaStream_t stream) {
  const bool accumulate_virial = accumulates_virial(virial_target);
  require(atom_count >= 0, "atom_count must be non-negative");
  require(protocol.num_types > 0, "num_types must be positive");
  require(protocol.n_max_radial >= 0, "n_max_radial must be non-negative");
  require(protocol.basis_size_radial >= 0, "basis_size_radial must be non-negative");
  require(protocol.cutoff_radial > 0.0, "radial cutoff must be positive");
  if (include_zbl) {
    require(!protocol.flexible_zbl, "flexible ZBL is not supported yet");
    require(protocol.zbl_inner >= 0.0, "ZBL inner cutoff must be non-negative");
    require(protocol.zbl_outer > protocol.zbl_inner,
            "ZBL outer cutoff must exceed inner");
    require(protocol.zbl_outer <= protocol.cutoff_radial,
            "fused LAMMPS radial/ZBL kernel reuses the radial neighbor list");
  }

  const DeviceModelView model_view = model.view();
  const DeviceWorkspaceView view = workspace.view();
  require(static_cast<std::size_t>(atom_count) <= view.atom_capacity,
          "atom_count exceeds workspace atom capacity");
  require(view.types != nullptr, "workspace missing atom types");
  require(view.positions_soa3 != nullptr, "workspace missing positions");
  require(view.nn_radial != nullptr, "workspace missing radial counts");
  require(view.nl_radial_slot_major != nullptr, "workspace missing radial neighbors");
  require(view.fp != nullptr, "workspace missing descriptor derivatives");
  require(view.force_soa3 != nullptr, "workspace missing force output");
  if (accumulate_virial) {
    require(view.virial_soa9 != nullptr, "workspace missing virial output");
  }
  if (virial_target == VirialTarget::center_and_neighbor_float_sink) {
    require(view.per_atom_virial_float_soa9 != nullptr,
            "workspace missing per-atom virial sink");
  }
  require(model_view.descriptor_coefficients_type_pair_major != nullptr,
          "model missing type-pair-major descriptor coefficients");
  if (include_zbl) {
    require(model_view.atomic_numbers != nullptr, "model missing atomic numbers");
    require(model_view.atomic_numbers_count >=
                static_cast<std::size_t>(protocol.num_types),
            "model atomic number buffer is too small");
    if (accumulate_zbl_energy) {
      require(view.potential != nullptr, "workspace missing potential output");
    }
  }

  if (atom_count == 0) {
    return;
  }
  const int blocks =
      (atom_count + kRadialSubwarpAtomsPerBlock - 1) / kRadialSubwarpAtomsPerBlock;
  const auto launch = [&](auto zbl, auto output, auto tile) {
    accumulate_lammps_radial_forces<
        decltype(zbl)::value, decltype(output)::value, decltype(tile)>
        <<<blocks, kRadialSubwarpBlockSize, 0, stream>>>(
            atom_count, static_cast<int>(view.atom_capacity), protocol.num_types,
            protocol.n_max_radial, protocol.basis_size_radial, model_view.cutoff_radial_pair,
            static_cast<float>(protocol.zbl_inner), static_cast<float>(protocol.zbl_outer),
            box, view.types, include_zbl ? model_view.atomic_numbers : nullptr,
            view.positions_soa3, view.nn_radial, view.nl_radial_slot_major, view.fp,
            model_view.descriptor_coefficients_type_pair_major,
            include_zbl && accumulate_zbl_energy ? view.potential : nullptr,
            view.per_atom_virial_float_soa9, view.force_soa3, view.virial_soa9);
  };
  dispatch_virial_target(virial_target, [&](auto output) {
    structure::dispatch_radial(protocol, [&](auto tile) {
      if (include_zbl) {
        launch(std::true_type{}, output, tile);
      } else {
        launch(std::false_type{}, output, tile);
      }
    });
  });
  check_cuda(cudaGetLastError(), "accumulate LAMMPS radial forces kernel launch failed");
}

void accumulate_radial_and_zbl_forces_on_device(
    const ModelProtocol& protocol,
    int atom_count,
    const SimulationBox& box,
    const DeviceModel& model,
    DeviceWorkspace& workspace) {
  require(atom_count >= 0, "atom_count must be non-negative");
  require(protocol.num_types > 0, "num_types must be positive");
  require(protocol.n_max_radial >= 0, "n_max_radial must be non-negative");
  require(protocol.basis_size_radial >= 0, "basis_size_radial must be non-negative");
  require(protocol.cutoff_radial > 0.0, "radial cutoff must be positive");
  require(protocol.has_zbl, "fused radial/ZBL force kernel requires ZBL");
  require(!protocol.flexible_zbl, "flexible ZBL is not supported yet");
  require(protocol.zbl_inner >= 0.0, "ZBL inner cutoff must be non-negative");
  require(protocol.zbl_outer > protocol.zbl_inner, "ZBL outer cutoff must exceed inner");
  require(protocol.zbl_outer <= protocol.cutoff_radial,
          "fused radial/ZBL force kernel reuses the radial neighbor list");

  const DeviceModelView model_view = model.view();
  const DeviceWorkspaceView view = workspace.view();
  require(static_cast<std::size_t>(atom_count) <= view.atom_capacity,
          "atom_count exceeds workspace atom capacity");
  require(model_view.atomic_numbers != nullptr, "model missing atomic numbers");
  require(model_view.atomic_numbers_count >= static_cast<std::size_t>(protocol.num_types),
          "model atomic number buffer is too small");
  require(model_view.descriptor_coefficients != nullptr,
          "model missing descriptor coefficients");
  require(model_view.descriptor_coefficients_type_pair_major != nullptr,
          "model missing type-pair-major descriptor coefficients");
  require(view.types != nullptr, "workspace missing atom types");
  require(view.positions_soa3 != nullptr, "workspace missing positions");
  require(view.nn_radial != nullptr, "workspace missing radial counts");
  require(
      view.nl_radial_slot_major != nullptr,
      "workspace missing radial neighbors");
  require(view.fp != nullptr, "workspace missing descriptor derivatives");
  require(view.force_soa3 != nullptr, "workspace missing force output");

  check_cuda(
      cudaMemset(
          view.force_soa3,
          0,
          view.atom_capacity * 3 * sizeof(double)),
      "clear force output");

  const int threads = 64;
  const int blocks = (atom_count + threads - 1) / threads;
  if (blocks > 0) {
    accumulate_radial_forces<true, false><<<blocks, threads>>>(
        atom_count,
        static_cast<int>(view.atom_capacity),
        protocol.num_types,
        protocol.n_max_radial,
        protocol.basis_size_radial,
        protocol.neighbor_capacity_radial,
        model_view.cutoff_radial_pair,
        static_cast<float>(protocol.zbl_inner),
        static_cast<float>(protocol.zbl_outer),
        box,
        view.types,
        model_view.atomic_numbers,
        view.positions_soa3,
        view.nn_radial,
        view.nl_radial_slot_major,
        view.fp,
        model_view.descriptor_coefficients_type_pair_major,
        view.force_soa3,
        view.virial_soa9,
        0);
  }
  check_cuda(
      cudaGetLastError(),
      "accumulate fused radial/ZBL forces kernel launch failed");
}

void accumulate_radial_forces_batched(
    const ModelProtocol& protocol,
    int atom_count,
    const DeviceModel& model,
    DeviceWorkspace& workspace,
    VirialTarget virial_target) {
  require(
      virial_target == VirialTarget::center_atom ||
          virial_target == VirialTarget::neighbor_atom,
      "batched radial forces require an FP64 virial target");
  const bool virial_to_neighbor =
      virial_target == VirialTarget::neighbor_atom;
  require(atom_count >= 0, "atom_count must be non-negative");
  require(protocol.num_types > 0, "num_types must be positive");
  require(protocol.n_max_radial >= 0, "n_max_radial must be non-negative");
  require(protocol.basis_size_radial >= 0, "basis_size_radial must be non-negative");
  require(protocol.cutoff_radial > 0.0, "radial cutoff must be positive");

  const DeviceModelView model_view = model.view();
  const DeviceWorkspaceView view = workspace.view();
  require(static_cast<std::size_t>(atom_count) <= view.atom_capacity,
          "atom_count exceeds workspace atom capacity");
  require(view.atom_to_structure != nullptr, "workspace missing atom_to_structure");
  require(view.boxes_row_major9 != nullptr, "workspace missing boxes");
  require(view.box_inverse_row_major9 != nullptr, "workspace missing box inverses");
  require(view.pbc_flags3 != nullptr, "workspace missing pbc flags");
  require(view.types != nullptr, "workspace missing atom types");
  require(view.positions_soa3 != nullptr, "workspace missing positions");
  require(view.nn_radial != nullptr, "workspace missing radial counts");
  require(view.nl_radial_slot_major != nullptr, "workspace missing radial neighbors");
  require(view.fp != nullptr, "workspace missing descriptor derivatives");
  require(view.force_soa3 != nullptr, "workspace missing force output");
  require(view.virial_soa9 != nullptr, "workspace missing virial output");
  require(model_view.descriptor_coefficients != nullptr,
          "model missing descriptor coefficients");

  check_cuda(
      cudaMemset(
          view.force_soa3,
          0,
          view.atom_capacity * 3 * sizeof(double)),
      "clear batched force output");
  check_cuda(
      cudaMemset(
          view.virial_soa9,
          0,
          view.atom_capacity * 9 * sizeof(double)),
      "clear batched virial output");

  const int threads = 128;
  const int blocks = (atom_count + threads - 1) / threads;
  if (blocks > 0) {
    const auto launch = [&](auto virial_to_neighbor_tag) {
      constexpr bool kVirialToNeighbor =
          decltype(virial_to_neighbor_tag)::value;
      accumulate_radial_forces_batched<kVirialToNeighbor><<<blocks, threads>>>(
          atom_count,
          static_cast<int>(view.atom_capacity),
          protocol.num_types,
          protocol.n_max_radial,
          protocol.basis_size_radial,
          protocol.neighbor_capacity_radial,
          model_view.cutoff_radial_pair,
          view.atom_to_structure,
          view.boxes_row_major9,
          view.box_inverse_row_major9,
          view.pbc_flags3,
          view.types,
          view.positions_soa3,
          view.nn_radial,
          view.nl_radial_slot_major,
          view.fp,
          model_view.descriptor_coefficients,
          view.force_soa3,
          view.virial_soa9);
    };
    if (virial_to_neighbor) {
      launch(std::true_type{});
    } else {
      launch(std::false_type{});
    }
  }
  check_cuda(cudaGetLastError(), "accumulate batched radial forces launch failed");
  check_cuda(cudaDeviceSynchronize(), "accumulate batched radial forces failed");
}

}  // namespace nep_adapters::cuda_backend
