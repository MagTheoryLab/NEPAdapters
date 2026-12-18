#include "angular_pull.cuh"
#include "angular_harmonics.cuh"
#include "device_operations.hpp"
#include "structure_dispatch.hpp"
#include "radial_basis_device.cuh"
#include "simulation_box_device.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace nep_adapters::cuda_backend {
namespace {

constexpr int kAngularForceThreads = 32;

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

template <int NCount, int WarpWidth>
__device__ __forceinline__ void contract_angular_pull_n(
    const float* owned_pull,
    int source_lane,
    const float (&gn)[NCount],
    const float (&gnp)[NCount],
    float& gn_scale,
    float& gnp_scale) {
  constexpr unsigned kFullWarpMask = 0xffffffffu;
  gn_scale = 0.0f;
  gnp_scale = 0.0f;
#pragma unroll
  for (int n = 0; n < NCount; ++n) {
    const float pull = __shfl_sync(
        kFullWarpMask, owned_pull[n], source_lane, WarpWidth);
    gn_scale += pull * gn[n];
    gnp_scale += pull * gnp[n];
  }
}

template <int L, int WarpWidth, int NCount>
__device__ __forceinline__ void accumulate_extended_order(
    const float owned_pull[][NCount],
    const float (&gn)[NCount],
    const float (&gnp)[NCount],
    const float* unit,
    float& radial_sum,
    float* grad_sum) {
  // Keep both indices static so the edge loop can read the pull from registers.
  const auto contract = [&](int alpha, float& scale, float& derivative) {
    contract_angular_pull_n<NCount, WarpWidth>(
        owned_pull[alpha / WarpWidth], alpha % WarpWidth, gn, gnp, scale, derivative);
  };
  constexpr int kStart = L * L - 1;
  const float x = unit[0];
  const float y = unit[1];
  const float z = unit[2];
  float z_pow[L + 1] = {1.0f};
#pragma unroll
  for (int power = 1; power <= L; ++power) {
    z_pow[power] = z * z_pow[power - 1];
  }

  float real_part = 1.0f;
  float imag_part = 0.0f;
#pragma unroll
  for (int n1 = 0; n1 <= L; ++n1) {
    const int n2_start = (L + n1) % 2 == 0 ? 0 : 1;
    float z_factor = 0.0f;
    float dz_factor = 0.0f;
#pragma unroll
    for (int n2 = n2_start; n2 <= L - n1; n2 += 2) {
      const float coefficient =
          angular_harmonics::z_coefficient<L>(n1, n2);
      z_factor += coefficient * z_pow[n2];
      if (n2 > 0) {
        dz_factor +=
            coefficient * static_cast<float>(n2) * z_pow[n2 - 1];
      }
    }

    if (n1 == 0) {
      float gn_scale = 0.0f;
      float gnp_scale = 0.0f;
      contract(kStart, gn_scale, gnp_scale);
      add_unit_spherical_derivative_accumulated(
          gn_scale,
          gnp_scale,
          z_factor,
          0.0f,
          0.0f,
          dz_factor,
          radial_sum,
          grad_sum);
      continue;
    }

    const float previous_real = real_part;
    const float previous_imag = imag_part;
    angular_harmonics::complex_product(
        x, y, real_part, imag_part);
    const float scale = static_cast<float>(n1);

    float real_gn_scale = 0.0f;
    float real_gnp_scale = 0.0f;
    contract(kStart + 2 * n1 - 1, real_gn_scale, real_gnp_scale);
    add_unit_spherical_derivative_accumulated(
        real_gn_scale,
        real_gnp_scale,
        z_factor * real_part,
        z_factor * scale * previous_real,
        -z_factor * scale * previous_imag,
        dz_factor * real_part,
        radial_sum,
        grad_sum);

    float imag_gn_scale = 0.0f;
    float imag_gnp_scale = 0.0f;
    contract(kStart + 2 * n1, imag_gn_scale, imag_gnp_scale);
    add_unit_spherical_derivative_accumulated(
        imag_gn_scale,
        imag_gnp_scale,
        z_factor * imag_part,
        z_factor * scale * previous_imag,
        z_factor * scale * previous_real,
        dz_factor * imag_part,
        radial_sum,
        grad_sum);
  }
}

template <bool Enabled>
struct AngularVirialOutput;

template <>
struct AngularVirialOutput<false> {
  __device__ __forceinline__ void add_edge(
      float,
      float,
      float,
      const float*,
      int,
      int,
      double*,
      bool) {}

  template <int EdgesPerAtomBatch>
  __device__ __forceinline__ void reduce_and_store(
      int,
      bool,
      int,
      int,
      double*,
      bool) {}
};

template <>
struct AngularVirialOutput<true> {
  float sxx = 0.0f;
  float sxy = 0.0f;
  float sxz = 0.0f;
  float syx = 0.0f;
  float syy = 0.0f;
  float syz = 0.0f;
  float szx = 0.0f;
  float szy = 0.0f;
  float szz = 0.0f;

  __device__ __forceinline__ void add_edge(
      float x12,
      float y12,
      float z12,
      const float* force,
      int neighbor,
      int atom_stride,
      double* virial_soa9,
      bool virial_to_neighbor) {
    if (virial_to_neighbor) {
      atomicAdd(
          &virial_soa9[neighbor],
          -static_cast<double>(x12 * force[0]));
      atomicAdd(
          &virial_soa9[atom_stride + neighbor],
          -static_cast<double>(y12 * force[1]));
      atomicAdd(
          &virial_soa9[2 * atom_stride + neighbor],
          -static_cast<double>(z12 * force[2]));
      atomicAdd(
          &virial_soa9[3 * atom_stride + neighbor],
          -static_cast<double>(x12 * force[1]));
      atomicAdd(
          &virial_soa9[4 * atom_stride + neighbor],
          -static_cast<double>(x12 * force[2]));
      atomicAdd(
          &virial_soa9[5 * atom_stride + neighbor],
          -static_cast<double>(y12 * force[2]));
      atomicAdd(
          &virial_soa9[6 * atom_stride + neighbor],
          -static_cast<double>(y12 * force[0]));
      atomicAdd(
          &virial_soa9[7 * atom_stride + neighbor],
          -static_cast<double>(z12 * force[0]));
      atomicAdd(
          &virial_soa9[8 * atom_stride + neighbor],
          -static_cast<double>(z12 * force[1]));
      return;
    }
    sxx -= x12 * force[0];
    syy -= y12 * force[1];
    szz -= z12 * force[2];
    sxy -= x12 * force[1];
    sxz -= x12 * force[2];
    syz -= y12 * force[2];
    syx -= y12 * force[0];
    szx -= z12 * force[0];
    szy -= z12 * force[1];
  }

  template <int EdgesPerAtomBatch>
  __device__ __forceinline__ void reduce_and_store(
      int edge_lane,
      bool valid_atom,
      int atom,
      int atom_stride,
      double* virial_soa9,
      bool virial_to_neighbor) {
    if (virial_to_neighbor) {
      return;
    }
    constexpr unsigned kFullWarpMask = 0xffffffffu;
#pragma unroll
    for (int offset = EdgesPerAtomBatch / 2; offset > 0; offset >>= 1) {
      sxx += __shfl_down_sync(
          kFullWarpMask, sxx, offset, EdgesPerAtomBatch);
      syy += __shfl_down_sync(
          kFullWarpMask, syy, offset, EdgesPerAtomBatch);
      szz += __shfl_down_sync(
          kFullWarpMask, szz, offset, EdgesPerAtomBatch);
      sxy += __shfl_down_sync(
          kFullWarpMask, sxy, offset, EdgesPerAtomBatch);
      sxz += __shfl_down_sync(
          kFullWarpMask, sxz, offset, EdgesPerAtomBatch);
      syz += __shfl_down_sync(
          kFullWarpMask, syz, offset, EdgesPerAtomBatch);
      syx += __shfl_down_sync(
          kFullWarpMask, syx, offset, EdgesPerAtomBatch);
      szx += __shfl_down_sync(
          kFullWarpMask, szx, offset, EdgesPerAtomBatch);
      szy += __shfl_down_sync(
          kFullWarpMask, szy, offset, EdgesPerAtomBatch);
    }
    if (edge_lane != 0 || !valid_atom) {
      return;
    }
    virial_soa9[atom] += static_cast<double>(sxx);
    virial_soa9[atom_stride + atom] += static_cast<double>(syy);
    virial_soa9[2 * atom_stride + atom] += static_cast<double>(szz);
    virial_soa9[3 * atom_stride + atom] += static_cast<double>(sxy);
    virial_soa9[4 * atom_stride + atom] += static_cast<double>(sxz);
    virial_soa9[5 * atom_stride + atom] += static_cast<double>(syz);
    virial_soa9[6 * atom_stride + atom] += static_cast<double>(syx);
    virial_soa9[7 * atom_stride + atom] += static_cast<double>(szx);
    virial_soa9[8 * atom_stride + atom] += static_cast<double>(szy);
  }
};

template <
    bool AccumulateVirial,
    bool FloatVirialSink,
    int NCount,
    int AtomsPerWarp,
    int EdgesPerAtomBatch,
    bool ExtendedAngular>
__global__ void accumulate_angular_forces_pull_tile(
    int atom_count,
    int atom_stride,
    int num_types,
    int n_max_radial,
    int basis_size_angular,
    int l_max_3body,
    int has_q_222,
    int has_q_1111,
    int has_q_112,
    int has_q_123,
    int has_q_233,
    int has_q_134,
    int abc_count,
    const float* __restrict__ cutoff_angular_pair,
    const int* __restrict__ types,
    const int* __restrict__ scheduled_atoms,
    const int* __restrict__ schedule_active_type_counts,
    const int* __restrict__ nn_angular,
    const int* __restrict__ nl_angular,
    const float* __restrict__ r12_angular,
    const float* __restrict__ f12x,
    const float* __restrict__ f12y,
    const float* __restrict__ f12z,
    const float* __restrict__ fp,
    const float* __restrict__ sum_fxyz,
    const float* __restrict__ angular_coefficients_type_pair_major,
    const float* __restrict__ angular_coefficients_center_type_major,
    float* __restrict__ virial_float_soa9,
    double* __restrict__ force_soa3,
    double* __restrict__ virial_soa9,
    int virial_to_neighbor) {
  constexpr int kAngularComponents =
      ExtendedAngular ? angular_harmonics::kMaxAngularComponents : kCoupledComponents;
  constexpr int kMaxFpChannels = ExtendedAngular ? 14 : 10;
  constexpr int kAlphaRounds =
      (kAngularComponents + EdgesPerAtomBatch - 1) / EdgesPerAtomBatch;
  constexpr int kSumPerAtom = NCount * kCoupledComponents;
  constexpr int kFpPerAtom = NCount * kMaxFpChannels;
  constexpr unsigned kFullWarpMask = 0xffffffffu;
  static_assert(NCount > 0);
  static_assert(AtomsPerWarp * EdgesPerAtomBatch == 32);
  static_assert(
      EdgesPerAtomBatch == 4 || EdgesPerAtomBatch == 8 ||
      EdgesPerAtomBatch == 16);

  const int lane = threadIdx.x;
  const int atom_in_tile = lane / EdgesPerAtomBatch;
  const int edge_lane = lane - atom_in_tile * EdgesPerAtomBatch;
  const int atom_base = blockIdx.x * AtomsPerWarp;
  const int grouped_atom = atom_base + atom_in_tile;
  const bool valid_atom = grouped_atom < atom_count;
  int active_type_count = 1;
  if (lane == 0 && schedule_active_type_counts != nullptr) {
    active_type_count = schedule_active_type_counts[
        atom_base / kTypeScheduleWindowAtoms];
  }
  active_type_count = __shfl_sync(
      kFullWarpMask, active_type_count, 0);
  // When all active center types fit in one raw tile, regrouping does not repay
  // scattered atom/edge reads. The uniform condition keeps one force kernel;
  // each side reuses the coefficient view already suited to its access shape.
  const bool use_center_grouping =
      scheduled_atoms != nullptr && active_type_count > AtomsPerWarp;
  __shared__ int tile_atoms[AtomsPerWarp];
  if (use_center_grouping && lane < AtomsPerWarp) {
    const int tile_grouped_atom = atom_base + lane;
    tile_atoms[lane] = tile_grouped_atom < atom_count
        ? scheduled_atoms[tile_grouped_atom]
        : atom_count - 1;
  }
  if (use_center_grouping) {
    __syncwarp();
  }
  const int atom = use_center_grouping
      ? tile_atoms[atom_in_tile]
      : (valid_atom ? grouped_atom : atom_count - 1);
  const int radial_dim = n_max_radial + 1;
  const int channel_count = l_max_3body + has_q_222 + has_q_1111 +
      has_q_112 + has_q_123 + has_q_233 + has_q_134;

  __shared__ float tile_sum[AtomsPerWarp * kSumPerAtom];
  __shared__ float tile_fp[AtomsPerWarp * kFpPerAtom];
  __shared__ float tile_pull[AtomsPerWarp * kSumPerAtom];

  for (int flat = lane; flat < AtomsPerWarp * kSumPerAtom; flat += blockDim.x) {
    const int local_atom = flat % AtomsPerWarp;
    const int component = flat / AtomsPerWarp;
    const int n = component / kCoupledComponents;
    const int alpha = component % kCoupledComponents;
    const int candidate_atom = atom_base + local_atom;
    const int source_atom = use_center_grouping
        ? tile_atoms[local_atom]
        : (candidate_atom < atom_count ? candidate_atom : atom_count - 1);
    tile_sum[local_atom * kSumPerAtom + component] = alpha < abc_count
        ? sum_fxyz[source_atom + atom_stride * (n * abc_count + alpha)]
        : 0.0f;
  }
  const int active_fp_per_atom =
      NCount * (ExtendedAngular ? channel_count : kMaxFpChannels);
  for (int flat = lane; flat < AtomsPerWarp * active_fp_per_atom;
       flat += blockDim.x) {
    const int local_atom = flat % AtomsPerWarp;
    const int active_component = flat / AtomsPerWarp;
    const int active_channel_count =
        ExtendedAngular ? channel_count : kMaxFpChannels;
    const int n = active_component / active_channel_count;
    const int channel = active_component - n * active_channel_count;
    const int component = n * kMaxFpChannels + channel;
    const int candidate_atom = atom_base + local_atom;
    const int source_atom = use_center_grouping
        ? tile_atoms[local_atom]
        : (candidate_atom < atom_count ? candidate_atom : atom_count - 1);
    const int descriptor = radial_dim + channel * NCount + n;
    if constexpr (ExtendedAngular) {
      tile_fp[local_atom * kFpPerAtom + component] =
          fp[source_atom + atom_stride * descriptor];
    } else {
      tile_fp[local_atom * kFpPerAtom + component] = channel < channel_count
          ? fp[source_atom + atom_stride * descriptor]
          : 0.0f;
    }
  }
  __syncthreads();

  for (int n = edge_lane; n < NCount; n += EdgesPerAtomBatch) {
    build_angular_pull(
        l_max_3body,
        has_q_222,
        has_q_1111,
        has_q_112,
        has_q_123,
        has_q_233,
        has_q_134,
        tile_sum + (atom_in_tile * NCount + n) * kCoupledComponents,
        tile_fp + atom_in_tile * kFpPerAtom + n * kMaxFpChannels,
        tile_pull + (atom_in_tile * NCount + n) * kCoupledComponents);
  }
  __syncthreads();

  float owned_pull[kAlphaRounds][NCount];
#pragma unroll
  for (int round = 0; round < kAlphaRounds; ++round) {
    const int alpha = round * EdgesPerAtomBatch + edge_lane;
#pragma unroll
    for (int n = 0; n < NCount; ++n) {
      const int index = atom_in_tile * NCount + n;
      if (alpha >= abc_count) {
        owned_pull[round][n] = 0.0f;
      } else if (alpha < kCoupledComponents) {
        owned_pull[round][n] = tile_pull[index * kCoupledComponents + alpha];
      } else {
        owned_pull[round][n] = regular_weight_extended(alpha) *
            sum_fxyz[atom + atom_stride * (n * abc_count + alpha)] *
            tile_fp[index * kMaxFpChannels + regular_channel_extended(alpha)];
      }
    }
  }

  int edge_count = 0;
  int type1 = 0;
  if (edge_lane == 0 && valid_atom) {
    edge_count = nn_angular[atom];
    type1 = types[atom];
  }
  edge_count = __shfl_sync(
      kFullWarpMask, edge_count, 0, EdgesPerAtomBatch);
  type1 = __shfl_sync(kFullWarpMask, type1, 0, EdgesPerAtomBatch);

  int max_edge_count = edge_count;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const int other =
        __shfl_xor_sync(kFullWarpMask, max_edge_count, offset);
    max_edge_count = other > max_edge_count ? other : max_edge_count;
  }

  const int basis_count = basis_size_angular + 1;
  const int angular_basis_count = NCount * basis_count;
  const float* center_coefficients = angular_coefficients_center_type_major +
      type1 * angular_basis_count * num_types;
  float center_fx = 0.0f;
  float center_fy = 0.0f;
  float center_fz = 0.0f;
  AngularVirialOutput<AccumulateVirial> virial_output;
  const int batch_count =
      (max_edge_count + EdgesPerAtomBatch - 1) / EdgesPerAtomBatch;
  for (int batch = 0; batch < batch_count; ++batch) {
    const int slot = batch * EdgesPerAtomBatch + edge_lane;
    bool active_edge = valid_atom && slot < edge_count;
    int neighbor = atom;
    float r = 1.0f;
    float rinv = 1.0f;
    float cutoff_angular = 1.0f;
    float x12 = 1.0f;
    float y12 = 0.0f;
    float z12 = 0.0f;
    float unit[3] = {1.0f, 0.0f, 0.0f};
    float gn[NCount] = {};
    float gnp[NCount] = {};

    if (active_edge) {
      const int pair_offset = atom + atom_stride * slot;
      neighbor = nl_angular[pair_offset];
      r = r12_angular[pair_offset];
      active_edge = r > 0.0f;
      if (active_edge) {
        x12 = f12x[pair_offset];
        y12 = f12y[pair_offset];
        z12 = f12z[pair_offset];
        rinv = 1.0f / r;
        unit[0] = x12 * rinv;
        unit[1] = y12 * rinv;
        unit[2] = z12 * rinv;

        const int type2 = types[neighbor];
        cutoff_angular =
            cutoff_angular_pair[type1 * num_types + type2];
        if (use_center_grouping) {
          const CenterMajorAngularCoefficients coefficients{
              center_coefficients, num_types, type2};
          evaluate_angular_radial_response<NCount>(
              basis_count,
              cutoff_angular,
              r,
              coefficients,
              gn,
              gnp);
        } else {
          const int type_pair = type1 * num_types + type2;
          const TypePairAngularCoefficients coefficients{
              angular_coefficients_type_pair_major +
              type_pair * angular_basis_count};
          evaluate_angular_radial_response<NCount>(
              basis_count,
              cutoff_angular,
              r,
              coefficients,
              gn,
              gnp);
        }
      }
    }

    float radial_sum = 0.0f;
    float grad_sum[3] = {0.0f, 0.0f, 0.0f};
    if constexpr (!ExtendedAngular) {
#pragma unroll
      for (int round = 0; round < kAlphaRounds; ++round) {
#pragma unroll
        for (int source = 0; source < EdgesPerAtomBatch; ++source) {
          const int alpha = round * EdgesPerAtomBatch + source;
          float gn_scale = 0.0f;
          float gnp_scale = 0.0f;
          contract_angular_pull_n<NCount, EdgesPerAtomBatch>(
              owned_pull[round],
              source,
              gn,
              gnp,
              gn_scale,
              gnp_scale);
          if (alpha < abc_count) {
            accumulate_angular_component(
                alpha,
                gn_scale,
                gnp_scale,
                unit,
                radial_sum,
                grad_sum);
          }
        }
      }
    } else {
      constexpr int kLowAlphaRounds =
          (kCoupledComponents + EdgesPerAtomBatch - 1) / EdgesPerAtomBatch;
#pragma unroll
      for (int round = 0; round < kLowAlphaRounds; ++round) {
#pragma unroll
        for (int source = 0; source < EdgesPerAtomBatch; ++source) {
          const int alpha = round * EdgesPerAtomBatch + source;
          if (alpha < kCoupledComponents) {
            float gn_scale = 0.0f;
            float gnp_scale = 0.0f;
            contract_angular_pull_n<NCount, EdgesPerAtomBatch>(
                owned_pull[round],
                source,
                gn,
                gnp,
                gn_scale,
                gnp_scale);
            accumulate_angular_component(
                alpha,
                gn_scale,
                gnp_scale,
                unit,
                radial_sum,
                grad_sum);
          }
        }
      }
      if (l_max_3body >= 5) {
        accumulate_extended_order<5, EdgesPerAtomBatch>(
            owned_pull, gn, gnp, unit, radial_sum, grad_sum);
      }
      if (l_max_3body >= 6) {
        accumulate_extended_order<6, EdgesPerAtomBatch>(
            owned_pull, gn, gnp, unit, radial_sum, grad_sum);
      }
      if (l_max_3body >= 7) {
        accumulate_extended_order<7, EdgesPerAtomBatch>(
            owned_pull, gn, gnp, unit, radial_sum, grad_sum);
      }
      if (l_max_3body >= 8) {
        accumulate_extended_order<8, EdgesPerAtomBatch>(
            owned_pull, gn, gnp, unit, radial_sum, grad_sum);
      }
    }

    const float radial_deriv = radial_sum / cutoff_angular;
    const float projection =
        grad_sum[0] * unit[0] + grad_sum[1] * unit[1] + grad_sum[2] * unit[2];
    const float f12[3] = {
        radial_deriv * unit[0] + (grad_sum[0] - unit[0] * projection) * rinv,
        radial_deriv * unit[1] + (grad_sum[1] - unit[1] * projection) * rinv,
        radial_deriv * unit[2] + (grad_sum[2] - unit[2] * projection) * rinv,
    };

    if (active_edge) {
      center_fx += f12[0];
      center_fy += f12[1];
      center_fz += f12[2];
    }
    const unsigned active_edge_mask =
        __ballot_sync(kFullWarpMask, active_edge);
    if (active_edge) {
      if constexpr (FloatVirialSink) {
        atomic_add_force_and_per_atom_virial_float_warp_aggregated(
            active_edge_mask,
            atom_stride,
            neighbor,
            x12,
            y12,
            z12,
            f12[0],
            f12[1],
            f12[2],
            force_soa3,
            virial_float_soa9);
        virial_output.add_edge(
            x12,
            y12,
            z12,
            f12,
            neighbor,
            atom_stride,
            virial_soa9,
            false);
      } else {
        atomicAdd(&force_soa3[neighbor], -static_cast<double>(f12[0]));
        atomicAdd(
            &force_soa3[atom_stride + neighbor],
            -static_cast<double>(f12[1]));
        atomicAdd(
            &force_soa3[2 * atom_stride + neighbor],
            -static_cast<double>(f12[2]));
        virial_output.add_edge(
            x12,
            y12,
            z12,
            f12,
            neighbor,
            atom_stride,
            virial_soa9,
            virial_to_neighbor != 0);
      }
    }
  }

#pragma unroll
  for (int offset = EdgesPerAtomBatch / 2; offset > 0; offset >>= 1) {
    center_fx += __shfl_down_sync(
        kFullWarpMask, center_fx, offset, EdgesPerAtomBatch);
    center_fy += __shfl_down_sync(
        kFullWarpMask, center_fy, offset, EdgesPerAtomBatch);
    center_fz += __shfl_down_sync(
        kFullWarpMask, center_fz, offset, EdgesPerAtomBatch);
  }
  if (edge_lane == 0 && valid_atom) {
    atomicAdd(&force_soa3[atom], static_cast<double>(center_fx));
    atomicAdd(
        &force_soa3[atom_stride + atom],
        static_cast<double>(center_fy));
    atomicAdd(
        &force_soa3[2 * atom_stride + atom],
        static_cast<double>(center_fz));
  }
  virial_output.template reduce_and_store<EdgesPerAtomBatch>(
      edge_lane,
      valid_atom,
      atom,
      atom_stride,
      virial_soa9,
      virial_to_neighbor != 0);
}

template <
    bool AccumulateVirial,
    bool FloatVirialSink,
    int NCount,
    int EdgesPerAtomBatch,
    bool ExtendedAngular>
void launch_angular_pull_tile(
    const ModelProtocol& protocol,
    int atom_count,
    const DeviceModelView& model_view,
    const DeviceWorkspaceView& view,
    bool virial_to_neighbor,
    cudaStream_t stream) {
  constexpr int kAtomsPerWarp = 32 / EdgesPerAtomBatch;
  static_assert(
      EdgesPerAtomBatch == 4 || EdgesPerAtomBatch == 8 ||
      EdgesPerAtomBatch == 16);
  static_assert(32 % EdgesPerAtomBatch == 0);
  const int tile_blocks =
      (atom_count + kAtomsPerWarp - 1) / kAtomsPerWarp;
  const std::size_t radial_coefficient_count =
      static_cast<std::size_t>(protocol.num_types) * protocol.num_types *
      static_cast<std::size_t>(protocol.n_max_radial + 1) *
      static_cast<std::size_t>(protocol.basis_size_radial + 1);
  accumulate_angular_forces_pull_tile<
      AccumulateVirial,
      FloatVirialSink,
      NCount,
      kAtomsPerWarp,
      EdgesPerAtomBatch,
      ExtendedAngular>
      <<<tile_blocks, kAngularForceThreads, 0, stream>>>(
          atom_count,
          static_cast<int>(view.atom_capacity),
          protocol.num_types,
          protocol.n_max_radial,
          protocol.basis_size_angular,
          protocol.body_channels.l_max_3body,
          protocol.body_channels.has_q_222 ? 1 : 0,
          protocol.body_channels.has_q_1111 ? 1 : 0,
          protocol.body_channels.has_q_112 ? 1 : 0,
          protocol.body_channels.has_q_123 ? 1 : 0,
          protocol.body_channels.has_q_233 ? 1 : 0,
          protocol.body_channels.has_q_134 ? 1 : 0,
          protocol.body_channels.abc_count(),
          model_view.cutoff_angular_pair,
          view.types,
          protocol.num_types > 1 ? view.type_scheduled_atoms : nullptr,
          protocol.num_types > 1
              ? view.type_schedule_active_type_counts
              : nullptr,
          view.nn_angular,
          view.nl_angular_slot_major,
          view.r12_angular,
          view.f12x,
          view.f12y,
          view.f12z,
          view.fp,
          view.sum_fxyz,
          model_view.descriptor_coefficients_type_pair_major +
              radial_coefficient_count,
          model_view.angular_coefficients_center_type_major,
          FloatVirialSink ? view.per_atom_virial_float_soa9 : nullptr,
          view.force_soa3,
          view.virial_soa9,
          virial_to_neighbor ? 1 : 0);
}

template <bool AccumulateVirial, bool FloatVirialSink, bool ExtendedAngular>
void dispatch_angular_pull_tile_shape(
    const ModelProtocol& protocol,
    int atom_count,
    const DeviceModelView& model_view,
    const DeviceWorkspaceView& view,
    bool virial_to_neighbor,
    cudaStream_t stream) {
  structure::dispatch_orders(protocol.n_max_angular, [&](auto count) {
    constexpr int orders = decltype(count)::value;
    launch_angular_pull_tile<AccumulateVirial, FloatVirialSink, orders,
                             structure::angular_force_lanes(orders), ExtendedAngular>(
        protocol, atom_count, model_view, view, virial_to_neighbor, stream);
  });
}

template <bool AccumulateVirial, bool FloatVirialSink>
void dispatch_angular_pull_tile(
    const ModelProtocol& protocol,
    int atom_count,
    const DeviceModelView& model_view,
    const DeviceWorkspaceView& view,
    bool virial_to_neighbor,
    cudaStream_t stream = nullptr) {
  if (!structure::extended(protocol)) {
    dispatch_angular_pull_tile_shape<
        AccumulateVirial, FloatVirialSink, false>(
        protocol, atom_count, model_view, view, virial_to_neighbor, stream);
    return;
  }
  dispatch_angular_pull_tile_shape<
      AccumulateVirial, FloatVirialSink, true>(
      protocol, atom_count, model_view, view, virial_to_neighbor, stream);
}

void validate_angular_force_inputs(
    const ModelProtocol& protocol,
    int atom_count,
    const DeviceModelView& model_view,
    const DeviceWorkspaceView& view) {
  require(atom_count >= 0, "atom_count must be non-negative");
  require(protocol.num_types > 0, "num_types must be positive");
  require(protocol.n_max_angular >= 0 && protocol.n_max_angular <= 8,
          "angular force kernel supports n_max_angular 0..8");
  require(protocol.body_channels.l_max_3body >= 1 &&
              protocol.body_channels.l_max_3body <= 8,
          "angular force kernel supports l_max_3body 1..8");
  require(!protocol.body_channels.has_q_222 ||
              protocol.body_channels.l_max_3body >= 2,
          "q222 angular force requires l_max_3body >= 2");
  require(!protocol.body_channels.has_q_112 ||
              protocol.body_channels.l_max_3body >= 2,
          "q112 angular force requires l_max_3body >= 2");
  require(!protocol.body_channels.has_q_123 ||
              protocol.body_channels.l_max_3body >= 3,
          "q123 angular force requires l_max_3body >= 3");
  require(!protocol.body_channels.has_q_233 ||
              protocol.body_channels.l_max_3body >= 3,
          "q233 angular force requires l_max_3body >= 3");
  require(!protocol.body_channels.has_q_134 ||
              protocol.body_channels.l_max_3body >= 4,
          "q134 angular force requires l_max_3body >= 4");
  require(protocol.cutoff_angular > 0.0, "angular cutoff must be positive");
  require(static_cast<std::size_t>(atom_count) <= view.atom_capacity,
          "atom_count exceeds workspace atom capacity");

  require(view.types != nullptr, "workspace missing atom types");
  if (protocol.num_types > 1) {
    require(view.type_scheduled_atoms != nullptr,
            "workspace missing atom type schedule");
    require(view.type_schedule_active_type_counts != nullptr,
            "workspace missing atom type schedule active-type counts");
  }
  require(view.nn_angular != nullptr, "workspace missing angular counts");
  require(view.nl_angular_slot_major != nullptr,
          "workspace missing angular neighbors");
  require(view.r12_angular != nullptr,
          "workspace missing angular distance cache");
  require(view.f12x != nullptr && view.f12y != nullptr && view.f12z != nullptr,
          "workspace missing angular pair geometry");
  require(view.fp != nullptr, "workspace missing descriptor derivatives");
  require(view.sum_fxyz != nullptr, "workspace missing angular sums");
  require(view.force_soa3 != nullptr, "workspace missing force output");
  require(view.virial_soa9 != nullptr, "workspace missing virial output");
  require(model_view.descriptor_coefficients_type_pair_major != nullptr,
          "model missing type-pair-major descriptor coefficients");
  require(model_view.angular_coefficients_center_type_major != nullptr,
          "model missing center-type-major angular coefficients");
  const std::size_t type_pair_count =
      static_cast<std::size_t>(protocol.num_types) *
      static_cast<std::size_t>(protocol.num_types);
  require(model_view.cutoff_angular_pair != nullptr &&
              model_view.cutoff_angular_pair_count >= type_pair_count,
          "model angular pair cutoff buffer is too small");
  const std::size_t radial_coefficient_count =
      static_cast<std::size_t>(protocol.num_types) * protocol.num_types *
      static_cast<std::size_t>(protocol.n_max_radial + 1) *
      static_cast<std::size_t>(protocol.basis_size_radial + 1);
  const std::size_t angular_coefficient_count =
      static_cast<std::size_t>(protocol.num_types) * protocol.num_types *
      static_cast<std::size_t>(protocol.n_max_angular + 1) *
      static_cast<std::size_t>(protocol.basis_size_angular + 1);
  require(model_view.angular_coefficients_center_type_major_count >=
              angular_coefficient_count,
          "model center-type-major angular coefficient buffer is too small");
  require(model_view.descriptor_coefficients_type_pair_major_count >=
              radial_coefficient_count + angular_coefficient_count,
          "model type-pair-major angular coefficient buffer is too small");
}

}  // namespace

void accumulate_l2_angular_forces_on_device(
    const ModelProtocol& protocol,
    int atom_count,
    const DeviceModel& model,
    DeviceWorkspace& workspace,
    VirialTarget virial_target,
    cudaStream_t stream) {
  const DeviceModelView model_view = model.view();
  const DeviceWorkspaceView view = workspace.view();
  validate_angular_force_inputs(protocol, atom_count, model_view, view);

  if (atom_count > 0) {
    switch (virial_target) {
      case VirialTarget::none:
        dispatch_angular_pull_tile<false, false>(
            protocol, atom_count, model_view, view, false, stream);
        break;
      case VirialTarget::center_atom:
        dispatch_angular_pull_tile<true, false>(
            protocol, atom_count, model_view, view, false, stream);
        break;
      case VirialTarget::neighbor_atom:
        dispatch_angular_pull_tile<true, false>(
            protocol, atom_count, model_view, view, true, stream);
        break;
      case VirialTarget::center_and_neighbor_float_sink:
        require(view.per_atom_virial_float_soa9 != nullptr,
                "workspace missing per-atom virial sink");
        dispatch_angular_pull_tile<true, true>(
            protocol, atom_count, model_view, view, false, stream);
        break;
    }
  }
  check_cuda(
      cudaGetLastError(), "accumulate angular forces kernel launch failed");
}

void accumulate_l2_angular_forces_batched(
    const ModelProtocol& protocol,
    int atom_count,
    const DeviceModel& model,
    DeviceWorkspace& workspace,
    VirialTarget virial_target) {
  require(
      virial_target == VirialTarget::center_atom ||
          virial_target == VirialTarget::neighbor_atom,
      "batched angular forces require an FP64 virial target");
  const DeviceModelView model_view = model.view();
  const DeviceWorkspaceView view = workspace.view();
  validate_angular_force_inputs(protocol, atom_count, model_view, view);

  if (atom_count > 0) {
    dispatch_angular_pull_tile<true, false>(
        protocol,
        atom_count,
        model_view,
        view,
        virial_target == VirialTarget::neighbor_atom);
  }
  check_cuda(cudaGetLastError(),
             "accumulate batched angular forces kernel launch failed");
  check_cuda(
      cudaDeviceSynchronize(),
      "accumulate batched angular forces kernel failed");
}

}  // namespace nep_adapters::cuda_backend
