#include "device_operations.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nep_adapters::cuda_backend {
namespace {

constexpr int kLammpsNeighborMask = 0x3fffffff;
constexpr int kBlockSize = 512;
constexpr int kWarpSize = 32;
constexpr int kStagingWarpsPerBlock = kBlockSize / kWarpSize;
constexpr int kLammpsOverflowTypeRange = 1 << 0;
constexpr int kLammpsOverflowTypeMap = 1 << 1;
constexpr int kLammpsOverflowActiveAtom = 1 << 2;
constexpr int kLammpsOverflowInputRowCount = 1 << 3;
constexpr int kLammpsOverflowNeighborIndex = 1 << 4;
constexpr int kLammpsOverflowRadialCapacity = 1 << 5;
constexpr int kLammpsOverflowAngularCapacity = 1 << 6;
constexpr std::size_t kDefaultDynamicSharedMemoryBytes = 48 * 1024;
void check_cuda(cudaError_t status, const char* action) {
  if (status != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(
        std::string(action) + ": " + cudaGetErrorString(status));
  }
}

void configure_staging_shared_memory(
    const void* kernel,
    int preferred_warps,
    std::size_t ints_per_warp,
    int& out_warps,
    std::size_t& out_shared_bytes) {
  int warps = preferred_warps;
  std::size_t shared_bytes =
      static_cast<std::size_t>(warps) * ints_per_warp * sizeof(int);
  if (shared_bytes <= kDefaultDynamicSharedMemoryBytes) {
    out_warps = warps;
    out_shared_bytes = shared_bytes;
    return;
  }

  int device = 0;
  check_cuda(cudaGetDevice(&device), "get CUDA device for LAMMPS staging");
  cudaDeviceProp properties{};
  check_cuda(
      cudaGetDeviceProperties(&properties, device),
      "get CUDA properties for LAMMPS staging");
  const std::size_t shared_limit = std::max(
      static_cast<std::size_t>(properties.sharedMemPerBlock),
      static_cast<std::size_t>(properties.sharedMemPerBlockOptin));
  while (warps > 1 && shared_bytes > shared_limit) {
    warps /= 2;
    shared_bytes =
        static_cast<std::size_t>(warps) * ints_per_warp * sizeof(int);
  }
  if (shared_bytes > shared_limit) {
    throw std::runtime_error(
        "device LAMMPS neighbor staging exceeds CUDA shared-memory capacity");
  }
  if (shared_bytes > kDefaultDynamicSharedMemoryBytes) {
    static std::mutex attr_mutex;
    static std::map<std::pair<int, const void*>, std::size_t> configured;
    std::lock_guard<std::mutex> lock(attr_mutex);
    const auto key = std::make_pair(device, kernel);
    auto& high_water = configured[key];
    if (shared_bytes > high_water) {
      check_cuda(
          cudaFuncSetAttribute(
              kernel,
              cudaFuncAttributeMaxDynamicSharedMemorySize,
              static_cast<int>(shared_bytes)),
          "configure device LAMMPS staging shared memory");
      high_water = shared_bytes;
    }
  }
  out_warps = warps;
  out_shared_bytes = shared_bytes;
}

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void require_argument(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

bool invert_row_major3(const double* matrix, double* inverse) {
  const double det =
      matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7]) -
      matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6]) +
      matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
  if (std::abs(det) <= 1.0e-12) {
    return false;
  }
  const double inv_det = 1.0 / det;
  inverse[0] = (matrix[4] * matrix[8] - matrix[5] * matrix[7]) * inv_det;
  inverse[1] = (matrix[2] * matrix[7] - matrix[1] * matrix[8]) * inv_det;
  inverse[2] = (matrix[1] * matrix[5] - matrix[2] * matrix[4]) * inv_det;
  inverse[3] = (matrix[5] * matrix[6] - matrix[3] * matrix[8]) * inv_det;
  inverse[4] = (matrix[0] * matrix[8] - matrix[2] * matrix[6]) * inv_det;
  inverse[5] = (matrix[2] * matrix[3] - matrix[0] * matrix[5]) * inv_det;
  inverse[6] = (matrix[3] * matrix[7] - matrix[4] * matrix[6]) * inv_det;
  inverse[7] = (matrix[1] * matrix[6] - matrix[0] * matrix[7]) * inv_det;
  inverse[8] = (matrix[0] * matrix[4] - matrix[1] * matrix[3]) * inv_det;
  return true;
}

template <typename T>
T* upload_temp(const std::vector<T>& host, const char* name) {
  if (host.empty()) {
    return nullptr;
  }
  T* device = nullptr;
  const std::size_t bytes = host.size() * sizeof(T);
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device), bytes), name);
  try {
    check_cuda(
        cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice),
        name);
  } catch (...) {
    cudaFree(device);
    throw;
  }
  return device;
}

template <typename T>
void free_temp(T*& device) noexcept {
  if (device != nullptr) {
    cudaFree(device);
    device = nullptr;
  }
}

// The optional mask is used for spin staging only; caller buffers stay intact.
__global__ void stage_positions_aos_to_soa(
    int atom_count,
    int atom_stride,
    const double* positions_aos3,
    double* positions_soa3,
    const int* types = nullptr,
    const int* spin_type_active = nullptr) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= atom_count) {
    return;
  }
  if (spin_type_active && !spin_type_active[types[atom]]) {
    positions_soa3[atom] = positions_soa3[atom_stride + atom] =
        positions_soa3[2 * atom_stride + atom] = 0.0;
    return;
  }
  positions_soa3[atom] = positions_aos3[3 * atom];
  positions_soa3[atom_stride + atom] = positions_aos3[3 * atom + 1];
  positions_soa3[2 * atom_stride + atom] = positions_aos3[3 * atom + 2];
}

__global__ void stage_atom_to_structure(
    int structure_count,
    const int* atom_counts,
    const int* atom_offsets,
    int* atom_to_structure) {
  const int structure = blockIdx.x;
  if (structure >= structure_count) {
    return;
  }
  const int atom_count = atom_counts[structure];
  const int atom_offset = atom_offsets[structure];
  for (int local = threadIdx.x; local < atom_count; local += blockDim.x) {
    atom_to_structure[atom_offset + local] = structure;
  }
}

__global__ void stage_lammps_types(
    int atom_count,
    const int* lammps_types,
    const int* type_map,
    int* mapped_types) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= atom_count) {
    return;
  }
  mapped_types[atom] = type_map[lammps_types[atom]];
}

__global__ void stage_lammps_neighbors_slot_major(
    int active_count,
    int atom_capacity,
    int neighbor_capacity,
    const int* active_atom_indices,
    const int* row_counts,
    const int* row_major_neighbors,
    int* counts,
    int* slot_major_neighbors) {
  const int active = blockIdx.x * blockDim.x + threadIdx.x;
  if (active >= active_count) {
    return;
  }
  const int atom = active_atom_indices[active];
  const int count = row_counts[atom];
  counts[atom] = count;
  for (int slot = 0; slot < count; ++slot) {
    slot_major_neighbors[atom + atom_capacity * slot] =
        row_major_neighbors[atom * neighbor_capacity + slot];
  }
}

__global__ void stage_lammps_device_positions(
    int atom_count,
    int atom_stride,
    const double* device_positions,
    int position_atom_stride,
    int position_component_stride,
    double* positions_soa3) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= atom_count) {
    return;
  }
  positions_soa3[atom] =
      device_positions[atom * position_atom_stride];
  positions_soa3[atom_stride + atom] =
      device_positions[atom * position_atom_stride + position_component_stride];
  positions_soa3[2 * atom_stride + atom] =
      device_positions[atom * position_atom_stride + 2 * position_component_stride];
}

__global__ void stage_lammps_device_spins(
    int atom_count,
    int atom_stride,
    const double* device_spins,
    int spin_atom_stride,
    int spin_component_stride,
    double* spins_soa3,
    const int* types,
    const int* spin_type_active) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= atom_count) {
    return;
  }
  if (spin_type_active && !spin_type_active[types[atom]]) {
    spins_soa3[atom] = spins_soa3[atom_stride + atom] =
        spins_soa3[2 * atom_stride + atom] = 0.0;
    return;
  }
  const double scale =
      device_spins[atom * spin_atom_stride + 3 * spin_component_stride];
  spins_soa3[atom] = device_spins[atom * spin_atom_stride] * scale;
  spins_soa3[atom_stride + atom] =
      device_spins[atom * spin_atom_stride + spin_component_stride] * scale;
  spins_soa3[2 * atom_stride + atom] =
      device_spins[atom * spin_atom_stride + 2 * spin_component_stride] * scale;
}

__global__ void stage_lammps_device_types(
    int atom_count,
    const int* lammps_types,
    const int* type_map,
    int type_map_length,
    int num_model_types,
    int* mapped_types,
    int* overflow) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= atom_count) {
    return;
  }
  const int lammps_type = lammps_types[atom];
  if (lammps_type < 0 || lammps_type >= type_map_length) {
    if (overflow != nullptr) {
      atomicOr(overflow, kLammpsOverflowTypeRange);
    }
    mapped_types[atom] = 0;
    return;
  }
  const int mapped_type = type_map[lammps_type];
  if (mapped_type < 0 || mapped_type >= num_model_types) {
    if (overflow != nullptr) {
      atomicOr(overflow, kLammpsOverflowTypeMap);
    }
    mapped_types[atom] = 0;
    return;
  }
  mapped_types[atom] = mapped_type;
}

__global__ void validate_lammps_device_types(
    int atom_count,
    const int* types,
    int num_model_types,
    int* overflow) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= atom_count) {
    return;
  }
  const int model_type = types[atom];
  if (model_type < 0 || model_type >= num_model_types) {
    if (overflow != nullptr) {
      atomicOr(overflow, kLammpsOverflowTypeRange);
    }
  }
}

__global__ void stage_lammps_device_neighbors_dual_slot_major(
    int active_count,
    int atom_stride,
    int local_atom_count,
    int valid_atom_count,
    int neighbor_rows,
    int numneigh_length,
    int radial_capacity,
    int angular_capacity,
    int input_neighbor_capacity,
    int stage_angular,
    int check_overflow,
    const int* active_atom_indices,
    const int* row_counts,
    const int* neighbors,
    const int* neighbor_owner,
    int neighbor_atom_stride,
    int neighbor_slot_stride,
    const double* positions,
    int position_component_stride,
    double radial_cutoff_sq,
    double angular_cutoff_sq,
    int* radial_counts,
    int* radial_neighbors,
    int* angular_counts,
    int* angular_neighbors,
    int* overflow) {
  extern __shared__ int neighbor_tile[];
  const int warps_per_block = blockDim.x / kWarpSize;
  int* radial_tile = neighbor_tile;
  int* angular_tile = radial_tile + warps_per_block * radial_capacity;
  int* radial_tile_counts =
      angular_tile + (stage_angular ? warps_per_block * angular_capacity : 0);
  int* angular_tile_counts = radial_tile_counts + warps_per_block;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  const int active = blockIdx.x * warps_per_block + warp;
  const bool has_active = active < active_count;
  const int atom = has_active ? active_atom_indices[active] : 0;
  bool valid_row = has_active && atom >= 0 && atom < local_atom_count;
  if (has_active && !valid_row) {
    if (check_overflow && lane == 0) {
      atomicOr(overflow, kLammpsOverflowActiveAtom);
    }
  }
  if (valid_row && (atom >= neighbor_rows || atom >= numneigh_length)) {
    if (lane == 0) {
      if (check_overflow) {
        atomicOr(overflow, kLammpsOverflowInputRowCount);
      }
      radial_counts[atom] = 0;
      if (stage_angular) angular_counts[atom] = 0;
    }
    valid_row = false;
  }
  const int count = valid_row ? row_counts[atom] : 0;
  if (check_overflow && lane == 0 &&
      (count < 0 || count > input_neighbor_capacity)) {
    atomicOr(overflow, kLammpsOverflowInputRowCount);
  }
  const int safe_count =
      count < 0 ? 0 : (count > input_neighbor_capacity ? input_neighbor_capacity : count);
  (void)neighbor_owner;
  int radial_count = 0;
  int angular_count = 0;
  constexpr unsigned int kFullWarpMask = 0xffffffffu;
  double xi = 0.0;
  double yi = 0.0;
  double zi = 0.0;
  if (valid_row && lane == 0) {
    xi = positions[atom];
    yi = positions[atom + position_component_stride];
    zi = positions[atom + 2 * position_component_stride];
  }
  xi = __shfl_sync(kFullWarpMask, xi, 0);
  yi = __shfl_sync(kFullWarpMask, yi, 0);
  zi = __shfl_sync(kFullWarpMask, zi, 0);
  for (int slot_base = 0; slot_base < safe_count; slot_base += kWarpSize) {
    const int slot = slot_base + lane;
    int neighbor = -1;
    bool valid_neighbor = false;
    double distance_sq = 0.0;
    if (slot < safe_count) {
      const std::size_t neighbor_index =
          static_cast<std::size_t>(atom) *
              static_cast<std::size_t>(neighbor_atom_stride) +
          static_cast<std::size_t>(slot) *
              static_cast<std::size_t>(neighbor_slot_stride);
      neighbor = neighbors[neighbor_index] & kLammpsNeighborMask;
      valid_neighbor = neighbor != atom && neighbor >= 0 && neighbor < valid_atom_count;
    }
    if (check_overflow && slot < safe_count && neighbor != atom && !valid_neighbor) {
      atomicOr(overflow, kLammpsOverflowNeighborIndex);
    }
    if (valid_neighbor) {
      const double dx = positions[neighbor] - xi;
      const double dy = positions[neighbor + position_component_stride] - yi;
      const double dz = positions[neighbor + 2 * position_component_stride] - zi;
      distance_sq = dx * dx + dy * dy + dz * dz;
    }

    const bool radial_accept = valid_neighbor && distance_sq <= radial_cutoff_sq;
    const unsigned int radial_mask = __ballot_sync(kFullWarpMask, radial_accept);
    if (radial_accept) {
      const int offset =
          radial_count + __popc(radial_mask & ((1u << lane) - 1u));
      if (offset < radial_capacity) {
        radial_tile[warp * radial_capacity + offset] = neighbor;
      } else if (check_overflow) {
        atomicOr(overflow, kLammpsOverflowRadialCapacity);
      }
    }
    radial_count += __popc(radial_mask);

    if (stage_angular) {
      const bool angular_accept = valid_neighbor && distance_sq <= angular_cutoff_sq;
      const unsigned int angular_mask = __ballot_sync(kFullWarpMask, angular_accept);
      if (angular_accept) {
        const int offset =
            angular_count + __popc(angular_mask & ((1u << lane) - 1u));
        if (offset < angular_capacity) {
          angular_tile[warp * angular_capacity + offset] = neighbor;
        } else if (check_overflow) {
          atomicOr(overflow, kLammpsOverflowAngularCapacity);
        }
      }
      angular_count += __popc(angular_mask);
    }
  }
  if (lane == 0) {
    radial_tile_counts[warp] =
        radial_count < radial_capacity ? radial_count : radial_capacity;
    angular_tile_counts[warp] =
        angular_count < angular_capacity ? angular_count : angular_capacity;
    if (valid_row) {
      radial_counts[atom] = radial_tile_counts[warp];
      if (stage_angular) {
        angular_counts[atom] = angular_tile_counts[warp];
      }
    }
    if (check_overflow) {
      atomicMax(overflow + 1, radial_count);
      atomicMax(overflow + 2, angular_count);
    }
  }
  __syncthreads();

  int max_warp_radial = 0;
  int max_warp_angular = 0;
  for (int w = 0; w < warps_per_block; ++w) {
    if (radial_tile_counts[w] > max_warp_radial) {
      max_warp_radial = radial_tile_counts[w];
    }
    if (stage_angular && angular_tile_counts[w] > max_warp_angular) {
      max_warp_angular = angular_tile_counts[w];
    }
  }

  const int radial_tile_items = warps_per_block * max_warp_radial;
  for (int item = threadIdx.x; item < radial_tile_items; item += blockDim.x) {
    const int slot = item / warps_per_block;
    const int tile_warp = item - slot * warps_per_block;
    const int tile_active = blockIdx.x * warps_per_block + tile_warp;
    if (tile_active < active_count && slot < radial_tile_counts[tile_warp]) {
      const int tile_atom = active_atom_indices[tile_active];
      radial_neighbors[
          static_cast<std::size_t>(tile_atom) +
          static_cast<std::size_t>(atom_stride) * static_cast<std::size_t>(slot)] =
          radial_tile[tile_warp * radial_capacity + slot];
    }
  }
  if (stage_angular) {
    const int angular_tile_items = warps_per_block * max_warp_angular;
    for (int item = threadIdx.x; item < angular_tile_items; item += blockDim.x) {
      const int slot = item / warps_per_block;
      const int tile_warp = item - slot * warps_per_block;
      const int tile_active = blockIdx.x * warps_per_block + tile_warp;
      if (tile_active < active_count && slot < angular_tile_counts[tile_warp]) {
        const int tile_atom = active_atom_indices[tile_active];
        angular_neighbors[
            static_cast<std::size_t>(tile_atom) +
            static_cast<std::size_t>(atom_stride) * static_cast<std::size_t>(slot)] =
            angular_tile[tile_warp * angular_capacity + slot];
      }
    }
  }
}

__device__ __forceinline__ int warp_reduce_max_int(int val) {
  constexpr unsigned int kFullMask = 0xffffffffu;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const int other = __shfl_down_sync(kFullMask, val, offset);
    if (other > val) {
      val = other;
    }
  }
  return val;
}

__global__ void scan_lammps_candidate_max(
    int active_count,
    int local_atom_count,
    int neighbor_rows,
    int numneigh_length,
    int input_neighbor_capacity,
    const int* __restrict__ active_atom_indices,
    const int* __restrict__ row_counts,
    int* __restrict__ max_cand_out,
    int* __restrict__ overflow) {
  const int active = blockIdx.x * blockDim.x + threadIdx.x;
  int local_max = 0;
  if (active < active_count) {
    const int atom = active_atom_indices[active];
    if (atom < 0 || atom >= local_atom_count) {
      atomicOr(overflow, kLammpsOverflowActiveAtom);
    } else if (atom >= neighbor_rows || atom >= numneigh_length) {
      atomicOr(overflow, kLammpsOverflowInputRowCount);
    } else {
      const int count = row_counts[atom];
      if (count < 0 || count > input_neighbor_capacity) {
        atomicOr(overflow, kLammpsOverflowInputRowCount);
      }
      local_max =
          count < 0 ? 0 : (count > input_neighbor_capacity ? input_neighbor_capacity : count);
    }
  }
  const int warp_max = warp_reduce_max_int(local_max);
  if ((threadIdx.x & 31) == 0 && warp_max > 0) {
    atomicMax(max_cand_out, warp_max);
  }
}

__global__ void build_cached_lammps_candidates(
    int active_count,
    int cand_capacity,
    int local_atom_count,
    int valid_atom_count,
    int input_neighbor_capacity,
    int sort_by_type,
    const int* __restrict__ active_atom_indices,
    const int* __restrict__ row_counts,
    const int* __restrict__ neighbors,
    int neighbor_atom_stride,
    int neighbor_slot_stride,
    const int* __restrict__ types,
    int* __restrict__ cand_counts,
    int* __restrict__ cand_row_major,
    int* __restrict__ overflow) {
  const int active = blockIdx.x * blockDim.x + threadIdx.x;
  if (active >= active_count) {
    return;
  }
  const int atom = active_atom_indices[active];
  if (atom < 0 || atom >= local_atom_count) {
    return;
  }
  const int raw_count = row_counts[atom];
  const int safe_count =
      raw_count < 0 ? 0 : (raw_count > input_neighbor_capacity ? input_neighbor_capacity : raw_count);
  int* row_out = cand_row_major + static_cast<std::size_t>(atom) * cand_capacity;
  int out_count = 0;
  int prev_type = -1;
  bool needs_sort = false;
  const std::size_t row_base =
      static_cast<std::size_t>(atom) *
      static_cast<std::size_t>(neighbor_atom_stride);
  for (int slot = 0; slot < safe_count; ++slot) {
    const int neighbor =
        neighbors[
            row_base +
            static_cast<std::size_t>(slot) *
                static_cast<std::size_t>(neighbor_slot_stride)] &
        kLammpsNeighborMask;
    if (neighbor == atom) {
      continue;
    }
    if (neighbor < 0 || neighbor >= valid_atom_count) {
      atomicOr(overflow, kLammpsOverflowNeighborIndex);
      continue;
    }
    if (out_count < cand_capacity) {
      row_out[out_count] = neighbor;
      if (sort_by_type) {
        const int t = types[neighbor];
        if (t < prev_type) {
          needs_sort = true;
        }
        prev_type = t;
      }
      ++out_count;
    }
  }
  cand_counts[atom] = out_count;

  if (sort_by_type && needs_sort && out_count > 16) {
    constexpr int kGaps[8] = {701, 301, 132, 57, 23, 10, 4, 1};
    for (int g = 0; g < 8; ++g) {
      const int gap = kGaps[g];
      if (gap >= out_count) {
        continue;
      }
      for (int i = gap; i < out_count; ++i) {
        const int temp_n = row_out[i];
        const int temp_t = types[temp_n];
        int j = i;
        while (j >= gap) {
          const int prev_n = row_out[j - gap];
          if (types[prev_n] <= temp_t) {
            break;
          }
          row_out[j] = prev_n;
          j -= gap;
        }
        row_out[j] = temp_n;
      }
    }
  }
}

constexpr int kCacheFilterWarpsPerBlock = 8;
constexpr int kCacheFilterBlockSize = kCacheFilterWarpsPerBlock * kWarpSize;

__global__ void filter_cached_lammps_candidates_warp(
    int active_count,
    int atom_stride,
    int cand_capacity,
    int radial_capacity,
    int angular_capacity,
    int stage_angular,
    int check_overflow,
    const int* __restrict__ active_atom_indices,
    const int* __restrict__ cand_counts,
    const int* __restrict__ cand_row_major,
    const double* __restrict__ positions,
    int position_component_stride,
    double radial_cutoff_sq,
    double angular_cutoff_sq,
    int* __restrict__ radial_counts,
    int* __restrict__ radial_neighbors,
    int* __restrict__ angular_counts,
    int* __restrict__ angular_neighbors,
    int* __restrict__ overflow) {
  extern __shared__ int neighbor_tile[];
  const int warps_per_block = blockDim.x / kWarpSize;
  int* radial_tile = neighbor_tile;
  int* angular_tile = radial_tile + warps_per_block * radial_capacity;
  int* radial_tile_counts =
      angular_tile + (stage_angular ? warps_per_block * angular_capacity : 0);
  int* angular_tile_counts = radial_tile_counts + warps_per_block;

  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  const int active = blockIdx.x * warps_per_block + warp;
  const bool has_active = active < active_count;
  const int atom = has_active ? active_atom_indices[active] : 0;
  const int count = has_active ? cand_counts[atom] : 0;
  const int* row_in =
      has_active ? (cand_row_major + static_cast<std::size_t>(atom) * cand_capacity) : nullptr;

  constexpr unsigned int kFullWarpMask = 0xffffffffu;
  double xi = 0.0;
  double yi = 0.0;
  double zi = 0.0;
  if (has_active && lane == 0) {
    xi = positions[atom];
    yi = positions[atom + position_component_stride];
    zi = positions[atom + 2 * position_component_stride];
  }
  xi = __shfl_sync(kFullWarpMask, xi, 0);
  yi = __shfl_sync(kFullWarpMask, yi, 0);
  zi = __shfl_sync(kFullWarpMask, zi, 0);

  int radial_count = 0;
  int angular_count = 0;
  for (int slot_base = 0; slot_base < count; slot_base += kWarpSize) {
    const int slot = slot_base + lane;
    int neighbor = -1;
    bool valid_neighbor = slot < count;
    double distance_sq = 0.0;
    if (valid_neighbor) {
      neighbor = row_in[slot];
      const double dx = positions[neighbor] - xi;
      const double dy = positions[neighbor + position_component_stride] - yi;
      const double dz = positions[neighbor + 2 * position_component_stride] - zi;
      distance_sq = dx * dx + dy * dy + dz * dz;
    }

    const bool radial_accept = valid_neighbor && distance_sq <= radial_cutoff_sq;
    const unsigned int radial_mask = __ballot_sync(kFullWarpMask, radial_accept);
    if (radial_accept) {
      const int offset =
          radial_count + __popc(radial_mask & ((1u << lane) - 1u));
      if (offset < radial_capacity) {
        radial_tile[warp * radial_capacity + offset] = neighbor;
      } else if (check_overflow) {
        atomicOr(overflow, kLammpsOverflowRadialCapacity);
      }
    }
    radial_count += __popc(radial_mask);

    if (stage_angular) {
      const bool angular_accept = valid_neighbor && distance_sq <= angular_cutoff_sq;
      const unsigned int angular_mask = __ballot_sync(kFullWarpMask, angular_accept);
      if (angular_accept) {
        const int offset =
            angular_count + __popc(angular_mask & ((1u << lane) - 1u));
        if (offset < angular_capacity) {
          angular_tile[warp * angular_capacity + offset] = neighbor;
        } else if (check_overflow) {
          atomicOr(overflow, kLammpsOverflowAngularCapacity);
        }
      }
      angular_count += __popc(angular_mask);
    }
  }

  if (lane == 0) {
    const int clamped_rad =
        radial_count < radial_capacity ? radial_count : radial_capacity;
    const int clamped_ang =
        angular_count < angular_capacity ? angular_count : angular_capacity;
    radial_tile_counts[warp] = has_active ? clamped_rad : 0;
    angular_tile_counts[warp] = has_active ? clamped_ang : 0;
    if (has_active) {
      radial_counts[atom] = clamped_rad;
      if (stage_angular) {
        angular_counts[atom] = clamped_ang;
      }
    }
    if (check_overflow) {
      if (radial_count > 0) {
        atomicMax(overflow + 1, radial_count);
      }
      if (angular_count > 0) {
        atomicMax(overflow + 2, angular_count);
      }
    }
  }
  __syncthreads();

  int max_warp_radial = 0;
  int max_warp_angular = 0;
  for (int w = 0; w < warps_per_block; ++w) {
    if (radial_tile_counts[w] > max_warp_radial) {
      max_warp_radial = radial_tile_counts[w];
    }
    if (stage_angular && angular_tile_counts[w] > max_warp_angular) {
      max_warp_angular = angular_tile_counts[w];
    }
  }

  const int radial_tile_items = warps_per_block * max_warp_radial;
  for (int item = threadIdx.x; item < radial_tile_items; item += blockDim.x) {
    const int slot = item / warps_per_block;
    const int tile_warp = item - slot * warps_per_block;
    if (slot < radial_tile_counts[tile_warp]) {
      const int tile_atom =
          active_atom_indices[blockIdx.x * warps_per_block + tile_warp];
      radial_neighbors[
          static_cast<std::size_t>(tile_atom) +
          static_cast<std::size_t>(atom_stride) * static_cast<std::size_t>(slot)] =
          radial_tile[tile_warp * radial_capacity + slot];
    }
  }
  if (stage_angular) {
    const int angular_tile_items = warps_per_block * max_warp_angular;
    for (int item = threadIdx.x; item < angular_tile_items; item += blockDim.x) {
      const int slot = item / warps_per_block;
      const int tile_warp = item - slot * warps_per_block;
      if (slot < angular_tile_counts[tile_warp]) {
        const int tile_atom =
            active_atom_indices[blockIdx.x * warps_per_block + tile_warp];
        angular_neighbors[
            static_cast<std::size_t>(tile_atom) +
            static_cast<std::size_t>(atom_stride) * static_cast<std::size_t>(slot)] =
            angular_tile[tile_warp * angular_capacity + slot];
      }
    }
  }
}

void validate_batch_for_device_staging(
    const NepaStructureBatch& batch,
    int num_types,
    const DeviceWorkspaceView& view) {
  require(batch.num_structures > 0, "batch must contain structures");
  require(batch.total_atoms > 0, "batch must contain atoms");
  require(static_cast<std::size_t>(batch.total_atoms) <= view.atom_capacity,
          "batch exceeds workspace atom capacity");
  require(static_cast<std::size_t>(batch.num_structures) <= view.structure_capacity,
          "batch exceeds workspace structure capacity");
  require(batch.atom_counts != nullptr, "missing atom counts");
  require(batch.atom_offsets != nullptr, "missing atom offsets");
  require(batch.types != nullptr, "missing atom types");
  require(batch.positions_aos3 != nullptr, "missing atom positions");
  require_argument(num_types > 0, "model must contain atom types");
  if (view.spins_soa3 != nullptr) {
    require(batch.spins_aos3 != nullptr, "spin model requires atom spins");
  }
  require(batch.boxes_row_major9 != nullptr, "missing boxes");
  require(view.types != nullptr, "workspace missing types");
  require(view.positions_soa3 != nullptr, "workspace missing positions");
  require(view.atom_to_structure != nullptr, "workspace missing atom_to_structure");
  require(view.structure_atom_counts != nullptr, "workspace missing structure counts");
  require(view.structure_atom_offsets != nullptr, "workspace missing structure offsets");
  require(view.boxes_row_major9 != nullptr, "workspace missing boxes");
  require(view.box_inverse_row_major9 != nullptr, "workspace missing box inverses");
  require(view.pbc_flags3 != nullptr, "workspace missing pbc flags");

  std::vector<int> covered(static_cast<std::size_t>(batch.total_atoms), 0);
  for (int structure = 0; structure < batch.num_structures; ++structure) {
    const int atom_count = batch.atom_counts[structure];
    const int atom_offset = batch.atom_offsets[structure];
    require(atom_count > 0, "structure atom count must be positive");
    require(atom_offset >= 0, "structure atom offset must be non-negative");
    require(
        atom_offset + atom_count <= batch.total_atoms,
        "structure atom range exceeds batch atom count");
    for (int local = 0; local < atom_count; ++local) {
      const int atom = atom_offset + local;
      require(covered[static_cast<std::size_t>(atom)] == 0,
              "overlapping structure atom ranges");
      covered[static_cast<std::size_t>(atom)] = 1;
    }
  }
  for (int atom = 0; atom < batch.total_atoms; ++atom) {
    require(covered[static_cast<std::size_t>(atom)] != 0,
            "batch atom is not covered by any structure");
    require_argument(
        batch.types[atom] >= 0 && batch.types[atom] < num_types,
        "atom type index is outside the model type range");
  }
}

int lammps_atom_capacity(const NepaLammpsNeighborInput& input) {
  int atom_capacity = input.nlocal;
  for (int active = 0; active < input.inum; ++active) {
    const int atom = input.ilist[active];
    require(atom >= 0, "negative active atom index");
    atom_capacity = std::max(atom_capacity, atom + 1);
    const int neighbor_count = input.numneigh[atom];
    require(neighbor_count >= 0, "negative neighbor count");
    if (neighbor_count > 0) {
      require(input.firstneigh[atom] != nullptr, "missing LAMMPS neighbor row");
    }
    for (int slot = 0; slot < neighbor_count; ++slot) {
      const int neighbor = input.firstneigh[atom][slot] & kLammpsNeighborMask;
      require(neighbor >= 0, "negative neighbor atom index");
      atom_capacity = std::max(atom_capacity, neighbor + 1);
    }
  }
  return atom_capacity;
}

std::vector<int> flatten_lammps_neighbors(
    const NepaLammpsNeighborInput& input,
    int atom_capacity,
    int neighbor_capacity) {
  std::vector<int> row_major(
      static_cast<std::size_t>(atom_capacity) *
          static_cast<std::size_t>(neighbor_capacity),
      0);
  for (int active = 0; active < input.inum; ++active) {
    const int atom = input.ilist[active];
    const int neighbor_count = input.numneigh[atom];
    require(
        neighbor_count <= neighbor_capacity,
        "neighbor count exceeds CUDA workspace capacity");
    for (int slot = 0; slot < neighbor_count; ++slot) {
      const int neighbor = input.firstneigh[atom][slot] & kLammpsNeighborMask;
      require(neighbor >= 0 && neighbor < atom_capacity, "neighbor atom out of range");
      row_major[static_cast<std::size_t>(atom) *
                    static_cast<std::size_t>(neighbor_capacity) +
                static_cast<std::size_t>(slot)] = neighbor;
    }
  }
  return row_major;
}

}  // namespace

void stage_batch_on_device(
    const NepaStructureBatch& batch,
    int num_types,
    DeviceWorkspace& workspace,
    const int* spin_type_active) {
  const DeviceWorkspaceView view = workspace.view();
  validate_batch_for_device_staging(batch, num_types, view);
  require(view.output_forces_aos3 != nullptr,
          "workspace missing batch AoS staging buffer");
  if (view.spins_soa3 != nullptr) {
    require(view.output_mforces_aos3 != nullptr,
            "workspace missing spin AoS staging buffer");
  }
  // The packed output buffers are dead until prepare_batched_outputs(), so
  // Batch staging can reuse them instead of allocating temporary device arrays.
  double* const positions_aos3_staging = view.output_forces_aos3;
  double* const spins_aos3_staging = view.output_mforces_aos3;

  std::vector<double> box_inverses(static_cast<std::size_t>(batch.num_structures) * 9);
  for (int structure = 0; structure < batch.num_structures; ++structure) {
    require(
        invert_row_major3(
            batch.boxes_row_major9 + static_cast<std::size_t>(structure) * 9,
            box_inverses.data() + static_cast<std::size_t>(structure) * 9),
        "singular simulation box");
  }

  check_cuda(
      cudaMemcpy(
          view.types,
          batch.types,
          static_cast<std::size_t>(batch.total_atoms) * sizeof(int),
          cudaMemcpyHostToDevice),
      "copy batch types");
  check_cuda(
      cudaMemcpy(
          view.structure_atom_counts,
          batch.atom_counts,
          static_cast<std::size_t>(batch.num_structures) * sizeof(int),
          cudaMemcpyHostToDevice),
      "copy structure atom counts");
  check_cuda(
      cudaMemcpy(
          view.structure_atom_offsets,
          batch.atom_offsets,
          static_cast<std::size_t>(batch.num_structures) * sizeof(int),
          cudaMemcpyHostToDevice),
      "copy structure atom offsets");
  check_cuda(
      cudaMemcpy(
          view.boxes_row_major9,
          batch.boxes_row_major9,
          static_cast<std::size_t>(batch.num_structures) * 9 * sizeof(double),
          cudaMemcpyHostToDevice),
      "copy boxes");
  check_cuda(
      cudaMemcpy(
          view.box_inverse_row_major9,
          box_inverses.data(),
          box_inverses.size() * sizeof(double),
          cudaMemcpyHostToDevice),
      "copy box inverses");
  const std::size_t pbc_bytes =
      static_cast<std::size_t>(batch.num_structures) * 3 * sizeof(int);
  if (batch.pbc_flags3 != nullptr) {
    check_cuda(
        cudaMemcpy(
            view.pbc_flags3,
            batch.pbc_flags3,
            pbc_bytes,
            cudaMemcpyHostToDevice),
        "copy pbc flags");
  } else {
    check_cuda(cudaMemset(view.pbc_flags3, 0, pbc_bytes), "clear pbc flags");
  }

  const std::size_t aos3_bytes =
      static_cast<std::size_t>(batch.total_atoms) * 3 * sizeof(double);
  check_cuda(
      cudaMemcpy(
          positions_aos3_staging,
          batch.positions_aos3,
          aos3_bytes,
          cudaMemcpyHostToDevice),
      "copy batch positions");
  if (view.spins_soa3 != nullptr) {
    check_cuda(
        cudaMemcpy(
            spins_aos3_staging,
            batch.spins_aos3,
            aos3_bytes,
            cudaMemcpyHostToDevice),
        "copy batch spins");
  }

  const int atom_blocks = (batch.total_atoms + kBlockSize - 1) / kBlockSize;
  stage_positions_aos_to_soa<<<atom_blocks, kBlockSize>>>(
      batch.total_atoms,
      static_cast<int>(view.atom_capacity),
      positions_aos3_staging,
      view.positions_soa3);
  check_cuda(cudaGetLastError(), "stage positions AoS to SoA");
  if (view.spins_soa3 != nullptr) {
    stage_positions_aos_to_soa<<<atom_blocks, kBlockSize>>>(
        batch.total_atoms,
        static_cast<int>(view.atom_capacity),
        spins_aos3_staging,
        view.spins_soa3, view.types, spin_type_active);
    check_cuda(cudaGetLastError(), "stage spins AoS to SoA");
  }

  stage_atom_to_structure<<<batch.num_structures, kBlockSize>>>(
      batch.num_structures,
      view.structure_atom_counts,
      view.structure_atom_offsets,
      view.atom_to_structure);
  check_cuda(cudaGetLastError(), "stage atom_to_structure");
  check_cuda(cudaDeviceSynchronize(), "synchronize batch staging");
}

void stage_lammps_external_neighbors_on_device(
    const NepaLammpsNeighborInput& input,
    const ModelProtocol& protocol,
    DeviceWorkspace& workspace) {
  require(input.nlocal >= 0, "negative nlocal");
  require(input.inum >= 0, "negative inum");
  require(input.ilist != nullptr, "missing ilist");
  require(input.numneigh != nullptr, "missing numneigh");
  require(input.firstneigh != nullptr, "missing firstneigh");
  require(input.types != nullptr, "missing types");
  require(input.type_map != nullptr, "missing type_map");
  require(input.positions != nullptr, "missing positions");
  if (protocol.spin_mode != 0) {
    require(input.spins != nullptr, "spin model requires LAMMPS spins");
  }

  const DeviceWorkspaceView view = workspace.view();
  const int atom_capacity = lammps_atom_capacity(input);
  require(static_cast<std::size_t>(atom_capacity) <= view.atom_capacity,
          "LAMMPS input exceeds workspace atom capacity");
  require(static_cast<std::size_t>(input.inum) <= view.active_atom_capacity,
          "LAMMPS input exceeds workspace active atom capacity");

  int max_lammps_type = 0;
  std::vector<int> lammps_types(static_cast<std::size_t>(atom_capacity), 0);
  std::vector<double> positions_aos3(static_cast<std::size_t>(atom_capacity) * 3, 0.0);
  std::vector<double> spins_aos3(static_cast<std::size_t>(atom_capacity) * 3, 0.0);
  for (int atom = 0; atom < atom_capacity; ++atom) {
    require(input.positions[atom] != nullptr, "missing LAMMPS position row");
    const int lammps_type = input.types[atom];
    require(lammps_type >= 0, "negative LAMMPS atom type");
    max_lammps_type = std::max(max_lammps_type, lammps_type);
    lammps_types[static_cast<std::size_t>(atom)] = lammps_type;
    positions_aos3[3 * static_cast<std::size_t>(atom)] = input.positions[atom][0];
    positions_aos3[3 * static_cast<std::size_t>(atom) + 1] = input.positions[atom][1];
    positions_aos3[3 * static_cast<std::size_t>(atom) + 2] = input.positions[atom][2];
    if (protocol.spin_mode != 0) {
      require(input.spins[atom] != nullptr, "missing LAMMPS spin row");
      const double spin_scale = input.spins[atom][3];
      spins_aos3[3 * static_cast<std::size_t>(atom)] =
          input.spins[atom][0] * spin_scale;
      spins_aos3[3 * static_cast<std::size_t>(atom) + 1] =
          input.spins[atom][1] * spin_scale;
      spins_aos3[3 * static_cast<std::size_t>(atom) + 2] =
          input.spins[atom][2] * spin_scale;
    }
  }

  std::vector<int> type_map(
      input.type_map,
      input.type_map + static_cast<std::size_t>(max_lammps_type + 1));
  for (int lammps_type : lammps_types) {
    require(type_map[static_cast<std::size_t>(lammps_type)] >= 0,
            "unmapped LAMMPS atom type");
  }

  if (protocol.spin_type_semantics) {
    for (int atom = 0; atom < atom_capacity; ++atom) {
      const int type = type_map[lammps_types[atom]];
      if (protocol.spin_dof_type_active.at(type)) continue;
      for (int d = 0; d < 3; ++d)
        spins_aos3[3 * atom + d] = 0.0;
    }
  }

  std::vector<int> active_atom_indices(input.ilist, input.ilist + input.inum);
  std::vector<int> row_counts(static_cast<std::size_t>(atom_capacity), 0);
  for (int active = 0; active < input.inum; ++active) {
    const int atom = input.ilist[active];
    require(atom >= 0 && atom < atom_capacity, "active atom out of range");
    row_counts[static_cast<std::size_t>(atom)] = input.numneigh[atom];
  }

  const std::vector<int> radial_neighbors = flatten_lammps_neighbors(
      input,
      atom_capacity,
      protocol.neighbor_capacity_radial);
  const std::vector<int> angular_neighbors = flatten_lammps_neighbors(
      input,
      atom_capacity,
      protocol.neighbor_capacity_angular);

  check_cuda(
      cudaMemcpy(
          view.active_atom_indices,
          active_atom_indices.data(),
          active_atom_indices.size() * sizeof(int),
          cudaMemcpyHostToDevice),
      "copy active atom indices");
  check_cuda(
      cudaMemset(view.nn_radial, 0, view.atom_capacity * sizeof(int)),
      "zero radial neighbor counts");
  check_cuda(
      cudaMemset(view.nn_angular, 0, view.atom_capacity * sizeof(int)),
      "zero angular neighbor counts");
  check_cuda(
      cudaMemset(
          view.nl_radial_slot_major,
          0,
          view.atom_capacity *
              static_cast<std::size_t>(protocol.neighbor_capacity_radial) *
              sizeof(int)),
      "zero radial neighbor list");
  check_cuda(
      cudaMemset(
          view.nl_angular_slot_major,
          0,
          view.atom_capacity *
              static_cast<std::size_t>(protocol.neighbor_capacity_angular) *
              sizeof(int)),
      "zero angular neighbor list");

  int* lammps_types_device = upload_temp(lammps_types, "upload lammps types");
  int* type_map_device = upload_temp(type_map, "upload type map");
  double* positions_aos3_device = upload_temp(positions_aos3, "upload lammps positions");
  double* spins_aos3_device = protocol.spin_mode != 0
      ? upload_temp(spins_aos3, "upload lammps spins")
      : nullptr;
  int* active_device = upload_temp(active_atom_indices, "upload active atoms");
  int* counts_device = upload_temp(row_counts, "upload neighbor counts");
  int* radial_device = upload_temp(radial_neighbors, "upload radial neighbors");
  int* angular_device = upload_temp(angular_neighbors, "upload angular neighbors");

  try {
    const int atom_blocks = (atom_capacity + kBlockSize - 1) / kBlockSize;
    stage_lammps_types<<<atom_blocks, kBlockSize>>>(
        atom_capacity,
        lammps_types_device,
        type_map_device,
        view.types);
    check_cuda(cudaGetLastError(), "stage LAMMPS types");

    stage_positions_aos_to_soa<<<atom_blocks, kBlockSize>>>(
        atom_capacity,
        static_cast<int>(view.atom_capacity),
        positions_aos3_device,
        view.positions_soa3);
    check_cuda(cudaGetLastError(), "stage LAMMPS positions");
    if (protocol.spin_mode != 0) {
      stage_positions_aos_to_soa<<<atom_blocks, kBlockSize>>>(
          atom_capacity,
          static_cast<int>(view.atom_capacity),
          spins_aos3_device,
          view.spins_soa3);
      check_cuda(cudaGetLastError(), "stage LAMMPS spins");
    }

    const int active_blocks = (input.inum + kBlockSize - 1) / kBlockSize;
    stage_lammps_neighbors_slot_major<<<active_blocks, kBlockSize>>>(
        input.inum,
        atom_capacity,
        protocol.neighbor_capacity_radial,
        active_device,
        counts_device,
        radial_device,
        view.nn_radial,
        view.nl_radial_slot_major);
    check_cuda(cudaGetLastError(), "stage radial LAMMPS neighbors");

    stage_lammps_neighbors_slot_major<<<active_blocks, kBlockSize>>>(
        input.inum,
        atom_capacity,
        protocol.neighbor_capacity_angular,
        active_device,
        counts_device,
        angular_device,
        view.nn_angular,
        view.nl_angular_slot_major);
    check_cuda(cudaGetLastError(), "stage angular LAMMPS neighbors");
    check_cuda(cudaDeviceSynchronize(), "synchronize LAMMPS staging");
  } catch (...) {
    free_temp(lammps_types_device);
    free_temp(type_map_device);
    free_temp(positions_aos3_device);
    free_temp(spins_aos3_device);
    free_temp(active_device);
    free_temp(counts_device);
    free_temp(radial_device);
    free_temp(angular_device);
    throw;
  }

  free_temp(lammps_types_device);
  free_temp(type_map_device);
  free_temp(positions_aos3_device);
  free_temp(spins_aos3_device);
  free_temp(active_device);
  free_temp(counts_device);
  free_temp(radial_device);
  free_temp(angular_device);
}

LammpsDeviceNeighborCache::~LammpsDeviceNeighborCache() {
  release();
}

void LammpsDeviceNeighborCache::reset() {
  valid = false;
  build_id = 0;
  cached_max_cand = 0;
}

void LammpsDeviceNeighborCache::release() {
  if (cand_counts != nullptr) {
    cudaFree(cand_counts);
    cand_counts = nullptr;
  }
  if (cand_slot_major != nullptr) {
    cudaFree(cand_slot_major);
    cand_slot_major = nullptr;
  }
  if (max_cand_device != nullptr) {
    cudaFree(max_cand_device);
    max_cand_device = nullptr;
  }
  if (host_overflow_pinned != nullptr) {
    cudaFreeHost(host_overflow_pinned);
    host_overflow_pinned = nullptr;
  }
  if (type_check_event != nullptr) {
    cudaEventDestroy(type_check_event);
    type_check_event = nullptr;
  }
  atom_capacity = 0;
  cand_capacity = 0;
  reset();
}

void LammpsDeviceNeighborCache::ensure_capacity(
    std::size_t required_atoms,
    int required_cand,
    cudaStream_t stream) {
  require(
      required_cand <= std::numeric_limits<int>::max() - 16,
      "candidate neighbor capacity exceeds int range");
  const int target_cand = std::max(1, required_cand);
  if (max_cand_device == nullptr) {
    check_cuda(
        cudaMalloc(reinterpret_cast<void**>(&max_cand_device), sizeof(int)),
        "allocate candidate max buffer");
  }
  if (host_overflow_pinned == nullptr) {
    check_cuda(
        cudaHostAlloc(
            reinterpret_cast<void**>(&host_overflow_pinned),
            3 * sizeof(int),
            cudaHostAllocDefault),
        "allocate pinned neighbor overflow buffer");
  }
  if (type_check_event == nullptr) {
    check_cuda(
        cudaEventCreateWithFlags(&type_check_event, cudaEventDisableTiming),
        "create neighbor type check event");
  }
  const bool need_atoms =
      cand_counts == nullptr || required_atoms > atom_capacity;
  const bool need_cand =
      need_atoms || cand_slot_major == nullptr || target_cand > cand_capacity;
  if (!need_atoms && !need_cand) {
    return;
  }

  valid = false;
  if (cand_counts != nullptr || cand_slot_major != nullptr) {
    check_cuda(
        cudaStreamSynchronize(stream),
        "synchronize stream before resizing neighbor cache");
  }

  if (need_atoms) {
    if (cand_counts != nullptr) {
      cudaFree(cand_counts);
      cand_counts = nullptr;
    }
    if (cand_slot_major != nullptr) {
      cudaFree(cand_slot_major);
      cand_slot_major = nullptr;
    }
    atom_capacity = 0;
    cand_capacity = 0;

    const int padded_cand = target_cand + 16;
    int* new_counts = nullptr;
    int* new_slots = nullptr;
    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&new_counts),
            required_atoms * sizeof(int)),
        "allocate cached candidate counts");
    try {
      check_cuda(
          cudaMalloc(
              reinterpret_cast<void**>(&new_slots),
              required_atoms * static_cast<std::size_t>(padded_cand) *
                  sizeof(int)),
          "allocate cached candidate slot-major neighbors");
    } catch (...) {
      cudaFree(new_counts);
      throw;
    }
    cand_counts = new_counts;
    cand_slot_major = new_slots;
    atom_capacity = required_atoms;
    cand_capacity = padded_cand;
    return;
  }

  if (cand_slot_major != nullptr) {
    cudaFree(cand_slot_major);
    cand_slot_major = nullptr;
  }
  cand_capacity = 0;

  const int padded_cand = target_cand + 16;
  check_cuda(
      cudaMalloc(
          reinterpret_cast<void**>(&cand_slot_major),
          atom_capacity * static_cast<std::size_t>(padded_cand) *
              sizeof(int)),
      "grow cached candidate slot-major neighbors");
  cand_capacity = padded_cand;
}

namespace {

void throw_lammps_overflow_error(
    const ModelProtocol& protocol,
    const int host_overflow[3]) {
  std::string message = "invalid device LAMMPS neighbor input:";
  if ((host_overflow[0] & kLammpsOverflowTypeRange) != 0) {
    message += " type out of range";
  }
  if ((host_overflow[0] & kLammpsOverflowTypeMap) != 0) {
    message += " unmapped type";
  }
  if ((host_overflow[0] & kLammpsOverflowActiveAtom) != 0) {
    message += " active atom index out of range";
  }
  if ((host_overflow[0] & kLammpsOverflowInputRowCount) != 0) {
    message += " input row count out of range";
  }
  if ((host_overflow[0] & kLammpsOverflowNeighborIndex) != 0) {
    message += " neighbor index out of range";
  }
  if ((host_overflow[0] & kLammpsOverflowRadialCapacity) != 0) {
    message += " radial neighbor count exceeds workspace capacity";
  }
  if ((host_overflow[0] & kLammpsOverflowAngularCapacity) != 0) {
    message += " angular neighbor count exceeds workspace capacity";
  }
  message += " max_radial=" + std::to_string(host_overflow[1]);
  message += " max_angular=" + std::to_string(host_overflow[2]);
  message += " capacity_radial=" +
      std::to_string(protocol.neighbor_capacity_radial);
  message += " capacity_angular=" +
      std::to_string(protocol.neighbor_capacity_angular);
  message += " cutoff_radial=" + std::to_string(protocol.cutoff_radial);
  message += " cutoff_angular=" + std::to_string(protocol.cutoff_angular);
  throw std::invalid_argument(message);
}

void check_lammps_overflow_from_device(
    const ModelProtocol& protocol,
    const DeviceWorkspaceView& view,
    cudaStream_t stream) {
  int host_overflow[3] = {};
  check_cuda(
      cudaMemcpyAsync(
          host_overflow,
          view.neighbor_overflow,
          3 * sizeof(int),
          cudaMemcpyDeviceToHost,
          stream),
      "copy device LAMMPS staging overflow");
  check_cuda(
      cudaStreamSynchronize(stream),
      "synchronize device LAMMPS staging overflow");
  if (host_overflow[0] != 0) {
    throw_lammps_overflow_error(protocol, host_overflow);
  }
}

}  // namespace

void stage_lammps_device_neighbors_on_device(
    const NepaLammpsDeviceNeighborInput& input,
    const ModelProtocol& protocol,
    DeviceWorkspace& workspace,
    bool check_overflow,
    const int* spin_type_active,
    cudaStream_t stream,
    LammpsDeviceNeighborCache* cache,
    uint64_t neighbor_build_id) {
  require_argument(input.nlocal >= 0, "negative nlocal");
  require_argument(input.nall >= input.nlocal, "nall must be at least nlocal");
  require_argument(input.inum > 0, "device LAMMPS input must have active atoms");
  require_argument(input.max_neighbors >= 0, "negative max_neighbors");
  require_argument(input.neighbor_rows > 0, "invalid device neighbor row count");
  require_argument(input.numneigh_length > 0, "invalid device numneigh length");
  require_argument(input.ilist != nullptr, "missing device ilist");
  require_argument(input.numneigh != nullptr, "missing device numneigh");
  require_argument(input.neighbors != nullptr, "missing device neighbors");
  require_argument(input.neighbor_atom_stride > 0, "invalid neighbor atom stride");
  require_argument(input.neighbor_slot_stride > 0, "invalid neighbor slot stride");
  require_argument(input.types != nullptr, "missing device types");
  require_argument(input.positions != nullptr, "missing device positions");
  require_argument(input.position_atom_stride > 0, "invalid position atom stride");
  require_argument(
      input.position_component_stride > 0,
      "invalid position component stride");

  if (protocol.spin_type_semantics) {
    require(spin_type_active != nullptr, "missing spin_type device mask");
  }
  workspace.reset_runtime_overrides();
  const DeviceWorkspaceView view = workspace.view();
  require(view.neighbor_source == 1, "device LAMMPS staging requires external workspace");
  require(static_cast<std::size_t>(input.nall) <= view.atom_capacity,
          "device LAMMPS input exceeds workspace atom capacity");
  require(static_cast<std::size_t>(input.inum) <= view.active_atom_capacity,
          "device LAMMPS input exceeds active atom capacity");
  require(input.nlocal <= input.neighbor_rows,
          "device LAMMPS local atoms exceed neighbor rows");
  require(input.nlocal <= input.numneigh_length,
          "device LAMMPS local atoms exceed numneigh length");
  require(view.types != nullptr, "workspace missing types");
  require(view.positions_soa3 != nullptr, "workspace missing positions");
  if (protocol.spin_mode != 0) {
    require(view.spins_soa3 != nullptr, "workspace missing spins");
  }
  require(view.nn_radial != nullptr, "workspace missing radial counts");
  require(view.neighbor_overflow != nullptr, "workspace missing neighbor overflow flag");
  const bool stage_angular = protocol.body_channels.channel_count() > 0;
  require(view.nl_radial_slot_major != nullptr,
          "workspace missing radial neighbors");
  if (stage_angular) {
    require(view.nn_angular != nullptr, "workspace missing angular counts");
    require(view.nl_angular_slot_major != nullptr,
            "workspace missing angular neighbors");
  }

  const bool use_cache = cache != nullptr && neighbor_build_id != 0;
  const bool cache_hit =
      use_cache &&
      cache->valid &&
      cache->build_id == neighbor_build_id &&
      cache->nlocal == input.nlocal &&
      cache->nall == input.nall &&
      cache->inum == input.inum &&
      cache->max_neighbors == input.max_neighbors &&
      cache->neighbor_rows == input.neighbor_rows &&
      cache->numneigh_length == input.numneigh_length &&
      cache->neighbor_atom_stride == input.neighbor_atom_stride &&
      cache->neighbor_slot_stride == input.neighbor_slot_stride &&
      cache->type_map_length == input.type_map_length &&
      cache->ilist == input.ilist &&
      cache->numneigh == input.numneigh &&
      cache->neighbors == input.neighbors &&
      cache->types == input.types &&
      cache->type_map == input.type_map &&
      cache->workspace_atom_capacity == view.atom_capacity;

  const int atom_blocks = (input.nall + kBlockSize - 1) / kBlockSize;
  const double radial_cutoff_sq =
      std::max(protocol.cutoff_neighbor, protocol.zbl_outer) *
      std::max(protocol.cutoff_neighbor, protocol.zbl_outer);
  const double angular_cutoff_sq =
      protocol.cutoff_angular * protocol.cutoff_angular;
  const std::size_t ints_per_warp =
      static_cast<std::size_t>(protocol.neighbor_capacity_radial) +
      (stage_angular ? static_cast<std::size_t>(protocol.neighbor_capacity_angular) : 0) +
      2;

  if (input.inum != input.nlocal && input.nlocal > 0) {
    check_cuda(
        cudaMemsetAsync(
            view.nn_radial,
            0,
            static_cast<std::size_t>(input.nlocal) * sizeof(int),
            stream),
        "zero device LAMMPS radial neighbor counts");
    if (stage_angular) {
      check_cuda(
          cudaMemsetAsync(
              view.nn_angular,
              0,
              static_cast<std::size_t>(input.nlocal) * sizeof(int),
              stream),
          "zero device LAMMPS angular neighbor counts");
    }
  }

  if (cache_hit) {
    const bool need_filter_overflow_check =
        cache->cached_max_cand > protocol.neighbor_capacity_radial ||
        (stage_angular &&
         cache->cached_max_cand > protocol.neighbor_capacity_angular);
    const bool check_types_only = !need_filter_overflow_check;
    if (need_filter_overflow_check) {
      check_cuda(
          cudaMemsetAsync(view.neighbor_overflow, 0, 3 * sizeof(int), stream),
          "zero device LAMMPS cached filter overflow");
    } else {
      check_cuda(
          cudaMemsetAsync(view.neighbor_overflow, 0, sizeof(int), stream),
          "zero device LAMMPS cached type overflow");
    }

    if (input.type_map != nullptr) {
      require_argument(
          input.type_map_length > 0,
          "invalid device LAMMPS type map length");
      stage_lammps_device_types<<<atom_blocks, kBlockSize, 0, stream>>>(
          input.nall,
          input.types,
          input.type_map,
          input.type_map_length,
          protocol.num_types,
          view.types,
          view.neighbor_overflow);
      check_cuda(cudaGetLastError(), "stage device LAMMPS types");
    } else {
      validate_lammps_device_types<<<atom_blocks, kBlockSize, 0, stream>>>(
          input.nall,
          input.types,
          protocol.num_types,
          view.neighbor_overflow);
      check_cuda(cudaGetLastError(), "validate device LAMMPS types");
      workspace.override_types(const_cast<int*>(input.types));
    }
    if (check_types_only) {
      check_cuda(
          cudaMemcpyAsync(
              cache->host_overflow_pinned,
              view.neighbor_overflow,
              sizeof(int),
              cudaMemcpyDeviceToHost,
              stream),
          "copy device LAMMPS type overflow");
      check_cuda(
          cudaEventRecord(cache->type_check_event, stream),
          "record device LAMMPS type overflow event");
    }

    if (input.position_atom_stride == 1 &&
        static_cast<std::size_t>(input.position_component_stride) ==
            view.atom_capacity) {
      workspace.override_positions_soa3(const_cast<double*>(input.positions));
    } else {
      stage_lammps_device_positions<<<atom_blocks, kBlockSize, 0, stream>>>(
          input.nall,
          static_cast<int>(view.atom_capacity),
          input.positions,
          input.position_atom_stride,
          input.position_component_stride,
          view.positions_soa3);
      check_cuda(cudaGetLastError(), "stage device LAMMPS positions");
    }
    const double* staged_positions =
        input.position_atom_stride == 1 &&
                static_cast<std::size_t>(input.position_component_stride) ==
                    view.atom_capacity
            ? input.positions
            : view.positions_soa3;
    if (protocol.spin_mode != 0) {
      stage_lammps_device_spins<<<atom_blocks, kBlockSize, 0, stream>>>(
          input.nall,
          static_cast<int>(view.atom_capacity),
          input.spins,
          input.spin_atom_stride,
          input.spin_component_stride,
          view.spins_soa3,
          workspace.view().types,
          spin_type_active);
      check_cuda(cudaGetLastError(), "stage device LAMMPS spins");
    }

    int filter_warps = kCacheFilterWarpsPerBlock;
    std::size_t filter_shared_bytes = 0;
    configure_staging_shared_memory(
        reinterpret_cast<const void*>(filter_cached_lammps_candidates_warp),
        kCacheFilterWarpsPerBlock,
        ints_per_warp,
        filter_warps,
        filter_shared_bytes);
    const int filter_blocks = (input.inum + filter_warps - 1) / filter_warps;
    filter_cached_lammps_candidates_warp
        <<<filter_blocks,
           filter_warps * kWarpSize,
           filter_shared_bytes,
           stream>>>(
        input.inum,
        static_cast<int>(view.atom_capacity),
        cache->cand_capacity,
        protocol.neighbor_capacity_radial,
        protocol.neighbor_capacity_angular,
        stage_angular ? 1 : 0,
        need_filter_overflow_check ? 1 : 0,
        input.ilist,
        cache->cand_counts,
        cache->cand_slot_major,
        staged_positions,
        static_cast<int>(view.atom_capacity),
        radial_cutoff_sq,
        angular_cutoff_sq,
        view.nn_radial,
        view.nl_radial_slot_major,
        stage_angular ? view.nn_angular : nullptr,
        stage_angular ? view.nl_angular_slot_major : nullptr,
        view.neighbor_overflow);
    check_cuda(cudaGetLastError(), "filter cached device LAMMPS neighbors");
    if (need_filter_overflow_check) {
      check_lammps_overflow_from_device(protocol, view, stream);
    } else if (check_types_only) {
      check_cuda(
          cudaEventSynchronize(cache->type_check_event),
          "synchronize device LAMMPS type overflow");
      if (cache->host_overflow_pinned[0] != 0) {
        const int host_overflow[3] = {cache->host_overflow_pinned[0], 0, 0};
        cudaStreamSynchronize(stream);
        throw_lammps_overflow_error(protocol, host_overflow);
      }
    }
    return;
  }

  const bool do_overflow_check = true;
  check_cuda(
      cudaMemsetAsync(view.neighbor_overflow, 0, 3 * sizeof(int), stream),
      "zero device LAMMPS staging overflow");

  if (input.type_map != nullptr) {
    require_argument(
        input.type_map_length > 0,
        "invalid device LAMMPS type map length");
    stage_lammps_device_types<<<atom_blocks, kBlockSize, 0, stream>>>(
        input.nall,
        input.types,
        input.type_map,
        input.type_map_length,
        protocol.num_types,
        view.types,
        view.neighbor_overflow);
    check_cuda(cudaGetLastError(), "stage device LAMMPS types");
  } else {
    validate_lammps_device_types<<<atom_blocks, kBlockSize, 0, stream>>>(
        input.nall,
        input.types,
        protocol.num_types,
        view.neighbor_overflow);
    check_cuda(cudaGetLastError(), "validate device LAMMPS types");
    workspace.override_types(const_cast<int*>(input.types));
  }

  if (input.position_atom_stride == 1 &&
      static_cast<std::size_t>(input.position_component_stride) ==
          view.atom_capacity) {
    workspace.override_positions_soa3(
        const_cast<double*>(input.positions));
  } else {
    stage_lammps_device_positions<<<atom_blocks, kBlockSize, 0, stream>>>(
        input.nall,
        static_cast<int>(view.atom_capacity),
        input.positions,
        input.position_atom_stride,
        input.position_component_stride,
        view.positions_soa3);
    check_cuda(cudaGetLastError(), "stage device LAMMPS positions");
  }
  const double* staged_positions =
      input.position_atom_stride == 1 &&
              static_cast<std::size_t>(input.position_component_stride) ==
                  view.atom_capacity
          ? input.positions
          : view.positions_soa3;
  if (protocol.spin_mode != 0) {
    stage_lammps_device_spins<<<atom_blocks, kBlockSize, 0, stream>>>(
        input.nall,
        static_cast<int>(view.atom_capacity),
        input.spins,
        input.spin_atom_stride,
        input.spin_component_stride,
        view.spins_soa3, workspace.view().types, spin_type_active);
    check_cuda(cudaGetLastError(), "stage device LAMMPS spins");
  }

  if (use_cache) {
    cache->reset();
    cache->ensure_capacity(view.atom_capacity, 1, stream);
    check_cuda(
        cudaMemsetAsync(cache->max_cand_device, 0, sizeof(int), stream),
        "zero device LAMMPS max candidate");
    constexpr int kScanBlock = 256;
    const int scan_blocks = (input.inum + kScanBlock - 1) / kScanBlock;
    scan_lammps_candidate_max<<<scan_blocks, kScanBlock, 0, stream>>>(
        input.inum,
        input.nlocal,
        input.neighbor_rows,
        input.numneigh_length,
        input.max_neighbors,
        input.ilist,
        input.numneigh,
        cache->max_cand_device,
        view.neighbor_overflow);
    check_cuda(cudaGetLastError(), "scan device LAMMPS candidate max");

    int host_max_cand = 0;
    check_cuda(
        cudaMemcpyAsync(
            &host_max_cand,
            cache->max_cand_device,
            sizeof(int),
            cudaMemcpyDeviceToHost,
            stream),
        "copy device LAMMPS max candidate");
    check_lammps_overflow_from_device(protocol, view, stream);

    cache->ensure_capacity(view.atom_capacity, host_max_cand, stream);
    constexpr int kBuildBlock = 128;
    const int build_blocks = (input.inum + kBuildBlock - 1) / kBuildBlock;
    build_cached_lammps_candidates<<<build_blocks, kBuildBlock, 0, stream>>>(
        input.inum,
        cache->cand_capacity,
        input.nlocal,
        input.nall,
        input.max_neighbors,
        protocol.num_types > 1 ? 1 : 0,
        input.ilist,
        input.numneigh,
        input.neighbors,
        input.neighbor_atom_stride,
        input.neighbor_slot_stride,
        workspace.view().types,
        cache->cand_counts,
        cache->cand_slot_major,
        view.neighbor_overflow);
    check_cuda(cudaGetLastError(), "build cached device LAMMPS candidates");

    int filter_warps = kCacheFilterWarpsPerBlock;
    std::size_t filter_shared_bytes = 0;
    configure_staging_shared_memory(
        reinterpret_cast<const void*>(filter_cached_lammps_candidates_warp),
        kCacheFilterWarpsPerBlock,
        ints_per_warp,
        filter_warps,
        filter_shared_bytes);
    const int filter_blocks = (input.inum + filter_warps - 1) / filter_warps;
    filter_cached_lammps_candidates_warp
        <<<filter_blocks,
           filter_warps * kWarpSize,
           filter_shared_bytes,
           stream>>>(
        input.inum,
        static_cast<int>(view.atom_capacity),
        cache->cand_capacity,
        protocol.neighbor_capacity_radial,
        protocol.neighbor_capacity_angular,
        stage_angular ? 1 : 0,
        1,
        input.ilist,
        cache->cand_counts,
        cache->cand_slot_major,
        staged_positions,
        static_cast<int>(view.atom_capacity),
        radial_cutoff_sq,
        angular_cutoff_sq,
        view.nn_radial,
        view.nl_radial_slot_major,
        stage_angular ? view.nn_angular : nullptr,
        stage_angular ? view.nl_angular_slot_major : nullptr,
        view.neighbor_overflow);
    check_cuda(cudaGetLastError(), "filter rebuilt cached device LAMMPS neighbors");
    check_lammps_overflow_from_device(protocol, view, stream);

    cache->build_id = neighbor_build_id;
    cache->nlocal = input.nlocal;
    cache->nall = input.nall;
    cache->inum = input.inum;
    cache->max_neighbors = input.max_neighbors;
    cache->neighbor_rows = input.neighbor_rows;
    cache->numneigh_length = input.numneigh_length;
    cache->neighbor_atom_stride = input.neighbor_atom_stride;
    cache->neighbor_slot_stride = input.neighbor_slot_stride;
    cache->type_map_length = input.type_map_length;
    cache->ilist = input.ilist;
    cache->numneigh = input.numneigh;
    cache->neighbors = input.neighbors;
    cache->types = input.types;
    cache->type_map = input.type_map;
    cache->workspace_atom_capacity = view.atom_capacity;
    cache->cached_max_cand = host_max_cand;
    cache->valid = true;
    return;
  }

  int staging_warps = kStagingWarpsPerBlock;
  std::size_t staging_shared_bytes = 0;
  configure_staging_shared_memory(
      reinterpret_cast<const void*>(stage_lammps_device_neighbors_dual_slot_major),
      kStagingWarpsPerBlock,
      ints_per_warp,
      staging_warps,
      staging_shared_bytes);
  const int active_blocks = (input.inum + staging_warps - 1) / staging_warps;
  stage_lammps_device_neighbors_dual_slot_major
      <<<active_blocks, staging_warps * kWarpSize, staging_shared_bytes, stream>>>(
      input.inum,
      static_cast<int>(view.atom_capacity),
      input.nlocal,
      input.nall,
      input.neighbor_rows,
      input.numneigh_length,
      protocol.neighbor_capacity_radial,
      protocol.neighbor_capacity_angular,
      input.max_neighbors,
      stage_angular ? 1 : 0,
      check_overflow ? 1 : 0,
      input.ilist,
      input.numneigh,
      input.neighbors,
      input.neighbor_owner,
      input.neighbor_atom_stride,
      input.neighbor_slot_stride,
      staged_positions,
      static_cast<int>(view.atom_capacity),
      radial_cutoff_sq,
      angular_cutoff_sq,
      view.nn_radial,
      view.nl_radial_slot_major,
      stage_angular ? view.nn_angular : nullptr,
      stage_angular ? view.nl_angular_slot_major : nullptr,
      view.neighbor_overflow);
  check_cuda(cudaGetLastError(), "stage device LAMMPS neighbors");

  if (!do_overflow_check) {
    return;
  }
  check_lammps_overflow_from_device(protocol, view, stream);
}

}  // namespace nep_adapters::cuda_backend
