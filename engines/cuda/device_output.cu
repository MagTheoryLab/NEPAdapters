#include "device_operations.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace nep_adapters::cuda_backend {
namespace {

constexpr int kThreads = 256;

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

__device__ __forceinline__ double lammps_voigt_component(
    const double* virial_soa9,
    int atom_stride,
    int atom,
    int component) {
  switch (component) {
    case 0:
      return virial_soa9[atom];
    case 1:
      return virial_soa9[atom_stride + atom];
    case 2:
      return virial_soa9[2 * atom_stride + atom];
    case 3:
      return 0.5 * (virial_soa9[3 * atom_stride + atom] +
                    virial_soa9[6 * atom_stride + atom]);
    case 4:
      return 0.5 * (virial_soa9[4 * atom_stride + atom] +
                    virial_soa9[7 * atom_stride + atom]);
    case 5:
      return 0.5 * (virial_soa9[5 * atom_stride + atom] +
                    virial_soa9[8 * atom_stride + atom]);
  }
  return 0.0;
}

// An empty neighbor row still has ANN bias. Only ilist atoms own energies.
// Partial lists can use the finished descriptor buffer as a membership mask.
__global__ void mask_inactive_potentials(
    int nlocal, int inum, const int* ilist, float* active, double* potential) {
  for (int i = threadIdx.x; i < nlocal; i += blockDim.x) active[i] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < inum; i += blockDim.x) active[ilist[i]] = 1;
  __syncthreads();
  for (int i = threadIdx.x; i < nlocal; i += blockDim.x) {
    if (!active[i]) potential[i] = 0;
  }
}

__global__ void write_lammps_atom_outputs(
    int potential_atom_count,
    int virial_atom_count,
    int spin_transfer_atom_count,
    int atom_stride,
    const double* potential,
    const float* per_atom_virial_float_soa9,
    const float* spin_transfer_soa9,
    double* potential_per_atom,
    double* virials_per_atom9,
    int virial_atom_stride,
    int virial_component_stride,
    double* spin_transfer_per_atom_row_major9,
    int spin_transfer_atom_stride,
    int spin_transfer_component_stride) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= potential_atom_count && atom >= virial_atom_count &&
      atom >= spin_transfer_atom_count) {
    return;
  }

  if (potential_per_atom != nullptr && atom < potential_atom_count) {
    potential_per_atom[atom] = potential[atom];
  }

  if (virials_per_atom9 != nullptr && atom < virial_atom_count) {
    for (int component = 0; component < 9; ++component) {
      virials_per_atom9[
          atom * virial_atom_stride + component * virial_component_stride] =
          static_cast<double>(
              per_atom_virial_float_soa9[component * atom_stride + atom]);
    }
  }
  if (spin_transfer_per_atom_row_major9 != nullptr &&
      atom < spin_transfer_atom_count) {
    for (int component = 0; component < 9; ++component) {
      spin_transfer_per_atom_row_major9[
          atom * spin_transfer_atom_stride +
          component * spin_transfer_component_stride] =
          static_cast<double>(
              spin_transfer_soa9[component * atom_stride + atom]);
    }
  }
}

__global__ void write_lammps_forces(
    int atom_count,
    int atom_stride,
    const double* force_soa3,
    double* forces,
    int force_atom_stride,
    int force_component_stride,
    const double* mforce_soa3,
    double* mforces,
    int mforce_atom_stride,
    int mforce_component_stride,
    const int* types,
    const int* spin_dof_type_active) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= atom_count) {
    return;
  }

  forces[atom * force_atom_stride] = force_soa3[atom];
  forces[atom * force_atom_stride + force_component_stride] =
      force_soa3[atom_stride + atom];
  forces[atom * force_atom_stride + 2 * force_component_stride] =
      force_soa3[2 * atom_stride + atom];

  if (mforces != nullptr) {
    if (spin_dof_type_active && !spin_dof_type_active[types[atom]]) {
      mforces[atom * mforce_atom_stride] = 0.0;
      mforces[atom * mforce_atom_stride + mforce_component_stride] = 0.0;
      mforces[atom * mforce_atom_stride + 2 * mforce_component_stride] = 0.0;
    } else {
      mforces[atom * mforce_atom_stride] = mforce_soa3[atom];
      mforces[atom * mforce_atom_stride + mforce_component_stride] =
          mforce_soa3[atom_stride + atom];
      mforces[atom * mforce_atom_stride + 2 * mforce_component_stride] =
          mforce_soa3[2 * atom_stride + atom];
    }
  }
}

__global__ void reduce_lammps_partial_sums(
    int nlocal,
    int virial_atom_count,
    int atom_stride,
    int partial_block_count,
    const double* potential,
    const double* virial_soa9,
    double* partial_sums) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  const int component = blockIdx.y;
  double sum = 0.0;
  if (component == 0) {
    if (atom < nlocal) {
      sum = potential[atom];
    }
  } else {
    if (atom < virial_atom_count) {
      sum = lammps_voigt_component(
          virial_soa9,
          atom_stride,
          atom,
          component - 1);
    }
  }

  extern __shared__ double partial[];
  partial[threadIdx.x] = sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    partial_sums[
        static_cast<std::size_t>(component) * partial_block_count + blockIdx.x] =
        partial[0];
  }
}

__global__ void finalize_lammps_totals(
    int partial_block_count,
    const double* partial_sums,
    double* total_potential,
    double* total_virial6) {
  const int component = blockIdx.x;
  double sum = 0.0;
  for (int block = threadIdx.x; block < partial_block_count; block += blockDim.x) {
    sum += partial_sums[
        static_cast<std::size_t>(component) * partial_block_count + block];
  }

  extern __shared__ double partial[];
  partial[threadIdx.x] = sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x != 0) {
    return;
  }
  if (component == 0) {
    *total_potential = partial[0];
    return;
  }
  total_virial6[component - 1] = partial[0];
}

__device__ __forceinline__ int public_virial_to_internal(int component) {
  constexpr int map[] = {0, 3, 4, 6, 1, 5, 7, 8, 2};
  return map[component];
}

__global__ void pack_batched_atom_outputs(
    int atom_count,
    int atom_stride,
    const double* force_soa3,
    const double* mforce_soa3,
    const double* virial_soa9,
    double* output_forces_aos3,
    double* output_mforces_aos3,
    double* output_virials_per_atom_row_major9) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= atom_count) {
    return;
  }

  output_forces_aos3[3 * atom + 0] = force_soa3[atom];
  output_forces_aos3[3 * atom + 1] = force_soa3[atom_stride + atom];
  output_forces_aos3[3 * atom + 2] = force_soa3[2 * atom_stride + atom];
  if (output_mforces_aos3 != nullptr && mforce_soa3 != nullptr) {
    output_mforces_aos3[3 * atom + 0] = mforce_soa3[atom];
    output_mforces_aos3[3 * atom + 1] = mforce_soa3[atom_stride + atom];
    output_mforces_aos3[3 * atom + 2] =
        mforce_soa3[2 * atom_stride + atom];
  }

  for (int component = 0; component < 9; ++component) {
    const int internal = public_virial_to_internal(component);
    output_virials_per_atom_row_major9[9 * atom + component] =
        virial_soa9[internal * atom_stride + atom];
  }
}

__global__ void reduce_batched_structure_outputs(
    int structure_count,
    int atom_stride,
    const int* structure_atom_counts,
    const int* structure_atom_offsets,
    const double* potential,
    const double* virial_soa9,
    double* structure_energy,
    double* structure_virial_row_major9) {
  const int structure = blockIdx.x;
  const int quantity = blockIdx.y;
  if (structure >= structure_count || quantity >= 10) {
    return;
  }

  const int atom_count = structure_atom_counts[structure];
  const int atom_offset = structure_atom_offsets[structure];
  double sum = 0.0;
  for (int local = threadIdx.x; local < atom_count; local += blockDim.x) {
    const int atom = atom_offset + local;
    if (quantity == 0) {
      sum += potential[atom];
    } else {
      const int internal = public_virial_to_internal(quantity - 1);
      sum += virial_soa9[internal * atom_stride + atom];
    }
  }

  extern __shared__ double partial[];
  partial[threadIdx.x] = sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    if (quantity == 0) {
      structure_energy[structure] = partial[0];
    } else {
      structure_virial_row_major9[9 * structure + (quantity - 1)] = partial[0];
    }
  }
}

}  // namespace

void prepare_batched_outputs(
    int structure_count,
    int atom_count,
    DeviceWorkspace& workspace) {
  require(structure_count > 0, "structure_count must be positive");
  require(atom_count > 0, "atom_count must be positive");
  const DeviceWorkspaceView view = workspace.view();
  require(static_cast<std::size_t>(atom_count) <= view.atom_capacity,
          "atom_count exceeds workspace atom capacity");
  require(static_cast<std::size_t>(structure_count) <= view.structure_capacity,
          "structure_count exceeds workspace structure capacity");
  require(view.structure_atom_counts != nullptr,
          "workspace missing structure atom counts");
  require(view.structure_atom_offsets != nullptr,
          "workspace missing structure atom offsets");
  require(view.potential != nullptr, "workspace missing potential");
  require(view.force_soa3 != nullptr, "workspace missing force output");
  require(view.virial_soa9 != nullptr, "workspace missing virial output");
  require(view.output_forces_aos3 != nullptr, "workspace missing packed forces");
  require(view.output_virials_per_atom_row_major9 != nullptr,
          "workspace missing packed per-atom virials");
  require(view.structure_energy != nullptr, "workspace missing structure energy");
  require(view.structure_virial_row_major9 != nullptr,
          "workspace missing structure virial");

  const int atom_blocks = (atom_count + kThreads - 1) / kThreads;
  pack_batched_atom_outputs<<<atom_blocks, kThreads>>>(
      atom_count,
      static_cast<int>(view.atom_capacity),
      view.force_soa3,
      view.mforce_soa3,
      view.virial_soa9,
      view.output_forces_aos3,
      view.output_mforces_aos3,
      view.output_virials_per_atom_row_major9);
  check_cuda(cudaGetLastError(), "pack batched atom outputs");

  const dim3 reduce_blocks(structure_count, 10);
  reduce_batched_structure_outputs<<<
      reduce_blocks,
      kThreads,
      kThreads * sizeof(double)>>>(
      structure_count,
      static_cast<int>(view.atom_capacity),
      view.structure_atom_counts,
      view.structure_atom_offsets,
      view.potential,
      view.virial_soa9,
      view.structure_energy,
      view.structure_virial_row_major9);
  check_cuda(cudaGetLastError(), "reduce batched structure outputs");
  check_cuda(cudaDeviceSynchronize(), "prepare batched outputs");
}

void prepare_lammps_per_atom_virial_sink(
    int atom_count,
    DeviceWorkspace& workspace,
    cudaStream_t stream) {
  require(atom_count >= 0, "atom_count must be non-negative");
  const DeviceWorkspaceView view = workspace.view();
  require(static_cast<std::size_t>(atom_count) <= view.atom_capacity,
          "atom_count exceeds workspace atom capacity");
  require(view.per_atom_virial_float_soa9 != nullptr,
          "workspace missing per-atom virial sink");
  check_cuda(
      cudaMemsetAsync(
          view.per_atom_virial_float_soa9,
          0,
          9 * view.atom_capacity * sizeof(float),
          stream),
      "clear per-atom virial sink");
}

void write_lammps_device_outputs(
    const NepaLammpsDeviceNeighborInput& input,
    const NepaLammpsDeviceNeighborResult& result,
    DeviceWorkspace& workspace,
    const int* spin_dof_type_active,
    cudaStream_t stream) {
  require(input.nlocal >= 0, "negative nlocal");
  require(input.nall >= input.nlocal, "nall must be at least nlocal");
  const bool write_totals =
      result.total_potential != nullptr || result.total_virial6 != nullptr;
  require(!write_totals ||
              (result.total_potential != nullptr &&
               result.total_virial6 != nullptr),
          "incomplete device total output");
  require(result.forces != nullptr, "missing device force output");
  require(result.force_atom_stride > 0, "invalid force atom stride");
  require(result.force_component_stride > 0, "invalid force component stride");
  if (result.mforces != nullptr) {
    require(result.mforce_atom_stride > 0, "invalid mforce atom stride");
    require(result.mforce_component_stride > 0, "invalid mforce component stride");
  }
  if (result.virials_per_atom9 != nullptr) {
    require(result.virial_atom_stride > 0, "invalid virial atom stride");
    require(result.virial_component_stride > 0, "invalid virial component stride");
  }
  if (result.spin_transfer_per_atom_row_major9 != nullptr) {
    require(result.spin_transfer_atom_stride > 0,
            "invalid spin-transfer atom stride");
    require(result.spin_transfer_component_stride > 0,
            "invalid spin-transfer component stride");
  }

  const DeviceWorkspaceView view = workspace.view();
  require(static_cast<std::size_t>(input.nall) <= view.atom_capacity,
          "nall exceeds workspace atom capacity");
  require(view.potential != nullptr, "workspace missing potential");
  require(view.force_soa3 != nullptr, "workspace missing force output");
  if (result.mforces != nullptr) {
    require(view.mforce_soa3 != nullptr, "workspace missing mforce output");
  }
  require(view.virial_soa9 != nullptr, "workspace missing virial output");
  if (result.virials_per_atom9 != nullptr) {
    require(view.per_atom_virial_float_soa9 != nullptr,
            "workspace missing per-atom virial sink");
  }
  if (result.spin_transfer_per_atom_row_major9 != nullptr) {
    require(view.spin_transfer_soa9 != nullptr,
            "workspace missing spin-transfer output");
  }
  if (write_totals) {
    require(view.lammps_partial_sums != nullptr,
            "workspace missing LAMMPS reduction partials");
  }

  const int force_blocks = (input.nall + kThreads - 1) / kThreads;
  if (force_blocks > 0) {
    // Ghost contributions are returned for LAMMPS reverse communication too.
    // Mask every output atom for mforces, not only local descriptor centers.
    write_lammps_forces<<<force_blocks, kThreads, 0, stream>>>(
        input.nall,
        static_cast<int>(view.atom_capacity),
        view.force_soa3,
        result.forces,
        result.force_atom_stride,
        result.force_component_stride,
        result.mforces != nullptr ? view.mforce_soa3 : nullptr,
        result.mforces,
        result.mforce_atom_stride,
        result.mforce_component_stride,
        result.mforces != nullptr ? view.types : nullptr,
        result.mforces != nullptr ? spin_dof_type_active : nullptr);
    check_cuda(cudaGetLastError(), "write device LAMMPS forces");
  }

  if (input.inum < input.nlocal && (write_totals || result.potential_per_atom)) {
    mask_inactive_potentials<<<1, kThreads, 0, stream>>>(
        input.nlocal, input.inum, input.ilist, view.descriptors, view.potential);
    check_cuda(cudaGetLastError(), "mask inactive LAMMPS potentials");
  }

  const int virial_output_atom_count =
      result.virials_per_atom9 != nullptr ? input.nall : 0;
  const int spin_transfer_output_atom_count =
      result.spin_transfer_per_atom_row_major9 != nullptr ? input.nall : 0;
  const int atom_output_count =
      std::max(
          input.nlocal,
          std::max(
              virial_output_atom_count,
              spin_transfer_output_atom_count));
  const int atom_blocks = (atom_output_count + kThreads - 1) / kThreads;
  if (atom_blocks > 0 &&
      (result.potential_per_atom != nullptr ||
       result.virials_per_atom9 != nullptr ||
       result.spin_transfer_per_atom_row_major9 != nullptr)) {
    write_lammps_atom_outputs<<<atom_blocks, kThreads, 0, stream>>>(
        input.nlocal,
        virial_output_atom_count,
        spin_transfer_output_atom_count,
        static_cast<int>(view.atom_capacity),
        view.potential,
        view.per_atom_virial_float_soa9,
        view.spin_transfer_soa9,
        result.potential_per_atom,
        result.virials_per_atom9,
        result.virial_atom_stride,
        result.virial_component_stride,
        result.spin_transfer_per_atom_row_major9,
        result.spin_transfer_atom_stride,
        result.spin_transfer_component_stride);
    check_cuda(cudaGetLastError(), "write device LAMMPS atom outputs");
  }

  if (!write_totals) {
    return;
  }

  if (input.nlocal == 0) {
    check_cuda(
        cudaMemsetAsync(result.total_potential, 0, sizeof(double), stream),
        "clear empty device LAMMPS total potential");
    check_cuda(
        cudaMemsetAsync(result.total_virial6, 0, 6 * sizeof(double), stream),
        "clear empty device LAMMPS total virial");
    return;
  }

  const int virial_atom_count = input.nlocal;
  const int reduction_atom_count = input.nlocal;
  const int partial_blocks = (reduction_atom_count + kThreads - 1) / kThreads;
  const dim3 reduction_grid(partial_blocks, 7);
  reduce_lammps_partial_sums<<<
      reduction_grid,
      kThreads,
      kThreads * sizeof(double),
      stream>>>(
      input.nlocal,
      virial_atom_count,
      static_cast<int>(view.atom_capacity),
      partial_blocks,
      view.potential,
      view.virial_soa9,
      view.lammps_partial_sums);
  check_cuda(cudaGetLastError(), "reduce device LAMMPS partial sums");

  finalize_lammps_totals<<<7, kThreads, kThreads * sizeof(double), stream>>>(
      partial_blocks,
      view.lammps_partial_sums,
      result.total_potential,
      result.total_virial6);
  check_cuda(cudaGetLastError(), "finalize device LAMMPS totals");
}

}  // namespace nep_adapters::cuda_backend
