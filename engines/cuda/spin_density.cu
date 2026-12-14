#include "device_operations.hpp"
#include "simulation_box_device.cuh"
#include "spin_density_kernels.cuh"
#include "spin_density_md_layouts.cuh"
#include "spin_md_projection.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace nep_adapters::spin_density::md {
bool prefer_ghost_coordinates(const View& layout) {
  const int ranks = layout.lmax + 1;
  // Keep the existing launch for scalar single-channel work and large matrices.
  return (ranks > 1 || layout.channels > 1) &&
    ranks * ranks * layout.spin_components <= 10 * SpinProjection::width;
}
}  // namespace nep_adapters::spin_density::md

namespace nep_adapters::cuda_backend {
void launch_spin_md_L0(const ModelProtocol&, int, const SimulationBox&,
    const DeviceModelView&, const DeviceWorkspaceView&, bool, int, bool, cudaStream_t);

namespace {
void check_launch() {
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("density spin kernel: ") + cudaGetErrorString(status));
  }
}

int grid_blocks(int count, int per_atom_threads, int block_size) {
  const std::size_t total =
      static_cast<std::size_t>(count) * static_cast<std::size_t>(per_atom_threads);
  return static_cast<int>((total + static_cast<std::size_t>(block_size) - 1) /
                          static_cast<std::size_t>(block_size));
}

__global__ void add_spin_wall(int count, int atom_count, int stride, int num_types,
    const int* centers, const int* types, const double* spins,
    const detail::SpinWall* walls, double* potential, double* mforce) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int atom = centers ? centers[i] : i;
  if (atom < 0 || atom >= atom_count) return;
  const int type = types[atom];
  if (type < 0 || type >= num_types) return;
  const auto& wall = walls[type];
  if (!wall.enabled()) return;
  const double spin[3] = {spins[atom], spins[stride + atom], spins[2 * stride + atom]};
  double field[3];
  const double energy = evaluate_spin_wall(wall, spin, field);
  if (potential) potential[atom] += energy;
  for (int d = 0; d < 3; ++d) mforce[d * stride + atom] += field[d];
}

// The structural radial list includes edges between the spin and structural cutoffs.
template<class Real>
__global__ void compact_spin_neighbors(int count, int n, int types, SimulationBox default_box,
    int neighbor_source, const int* atom_to_structure, const double* boxes, const double* inverses,
    const int* pbc, const double* x, const int* type, const float* cutoff, const int* nn,
    const int* nl, int* spin_nn, int* spin_nl) {
  constexpr unsigned mask = 0xffffffffu;
  const int thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = thread / 32, lane = thread % 32;
  if (i >= count) return;

  SimulationBox box = default_box;
  if (neighbor_source == 0 && atom_to_structure && boxes)
    box = load_structure_box(atom_to_structure[i], boxes, inverses, pbc);
  const int num = nn[i], pair = type[i] * types;
  const double xi = x[i], yi = x[n + i], zi = x[2 * n + i];
  int written = 0;
  for (int start = 0; start < num; start += 32) {
    int j = 0;
    bool keep = false;
    if (start + lane < num) {
      j = nl[(start + lane) * n + i];
      const double dx = x[j] - xi, dy = x[n + j] - yi, dz = x[2 * n + j] - zi;
      Real rx = dx, ry = dy, rz = dz;
      if (neighbor_source == 0) minimum_image_delta(box, dx, dy, dz, rx, ry, rz);
      const Real r = sqrt(rx * rx + ry * ry + rz * rz);
      keep = r > Real(1e-12) && r < cutoff[pair + type[j]];
    }
    const unsigned accepted = __ballot_sync(mask, keep);
    if (keep) {
      const unsigned lower = (1u << lane) - 1u;
      spin_nl[(written + __popc(accepted & lower)) * n + i] = j;
    }
    written += __popc(accepted);
  }
  if (lane == 0) spin_nn[i] = written;
}

// Size the shared tiles for the participating warps. A single warp per
// atom uses the independent path and needs no block barriers.
// Pass both dimensions as tags so MSVC never reads a captured template argument.
template<int MaxGroups, int MinGroups = 2, class Width, class Launch>
void dispatch_channel_groups(int groups, Width width, const Launch& launch) {
  if constexpr (MaxGroups >= MinGroups) {
    if (groups == MaxGroups) {
      launch(width, std::integral_constant<int, MaxGroups>{});
      return;
    }
    dispatch_channel_groups<MaxGroups - 1, MinGroups>(groups, width, launch);
  } else {
    launch(width, std::integral_constant<int, 1>{});
  }
}

template<bool FactorCenter = false, bool CenterVirial = false, class Layout>
void launch(Layout layout, const ModelProtocol& p, int count, const SimulationBox& box,
            const DeviceModelView& m, const DeviceWorkspaceView& w, bool backward,
            VirialTarget target = VirialTarget::none, bool transfer = false,
            cudaStream_t stream = nullptr) {
  const int stride = static_cast<int>(w.atom_capacity);
  const int plane = stride * p.neighbor_capacity_radial;
  spin_density::Geometry geometry{box, w.neighbor_source, w.atom_to_structure,
    w.boxes_row_major9, w.box_inverse_row_major9, w.pbc_flags3};
  if (count <= 0) return;

  const int mode = target == VirialTarget::none ? 0 : target == VirialTarget::center_atom ? 1 :
    target == VirialTarget::neighbor_atom ? 2 : 3;

  // General L=1 tiled/fused path (any channels, order, SOC/NoSOC).
  if constexpr (Layout::tile == 1 && Layout::harmonic_capacity == 4) {
    if (!backward) {
      const int blocks = grid_blocks(count, layout.channels * 4, 128);
      spin_density::descriptors_l1_tiled<Layout, 4><<<blocks, 128, 0, stream>>>(
          layout, count, stride, p.struct_descriptor_dim,
          p.num_types, p.spin_basis_size, geometry,
          w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
          w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
          m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.descriptors);
    } else {
      const int num_chunks = (layout.channels + 3) / 4;
      constexpr int kBlock = 64;
      const int blocks = grid_blocks(count, num_chunks * 8, kBlock);
      spin_density::forces_l1_fused<Layout, CenterVirial, 8, kBlock><<<blocks, kBlock, 0, stream>>>(
          layout, count, stride, p.struct_descriptor_dim,
          p.num_types, p.spin_basis_size, geometry,
          w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
          w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
          m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.fp,
          w.force_soa3, w.mforce_soa3, w.virial_soa9, mode, w.per_atom_virial_float_soa9,
          transfer ? w.spin_transfer_soa9 : nullptr);
    }
    check_launch();
    return;
  }

  // General L=2,3 S<=2 edge-parallel / warp & half-warp fused path (any channels, SOC/NoSOC).
  if constexpr (Layout::tile == 1 &&
                (Layout::harmonic_capacity == 9 || Layout::harmonic_capacity == 16) &&
                Layout::spin_capacity <= 10) {
    constexpr int kMaxL = (Layout::harmonic_capacity == 9) ? 2 : 3;
    if constexpr (kMaxL == 2) {
      constexpr int kMaxChunk = 3;
      const int num_chunks = (layout.channels + kMaxChunk - 1) / kMaxChunk;
      if (!backward) {
        if (layout.channels >= 2) {
          constexpr int kBlock = 128;
          const int blocks = grid_blocks(count, num_chunks * 32, kBlock);
          spin_density::descriptors_s2_c3_warp<Layout, FactorCenter, kBlock><<<blocks, kBlock, 0, stream>>>(
              layout, count, stride, p.struct_descriptor_dim,
              p.num_types, p.spin_basis_size, geometry,
              w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
              w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
              m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.descriptors,
              m.spin_coop_index, m.spin_fwd_terms);
        } else {
          constexpr int kBlock = 64;
          const int blocks = grid_blocks(count, 16, kBlock);
          spin_density::descriptors_s2_halfwarp<Layout, 2, 1, kBlock><<<blocks, kBlock, 0, stream>>>(
              layout, count, stride, p.struct_descriptor_dim,
              p.num_types, p.spin_basis_size, geometry,
              w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
              w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
              m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.descriptors,
              m.spin_coop_index, m.spin_fwd_terms);
        }
      } else {
        constexpr int kBlock = 64;
        const int blocks = grid_blocks(count, num_chunks * 8, kBlock);
        spin_density::forces_s2_fused<Layout, 2, kMaxChunk, CenterVirial, 8, kBlock><<<blocks, kBlock, 0, stream>>>(
            layout, count, stride, p.struct_descriptor_dim,
            p.num_types, p.spin_basis_size, geometry,
            w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
            w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
            m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.fp,
            w.force_soa3, w.mforce_soa3, w.virial_soa9, mode, w.per_atom_virial_float_soa9,
            transfer ? w.spin_transfer_soa9 : nullptr, m.spin_coop_index, m.spin_rev_terms);
      }
    } else {
      if (layout.channels == 1) {
        constexpr int kMaxChunk = 1;
        constexpr int kBlock = 64;
        if (!backward) {
          const int blocks = grid_blocks(count, 16, kBlock);
          spin_density::descriptors_s2_halfwarp<Layout, 3, kMaxChunk, kBlock><<<blocks, kBlock, 0, stream>>>(
              layout, count, stride, p.struct_descriptor_dim,
              p.num_types, p.spin_basis_size, geometry,
              w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
              w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
              m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.descriptors,
              m.spin_coop_index, m.spin_fwd_terms);
        } else {
          const int blocks = grid_blocks(count, 8, kBlock);
          spin_density::forces_s2_fused<Layout, 3, kMaxChunk, CenterVirial, 8, kBlock><<<blocks, kBlock, 0, stream>>>(
              layout, count, stride, p.struct_descriptor_dim,
              p.num_types, p.spin_basis_size, geometry,
              w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
              w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
              m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.fp,
              w.force_soa3, w.mforce_soa3, w.virial_soa9, mode, w.per_atom_virial_float_soa9,
              transfer ? w.spin_transfer_soa9 : nullptr, m.spin_coop_index, m.spin_rev_terms);
        }
      } else {
        constexpr int kMaxChunk = 2;
        constexpr int kBlock = 64;
        const int num_chunks = (layout.channels + kMaxChunk - 1) / kMaxChunk;
        if (!backward) {
          const int blocks = grid_blocks(count, num_chunks * 16, kBlock);
          spin_density::descriptors_s2_halfwarp<Layout, 3, kMaxChunk, kBlock><<<blocks, kBlock, 0, stream>>>(
              layout, count, stride, p.struct_descriptor_dim,
              p.num_types, p.spin_basis_size, geometry,
              w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
              w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
              m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.descriptors,
              m.spin_coop_index, m.spin_fwd_terms);
        } else {
          const int blocks = grid_blocks(count, num_chunks * 8, kBlock);
          spin_density::forces_s2_fused<Layout, 3, kMaxChunk, CenterVirial, 8, kBlock><<<blocks, kBlock, 0, stream>>>(
              layout, count, stride, p.struct_descriptor_dim,
              p.num_types, p.spin_basis_size, geometry,
              w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
              w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
              m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.fp,
              w.force_soa3, w.mforce_soa3, w.virial_soa9, mode, w.per_atom_virial_float_soa9,
              transfer ? w.spin_transfer_soa9 : nullptr, m.spin_coop_index, m.spin_rev_terms);
        }
      }
    }
    check_launch();
    return;
  }

  // General L>=2 warp-cooperative path (L=4 any order, or L=2,3 with S>=3, any channels, SOC/NoSOC).
  if constexpr (Layout::tile == 1 && Layout::harmonic_capacity >= 9) {
    static constexpr int max_channels = 9;  // spin_n_max <= 8 in supports_cuda_spin_shape
    if (!backward) {
      if (layout.channels == 1) {
        constexpr int kBlock = 128;
        const int warp_blocks = grid_blocks(count, 32, kBlock);
        spin_density::descriptors_components_fast<Layout, 1, kBlock><<<warp_blocks, kBlock, 0, stream>>>(
            layout, count, stride, p.struct_descriptor_dim,
            p.num_types, p.spin_basis_size, geometry,
            w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
            w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
            m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.descriptors,
            m.spin_coop_index, m.spin_fwd_terms, m.spin_forward);
      } else {
        using Width = std::integral_constant<int, 2>;
        const int num_chunks = (layout.channels + Width::value - 1) / Width::value;
        constexpr int max_groups = (max_channels + Width::value - 1) / Width::value;
        dispatch_channel_groups<max_groups>(num_chunks, Width{}, [&](auto width, auto group_count) {
          constexpr int kMaxChunk = decltype(width)::value;
          constexpr int warps = decltype(group_count)::value;
          constexpr int threads = warps > 1 ? warps * 32 : 64;
          const int blocks = warps > 1 ? count : grid_blocks(count, num_chunks * 32, threads);
          spin_density::descriptors_components_fast<Layout, kMaxChunk, threads, warps>
              <<<blocks, threads, 0, stream>>>(
              layout, count, stride, p.struct_descriptor_dim,
              p.num_types, p.spin_basis_size, geometry,
              w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
              w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
              m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.descriptors,
              m.spin_coop_index, m.spin_fwd_terms, m.spin_forward);
        });
      }
      check_launch();
    } else {
      const auto launch_chunk = [&](auto width, int first, int chunks) {
        constexpr int chunk = decltype(width)::value;
        constexpr int max_groups = chunk == 1 ? 1 : max_channels / chunk;
        // In the V100 sweep, sharing between just two warps paid off only
        // for small density matrices (up to 2 KiB per channel).
        constexpr int entries = Layout::spin_capacity * (Layout::harmonic_capacity | 1);
        constexpr int min_groups = entries * sizeof(float) > 2048 ? 3 : 2;
        dispatch_channel_groups<max_groups, min_groups>(chunks, width, [&](auto chunk_tag, auto group_count) {
          constexpr int kMaxChunk = decltype(chunk_tag)::value;
          constexpr int warps = decltype(group_count)::value;
          constexpr int threads = warps > 1 ? warps * 32 : (kMaxChunk == 1 ? 128 : 64);
          const int blocks = warps > 1 ? count : grid_blocks(count, chunks * 32, threads);
          spin_density::forces_components<Layout, CenterVirial, kMaxChunk, threads, warps>
              <<<blocks, threads, 0, stream>>>(
              layout, first, chunks, count, stride, p.struct_descriptor_dim,
              p.num_types, p.spin_basis_size, geometry,
              w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
              w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
              m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.fp,
              w.force_soa3, w.mforce_soa3, w.virial_soa9, mode, w.per_atom_virial_float_soa9,
              transfer ? w.spin_transfer_soa9 : nullptr, m.spin_coop_index, m.spin_rev_terms,
              p.spin_soc != 0, m.spin_transpose);
          check_launch();
        });
      };
      // Prefer a single launch of full channel groups. Mix widths only to avoid a partial group.
      const int channels = layout.channels;
      if (channels == 1) {
        launch_chunk(std::integral_constant<int, 1>{}, 0, 1);
      } else if (channels % 3 == 0) {
        launch_chunk(std::integral_constant<int, 3>{}, 0, channels / 3);
      } else if (channels % 2 == 0) {
        launch_chunk(std::integral_constant<int, 2>{}, 0, channels / 2);
      } else {
        const int pairs = 3 - channels % 3;
        launch_chunk(std::integral_constant<int, 2>{}, 0, pairs);
        launch_chunk(std::integral_constant<int, 3>{}, 2 * pairs, (channels - 2 * pairs) / 3);
      }
    }
    return;
  }

  // Compiled 3-channel L=2 S=2 MD layouts (both SOC and NoSOC).
  const int blocks = grid_blocks(count, layout.channels * Layout::tile, 128);
  if (!blocks) return;
  if (!backward) {
    spin_density::descriptors<Layout, FactorCenter><<<blocks, 128, 0, stream>>>(layout, count, stride, p.struct_descriptor_dim,
      p.num_types, p.spin_basis_size, geometry,
      w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
      w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
      m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.descriptors);
  } else {
    if constexpr (Layout::contracted == 1 &&
                  Layout::tile >= 4 && Layout::harmonic_capacity == 9 &&
                  Layout::spin_capacity == 10) {
      if (layout.channels == 3) {
        constexpr int kFusedBlock = 64;
        const int fused_blocks = grid_blocks(count, Layout::tile, kFusedBlock);
        if (fused_blocks > 0) {
          spin_density::forces_fused3<Layout, CenterVirial, FactorCenter, kFusedBlock><<<fused_blocks, kFusedBlock, 0, stream>>>(
              layout, count, stride, p.struct_descriptor_dim,
              p.num_types, p.spin_basis_size, geometry,
              w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
              w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
              m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.fp,
              w.force_soa3, w.mforce_soa3, w.virial_soa9, mode, w.per_atom_virial_float_soa9,
              transfer ? w.spin_transfer_soa9 : nullptr);
          check_launch();
        }
        return;
      }
    }
    spin_density::forces<Layout, CenterVirial, FactorCenter><<<blocks, 128, 0, stream>>>(layout, count, stride, p.struct_descriptor_dim,
      p.num_types, p.spin_basis_size, geometry,
      w.types, m.spin_dof_type_active, w.positions_soa3, w.spins_soa3,
      w.nn_radial, w.nl_radial_slot_major, nullptr, plane, m.spin_cutoff_pair,
      m.spin_radial_coefficients, m.spin_parameters, w.spin_moments, w.fp,
      w.force_soa3, w.mforce_soa3, w.virial_soa9, mode, w.per_atom_virial_float_soa9,
      transfer ? w.spin_transfer_soa9 : nullptr);
  }
  check_launch();
}

template<bool CenterVirial = false>
void dispatch(const ModelProtocol& p, int count, const SimulationBox& box,
              const DeviceModel& model, DeviceWorkspace& workspace, bool backward,
              VirialTarget target = VirialTarget::none, bool transfer = false,
              cudaStream_t stream = nullptr) {
  const auto m = model.view();
  auto w = workspace.view();
  if (!p.spin_mode || !supports_cuda_spin_shape(p) || !w.spin_moments ||
      count < 0 || static_cast<std::size_t>(count) > w.atom_capacity)
    throw std::runtime_error("invalid density spin workspace or protocol");
  if (!count) return;
  if (w.spin_nn) {
    if (!backward) {
      const int stride = static_cast<int>(w.atom_capacity);
      compact_spin_neighbors<float><<<(count + 3) / 4, 128, 0, stream>>>(
          count, stride, p.num_types, box,
          w.neighbor_source, w.atom_to_structure, w.boxes_row_major9,
          w.box_inverse_row_major9, w.pbc_flags3,
          w.positions_soa3, w.types, m.spin_cutoff_pair,
          w.nn_radial, w.nl_radial_slot_major, w.spin_nn, w.spin_nl);
      check_launch();
    }
    w.nn_radial = w.spin_nn;
    w.nl_radial_slot_major = w.spin_nl;
  }

  if (p.spin_l_max == 0) {
    const int mode = target == VirialTarget::none ? 0 : target == VirialTarget::center_atom ? 1 :
      target == VirialTarget::neighbor_atom ? 2 : 3;
    launch_spin_md_L0(p, count, box, m, w, backward, mode, transfer, stream);
    check_launch();
    return;
  }

  if (p.spin_n_max == 2 && p.spin_l_max == 2 && p.spin_order == 2) {
    if (p.spin_soc) {
      if (backward) {
        launch<true, CenterVirial>(spin_density::MDLayoutSOC<8>{}, p, count, box, m, w, backward, target, transfer, stream);
      } else {
        launch<true, CenterVirial>(spin_density::MDLayoutSOC<4>{}, p, count, box, m, w, backward, target, transfer, stream);
      }
    } else if (backward) {
      launch<true, CenterVirial>(spin_density::MDLayoutNoSOC<8>{}, p, count, box, m, w, backward, target, transfer, stream);
    } else {
      launch<true, CenterVirial>(spin_density::RuntimeLayout<100, true, 10, 9>(m.spin_layout), p, count, box, m, w, backward, target, transfer, stream);
    }
  } else if (p.spin_l_max == 1) {
    launch<false, CenterVirial>(spin_density::RuntimeLayout<16, true, 9, 4>(m.spin_layout), p, count, box, m, w, backward, target, transfer, stream);
  } else if (p.spin_l_max == 2) {
    if (m.spin_layout.spin_components <= 10)
      launch<false, CenterVirial>(spin_density::RuntimeLayout<100, true, 10, 9>(m.spin_layout), p, count, box, m, w, backward, target, transfer, stream);
    else
      launch<false, CenterVirial>(spin_density::RuntimeLayout<100, true, 20, 9>(m.spin_layout), p, count, box, m, w, backward, target, transfer, stream);
  } else if (p.spin_l_max == 3) {
    if (m.spin_layout.spin_components <= 10)
      launch<false, CenterVirial>(spin_density::RuntimeLayout<256, true, 10, 16>(m.spin_layout), p, count, box, m, w, backward, target, transfer, stream);
    else
      launch<false, CenterVirial>(spin_density::RuntimeLayout<256, true, 27, 16>(m.spin_layout), p, count, box, m, w, backward, target, transfer, stream);
  } else {
    // The smaller basis reduces descriptor work, but raises register pressure in the force kernel.
    if (!backward && m.spin_layout.spin_components <= 4)
      launch<false, CenterVirial>(spin_density::RuntimeLayout<128, true, 4, 25>(m.spin_layout), p, count, box, m, w, backward, target, transfer, stream);
    else if (m.spin_layout.spin_components <= 10)
      launch<false, CenterVirial>(spin_density::RuntimeLayout<256, true, 10, 25>(m.spin_layout), p, count, box, m, w, backward, target, transfer, stream);
    else if (m.spin_layout.components <= 128)
      launch<false, CenterVirial>(spin_density::RuntimeLayout<128, true, 35, 25>(m.spin_layout), p, count, box, m, w, backward, target, transfer, stream);
    else
      launch<false, CenterVirial>(spin_density::RuntimeLayout<625, true, 35, 25>(m.spin_layout), p, count, box, m, w, backward, target, transfer, stream);
  }
}
}  // namespace

void accumulate_spin_wall_on_device(
    int atom_count, int num_types, const int* centers, int center_count,
    const detail::SpinWall* walls,
    const DeviceWorkspaceView& workspace, bool store_potential,
    cudaStream_t stream) {
  if (!center_count) return;
  add_spin_wall<<<(center_count + 127) / 128, 128, 0, stream>>>(
      center_count, atom_count, static_cast<int>(workspace.atom_capacity), num_types, centers,
      workspace.types, workspace.spins_soa3, walls,
      store_potential ? workspace.potential : nullptr, workspace.mforce_soa3);
  check_launch();
}

void build_spin_descriptors_on_device(const ModelProtocol& p, int count,
  const SimulationBox& box, const DeviceModel& m, DeviceWorkspace& w,
  cudaStream_t stream) {
  dispatch(p, count, box, m, w, false, VirialTarget::none, false, stream);
}

void accumulate_spin_forces_on_device(const ModelProtocol& p, int count,
  const SimulationBox& box, const DeviceModel& m, DeviceWorkspace& w,
  VirialTarget target, bool transfer, bool, SpinForceTimings* timings,
  cudaStream_t stream) {
  if (transfer) {
    const auto view = w.view();
    if (!view.spin_transfer_soa9)
      throw std::runtime_error("density spin workspace is missing spin-transfer storage");
    const auto status = cudaMemsetAsync(
      view.spin_transfer_soa9, 0, view.atom_capacity * 9 * sizeof(float), stream);
    if (status != cudaSuccess) {
      (void)cudaGetLastError();
      throw std::runtime_error(std::string("clear density spin transfer: ") + cudaGetErrorString(status));
    }
  }
  cudaEvent_t start = nullptr, end = nullptr;
  if (timings) { cudaEventCreate(&start); cudaEventCreate(&end); cudaEventRecord(start, stream); }
  if (target == VirialTarget::center_atom ||
      target == VirialTarget::center_and_neighbor_float_sink)
    dispatch<true>(p, count, box, m, w, true, target, transfer, stream);
  else
    dispatch(p, count, box, m, w, true, target, transfer, stream);
  if (timings) {
    cudaEventRecord(end, stream); cudaEventSynchronize(end);
    cudaEventElapsedTime(&timings->density_ms, start, end);
    cudaEventDestroy(start); cudaEventDestroy(end);
  }
}
}  // namespace nep_adapters::cuda_backend
