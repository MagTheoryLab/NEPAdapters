#include "force_pipeline.hpp"

#include "device_operations.hpp"
#include "structure_dispatch.hpp"

#include <algorithm>
#include <stdexcept>

#include <cuda_runtime.h>

namespace nep_adapters::cuda_backend {
namespace {

void require_supported_model(const ModelProtocol& protocol) {
  if (protocol.charge_mode != 0) {
    throw std::invalid_argument(
        "CUDA force pipeline charge integration is not implemented");
  }
}

bool has_angular_terms(const ModelProtocol& protocol) {
  return protocol.body_channels.channel_count() > 0;
}

class PhaseTimer {
 public:
  explicit PhaseTimer(bool enabled, cudaStream_t stream)
      : enabled_(enabled), stream_(stream) {
    if (enabled_) {
      cudaEventCreate(&mark_);
      cudaEventCreate(&now_);
      cudaEventRecord(mark_, stream_);
    }
  }

  ~PhaseTimer() {
    if (mark_ != nullptr) {
      cudaEventDestroy(mark_);
    }
    if (now_ != nullptr) {
      cudaEventDestroy(now_);
    }
  }

  void split(float& target_ms) {
    if (!enabled_) {
      return;
    }
    cudaEventRecord(now_, stream_);
    cudaEventSynchronize(now_);
    cudaEventElapsedTime(&target_ms, mark_, now_);
    cudaEventRecord(mark_, stream_);
  }

 private:
  bool enabled_ = false;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t mark_ = nullptr;
  cudaEvent_t now_ = nullptr;
};

VirialTarget select_virial_target(const ForceEvaluationRequest& request) {
  switch (request.virial) {
    case VirialOutputMode::none:
      return VirialTarget::none;
    case VirialOutputMode::total_only:
      return VirialTarget::center_atom;
    case VirialOutputMode::per_atom_n2:
      if (request.topology == ForceNeighborTopology::external_full) {
        return VirialTarget::center_and_neighbor_float_sink;
      }
      return VirialTarget::neighbor_atom;
  }
  throw std::invalid_argument("invalid virial output mode");
}

VirialTarget select_zbl_virial_target(
    VirialTarget target,
    bool accumulate_energy_virial) {
  if (!accumulate_energy_virial) {
    return VirialTarget::none;
  }
  return target;
}

void execute_force_pipeline(
    const ModelProtocol& protocol,
    const ForceEvaluationRequest& request,
    int atom_count,
    const SimulationBox& box,
    const DeviceModel& model,
    DeviceWorkspace& workspace,
    ForcePipelineTimings* timings,
    cudaStream_t stream) {
  const bool spin_model = protocol.spin_mode != 0;
  const bool has_angular = has_angular_terms(protocol);
  ForcePipelineTimings ignored_timings;
  ForcePipelineTimings& measured =
      timings == nullptr ? ignored_timings : *timings;
  PhaseTimer timer(timings != nullptr, stream);

  const int radial_bound = request.radial_row_bound < 0
      ? protocol.neighbor_capacity_radial : request.radial_row_bound;
  const int angular_bound = request.angular_row_bound < 0
      ? protocol.neighbor_capacity_angular : request.angular_row_bound;
  if (request.topology == ForceNeighborTopology::external_full &&
      request.indexed_centers && request.indexed_center_count > 0 &&
      !requests_per_atom_virial(request) && structure::supports_center_force(protocol) &&
      radial_bound <= structure::center_threads && angular_bound <= structure::angular_slots) {
    // Another step can request per-atom stress and reuse this schedule.
    if (request.rebuild_type_schedule && protocol.num_types > 1) {
      build_atom_type_schedule_on_device(protocol, atom_count, workspace, stream);
    }
    compute_center_forces(protocol, request, model.view(), workspace.view(), stream);
    timer.split(measured.center_force_ms);
    return;
  }

  const DescriptorCoreTopology descriptor_topology =
      request.topology == ForceNeighborTopology::batched_multi_box
          ? DescriptorCoreTopology::batched_multi_box
          : DescriptorCoreTopology::single_box;
  build_descriptor_core_from_positions_on_device(
      protocol, atom_count, box, model, workspace, descriptor_topology, stream);
  if (spin_model) {
    build_spin_descriptors_on_device(
        protocol, atom_count, box, model, workspace, stream);
  }
  evaluate_ann_energy_on_device(
      protocol,
      atom_count,
      model,
      workspace,
      stream,
      request.rebuild_type_schedule);
  timer.split(measured.descriptor_ann_ms);

  const VirialTarget virial_target = select_virial_target(request);
  const bool use_per_atom_sink =
      virial_target == VirialTarget::center_and_neighbor_float_sink;
  const bool zbl_outputs =
      request.store_potential || accumulates_virial(virial_target);
  const bool can_fuse_zbl =
      protocol.has_zbl &&
      !protocol.flexible_zbl &&
      !protocol.use_typewise_cutoff_zbl &&
      protocol.zbl_outer <= protocol.cutoff_radial;
  const bool fuse_external_zbl =
      request.topology == ForceNeighborTopology::external_full &&
      can_fuse_zbl;
  const bool fuse_radial_zbl =
      request.topology == ForceNeighborTopology::single_box_symmetric &&
      can_fuse_zbl && !zbl_outputs;
  if (fuse_radial_zbl) {
    accumulate_radial_and_zbl_forces_on_device(
        protocol, atom_count, box, model, workspace);
  } else {
    if (use_per_atom_sink) {
      prepare_lammps_per_atom_virial_sink(atom_count, workspace, stream);
    }
    switch (request.topology) {
      case ForceNeighborTopology::batched_multi_box:
        accumulate_radial_forces_batched(
            protocol,
            atom_count,
            model,
            workspace,
            virial_target);
        break;
      case ForceNeighborTopology::single_box_symmetric:
        accumulate_radial_forces_on_device(
            protocol,
            atom_count,
            box,
            model,
            workspace,
            virial_target,
            true);
        break;
      case ForceNeighborTopology::external_full: {
        ModelProtocol radial_protocol = protocol;
        radial_protocol.has_zbl = fuse_external_zbl;
        accumulate_lammps_radial_forces_on_device(
            radial_protocol,
            atom_count,
            box,
            model,
            workspace,
            virial_target,
            request.store_potential,
            false,
            false,
            stream);
        break;
      }
    }
  }
  timer.split(measured.radial_force_ms);

  if (has_angular) {
    if (request.topology == ForceNeighborTopology::batched_multi_box) {
      accumulate_l2_angular_forces_batched(
          protocol,
          atom_count,
          model,
          workspace,
          virial_target);
    } else {
      accumulate_l2_angular_forces_on_device(
          protocol,
          atom_count,
          model,
          workspace,
          virial_target,
          stream);
    }
  }
  timer.split(measured.angular_force_ms);

  if (protocol.has_zbl && !fuse_radial_zbl && !fuse_external_zbl) {
    if (request.topology == ForceNeighborTopology::batched_multi_box) {
      accumulate_zbl_forces_batched(
          protocol,
          atom_count,
          model,
          workspace,
          select_zbl_virial_target(virial_target, zbl_outputs));
    } else {
      accumulate_zbl_forces_on_device(
          protocol,
          atom_count,
          box,
          model,
          workspace,
          zbl_outputs,
          select_zbl_virial_target(virial_target, zbl_outputs),
          stream);
    }
  }
  timer.split(measured.zbl_force_ms);

  if (spin_model) {
    SpinForceTimings spin_timings;
    accumulate_spin_forces_on_device(
        protocol,
        atom_count,
        box,
        model,
        workspace,
        virial_target,
        request.spin_transfer_per_atom,
        false,
        timings == nullptr ? nullptr : &spin_timings,
        stream);
    if (!protocol.spin_walls.empty()) {
      accumulate_spin_wall_on_device(
          atom_count, protocol.num_types, request.indexed_centers,
          request.indexed_centers ? request.indexed_center_count : atom_count,
          model.view().spin_walls, workspace.view(), request.store_potential,
          stream);
    }
    measured.spin_onsite_ms = spin_timings.onsite_ms;
    measured.spin_density_ms = spin_timings.density_ms;
    measured.spin_density_pull_ms = spin_timings.density_pull_ms;
    measured.spin_density_edge_ms = spin_timings.density_edge_ms;
    measured.spin_chiral_ms = spin_timings.chiral_ms;
  }
}

}  // namespace

void run_force_pipeline(
    const ModelProtocol& protocol,
    const ForceEvaluationRequest& request,
    int atom_count,
    const SimulationBox& box,
    const DeviceModel& model,
    DeviceWorkspace& workspace,
    ForcePipelineTimings* timings,
    cudaStream_t stream) {
  require_supported_model(protocol);
  execute_force_pipeline(
      protocol, request, atom_count, box, model, workspace, timings, stream);
}

}  // namespace nep_adapters::cuda_backend
