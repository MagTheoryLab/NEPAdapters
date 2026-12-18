#pragma once

#include <stdexcept>
#include <type_traits>

namespace nep_adapters::cuda_backend {

enum class ForceNeighborTopology {
  batched_multi_box,
  single_box_symmetric,
  external_full,
};

enum class VirialOutputMode {
  none,
  total_only,
  per_atom_n2,
};

// Negative bounds mean host staging has sized each row to its capacity.
struct NeighborRowBounds {
  int radial = -1;
  int angular = -1;
};

struct ForceEvaluationRequest {
  ForceNeighborTopology topology =
      ForceNeighborTopology::single_box_symmetric;
  VirialOutputMode virial = VirialOutputMode::total_only;
  bool store_potential = true;
  bool spin_transfer_per_atom = false;
  bool rebuild_type_schedule = true;
  // LAMMPS supplies an ilist of centers in device memory.
  const int* indexed_centers = nullptr;
  int indexed_center_count = 0;
  NeighborRowBounds row_bounds;
};

// Internal virial placement used by force launchers. Model/output decisions
// are made by force_pipeline; kernels only receive the placement they need.
enum class VirialTarget {
  none,
  center_atom,
  neighbor_atom,
  center_and_neighbor_float_sink,
};

constexpr bool accumulates_virial(VirialTarget target) {
  return target != VirialTarget::none;
}

constexpr bool virial_targets_neighbor(VirialTarget target) {
  return target == VirialTarget::neighbor_atom ||
         target == VirialTarget::center_and_neighbor_float_sink;
}

inline VirialTarget select_virial_target(const ForceEvaluationRequest& request) {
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

// Convert the requested placement once, before launching a specialized kernel.
template <class Launch>
void dispatch_virial_target(VirialTarget target, Launch launch) {
  using V = VirialTarget;
  switch (target) {
    case V::none: return launch(std::integral_constant<V, V::none>{});
    case V::center_atom: return launch(std::integral_constant<V, V::center_atom>{});
    case V::neighbor_atom: return launch(std::integral_constant<V, V::neighbor_atom>{});
    case V::center_and_neighbor_float_sink:
      return launch(std::integral_constant<V, V::center_and_neighbor_float_sink>{});
  }
  throw std::invalid_argument("invalid virial placement");
}

}  // namespace nep_adapters::cuda_backend
