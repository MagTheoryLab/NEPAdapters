#pragma once

#include "force_request.hpp"
#include "model_protocol.hpp"

#include <stdexcept>
#include <type_traits>

namespace nep_adapters::cuda_backend::structure {

// Size register arrays for a range of models. Both forward and reverse passes
// still use the real order and basis counts for coefficient offsets.
template <int Orders, int Basis>
struct RadialTile {
  static constexpr int orders = Orders;
  static constexpr int basis = Basis;

  static bool fits(const ModelProtocol& p) {
    return p.n_max_radial < orders && p.basis_size_radial < basis;
  }
};

using SmallTile = RadialTile<5, 9>;
using MediumTile = RadialTile<9, 13>;
using FullTile = RadialTile<13, 17>;

template <class Launch>
void dispatch_radial(const ModelProtocol& p, Launch launch) {
  if (SmallTile::fits(p)) return launch(SmallTile{});
  if (MediumTile::fits(p)) return launch(MediumTile{});
  if (FullTile::fits(p)) return launch(FullTile{});
  throw std::invalid_argument("radial descriptor exceeds supported dimensions");
}

inline bool extended(const ModelProtocol& p) {
  return p.body_channels.l_max_3body > 4;
}

inline bool use_subwarp_descriptor(const ModelProtocol& p, int centers, bool batched) {
  return !batched && !extended(p) && centers >= 16;
}

// Sharing a warp across centers is cheaper for small angular expansions.
inline constexpr int min_center_orders = 7;
inline constexpr int max_center_orders = 9;
inline constexpr int center_threads = 128;
inline constexpr int angular_slots = 64;

inline bool supports_center_force(const ModelProtocol& p) {
  return !p.spin_mode && !p.charge_mode && !p.has_zbl && !p.hidden_neurons2 &&
      p.hidden_neurons <= center_threads && p.descriptor_dim <= center_threads &&
      p.body_channels.l_max_3body > 0 && !extended(p) &&
      p.n_max_angular + 1 >= min_center_orders &&
      p.n_max_radial < max_center_orders && p.n_max_angular < max_center_orders;
}

inline bool use_center_force(const ModelProtocol& p, const ForceEvaluationRequest& request) {
  if (request.topology != ForceNeighborTopology::external_full ||
      !request.indexed_centers || request.indexed_center_count <= 0 ||
      !supports_center_force(p)) {
    return false;
  }
  const int radial = request.row_bounds.radial < 0
      ? p.neighbor_capacity_radial : request.row_bounds.radial;
  const int angular = request.row_bounds.angular < 0
      ? p.neighbor_capacity_angular : request.row_bounds.angular;
  return radial <= center_threads && angular <= angular_slots;
}

inline bool fuse_zbl(const ModelProtocol& p, const ForceEvaluationRequest& request) {
  const bool covered = p.has_zbl && !p.flexible_zbl && !p.use_typewise_cutoff_zbl &&
      p.zbl_outer <= p.cutoff_radial;
  if (!covered) return false;
  return request.topology == ForceNeighborTopology::external_full ||
      (request.topology == ForceNeighborTopology::single_box_symmetric &&
       !request.store_potential && request.virial == VirialOutputMode::none);
}

constexpr int angular_force_lanes(int orders) {
  return orders <= 2 ? 4 : orders <= 6 ? 8 : 16;
}

template <class Launch>
void dispatch_orders(int n_max, Launch launch) {
  switch (n_max) {
    case 0: return launch(std::integral_constant<int, 1>{});
    case 1: return launch(std::integral_constant<int, 2>{});
    case 2: return launch(std::integral_constant<int, 3>{});
    case 3: return launch(std::integral_constant<int, 4>{});
    case 4: return launch(std::integral_constant<int, 5>{});
    case 5: return launch(std::integral_constant<int, 6>{});
    case 6: return launch(std::integral_constant<int, 7>{});
    case 7: return launch(std::integral_constant<int, 8>{});
    case 8: return launch(std::integral_constant<int, 9>{});
    default: throw std::invalid_argument("descriptor order outside 0..8");
  }
}

}  // namespace nep_adapters::cuda_backend::structure
