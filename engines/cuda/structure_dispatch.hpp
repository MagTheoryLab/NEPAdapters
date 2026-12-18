#pragma once

#include "model_protocol.hpp"

#include <stdexcept>
#include <type_traits>

namespace nep_adapters::cuda_backend::structure {

// Counts include order zero. These bounds size register arrays, not model limits.
inline constexpr int radial_orders = 9;
inline constexpr int radial_basis = 13;

enum class RadialPath { scalar, subwarp, fixed_4_8 };

inline RadialPath radial_path(const ModelProtocol& p) {
  if (p.n_max_radial >= radial_orders || p.basis_size_radial >= radial_basis)
    return RadialPath::scalar;
  return p.n_max_radial == 4 && p.basis_size_radial == 8
      ? RadialPath::fixed_4_8 : RadialPath::subwarp;
}

inline bool extended(const ModelProtocol& p) {
  return p.body_channels.l_max_3body > 4;
}

inline RadialPath descriptor_path(const ModelProtocol& p, int centers, bool batched) {
  if (batched || extended(p) || centers < 16)
    return RadialPath::scalar;
  const auto path = radial_path(p);
  if (path == RadialPath::fixed_4_8 &&
      (p.n_max_angular != 4 || p.basis_size_angular != 8))
    return RadialPath::subwarp;
  return path;
}

inline constexpr int min_center_orders = 7;
inline constexpr int center_threads = 128;
inline constexpr int angular_slots = 64;

inline bool supports_center_force(const ModelProtocol& p) {
  return !p.spin_mode && !p.charge_mode && !p.has_zbl && !p.hidden_neurons2 &&
      // Narrow layers leave most of the block idle during the network pass.
      p.hidden_neurons >= center_threads / 2 && p.hidden_neurons <= center_threads &&
      p.descriptor_dim <= center_threads &&
      p.body_channels.l_max_3body > 0 && !extended(p) &&
      // Below seven angular orders, splitting work across centers is faster.
      p.n_max_angular + 1 >= min_center_orders &&
      p.n_max_radial < radial_orders && p.n_max_angular < radial_orders;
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
