#include "structure_dispatch.hpp"

#include <stdexcept>

using namespace nep_adapters::cuda_backend;

namespace {
void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
}  // namespace

int main() {
  using namespace structure;
  ModelProtocol p;
  p.body_channels.l_max_3body = 4;
  p.hidden_neurons = 16;
  p.n_max_angular = 6;
  p.basis_size_angular = 12;
  p.n_max_radial = 3;
  p.basis_size_radial = 7;
  p.descriptor_dim = 32;
  p.neighbor_capacity_radial = 160;
  p.neighbor_capacity_angular = 80;
  check(use_subwarp_descriptor(p, 17, false), "ordinary single box");
  check(!use_subwarp_descriptor(p, 17, true), "batch");
  check(!use_subwarp_descriptor(p, 15, false), "small box");
  const auto basis_capacity = [&]() {
    int capacity = 0;
    dispatch_radial(p, [&](auto tile) { capacity = decltype(tile)::basis; });
    return capacity;
  };
  check(basis_capacity() == SmallTile::basis, "unequal orders");
  p.basis_size_radial = 9;
  check(basis_capacity() == MediumTile::basis, "medium basis");
  p.basis_size_radial = 13;
  check(basis_capacity() == FullTile::basis, "wide basis");

  int center = 0;
  ForceEvaluationRequest r;
  r.indexed_centers = &center;
  r.indexed_center_count = 1;
  r.virial = VirialOutputMode::per_atom_n2;
  check(select_virial_target(r) == VirialTarget::neighbor_atom, "internal stress");
  r.topology = ForceNeighborTopology::external_full;
  check(select_virial_target(r) == VirialTarget::center_and_neighbor_float_sink,
        "external stress");
  check(!use_center_force(p, r), "unknown row lengths must respect capacity");
  r.row_bounds = {center_threads, angular_slots};
  check(use_center_force(p, r), "narrow network with per-atom stress");
  ++r.row_bounds.angular;
  check(!use_center_force(p, r), "angular overflow");
  r.row_bounds = {center_threads + 1, 1};
  check(!use_center_force(p, r), "radial overflow");
  r.row_bounds = {1, 1};
  p.n_max_angular = 5;
  check(!use_center_force(p, r), "low order");
  p.n_max_angular = 6;
  p.spin_mode = 1;
  check(!use_center_force(p, r), "spin");
  p.spin_mode = 0;
  p.charge_mode = 1;
  check(!use_center_force(p, r), "charge");
  p.charge_mode = 0;
  p.hidden_neurons2 = 1;
  check(!use_center_force(p, r), "second hidden layer");
  p.hidden_neurons2 = 0;
  p.has_zbl = true;
  p.zbl_outer = p.cutoff_radial = 4;
  check(!use_center_force(p, r) && fuse_zbl(p, r), "universal ZBL");
  p.use_typewise_cutoff_zbl = true;
  check(!fuse_zbl(p, r), "typewise ZBL");
}
