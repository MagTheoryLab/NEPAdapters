#include "host_staging.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nep_adapters::cuda_backend {
namespace {

constexpr int kLammpsNeighborMask = 0x3fffffff;

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

int mapped_lammps_type(const NepaLammpsNeighborInput& input, int atom) {
  const int lammps_type = input.types[atom];
  require(lammps_type >= 0, "negative LAMMPS atom type");
  const int mapped = input.type_map[lammps_type];
  require(mapped >= 0, "unmapped LAMMPS atom type");
  return mapped;
}

}  // namespace

HostBatchStaging stage_batch_for_internal_neighbors(
    const NepaStructureBatch& batch) {
  require(batch.num_structures > 0, "batch must contain structures");
  require(batch.total_atoms > 0, "batch must contain atoms");
  require(batch.atom_counts != nullptr, "missing atom counts");
  require(batch.atom_offsets != nullptr, "missing atom offsets");
  require(batch.types != nullptr, "missing atom types");
  require(batch.positions_aos3 != nullptr, "missing atom positions");
  require(batch.boxes_row_major9 != nullptr, "missing boxes");
  require(batch.pbc_flags3 != nullptr, "missing periodic boundary flags");
  for (int structure = 0; structure < batch.num_structures; ++structure) {
    for (int axis = 0; axis < 3; ++axis) {
      require(
          batch.pbc_flags3[3 * structure + axis] == 1,
          "NEPAdapters supports fully periodic structures only");
    }
  }

  HostBatchStaging staging;
  staging.types.assign(batch.types, batch.types + batch.total_atoms);
  staging.positions_soa3.assign(static_cast<std::size_t>(batch.total_atoms) * 3, 0.0);
  staging.atom_to_structure.assign(static_cast<std::size_t>(batch.total_atoms), -1);
  staging.structure_atom_counts.assign(
      batch.atom_counts,
      batch.atom_counts + batch.num_structures);
  staging.structure_atom_offsets.assign(
      batch.atom_offsets,
      batch.atom_offsets + batch.num_structures);
  staging.boxes_row_major9.assign(
      batch.boxes_row_major9,
      batch.boxes_row_major9 + static_cast<std::size_t>(batch.num_structures) * 9);
  staging.pbc_flags3.assign(
      batch.pbc_flags3,
      batch.pbc_flags3 + static_cast<std::size_t>(batch.num_structures) * 3);

  for (int atom = 0; atom < batch.total_atoms; ++atom) {
    staging.positions_soa3[static_cast<std::size_t>(atom)] =
        batch.positions_aos3[3 * static_cast<std::size_t>(atom)];
    staging.positions_soa3[static_cast<std::size_t>(batch.total_atoms + atom)] =
        batch.positions_aos3[3 * static_cast<std::size_t>(atom) + 1];
    staging.positions_soa3[
        static_cast<std::size_t>(2 * batch.total_atoms + atom)] =
        batch.positions_aos3[3 * static_cast<std::size_t>(atom) + 2];
  }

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
      require(
          staging.atom_to_structure[static_cast<std::size_t>(atom)] < 0,
          "overlapping structure atom ranges");
      staging.atom_to_structure[static_cast<std::size_t>(atom)] = structure;
    }
  }

  for (int atom = 0; atom < batch.total_atoms; ++atom) {
    require(
        staging.atom_to_structure[static_cast<std::size_t>(atom)] >= 0,
        "batch atom is not covered by any structure");
  }

  return staging;
}

bool batch_boxes_are_orthorhombic(const NepaStructureBatch& batch) {
  constexpr double kTolerance = 1.0e-14;
  for (int structure = 0; structure < batch.num_structures; ++structure) {
    const double* box =
        batch.boxes_row_major9 + 9 * static_cast<std::size_t>(structure);
    if (!std::isfinite(box[0]) || !std::isfinite(box[4]) ||
        !std::isfinite(box[8]) || box[0] <= 0.0 || box[4] <= 0.0 ||
        box[8] <= 0.0) {
      return false;
    }
    for (int component = 0; component < 9; ++component) {
      if (component != 0 && component != 4 && component != 8 &&
          std::abs(box[component]) > kTolerance) {
        return false;
      }
    }
  }
  return true;
}

HostExternalNeighborStaging stage_lammps_external_neighbors(
    const NepaLammpsNeighborInput& input,
    const ModelProtocol& protocol) {
  require(input.nlocal >= 0, "negative nlocal");
  require(input.inum > 0 && input.inum <= input.nlocal, "invalid inum");
  require(input.ilist != nullptr, "missing ilist");
  require(input.numneigh != nullptr, "missing numneigh");
  require(input.firstneigh != nullptr, "missing firstneigh");
  require(input.types != nullptr, "missing types");
  require(input.type_map != nullptr, "missing type_map");
  require(input.positions != nullptr, "missing positions");

  int atom_capacity = input.nlocal;
  for (int active = 0; active < input.inum; ++active) {
    const int atom = input.ilist[active];
    require(atom >= 0 && atom < input.nlocal, "active atom out of range");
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

  HostExternalNeighborStaging staging;
  staging.atom_capacity = atom_capacity;
  staging.active_atom_count = input.inum;
  staging.types.assign(static_cast<std::size_t>(atom_capacity), 0);
  staging.positions_soa3.assign(static_cast<std::size_t>(atom_capacity) * 3, 0.0);
  staging.active_atom_indices.assign(input.ilist, input.ilist + input.inum);

  if (protocol.spin_mode) {
    require(input.spins != nullptr, "spin model requires LAMMPS spins");
    staging.spins_soa3.resize(staging.positions_soa3.size());
  }
  for (int atom = 0; atom < atom_capacity; ++atom) {
    require(input.positions[atom] != nullptr, "missing LAMMPS position row");
    const int type = mapped_lammps_type(input, atom);
    require(type < protocol.num_types, "mapped LAMMPS type out of range");
    staging.types[atom] = type;
    if (protocol.spin_mode) {
      const double* spin = input.spins[atom];
      require(spin != nullptr, "missing LAMMPS spin row");
      if (!protocol.spin_type_semantics || protocol.spin_dof_type_active.at(type)) {
        for (int d = 0; d < 3; ++d)
          staging.spins_soa3[atom + std::size_t(d) * atom_capacity] = spin[d] * spin[3];
      }
    }
    staging.positions_soa3[static_cast<std::size_t>(atom)] = input.positions[atom][0];
    staging.positions_soa3[static_cast<std::size_t>(atom_capacity + atom)] =
        input.positions[atom][1];
    staging.positions_soa3[static_cast<std::size_t>(2 * atom_capacity + atom)] =
        input.positions[atom][2];
  }

  // Skin candidates do not consume slots until they pass the physical cutoff.
  auto& radial = staging.nn_radial;
  auto& angular = staging.nn_angular;
  radial.resize(atom_capacity);
  angular.resize(atom_capacity);
  const double rc = std::max(protocol.cutoff_neighbor, protocol.zbl_outer);
  const double ac = protocol.cutoff_angular;
  const bool has_angular = protocol.body_channels.channel_count() > 0;
  std::vector<bool> seen(input.nlocal);
  for (int i : staging.active_atom_indices) {
    require(!seen[i], "duplicate LAMMPS center");
    seen[i] = true;
    for (int slot = 0; slot < input.numneigh[i]; ++slot) {
      const int j = input.firstneigh[i][slot] & kLammpsNeighborMask;
      if (i == j) continue;
      const auto append = [&](int& count, std::vector<int>& slots) {
        const auto offset = std::size_t(count++) * atom_capacity;
        if (offset == slots.size()) slots.resize(offset + atom_capacity);
        slots[offset + i] = j;
      };
      const double dx = input.positions[j][0] - input.positions[i][0];
      const double dy = input.positions[j][1] - input.positions[i][1];
      const double dz = input.positions[j][2] - input.positions[i][2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 <= rc * rc) append(radial[i], staging.nl_radial_slot_major);
      if (has_angular && r2 <= ac * ac) append(angular[i], staging.nl_angular_slot_major);
    }
  }
  return staging;
}

}  // namespace nep_adapters::cuda_backend
