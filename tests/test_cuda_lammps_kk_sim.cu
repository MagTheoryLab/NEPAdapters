#include "nep_adapters/api.h"
#include "nep_adapters/engines/cuda.hpp"
#include "device_operations.hpp"
#include "device_workspace.hpp"
#include "model_protocol.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_cuda(cudaError_t status, const char* action) {
  if (status != cudaSuccess) {
    std::cerr << action << ": " << cudaGetErrorString(status) << "\n";
    std::exit(EXIT_FAILURE);
  }
}

template <typename T>
T* copy_to_device(const std::vector<T>& host, const char* action) {
  T* device = nullptr;
  check_cuda(
      cudaMalloc(reinterpret_cast<void**>(&device), host.size() * sizeof(T)),
      action);
  check_cuda(
      cudaMemcpy(
          device,
          host.data(),
          host.size() * sizeof(T),
          cudaMemcpyHostToDevice),
      action);
  return device;
}

std::string write_radial_model() {
  const std::string model_path =
      (std::filesystem::temp_directory_path() /
       "cuda_lammps_kk_radial.nep")
          .string();
  std::ofstream out(model_path);
  out << "nep4 1 C\n"
      << "cutoff 5 1 8 1\n"
      << "n_max 1 0\n"
      << "basis_size 2 0\n"
      << "l_max 0 0 0\n"
      << "ANN 2 0\n";
  const double values[] = {
      0.20, -0.10, 0.05, 0.15,
      0.01, -0.02,
      0.30, -0.25,
      0.04,
      0.70, -0.15, 0.05, -0.30, 0.20, -0.10, 0.0,
      0.80, 1.10,
  };
  for (double value : values) {
    out << value << "\n";
  }
  return model_path;
}

std::string write_small_mn_radial_model() {
  const std::string model_path =
      (std::filesystem::temp_directory_path() /
       "cuda_lammps_kk_small_mn.nep")
          .string();
  std::ofstream out(model_path);
  out << "nep4 1 C\n"
      << "cutoff 5 1 1 1\n"
      << "n_max 1 0\n"
      << "basis_size 2 0\n"
      << "l_max 0 0 0\n"
      << "ANN 2 0\n";
  const double values[] = {
      0.20, -0.10, 0.05, 0.15,
      0.01, -0.02,
      0.30, -0.25,
      0.04,
      0.70, -0.15, 0.05, -0.30, 0.20, -0.10, 0.0,
      0.80, 1.10,
  };
  for (double value : values) {
    out << value << "\n";
  }
  return model_path;
}

std::string write_zbl_model() {
  const std::string model_path =
      (std::filesystem::temp_directory_path() /
       "cuda_lammps_kk_zbl.nep")
          .string();
  std::ofstream out(model_path);
  out << "nep4_zbl 1 C\n"
      << "zbl 0.5 2.0\n"
      << "cutoff 5 1 8 1\n"
      << "n_max 1 0\n"
      << "basis_size 2 0\n"
      << "l_max 0 0 0\n"
      << "ANN 2 0\n";
  const double values[] = {
      0.20, -0.10, 0.05, 0.15,
      0.01, -0.02,
      0.30, -0.25,
      0.04,
      0.70, -0.15, 0.05, -0.30, 0.20, -0.10, 0.0,
      0.80, 1.10,
  };
  for (double value : values) {
    out << value << "\n";
  }
  return model_path;
}

bool check_external_workspace_plan() {
  const nep_adapters::cuda_backend::ModelProtocol protocol =
      nep_adapters::cuda_backend::parse_model_protocol(write_radial_model());
  const nep_adapters::cuda_backend::WorkspacePlan workspace =
      nep_adapters::cuda_backend::make_external_neighbor_workspace_plan(
          protocol, 8, 5);

  const nep_adapters::cuda_backend::DeviceArrayPlan* active =
      workspace.find_array("active_atom_indices");
  const nep_adapters::cuda_backend::DeviceArrayPlan* positions =
      workspace.find_array("positions_soa3");
  const nep_adapters::cuda_backend::DeviceArrayPlan* nl_radial =
      workspace.find_array("nl_radial_slot_major");
  const nep_adapters::cuda_backend::DeviceArrayPlan* nl_angular =
      workspace.find_array("nl_angular_slot_major");
  const nep_adapters::cuda_backend::DeviceArrayPlan* forces =
      workspace.find_array("force_soa3");
  const nep_adapters::cuda_backend::DeviceArrayPlan* virials =
      workspace.find_array("virial_soa9");

  return workspace.neighbor_source ==
             nep_adapters::cuda_backend::NeighborSource::external &&
         workspace.active_atom_capacity == 5 &&
         workspace.find_array("boxes_row_major9") == nullptr &&
         active != nullptr && active->element_count == 5 &&
         positions != nullptr && positions->element_count == 24 &&
         forces != nullptr && forces->element_count == 24 &&
         virials != nullptr && virials->element_count == 72 &&
         nl_radial != nullptr &&
         nl_radial->element_count ==
             8 * static_cast<std::size_t>(protocol.neighbor_capacity_radial) &&
         nl_angular != nullptr &&
         nl_angular->element_count ==
             8 * static_cast<std::size_t>(protocol.neighbor_capacity_angular) &&
         workspace.total_bytes() > 0;
}

int lammps_raw9_to_nep_row_major9(int component) {
  const int map[9] = {0, 4, 8, 1, 2, 5, 3, 6, 7};
  return map[component];
}

bool run_device_layout_case(
    NepaModel* model,
    const char* case_name,
    bool soa_layout,
    bool use_type_map,
    double expected_energy,
    const double expected_forces[6],
    const double expected_potential_per_atom[2],
    const double expected_virials_per_atom_row_major9[18],
    double force_tolerance = 1.0e-8,
    double virial_tolerance = 1.0e-8) {
  constexpr int nlocal = 2;
  constexpr int nall = 2;
  constexpr int inum = 2;
  constexpr int max_neighbors = 1;
  constexpr int pitch = 4;
  constexpr int force_pitch = 5;
  constexpr int virial_pitch = 11;

  std::vector<int> ilist = {0, 1};
  std::vector<int> numneigh = {1, 1};
  std::vector<int> neighbors(
      soa_layout ? pitch * max_neighbors : nall * max_neighbors,
      -1);
  const int neighbor_atom_stride = soa_layout ? 1 : max_neighbors;
  const int neighbor_slot_stride = soa_layout ? pitch : 1;
  neighbors[0 * neighbor_atom_stride] = 1;
  neighbors[1 * neighbor_atom_stride] = 0;

  std::vector<int> types = use_type_map ? std::vector<int>{1, 1}
                                        : std::vector<int>{0, 0};
  std::vector<int> type_map = {-1, 0};
  const int position_atom_stride = soa_layout ? 1 : 3;
  const int position_component_stride = soa_layout ? pitch : 1;
  std::vector<double> positions(soa_layout ? 3 * pitch : nall * 3, 999.0);
  positions[0 * position_atom_stride + 0 * position_component_stride] = 0.0;
  positions[0 * position_atom_stride + 1 * position_component_stride] = 0.0;
  positions[0 * position_atom_stride + 2 * position_component_stride] = 0.0;
  positions[1 * position_atom_stride + 0 * position_component_stride] = 1.5;
  positions[1 * position_atom_stride + 1 * position_component_stride] = 0.0;
  positions[1 * position_atom_stride + 2 * position_component_stride] = 0.0;

  int* d_ilist = copy_to_device(ilist, "copy ilist");
  int* d_numneigh = copy_to_device(numneigh, "copy numneigh");
  int* d_neighbors = copy_to_device(neighbors, "copy neighbors");
  int* d_types = copy_to_device(types, "copy types");
  int* d_type_map = use_type_map ?
      copy_to_device(type_map, "copy type map") :
      nullptr;
  double* d_positions = copy_to_device(positions, "copy positions");

  const int force_atom_stride = soa_layout ? 1 : 3;
  const int force_component_stride = soa_layout ? force_pitch : 1;
  const int virial_atom_stride = soa_layout ? 1 : 9;
  const int virial_component_stride = soa_layout ? virial_pitch : 1;
  const int force_count = soa_layout ? 3 * force_pitch : nlocal * 3;
  const int virial_count = soa_layout ? 9 * virial_pitch : nlocal * 9;

  double* d_total_potential = nullptr;
  double* d_total_virial6 = nullptr;
  double* d_potential_per_atom = nullptr;
  double* d_forces = nullptr;
  double* d_virials = nullptr;
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_total_potential), sizeof(double)),
             "allocate total potential");
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_total_virial6), 6 * sizeof(double)),
             "allocate total virial");
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_potential_per_atom),
                        nlocal * sizeof(double)),
             "allocate per-atom potential");
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_forces),
                        force_count * sizeof(double)),
             "allocate forces");
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_virials),
                        virial_count * sizeof(double)),
             "allocate virials");
  check_cuda(cudaMemset(d_forces, 0, force_count * sizeof(double)),
             "clear forces");
  check_cuda(cudaMemset(d_virials, 0, virial_count * sizeof(double)),
             "clear virials");

  NepaLammpsDeviceNeighborInput device_input{};
  device_input.nlocal = nlocal;
  device_input.nall = nall;
  device_input.inum = inum;
  device_input.max_neighbors = max_neighbors;
  device_input.neighbor_rows = nall;
  device_input.numneigh_length = nall;
  device_input.ilist = d_ilist;
  device_input.numneigh = d_numneigh;
  device_input.neighbors = d_neighbors;
  device_input.neighbor_owner = nullptr;
  device_input.neighbor_atom_stride = neighbor_atom_stride;
  device_input.neighbor_slot_stride = neighbor_slot_stride;
  device_input.types = d_types;
  device_input.type_map = d_type_map;
  device_input.type_map_length = use_type_map ?
      static_cast<int>(type_map.size()) :
      0;
  device_input.positions = d_positions;
  device_input.position_atom_stride = position_atom_stride;
  device_input.position_component_stride = position_component_stride;

  NepaLammpsDeviceNeighborResult device_result{};
  device_result.total_potential = d_total_potential;
  device_result.total_virial6 = d_total_virial6;
  device_result.potential_per_atom = d_potential_per_atom;
  device_result.forces = d_forces;
  device_result.force_atom_stride = force_atom_stride;
  device_result.force_component_stride = force_component_stride;
  device_result.virials_per_atom9 = d_virials;
  device_result.virial_atom_stride = virial_atom_stride;
  device_result.virial_component_stride = virial_component_stride;

  const NepaStatus device_status =
      nepa_find_force_lammps_device_neighbors(
          model,
          &device_input,
          &device_result);
  if (device_status != NEPA_STATUS_OK) {
    std::cerr << case_name << " device LAMMPS status=" << device_status << "\n";
    if (nepa_last_error_message() != nullptr) {
      std::cerr << case_name << " error=" << nepa_last_error_message() << "\n";
    }
    return false;
  }

  double total_potential = 0.0;
  std::vector<double> potential_per_atom(nlocal, 0.0);
  std::vector<double> forces(force_count, 0.0);
  std::vector<double> virials(virial_count, 0.0);
  check_cuda(
      cudaMemcpy(
          &total_potential,
          d_total_potential,
          sizeof(double),
          cudaMemcpyDeviceToHost),
      "copy total potential");
  check_cuda(
      cudaMemcpy(
          potential_per_atom.data(),
          d_potential_per_atom,
          potential_per_atom.size() * sizeof(double),
          cudaMemcpyDeviceToHost),
      "copy per-atom potential");
  check_cuda(
      cudaMemcpy(
          forces.data(),
          d_forces,
          forces.size() * sizeof(double),
          cudaMemcpyDeviceToHost),
      "copy forces");
  check_cuda(
      cudaMemcpy(
          virials.data(),
          d_virials,
          virials.size() * sizeof(double),
          cudaMemcpyDeviceToHost),
      "copy per-atom virials");

  if (std::abs(total_potential - expected_energy) > 1.0e-10) {
    std::cerr << case_name << " energy mismatch device=" << total_potential
              << " expected=" << expected_energy << "\n";
    return false;
  }
  for (int atom = 0; atom < nlocal; ++atom) {
    const double potential_diff =
        std::abs(potential_per_atom[atom] - expected_potential_per_atom[atom]);
    if (potential_diff > 1.0e-10) {
      std::cerr << case_name << " per-atom potential mismatch atom=" << atom
                << " device=" << potential_per_atom[atom]
                << " expected=" << expected_potential_per_atom[atom]
                << " diff=" << potential_diff << "\n";
      return false;
    }
    for (int component = 0; component < 3; ++component) {
      const double device_force =
          forces[atom * force_atom_stride + component * force_component_stride];
      const double expected_force = expected_forces[3 * atom + component];
      const double diff = std::abs(device_force - expected_force);
      if (diff > force_tolerance) {
        std::cerr << case_name << " force mismatch atom=" << atom
                  << " component=" << component
                  << " device=" << device_force
                  << " expected=" << expected_force
                  << " diff=" << diff << "\n";
        return false;
      }
    }
    for (int component = 0; component < 9; ++component) {
      const double device_virial =
          virials[
              atom * virial_atom_stride +
              component * virial_component_stride];
      const int expected_component =
          lammps_raw9_to_nep_row_major9(component);
      const double expected_virial =
          expected_virials_per_atom_row_major9[
              9 * atom + expected_component];
      const double diff = std::abs(device_virial - expected_virial);
      if (diff > virial_tolerance) {
        std::cerr << case_name << " per-atom virial mismatch atom=" << atom
                  << " component=" << component
                  << " device=" << device_virial
                  << " expected=" << expected_virial
                  << " diff=" << diff << "\n";
        return false;
      }
    }
  }

  const NepaStatus repeat_status =
      nepa_find_force_lammps_device_neighbors(
          model,
          &device_input,
          &device_result);
  if (repeat_status != NEPA_STATUS_OK) {
    std::cerr << case_name << " repeat status=" << repeat_status << "\n";
    return false;
  }
  check_cuda(
      cudaMemcpy(
          forces.data(),
          d_forces,
          forces.size() * sizeof(double),
          cudaMemcpyDeviceToHost),
      "copy repeat forces");
  for (int atom = 0; atom < nlocal; ++atom) {
    for (int component = 0; component < 3; ++component) {
      const double device_force =
          forces[atom * force_atom_stride + component * force_component_stride];
      const double expected_force = expected_forces[3 * atom + component];
      const double diff = std::abs(device_force - expected_force);
      if (diff > force_tolerance) {
        std::cerr << case_name << " repeat force mismatch atom=" << atom
                  << " component=" << component
                  << " device=" << device_force
                  << " expected=" << expected_force
                  << " diff=" << diff << "\n";
        return false;
      }
    }
  }

  device_result.total_potential = nullptr;
  device_result.total_virial6 = nullptr;
  device_result.potential_per_atom = nullptr;
  device_result.virials_per_atom9 = nullptr;
  check_cuda(cudaMemset(d_forces, 0, force_count * sizeof(double)),
             "clear force-only forces");
  const NepaStatus force_only_status =
      nepa_find_force_lammps_device_neighbors(
          model,
          &device_input,
          &device_result);
  if (force_only_status != NEPA_STATUS_OK) {
    std::cerr << case_name << " force-only status="
              << force_only_status << "\n";
    return false;
  }
  check_cuda(
      cudaMemcpy(
          forces.data(),
          d_forces,
          forces.size() * sizeof(double),
          cudaMemcpyDeviceToHost),
      "copy force-only forces");
  for (int atom = 0; atom < nlocal; ++atom) {
    for (int component = 0; component < 3; ++component) {
      const double device_force =
          forces[atom * force_atom_stride + component * force_component_stride];
      const double expected_force = expected_forces[3 * atom + component];
      const double diff = std::abs(device_force - expected_force);
      if (diff > force_tolerance) {
        std::cerr << case_name << " force-only mismatch atom=" << atom
                  << " component=" << component
                  << " device=" << device_force
                  << " expected=" << expected_force
                  << " diff=" << diff << "\n";
        return false;
      }
    }
  }

  device_result.total_potential = d_total_potential;
  device_result.total_virial6 = d_total_virial6;
  device_result.potential_per_atom = d_potential_per_atom;
  device_result.virials_per_atom9 = d_virials;
  device_result.forces = nullptr;
  const NepaStatus invalid_status =
      nepa_find_force_lammps_device_neighbors(
          model,
          &device_input,
          &device_result);
  if (invalid_status != NEPA_STATUS_INVALID_ARGUMENT) {
    std::cerr << case_name << " invalid argument status="
              << invalid_status << "\n";
    return false;
  }

  cudaFree(d_ilist);
  cudaFree(d_numneigh);
  cudaFree(d_neighbors);
  cudaFree(d_types);
  cudaFree(d_type_map);
  cudaFree(d_positions);
  cudaFree(d_total_potential);
  cudaFree(d_total_virial6);
  cudaFree(d_potential_per_atom);
  cudaFree(d_forces);
  cudaFree(d_virials);
  return true;
}

bool run_zbl_force_only_case() {
  const std::string model_path = write_zbl_model();
  NepaModel* model = nullptr;
  const NepaStatus load_status =
      nepa_load_model("cuda", model_path.c_str(), &model);
  if (load_status != NEPA_STATUS_OK || model == nullptr) {
    std::cerr << "failed to load ZBL model status=" << load_status
              << " path=" << model_path << "\n";
    return false;
  }

  int atom_counts[] = {2};
  int atom_offsets[] = {0};
  int batch_types[] = {0, 0};
  double positions_aos[] = {
      0.0, 0.0, 0.0,
      1.5, 0.0, 0.0,
  };
  double box[] = {
      8.0, 0.0, 0.0,
      0.0, 8.0, 0.0,
      0.0, 0.0, 8.0,
  };
  int pbc[] = {1, 1, 1};
  double batch_energy[] = {0.0};
  double batch_potential[2] = {};
  double batch_forces[6] = {};
  double batch_virials_per_atom[18] = {};
  NepaStructureBatch batch{};
  batch.num_structures = 1;
  batch.total_atoms = 2;
  batch.atom_counts = atom_counts;
  batch.atom_offsets = atom_offsets;
  batch.types = batch_types;
  batch.positions_aos3 = positions_aos;
  batch.boxes_row_major9 = box;
  batch.pbc_flags3 = pbc;
  NepaFindForceResult batch_result{};
  batch_result.energy_per_structure = batch_energy;
  batch_result.potential_per_atom = batch_potential;
  batch_result.forces_aos3 = batch_forces;
  batch_result.virials_per_atom_row_major9 = batch_virials_per_atom;
  const NepaStatus batch_status =
      nepa_find_force_batch(model, &batch, &batch_result);
  if (batch_status != NEPA_STATUS_OK) {
    std::cerr << "ZBL batch status=" << batch_status << "\n";
    nepa_free_model(model);
    return false;
  }

  const bool ok = run_device_layout_case(
      model,
      "zbl_force_only",
      true,
      false,
      batch_energy[0],
      batch_forces,
      batch_potential,
      batch_virials_per_atom,
      1.0e-6,
      1.0e-6);
  nepa_free_model(model);
  return ok;
}

bool run_compact_device_neighbor_capacity_case() {
  const std::string model_path = write_small_mn_radial_model();
  NepaModel* model = nullptr;
  const NepaStatus load_status =
      nepa_load_model("cuda", model_path.c_str(), &model);
  if (load_status != NEPA_STATUS_OK || model == nullptr) {
    std::cerr << "failed to load small-MN model status=" << load_status
              << " path=" << model_path << "\n";
    return false;
  }

  constexpr int nlocal = 4;
  constexpr int nall = 4;
  constexpr int inum = 4;
  constexpr int max_neighbors = 3;
  std::vector<int> ilist = {0, 1, 2, 3};
  std::vector<int> numneigh = {3, 3, 3, 3};
  std::vector<int> neighbors = {
      1, 2, 3,
      0, 2, 3,
      0, 1, 3,
      0, 1, 2,
  };
  std::vector<int> types = {0, 0, 0, 0};
  std::vector<double> positions = {
      0.0, 0.0, 0.0,
      1.0, 0.0, 0.0,
      2.0, 0.0, 0.0,
      8.0, 0.0, 0.0,
  };

  int* d_ilist = copy_to_device(ilist, "copy compact ilist");
  int* d_numneigh = copy_to_device(numneigh, "copy compact numneigh");
  int* d_neighbors = copy_to_device(neighbors, "copy compact neighbors");
  int* d_types = copy_to_device(types, "copy compact types");
  double* d_positions = copy_to_device(positions, "copy compact positions");
  double* d_forces = nullptr;
  check_cuda(
      cudaMalloc(reinterpret_cast<void**>(&d_forces), nlocal * 3 * sizeof(double)),
      "allocate compact forces");
  check_cuda(cudaMemset(d_forces, 0, nlocal * 3 * sizeof(double)),
             "clear compact forces");

  NepaLammpsDeviceNeighborInput device_input{};
  device_input.nlocal = nlocal;
  device_input.nall = nall;
  device_input.inum = inum;
  device_input.max_neighbors = max_neighbors;
  device_input.neighbor_rows = nall;
  device_input.numneigh_length = nall;
  device_input.ilist = d_ilist;
  device_input.numneigh = d_numneigh;
  device_input.neighbors = d_neighbors;
  device_input.neighbor_atom_stride = max_neighbors;
  device_input.neighbor_slot_stride = 1;
  device_input.types = d_types;
  device_input.positions = d_positions;
  device_input.position_atom_stride = 3;
  device_input.position_component_stride = 1;

  NepaLammpsDeviceNeighborResult device_result{};
  device_result.forces = d_forces;
  device_result.force_atom_stride = 3;
  device_result.force_component_stride = 1;

  const NepaStatus status =
      nepa_find_force_lammps_device_neighbors(
          model,
          &device_input,
          &device_result);
  if (status != NEPA_STATUS_OK) {
    std::cerr << "compact device neighbor status=" << status
              << " error=" << nepa_last_error_message() << "\n";
    return false;
  }

  std::vector<double> forces(nlocal * 3, 0.0);
  check_cuda(
      cudaMemcpy(
          forces.data(),
          d_forces,
          forces.size() * sizeof(double),
          cudaMemcpyDeviceToHost),
      "copy compact forces");
  for (double value : forces) {
    if (!std::isfinite(value)) {
      std::cerr << "compact device neighbor force is not finite\n";
      return false;
    }
  }

  cudaFree(d_ilist);
  cudaFree(d_numneigh);
  cudaFree(d_neighbors);
  cudaFree(d_types);
  cudaFree(d_positions);
  cudaFree(d_forces);
  nepa_free_model(model);
  return true;
}

bool run_ghost_per_atom_virial_case(NepaModel* model) {
  constexpr int nlocal = 1;
  constexpr int nall = 2;
  std::vector<int> ilist = {0};
  std::vector<int> numneigh = {1, 0};
  std::vector<int> neighbors = {1, -1};
  std::vector<int> types = {0, 0};
  std::vector<double> positions = {
      0.0, 0.0, 0.0,
      1.5, 0.0, 0.0,
  };
  std::vector<double> virial_sentinel(nall * 9, 123.0);

  int* d_ilist = copy_to_device(ilist, "copy ghost ilist");
  int* d_numneigh = copy_to_device(numneigh, "copy ghost numneigh");
  int* d_neighbors = copy_to_device(neighbors, "copy ghost neighbors");
  int* d_types = copy_to_device(types, "copy ghost types");
  double* d_positions = copy_to_device(positions, "copy ghost positions");
  double* d_virials =
      copy_to_device(virial_sentinel, "copy ghost virial sentinel");
  double* d_forces = nullptr;
  double* d_total_potential = nullptr;
  double* d_total_virial6 = nullptr;
  check_cuda(
      cudaMalloc(reinterpret_cast<void**>(&d_forces), nall * 3 * sizeof(double)),
      "allocate ghost forces");
  check_cuda(
      cudaMalloc(reinterpret_cast<void**>(&d_total_potential), sizeof(double)),
      "allocate ghost total potential");
  check_cuda(
      cudaMalloc(reinterpret_cast<void**>(&d_total_virial6), 6 * sizeof(double)),
      "allocate ghost total virial");

  NepaLammpsDeviceNeighborInput input{};
  input.nlocal = nlocal;
  input.nall = nall;
  input.inum = nlocal;
  input.max_neighbors = 1;
  input.neighbor_rows = nall;
  input.numneigh_length = nall;
  input.ilist = d_ilist;
  input.numneigh = d_numneigh;
  input.neighbors = d_neighbors;
  input.neighbor_atom_stride = 1;
  input.neighbor_slot_stride = 1;
  input.types = d_types;
  input.positions = d_positions;
  input.position_atom_stride = 3;
  input.position_component_stride = 1;

  NepaLammpsDeviceNeighborResult result{};
  result.total_potential = d_total_potential;
  result.total_virial6 = d_total_virial6;
  result.forces = d_forces;
  result.force_atom_stride = 3;
  result.force_component_stride = 1;
  result.virials_per_atom9 = d_virials;
  result.virial_atom_stride = 9;
  result.virial_component_stride = 1;

  const NepaStatus status =
      nepa_find_force_lammps_device_neighbors(model, &input, &result);
  bool ok = status == NEPA_STATUS_OK;
  if (!ok) {
    std::cerr << "ghost per-atom virial status=" << status
              << " error=" << nepa_last_error_message() << "\n";
  }

  std::vector<double> virials(nall * 9, 0.0);
  std::vector<double> total_virial6(6, 0.0);
  if (ok) {
    check_cuda(
        cudaMemcpy(
            virials.data(),
            d_virials,
            virials.size() * sizeof(double),
            cudaMemcpyDeviceToHost),
        "copy ghost per-atom virial");
    check_cuda(
        cudaMemcpy(
            total_virial6.data(),
            d_total_virial6,
            total_virial6.size() * sizeof(double),
            cudaMemcpyDeviceToHost),
        "copy ghost total virial");
    bool ghost_nonzero = false;
    for (int component = 0; component < 9; ++component) {
      ghost_nonzero =
          ghost_nonzero || std::abs(virials[9 + component]) > 1.0e-12;
    }
    if (!ghost_nonzero) {
      std::cerr << "ghost per-atom virial was not written\n";
      ok = false;
    }
    const double sum6[6] = {
        virials[0] + virials[9],
        virials[1] + virials[10],
        virials[2] + virials[11],
        0.5 * (virials[3] + virials[6] + virials[12] + virials[15]),
        0.5 * (virials[4] + virials[7] + virials[13] + virials[16]),
        0.5 * (virials[5] + virials[8] + virials[14] + virials[17]),
    };
    for (int component = 0; component < 6; ++component) {
      if (std::abs(sum6[component] - total_virial6[component]) > 1.0e-6) {
        std::cerr << "ghost virial sum mismatch component=" << component
                  << " atom_sum=" << sum6[component]
                  << " total=" << total_virial6[component] << "\n";
        ok = false;
      }
    }
  }

  cudaFree(d_ilist);
  cudaFree(d_numneigh);
  cudaFree(d_neighbors);
  cudaFree(d_types);
  cudaFree(d_positions);
  cudaFree(d_virials);
  cudaFree(d_forces);
  cudaFree(d_total_potential);
  cudaFree(d_total_virial6);
  return ok;
}

std::string write_two_type_radial_model() {
  const std::string model_path =
      (std::filesystem::temp_directory_path() /
       "cuda_lammps_kk_two_type_radial.nep")
          .string();
  std::ofstream out(model_path);
  out << "nep4 2 C Si\n"
      << "cutoff 5 1 8 1\n"
      << "n_max 1 0\n"
      << "basis_size 2 0\n"
      << "l_max 0 0 0\n"
      << "ANN 2 0\n";
  // dim=2, hidden=2, types=2 -> ANN: (dim+2)*hidden*types + 1 = 17
  // descriptor: types*types*((n_max_r+1)*(basis_r+1) + (n_max_a+1)*(basis_a+1)) = 4*(6+1) = 28
  // q_scaler: dim = 2
  const double values[] = {
      // Type 0 ANN (8)
      0.20, -0.10, 0.05, 0.15,
      0.01, -0.02,
      0.30, -0.25,
      // Type 1 ANN (8) — strongly distinct from Type 0
      -0.45, 0.35, -0.25, -0.40,
      0.18, -0.14,
      -0.60, 0.55,
      // Global bias (1)
      0.04,
      // Descriptor radial + angular coefficients (24 + 4 = 28)
      0.70, -0.15, 0.05, -0.30, 0.20, -0.10,
      0.40, 0.25, -0.12, 0.18, -0.22, 0.14,
      -0.35, 0.30, 0.16, -0.12, 0.28, -0.19,
      0.55, -0.40, 0.22, 0.11, -0.27, 0.31,
      0.0, 0.0, 0.0, 0.0,
      // q_scaler (2)
      0.80, 1.10,
  };
  for (double value : values) {
    out << value << "\n";
  }
  return model_path;
}

bool run_ex_options_and_inplace_type_change_case() {
  const std::string model_path = write_two_type_radial_model();
  NepaModel* model = nullptr;
  if (nepa_load_model("cuda", model_path.c_str(), &model) != NEPA_STATUS_OK ||
      model == nullptr) {
    std::cerr << "failed to load two-type model: "
              << nepa_last_error_message() << "\n";
    return false;
  }

  constexpr int nlocal = 2;
  constexpr int nall = 2;
  std::vector<int> ilist = {0, 1};
  std::vector<int> numneigh = {1, 1};
  std::vector<int> neighbors = {1, 0};
  std::vector<int> lammps_types_cc = {1, 1};
  std::vector<int> lammps_types_csi = {1, 2};
  std::vector<int> type_map = {-1, 0, 1};
  std::vector<double> positions = {
      0.0, 0.0, 0.0,
      1.6, 0.2, -0.1,
  };

  auto eval_batch = [&](const std::vector<int>& model_types,
                        double& out_energy,
                        std::vector<double>& out_forces) -> bool {
    int atom_counts[] = {2};
    int atom_offsets[] = {0};
    double box[] = {
        12.0, 0.0, 0.0,
        0.0, 12.0, 0.0,
        0.0, 0.0, 12.0,
    };
    int pbc[] = {1, 1, 1};
    out_forces.assign(6, 0.0);
    NepaStructureBatch batch{};
    batch.num_structures = 1;
    batch.total_atoms = 2;
    batch.atom_counts = atom_counts;
    batch.atom_offsets = atom_offsets;
    batch.types = model_types.data();
    batch.positions_aos3 = positions.data();
    batch.boxes_row_major9 = box;
    batch.pbc_flags3 = pbc;
    NepaFindForceResult batch_result{};
    batch_result.energy_per_structure = &out_energy;
    batch_result.forces_aos3 = out_forces.data();
    return nepa_find_force_batch(model, &batch, &batch_result) == NEPA_STATUS_OK;
  };

  double ref_e_cc = 0.0, ref_e_csi = 0.0;
  std::vector<double> ref_f_cc, ref_f_csi;
  if (!eval_batch({0, 0}, ref_e_cc, ref_f_cc) ||
      !eval_batch({0, 1}, ref_e_csi, ref_f_csi)) {
    std::cerr << "two-type batch reference failed\n";
    nepa_free_model(model);
    return false;
  }
  if (std::abs(ref_e_cc - ref_e_csi) < 1.0e-3) {
    std::cerr << "two-type model energies are unexpectedly degenerate\n";
    nepa_free_model(model);
    return false;
  }

  int* d_ilist = copy_to_device(ilist, "copy ex ilist");
  int* d_numneigh = copy_to_device(numneigh, "copy ex numneigh");
  int* d_neighbors = copy_to_device(neighbors, "copy ex neighbors");
  int* d_types = copy_to_device(lammps_types_cc, "copy ex types");
  int* d_type_map = copy_to_device(type_map, "copy ex type_map");
  double* d_positions = copy_to_device(positions, "copy ex positions");
  double* d_forces = nullptr;
  double* d_virials = nullptr;
  double* d_total_potential = nullptr;
  double* d_total_virial6 = nullptr;
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_forces), 6 * sizeof(double)), "alloc ex forces");
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_virials), 18 * sizeof(double)), "alloc ex virials");
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_total_potential), sizeof(double)), "alloc ex energy");
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_total_virial6), 6 * sizeof(double)), "alloc ex total virial");

  cudaStream_t stream1 = nullptr;
  cudaStream_t stream2 = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking), "create nonblocking stream1");
  check_cuda(cudaStreamCreateWithFlags(&stream2, cudaStreamNonBlocking), "create nonblocking stream2");

  NepaLammpsDeviceNeighborInput input{};
  input.nlocal = nlocal;
  input.nall = nall;
  input.inum = nlocal;
  input.max_neighbors = 1;
  input.neighbor_rows = nlocal;
  input.numneigh_length = nlocal;
  input.ilist = d_ilist;
  input.numneigh = d_numneigh;
  input.neighbors = d_neighbors;
  input.neighbor_atom_stride = 1;
  input.neighbor_slot_stride = 1;
  input.types = d_types;
  input.type_map = d_type_map;
  input.type_map_length = static_cast<int>(type_map.size());
  input.positions = d_positions;
  input.position_atom_stride = 3;
  input.position_component_stride = 1;

  NepaLammpsDeviceNeighborResult result{};
  result.total_potential = d_total_potential;
  result.total_virial6 = d_total_virial6;
  result.forces = d_forces;
  result.force_atom_stride = 3;
  result.force_component_stride = 1;

  bool ok = true;

  // 1. Validate struct_size rejection (too small & too large) & minimal struct_size acceptance.
  NepaLammpsDeviceNeighborOptions bad_opts{};
  bad_opts.struct_size = 0;
  if (nepa_find_force_lammps_device_neighbors_ex(model, &input, &bad_opts, &result) !=
      NEPA_STATUS_INVALID_ARGUMENT) {
    std::cerr << "expected INVALID_ARGUMENT for struct_size=0\n";
    ok = false;
  }
  bad_opts.struct_size = sizeof(NepaLammpsDeviceNeighborOptions) + 8;
  if (nepa_find_force_lammps_device_neighbors_ex(model, &input, &bad_opts, &result) !=
      NEPA_STATUS_INVALID_ARGUMENT) {
    std::cerr << "expected INVALID_ARGUMENT for oversized struct_size\n";
    ok = false;
  }
  NepaLammpsDeviceNeighborOptions min_opts{};
  min_opts.struct_size = sizeof(min_opts.struct_size);
  if (nepa_find_force_lammps_device_neighbors_ex(model, &input, &min_opts, &result) !=
      NEPA_STATUS_OK) {
    std::cerr << "minimal struct_size call failed: " << nepa_last_error_message() << "\n";
    ok = false;
  }

  // 2. Prime cache on non-blocking stream1 with build_id=42 and types={C, C}.
  NepaLammpsDeviceNeighborOptions opts1{};
  opts1.struct_size = sizeof(opts1);
  opts1.stream = static_cast<void*>(stream1);
  opts1.neighbor_build_id = 42;
  if (nepa_find_force_lammps_device_neighbors_ex(model, &input, &opts1, &result) !=
      NEPA_STATUS_OK) {
    std::cerr << "stream1 cache prime failed: " << nepa_last_error_message() << "\n";
    ok = false;
  }

  // 3. Mutate d_types IN PLACE to {C, Si} with the SAME neighbor_build_id=42 (cache hit!).
  check_cuda(
      cudaMemcpyAsync(
          d_types,
          lammps_types_csi.data(),
          lammps_types_csi.size() * sizeof(int),
          cudaMemcpyHostToDevice,
          stream1),
      "mutate d_types in place");
  if (nepa_find_force_lammps_device_neighbors_ex(model, &input, &opts1, &result) !=
      NEPA_STATUS_OK) {
    std::cerr << "in-place type mutation cache hit failed: "
              << nepa_last_error_message() << "\n";
    ok = false;
  }
  double got_e = 0.0;
  std::vector<double> got_f(6, 0.0);
  check_cuda(
      cudaMemcpyAsync(&got_e, d_total_potential, sizeof(double), cudaMemcpyDeviceToHost, stream1),
      "copy mutated energy");
  check_cuda(
      cudaMemcpyAsync(got_f.data(), d_forces, 6 * sizeof(double), cudaMemcpyDeviceToHost, stream1),
      "copy mutated forces");
  check_cuda(cudaStreamSynchronize(stream1), "sync stream1");
  if (std::abs(got_e - ref_e_csi) > 1.0e-6) {
    std::cerr << "in-place type mutation energy mismatch got=" << got_e
              << " expected=" << ref_e_csi << " (stale_cc=" << ref_e_cc << ")\n";
    ok = false;
  }
  for (int k = 0; k < 6; ++k) {
    if (std::abs(got_f[k] - ref_f_csi[k]) > 1.0e-6) {
      std::cerr << "in-place type mutation force mismatch k=" << k
                << " got=" << got_f[k] << " expected=" << ref_f_csi[k] << "\n";
      ok = false;
    }
  }

  // 3b. Invalid atom types on cache hit (out-of-range and unmapped) must return
  //     NEPA_STATUS_INVALID_ARGUMENT rather than silently clamping to element 0.
  const std::vector<int> lammps_types_oob = {1, 99};
  check_cuda(
      cudaMemcpyAsync(
          d_types,
          lammps_types_oob.data(),
          lammps_types_oob.size() * sizeof(int),
          cudaMemcpyHostToDevice,
          stream1),
      "mutate d_types to out-of-range");
  if (nepa_find_force_lammps_device_neighbors_ex(model, &input, &opts1, &result) !=
      NEPA_STATUS_INVALID_ARGUMENT) {
    std::cerr << "expected INVALID_ARGUMENT for out-of-range type on cache hit\n";
    ok = false;
  }
  const std::vector<int> lammps_types_unmapped = {1, 0};
  check_cuda(
      cudaMemcpyAsync(
          d_types,
          lammps_types_unmapped.data(),
          lammps_types_unmapped.size() * sizeof(int),
          cudaMemcpyHostToDevice,
          stream1),
      "mutate d_types to unmapped");
  if (nepa_find_force_lammps_device_neighbors_ex(model, &input, &opts1, &result) !=
      NEPA_STATUS_INVALID_ARGUMENT) {
    std::cerr << "expected INVALID_ARGUMENT for unmapped type on cache hit\n";
    ok = false;
  }
  check_cuda(
      cudaMemcpyAsync(
          d_types,
          lammps_types_csi.data(),
          lammps_types_csi.size() * sizeof(int),
          cudaMemcpyHostToDevice,
          stream1),
      "restore d_types to {C, Si}");
  check_cuda(cudaStreamSynchronize(stream1), "sync stream1 before destroy");

  // 4. Destroy stream1 BEFORE switching to stream2 (verifies model never touches
  //    caller-destroyed stream handles), poison outputs, run normal + workspace-rebuild
  //    calls on stream2, then destroy model without caller syncing stream2.
  check_cuda(cudaStreamDestroy(stream1), "destroy stream1 before reuse");
  stream1 = nullptr;

  const double poison_e = -999999.0;
  const std::vector<double> poison_v(18, -888888.0);
  check_cuda(
      cudaMemcpyAsync(d_total_potential, &poison_e, sizeof(double), cudaMemcpyHostToDevice, stream2),
      "poison total_potential");
  check_cuda(
      cudaMemcpyAsync(d_virials, poison_v.data(), 18 * sizeof(double), cudaMemcpyHostToDevice, stream2),
      "poison virials");

  NepaLammpsDeviceNeighborOptions opts2{};
  opts2.struct_size = sizeof(opts2);
  opts2.stream = static_cast<void*>(stream2);
  opts2.neighbor_build_id = 42;
  if (nepa_find_force_lammps_device_neighbors_ex(model, &input, &opts2, &result) !=
      NEPA_STATUS_OK) {
    std::cerr << "stream2 call after stream1 destroy failed: "
              << nepa_last_error_message() << "\n";
    ok = false;
  }
  check_cuda(
      cudaMemcpyAsync(d_total_potential, &poison_e, sizeof(double), cudaMemcpyHostToDevice, stream2),
      "re-poison total_potential before rebuild");
  result.virials_per_atom9 = d_virials;
  result.virial_atom_stride = 9;
  result.virial_component_stride = 1;
  if (nepa_find_force_lammps_device_neighbors_ex(model, &input, &opts2, &result) !=
      NEPA_STATUS_OK) {
    std::cerr << "stream2 workspace rebuild failed: " << nepa_last_error_message() << "\n";
    ok = false;
  }
  nepa_free_model(model);
  model = nullptr;
  check_cuda(cudaStreamSynchronize(stream2), "sync stream2 after model free");
  std::vector<double> got_v(18, 0.0);
  std::vector<double> got_tot_v6(6, 0.0);
  check_cuda(
      cudaMemcpy(&got_e, d_total_potential, sizeof(double), cudaMemcpyDeviceToHost),
      "copy stream2 energy");
  check_cuda(
      cudaMemcpy(got_v.data(), d_virials, 18 * sizeof(double), cudaMemcpyDeviceToHost),
      "copy stream2 virials");
  check_cuda(
      cudaMemcpy(got_tot_v6.data(), d_total_virial6, 6 * sizeof(double), cudaMemcpyDeviceToHost),
      "copy stream2 total virial6");
  if (std::abs(got_e - ref_e_csi) > 1.0e-6) {
    std::cerr << "stream2 rebuild energy mismatch got=" << got_e
              << " expected=" << ref_e_csi << "\n";
    ok = false;
  }
  const double sum6[6] = {
      got_v[0] + got_v[9],
      got_v[1] + got_v[10],
      got_v[2] + got_v[11],
      0.5 * (got_v[3] + got_v[6] + got_v[12] + got_v[15]),
      0.5 * (got_v[4] + got_v[7] + got_v[13] + got_v[16]),
      0.5 * (got_v[5] + got_v[8] + got_v[14] + got_v[17]),
  };
  for (int c = 0; c < 6; ++c) {
    if (!std::isfinite(sum6[c]) || std::abs(sum6[c] - got_tot_v6[c]) > 1.0e-5) {
      std::cerr << "stream2 virial mismatch c=" << c << " sum=" << sum6[c]
                << " total=" << got_tot_v6[c] << "\n";
      ok = false;
    }
  }

  cudaStreamDestroy(stream2);
  cudaFree(d_ilist);
  cudaFree(d_numneigh);
  cudaFree(d_neighbors);
  cudaFree(d_types);
  cudaFree(d_type_map);
  cudaFree(d_positions);
  cudaFree(d_forces);
  cudaFree(d_virials);
  cudaFree(d_total_potential);
  cudaFree(d_total_virial6);
  return ok;
}

bool run_neighbor_cache_oom_retry_case() {
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create cache stream");
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "query GPU VRAM for OOM test");
  constexpr int kHugeCand = 1000000000;
  const std::size_t bytes_per_atom =
      static_cast<std::size_t>(kHugeCand) * sizeof(int);
  const std::size_t base_atoms =
      std::max<std::size_t>(16, (total_bytes / bytes_per_atom) * 2 + 4);
  bool ok = true;
  {
    nep_adapters::cuda_backend::LammpsDeviceNeighborCache cache;
    cache.ensure_capacity(base_atoms, 8, stream);
    cache.valid = true;
    bool threw = false;
    try {
      // Request >2x total GPU VRAM when growing cand_row_major (same atom count).
      cache.ensure_capacity(base_atoms, kHugeCand, stream);
    } catch (const std::exception&) {
      threw = true;
    }
    const cudaError_t sticky = cudaGetLastError();
    if (sticky != cudaSuccess) {
      std::cerr << "neighbor cache OOM left sticky CUDA error: "
                << cudaGetErrorString(sticky) << "\n";
      ok = false;
    }
    if (!threw) {
      std::cerr << "expected OOM exception from oversized neighbor cache growth\n";
      ok = false;
    }
    if (cache.cand_row_major != nullptr || cache.cand_capacity != 0 || cache.valid) {
      std::cerr << "neighbor cache state not reset after failed growth\n";
      ok = false;
    }
    try {
      cache.ensure_capacity(base_atoms, 8, stream);
    } catch (const std::exception& error) {
      std::cerr << "neighbor cache retry failed: " << error.what() << "\n";
      ok = false;
    }
    if (cache.cand_counts == nullptr || cache.cand_row_major == nullptr ||
        cache.atom_capacity < base_atoms || cache.cand_capacity < 8) {
      std::cerr << "neighbor cache buffers invalid after retry\n";
      ok = false;
    }
  }
  cudaStreamDestroy(stream);
  return ok;
}

std::string write_synthetic_spin_l4_model(
    const std::string& tag,
    int spin_order,
    int spin_soc,
    int spin_n_max) {
  nep_adapters::cuda_backend::ModelProtocol p{};
  p.version = 4;
  p.num_types = 1;
  p.elements = {"Fe"};
  p.cutoff_radial = 5.0;
  p.cutoff_angular = 4.0;
  p.cutoff_max = 5.0;
  p.neighbor_capacity_radial = 32;
  p.neighbor_capacity_angular = 32;
  p.n_max_radial = 1;
  p.n_max_angular = 1;
  p.basis_size_radial = 2;
  p.basis_size_angular = 2;
  p.body_channels.l_max_3body = 4;
  p.hidden_neurons = 4;
  p.spin_mode = 1;
  p.spin_basis_size = 2;
  p.spin_l_max = 4;
  p.spin_n_max = spin_n_max;
  p.spin_order = spin_order;
  p.spin_soc = spin_soc;
  p.spin_scaler = 1;
  p.spin_type_semantics = true;
  p.spin_dof_type_active = {1};
  const auto layout = nep_adapters::cuda_backend::make_spin_density_layout(p);
  const std::size_t struct_dim =
      static_cast<std::size_t>(p.n_max_radial + 1) +
      static_cast<std::size_t>(p.n_max_angular + 1) *
          static_cast<std::size_t>(p.body_channels.channel_count());
  const std::size_t dim = struct_dim + static_cast<std::size_t>(layout.dimension);
  const std::size_t ann_count = (dim + 2) * static_cast<std::size_t>(p.hidden_neurons) + 1;
  const std::size_t ord_desc_count =
      static_cast<std::size_t>(p.n_max_radial + 1) * (p.basis_size_radial + 1) +
      static_cast<std::size_t>(p.n_max_angular + 1) * (p.basis_size_angular + 1);
  const std::size_t spin_param_count = layout.parameter_count(p.num_types, p.spin_basis_size + 1);
  const std::size_t total_params = ann_count + ord_desc_count + spin_param_count;

  const std::string model_path =
      (std::filesystem::temp_directory_path() /
       ("cuda_spin_" + tag + ".nep"))
          .string();
  std::ofstream out(model_path);
  out << "nep 1 Fe\n"
      << "format_version 1\n"
      << "model nep_spin\n"
      << "spin_version 1\n"
      << "cutoff 5 4 32 32\n"
      << "n_max 1 1\n"
      << "basis_size 2 2\n"
      << "l_max 4 0 0\n"
      << "ann 4 0\n"
      << "spin_basis_size 2\n"
      << "spin_l_max 4\n"
      << "spin_n_max " << spin_n_max << "\n"
      << "spin_order " << spin_order << "\n"
      << "spin_soc " << spin_soc << "\n"
      << "spin_scaler 1\n"
      << "spin_type Fe\n"
      << "spin_cutoff 5\n"
      << "energy_reference 0\n"
      << "@ parameters " << total_params << "\n";
  for (std::size_t i = 0; i < total_params; ++i) {
    const double v = 0.65 * std::sin(0.37 * static_cast<double>(i + 1)) +
                     0.35 * std::cos(0.19 * static_cast<double>(i + 1));
    out << v << "\n";
  }
  out << "@ q_scaler " << dim << "\n";
  for (std::size_t i = 0; i < dim; ++i) {
    out << (0.65 + 0.01 * static_cast<double>(i % 20)) << "\n";
  }
  return model_path;
}

bool check_spin_l4_shape(const std::string& tag, int spin_order, int spin_soc, int spin_n_max) {
  const std::string model_path =
      write_synthetic_spin_l4_model(tag, spin_order, spin_soc, spin_n_max);
  NepaModel* model = nullptr;
  if (nepa_load_model("cuda", model_path.c_str(), &model) != NEPA_STATUS_OK ||
      model == nullptr) {
    std::cerr << "failed to load spin " << tag << ": "
              << nepa_last_error_message() << "\n";
    return false;
  }

  std::vector<int> atom_counts = {3};
  std::vector<int> atom_offsets = {0};
  std::vector<int> types = {0, 0, 0};
  std::vector<double> positions = {
      0.10, -0.20, 0.15,
      1.85,  0.45, -0.30,
      0.55,  1.75, 0.90,
  };
  std::vector<double> spins = {
       0.80, -0.35,  0.45,
      -0.50,  0.75, -0.25,
       0.30,  0.40, -0.85,
  };
  std::vector<double> box = {
      12.0, 0.0, 0.0,
      0.0, 12.0, 0.0,
      0.0, 0.0, 12.0,
  };
  std::vector<int> pbc = {1, 1, 1};

  auto eval = [&](const std::vector<double>& pos,
                  const std::vector<double>& sp,
                  double& energy,
                  std::vector<double>& forces,
                  std::vector<double>& mforces) -> bool {
    forces.assign(9, 0.0);
    mforces.assign(9, 0.0);
    NepaStructureBatch batch{};
    batch.num_structures = 1;
    batch.total_atoms = 3;
    batch.atom_counts = atom_counts.data();
    batch.atom_offsets = atom_offsets.data();
    batch.types = types.data();
    batch.positions_aos3 = pos.data();
    batch.spins_aos3 = sp.data();
    batch.boxes_row_major9 = box.data();
    batch.pbc_flags3 = pbc.data();
    NepaFindForceResult res{};
    res.energy_per_structure = &energy;
    res.forces_aos3 = forces.data();
    res.mforces_aos3 = mforces.data();
    return nepa_find_force_batch(model, &batch, &res) == NEPA_STATUS_OK;
  };

  double e0 = 0.0;
  std::vector<double> f0, mf0;
  bool ok = eval(positions, spins, e0, f0, mf0) && std::isfinite(e0);
  for (double v : f0) ok = ok && std::isfinite(v);
  for (double v : mf0) ok = ok && std::isfinite(v);
  constexpr double step = 2.0e-3;
  double max_f_err = 0.0;
  double max_mf_err = 0.0;
  if (ok) {
    for (std::size_t k = 0; k < positions.size(); ++k) {
      std::vector<double> p_plus = positions, p_minus = positions;
      p_plus[k] += step;
      p_minus[k] -= step;
      double ep = 0.0, em = 0.0;
      std::vector<double> fp, mfp, fm, mfm;
      if (!eval(p_plus, spins, ep, fp, mfp) || !eval(p_minus, spins, em, fm, mfm) ||
          !std::isfinite(ep) || !std::isfinite(em)) {
        ok = false;
        break;
      }
      const double fd = (ep - em) / (2.0 * step);
      const double err = std::abs(fd + f0[k]);
      if (!std::isfinite(err)) {
        ok = false;
        break;
      }
      max_f_err = std::max(max_f_err, err);
    }
    for (std::size_t k = 0; k < spins.size(); ++k) {
      std::vector<double> s_plus = spins, s_minus = spins;
      s_plus[k] += step;
      s_minus[k] -= step;
      double ep = 0.0, em = 0.0;
      std::vector<double> fp, mfp, fm, mfm;
      if (!eval(positions, s_plus, ep, fp, mfp) || !eval(positions, s_minus, em, fm, mfm) ||
          !std::isfinite(ep) || !std::isfinite(em)) {
        ok = false;
        break;
      }
      const double fd = (ep - em) / (2.0 * step);
      const double err = std::abs(fd + mf0[k]);
      if (!std::isfinite(err)) {
        ok = false;
        break;
      }
      max_mf_err = std::max(max_mf_err, err);
    }
  }
  double f_scale = 0.0;
  for (double v : f0) f_scale = std::max(f_scale, std::abs(v));
  double mf_scale = 0.0;
  for (double v : mf0) mf_scale = std::max(mf_scale, std::abs(v));
  const double f_tol = 3.0e-3 + 1.0e-4 * f_scale;
  const double mf_tol = 3.0e-3 + 1.0e-4 * mf_scale;
  if (!ok || !(f_scale > 1.0e-3) || !(mf_scale > 1.0e-3) ||
      !(max_f_err < f_tol) || !(max_mf_err < mf_tol)) {
    std::cerr << "spin " << tag << " FD check failed: ok=" << ok
              << " f_scale=" << f_scale << " mf_scale=" << mf_scale
              << " max_f_err=" << max_f_err << " max_mf_err=" << max_mf_err << "\n";
    ok = false;
  }
  nepa_free_model(model);
  return ok;
}

bool run_spin_l4_low_order_case() {
  return check_spin_l4_shape("l4s1_nosoc_c1", 1, 0, 0) &&
         check_spin_l4_shape("l4s2_nosoc_c1", 2, 0, 0) &&
         check_spin_l4_shape("l4s2_soc_c2", 2, 1, 1);
}

bool run_unfused_zbl_and_edge_cases() {
  // 1. Unfused ZBL (zbl_outer=2.5 > cutoff_radial=2.0) per-atom virial + ghost total virial.
  const std::string zbl_path =
      (std::filesystem::temp_directory_path() / "cuda_lammps_kk_unfused_zbl.nep").string();
  {
    std::ofstream out(zbl_path);
    out << "nep4_zbl 1 C\n"
        << "zbl 0.5 2.5\n"
        << "cutoff 2.0 1.0 8 1\n"
        << "n_max 1 0\n"
        << "basis_size 2 0\n"
        << "l_max 0 0 0\n"
        << "ANN 2 0\n";
    const double values[] = {
        0.20, -0.10, 0.05, 0.15,
        0.01, -0.02,
        0.30, -0.25,
        0.04,
        0.70, -0.15, 0.05, -0.30, 0.20, -0.10, 0.0,
        0.80, 1.10,
    };
    for (double v : values) out << v << "\n";
  }
  NepaModel* model = nullptr;
  if (nepa_load_model("cuda", zbl_path.c_str(), &model) != NEPA_STATUS_OK || !model) {
    std::cerr << "failed to load unfused ZBL model: " << nepa_last_error_message() << "\n";
    return false;
  }
  bool ok = true;
  {
    // Atom 0 (owned) and atom 1 (ghost) separated by 2.2 A (> cutoff_radial=2.0, < zbl_outer=2.5),
    // so ONLY unfused ZBL contributes force and virial!
    std::vector<int> ilist = {0};
    std::vector<int> numneigh = {1, 0};
    std::vector<int> neighbors = {1, -1};
    std::vector<int> types = {0, 0};
    std::vector<double> positions = {0.0, 0.0, 0.0, 2.2, 0.0, 0.0};
    int* d_ilist = copy_to_device(ilist, "zbl ilist");
    int* d_numneigh = copy_to_device(numneigh, "zbl numneigh");
    int* d_neighbors = copy_to_device(neighbors, "zbl neighbors");
    int* d_types = copy_to_device(types, "zbl types");
    double* d_positions = copy_to_device(positions, "zbl positions");
    double *d_f = nullptr, *d_v = nullptr, *d_e = nullptr, *d_v6 = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_f), 6 * sizeof(double)), "zbl f");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_v), 18 * sizeof(double)), "zbl v");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_e), sizeof(double)), "zbl e");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_v6), 6 * sizeof(double)), "zbl v6");
    NepaLammpsDeviceNeighborInput in{};
    in.nlocal = 1;
    in.nall = 2;
    in.inum = 1;
    in.max_neighbors = 1;
    in.neighbor_rows = 2;
    in.numneigh_length = 2;
    in.ilist = d_ilist;
    in.numneigh = d_numneigh;
    in.neighbors = d_neighbors;
    in.neighbor_atom_stride = 1;
    in.neighbor_slot_stride = 1;
    in.types = d_types;
    in.positions = d_positions;
    in.position_atom_stride = 3;
    in.position_component_stride = 1;
    NepaLammpsDeviceNeighborResult res{};
    res.total_potential = d_e;
    res.total_virial6 = d_v6;
    res.forces = d_f;
    res.force_atom_stride = 3;
    res.force_component_stride = 1;
    res.virials_per_atom9 = d_v;
    res.virial_atom_stride = 9;
    res.virial_component_stride = 1;
    if (nepa_find_force_lammps_device_neighbors(model, &in, &res) != NEPA_STATUS_OK) {
      std::cerr << "unfused ZBL device call failed: " << nepa_last_error_message() << "\n";
      ok = false;
    } else {
      std::vector<double> hv(18, 0.0), hv6(6, 0.0);
      check_cuda(cudaMemcpy(hv.data(), d_v, 18 * sizeof(double), cudaMemcpyDeviceToHost), "copy zbl v");
      check_cuda(cudaMemcpy(hv6.data(), d_v6, 6 * sizeof(double), cudaMemcpyDeviceToHost), "copy zbl v6");
      // Ghost atom 1 gets the ZBL per-atom virial; total_virial6[0] gets the center-atom ZBL virial.
      if (std::abs(hv[9]) <= 1.0e-8 || std::abs(hv6[0]) <= 1.0e-8 ||
          std::abs((hv[0] + hv[9]) - hv6[0]) > 1.0e-5) {
        std::cerr << "unfused ZBL virial mismatch v0_xx=" << hv[0]
                  << " v1_xx=" << hv[9] << " tot_xx=" << hv6[0] << "\n";
        ok = false;
      }
    }

    double single_center_energy = 0.0;
    check_cuda(cudaMemcpy(&single_center_energy, d_e, sizeof(double), cudaMemcpyDeviceToHost),
               "copy single center energy");

    // 2. type_map == nullptr with invalid model type must fail with INVALID_ARGUMENT.
    const std::vector<int> bad_types = {0, 5};
    check_cuda(cudaMemcpy(d_types, bad_types.data(), 2 * sizeof(int), cudaMemcpyHostToDevice), "bad raw types");
    if (nepa_find_force_lammps_device_neighbors(model, &in, &res) != NEPA_STATUS_INVALID_ARGUMENT) {
      std::cerr << "expected INVALID_ARGUMENT for invalid raw types with type_map==nullptr\n";
      ok = false;
    }
    check_cuda(cudaMemcpy(d_types, types.data(), 2 * sizeof(int), cudaMemcpyHostToDevice), "restore raw types");

    // 3. max_neighbors == 0 (isolated atom) must succeed cleanly.
    const std::vector<int> zero_numneigh = {0, 0};
    check_cuda(cudaMemcpy(d_numneigh, zero_numneigh.data(), 2 * sizeof(int), cudaMemcpyHostToDevice), "zero numneigh");
    in.max_neighbors = 0;
    if (nepa_find_force_lammps_device_neighbors(model, &in, &res) != NEPA_STATUS_OK) {
      std::cerr << "max_neighbors==0 call failed: " << nepa_last_error_message() << "\n";
      ok = false;
    }

    // 4. 0 < inum < nlocal must zero inactive local atoms' neighbor counts safely.
    in.nlocal = 2;
    in.nall = 2;
    in.inum = 1;
    in.max_neighbors = 1;
    check_cuda(cudaMemcpy(d_numneigh, numneigh.data(), 2 * sizeof(int), cudaMemcpyHostToDevice), "restore numneigh");
    if (nepa_find_force_lammps_device_neighbors(model, &in, &res) != NEPA_STATUS_OK) {
      std::cerr << "inum < nlocal call failed: " << nepa_last_error_message() << "\n";
      ok = false;
    }

    double partial_energy = 0.0;
    check_cuda(cudaMemcpy(&partial_energy, d_e, sizeof(double), cudaMemcpyDeviceToHost),
               "copy partial list energy");
    if (!std::isfinite(partial_energy) ||
        std::abs(partial_energy - single_center_energy) > 1.0e-8) {
      std::cerr << "inactive center contributed to total energy\n";
      ok = false;
    }

    cudaFree(d_ilist);
    cudaFree(d_numneigh);
    cudaFree(d_neighbors);
    cudaFree(d_types);
    cudaFree(d_positions);
    cudaFree(d_f);
    cudaFree(d_v);
    cudaFree(d_e);
    cudaFree(d_v6);
  }
  nepa_free_model(model);
  return ok;
}

}  // namespace

int main() {
  if (!check_external_workspace_plan()) {
    std::cerr << "external workspace contract failed\n";
    return EXIT_FAILURE;
  }
  if (!nep_adapters::register_cuda_engine()) {
    std::cerr << "failed to register CUDA engine\n";
    return EXIT_FAILURE;
  }

  const std::string model_path = write_radial_model();
  NepaModel* model = nullptr;
  const NepaStatus load_status =
      nepa_load_model("cuda", model_path.c_str(), &model);
  if (load_status != NEPA_STATUS_OK || model == nullptr) {
    std::cerr << "failed to load model status=" << load_status
              << " path=" << model_path << "\n";
    return EXIT_FAILURE;
  }

  int atom_counts[] = {2};
  int atom_offsets[] = {0};
  int batch_types[] = {0, 0};
  double positions_aos[] = {
      0.0, 0.0, 0.0,
      1.5, 0.0, 0.0,
  };
  double box[] = {
      8.0, 0.0, 0.0,
      0.0, 8.0, 0.0,
      0.0, 0.0, 8.0,
  };
  int pbc[] = {1, 1, 1};
  double batch_energy[] = {0.0};
  double batch_potential[2] = {};
  double batch_forces[6] = {};
  double batch_virials_per_atom[18] = {};
  NepaStructureBatch batch{};
  batch.num_structures = 1;
  batch.total_atoms = 2;
  batch.atom_counts = atom_counts;
  batch.atom_offsets = atom_offsets;
  batch.types = batch_types;
  batch.positions_aos3 = positions_aos;
  batch.boxes_row_major9 = box;
  batch.pbc_flags3 = pbc;
  NepaFindForceResult batch_result{};
  batch_result.energy_per_structure = batch_energy;
  batch_result.potential_per_atom = batch_potential;
  batch_result.forces_aos3 = batch_forces;
  batch_result.virials_per_atom_row_major9 = batch_virials_per_atom;
  const NepaStatus batch_status =
      nepa_find_force_batch(model, &batch, &batch_result);
  if (batch_status != NEPA_STATUS_OK) {
    std::cerr << "batch status=" << batch_status << "\n";
    nepa_free_model(model);
    return EXIT_FAILURE;
  }

  const bool legacy_ok = run_device_layout_case(
      model,
      "legacy_aos",
      false,
      false,
      batch_energy[0],
      batch_forces,
      batch_potential,
      batch_virials_per_atom);
  const bool nolegacy_ok = run_device_layout_case(
      model,
      "nolegacy_soa",
      true,
      true,
      batch_energy[0],
      batch_forces,
      batch_potential,
      batch_virials_per_atom);
  const bool legacy_after_nolegacy_ok = run_device_layout_case(
      model,
      "legacy_aos_after_nolegacy_soa",
      false,
      true,
      batch_energy[0],
      batch_forces,
      batch_potential,
      batch_virials_per_atom);
  const bool ghost_virial_ok = run_ghost_per_atom_virial_case(model);

  nepa_free_model(model);
  const bool zbl_ok = run_zbl_force_only_case();
  const bool compact_ok = run_compact_device_neighbor_capacity_case();
  const bool ex_and_type_swap_ok = run_ex_options_and_inplace_type_change_case();
  const bool cache_oom_retry_ok = run_neighbor_cache_oom_retry_case();
  const bool spin_l4_low_order_ok = run_spin_l4_low_order_case();
  const bool unfused_zbl_and_edges_ok = run_unfused_zbl_and_edge_cases();
  return legacy_ok && nolegacy_ok && legacy_after_nolegacy_ok &&
          ghost_virial_ok && zbl_ok && compact_ok &&
          ex_and_type_swap_ok && cache_oom_retry_ok && spin_l4_low_order_ok &&
          unfused_zbl_and_edges_ok ?
      EXIT_SUCCESS :
      EXIT_FAILURE;
}
