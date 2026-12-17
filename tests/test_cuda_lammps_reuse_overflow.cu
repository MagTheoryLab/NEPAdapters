#include "nep_adapters/api.h"
#include "nep_adapters/engines/cuda.hpp"

#include <cuda_runtime.h>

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

std::string write_model(int radial, int angular) {
  const auto path = std::filesystem::temp_directory_path() /
      ("cuda_lammps_growth_" + std::to_string(radial) + "_" +
       std::to_string(angular) + ".nep");
  std::ofstream out(path);
  out << "nep4 1 C\ncutoff 5 4 " << radial << " " << angular << "\n"
      << "n_max 0 0\nbasis_size 0 0\nl_max 1 0 0\nANN 2 0\n";
  for (double v : {0.2, -0.1, 0.05, 0.15, 0.01, -0.02, 0.30, -0.25,
                   0.04, 0.07, -0.015, 0.80, 1.10}) {
    out << v << "\n";
  }
  return path.string();
}

}  // namespace

int main() {
  if (!nep_adapters::register_cuda_engine()) {
    std::cerr << "failed to register CUDA engine\n";
    return EXIT_FAILURE;
  }

  // Reproduce the 31 -> ceil(31 * 1.25) = 39 -> 40 angular boundary
  // without relying on a particular MD trajectory or neighbor rebuild.
  constexpr int atom_count = 41;
  constexpr int max_neighbors = atom_count - 1;
  std::vector<int> ilist, neighbors;
  std::vector<double> dense_positions;
  for (int i = 0; i < atom_count; ++i) {
    ilist.push_back(i);
    dense_positions.insert(dense_positions.end(),
        {0.7 * (i % 4), 0.7 * ((i / 4) % 4), 0.7 * (i / 16)});
    for (int j = 0; j < atom_count; ++j) {
      if (j != i) neighbors.push_back(j);
    }
  }
  const std::vector<int> numneigh(atom_count, max_neighbors);
  const std::vector<int> types(atom_count, 0);
  auto sparse_positions = dense_positions;
  sparse_positions.back() = 8.0;

  int* d_ilist = copy_to_device(ilist, "copy ilist");
  int* d_numneigh = copy_to_device(numneigh, "copy numneigh");
  int* d_neighbors = copy_to_device(neighbors, "copy neighbors");
  int* d_types = copy_to_device(types, "copy types");
  double* d_positions = copy_to_device(sparse_positions, "copy positions");
  double* d_forces = nullptr;
  check_cuda(
      cudaMalloc(
          reinterpret_cast<void**>(&d_forces),
          sparse_positions.size() * sizeof(double)),
      "allocate forces");

  NepaLammpsDeviceNeighborInput input{};
  input.nlocal = atom_count;
  input.nall = atom_count;
  input.inum = atom_count;
  input.max_neighbors = max_neighbors;
  input.neighbor_rows = atom_count;
  input.numneigh_length = atom_count;
  input.ilist = d_ilist;
  input.numneigh = d_numneigh;
  input.neighbors = d_neighbors;
  input.neighbor_atom_stride = max_neighbors;
  input.neighbor_slot_stride = 1;
  input.types = d_types;
  input.positions = d_positions;
  input.position_atom_stride = 3;
  input.position_component_stride = 1;

  NepaLammpsDeviceNeighborResult result{};
  result.forces = d_forces;
  result.force_atom_stride = 3;
  result.force_component_stride = 1;

  const auto run = [&](int radial, int angular, int generation) {
    const auto path = write_model(radial, angular);
    NepaModel* model = nullptr;
    if (nepa_load_model("cuda", path.c_str(), &model) != NEPA_STATUS_OK)
      throw std::runtime_error(nepa_last_error_message());
    std::filesystem::remove(path);
    NepaLammpsDeviceNeighborOptions options{};
    options.struct_size = sizeof(options);
    options.neighbor_build_id = generation;
    std::vector<double> values;
    for (const auto* x : {&sparse_positions, &dense_positions, &dense_positions,
                          &sparse_positions}) {
      check_cuda(cudaMemcpy(d_positions, x->data(), x->size() * sizeof(double),
                            cudaMemcpyHostToDevice), "update positions");
      if (nepa_find_force_lammps_device_neighbors_ex(model, &input, &options, &result)
          != NEPA_STATUS_OK) throw std::runtime_error(nepa_last_error_message());
      const auto offset = values.size();
      values.resize(offset + x->size());
      check_cuda(cudaMemcpy(values.data() + offset, d_forces, x->size() * sizeof(double),
                            cudaMemcpyDeviceToHost), "read forces");
    }
    // Reuse must still reject malformed rows even after all slots fit.
    if (generation) ++options.neighbor_build_id;
    const int invalid = max_neighbors + 1;
    check_cuda(cudaMemcpy(d_numneigh, &invalid, sizeof(int), cudaMemcpyHostToDevice), "bad count");
    if (nepa_find_force_lammps_device_neighbors_ex(model, &input, &options, &result)
        != NEPA_STATUS_INVALID_ARGUMENT) throw std::runtime_error("accepted invalid row");
    check_cuda(cudaMemcpy(d_numneigh, numneigh.data(), sizeof(int), cudaMemcpyHostToDevice), "restore count");
    nepa_free_model(model);
    return values;
  };
  const auto reference = run(64, 64, 0);
  if (std::abs(reference.front() - reference[dense_positions.size()]) < 1.0e-6)
    throw std::runtime_error("fixture must resolve the added neighbor");
  for (int generation : {0, 42}) {
    for (const auto& actual : {run(31, 64, generation), run(64, 31, generation),
                               run(31, 31, generation)}) {
      for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - reference[i]) > 1e-7)
          throw std::runtime_error("neighbor growth changed forces");
      }
    }
  }

  cudaFree(d_ilist);
  cudaFree(d_numneigh);
  cudaFree(d_neighbors);
  cudaFree(d_types);
  cudaFree(d_positions);
  cudaFree(d_forces);
  return EXIT_SUCCESS;
}
