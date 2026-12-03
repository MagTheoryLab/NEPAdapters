#include "nep_adapters/api.h"
#include "nep_adapters/engines/cpu.hpp"
#include "nep_adapters/virial_order.hpp"

#include "cpu_test_utils.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#if defined(NEP_ADAPTERS_TEST_EXPECT_OPENMP) && !defined(_OPENMP)
#error "Expected OpenMP to be enabled for nep_adapters_cpu_lammps_neighbors_test"
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace {

struct LammpsInputStorage {
  int nlocal = 0;
  std::vector<int> ilist;
  std::vector<int> numneigh;
  std::vector<std::vector<int>> neighbors;
  std::vector<int*> firstneigh;
  std::vector<int> types;
  std::vector<int> type_map;
  std::vector<double> positions;
  std::vector<double*> position_rows;
};

struct LammpsPrediction {
  double total_potential = 0.0;
  double total_virial6[6] = {};
  std::vector<double> potential;
  std::vector<double> forces;
  std::vector<double*> force_rows;
  std::vector<double> virials_per_atom9;
  std::vector<double*> virial_rows;
};

LammpsInputStorage make_lammps_input(const cpu_test::Frame& frame) {
  LammpsInputStorage input;
  input.nlocal = static_cast<int>(frame.types.size());
  input.ilist.resize(static_cast<std::size_t>(input.nlocal));
  input.numneigh.assign(static_cast<std::size_t>(input.nlocal), 0);
  input.neighbors.resize(static_cast<std::size_t>(input.nlocal));
  input.firstneigh.assign(static_cast<std::size_t>(input.nlocal), nullptr);
  input.types.resize(static_cast<std::size_t>(input.nlocal));
  input.positions = frame.positions_aos3;
  input.position_rows.resize(static_cast<std::size_t>(input.nlocal));

  int max_type = 0;
  for (int i = 0; i < input.nlocal; ++i) {
    input.ilist[static_cast<std::size_t>(i)] = i;
    input.types[static_cast<std::size_t>(i)] = frame.types[static_cast<std::size_t>(i)] + 1;
    max_type = std::max(max_type, input.types[static_cast<std::size_t>(i)]);
    input.position_rows[static_cast<std::size_t>(i)] =
        input.positions.data() + 3 * static_cast<std::size_t>(i);
  }

  input.type_map.assign(static_cast<std::size_t>(max_type + 1), -1);
  for (int i = 0; i < input.nlocal; ++i) {
    input.type_map[static_cast<std::size_t>(input.types[static_cast<std::size_t>(i)])] =
        frame.types[static_cast<std::size_t>(i)];
  }

  for (int i = 0; i < input.nlocal; ++i) {
    std::vector<int>& neighbors = input.neighbors[static_cast<std::size_t>(i)];
    neighbors.reserve(static_cast<std::size_t>(input.nlocal > 0 ? input.nlocal - 1 : 0));
    for (int j = 0; j < input.nlocal; ++j) {
      if (j != i) {
        neighbors.push_back(j);
      }
    }
    input.numneigh[static_cast<std::size_t>(i)] = static_cast<int>(neighbors.size());
    input.firstneigh[static_cast<std::size_t>(i)] =
        neighbors.empty() ? nullptr : neighbors.data();
  }

  return input;
}

LammpsPrediction make_prediction_storage(int nlocal) {
  LammpsPrediction prediction;
  prediction.potential.assign(static_cast<std::size_t>(nlocal), 0.0);
  prediction.forces.assign(static_cast<std::size_t>(nlocal) * 3, 0.0);
  prediction.force_rows.resize(static_cast<std::size_t>(nlocal));
  prediction.virials_per_atom9.assign(static_cast<std::size_t>(nlocal) * 9, 0.0);
  prediction.virial_rows.resize(static_cast<std::size_t>(nlocal));

  for (int i = 0; i < nlocal; ++i) {
    prediction.force_rows[static_cast<std::size_t>(i)] =
        prediction.forces.data() + 3 * static_cast<std::size_t>(i);
    prediction.virial_rows[static_cast<std::size_t>(i)] =
        prediction.virials_per_atom9.data() + 9 * static_cast<std::size_t>(i);
  }
  return prediction;
}

LammpsPrediction run_adapter(
    const std::string& model_path,
    LammpsInputStorage& input) {
  NepaModel* model = nullptr;
  if (nepa_load_model("cpu", model_path.c_str(), &model) != NEPA_STATUS_OK ||
      model == nullptr) {
    std::exit(EXIT_FAILURE);
  }

  LammpsPrediction prediction = make_prediction_storage(input.nlocal);
  NepaLammpsNeighborInput lammps_input{};
  lammps_input.nlocal = input.nlocal;
  lammps_input.inum = input.nlocal;
  lammps_input.ilist = input.ilist.data();
  lammps_input.numneigh = input.numneigh.data();
  lammps_input.firstneigh = input.firstneigh.data();
  lammps_input.types = input.types.data();
  lammps_input.type_map = input.type_map.data();
  lammps_input.positions = input.position_rows.data();

  NepaLammpsNeighborResult result{};
  result.total_potential = &prediction.total_potential;
  result.total_virial6 = prediction.total_virial6;
  result.potential_per_atom = prediction.potential.data();
  result.forces = prediction.force_rows.data();
  result.virials_per_atom9 = prediction.virial_rows.data();

  const NepaStatus status =
      nepa_find_force_lammps_neighbors(model, &lammps_input, &result);
  nepa_free_model(model);
  if (status != NEPA_STATUS_OK) {
    std::exit(EXIT_FAILURE);
  }

  return prediction;
}

struct ScopedTempDir {
  std::filesystem::path path;

  explicit ScopedTempDir(const char* prefix) {
    const std::filesystem::path base = std::filesystem::temp_directory_path();
    std::random_device rd;
    std::mt19937_64 rng(
        (static_cast<std::uint64_t>(rd()) << 32) ^
        static_cast<std::uint64_t>(rd()) ^
        static_cast<std::uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    for (int attempt = 0; attempt < 256; ++attempt) {
      std::filesystem::path candidate =
          base / (std::string(prefix) + "_" + std::to_string(rng()));
      std::error_code ec;
      if (std::filesystem::create_directory(candidate, ec) && !ec) {
        path = std::move(candidate);
        return;
      }
    }
    std::cerr << "failed to create unique temporary directory for " << prefix << '\n';
    std::exit(EXIT_FAILURE);
  }

  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;

  ~ScopedTempDir() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  }
};

bool is_finite_vector(const std::vector<double>& values) {
  for (double value : values) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

bool is_finite_prediction(const LammpsPrediction& pred) {
  if (!std::isfinite(pred.total_potential) ||
      !is_finite_vector(pred.potential) ||
      !is_finite_vector(pred.forces) ||
      !is_finite_vector(pred.virials_per_atom9)) {
    return false;
  }
  for (int i = 0; i < 6; ++i) {
    if (!std::isfinite(pred.total_virial6[i])) {
      return false;
    }
  }
  return true;
}

double max_abs_diff(const std::vector<double>& lhs, const std::vector<double>& rhs) {
  if (lhs.size() != rhs.size()) {
    return INFINITY;
  }

  double max_diff = 0.0;
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    if (!std::isfinite(lhs[i]) || !std::isfinite(rhs[i])) {
      return INFINITY;
    }
    max_diff = std::max(max_diff, std::abs(lhs[i] - rhs[i]));
  }
  return max_diff;
}

double max_abs_diff6(const double lhs[6], const double rhs[6]) {
  double max_diff = 0.0;
  for (int i = 0; i < 6; ++i) {
    if (!std::isfinite(lhs[i]) || !std::isfinite(rhs[i])) {
      return INFINITY;
    }
    max_diff = std::max(max_diff, std::abs(lhs[i] - rhs[i]));
  }
  return max_diff;
}

bool abs_diff_within(const double lhs, const double rhs, const double tolerance) {
  return std::isfinite(lhs) && std::isfinite(rhs) &&
         std::abs(lhs - rhs) <= tolerance;
}

void reference_lammps_virial6(
    const cpu_test::Frame& frame,
    double out[6]) {
  for (int component = 0; component < 6; ++component) {
    out[component] = nep_adapters::lammps_voigt6_from_nep_compute_raw9(
        frame.reference_virial_row_major9,
        component);
  }
}

LammpsPrediction evaluate_loaded_model(
    NepaModel* model,
    LammpsInputStorage& input) {
  LammpsPrediction prediction;
  prediction.potential.assign(static_cast<std::size_t>(input.nlocal), 0.0);
  prediction.forces.assign(3 * static_cast<std::size_t>(input.nlocal), 0.0);
  prediction.force_rows.resize(static_cast<std::size_t>(input.nlocal));
  prediction.virials_per_atom9.assign(9 * static_cast<std::size_t>(input.nlocal), 0.0);
  prediction.virial_rows.resize(static_cast<std::size_t>(input.nlocal));
  for (int i = 0; i < input.nlocal; ++i) {
    prediction.force_rows[static_cast<std::size_t>(i)] =
        prediction.forces.data() + 3 * static_cast<std::size_t>(i);
    prediction.virial_rows[static_cast<std::size_t>(i)] =
        prediction.virials_per_atom9.data() + 9 * static_cast<std::size_t>(i);
  }

  NepaLammpsNeighborInput lammps_input{};
  lammps_input.nlocal = input.nlocal;
  lammps_input.inum = input.nlocal;
  lammps_input.ilist = input.ilist.data();
  lammps_input.numneigh = input.numneigh.data();
  lammps_input.firstneigh = input.firstneigh.data();
  lammps_input.types = input.types.data();
  lammps_input.type_map = input.type_map.data();
  lammps_input.positions = input.position_rows.data();

  NepaLammpsNeighborResult result{};
  result.total_potential = &prediction.total_potential;
  result.total_virial6 = prediction.total_virial6;
  result.potential_per_atom = prediction.potential.data();
  result.forces = prediction.force_rows.data();
  result.virials_per_atom9 = prediction.virial_rows.data();

  const NepaStatus status =
      nepa_find_force_lammps_neighbors(model, &lammps_input, &result);
  if (status != NEPA_STATUS_OK) {
    std::exit(EXIT_FAILURE);
  }
  return prediction;
}

bool verify_nested_omp_team_reduction(
    const std::string& model_path,
    LammpsInputStorage& input,
    const LammpsPrediction& reference,
    const double tolerance) {
#if defined(_OPENMP)
  NepaModel* model = nullptr;
  if (nepa_load_model("cpu", model_path.c_str(), &model) != NEPA_STATUS_OK ||
      model == nullptr) {
    return false;
  }

  const int saved_threads = omp_get_max_threads();
#if defined(_MSC_VER)
  const int saved_nested = omp_get_nested();
  omp_set_nested(0);
#else
  const int saved_max_levels = omp_get_max_active_levels();
  omp_set_max_active_levels(1);
#endif
  omp_set_num_threads(4);
  const LammpsPrediction mt_pred = evaluate_loaded_model(model, input);

  int observed_max_threads = 0;
  int observed_inner_threads = 0;
  LammpsPrediction nested_pred;
#pragma omp parallel num_threads(2)
  {
#pragma omp single
    {
      observed_max_threads = omp_get_max_threads();
#pragma omp parallel num_threads(4)
      {
#pragma omp single
        {
          observed_inner_threads = omp_get_num_threads();
        }
      }
      nested_pred = evaluate_loaded_model(model, input);
    }
  }
  omp_set_num_threads(saved_threads);
#if defined(_MSC_VER)
  omp_set_nested(saved_nested);
#else
  omp_set_max_active_levels(saved_max_levels);
#endif
  nepa_free_model(model);

  if (observed_max_threads != 4 || observed_inner_threads != 1) {
    std::cerr << "nested OpenMP test did not trigger team shrinkage:"
              << " observed_max_threads=" << observed_max_threads
              << " observed_inner_threads=" << observed_inner_threads << '\n';
    return false;
  }

  const double mt_force_diff = max_abs_diff(mt_pred.forces, reference.forces);
  const double nested_force_diff = max_abs_diff(nested_pred.forces, reference.forces);
  const double nested_virial_diff =
      max_abs_diff6(nested_pred.total_virial6, reference.total_virial6);
  const double nested_energy_diff =
      std::abs(nested_pred.total_potential - reference.total_potential);
  if (!is_finite_prediction(mt_pred) || !is_finite_prediction(nested_pred) ||
      !(mt_force_diff <= tolerance) || !(nested_force_diff <= tolerance) ||
      !(nested_virial_diff <= tolerance) ||
      !abs_diff_within(nested_pred.total_potential, reference.total_potential, tolerance)) {
    std::cerr << "nested OpenMP fused reduction regression failed:"
              << " mt_force_diff=" << mt_force_diff
              << " nested_force_diff=" << nested_force_diff
              << " nested_virial_diff=" << nested_virial_diff
              << " nested_energy_diff=" << nested_energy_diff << '\n';
    return false;
  }
#else
  (void)model_path;
  (void)input;
  (void)reference;
  (void)tolerance;
#endif
  return true;
}

bool verify_legacy_lmax1_q222_order_independence(
    const std::string& lmax4_model_path,
    LammpsInputStorage& lmax4_input,
    const double tolerance) {
  ScopedTempDir temp_dir("nep_adapters_cpu_legacy_lmax1_q222");
  const std::filesystem::path model_path = temp_dir.path / "model.nep";
  {
    std::ofstream out(model_path);
    out << "nep4 1 C\n"
        << "cutoff 4 4 16 16\n"
        << "n_max 1 1\n"
        << "basis_size 1 1\n"
        << "l_max 1 2 0\n"
        << "ANN 3 0\n";
    // dim = 2 + 2*(1+1) = 6; num_para_ann = (6+2)*3*1 + 1 = 25
    for (int i = 0; i < 25; ++i) {
      out << (0.13 * ((i % 7) - 3) + 0.07) << '\n';
    }
    // num_para_descriptor = 1 * (2*2 + 2*2) = 8
    for (int i = 0; i < 8; ++i) {
      out << (0.45 + 0.05 * i) << '\n';
    }
    // q_scaler (dim = 6)
    for (int i = 0; i < 6; ++i) {
      out << "1.0\n";
    }
  }

  NepaModel* model = nullptr;
  const NepaStatus load_status =
      nepa_load_model("cpu", model_path.string().c_str(), &model);
  if (load_status != NEPA_STATUS_OK || model == nullptr) {
    std::cerr << "failed to load temporary legacy l_max 1 2 0 NEP4 model\n";
    return false;
  }

  // 10 atoms within cutoff so each atom has 9 neighbors (hits 8-wide AVX-512,
  // 4-wide NEON/AVX2, scalar fallback, and scalar tail paths).
  LammpsInputStorage st;
  st.nlocal = 10;
  st.ilist.resize(10);
  st.numneigh.resize(10);
  st.neighbors.resize(10);
  st.firstneigh.resize(10);
  st.types.assign(10, 1);
  st.type_map = {-1, 0};
  st.positions = {
      0.0, 0.0, 0.0,
      1.4, 0.2, 0.1,
      0.1, 1.5, -0.2,
      -0.2, 0.1, 1.6,
      1.3, 1.2, 0.3,
      -1.2, 0.4, -0.3,
      0.4, -1.3, 0.5,
      -0.5, -0.4, -1.4,
      1.1, -0.8, 0.9,
      -0.9, 1.1, 0.8,
  };
  st.position_rows.resize(10);
  for (int i = 0; i < 10; ++i) {
    st.ilist[static_cast<std::size_t>(i)] = i;
    st.position_rows[static_cast<std::size_t>(i)] =
        st.positions.data() + 3 * static_cast<std::size_t>(i);
    for (int j = 0; j < 10; ++j) {
      if (i != j) {
        st.neighbors[static_cast<std::size_t>(i)].push_back(j);
      }
    }
    st.numneigh[static_cast<std::size_t>(i)] =
        static_cast<int>(st.neighbors[static_cast<std::size_t>(i)].size());
    st.firstneigh[static_cast<std::size_t>(i)] =
        st.neighbors[static_cast<std::size_t>(i)].data();
  }

  // Golden reference energy and forces verified against independent NEP::compute
  // (nepa_find_force_batch on a 50x50x50 box, max force diff 1.0e-13).
  constexpr double kReferenceEnergy = 2.6481974632962957;
  const std::vector<double> kReferenceForces = {
      -0.026968731299220672, -0.036574801991071472, -0.037836440302848634,
       0.17251390189302634,   0.0052271951632601923,-0.0076278614542684212,
       0.0048306722984964214, 0.17819295423429965,  -0.053229236806145309,
      -0.062282157294931903, -0.014726935282789434,  0.19040477315114326,
       0.15308530883727114,   0.13190009684648971,  -0.015311696353001409,
      -0.16331721691820228,   0.017058617462672031, -0.072238208454608543,
       0.02431346190812915,  -0.18694121658948037,   0.024962968299935922,
      -0.072337549696726178, -0.075381143825692568, -0.17366408209074885,
       0.1136921898171863,   -0.12824447918380599,   0.066526873108805062,
      -0.14352987954502835,   0.10948971316611826,   0.078012910901736898,
  };

  const LammpsPrediction first = evaluate_loaded_model(model, st);
  // Interleave an L_max=4 evaluation to populate stack frames with non-zero L=2..4 values.
  (void)run_adapter(lmax4_model_path, lmax4_input);
  const LammpsPrediction second = evaluate_loaded_model(model, st);
  nepa_free_model(model);

  const double first_ref_energy_diff = std::abs(first.total_potential - kReferenceEnergy);
  const double second_ref_energy_diff = std::abs(second.total_potential - kReferenceEnergy);
  const double first_ref_force_diff = max_abs_diff(first.forces, kReferenceForces);
  const double second_ref_force_diff = max_abs_diff(second.forces, kReferenceForces);
  const double energy_diff = std::abs(first.total_potential - second.total_potential);
  const double atom_diff = max_abs_diff(first.potential, second.potential);
  const double force_diff = max_abs_diff(first.forces, second.forces);
  const double virial_diff = max_abs_diff6(first.total_virial6, second.total_virial6);
  if (!is_finite_prediction(first) || !is_finite_prediction(second) ||
      !abs_diff_within(first.total_potential, kReferenceEnergy, tolerance) ||
      !abs_diff_within(second.total_potential, kReferenceEnergy, tolerance) ||
      !(first_ref_force_diff <= tolerance) || !(second_ref_force_diff <= tolerance) ||
      !abs_diff_within(first.total_potential, second.total_potential, tolerance) ||
      !(atom_diff <= tolerance) || !(force_diff <= tolerance) ||
      !(virial_diff <= tolerance)) {
    std::cerr << "legacy l_max 1 2 0 regression failed:"
              << " first_ref_energy_diff=" << first_ref_energy_diff
              << " second_ref_energy_diff=" << second_ref_energy_diff
              << " first_ref_force_diff=" << first_ref_force_diff
              << " second_ref_force_diff=" << second_ref_force_diff
              << " energy_diff=" << energy_diff
              << " atom_diff=" << atom_diff
              << " force_diff=" << force_diff
              << " virial_diff=" << virial_diff << '\n';
    return false;
  }
  return true;
}

bool verify_nep5_radial_table_rebuild_retry(const double tolerance) {
  ScopedTempDir temp_dir("nep_adapters_cpu_nep5_table_retry");
  const std::filesystem::path model_path = temp_dir.path / "model.nep";
  {
    std::ofstream out(model_path);
    out << "nep5 5 H He Li Be B\n"
        << "cutoff 4 0.5 8 1\n"
        << "n_max 0 0\n"
        << "basis_size 0 0\n"
        << "l_max 0 0 0\n"
        << "ANN 3 0\n";
    // 5 types * ((dim=1 + 2) * 3 + 1) + 1 = 51 ANN params
    for (int i = 0; i < 51; ++i) {
      out << (0.05 * ((i % 7) - 3) + 0.11) << '\n';
    }
    // 25 type pairs * (1 radial + 1 angular) = 50 descriptor params
    for (int i = 0; i < 50; ++i) {
      out << (0.6 + 0.01 * (i % 5)) << '\n';
    }
    // q_scaler (dim = 1)
    out << "1.0\n";
  }

  NepaModel* model = nullptr;
  const NepaStatus load_status =
      nepa_load_model("cpu", model_path.string().c_str(), &model);
  if (load_status != NEPA_STATUS_OK || model == nullptr) {
    std::cerr << "failed to load temporary 5-element NEP5 model\n";
    return false;
  }

  auto make_pair_input = [](const std::vector<int>& atom_types,
                            const std::vector<double>& coords,
                            const std::vector<std::vector<int>>& neigh) {
    LammpsInputStorage st;
    st.nlocal = static_cast<int>(atom_types.size());
    st.ilist.resize(static_cast<std::size_t>(st.nlocal));
    st.numneigh.resize(static_cast<std::size_t>(st.nlocal));
    st.neighbors = neigh;
    st.firstneigh.resize(static_cast<std::size_t>(st.nlocal));
    st.types = atom_types;
    st.type_map = {-1, 0, 1, 2, 3, 4};
    st.positions = coords;
    st.position_rows.resize(static_cast<std::size_t>(st.nlocal));
    for (int i = 0; i < st.nlocal; ++i) {
      st.ilist[static_cast<std::size_t>(i)] = i;
      st.numneigh[static_cast<std::size_t>(i)] =
          static_cast<int>(st.neighbors[static_cast<std::size_t>(i)].size());
      st.firstneigh[static_cast<std::size_t>(i)] =
          st.neighbors[static_cast<std::size_t>(i)].data();
      st.position_rows[static_cast<std::size_t>(i)] =
          st.positions.data() + 3 * static_cast<std::size_t>(i);
    }
    return st;
  };

  // Call 1: only sees species pair (H, He) -> partial radial table built.
  LammpsInputStorage step1 = make_pair_input(
      {1, 2}, {0.0, 0.0, 0.0, 1.5, 0.0, 0.0}, {{1}, {0}});
  (void)evaluate_loaded_model(model, step1);

  // Call 2: atoms 0-1 use cached (H, He), atoms 2-3 introduce new pair (Li, Be)
  // triggering missing_table_pair rebuild & retry on the scalar NEP5 ANN path.
  LammpsInputStorage step2 = make_pair_input(
      {1, 2, 3, 4},
      {0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 10.0, 0.0, 0.0, 11.6, 0.0, 0.0},
      {{1}, {0}, {3}, {2}});
  const LammpsPrediction retry_pred = evaluate_loaded_model(model, step2);
  // Call 3: identical input with all pairs now cached in table.
  const LammpsPrediction cached_pred = evaluate_loaded_model(model, step2);
  nepa_free_model(model);

  const double retry_sum = std::accumulate(
      retry_pred.potential.begin(), retry_pred.potential.end(), 0.0);
  const double sum_diff = std::abs(retry_sum - retry_pred.total_potential);
  const double atom_diff = max_abs_diff(retry_pred.potential, cached_pred.potential);
  const double total_diff =
      std::abs(retry_pred.total_potential - cached_pred.total_potential);
  if (!is_finite_prediction(retry_pred) || !is_finite_prediction(cached_pred) ||
      !abs_diff_within(retry_sum, retry_pred.total_potential, tolerance) ||
      !(atom_diff <= tolerance) ||
      !abs_diff_within(retry_pred.total_potential, cached_pred.total_potential, tolerance)) {
    std::cerr << "NEP5 radial table rebuild retry regression failed:"
              << " sum_diff=" << sum_diff
              << " atom_diff=" << atom_diff
              << " total_diff=" << total_diff << '\n';
    return false;
  }
  return true;
}

bool verify_legacy_lmax1_q112_batch_gradient_consistency(const double tolerance) {
  ScopedTempDir temp_dir("nep_adapters_cpu_legacy_lmax1_q112");
  const std::filesystem::path model_path = temp_dir.path / "model.nep";
  {
    std::ofstream out(model_path);
    out << "nep4 1 C\n"
        << "cutoff 4 4 16 16\n"
        << "n_max 1 1\n"
        << "basis_size 1 1\n"
        << "l_max 1 0 0 1\n"
        << "ANN 3 0\n";
    // dim = (n_max_radial+1) + num_L*(n_max_angular+1) = 2 + 2*2 = 6;
    // num_para_ann = (6 + 2) * 3 * 1 + 1 = 25
    for (int i = 0; i < 25; ++i) {
      out << (0.17 * ((i % 7) - 3) + 0.09) << '\n';
    }
    // num_para_descriptor = 1 * (2*2 + 2*2) = 8
    for (int i = 0; i < 8; ++i) {
      out << (0.42 + 0.06 * i) << '\n';
    }
    // q_scaler (dim = 6)
    for (int i = 0; i < 6; ++i) {
      out << "1.0\n";
    }
  }

  NepaModel* model = nullptr;
  const NepaStatus load_status =
      nepa_load_model("cpu", model_path.string().c_str(), &model);
  if (load_status != NEPA_STATUS_OK || model == nullptr) {
    std::cerr << "failed to load temporary legacy l_max 1 0 0 1 NEP4 model\n";
    return false;
  }

  // 8-atom asymmetric cluster inside a 50x50x50 periodic box (no self-images within cutoff 4).
  const std::vector<double> base_positions = {
      25.0,  25.0,  25.0,
      26.35, 25.18, 25.11,
      25.12, 26.44, 24.83,
      24.79, 25.09, 26.52,
      26.21, 26.13, 25.31,
      23.84, 25.37, 24.71,
      25.41, 23.72, 25.48,
      24.53, 24.61, 23.62,
  };
  const int nlocal = static_cast<int>(base_positions.size() / 3);

  auto eval_batch = [&](const std::vector<double>& coords,
                        double& out_energy,
                        std::vector<double>& out_forces) -> bool {
    const int32_t atom_counts[1] = {nlocal};
    const int32_t atom_offsets[1] = {0};
    std::vector<int32_t> btypes(static_cast<std::size_t>(nlocal), 0);
    const double box[9] = {50.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 50.0};
    const int32_t pbc[3] = {1, 1, 1};
    NepaStructureBatch batch{};
    batch.num_structures = 1;
    batch.total_atoms = nlocal;
    batch.atom_counts = atom_counts;
    batch.atom_offsets = atom_offsets;
    batch.types = btypes.data();
    batch.positions_aos3 = coords.data();
    batch.boxes_row_major9 = box;
    batch.pbc_flags3 = pbc;

    std::vector<double> pe(static_cast<std::size_t>(nlocal), 0.0);
    out_forces.assign(static_cast<std::size_t>(nlocal) * 3, 0.0);
    double virial9[9] = {};
    NepaFindForceResult res{};
    res.energy_per_structure = &out_energy;
    res.potential_per_atom = pe.data();
    res.forces_aos3 = out_forces.data();
    res.virials_row_major9 = virial9;
    return nepa_find_force_batch(model, &batch, &res) == NEPA_STATUS_OK;
  };

  double batch_energy = 0.0;
  std::vector<double> batch_forces;
  if (!eval_batch(base_positions, batch_energy, batch_forces) ||
      !std::isfinite(batch_energy) || !is_finite_vector(batch_forces)) {
    nepa_free_model(model);
    std::cerr << "legacy l_max 1 0 0 1 batch evaluation failed or non-finite\n";
    return false;
  }

  // Compare batch forces against central finite differences of batch energy on atom 0.
  constexpr double kStep = 1.0e-6;
  constexpr double kFdTolerance = 1.0e-6;
  double max_fd_diff = 0.0;
  for (int axis = 0; axis < 3; ++axis) {
    std::vector<double> plus_pos = base_positions;
    std::vector<double> minus_pos = base_positions;
    plus_pos[static_cast<std::size_t>(axis)] += kStep;
    minus_pos[static_cast<std::size_t>(axis)] -= kStep;
    double e_plus = 0.0;
    double e_minus = 0.0;
    std::vector<double> dummy_f;
    if (!eval_batch(plus_pos, e_plus, dummy_f) || !eval_batch(minus_pos, e_minus, dummy_f) ||
        !std::isfinite(e_plus) || !std::isfinite(e_minus)) {
      nepa_free_model(model);
      std::cerr << "legacy l_max 1 0 0 1 finite-difference evaluation failed\n";
      return false;
    }
    const double fd_force = -(e_plus - e_minus) / (2.0 * kStep);
    max_fd_diff = std::max(max_fd_diff, std::abs(batch_forces[static_cast<std::size_t>(axis)] - fd_force));
  }

  // Cross-check batch output against LAMMPS-neighbor output on the exact same cluster.
  LammpsInputStorage lmp_input;
  lmp_input.nlocal = nlocal;
  lmp_input.ilist.resize(static_cast<std::size_t>(nlocal));
  lmp_input.numneigh.resize(static_cast<std::size_t>(nlocal));
  lmp_input.neighbors.resize(static_cast<std::size_t>(nlocal));
  lmp_input.firstneigh.resize(static_cast<std::size_t>(nlocal));
  lmp_input.types.assign(static_cast<std::size_t>(nlocal), 1);
  lmp_input.type_map = {-1, 0};
  lmp_input.positions = base_positions;
  lmp_input.position_rows.resize(static_cast<std::size_t>(nlocal));
  for (int i = 0; i < nlocal; ++i) {
    lmp_input.ilist[static_cast<std::size_t>(i)] = i;
    lmp_input.position_rows[static_cast<std::size_t>(i)] =
        lmp_input.positions.data() + 3 * static_cast<std::size_t>(i);
    for (int j = 0; j < nlocal; ++j) {
      if (i != j) {
        lmp_input.neighbors[static_cast<std::size_t>(i)].push_back(j);
      }
    }
    lmp_input.numneigh[static_cast<std::size_t>(i)] =
        static_cast<int>(lmp_input.neighbors[static_cast<std::size_t>(i)].size());
    lmp_input.firstneigh[static_cast<std::size_t>(i)] =
        lmp_input.neighbors[static_cast<std::size_t>(i)].data();
  }
  const LammpsPrediction lmp_pred = evaluate_loaded_model(model, lmp_input);
  nepa_free_model(model);

  const double batch_lmp_force_diff = max_abs_diff(batch_forces, lmp_pred.forces);
  if (!is_finite_prediction(lmp_pred) ||
      !(max_fd_diff <= kFdTolerance) ||
      !abs_diff_within(batch_energy, lmp_pred.total_potential, tolerance) ||
      !(batch_lmp_force_diff <= tolerance)) {
    std::cerr << "legacy l_max 1 0 0 1 batch/gradient regression failed:"
              << " max_fd_diff=" << max_fd_diff
              << " energy_diff=" << std::abs(batch_energy - lmp_pred.total_potential)
              << " batch_lmp_force_diff=" << batch_lmp_force_diff << '\n';
    return false;
  }
  return true;
}

bool verify_single_thread_chunked_parity(
    const std::string& model_path,
    const cpu_test::Frame& base_frame,
    const double tolerance) {
  // Build a 160-atom system with 159 neighbors per atom (25,440 neighbor entries),
  // exceeding the single-thread 8,192-edge chunk budget across multiple chunks.
  constexpr int kAtoms = 160;
  LammpsInputStorage input;
  input.nlocal = kAtoms;
  input.ilist.resize(static_cast<std::size_t>(kAtoms));
  input.numneigh.resize(static_cast<std::size_t>(kAtoms));
  input.neighbors.resize(static_cast<std::size_t>(kAtoms));
  input.firstneigh.resize(static_cast<std::size_t>(kAtoms));
  input.types.resize(static_cast<std::size_t>(kAtoms));
  input.positions.resize(static_cast<std::size_t>(kAtoms) * 3);
  input.position_rows.resize(static_cast<std::size_t>(kAtoms));

  int max_type = 0;
  for (int t : base_frame.types) {
    max_type = std::max(max_type, t);
  }
  input.type_map.assign(static_cast<std::size_t>(max_type + 2), -1);
  for (int t = 0; t <= max_type; ++t) {
    input.type_map[static_cast<std::size_t>(t + 1)] = t;
  }

  for (int i = 0; i < kAtoms; ++i) {
    const int src = i % static_cast<int>(base_frame.types.size());
    const int ix = i % 5;
    const int iy = (i / 5) % 4;
    const int iz = i / 20;
    input.ilist[static_cast<std::size_t>(i)] = i;
    input.types[static_cast<std::size_t>(i)] = base_frame.types[static_cast<std::size_t>(src)] + 1;
    input.positions[3 * static_cast<std::size_t>(i) + 0] = 3.2 * ix + 0.13 * ((i % 7) - 3);
    input.positions[3 * static_cast<std::size_t>(i) + 1] = 3.2 * iy + 0.11 * ((i % 5) - 2);
    input.positions[3 * static_cast<std::size_t>(i) + 2] = 3.2 * iz + 0.09 * ((i % 3) - 1);
    input.position_rows[static_cast<std::size_t>(i)] =
        input.positions.data() + 3 * static_cast<std::size_t>(i);
    input.neighbors[static_cast<std::size_t>(i)].reserve(kAtoms - 1);
    for (int j = 0; j < kAtoms; ++j) {
      if (j != i) {
        input.neighbors[static_cast<std::size_t>(i)].push_back(j);
      }
    }
    input.numneigh[static_cast<std::size_t>(i)] = kAtoms - 1;
    input.firstneigh[static_cast<std::size_t>(i)] =
        input.neighbors[static_cast<std::size_t>(i)].data();
  }

  NepaModel* model = nullptr;
  if (nepa_load_model("cpu", model_path.c_str(), &model) != NEPA_STATUS_OK ||
      model == nullptr) {
    return false;
  }

  // Reference via independent nepa_find_force_batch on a 100x100x100 box.
  const int32_t atom_counts[1] = {kAtoms};
  const int32_t atom_offsets[1] = {0};
  std::vector<int32_t> btypes(static_cast<std::size_t>(kAtoms));
  std::vector<double> bpos(static_cast<std::size_t>(kAtoms) * 3);
  for (int i = 0; i < kAtoms; ++i) {
    btypes[static_cast<std::size_t>(i)] = input.types[static_cast<std::size_t>(i)] - 1;
    bpos[3 * static_cast<std::size_t>(i) + 0] = input.positions[3 * static_cast<std::size_t>(i) + 0] + 40.0;
    bpos[3 * static_cast<std::size_t>(i) + 1] = input.positions[3 * static_cast<std::size_t>(i) + 1] + 40.0;
    bpos[3 * static_cast<std::size_t>(i) + 2] = input.positions[3 * static_cast<std::size_t>(i) + 2] + 40.0;
  }
  const double box[9] = {100.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0};
  const int32_t pbc[3] = {1, 1, 1};
  NepaStructureBatch batch{};
  batch.num_structures = 1;
  batch.total_atoms = kAtoms;
  batch.atom_counts = atom_counts;
  batch.atom_offsets = atom_offsets;
  batch.types = btypes.data();
  batch.positions_aos3 = bpos.data();
  batch.boxes_row_major9 = box;
  batch.pbc_flags3 = pbc;

  double batch_energy = 0.0;
  std::vector<double> batch_pe(static_cast<std::size_t>(kAtoms), 0.0);
  std::vector<double> batch_forces(static_cast<std::size_t>(kAtoms) * 3, 0.0);
  double batch_virial9[9] = {};
  NepaFindForceResult bres{};
  bres.energy_per_structure = &batch_energy;
  bres.potential_per_atom = batch_pe.data();
  bres.forces_aos3 = batch_forces.data();
  bres.virials_row_major9 = batch_virial9;
  const bool batch_ok = nepa_find_force_batch(model, &batch, &bres) == NEPA_STATUS_OK;

#if defined(_OPENMP)
  const int saved_threads = omp_get_max_threads();
  omp_set_num_threads(1);
#endif
  const LammpsPrediction st_pred = evaluate_loaded_model(model, input);
#if defined(_OPENMP)
  omp_set_num_threads(saved_threads);
#endif
  nepa_free_model(model);

  double batch_virial6[6] = {};
  for (int c = 0; c < 6; ++c) {
    batch_virial6[c] = nep_adapters::lammps_voigt6_from_nep_compute_raw9(batch_virial9, c);
  }
  const double force_diff = max_abs_diff(st_pred.forces, batch_forces);
  const double pe_diff = max_abs_diff(st_pred.potential, batch_pe);
  const double virial_diff = max_abs_diff6(st_pred.total_virial6, batch_virial6);
  if (!batch_ok || !is_finite_prediction(st_pred) ||
      !abs_diff_within(st_pred.total_potential, batch_energy, tolerance) ||
      !(pe_diff <= tolerance) || !(force_diff <= tolerance) || !(virial_diff <= tolerance)) {
    std::cerr << "single-thread chunked LAMMPS parity failed:"
              << " energy_diff=" << std::abs(st_pred.total_potential - batch_energy)
              << " pe_diff=" << pe_diff
              << " force_diff=" << force_diff
              << " virial_diff=" << virial_diff << '\n';
    return false;
  }
  return true;
}

}  // namespace

int main() {
  const std::string model_path = NEP_ADAPTERS_PARITY_MODEL_PATH;
  const std::string xyz_path = NEP_ADAPTERS_PARITY_XYZ_PATH;
  constexpr double tolerance = 1.0e-10;

  if (!nep_adapters::register_cpu_engine()) {
    return EXIT_FAILURE;
  }

  const auto type_map = cpu_test::read_type_map(model_path);
  const cpu_test::Frame frame =
      cpu_test::read_first_frame(xyz_path, type_map);
  LammpsInputStorage input = make_lammps_input(frame);

  const LammpsPrediction adapter = run_adapter(model_path, input);

  double reference_virial6[6] = {};
  reference_lammps_virial6(frame, reference_virial6);
  const double baseline_energy_diff =
      std::abs(adapter.total_potential - frame.reference_energy);
  const double baseline_force_diff =
      max_abs_diff(adapter.forces, frame.reference_forces_aos3);
  const double baseline_virial_diff =
      max_abs_diff6(adapter.total_virial6, reference_virial6);

  if (!frame.has_reference_forces || !frame.has_reference_virial ||
      !is_finite_prediction(adapter) ||
      !abs_diff_within(adapter.total_potential, frame.reference_energy, tolerance) ||
      !(baseline_force_diff <= tolerance) ||
      !(baseline_virial_diff <= tolerance)) {
    std::cerr << "cpu LAMMPS-neighbor baseline failed: energy_diff="
              << baseline_energy_diff
              << " baseline_force_diff=" << baseline_force_diff
              << " baseline_virial_diff=" << baseline_virial_diff
              << " tolerance=" << tolerance << '\n';
    return EXIT_FAILURE;
  }

  if (!verify_nested_omp_team_reduction(model_path, input, adapter, tolerance) ||
      !verify_nep5_radial_table_rebuild_retry(tolerance) ||
      !verify_legacy_lmax1_q222_order_independence(model_path, input, tolerance) ||
      !verify_legacy_lmax1_q112_batch_gradient_consistency(tolerance) ||
      !verify_single_thread_chunked_parity(model_path, frame, tolerance)) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
