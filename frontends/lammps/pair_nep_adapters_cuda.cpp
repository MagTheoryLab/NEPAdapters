#include "pair_nep_adapters_cuda.h"

#include "nep_adapters/api.h"
#include "nep_adapters/engines/cuda.hpp"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "lammps.h"
#include "neigh_request.h"
#include "neighbor.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>

#ifdef LMP_KOKKOS
#include "kokkos_view_strides.hpp"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "kokkos.h"
#include "memory_kokkos.h"
#include "neigh_list_kokkos.h"
#endif

using namespace LAMMPS_NS;

namespace {

#ifdef LMP_KOKKOS
template <class RawView, class VatomView, class CvatomView>
struct PackLammpsPerAtomVirial {
  RawView raw9;
  VatomView vatom;
  CvatomView cvatom;
  int write_vatom;
  int write_cvatom;

  KOKKOS_INLINE_FUNCTION
  void operator()(const int atom_index) const {
    const std::size_t offset = 9 * static_cast<std::size_t>(atom_index);
    if (write_vatom) {
      vatom(atom_index, 0) = raw9(offset + 0);
      vatom(atom_index, 1) = raw9(offset + 1);
      vatom(atom_index, 2) = raw9(offset + 2);
      vatom(atom_index, 3) = 0.5 * (raw9(offset + 3) + raw9(offset + 6));
      vatom(atom_index, 4) = 0.5 * (raw9(offset + 4) + raw9(offset + 7));
      vatom(atom_index, 5) = 0.5 * (raw9(offset + 5) + raw9(offset + 8));
    }
    if (write_cvatom) {
      for (int component = 0; component < 9; ++component) {
        cvatom(atom_index, component) = raw9(offset + component);
      }
    }
  }
};

template <class TagView, class MapView, class ForceView, class RawView>
struct FoldSingleRankGhostsArray {
  TagView tag;
  MapView map_array;
  ForceView f;
  ForceView fm;
  RawView raw9;
  int nlocal;
  int fold_mforce;
  int fold_virial;

  KOKKOS_INLINE_FUNCTION
  void operator()(const int ghost) const {
    const int owned = map_array(tag(ghost));
    if (owned < 0 || owned >= nlocal) {
      return;
    }
    Kokkos::atomic_add(&f(owned, 0), f(ghost, 0));
    Kokkos::atomic_add(&f(owned, 1), f(ghost, 1));
    Kokkos::atomic_add(&f(owned, 2), f(ghost, 2));
    if (fold_mforce) {
      Kokkos::atomic_add(&fm(owned, 0), fm(ghost, 0));
      Kokkos::atomic_add(&fm(owned, 1), fm(ghost, 1));
      Kokkos::atomic_add(&fm(owned, 2), fm(ghost, 2));
    }
    if (fold_virial) {
      const std::size_t ghost_off = 9 * static_cast<std::size_t>(ghost);
      const std::size_t owned_off = 9 * static_cast<std::size_t>(owned);
      for (int component = 0; component < 9; ++component) {
        Kokkos::atomic_add(&raw9(owned_off + component), raw9(ghost_off + component));
      }
    }
  }
};

template <class TagView, class HashMapType, class ForceView, class RawView>
struct FoldSingleRankGhostsHash {
  TagView tag;
  HashMapType k_map_hash;
  ForceView f;
  ForceView fm;
  RawView raw9;
  int nlocal;
  int fold_mforce;
  int fold_virial;

  KOKKOS_INLINE_FUNCTION
  void operator()(const int ghost) const {
    const int owned =
        AtomKokkos::map_find_hash_kokkos<LMPDeviceType>(tag(ghost), k_map_hash);
    if (owned < 0 || owned >= nlocal) {
      return;
    }
    Kokkos::atomic_add(&f(owned, 0), f(ghost, 0));
    Kokkos::atomic_add(&f(owned, 1), f(ghost, 1));
    Kokkos::atomic_add(&f(owned, 2), f(ghost, 2));
    if (fold_mforce) {
      Kokkos::atomic_add(&fm(owned, 0), fm(ghost, 0));
      Kokkos::atomic_add(&fm(owned, 1), fm(ghost, 1));
      Kokkos::atomic_add(&fm(owned, 2), fm(ghost, 2));
    }
    if (fold_virial) {
      const std::size_t ghost_off = 9 * static_cast<std::size_t>(ghost);
      const std::size_t owned_off = 9 * static_cast<std::size_t>(owned);
      for (int component = 0; component < 9; ++component) {
        Kokkos::atomic_add(&raw9(owned_off + component), raw9(ghost_off + component));
      }
    }
  }
};

struct ReplayHeader {
  char magic[8];
  std::int32_t version;
  std::int32_t nlocal;
  std::int32_t nall;
  std::int32_t inum;
  std::int32_t max_neighbors;
  std::int32_t neighbor_rows;
  std::int32_t numneigh_length;
  std::int32_t neighbor_atom_stride;
  std::int32_t neighbor_slot_stride;
  std::int32_t type_map_length;
  std::int32_t position_atom_stride;
  std::int32_t position_component_stride;
  std::int32_t force_atom_stride;
  std::int32_t force_component_stride;
  std::int64_t ilist_count;
  std::int64_t numneigh_count;
  std::int64_t neighbor_count;
  std::int64_t type_count;
  std::int64_t type_map_count;
  std::int64_t position_count;
  std::int64_t force_count;
};

int env_int(const char* name, int fallback) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') {
    return fallback;
  }
  char* end = nullptr;
  const long value = std::strtol(raw, &end, 10);
  return end == raw ? fallback : static_cast<int>(value);
}

class HostPairProfiler {
 public:
  HostPairProfiler(int rank, int nlocal) : nlocal_(nlocal) {
    const char* raw = std::getenv("NEP_ADAPTERS_PROFILE_PAIR");
    if (raw == nullptr || raw[0] == '\0' ||
        rank != env_int("NEP_ADAPTERS_PROFILE_PAIR_RANK", 0)) {
      return;
    }
    static int samples = 0;
    const int max_samples = env_int("NEP_ADAPTERS_PROFILE_PAIR", 5);
    if (max_samples > 0 && samples >= max_samples) {
      return;
    }
    sample_ = ++samples;
    enabled_ = true;
    mark_ = Clock::now();
  }

  void split(double& target_ms) {
    if (!enabled_) {
      return;
    }
    const auto now = Clock::now();
    target_ms = std::chrono::duration<double, std::milli>(now - mark_).count();
    mark_ = now;
  }

  void print(
      double engine_ms,
      double pack_ms,
      double mark_ms,
      double reverse_ms,
      double tally_ms) const {
    if (!enabled_) {
      return;
    }
    std::fprintf(
        stderr,
        "NEPA_PAIR_HOST_PROFILE sample=%d nlocal=%d engine_ms=%.3f "
        "pack_ms=%.3f mark_ms=%.3f reverse_ms=%.3f tally_ms=%.3f "
        "total_ms=%.3f\n",
        sample_,
        nlocal_,
        engine_ms,
        pack_ms,
        mark_ms,
        reverse_ms,
        tally_ms,
        engine_ms + pack_ms + mark_ms + reverse_ms + tally_ms);
  }

 private:
  using Clock = std::chrono::steady_clock;
  bool enabled_ = false;
  int sample_ = 0;
  int nlocal_ = 0;
  Clock::time_point mark_;
};

template <typename T>
void write_binary(std::ofstream& out, const T* data, std::size_t count) {
  if (count == 0) {
    return;
  }
  out.write(
      reinterpret_cast<const char*>(data),
      static_cast<std::streamsize>(count * sizeof(T)));
}

template <class View>
std::array<int, 2> checked_strides2(
    const View& view,
    Error* error,
    const std::string& label) {
  const auto raw = nep_adapters::lammps_detail::kokkos_view_strides(view);
  const std::size_t max_int =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (raw[0] > max_int || raw[1] > max_int) {
    error->all(
        FLERR,
        (label + ": Kokkos view stride exceeds int range").c_str());
  }
  return {static_cast<int>(raw[0]), static_cast<int>(raw[1])};
}

template <
    class IlistView,
    class NumneighView,
    class NeighborView,
    class TypeView,
    class TypeMapView,
    class PositionView,
    class ForceView>
void dump_kokkos_replay_once(
    Error* error,
    Comm* comm,
    const std::string& label,
    int nlocal,
    int nall,
    int inum,
    int max_neighbors,
    int neighbor_rows,
    int numneigh_length,
    const std::array<int, 2>& neighbor_stride,
    const std::array<int, 2>& position_stride,
    const std::array<int, 2>& force_stride,
    const IlistView& ilist,
    const NumneighView& numneigh,
    const NeighborView& neighbors,
    const TypeView& types,
    const TypeMapView& type_map,
    int type_map_length,
    const PositionView& positions,
    const ForceView& forces) {
  const char* path = std::getenv("NEP_ADAPTERS_DUMP_DEVICE_REPLAY");
  if (path == nullptr || path[0] == '\0') {
    return;
  }
  static bool dumped = false;
  if (dumped || comm->me != 0) {
    return;
  }
  dumped = true;
  Kokkos::fence();

  const auto h_ilist = Kokkos::create_mirror_view_and_copy(LMPHostType(), ilist);
  const auto h_numneigh =
      Kokkos::create_mirror_view_and_copy(LMPHostType(), numneigh);
  const auto h_neighbors =
      Kokkos::create_mirror_view_and_copy(LMPHostType(), neighbors);
  const auto h_types = Kokkos::create_mirror_view_and_copy(LMPHostType(), types);
  const auto h_type_map =
      Kokkos::create_mirror_view_and_copy(LMPHostType(), type_map);
  const auto h_positions =
      Kokkos::create_mirror_view_and_copy(LMPHostType(), positions);

  ReplayHeader header{};
  std::memcpy(header.magic, "NEPAKKR1", sizeof(header.magic));
  header.version = 1;
  header.nlocal = nlocal;
  header.nall = nall;
  header.inum = inum;
  header.max_neighbors = max_neighbors;
  header.neighbor_rows = neighbor_rows;
  header.numneigh_length = numneigh_length;
  header.neighbor_atom_stride = neighbor_stride[0];
  header.neighbor_slot_stride = neighbor_stride[1];
  header.type_map_length = type_map_length;
  header.position_atom_stride = position_stride[0];
  header.position_component_stride = position_stride[1];
  header.force_atom_stride = force_stride[0];
  header.force_component_stride = force_stride[1];
  header.ilist_count = static_cast<std::int64_t>(h_ilist.span());
  header.numneigh_count = static_cast<std::int64_t>(h_numneigh.span());
  header.neighbor_count = static_cast<std::int64_t>(h_neighbors.span());
  header.type_count = static_cast<std::int64_t>(h_types.span());
  header.type_map_count = static_cast<std::int64_t>(h_type_map.span());
  header.position_count = static_cast<std::int64_t>(h_positions.span());
  header.force_count = static_cast<std::int64_t>(forces.span());

  std::ofstream out(path, std::ios::binary);
  if (!out) {
    error->all(
        FLERR,
        (label + ": cannot open NEP_ADAPTERS_DUMP_DEVICE_REPLAY path").c_str());
  }
  write_binary(out, &header, 1);
  write_binary(out, h_ilist.data(), h_ilist.span());
  write_binary(out, h_numneigh.data(), h_numneigh.span());
  write_binary(out, h_neighbors.data(), h_neighbors.span());
  write_binary(out, h_types.data(), h_types.span());
  write_binary(out, h_type_map.data(), h_type_map.span());
  write_binary(out, h_positions.data(), h_positions.span());
  if (!out) {
    error->all(FLERR, (label + ": failed to write replay dump").c_str());
  }
}
#endif

}  // namespace

PairNEPAdaptersCUDA::PairNEPAdaptersCUDA(LAMMPS* lmp)
    : PairNEPAdaptersCommon(
          lmp,
          "nep/gpu",
          "cuda",
          "NEPAdapters GPU",
          &nep_adapters::register_cuda_engine) {
#ifdef LMP_KOKKOS
  kokkosable = 1;
  execution_space = ExecutionSpaceFromDevice<LMPDeviceType>::space;
  datamask_read = X_MASK | TYPE_MASK;
  datamask_modify = F_MASK;
  comm_reverse_off = 3;
  reverse_comm_device = 1;
#endif
}

PairNEPAdaptersCUDA::~PairNEPAdaptersCUDA() {
#ifdef LMP_KOKKOS
  if (copymode || memoryKK == nullptr) {
    return;
  }
  memoryKK->destroy_kokkos(k_eatom_, eatom);
  memoryKK->destroy_kokkos(k_vatom_, vatom);
  memoryKK->destroy_kokkos(k_cvatom_, cvatom);
#endif
}

void PairNEPAdaptersCUDA::coeff(int narg, char** arg) {
  PairNEPAdaptersCommon::coeff(narg, arg);
  NepaModelInfo info{};
  const NepaStatus status = nepa_model_info(model_, &info);
  if (status != NEPA_STATUS_OK) {
    error->all(FLERR, nepa_status_message(status));
  }
  charge_model_ = (info.capabilities & NEPA_CAPABILITY_CHARGE) != 0;
#ifdef LMP_KOKKOS
  datamask_read = X_MASK | TYPE_MASK | (spin_model_ ? SP_MASK : EMPTY_MASK);
  datamask_modify = F_MASK | (spin_model_ ? FM_MASK : EMPTY_MASK);
  comm_reverse_off = spin_model_ ? 6 : 3;
  d_type_map_ = Kokkos::View<int*, LMPDeviceType>();
  d_type_map_length_ = 0;
  ++neighbor_generation_;
  if (neighbor_generation_ == 0) {
    neighbor_generation_ = 1;
  }
  last_neighbor_ncalls_ = -1;
  last_neighbor_lastcall_ = -1;
#endif
}

void PairNEPAdaptersCUDA::init_style() {
  PairNEPAdaptersCommon::init_style();
#ifdef LMP_KOKKOS
  ++neighbor_generation_;
  if (neighbor_generation_ == 0) {
    neighbor_generation_ = 1;
  }
  last_neighbor_ncalls_ = -1;
  last_neighbor_lastcall_ = -1;
  if (lmp->kokkos != nullptr) {
    if (execution_space != Device) {
      return;
    }
    auto* request = neighbor->find_request(this);
    request->set_kokkos_device(1);
    request->enable_full();
  }
#endif
}

void PairNEPAdaptersCUDA::compute(int eflag_in, int vflag_in) {
#ifndef LMP_KOKKOS
  (void)eflag_in;
  (void)vflag_in;
  error->all(
      FLERR,
      "NEPAdapters GPU pair requires a CUDA-enabled LAMMPS Kokkos build");
#else
  if (lmp->kokkos == nullptr || lmp->atomKK == nullptr) {
    error->all(
        FLERR,
        "NEPAdapters GPU pair requires Kokkos device atom storage");
  }
  if (model_ == nullptr) {
    const std::string message =
        label_ + ": model not initialized; check pair_coeff";
    error->all(FLERR, message.c_str());
  }

  static_assert(
      std::is_same<X_FLOAT, double>::value,
      "NEPAdapters CUDA Kokkos path requires double precision positions");
  static_assert(
      std::is_same<F_FLOAT, double>::value,
      "NEPAdapters CUDA Kokkos path requires double precision forces");
  static_assert(
      std::is_same<E_FLOAT, double>::value,
      "NEPAdapters CUDA Kokkos path requires double precision energy");

  if (execution_space != Device) {
    const std::string message =
        label_ + ": Kokkos CUDA pair requires a GPU execution space";
    error->all(FLERR, message.c_str());
  }
  if (charge_model_) {
    const std::string message =
        label_ + ": qNEP is currently supported by the CUDA batch API only; "
        "the LAMMPS Kokkos path needs a separate ghost/charge data flow";
    error->all(FLERR, message.c_str());
  }
  if (spin_model_ && !atom->sp_flag) {
    const std::string message =
        label_ + ": spin model requires LAMMPS atom_style spin";
    error->all(FLERR, message.c_str());
  }

  ev_init(eflag_in, vflag_in, 0);
  const bool want_global_tally = eflag_global || vflag_global;

  const auto neighbor_ncalls = static_cast<std::int64_t>(neighbor->ncalls);
  const auto neighbor_lastcall = static_cast<std::int64_t>(neighbor->lastcall);
  if (neighbor->ago == 0 || neighbor_ncalls != last_neighbor_ncalls_ ||
      neighbor_lastcall != last_neighbor_lastcall_) {
    ++neighbor_generation_;
    if (neighbor_generation_ == 0) {
      neighbor_generation_ = 1;
    }
    last_neighbor_ncalls_ = neighbor_ncalls;
    last_neighbor_lastcall_ = neighbor_lastcall;
  }

  const int nlocal = atom->nlocal;
  const int nall = atom->nlocal + atom->nghost;
  if (nlocal <= 0) {
    // Empty ranks still relay ghost contributions and zero-length messages.
    // Skipping this exchange leaves messages for later LAMMPS communication.
    ensure_kokkos_tally_buffers();
    auto* atom_kk = lmp->atomKK;
    atom_kk->sync(execution_space, datamask_modify);
    auto f = atom_kk->k_f.template view<LMPDeviceType>();
    auto fm = atom_kk->k_fm.template view<LMPDeviceType>();
    const bool clear_mforce = spin_model_;
    Kokkos::parallel_for(
        "nepa:clear_empty_rank_forces",
        Kokkos::RangePolicy<LMPDeviceType>(0, nall),
        KOKKOS_LAMBDA(const int i) {
          for (int component = 0; component < 3; ++component) {
            f(i, component) = 0.0;
            if (clear_mforce) fm(i, component) = 0.0;
          }
        });
    if (eflag_atom && nall > 0) {
      const int clear_end =
          std::min(nall, static_cast<int>(d_eatom_.extent(0)));
      if (clear_end > 0) {
        Kokkos::deep_copy(
            LMPDeviceType(),
            Kokkos::subview(d_eatom_, Kokkos::pair<int, int>(0, clear_end)),
            0.0);
      }
    }
    if (vflag_atom || cvflag_atom) Kokkos::deep_copy(d_lammps_raw9_, 0.0);
    atom_kk->modified(execution_space, datamask_modify);
    reverse_kokkos_contributions();
    pack_kokkos_per_atom_tallies();
    return;
  }
  if (list == nullptr) {
    const std::string message = label_ + ": missing LAMMPS neighbor list";
    error->all(FLERR, message.c_str());
  }
  if (list->inum != nlocal) {
    const std::string message =
        label_ + ": Kokkos full neighbor list must cover exactly nlocal atoms";
    error->all(FLERR, message.c_str());
  }
  auto* atom_kk = lmp->atomKK;
  ensure_kokkos_buffers();
  ensure_kokkos_type_map();
  ensure_kokkos_tally_buffers();
  if (eflag_atom && nall > nlocal) {
    const int clear_end =
        std::min(nall, static_cast<int>(d_eatom_.extent(0)));
    if (clear_end > nlocal) {
      Kokkos::deep_copy(
          LMPDeviceType(),
          Kokkos::subview(
              d_eatom_, Kokkos::pair<int, int>(nlocal, clear_end)),
          0.0);
    }
  }

  atom_kk->sync(execution_space, datamask_read);
  auto x = atom_kk->k_x.template view<LMPDeviceType>();
  auto f = atom_kk->k_f.template view<LMPDeviceType>();
  auto type = atom_kk->k_type.template view<LMPDeviceType>();
  auto sp = atom_kk->k_sp.template view<LMPDeviceType>();
  auto fm = atom_kk->k_fm.template view<LMPDeviceType>();

  auto* k_list = static_cast<NeighListKokkos<LMPDeviceType>*>(list);
  auto neighbors = k_list->d_neighbors;
  auto ilist = k_list->d_ilist;
  auto numneigh = k_list->d_numneigh;

  const std::array<int, 2> f_stride =
      checked_strides2(f, error, label_);
  const std::array<int, 2> position_stride =
      checked_strides2(x, error, label_);
  const std::array<int, 2> spin_stride =
      spin_model_ ? checked_strides2(sp, error, label_) : std::array<int, 2>{0, 0};
  const std::array<int, 2> mforce_stride =
      spin_model_ ? checked_strides2(fm, error, label_) : std::array<int, 2>{0, 0};
  const std::array<int, 2> neighbor_stride =
      checked_strides2(neighbors, error, label_);
  if (neighbors.extent(1) >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    const std::string message =
        label_ + ": Kokkos neighbor capacity exceeds int range";
    error->all(FLERR, message.c_str());
  }
  if (neighbors.extent(0) >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      numneigh.extent(0) >
          static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    const std::string message =
        label_ + ": Kokkos neighbor row count exceeds int range";
    error->all(FLERR, message.c_str());
  }

  const int neighbor_capacity = static_cast<int>(neighbors.extent(1));
  NepaLammpsDeviceNeighborInput input{};
  input.nlocal = nlocal;
  input.nall = nall;
  input.inum = list->inum;
  input.max_neighbors = neighbor_capacity;
  input.neighbor_rows = static_cast<int>(neighbors.extent(0));
  input.numneigh_length = static_cast<int>(numneigh.extent(0));
  input.ilist = ilist.data();
  input.numneigh = numneigh.data();
  input.neighbors = neighbors.data();
  input.neighbor_owner = nullptr;
  input.neighbor_atom_stride = neighbor_stride[0];
  input.neighbor_slot_stride = neighbor_stride[1];
  input.types = type.data();
  input.type_map = d_type_map_.data();
  input.type_map_length = d_type_map_length_;
  input.positions = x.data();
  input.position_atom_stride = position_stride[0];
  input.position_component_stride = position_stride[1];
  input.spins = spin_model_ ? sp.data() : nullptr;
  input.spin_atom_stride = spin_stride[0];
  input.spin_component_stride = spin_stride[1];

  NepaLammpsDeviceNeighborOptions options{};
  options.struct_size = sizeof(NepaLammpsDeviceNeighborOptions);
#ifdef KOKKOS_ENABLE_CUDA
  if constexpr (std::is_same<LMPDeviceType, Kokkos::Cuda>::value) {
    options.stream = static_cast<void*>(LMPDeviceType().cuda_stream());
  }
#endif
  options.neighbor_build_id = neighbor_generation_;

  NepaLammpsDeviceNeighborResult result{};
  result.total_potential = want_global_tally ? d_totals7_.data() : nullptr;
  result.total_virial6 = want_global_tally ? d_totals7_.data() + 1 : nullptr;
  result.potential_per_atom = eflag_atom ? d_eatom_.data() : nullptr;
  result.forces = f.data();
  result.force_atom_stride = f_stride[0];
  result.force_component_stride = f_stride[1];
  result.mforces = spin_model_ ? fm.data() : nullptr;
  result.mforce_atom_stride = mforce_stride[0];
  result.mforce_component_stride = mforce_stride[1];
  if (vflag_atom || cvflag_atom) {
    result.virials_per_atom9 = d_lammps_raw9_.data();
    result.virial_atom_stride = 9;
    result.virial_component_stride = 1;
  }

  dump_kokkos_replay_once(
      error,
      comm,
      label_,
      nlocal,
      nall,
      list->inum,
      neighbor_capacity,
      input.neighbor_rows,
      input.numneigh_length,
      neighbor_stride,
      position_stride,
      f_stride,
      ilist,
      numneigh,
      neighbors,
      type,
      d_type_map_,
      d_type_map_length_,
      x,
      f);

  HostPairProfiler profiler(comm->me, nlocal);
  double engine_ms = 0.0;
  double pack_ms = 0.0;
  double mark_ms = 0.0;
  double reverse_ms = 0.0;
  double tally_ms = 0.0;
  const NepaStatus status =
      nepa_find_force_lammps_device_neighbors_ex(
          model_, &input, &options, &result);
  profiler.split(engine_ms);
  if (status != NEPA_STATUS_OK) {
    std::string message = nepa_status_message(status);
    const char* detail = nepa_last_error_message();
    if (detail != nullptr && detail[0] != '\0') {
      message += ": ";
      message += detail;
    }
    message += " nlocal=" + std::to_string(nlocal);
    message += " nall=" + std::to_string(nall);
    message += " tag_enable=" + std::to_string(atom->tag_enable ? 1 : 0);
    error->all(FLERR, message.c_str());
  }

  atom_kk->modified(execution_space, datamask_modify);
  profiler.split(mark_ms);
  reverse_kokkos_contributions();
  profiler.split(reverse_ms);

  pack_kokkos_per_atom_tallies();
  profiler.split(pack_ms);

  if (want_global_tally) {
    Kokkos::deep_copy(LMPDeviceType(), h_totals7_, d_totals7_);
    LMPDeviceType().fence();
    if (eflag_global) {
      eng_vdwl += h_totals7_(0);
    }
    if (vflag_global) {
      for (int component = 0; component < 6; ++component) {
        virial[component] += h_totals7_(1 + component);
      }
    }
  }
  profiler.split(tally_ms);
  profiler.print(engine_ms, pack_ms, mark_ms, reverse_ms, tally_ms);
#endif
}

#ifdef LMP_KOKKOS
void PairNEPAdaptersCUDA::reverse_kokkos_contributions() {
  // When Newton is on, LAMMPS itself performs comm->reverse_comm() after
  // pair->compute() (including spin fm via AtomVecSpinKokkos), so doing a
  // second reverse_comm here would double-count ghost contributions.
  if (force->newton) {
    reverse_per_atom_virial_ = false;
    return;
  }
  // Every rank must participate, including ranks with no owned or ghost atoms.
  // Newton-off per-atom virial travels with the force/mforce contribution.
  reverse_per_atom_virial_ = vflag_atom || cvflag_atom;
  auto* atom_kk = lmp->atomKK;
  const bool reverse_force_comm_on_device =
      lmp->kokkos != nullptr && lmp->kokkos->reverse_comm_classic == 0 &&
      lmp->kokkos->reverse_comm_on_host == 0 &&
      lmp->kokkos->reverse_pair_comm_classic == 0;
  if (comm->nprocs == 1 && !force->newton && reverse_force_comm_on_device) {
    const int nlocal = atom->nlocal;
    const int nghost = atom->nghost;
    if (nghost <= 0) {
      atom_kk->modified(execution_space, datamask_modify);
      reverse_per_atom_virial_ = false;
      return;
    }
    if (atom->tag_enable &&
        (atom->map_style == Atom::MAP_ARRAY ||
         atom->map_style == Atom::MAP_HASH)) {
      atom_kk->sync(execution_space, TAG_MASK);
      auto d_tag = atom_kk->k_tag.template view<LMPDeviceType>();
      auto f = atom_kk->k_f.template view<LMPDeviceType>();
      auto fm = atom_kk->k_fm.template view<LMPDeviceType>();
      const auto raw9 = d_lammps_raw9_;
      const int fold_mforce = spin_model_ ? 1 : 0;
      const int fold_virial = reverse_per_atom_virial_ ? 1 : 0;
      const int nall = nlocal + nghost;
      if (atom->map_style == Atom::MAP_ARRAY) {
        atom_kk->k_map_array.template sync<LMPDeviceType>();
        auto d_map_array = atom_kk->k_map_array.template view<LMPDeviceType>();
        Kokkos::parallel_for(
            "nepa:fold_single_rank_ghosts_array",
            Kokkos::RangePolicy<LMPDeviceType>(nlocal, nall),
            FoldSingleRankGhostsArray<
                decltype(d_tag),
                decltype(d_map_array),
                decltype(f),
                decltype(raw9)>{
                d_tag,
                d_map_array,
                f,
                fm,
                raw9,
                nlocal,
                fold_mforce,
                fold_virial});
      } else {
        atom_kk->k_map_hash.template sync<LMPDeviceType>();
        auto k_map_hash = atom_kk->k_map_hash;
        Kokkos::parallel_for(
            "nepa:fold_single_rank_ghosts_hash",
            Kokkos::RangePolicy<LMPDeviceType>(nlocal, nall),
            FoldSingleRankGhostsHash<
                decltype(d_tag),
                decltype(k_map_hash),
                decltype(f),
                decltype(raw9)>{
                d_tag,
                k_map_hash,
                f,
                fm,
                raw9,
                nlocal,
                fold_mforce,
                fold_virial});
      }
      atom_kk->modified(execution_space, datamask_modify);
      reverse_per_atom_virial_ = false;
      return;
    }
  }
  if (reverse_force_comm_on_device) {
    const int reverse_width =
        comm_reverse_off + (reverse_per_atom_virial_ ? 9 : 0);
    comm->reverse_comm(this, reverse_width);
  } else {
    if (reverse_per_atom_virial_) {
      error->all(
          FLERR,
          (label_ +
           ": per-atom virial with Kokkos newton off requires comm device")
              .c_str());
    }
    comm->reverse_comm();
    atom_kk->sync(execution_space, datamask_modify);
    Kokkos::fence();
  }
  atom_kk->modified(execution_space, datamask_modify);
  reverse_per_atom_virial_ = false;
}

int PairNEPAdaptersCUDA::pack_reverse_comm_kokkos(
    int n,
    int first,
    DAT::tdual_xfloat_1d& buf) {
  auto f = lmp->atomKK->k_f.template view<LMPDeviceType>();
  auto fm = lmp->atomKK->k_fm.template view<LMPDeviceType>();
  const auto raw9 = d_lammps_raw9_;
  auto out = buf.template view<LMPDeviceType>();
  const int communicate_mforce = spin_model_ ? 1 : 0;
  const int force_width = communicate_mforce ? 6 : 3;
  const int communicate_virial = reverse_per_atom_virial_ ? 1 : 0;
  const int width = force_width + (communicate_virial ? 9 : 0);
  Kokkos::parallel_for(
      Kokkos::RangePolicy<LMPDeviceType>(0, n),
      KOKKOS_LAMBDA(const int i) {
        const int atom = first + i;
        const int offset = width * i;
        out(offset) = f(atom, 0);
        out(offset + 1) = f(atom, 1);
        out(offset + 2) = f(atom, 2);
        if (communicate_mforce) {
          out(offset + 3) = fm(atom, 0);
          out(offset + 4) = fm(atom, 1);
          out(offset + 5) = fm(atom, 2);
        }
        if (communicate_virial) {
          const int virial_offset = 9 * atom;
          for (int component = 0; component < 9; ++component) {
            out(offset + force_width + component) =
                raw9(virial_offset + component);
          }
        }
      });
  return width * n;
}

void PairNEPAdaptersCUDA::unpack_reverse_comm_kokkos(
    int n,
    DAT::tdual_int_1d list,
    DAT::tdual_xfloat_1d& buf) {
  auto f = lmp->atomKK->k_f.template view<LMPDeviceType>();
  auto fm = lmp->atomKK->k_fm.template view<LMPDeviceType>();
  const auto raw9 = d_lammps_raw9_;
  auto in = buf.template view<LMPDeviceType>();
  auto sendlist = list.template view<LMPDeviceType>();
  const int communicate_mforce = spin_model_ ? 1 : 0;
  const int force_width = communicate_mforce ? 6 : 3;
  const int communicate_virial = reverse_per_atom_virial_ ? 1 : 0;
  const int width = force_width + (communicate_virial ? 9 : 0);
  Kokkos::parallel_for(
      Kokkos::RangePolicy<LMPDeviceType>(0, n),
      KOKKOS_LAMBDA(const int i) {
        const int atom = sendlist(i);
        const int offset = width * i;
        Kokkos::atomic_add(&f(atom, 0), in(offset));
        Kokkos::atomic_add(&f(atom, 1), in(offset + 1));
        Kokkos::atomic_add(&f(atom, 2), in(offset + 2));
        if (communicate_mforce) {
          Kokkos::atomic_add(&fm(atom, 0), in(offset + 3));
          Kokkos::atomic_add(&fm(atom, 1), in(offset + 4));
          Kokkos::atomic_add(&fm(atom, 2), in(offset + 5));
        }
        if (communicate_virial) {
          const int virial_offset = 9 * atom;
          for (int component = 0; component < 9; ++component) {
            Kokkos::atomic_add(
                &raw9(virial_offset + component),
                in(offset + force_width + component));
          }
        }
      });
}

void PairNEPAdaptersCUDA::ensure_kokkos_buffers() {
  if (d_totals7_.extent(0) < 7) {
    d_totals7_ = Kokkos::View<double*, LMPDeviceType>("nepa:totals7", 7);
    h_totals7_ = Kokkos::create_mirror_view(d_totals7_);
  }
}

void PairNEPAdaptersCUDA::ensure_kokkos_type_map() {
  const int length = atom->ntypes + 1;
  if (d_type_map_length_ == length &&
      d_type_map_.extent(0) >= static_cast<std::size_t>(length)) {
    return;
  }

  d_type_map_ = Kokkos::View<int*, LMPDeviceType>("nepa:type_map", length);
  auto host_map = Kokkos::create_mirror_view(d_type_map_);
  for (int type = 0; type < length; ++type) {
    host_map(type) = type_map_[type];
  }
  Kokkos::deep_copy(d_type_map_, host_map);
  d_type_map_length_ = length;
}

void PairNEPAdaptersCUDA::ensure_kokkos_tally_buffers() {
  if (eflag_atom) {
    const int required = std::max(maxeatom, atom->nmax);
    if (eatom == nullptr ||
        k_eatom_.extent(0) < static_cast<std::size_t>(required)) {
      maxeatom = required;
      memoryKK->destroy_kokkos(k_eatom_, eatom);
      memoryKK->create_kokkos(k_eatom_, eatom, maxeatom, "nepa:eatom");
      d_eatom_ = k_eatom_.template view<LMPDeviceType>();
    }
  }
  if (vflag_atom) {
    const int required = std::max(maxvatom, atom->nmax);
    if (vatom == nullptr ||
        k_vatom_.extent(0) < static_cast<std::size_t>(required)) {
      maxvatom = required;
      memoryKK->destroy_kokkos(k_vatom_, vatom);
      memoryKK->create_kokkos(k_vatom_, vatom, maxvatom, "nepa:vatom");
      d_vatom_ = k_vatom_.template view<LMPDeviceType>();
    }
  }
  if (cvflag_atom) {
    const int required = std::max(maxcvatom, atom->nmax);
    if (cvatom == nullptr ||
        k_cvatom_.extent(0) < static_cast<std::size_t>(required)) {
      maxcvatom = required;
      memoryKK->destroy_kokkos(k_cvatom_, cvatom);
      memoryKK->create_kokkos(k_cvatom_, cvatom, maxcvatom, "nepa:cvatom");
      d_cvatom_ = k_cvatom_.template view<LMPDeviceType>();
    }
  }
  if ((vflag_atom || cvflag_atom) &&
      d_lammps_raw9_.extent(0) < 9 * static_cast<std::size_t>(atom->nmax)) {
    d_lammps_raw9_ =
        Kokkos::View<double*, LMPDeviceType>("nepa:lammps_raw9", 9 * atom->nmax);
  }
}

void PairNEPAdaptersCUDA::pack_kokkos_per_atom_tallies() {
  if (eflag_atom) {
    k_eatom_.template modify<LMPDeviceType>();
    k_eatom_.template sync<LMPHostType>();
  }
  if (!vflag_atom && !cvflag_atom) {
    return;
  }

  const int nvirial = force->newton ? atom->nlocal + atom->nghost : atom->nlocal;
  const int write_vatom = vflag_atom ? 1 : 0;
  const int write_cvatom = cvflag_atom ? 1 : 0;
  const auto raw9 = d_lammps_raw9_;
  const auto vatom_view = d_vatom_;
  const auto cvatom_view = d_cvatom_;
  Kokkos::parallel_for(
      "nepa:pack_per_atom_virial",
      Kokkos::RangePolicy<LMPDeviceType>(0, nvirial),
      PackLammpsPerAtomVirial<
          decltype(raw9),
          decltype(vatom_view),
          decltype(cvatom_view)>{
          raw9, vatom_view, cvatom_view, write_vatom, write_cvatom});
  if (vflag_atom) {
    k_vatom_.template modify<LMPDeviceType>();
    k_vatom_.template sync<LMPHostType>();
  }
  if (cvflag_atom) {
    k_cvatom_.template modify<LMPDeviceType>();
    k_cvatom_.template sync<LMPHostType>();
  }
}
#endif
