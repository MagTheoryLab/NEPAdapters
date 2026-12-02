#include "device_model.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>
#include <cstring>
#include <cstdint>
#include <type_traits>
#include <iterator>

namespace nep_adapters::cuda_backend {
namespace {

void check_cuda(cudaError_t status, const char* action) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(action) + ": " + cudaGetErrorString(status));
  }
}

void upload_float_array(
    const std::vector<float>& host,
    float*& device,
    std::size_t& bytes,
    const char* name) {
  bytes = host.size() * sizeof(float);
  if (host.empty()) {
    device = nullptr;
    return;
  }

  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device), bytes), name);
  check_cuda(
      cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice),
      name);
}

void upload_double_array(
    const std::vector<double>& host,
    double*& device,
    std::size_t& bytes,
    const char* name) {
  bytes = host.size() * sizeof(double);
  if (host.empty()) {
    device = nullptr;
    return;
  }

  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device), bytes), name);
  check_cuda(
      cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice),
      name);
}

void upload_int_array(
    const std::vector<int>& host,
    int*& device,
    std::size_t& bytes,
    const char* name) {
  bytes = host.size() * sizeof(int);
  if (host.empty()) {
    device = nullptr;
    return;
  }

  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device), bytes), name);
  check_cuda(
      cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice),
      name);
}

void free_device(float*& ptr) noexcept {
  if (ptr != nullptr) {
    cudaFree(ptr);
    ptr = nullptr;
  }
}

void free_device(double*& ptr) noexcept {
  if (ptr != nullptr) {
    cudaFree(ptr);
    ptr = nullptr;
  }
}

void free_device(int*& ptr) noexcept {
  if (ptr != nullptr) {
    cudaFree(ptr);
    ptr = nullptr;
  }
}

}  // namespace

DeviceModel::DeviceModel(const HostModelParameters& host) {
  try {
    upload_float_array(
        host.ann_type_major,
        ann_type_major_device_,
        summary_.ann_type_major_bytes,
        "upload ann_type_major");
    view_.ann_type_major_count = host.ann_type_major.size();
    upload_float_array(
        host.ann_type_major_qscaled,
        ann_type_major_qscaled_device_,
        summary_.ann_type_major_qscaled_bytes,
        "upload ann_type_major_qscaled");
    view_.ann_type_major_qscaled_count = host.ann_type_major_qscaled.size();
    upload_float_array(
        host.descriptor_coefficients,
        descriptor_coefficients_device_,
        summary_.descriptor_coefficients_bytes,
        "upload descriptor_coefficients");
    view_.descriptor_coefficients_count = host.descriptor_coefficients.size();
    upload_float_array(
        host.descriptor_coefficients_type_pair_major,
        descriptor_coefficients_type_pair_major_device_,
        summary_.descriptor_coefficients_type_pair_major_bytes,
        "upload type-pair-major descriptor_coefficients");
    view_.descriptor_coefficients_type_pair_major_count =
        host.descriptor_coefficients_type_pair_major.size();
    upload_float_array(
        host.angular_coefficients_center_type_major,
        angular_coefficients_center_type_major_device_,
        summary_.angular_coefficients_center_type_major_bytes,
        "upload center-type-major angular coefficients");
    view_.angular_coefficients_center_type_major_count =
        host.angular_coefficients_center_type_major.size();
    upload_float_array(
        host.spin_parameters,
        spin_parameters_device_,
        summary_.spin_parameters_bytes,
        "upload density spin parameters");
    view_.spin_parameters_count =
        host.spin_parameters.size();
    if (host.protocol.spin_mode) {
      const auto layout = make_spin_density_layout(host.protocol);
      // One aligned, model-owned allocation holds immutable contraction tables.
      std::vector<unsigned char> bytes;
      auto append = [&](const auto* values, std::size_t count) {
        using T = std::remove_cv_t<std::remove_reference_t<decltype(*values)>>;
        const std::size_t offset = (bytes.size() + alignof(T) - 1) / alignof(T) * alignof(T);
        bytes.resize(offset + count * sizeof(T));
        if (count) std::memcpy(bytes.data() + offset, values, count * sizeof(T));
        return offset;
      };
      const auto p = append(layout.primitives.data(), layout.primitives.size());
      const auto s = append(layout.sectors.data(), layout.sectors.size());
      const auto t = append(layout.terms.data(), layout.terms.size());
      const auto c = append(layout.centers.data(), layout.centers.size());
      const auto h = append(spin_density::harmonics, std::size(spin_density::harmonics));
      std::vector<int> reverse_index;
      std::vector<spin_density::CompactTerm> rev_terms;
      std::vector<spin_density::CompactTerm> fwd_terms;
      {
        if (layout.components >= 1024 || layout.path_count >= 1024 ||
            layout.spin_components >= 64) {
          throw std::runtime_error("density spin layout exceeds compact term bit width");
        }
        const int geometry = (layout.lmax + 1) * (layout.lmax + 1);
        const int groups = geometry + layout.spin_components;
        reverse_index.resize(groups + 1 + layout.terms.size(), 0);
        for (const auto& term : layout.terms) {
          const int group = term.neighbor ? geometry + term.spin : term.geometry;
          ++reverse_index[group + 1];
        }
        for (int g = 0; g < groups; ++g)
          reverse_index[g + 1] += reverse_index[g];
        std::vector<int> cursor(reverse_index.begin(), reverse_index.begin() + groups);
        rev_terms.resize(layout.terms.size());
        for (int k = 0; k < static_cast<int>(layout.terms.size()); ++k) {
          const auto& term = layout.terms[k];
          const int group = term.neighbor ? geometry + term.spin : term.geometry;
          const int dst = cursor[group]++;
          reverse_index[groups + 1 + dst] = k;
          rev_terms[dst] = spin_density::CompactTerm::pack(term);
        }
        const int footer = groups + 1 + static_cast<int>(layout.terms.size());
        const int harmonic_count = static_cast<int>(std::size(spin_density::harmonics));
        reverse_index.resize(footer + 26 + harmonic_count, 0);
        for (const auto& harmonic : spin_density::harmonics)
          ++reverse_index[footer + harmonic.component + 1];
        for (int g = 0; g < 25; ++g)
          reverse_index[footer + g + 1] += reverse_index[footer + g];
        cursor.assign(reverse_index.begin() + footer, reverse_index.begin() + footer + 25);
        for (int k = 0; k < harmonic_count; ++k)
          reverse_index[footer + 26 + cursor[spin_density::harmonics[k].component]++] = k;
        // Append forward term index grouped by term.output for race-free
        // warp-cooperative forward contraction across all spin layouts.
        const int fwd_footer = footer + 26 + harmonic_count;
        reverse_index.resize(
            fwd_footer + layout.components + 1 + layout.terms.size(), 0);
        for (const auto& term : layout.terms)
          ++reverse_index[fwd_footer + term.output + 1];
        for (int m = 0; m < layout.components; ++m)
          reverse_index[fwd_footer + m + 1] += reverse_index[fwd_footer + m];
        cursor.assign(
            reverse_index.begin() + fwd_footer,
            reverse_index.begin() + fwd_footer + layout.components);
        fwd_terms.resize(layout.terms.size());
        for (int k = 0; k < static_cast<int>(layout.terms.size()); ++k) {
          const auto& term = layout.terms[k];
          const int dst = cursor[term.output]++;
          reverse_index[fwd_footer + layout.components + 1 + dst] = k;
          fwd_terms[dst] = spin_density::CompactTerm::pack(term);
        }
      }
      const auto r = append(reverse_index.data(), reverse_index.size());
      const auto rt = append(rev_terms.data(), rev_terms.size());
      const auto ft = append(fwd_terms.data(), fwd_terms.size());
      check_cuda(cudaMalloc(&spin_layout_device_, bytes.size()), "allocate density layout");
      check_cuda(cudaMemcpy(spin_layout_device_, bytes.data(), bytes.size(), cudaMemcpyHostToDevice), "upload density layout");
      const auto* base = static_cast<const unsigned char*>(spin_layout_device_);
      const int* coop_index_ptr = reverse_index.empty()
          ? nullptr
          : reinterpret_cast<const int*>(base + r);
      view_.spin_coop_index = coop_index_ptr;
      view_.spin_rev_terms = rev_terms.empty()
          ? nullptr
          : reinterpret_cast<const spin_density::CompactTerm*>(base + rt);
      view_.spin_fwd_terms = fwd_terms.empty()
          ? nullptr
          : reinterpret_cast<const spin_density::CompactTerm*>(base + ft);
      view_.spin_reverse_index =
          (!host.protocol.spin_soc && host.protocol.spin_l_max == 4 &&
           host.protocol.spin_order == 4)
              ? coop_index_ptr
              : nullptr;
      view_.spin_layout = {layout.channels, layout.order, layout.lmax,
        static_cast<int>(layout.primitives.size()), layout.spin_components, layout.components,
        static_cast<int>(layout.sectors.size()), static_cast<int>(layout.terms.size()),
        static_cast<int>(layout.centers.size()), layout.path_count, layout.local_count, layout.dimension,
        reinterpret_cast<const spin_density::Primitive*>(base+p),
        reinterpret_cast<const spin_density::Sector*>(base+s),
        reinterpret_cast<const spin_density::Term*>(base+t),
        reinterpret_cast<const spin_density::Center*>(base+c),
        reinterpret_cast<const spin_density::Harmonic*>(base+h),
        static_cast<int>(std::size(spin_density::harmonics))};
      std::size_t radial_bytes = 0;
      upload_float_array(host.spin_radial_coefficients, spin_radial_coefficients_device_, radial_bytes, "upload density radial coefficients");
      view_.spin_radial_coefficients = spin_radial_coefficients_device_;
      summary_.total_bytes += bytes.size() + radial_bytes;
    }
    upload_float_array(
        host.q_scaler,
        q_scaler_device_,
        summary_.q_scaler_bytes,
        "upload q_scaler");
    view_.q_scaler_count = host.q_scaler.size();
    upload_float_array(
        host.cutoff_radial_pair,
        cutoff_radial_pair_device_,
        summary_.cutoff_radial_pair_bytes,
        "upload radial pair cutoffs");
    view_.cutoff_radial_pair_count = host.cutoff_radial_pair.size();
    upload_float_array(
        host.cutoff_angular_pair,
        cutoff_angular_pair_device_,
        summary_.cutoff_angular_pair_bytes,
        "upload angular pair cutoffs");
    view_.cutoff_angular_pair_count = host.cutoff_angular_pair.size();
    upload_float_array(
        host.spin_cutoff_pair,
        spin_cutoff_pair_device_,
        summary_.spin_cutoff_pair_bytes,
        "upload spin pair cutoffs");
    view_.spin_cutoff_pair_count = host.spin_cutoff_pair.size();
    upload_float_array(
        host.zbl_parameters_pair,
        zbl_parameters_pair_device_,
        summary_.zbl_parameters_pair_bytes,
        "upload ZBL pair parameters");
    view_.zbl_parameters_pair_count = host.zbl_parameters_pair.size();
    upload_double_array(
        host.spin_baseline,
        spin_baseline_device_,
        summary_.spin_baseline_bytes,
        "upload spin_baseline");
    view_.spin_baseline_count = host.spin_baseline.size();
    upload_int_array(
        host.protocol.spin_dof_type_active,
        spin_dof_type_active_device_,
        summary_.spin_dof_type_active_bytes,
        "upload spin_dof_type_active");
    view_.spin_dof_type_active_count =
        host.protocol.spin_dof_type_active.size();
    upload_int_array(
        host.atomic_numbers,
        atomic_numbers_device_,
        summary_.atomic_numbers_bytes,
        "upload atomic_numbers");
    view_.atomic_numbers_count = host.atomic_numbers.size();
    view_.ann_type_major = ann_type_major_device_;
    view_.ann_type_major_qscaled = ann_type_major_qscaled_device_;
    view_.descriptor_coefficients = descriptor_coefficients_device_;
    view_.descriptor_coefficients_type_pair_major =
        descriptor_coefficients_type_pair_major_device_;
    view_.angular_coefficients_center_type_major =
        angular_coefficients_center_type_major_device_;
    view_.spin_parameters = spin_parameters_device_;
    view_.q_scaler = q_scaler_device_;
    view_.cutoff_radial_pair = cutoff_radial_pair_device_;
    view_.cutoff_angular_pair = cutoff_angular_pair_device_;
    view_.spin_cutoff_pair = spin_cutoff_pair_device_;
    view_.zbl_parameters_pair = zbl_parameters_pair_device_;
    view_.spin_baseline = spin_baseline_device_;
    view_.spin_dof_type_active = spin_dof_type_active_device_;
    view_.atomic_numbers = atomic_numbers_device_;
    summary_.total_bytes +=
        summary_.ann_type_major_bytes +
        summary_.ann_type_major_qscaled_bytes +
        summary_.descriptor_coefficients_bytes +
        summary_.descriptor_coefficients_type_pair_major_bytes +
        summary_.angular_coefficients_center_type_major_bytes +
        summary_.spin_parameters_bytes +
        summary_.q_scaler_bytes +
        summary_.cutoff_radial_pair_bytes +
        summary_.cutoff_angular_pair_bytes +
        summary_.spin_cutoff_pair_bytes +
        summary_.zbl_parameters_pair_bytes +
        summary_.spin_baseline_bytes +
        summary_.spin_dof_type_active_bytes +
        summary_.atomic_numbers_bytes;
  } catch (...) {
    release();
    throw;
  }
}

DeviceModel::~DeviceModel() {
  release();
}

DeviceModel::DeviceModel(DeviceModel&& other) noexcept {
  *this = std::move(other);
}

DeviceModel& DeviceModel::operator=(DeviceModel&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  release();
  ann_type_major_device_ = other.ann_type_major_device_;
  ann_type_major_qscaled_device_ = other.ann_type_major_qscaled_device_;
  descriptor_coefficients_device_ = other.descriptor_coefficients_device_;
  descriptor_coefficients_type_pair_major_device_ =
      other.descriptor_coefficients_type_pair_major_device_;
  angular_coefficients_center_type_major_device_ =
      other.angular_coefficients_center_type_major_device_;
  spin_parameters_device_ =
      other.spin_parameters_device_;
  spin_layout_device_ = other.spin_layout_device_;
  spin_radial_coefficients_device_ = other.spin_radial_coefficients_device_;
  other.spin_layout_device_ = nullptr;
  other.spin_radial_coefficients_device_ = nullptr;
  q_scaler_device_ = other.q_scaler_device_;
  cutoff_radial_pair_device_ = other.cutoff_radial_pair_device_;
  cutoff_angular_pair_device_ = other.cutoff_angular_pair_device_;
  spin_cutoff_pair_device_ = other.spin_cutoff_pair_device_;
  zbl_parameters_pair_device_ = other.zbl_parameters_pair_device_;
  spin_baseline_device_ = other.spin_baseline_device_;
  spin_dof_type_active_device_ = other.spin_dof_type_active_device_;
  atomic_numbers_device_ = other.atomic_numbers_device_;
  view_ = other.view_;
  summary_ = other.summary_;

  other.ann_type_major_device_ = nullptr;
  other.ann_type_major_qscaled_device_ = nullptr;
  other.descriptor_coefficients_device_ = nullptr;
  other.descriptor_coefficients_type_pair_major_device_ = nullptr;
  other.angular_coefficients_center_type_major_device_ = nullptr;
  other.spin_parameters_device_ = nullptr;
  other.q_scaler_device_ = nullptr;
  other.cutoff_radial_pair_device_ = nullptr;
  other.cutoff_angular_pair_device_ = nullptr;
  other.spin_cutoff_pair_device_ = nullptr;
  other.zbl_parameters_pair_device_ = nullptr;
  other.spin_baseline_device_ = nullptr;
  other.spin_dof_type_active_device_ = nullptr;
  other.atomic_numbers_device_ = nullptr;
  other.view_ = {};
  other.summary_ = {};
  return *this;
}

DeviceModelView DeviceModel::view() const {
  return view_;
}

DeviceModelUploadSummary DeviceModel::upload_summary() const {
  return summary_;
}

void DeviceModel::release() {
  free_device(ann_type_major_device_);
  free_device(ann_type_major_qscaled_device_);
  free_device(descriptor_coefficients_device_);
  free_device(descriptor_coefficients_type_pair_major_device_);
  free_device(angular_coefficients_center_type_major_device_);
  free_device(spin_parameters_device_);
  if (spin_layout_device_) cudaFree(spin_layout_device_);
  spin_layout_device_ = nullptr;
  free_device(spin_radial_coefficients_device_);
  free_device(q_scaler_device_);
  free_device(cutoff_radial_pair_device_);
  free_device(cutoff_angular_pair_device_);
  free_device(spin_cutoff_pair_device_);
  free_device(zbl_parameters_pair_device_);
  free_device(spin_baseline_device_);
  free_device(spin_dof_type_active_device_);
  free_device(atomic_numbers_device_);
  view_ = {};
  summary_ = {};
}

}  // namespace nep_adapters::cuda_backend
