/* Adapted from GPUMD c516 cd6ed6b9. SPDX-License-Identifier: LGPL-3.0-or-later */
#pragma once
#include <type_traits>
#include "../common/spin_density_layout.hpp"
#include "simulation_box_device.cuh"
#include "spin_density_harmonics.cuh"
#include "spin_md_projection.hpp"

namespace nep_adapters::spin_density {
__device__ __forceinline__ void find_fc_and_fcp(
    float rc,
    float rcinv,
    float r,
    float& fc,
    float& fcp) {
  if (r < rc) {
    const float arg = 3.14159265358979323846f * (r * rcinv);
    float s, c;
    sincosf(arg, &s, &c);
    fc = 0.5f * c + 0.5f;
    fcp = -1.5707963f * s * rcinv;
  } else {
    fc = 0.0f;
    fcp = 0.0f;
  }
}

__device__ __forceinline__ float find_fc_only(
    float rc,
    float rcinv,
    float r) {
  if (r < rc) {
    return 0.5f * cosf(3.14159265358979323846f * (r * rcinv)) + 0.5f;
  }
  return 0.0f;
}

__device__ __forceinline__ void find_fn_and_fnp(
    int n,
    float rcinv,
    float r,
    float fc,
    float fcp,
    float& fn,
    float& fnp) {
  if (n == 0) {
    fn = fc;
    fnp = fcp;
    return;
  }

  const float r_scaled = r * rcinv;
  const float x = 2.0f * (r_scaled - 1.0f) * (r_scaled - 1.0f) - 1.0f;
  if (n == 1) {
    fn = (x + 1.0f) * 0.5f;
    fnp = 2.0f * (r_scaled - 1.0f) * rcinv * fc + fn * fcp;
    fn *= fc;
    return;
  }

  float t0 = 1.0f;
  float t1 = x;
  float t2 = x;
  float u0 = 1.0f;
  float u1 = 2.0f * x;
  for (int m = 2; m <= n; ++m) {
    t2 = 2.0f * x * t1 - t0;
    t0 = t1;
    t1 = t2;
    const float u2 = 2.0f * x * u1 - u0;
    u0 = u1;
    u1 = u2;
  }
  fn = (t2 + 1.0f) * 0.5f;
  fnp = n * u0 * 2.0f * (r_scaled - 1.0f) * rcinv;
  fnp = fnp * fc + fn * fcp;
  fn *= fc;
}

__device__ inline void radial_basis(int basis, float inverse, float distance, float fc, float fcp, float* fn, float* fnp) {
  for (int k = 0; k <= basis; ++k) find_fn_and_fnp(k, inverse, distance, fc, fcp, fn[k], fnp[k]);
}

// The generic and compiled layouts use the same arithmetic and output ordering.
template<int Capacity, bool Contracted = false, int Spins = 35, int Harmonics = 25>
struct RuntimeLayout : View {
  explicit RuntimeLayout(View v) : View(v) {}
  enum : int { component_capacity = Capacity, spin_capacity = Spins, harmonic_capacity = Harmonics, contracted = Contracted, tile = 1, edge_cached = 0 };
  const float* edge_radial = nullptr;
  __device__ inline Primitive primitive(int i) const { return primitives[i]; }
  __device__ inline Sector sector(int i) const { return sectors[i]; }
  __device__ inline Term term(int i) const { return terms[i]; }
  __device__ inline Center center(int i) const { return centers[i]; }
  __device__ inline Harmonic harmonic(int i) const { return harmonics[i]; }
};
using DynamicLayout = RuntimeLayout<100>;
using WideLayout = RuntimeLayout<625>; // Maximum (L+1)^2 * (min(L,S)+1)^2.
// Values and Cartesian derivatives are evaluated together, including at s=0.
struct Value { float value, derivative[3]; };
__device__ inline float power(float x, int n) {
  float result = 1;
  for (int i = 0; i < n; ++i) result *= x;
  return result;
}
template<int Harmonics>
__host__ __device__ constexpr int harmonics_to_max_l() {
  if constexpr (Harmonics <= 1) return 0;
  else if constexpr (Harmonics <= 4) return 1;
  else if constexpr (Harmonics <= 9) return 2;
  else if constexpr (Harmonics <= 16) return 3;
  else return 4;
}

template<int SpinCap>
__host__ __device__ constexpr int spin_capacity_to_max_l() {
  if constexpr (SpinCap < 4) return 0;
  else if constexpr (SpinCap < 9) return 1;
  else if constexpr (SpinCap < 16) return 2;
  else if constexpr (SpinCap < 25) return 3;
  else return 4;
}

template<class Layout, bool NeedDeriv = true>
__device__ __forceinline__ void spherical(Layout, const float* x, Value* y) {
  constexpr int kMaxL = harmonics_to_max_l<Layout::harmonic_capacity>();
  if constexpr (NeedDeriv) {
    spherical_with_deriv_fast<kMaxL>(x, y);
  } else {
    float vals[Layout::harmonic_capacity];
    spherical_values_fast<kMaxL>(x, vals);
    #pragma unroll
    for (int i = 0; i < Layout::harmonic_capacity; ++i) {
      y[i] = {vals[i], {0.0f, 0.0f, 0.0f}};
    }
  }
}
template<class Layout, bool NeedDeriv = true>
__device__ __forceinline__ void primitives_at(Layout v, const float* s, Value* phi) {
  Value y[Layout::harmonic_capacity];
  spherical<Layout, NeedDeriv>(v, s, y);
  const float s2 = s[0]*s[0] + s[1]*s[1] + s[2]*s[2];
  #pragma unroll
  for (int p = 0; p < v.primitive_count; ++p) {
    const Primitive label = v.primitive(p);
    const int exponent = (label.degree - label.l) / 2;
    const float factor = power(s2, exponent);
    const float grad_factor =
        NeedDeriv && exponent ? 2 * exponent * power(s2, exponent-1) : 0;
    for (int m = 0; m < 2 * label.l + 1; ++m) {
      const Value harmonic = y[label.l*label.l+m];
      Value& value = phi[label.offset+m];
      value.value = factor * harmonic.value;
      if constexpr (NeedDeriv) {
        for (int d = 0; d < 3; ++d)
          value.derivative[d] = factor * harmonic.derivative[d] + grad_factor*s[d]*harmonic.value;
      }
    }
  }
}
__device__ inline void read_spin(int n, int i, const int* type, const int* active,
                                 const double* spins, float* s) {
  for (int d = 0; d < 3; ++d) s[d] = active[type[i]] ? spins[d*n+i] : 0;
}
struct Geometry {
  cuda_backend::SimulationBox box;
  int neighbor_source;
  const int* atom_to_structure;
  const double* boxes;
  const double* inverse;
  const int* pbc;
};
__device__ inline void displacement(int n, int i, int j, int, Geometry g,
                                    const double* positions, const double*, int, float* r) {
  double d[3];
  for (int k = 0; k < 3; ++k) d[k] = positions[k*n+j] - positions[k*n+i];
  if (g.neighbor_source != 0) {
    for (int k = 0; k < 3; ++k) r[k] = static_cast<float>(d[k]);
    return;
  }
  auto box = g.box;
  if (g.atom_to_structure && g.boxes)
    box = cuda_backend::load_structure_box(g.atom_to_structure[i], g.boxes, g.inverse, g.pbc);
  cuda_backend::minimum_image_delta(box, d[0], d[1], d[2], r[0], r[1], r[2]);
}
template<class Layout, bool NeedDeriv = true>
__device__ inline void radial(Layout v, int slot, int plane, int c, int channels, int basis, int pair, float cutoff,
                              float distance, const float* angular, const float* mix,
                              float& weight, float& derivative) {
  if (Layout::edge_cached) {
    weight = v.edge_radial[(2*c)*plane+slot];
    if constexpr (NeedDeriv) {
      derivative = v.edge_radial[(2*c+1)*plane+slot];
    }
    return;
  }
  const float inverse = 1/cutoff;
  float fc = 0.0f, fcp = 0.0f;
  if constexpr (NeedDeriv) {
    find_fc_and_fcp(cutoff, inverse, distance, fc, fcp);
  } else {
    fc = find_fc_only(cutoff, inverse, distance);
  }
  weight = derivative = 0;
  if constexpr (Layout::contracted) {
    // Consume the basis immediately. Restarting T/U for each order performs
    // quadratic work and forces the dynamically indexed basis arrays to spill.
    const float* coefficients = angular + (pair*channels+c)*(basis+1);
    weight += fc * coefficients[0];
    if constexpr (NeedDeriv) {
      derivative += fcp * coefficients[0];
    }
    if (basis == 0) return;
    const float offset = distance * inverse - 1.0f;
    const float x = 2.0f * offset * offset - 1.0f;
    const float half_fc = 0.5f * fc;
    float fn = (x + 1.0f) * half_fc;
    weight += fn * coefficients[1];
    if constexpr (NeedDeriv) {
      const float fn0 = (x + 1.0f) * 0.5f;
      const float fnp = 2.0f * offset * inverse * fc + fn0 * fcp;
      derivative += fnp * coefficients[1];
    }
    float t0 = 1.0f, t1 = x;
    float u0 = 1.0f, u1 = 2.0f * x;
    for (int k = 2; k <= basis; ++k) {
      const float t2 = 2.0f * x * t1 - t0;
      fn = (t2 + 1.0f) * half_fc;
      weight += fn * coefficients[k];
      if constexpr (NeedDeriv) {
        const float fn0 = (t2 + 1.0f) * 0.5f;
        float fnp = k * u1 * 2.0f * offset * inverse;
        fnp = fnp * fc + fn0 * fcp;
        derivative += fnp * coefficients[k];
        const float u2 = 2.0f * x * u1 - u0;
        u0 = u1;
        u1 = u2;
      }
      t0 = t1;
      t1 = t2;
    }
  } else {
    float fn[17], fnp[17];
    radial_basis(basis, inverse, distance, fc, fcp, fn, fnp);
    const float* coeff_c = mix + (pair * channels + c) * (basis + 1);
    for (int k = 0; k <= basis; ++k) {
      weight += fn[k] * coeff_c[k];
      if constexpr (NeedDeriv) derivative += fnp[k] * coeff_c[k];
    }
  }
}

template<class Layout>
__device__ __forceinline__ void spherical_values_only(Layout, const float* x, float* y_val) {
  constexpr int kMaxL = harmonics_to_max_l<Layout::harmonic_capacity>();
  spherical_values_fast<kMaxL>(x, y_val);
}

template<class Layout>
__device__ __forceinline__ void primitives_values_only(Layout v, const float* s, float* phi_val) {
  float y_val[Layout::harmonic_capacity];
  spherical_values_only(v, s, y_val);
  const float s2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
  #pragma unroll
  for (int p = 0; p < v.primitive_count; ++p) {
    const Primitive label = v.primitive(p);
    const int exponent = (label.degree - label.l) / 2;
    const float factor = power(s2, exponent);
    for (int m = 0; m < 2 * label.l + 1; ++m) {
      phi_val[label.offset + m] = factor * y_val[label.l * label.l + m];
    }
  }
}

template<class Layout, class T>
__device__ __forceinline__ void expand_primitives_inplace(Layout, const float* s, T* phi) {
  constexpr int max_l = harmonics_to_max_l<Layout::harmonic_capacity>();
  constexpr int max_degree = Layout::spin_capacity <= 4 ? 1 : Layout::spin_capacity <= 10 ? 2 : 4;
  // Lower orders use a prefix of the same packed basis. Constant offsets let the
  // compiler reuse pure harmonics directly when forming the radial multiples.
  constexpr PrimitiveBasis basis(max_l, max_degree);
  static_assert(basis.components <= Layout::spin_capacity);
  const float s2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
  #pragma unroll
  for (int p = 0; p < basis.count; ++p) {
    const Primitive label = basis.entries[p];
    if (label.degree == label.l) continue;
    const int exponent = (label.degree - label.l) / 2;
    const float factor = power(s2, exponent);
    const int src = label.l * label.l + spin_rank_padding(label.l);
    #pragma unroll
    for (int m = 0; m < 2 * label.l + 1; ++m) {
      const T h = phi[src + m];
      if constexpr (std::is_same_v<T, Value>) {
        const float grad = 2.0f * exponent * power(s2, exponent - 1);
        Value out;
        out.value = factor * h.value;
        #pragma unroll
        for (int k = 0; k < 3; ++k)
          out.derivative[k] = factor * h.derivative[k] + grad * s[k] * h.value;
        phi[label.offset + m] = out;
      } else {
        phi[label.offset + m] = factor * h;
      }
    }
  }
}

template<class Layout, bool FactorCenter = false>
static __global__ void descriptors(
  Layout v, int atom_count, int n, int structural_dim, int types, int basis, Geometry box,
  const int* type, const int* active, const double* positions, const double* spins,
  const int* nn, const int* nl, const double* edges, int plane, const float* cutoffs,
  const float* angular, const float* parameters, float* moments, float* q) {
  const int work = (blockIdx.x*blockDim.x+threadIdx.x) / Layout::tile;
  const int lane = threadIdx.x % Layout::tile;
  const int i = work / v.channels, c = work % v.channels;
  // Capture participation before divergent neighbor loops. An activemask taken
  // at a reduction can omit lanes still processing their last neighbor.
  const unsigned mask = Layout::tile > 1 ? __ballot_sync(0xffffffff, i < atom_count) : 0;
  if (i >= atom_count) return;
  float s[3], h[Layout::component_capacity] = {};
  float density[Layout::tile == 1 ? Layout::harmonic_capacity : 1]
               [Layout::tile == 1 ? Layout::spin_capacity : 1] = {};
  constexpr int geometric_components = FactorCenter ? Layout::harmonic_capacity : 1;
  float geometric[geometric_components] = {};
  const int geometry_count = (v.lmax + 1) * (v.lmax + 1);
  int spin_components = Layout::spin_capacity;
  if constexpr (Layout::tile == 1) spin_components = v.spin_components;
  float phi_i[FactorCenter ? 1 : Layout::spin_capacity];
  if constexpr (!FactorCenter) {
    read_spin(n, i, type, active, spins, s);
    primitives_values_only(v, s, phi_i);
  }
  const float* weights = parameters + types * types * v.channels * (basis + 1);
  const float* center = weights + v.path_count*v.channels;
  const int type_i = type[i];
  const int nn_i = nn[i];
  for (int neighbor = lane; neighbor < nn_i; neighbor += Layout::tile) {
    const int slot = neighbor*n+i;
    const int j = nl[slot];
    const int type_j = type[j];
    const int pair = type_i*types+type_j;
    float r[3], u[3];
    displacement(n, i, j, slot, box, positions, edges, plane, r);
    const float distance = sqrtf(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]);
    const float cutoff = cutoffs[pair];
    if (!(distance > 1.0e-12f && distance < cutoff)) continue;
    const float rinv = 1.0f / distance;
    u[0] = r[0] * rinv;
    u[1] = r[1] * rinv;
    u[2] = r[2] * rinv;
    float y[Layout::harmonic_capacity];
    spherical_values_only(v, u, y);
    float weight = 0.0f, derivative = 0.0f;
    radial<Layout, false>(v, slot, plane, c, v.channels, basis, pair, cutoff, distance, angular, parameters, weight, derivative);
    const bool j_active = active[type_j] != 0;
    // Keep the compact C3L2 accumulation instead of another live density tensor.
    if constexpr (Layout::tile > 1) {
      float wy[Layout::harmonic_capacity];
      #pragma unroll
      for (int g = 0; g < Layout::harmonic_capacity; ++g) {
        wy[g] = weight * y[g];
        if constexpr (FactorCenter) {
          geometric[g] += wy[g];
        }
      }
      if (j_active) {
        float phi_j[Layout::spin_capacity];
        s[0] = static_cast<float>(spins[j]);
        s[1] = static_cast<float>(spins[n+j]);
        s[2] = static_cast<float>(spins[2*n+j]);
        primitives_values_only(v, s, phi_j);
        #pragma unroll
        for (int t = 0; t < v.term_count; ++t) {
          const Term term = v.term(t);
          if constexpr (FactorCenter) {
            if (!term.neighbor) continue;
            h[term.output] += weights[term.path*v.channels+c]*term.coefficient*wy[term.geometry]*phi_j[term.spin];
          } else {
            const float spin = (term.neighbor ? phi_j : phi_i)[term.spin];
            h[term.output] += weights[term.path*v.channels+c]*term.coefficient*wy[term.geometry]*spin;
          }
        }
      } else if constexpr (!FactorCenter) {
        #pragma unroll
        for (int t = 0; t < v.term_count; ++t) {
          const Term term = v.term(t);
          if (term.neighbor) continue;
          h[term.output] += weights[term.path*v.channels+c]*term.coefficient*wy[term.geometry]*phi_i[term.spin];
        }
      }
    } else {
      float phi_j[Layout::spin_capacity];
      read_spin(n, j, type, active, spins, s);
      primitives_values_only(v, s, phi_j);
      #pragma unroll
      for (int g = 0; g < geometry_count; ++g) {
        const float weighted_y = weight * y[g];
        density[g][0] += weighted_y;
        #pragma unroll
        for (int a = 1; a < spin_components; ++a)
          density[g][a] += weighted_y * phi_j[a];
      }
    }
  }
  if constexpr (Layout::tile == 1) {
    // Couple once per center/channel after accumulating the neighbor density.
    #pragma unroll
    for (int t = 0; t < v.term_count; ++t) {
      const Term term = v.term(t);
      const float product = term.neighbor ? density[term.geometry][term.spin] :
        density[term.geometry][0] * phi_i[term.spin];
      h[term.output] += weights[term.path*v.channels+c] * term.coefficient * product;
    }
  }
  #pragma unroll
  for (int m = 0; m < v.components; ++m) {
    #pragma unroll
    for (int offset = Layout::tile/2; offset > 0; offset /= 2)
      h[m] += __shfl_down_sync(mask, h[m], offset, Layout::tile);
  }
  if constexpr (FactorCenter) {
    #pragma unroll
    for (int g = 0; g < Layout::harmonic_capacity; ++g) {
      #pragma unroll
      for (int offset = Layout::tile/2; offset > 0; offset /= 2)
        geometric[g] += __shfl_down_sync(mask, geometric[g], offset, Layout::tile);
    }
  }
  if (lane != 0) return;
  float phi_center[FactorCenter ? Layout::spin_capacity : 1];
  const float* phi_i_out = phi_i;
  if constexpr (FactorCenter) {
    read_spin(n, i, type, active, spins, s);
    primitives_values_only(v, s, phi_center);
    phi_i_out = phi_center;
    // Keep the reduced geometric moments after the descriptor moments. The
    // reverse pass can contract center-spin derivatives once per center.
    #pragma unroll
    for (int g = 0; g < Layout::harmonic_capacity; ++g)
      moments[(v.channels*v.components+c*Layout::harmonic_capacity+g)*n+i] = geometric[g];
    #pragma unroll
    for (int t = 0; t < v.term_count; ++t) {
      const Term term = v.term(t);
      if (term.neighbor) continue;
      h[term.output] += geometric[term.geometry] * weights[term.path*v.channels+c] *
        term.coefficient * phi_i_out[term.spin];
    }
  }
  #pragma unroll
  for (int t = 0; t < v.center_count; ++t) {
    const Center term = v.center(t);
    h[term.output] += center[term.weight*v.channels+c]*phi_i_out[term.primitive];
  }
  #pragma unroll
  for (int m = 0; m < v.components; ++m) moments[(c*v.components+m)*n+i] = h[m];
  if (c == 0) {
    int column = structural_dim;
    #pragma unroll
    for (int p = 1; p < v.primitive_count; ++p)
      if (v.primitive(p).l == 0) q[(column++)*n+i] = phi_i_out[v.primitive(p).offset];
  }
  #pragma unroll
  for (int k = 0; k < v.sector_count; ++k) {
    Sector sector = v.sector(k);
    float norm = 0;
    for (int m = 0; m < sector.size; ++m) norm += h[sector.offset+m]*h[sector.offset+m];
    q[(structural_dim+sector.norm_column+c)*n+i] = norm/(sector.size);
    if (sector.scalar_column >= 0)
      q[(structural_dim+sector.scalar_column+c)*n+i] = h[sector.offset];
  }
}

template<class Layout, bool CenterVirial = false, bool FactorCenter = false>
static __global__ void forces(
  Layout v, int atom_count, int n, int structural_dim, int types, int basis, Geometry box,
  const int* type, const int* active, const double* positions, const double* spins,
  const int* nn, const int* nl, const double* edges, int plane, const float* cutoffs,
  const float* angular, const float* parameters, const float* moments, const float* fp,
  double* force, double* mforce, double* virial, int virial_mode,
  float* virial_float, float* transfer) {
  const int work = (blockIdx.x*blockDim.x+threadIdx.x) / Layout::tile;
  const int lane = threadIdx.x % Layout::tile;
  const int i = work / v.channels, c = work % v.channels;
  // Capture participation before divergent neighbor loops. An activemask taken
  // at a reduction can omit lanes still processing their last neighbor.
  const unsigned mask = Layout::tile > 1 ? __ballot_sync(0xffffffff, i < atom_count) : 0;
  if (i >= atom_count) return;
  float s[3], center_pull[3] = {};
  double center_force[3] = {};
  double center_virial[CenterVirial ? 9 : 1] = {};
  const float* weights = parameters + types * types * v.channels * (basis + 1);
  const float* center = weights + v.path_count*v.channels;
  // The compiled MD tile shares a center's adjoint in harmonic/spin space.
  // Center-spin values and derivatives do not depend on the neighbor. Fold
  // them once; combine repeated neighbor-spin coefficients before edge work.
  constexpr int harmonics = Layout::harmonic_capacity;
  constexpr int spin_components = Layout::spin_capacity;
  constexpr int groups_per_block = 128 / Layout::tile;
  constexpr int center_planes = FactorCenter ? 1 : 4;
  constexpr int coefficients = center_planes * harmonics + harmonics * (spin_components - 1);
  constexpr int cache_size = Layout::tile > 1 ? coefficients * groups_per_block : 1;
  __shared__ float edge_pull[cache_size];
  const int group = threadIdx.x / Layout::tile;
  if constexpr (Layout::tile > 1) {
    for (int k = lane; k < coefficients; k += Layout::tile)
      edge_pull[k * groups_per_block + group] = 0.0f;
    __syncwarp(mask);
    if (lane == 0) {
      float pull[Layout::component_capacity] = {};
      Value phi_i[Layout::spin_capacity];
      read_spin(n, i, type, active, spins, s);
      primitives_at(v, s, phi_i);
      #pragma unroll
      for (int k = 0; k < v.sector_count; ++k) {
        Sector sector = v.sector(k);
        float derivative = 2*fp[(structural_dim+sector.norm_column+c)*n+i]/(sector.size);
        for (int m = 0; m < sector.size; ++m)
          pull[sector.offset+m] = derivative*moments[(c*v.components+sector.offset+m)*n+i];
        if (sector.scalar_column >= 0) pull[sector.offset] += fp[(structural_dim+sector.scalar_column+c)*n+i];
      }
      #pragma unroll
      for (int t = 0; t < v.center_count; ++t) {
        Center term = v.center(t);
        for (int d = 0; d < 3; ++d)
          center_pull[d] += pull[term.output]*center[term.weight*v.channels+c]*phi_i[term.primitive].derivative[d];
      }
      if (c == 0) {
        int column = structural_dim;
        #pragma unroll
        for (int p = 1; p < v.primitive_count; ++p)
          if (v.primitive(p).l == 0) {
            for (int d = 0; d < 3; ++d)
              center_pull[d] += fp[column*n+i]*phi_i[v.primitive(p).offset].derivative[d];
            ++column;
          }
      }
      #pragma unroll
      for (int t = 0; t < v.term_count; ++t) {
        const Term term = v.term(t);
        const float adjoint = pull[term.output] *
          weights[term.path * v.channels + c] * term.coefficient;
        if (term.neighbor) {
          // The degree-zero primitive has only a center path.
          const int k = center_planes * harmonics +
            term.geometry * (spin_components - 1) + term.spin - 1;
          edge_pull[k * groups_per_block + group] += adjoint;
        } else {
          edge_pull[term.geometry * groups_per_block + group] +=
            adjoint * phi_i[term.spin].value;
          #pragma unroll
          for (int d = 0; d < 3; ++d) {
            if constexpr (FactorCenter) {
              const float geometric = moments[
                (v.channels*v.components+c*harmonics+term.geometry)*n+i];
              center_pull[d] += adjoint * phi_i[term.spin].derivative[d] * geometric;
            } else {
              edge_pull[((d + 1) * harmonics + term.geometry) *
                        groups_per_block + group] +=
                adjoint * phi_i[term.spin].derivative[d];
            }
          }
        }
      }
    }
    __syncwarp(mask);
    // The compiled spin primitives span the Cartesian polynomials of degree
    // one and two. Contract their adjoints once, so each edge evaluates the
    // polynomial and its gradient directly instead of rebuilding primitives.
    static_assert(spin_components == 10 && harmonics == 9);
    for (int g = lane; g < harmonics; g += Layout::tile) {
      const int base = center_planes * harmonics + g * (spin_components - 1);
      float a[9];
      #pragma unroll
      for (int k = 0; k < 9; ++k)
        a[k] = edge_pull[(base+k) * groups_per_block + group];
      const float linear = v.harmonic(3).value;
      const float diagonal = v.harmonic(4).value;
      const float difference = v.harmonic(5).value;
      const float cross = v.harmonic(6).value;
      // a indexes phi[1..9]: x,y,z,s2,xz,xy,Qyy,yz,Qzz-xx.
      // The rank-two primitive starts at phi[5], harmonic component four.
      // Store coefficients of x,y,z,xx,yy,zz,xy,xz,yz respectively.
      const float cartesian[9] = {
        linear*a[0], linear*a[1], linear*a[2],
        a[3]+diagonal*a[6]-difference*a[8],
        a[3]-2*diagonal*a[6],
        a[3]+diagonal*a[6]+difference*a[8],
        cross*a[5], cross*a[4], cross*a[7]};
      #pragma unroll
      for (int k = 0; k < 9; ++k)
        edge_pull[(base+k) * groups_per_block + group] = cartesian[k];
    }
    __syncwarp(mask);
  }
  float density_pull[Layout::tile == 1 ? Layout::harmonic_capacity : 1]
                    [Layout::tile == 1 ? Layout::spin_capacity : 1] = {};
  float center_gradient[Layout::tile == 1 ? Layout::harmonic_capacity : 1][3] = {};
  float geometry_sum[Layout::tile == 1 ? Layout::harmonic_capacity : 1] = {};
  const int geometry_count = (v.lmax + 1) * (v.lmax + 1);
  if constexpr (Layout::tile == 1) {
    float pull[Layout::component_capacity] = {};
    Value phi_i[Layout::spin_capacity];
    read_spin(n, i, type, active, spins, s);
    primitives_at(v, s, phi_i);
    #pragma unroll
    for (int k = 0; k < v.sector_count; ++k) {
      Sector sector = v.sector(k);
      float derivative = 2*fp[(structural_dim+sector.norm_column+c)*n+i]/(sector.size);
      for (int m = 0; m < sector.size; ++m)
        pull[sector.offset+m] = derivative*moments[(c*v.components+sector.offset+m)*n+i];
      if (sector.scalar_column >= 0) pull[sector.offset] += fp[(structural_dim+sector.scalar_column+c)*n+i];
    }
    #pragma unroll
    for (int t = 0; t < v.center_count; ++t) {
      Center term = v.center(t);
      for (int d = 0; d < 3; ++d)
        center_pull[d] += pull[term.output]*center[term.weight*v.channels+c]*phi_i[term.primitive].derivative[d];
    }
    if (c == 0) {
      int column = structural_dim;
      #pragma unroll
      for (int p = 1; p < v.primitive_count; ++p)
        if (v.primitive(p).l == 0) {
          for (int d = 0; d < 3; ++d)
            center_pull[d] += fp[column*n+i]*phi_i[v.primitive(p).offset].derivative[d];
          ++column;
        }
    }
    for (int t = 0; t < v.term_count; ++t) {
      const Term term = v.term(t);
      const float adjoint = pull[term.output] *
        weights[term.path*v.channels+c] * term.coefficient;
      if (term.neighbor) density_pull[term.geometry][term.spin] += adjoint;
      else {
        density_pull[term.geometry][0] += adjoint * phi_i[term.spin].value;
        for (int d = 0; d < 3; ++d)
          center_gradient[term.geometry][d] += adjoint * phi_i[term.spin].derivative[d];
      }
    }
  }
  const bool need_tensor = CenterVirial || virial_mode >= 2 || transfer != nullptr;
  for (int neighbor = lane; neighbor < nn[i]; neighbor += Layout::tile) {
    int slot = neighbor*n+i, j = nl[slot], pair = type[i]*types+type[j];
    float r[3], u[3];
    displacement(n, i, j, slot, box, positions, edges, plane, r);
    float distance = sqrtf(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]);
    if (!(distance > 1.0e-12f && distance < cutoffs[pair])) continue;
    const float rinv = 1.0f / distance;
    for (int d = 0; d < 3; ++d) u[d] = r[d] * rinv;
    Value y[Layout::harmonic_capacity];
    spherical(v, u, y);
    const bool j_active = active[type[j]] != 0;
    float weight, derivative;
    radial(v, slot, plane, c, v.channels, basis, pair, cutoffs[pair], distance, angular, parameters, weight, derivative);
    float radial_pull = 0, angular_pull[3] = {}, neighbor_pull[3] = {};
    if constexpr (Layout::tile > 1) {
      if (j_active) {
        for (int d = 0; d < 3; ++d) s[d] = static_cast<float>(spins[d*n+j]);
        #pragma unroll
        for (int g = 0; g < harmonics; ++g) {
          float value = edge_pull[g * groups_per_block + group];
          const int base = center_planes * harmonics + g * (spin_components - 1);
          float a[9];
          #pragma unroll
          for (int k = 0; k < 9; ++k)
            a[k] = edge_pull[(base+k) * groups_per_block + group];
          value += s[0]*(a[0]+a[3]*s[0]+a[6]*s[1]+a[7]*s[2]) +
                   s[1]*(a[1]+a[4]*s[1]+a[8]*s[2]) +
                   s[2]*(a[2]+a[5]*s[2]);
          const float sg0 = a[0]+2*a[3]*s[0]+a[6]*s[1]+a[7]*s[2];
          const float sg1 = a[1]+2*a[4]*s[1]+a[6]*s[0]+a[8]*s[2];
          const float sg2 = a[2]+2*a[5]*s[2]+a[7]*s[0]+a[8]*s[1];
          const float w_yg = weight * y[g].value;
          const float w_val = weight * value;
          radial_pull += value * y[g].value;
          angular_pull[0] += w_val * y[g].derivative[0];
          angular_pull[1] += w_val * y[g].derivative[1];
          angular_pull[2] += w_val * y[g].derivative[2];
          neighbor_pull[0] += w_yg * sg0;
          neighbor_pull[1] += w_yg * sg1;
          neighbor_pull[2] += w_yg * sg2;
          if constexpr (!FactorCenter) {
            #pragma unroll
            for (int d = 0; d < 3; ++d)
              center_pull[d] += w_yg *
                edge_pull[((d + 1) * harmonics + g) * groups_per_block + group];
          }
        }
      } else {
        #pragma unroll
        for (int g = 0; g < harmonics; ++g) {
          const float value = edge_pull[g * groups_per_block + group];
          const float w_val = weight * value;
          radial_pull += value * y[g].value;
          angular_pull[0] += w_val * y[g].derivative[0];
          angular_pull[1] += w_val * y[g].derivative[1];
          angular_pull[2] += w_val * y[g].derivative[2];
          if constexpr (!FactorCenter) {
            const float w_yg = weight * y[g].value;
            #pragma unroll
            for (int d = 0; d < 3; ++d)
              center_pull[d] += w_yg *
                edge_pull[((d + 1) * harmonics + g) * groups_per_block + group];
          }
        }
      }
    } else {
      Value phi_j[Layout::spin_capacity];
      read_spin(n, j, type, active, spins, s);
      primitives_at(v, s, phi_j);
      float spin_pull[Layout::spin_capacity] = {};
      for (int g = 0; g < geometry_count; ++g) {
        float y_pull = density_pull[g][0];
        const float weighted_y = weight * y[g].value;
        geometry_sum[g] += weighted_y;
        for (int a = 1; a < v.spin_components; ++a) {
          y_pull += density_pull[g][a] * phi_j[a].value;
          spin_pull[a] += weighted_y * density_pull[g][a];
        }
        radial_pull += y_pull * y[g].value;
        for (int d = 0; d < 3; ++d)
          angular_pull[d] += weight * y_pull * y[g].derivative[d];
      }
      for (int a = 1; a < v.spin_components; ++a)
        for (int d = 0; d < 3; ++d)
          neighbor_pull[d] += spin_pull[a] * phi_j[a].derivative[d];
    }
    const float longitudinal =
        angular_pull[0]*u[0] + angular_pull[1]*u[1] + angular_pull[2]*u[2];
    float grad[3];
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
      grad[d] = derivative*radial_pull*u[d] + (angular_pull[d]-longitudinal*u[d])*rinv;
      if (Layout::tile > 1) center_force[d] += static_cast<double>(grad[d]);
      else atomicAdd(force+d*n+i, static_cast<double>(grad[d]));
      atomicAdd(force+d*n+j, -static_cast<double>(grad[d]));
      if (j_active) atomicAdd(mforce+d*n+j, -static_cast<double>(neighbor_pull[d]));
    }
    if (need_tensor) {
      #pragma unroll
      for (int a = 0; a < 3; ++a)
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
          const int raw_to_internal[9] = {0,3,4,6,1,5,7,8,2};
          const int k = raw_to_internal[3*a+b];
          const double value = -static_cast<double>(r[a]) * grad[b];
          if constexpr (CenterVirial) center_virial[k] += value;
          if (virial_mode == 2) atomicAdd(virial+k*n+j, value);
          if (virial_mode == 3) atomicAdd(virial_float+k*n+j, static_cast<float>(value));
          if (transfer && j_active)
            atomicAdd(transfer+(3*a+b)*n+j, -r[a]*neighbor_pull[b]);
        }
    }
  }
  if constexpr (Layout::tile == 1) {
    for (int g = 0; g < geometry_count; ++g)
      for (int d = 0; d < 3; ++d)
        center_pull[d] += geometry_sum[g] * center_gradient[g][d];
  }
  #pragma unroll
  for (int d = 0; d < 3; ++d) {
    #pragma unroll
    for (int offset = Layout::tile/2; offset > 0; offset /= 2) {
      center_pull[d] += __shfl_down_sync(mask, center_pull[d], offset, Layout::tile);
      center_force[d] += __shfl_down_sync(mask, center_force[d], offset, Layout::tile);
    }
  }
  // Keep the center tensor in FP64, including its antisymmetric components.
  // Only center-output instantiations carry these registers through the loop.
  if constexpr (CenterVirial) {
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      #pragma unroll
      for (int offset = Layout::tile/2; offset > 0; offset /= 2)
        center_virial[k] += __shfl_down_sync(mask, center_virial[k], offset, Layout::tile);
      if (lane == 0) atomicAdd(virial+k*n+i, center_virial[k]);
    }
  }
  if (lane != 0) return;
  if (Layout::tile > 1)
    for (int d = 0; d < 3; ++d) atomicAdd(force+d*n+i, center_force[d]);
  if (active[type[i]])
    for (int d = 0; d < 3; ++d) atomicAdd(mforce+d*n+i, -static_cast<double>(center_pull[d]));
}

__device__ __forceinline__ void radial_fused3_contracted(
    int basis,
    int pair,
    float cutoff,
    float distance,
    const float* __restrict__ angular,
    float w[3],
    float dw[3]) {
  const float inverse = 1.0f / cutoff;
  float fc = 0.0f, fcp = 0.0f;
  find_fc_and_fcp(cutoff, inverse, distance, fc, fcp);
  const int stride = basis + 1;
  const float* c0 = angular + (pair * 3 + 0) * stride;
  const float* c1 = angular + (pair * 3 + 1) * stride;
  const float* c2 = angular + (pair * 3 + 2) * stride;
  w[0] = fc * c0[0];
  w[1] = fc * c1[0];
  w[2] = fc * c2[0];
  dw[0] = fcp * c0[0];
  dw[1] = fcp * c1[0];
  dw[2] = fcp * c2[0];
  if (basis == 0) return;
  const float offset = distance * inverse - 1.0f;
  const float x = 2.0f * offset * offset - 1.0f;
  const float half_fc = 0.5f * fc;
  const float fn0_1 = (x + 1.0f) * 0.5f;
  const float fn_1 = fn0_1 * fc;
  const float fnp_1 = 2.0f * offset * inverse * fc + fn0_1 * fcp;
  w[0] += fn_1 * c0[1];
  w[1] += fn_1 * c1[1];
  w[2] += fn_1 * c2[1];
  dw[0] += fnp_1 * c0[1];
  dw[1] += fnp_1 * c1[1];
  dw[2] += fnp_1 * c2[1];
  float t0 = 1.0f, t1 = x;
  float u0 = 1.0f, u1 = 2.0f * x;
  for (int k = 2; k <= basis; ++k) {
    const float t2 = 2.0f * x * t1 - t0;
    const float fn0 = (t2 + 1.0f) * 0.5f;
    const float fn = (t2 + 1.0f) * half_fc;
    const float fnp = (k * u1 * 2.0f * offset * inverse) * fc + fn0 * fcp;
    w[0] += fn * c0[k];
    w[1] += fn * c1[k];
    w[2] += fn * c2[k];
    dw[0] += fnp * c0[k];
    dw[1] += fnp * c1[k];
    dw[2] += fnp * c2[k];
    const float u2 = 2.0f * x * u1 - u0;
    u0 = u1;
    u1 = u2;
    t0 = t1;
    t1 = t2;
  }
}

template<class Layout, bool CenterVirial = false, bool FactorCenter = true, int BlockSize = 64>
static __global__ void forces_fused3(
  Layout v, int atom_count, int n, int structural_dim, int types, int basis, Geometry box,
  const int* __restrict__ type, const int* __restrict__ active,
  const double* __restrict__ positions, const double* __restrict__ spins,
  const int* __restrict__ nn, const int* __restrict__ nl, const double* edges, int plane,
  const float* __restrict__ cutoffs, const float* __restrict__ angular,
  const float* __restrict__ parameters, const float* __restrict__ moments,
  const float* __restrict__ fp,
  double* force, double* mforce, double* virial, int virial_mode,
  float* virial_float, float* transfer) {
  static_assert(Layout::channels == 3 && Layout::contracted == 1 && Layout::tile >= 4);
  static_assert(Layout::harmonic_capacity == 9 && Layout::spin_capacity == 10);
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) / Layout::tile;
  const int lane = threadIdx.x % Layout::tile;
  const unsigned mask = __ballot_sync(0xffffffff, i < atom_count);
  if (i >= atom_count) return;

  float center_pull[3] = {};
  double center_force[3] = {};
  double center_virial[CenterVirial ? 9 : 1] = {};
  const float* weights = parameters + types * types * 3 * (basis + 1);
  const float* center = weights + v.path_count * 3;

  constexpr int harmonics = Layout::harmonic_capacity;
  constexpr int spin_components = Layout::spin_capacity;
  constexpr int groups_per_block = BlockSize / Layout::tile;
  constexpr int center_planes = FactorCenter ? 1 : 4;
  constexpr int coeffs_per_ch = center_planes * harmonics + harmonics * (spin_components - 1);
  constexpr int total_coeffs = 3 * coeffs_per_ch;
  constexpr bool kSharedPull = (Layout::component_capacity > 32);
  __shared__ float edge_pull[total_coeffs * groups_per_block];
  __shared__ float pull_smem[kSharedPull ? groups_per_block : 1][kSharedPull ? 3 : 1][kSharedPull ? Layout::component_capacity : 1];
  const int group = threadIdx.x / Layout::tile;

  for (int k = lane; k < total_coeffs; k += Layout::tile) {
    edge_pull[k * groups_per_block + group] = 0.0f;
  }
  __syncwarp(mask);

  // Build all 3 channels' adjoints in parallel across lanes 0, 1, 2.
  if (lane < 3) {
    const int c = lane;
    const int ch_off = c * coeffs_per_ch;
    float s_i[3];
    float pull_reg[kSharedPull ? 1 : Layout::component_capacity] = {};
    float* pull = kSharedPull ? pull_smem[group][c] : pull_reg;
    if constexpr (kSharedPull) {
      for (int m = 0; m < Layout::component_capacity; ++m) pull[m] = 0.0f;
    }
    Value phi_i[Layout::spin_capacity];
    read_spin(n, i, type, active, spins, s_i);
    primitives_at(v, s_i, phi_i);
    #pragma unroll
    for (int k = 0; k < v.sector_count; ++k) {
      const Sector sector = v.sector(k);
      const float derivative =
          2.0f * fp[(structural_dim + sector.norm_column + c) * n + i] / sector.size;
      for (int m = 0; m < sector.size; ++m) {
        pull[sector.offset + m] =
            derivative * moments[(c * v.components + sector.offset + m) * n + i];
      }
      if (sector.scalar_column >= 0) {
        pull[sector.offset] +=
            fp[(structural_dim + sector.scalar_column + c) * n + i];
      }
    }
    #pragma unroll
    for (int t = 0; t < v.center_count; ++t) {
      const Center term = v.center(t);
      const float w_term = pull[term.output] * center[term.weight * 3 + c];
      for (int d = 0; d < 3; ++d) {
        center_pull[d] += w_term * phi_i[term.primitive].derivative[d];
      }
    }
    if (c == 0) {
      int column = structural_dim;
      #pragma unroll
      for (int p = 1; p < v.primitive_count; ++p) {
        if (v.primitive(p).l == 0) {
          const float fp_col = fp[column * n + i];
          for (int d = 0; d < 3; ++d) {
            center_pull[d] += fp_col * phi_i[v.primitive(p).offset].derivative[d];
          }
          ++column;
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < v.term_count; ++t) {
      const Term term = v.term(t);
      const float adjoint =
          pull[term.output] * weights[term.path * 3 + c] * term.coefficient;
      if (term.neighbor) {
        const int k = ch_off + center_planes * harmonics +
            term.geometry * (spin_components - 1) + term.spin - 1;
        edge_pull[k * groups_per_block + group] += adjoint;
      } else {
        edge_pull[(ch_off + term.geometry) * groups_per_block + group] +=
            adjoint * phi_i[term.spin].value;
        if constexpr (FactorCenter) {
          const float geometric =
              moments[(3 * v.components + c * harmonics + term.geometry) * n + i];
          #pragma unroll
          for (int d = 0; d < 3; ++d) {
            center_pull[d] += adjoint * phi_i[term.spin].derivative[d] * geometric;
          }
        } else {
          #pragma unroll
          for (int d = 0; d < 3; ++d) {
            edge_pull[(ch_off + (d + 1) * harmonics + term.geometry) *
                      groups_per_block + group] +=
                adjoint * phi_i[term.spin].derivative[d];
          }
        }
      }
    }
  }
  __syncwarp(mask);

  const float linear = v.harmonic(3).value;
  const float diagonal = v.harmonic(4).value;
  const float difference = v.harmonic(5).value;
  const float cross = v.harmonic(6).value;
  for (int cg = lane; cg < 3 * harmonics; cg += Layout::tile) {
    const int c = cg / harmonics;
    const int g = cg - c * harmonics;
    const int base = c * coeffs_per_ch + center_planes * harmonics + g * (spin_components - 1);
    float a[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      a[k] = edge_pull[(base + k) * groups_per_block + group];
    }
    const float cartesian[9] = {
        linear * a[0], linear * a[1], linear * a[2],
        a[3] + diagonal * a[6] - difference * a[8],
        a[3] - 2.0f * diagonal * a[6],
        a[3] + diagonal * a[6] + difference * a[8],
        cross * a[5], cross * a[4], cross * a[7]};
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      edge_pull[(base + k) * groups_per_block + group] = cartesian[k];
    }
  }
  __syncwarp(mask);

  const bool need_tensor = CenterVirial || virial_mode >= 2 || transfer != nullptr;
  const int type_i = type[i];
  const int nn_i = nn[i];
  for (int neighbor = lane; neighbor < nn_i; neighbor += Layout::tile) {
    const int slot = neighbor * n + i;
    const int j = nl[slot];
    const int type_j = type[j];
    const int pair = type_i * types + type_j;
    float r[3], u[3];
    displacement(n, i, j, slot, box, positions, edges, plane, r);
    const float distance = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    const float cutoff = cutoffs[pair];
    if (!(distance > 1.0e-12f && distance < cutoff)) continue;
    const float rinv = 1.0f / distance;
    u[0] = r[0] * rinv;
    u[1] = r[1] * rinv;
    u[2] = r[2] * rinv;
    Value y[Layout::harmonic_capacity];
    spherical(v, u, y);
    float w[3], dw[3];
    radial_fused3_contracted(basis, pair, cutoff, distance, angular, w, dw);

    const bool j_active = active[type_j] != 0;
    float drad_pull = 0.0f;
    float angular_pull[3] = {};
    float neighbor_pull[3] = {};

    if (j_active) {
      const float s0 = static_cast<float>(spins[j]);
      const float s1 = static_cast<float>(spins[n + j]);
      const float s2 = static_cast<float>(spins[2 * n + j]);
      const float P[9] = {
          s0, s1, s2, s0 * s0, s1 * s1, s2 * s2, s0 * s1, s0 * s2, s1 * s2};
      float wy_a[9] = {};
      #pragma unroll
      for (int g = 0; g < harmonics; ++g) {
        const float e0 = edge_pull[g * groups_per_block + group];
        const float e1 = edge_pull[(coeffs_per_ch + g) * groups_per_block + group];
        const float e2 = edge_pull[(2 * coeffs_per_ch + g) * groups_per_block + group];
        float w_val = w[0] * e0 + w[1] * e1 + w[2] * e2;
        float d_val = dw[0] * e0 + dw[1] * e1 + dw[2] * e2;
        const float yg = y[g].value;
        const int base0 = center_planes * harmonics + g * 9;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
          const float a0 = edge_pull[(base0 + k) * groups_per_block + group];
          const float a1 = edge_pull[(coeffs_per_ch + base0 + k) * groups_per_block + group];
          const float a2 = edge_pull[(2 * coeffs_per_ch + base0 + k) * groups_per_block + group];
          const float wa = w[0] * a0 + w[1] * a1 + w[2] * a2;
          const float da = dw[0] * a0 + dw[1] * a1 + dw[2] * a2;
          w_val += wa * P[k];
          d_val += da * P[k];
          wy_a[k] += yg * wa;
        }
        drad_pull += d_val * yg;
        angular_pull[0] += w_val * y[g].derivative[0];
        angular_pull[1] += w_val * y[g].derivative[1];
        angular_pull[2] += w_val * y[g].derivative[2];
        if constexpr (!FactorCenter) {
          #pragma unroll
          for (int d = 0; d < 3; ++d) {
            const float cg0 = edge_pull[((d + 1) * harmonics + g) * groups_per_block + group];
            const float cg1 = edge_pull[(coeffs_per_ch + (d + 1) * harmonics + g) * groups_per_block + group];
            const float cg2 = edge_pull[(2 * coeffs_per_ch + (d + 1) * harmonics + g) * groups_per_block + group];
            center_pull[d] += yg * (w[0] * cg0 + w[1] * cg1 + w[2] * cg2);
          }
        }
      }
      neighbor_pull[0] = wy_a[0] + 2.0f * wy_a[3] * s0 + wy_a[6] * s1 + wy_a[7] * s2;
      neighbor_pull[1] = wy_a[1] + 2.0f * wy_a[4] * s1 + wy_a[6] * s0 + wy_a[8] * s2;
      neighbor_pull[2] = wy_a[2] + 2.0f * wy_a[5] * s2 + wy_a[7] * s0 + wy_a[8] * s1;
    } else {
      #pragma unroll
      for (int g = 0; g < harmonics; ++g) {
        const float e0 = edge_pull[g * groups_per_block + group];
        const float e1 = edge_pull[(coeffs_per_ch + g) * groups_per_block + group];
        const float e2 = edge_pull[(2 * coeffs_per_ch + g) * groups_per_block + group];
        const float w_val = w[0] * e0 + w[1] * e1 + w[2] * e2;
        const float d_val = dw[0] * e0 + dw[1] * e1 + dw[2] * e2;
        const float yg = y[g].value;
        drad_pull += d_val * yg;
        angular_pull[0] += w_val * y[g].derivative[0];
        angular_pull[1] += w_val * y[g].derivative[1];
        angular_pull[2] += w_val * y[g].derivative[2];
        if constexpr (!FactorCenter) {
          #pragma unroll
          for (int d = 0; d < 3; ++d) {
            const float cg0 = edge_pull[((d + 1) * harmonics + g) * groups_per_block + group];
            const float cg1 = edge_pull[(coeffs_per_ch + (d + 1) * harmonics + g) * groups_per_block + group];
            const float cg2 = edge_pull[(2 * coeffs_per_ch + (d + 1) * harmonics + g) * groups_per_block + group];
            center_pull[d] += yg * (w[0] * cg0 + w[1] * cg1 + w[2] * cg2);
          }
        }
      }
    }

    const float longitudinal =
        angular_pull[0] * u[0] + angular_pull[1] * u[1] + angular_pull[2] * u[2];
    float grad[3];
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
      grad[d] = drad_pull * u[d] + (angular_pull[d] - longitudinal * u[d]) * rinv;
      center_force[d] += static_cast<double>(grad[d]);
      atomicAdd(force + d * n + j, -static_cast<double>(grad[d]));
      if (j_active) {
        atomicAdd(mforce + d * n + j, -static_cast<double>(neighbor_pull[d]));
      }
    }
    if (need_tensor) {
      #pragma unroll
      for (int a = 0; a < 3; ++a) {
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
          const int raw_to_internal[9] = {0, 3, 4, 6, 1, 5, 7, 8, 2};
          const int k = raw_to_internal[3 * a + b];
          const double value = -static_cast<double>(r[a]) * grad[b];
          if constexpr (CenterVirial) center_virial[k] += value;
          if (virial_mode == 2) atomicAdd(virial + k * n + j, value);
          if (virial_mode == 3) atomicAdd(virial_float + k * n + j, static_cast<float>(value));
          if (transfer && j_active) {
            atomicAdd(transfer + (3 * a + b) * n + j, -r[a] * neighbor_pull[b]);
          }
        }
      }
    }
  }

  #pragma unroll
  for (int d = 0; d < 3; ++d) {
    #pragma unroll
    for (int offset = Layout::tile / 2; offset > 0; offset /= 2) {
      center_pull[d] += __shfl_down_sync(mask, center_pull[d], offset, Layout::tile);
      center_force[d] += __shfl_down_sync(mask, center_force[d], offset, Layout::tile);
    }
  }
  if constexpr (CenterVirial) {
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      #pragma unroll
      for (int offset = Layout::tile / 2; offset > 0; offset /= 2) {
        center_virial[k] += __shfl_down_sync(mask, center_virial[k], offset, Layout::tile);
      }
      if (lane == 0) atomicAdd(virial + k * n + i, center_virial[k]);
    }
  }
  if (lane != 0) return;
  for (int d = 0; d < 3; ++d) atomicAdd(force + d * n + i, center_force[d]);
  if (active[type_i]) {
    for (int d = 0; d < 3; ++d) {
      atomicAdd(mforce + d * n + i, -static_cast<double>(center_pull[d]));
    }
  }
}

// Stable per-component closed-form solid harmonics allow all lanes to evaluate a harmonic.
template<class Layout>
__device__ __forceinline__ Value component_harmonic(Layout, const float* x, int component,
                                                    const int*, const int*) {
  return component_harmonic_fast<Value>(x, component);
}
__device__ __forceinline__ Value component_primitive_fast(
    const float* s, Value harmonic, int component, int exponent) {
  Value y;
  y.value = __shfl_sync(0xffffffff, harmonic.value, component);
  y.derivative[0] = __shfl_sync(0xffffffff, harmonic.derivative[0], component);
  y.derivative[1] = __shfl_sync(0xffffffff, harmonic.derivative[1], component);
  y.derivative[2] = __shfl_sync(0xffffffff, harmonic.derivative[2], component);
  const float s2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
  const float factor = (exponent == 0) ? 1.0f : (exponent == 1 ? s2 : s2 * s2);
  const float grad_factor = (exponent == 0) ? 0.0f : (exponent == 1 ? 2.0f : 4.0f * s2);
  Value result;
  result.value = factor * y.value;
  result.derivative[0] = factor * y.derivative[0] + grad_factor * s[0] * y.value;
  result.derivative[1] = factor * y.derivative[1] + grad_factor * s[1] * y.value;
  result.derivative[2] = factor * y.derivative[2] + grad_factor * s[2] * y.value;
  return result;
}

template<bool NeedDeriv, int MaxChunk = 4>
__device__ __forceinline__ void radial_fused_chunk(
    int basis,
    int pair,
    int channels,
    int c_base,
    int chunk_c,
    float cutoff,
    float distance,
    const float* __restrict__ angular,
    float w[MaxChunk],
    float dw[MaxChunk]) {
  const float inverse = 1.0f / cutoff;
  float fc = 0.0f, fcp = 0.0f;
  if constexpr (NeedDeriv) {
    find_fc_and_fcp(cutoff, inverse, distance, fc, fcp);
  } else {
    fc = find_fc_only(cutoff, inverse, distance);
  }
  const int stride = basis + 1;
  const float* base_ptr = angular + (pair * channels + c_base) * stride;
  #pragma unroll
  for (int k = 0; k < MaxChunk; ++k) {
    if (k < chunk_c) {
      w[k] = fc * base_ptr[k * stride];
      if constexpr (NeedDeriv) dw[k] = fcp * base_ptr[k * stride];
    } else {
      w[k] = 0.0f;
      if constexpr (NeedDeriv) dw[k] = 0.0f;
    }
  }
  if (basis == 0) return;
  const float offset = distance * inverse - 1.0f;
  const float x = 2.0f * offset * offset - 1.0f;
  const float half_fc = 0.5f * fc;
  const float fn0_1 = (x + 1.0f) * 0.5f;
  const float fn_1 = fn0_1 * fc;
  const float fnp_1 = NeedDeriv ? (2.0f * offset * inverse * fc + fn0_1 * fcp) : 0.0f;
  #pragma unroll
  for (int k = 0; k < MaxChunk; ++k) {
    if (k < chunk_c) {
      w[k] += fn_1 * base_ptr[k * stride + 1];
      if constexpr (NeedDeriv) dw[k] += fnp_1 * base_ptr[k * stride + 1];
    }
  }
  float t0 = 1.0f, t1 = x;
  float u0 = 1.0f, u1 = 2.0f * x;
  for (int b = 2; b <= basis; ++b) {
    const float t2 = 2.0f * x * t1 - t0;
    const float fn0 = (t2 + 1.0f) * 0.5f;
    const float fn = (t2 + 1.0f) * half_fc;
    float fnp = 0.0f;
    if constexpr (NeedDeriv) {
      fnp = (b * u1 * 2.0f * offset * inverse) * fc + fn0 * fcp;
      const float u2 = 2.0f * x * u1 - u0;
      u0 = u1;
      u1 = u2;
    }
    #pragma unroll
    for (int k = 0; k < MaxChunk; ++k) {
      if (k < chunk_c) {
        w[k] += fn * base_ptr[k * stride + b];
        if constexpr (NeedDeriv) dw[k] += fnp * base_ptr[k * stride + b];
      }
    }
    t0 = t1;
    t1 = t2;
  }
}

// Each warp contracts a private density for one channel group. Warps that
// share a center also share their compacted edges and harmonic derivatives.
template<class Layout, bool CenterVirial = false, int MaxChunk = 1, int BlockSize = 128, int WarpsPerAtom = 1>
static __global__ void forces_components(
  Layout v, int first_channel, int num_chunks, int atom_count, int n,
  int structural_dim, int types, int basis, Geometry box,
  const int* __restrict__ type, const int* __restrict__ active,
  const double* __restrict__ positions, const double* __restrict__ spins,
  const int* __restrict__ nn, const int* __restrict__ nl, const double* edges, int plane,
  const float* __restrict__ cutoffs, const float* __restrict__ angular,
  const float* __restrict__ parameters, const float* __restrict__ moments,
  const float* __restrict__ fp,
  double* force, double* mforce, double* virial, int virial_mode,
  float* virial_float, float* transfer,
  const int* __restrict__ reverse_index,
  const CompactTerm* __restrict__ rev_terms, bool soc, ProjectionView transpose) {
  constexpr bool kShare = WarpsPerAtom > 1;
  constexpr int width = 32, groups = BlockSize / width;
  static_assert(!kShare || groups == WarpsPerAtom);
  constexpr int radial_width = MaxChunk * WarpsPerAtom;
  constexpr int harmonics = Layout::harmonic_capacity, spin_capacity = Layout::spin_capacity;
  constexpr int kMaxL = harmonics_to_max_l<harmonics>();
  constexpr int kSpinCapMaxL = spin_capacity_to_max_l<spin_capacity>();
  constexpr int kMaxSpinL = (kMaxL < kSpinCapMaxL) ? kMaxL : kSpinCapMaxL;
  static_assert(
      (kMaxSpinL + 1) * (kMaxSpinL + 1) + spin_rank_padding(kMaxSpinL) <= spin_capacity,
      "spin harmonic buffer too small for kMaxSpinL");
  constexpr int E = 4;
  constexpr int B = kShare ? E : 16;
  // At L=2 the compact term list is cheaper to traverse once for all channels.
  constexpr bool kSharedPull = kMaxL == 2;
  constexpr int kPullSlots = kSharedPull ? MaxChunk : 1;
  // The wide, uncontracted component layout is used only without SOC.
  constexpr bool can_pair = !kSharedPull &&
      Layout::component_capacity != static_cast<int>(WideLayout::component_capacity);
  struct State {
    // Odd pitch keeps both row and column reads bank-conflict free.
    float density[MaxChunk][spin_capacity][harmonics | 1];
    union {
      struct {
        Value center[spin_capacity];
        float projected[can_pair ? spin_capacity : 1][harmonics];
        float pull[kPullSlots][Layout::component_capacity];
      } setup;
      struct {
        alignas(16) Value y[E][harmonics];
        Value phi[E][spin_capacity];
        int valid_j[B];
        int valid_act[B];
        float r[B][3];
        float u[B][3];
        float rinv[B];
        float w[B][radial_width];
        float dw[B][radial_width];
        float sj[B][3];
      } run;
    };
  };
  __shared__ State states[groups];
  __shared__ int counts[WarpsPerAtom];
  const int warp = threadIdx.x / width;
  const int lane = threadIdx.x % width;
  const int work = (blockIdx.x * blockDim.x + threadIdx.x) / width;
  const int i = kShare ? blockIdx.x : work / num_chunks;
  const int chunk_id = kShare ? warp : work % num_chunks;
  if (i >= atom_count) return;
  const int c_base = first_channel + chunk_id * MaxChunk;
  constexpr unsigned mask = 0xffffffff;
  State& state = states[warp];
  const int geometry_count = (v.lmax + 1) * (v.lmax + 1);
  const float* weights = parameters + types * types * v.channels * (basis + 1);
  const float* center = weights + v.path_count * v.channels;
  const int type_i = type[i];
  const int nn_i = nn[i];

  const bool center_active = active[type_i] != 0;
  if (lane == 0) {
    if (center_active) {
      float si[3];
      read_spin(n, i, type, active, spins, si);
      spherical_with_deriv_fast<kMaxSpinL>(si, state.setup.center, true);
      expand_primitives_inplace(v, si, state.setup.center);
    } else {
      state.setup.center[0] = {1.0f, {0.0f, 0.0f, 0.0f}};
    }
  }
  __syncwarp(mask);

  float center_value[MaxChunk] = {};
  float center_gradient[MaxChunk][3] = {};
  float geometry_sum[MaxChunk] = {};
  float center_pull[3] = {};

  // The constant is first in each geometry group and is the only surviving term at an inactive site.
  const int center_begin = lane < geometry_count ? reverse_index[lane] : 0;
  const int center_end = center_active && lane < geometry_count ? reverse_index[lane + 1] : center_begin + 1;
  const int nb_start = reverse_index[geometry_count];
  const int nb_end = reverse_index[geometry_count + v.spin_components];

  if constexpr (kSharedPull) {
    // Only the compact SOC scatter has multiple writers per density entry.
    const int clear_count = soc ? v.spin_components * geometry_count : 0;
    for (int ck = 0; ck < MaxChunk; ++ck) {
      const int c = c_base + ck;
      for (int k = 0; k < v.sector_count; ++k) {
        const Sector sector = v.sector(k);
        const float derivative = 2.0f * fp[(structural_dim + sector.norm_column + c) * n + i] / sector.size;
        for (int m = lane; m < sector.size; m += width)
          state.setup.pull[ck][sector.offset + m] = derivative * moments[(c * v.components + sector.offset + m) * n + i];
        if (lane == 0 && sector.scalar_column >= 0)
          state.setup.pull[ck][sector.offset] += fp[(structural_dim + sector.scalar_column + c) * n + i];
      }
      for (int idx = lane; idx < clear_count; idx += width) {
        state.density[ck][idx / geometry_count][idx % geometry_count] = 0.0f;
      }
    }
    __syncwarp(mask);
    if (lane < geometry_count) {
      for (int k = center_begin; k < center_end; ++k) {
        const CompactTerm ct = rev_terms[k];
        const int spin = static_cast<int>((ct.packed >> 5) & 0x3fu);
        const int out = static_cast<int>((ct.packed >> 12) & 0x3ffu);
        const int path = static_cast<int>((ct.packed >> 22) & 0x3ffu);
        const Value cs = state.setup.center[spin];
        #pragma unroll
        for (int ck = 0; ck < MaxChunk; ++ck) {
          const float adjoint = state.setup.pull[ck][out] *
              weights[path * v.channels + (c_base + ck)] * ct.coefficient;
          center_value[ck] += adjoint * cs.value;
          center_gradient[ck][0] += adjoint * cs.derivative[0];
          center_gradient[ck][1] += adjoint * cs.derivative[1];
          center_gradient[ck][2] += adjoint * cs.derivative[2];
        }
      }
    }
    for (int k = nb_start + lane; k < nb_end; k += width) {
      const CompactTerm ct = rev_terms[k];
      const int geom = static_cast<int>(ct.packed & 0x1fu);
      const int spin = static_cast<int>((ct.packed >> 5) & 0x3fu);
      const int out = static_cast<int>((ct.packed >> 12) & 0x3ffu);
      const int path = static_cast<int>((ct.packed >> 22) & 0x3ffu);
      #pragma unroll
      for (int ck = 0; ck < MaxChunk; ++ck) {
        const float adjoint = state.setup.pull[ck][out] *
            weights[path * v.channels + (c_base + ck)] * ct.coefficient;
        if (soc) atomicAdd(&state.density[ck][spin][geom], adjoint);
        else state.density[ck][spin][geom] = adjoint;
      }
    }
    if (lane == 0 && center_active) {
      for (int ck = 0; ck < MaxChunk; ++ck) {
        const int c = c_base + ck;
        for (int k = 0; k < v.center_count; ++k) {
          const Center term = v.center(k);
          const float wt = state.setup.pull[ck][term.output] * center[term.weight * v.channels + c];
          center_pull[0] += wt * state.setup.center[term.primitive].derivative[0];
          center_pull[1] += wt * state.setup.center[term.primitive].derivative[1];
          center_pull[2] += wt * state.setup.center[term.primitive].derivative[2];
        }
        if (c == 0) {
          int column = structural_dim;
          for (int p = 1; p < v.primitive_count; ++p)
            if (v.primitive(p).l == 0) {
              const float fpc = fp[column * n + i];
              const int off = v.primitive(p).offset;
              center_pull[0] += fpc * state.setup.center[off].derivative[0];
              center_pull[1] += fpc * state.setup.center[off].derivative[1];
              center_pull[2] += fpc * state.setup.center[off].derivative[2];
              ++column;
            }
        }
      }
    }
    __syncwarp(mask);
  } else {
    #pragma unroll
    for (int ck = 0; ck < MaxChunk; ++ck) {
      const int c = c_base + ck;
      for (int k = 0; k < v.sector_count; ++k) {
        const Sector sector = v.sector(k);
        const float derivative = 2.0f * fp[(structural_dim + sector.norm_column + c) * n + i] / sector.size;
        for (int m = lane; m < sector.size; m += width)
          state.setup.pull[0][sector.offset + m] = derivative * moments[(c * v.components + sector.offset + m) * n + i];
        if (lane == 0 && sector.scalar_column >= 0)
          state.setup.pull[0][sector.offset] += fp[(structural_dim + sector.scalar_column + c) * n + i];
      }
      __syncwarp(mask);
      if (can_pair && soc) {
        // Both sites share the same CG matrix. Reduce each transposed row once for both.
        for (int r = lane; r < geometry_count * v.spin_components; r += width) {
          const ProjectionRow row = transpose.rows[r];
          float local = 0.0f, neighbor = 0.0f;
          for (int k = 0; k < row.count; ++k) {
            const int index = row.begin + (k * v.channels + c) * width;
            const ProjectionTerm term = transpose.terms[index];
            const float adjoint = state.setup.pull[0][term.input];
            local += adjoint * term.weight;
            neighbor += adjoint * transpose.neighbor_weights[index];
          }
          const int geom = row.output / v.spin_components;
          const int spin = row.output % v.spin_components;
          state.setup.projected[spin][geom] = local;
          state.density[ck][spin][geom] = neighbor;
        }
        __syncwarp(mask);
        if (lane < geometry_count) {
          const int count = center_active ? v.spin_components : 1;
          for (int a = 0; a < count; ++a) {
            const float adjoint = state.setup.projected[a][lane];
            const Value cs = state.setup.center[a];
            center_value[ck] += adjoint * cs.value;
            for (int d = 0; d < 3; ++d)
              center_gradient[ck][d] += adjoint * cs.derivative[d];
          }
        }
      } else {
        if (lane < geometry_count) {
          float cv = 0.0f, cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f;
          for (int k = center_begin; k < center_end; ++k) {
            const CompactTerm ct = rev_terms[k];
            const int spin = static_cast<int>((ct.packed >> 5) & 0x3fu);
            const int out = static_cast<int>((ct.packed >> 12) & 0x3ffu);
            const int path = static_cast<int>((ct.packed >> 22) & 0x3ffu);
            const float adjoint = state.setup.pull[0][out] *
                weights[path * v.channels + c] * ct.coefficient;
            const Value cs = state.setup.center[spin];
            cv += adjoint * cs.value;
            cg0 += adjoint * cs.derivative[0];
            cg1 += adjoint * cs.derivative[1];
            cg2 += adjoint * cs.derivative[2];
          }
          center_value[ck] = cv;
          center_gradient[ck][0] = cg0;
          center_gradient[ck][1] = cg1;
          center_gradient[ck][2] = cg2;
        }
        for (int k = nb_start + lane; k < nb_end; k += width) {
          const CompactTerm ct = rev_terms[k];
          const int geom = static_cast<int>(ct.packed & 0x1fu);
          const int spin = static_cast<int>((ct.packed >> 5) & 0x3fu);
          const int out = static_cast<int>((ct.packed >> 12) & 0x3ffu);
          const int path = static_cast<int>((ct.packed >> 22) & 0x3ffu);
          const float adjoint = state.setup.pull[0][out] *
              weights[path * v.channels + c] * ct.coefficient;
          state.density[ck][spin][geom] = adjoint;
        }
      }
      if (lane == 0 && center_active) {
        for (int k = 0; k < v.center_count; ++k) {
          const Center term = v.center(k);
          const float wt = state.setup.pull[0][term.output] * center[term.weight * v.channels + c];
          center_pull[0] += wt * state.setup.center[term.primitive].derivative[0];
          center_pull[1] += wt * state.setup.center[term.primitive].derivative[1];
          center_pull[2] += wt * state.setup.center[term.primitive].derivative[2];
        }
        if (c == 0) {
          int column = structural_dim;
          for (int p = 1; p < v.primitive_count; ++p)
            if (v.primitive(p).l == 0) {
              const float fpc = fp[column * n + i];
              const int off = v.primitive(p).offset;
              center_pull[0] += fpc * state.setup.center[off].derivative[0];
              center_pull[1] += fpc * state.setup.center[off].derivative[1];
              center_pull[2] += fpc * state.setup.center[off].derivative[2];
              ++column;
            }
        }
      }
      __syncwarp(mask);
    }
  }
  double center_force[3] = {}, center_virial[CenterVirial ? 9 : 1] = {};
  const bool need_tensor = CenterVirial || virial_mode >= 2 || transfer != nullptr;

  static_assert(E <= width && (E & (E - 1)) == 0);
  // Only the warp that prepared the edge projects and writes its total.
  __shared__ float partial[groups][WarpsPerAtom][E][7];
  const auto write_edge = [&](const auto& tile, int e, float drad_pull,
                              const float* angular_pull, const float* neighbor_pull) {
    const int j = tile.valid_j[e];
    const bool j_active = tile.valid_act[e] != 0;
    const float rinv = tile.rinv[e];
    const float unit[3] = {tile.u[e][0], tile.u[e][1], tile.u[e][2]};
    const float longitudinal =
        angular_pull[0] * unit[0] + angular_pull[1] * unit[1] + angular_pull[2] * unit[2];
    float grad[3];
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
      grad[d] = drad_pull * unit[d] + (angular_pull[d] - longitudinal * unit[d]) * rinv;
      center_force[d] += static_cast<double>(grad[d]);
      atomicAdd(force + d * n + j, -static_cast<double>(grad[d]));
      if (j_active) atomicAdd(mforce + d * n + j, -static_cast<double>(neighbor_pull[d]));
    }
    if (need_tensor) {
      const float r_loc[3] = {tile.r[e][0], tile.r[e][1], tile.r[e][2]};
      #pragma unroll
      for (int a = 0; a < 3; ++a)
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
          const int raw_to_internal[9] = {0, 3, 4, 6, 1, 5, 7, 8, 2};
          const int k = raw_to_internal[3 * a + b];
          const double value = -static_cast<double>(r_loc[a]) * grad[b];
          if constexpr (CenterVirial) center_virial[k] += value;
          if (virial_mode == 2) atomicAdd(virial + k * n + j, value);
          if (virial_mode == 3) atomicAdd(virial_float + k * n + j, static_cast<float>(value));
          if (transfer && j_active)
            atomicAdd(transfer + (3 * a + b) * n + j, -r_loc[a] * neighbor_pull[b]);
        }
    }
  };

  // Each warp builds a disjoint edge tile for all channel groups of this center.
  for (int start = 0; start < nn_i; start += B * WarpsPerAtom) {
    const int base = start + (kShare ? warp * B : 0);
    const int chunk = (base + B <= nn_i) ? B : (nn_i - base);
    bool is_valid = false;
    int j_edge = 0, j_act = 0;
    float r_e[3] = {}, u_e[3] = {}, rinv_e = 0.0f;
    float w_e[radial_width] = {}, dw_e[radial_width] = {}, sj_e[3] = {};
    if (lane < chunk) {
      const int slot = (base + lane) * n + i;
      j_edge = nl[slot];
      const int type_j = type[j_edge];
      const int pair = type_i * types + type_j;
      displacement(n, i, j_edge, slot, box, positions, edges, plane, r_e);
      const float distance = sqrtf(r_e[0] * r_e[0] + r_e[1] * r_e[1] + r_e[2] * r_e[2]);
      const float cutoff = cutoffs[pair];
      if (distance > 1.0e-12f && distance < cutoff) {
        is_valid = true;
        rinv_e = 1.0f / distance;
        u_e[0] = r_e[0] * rinv_e;
        u_e[1] = r_e[1] * rinv_e;
        u_e[2] = r_e[2] * rinv_e;
        radial_fused_chunk<true, radial_width>(
            basis, pair, v.channels, kShare ? first_channel : c_base, radial_width,
            cutoff, distance, angular, w_e, dw_e);
        j_act = active[type_j] != 0 ? 1 : 0;
        if (j_act) {
          sj_e[0] = static_cast<float>(spins[j_edge]);
          sj_e[1] = static_cast<float>(spins[n + j_edge]);
          sj_e[2] = static_cast<float>(spins[2 * n + j_edge]);
        }
      }
    }
    const unsigned valid_bits = __ballot_sync(mask, is_valid);
    const int valid_count = __popc(valid_bits);
    if (is_valid) {
      const int out = __popc(valid_bits & ((1u << lane) - 1u));
      state.run.valid_j[out] = j_edge;
      state.run.valid_act[out] = j_act;
      state.run.r[out][0] = r_e[0]; state.run.r[out][1] = r_e[1]; state.run.r[out][2] = r_e[2];
      state.run.u[out][0] = u_e[0]; state.run.u[out][1] = u_e[1]; state.run.u[out][2] = u_e[2];
      state.run.rinv[out] = rinv_e;
      #pragma unroll
      for (int ck = 0; ck < radial_width; ++ck) {
        state.run.w[out][ck] = w_e[ck];
        state.run.dw[out][ck] = dw_e[ck];
      }
      if (j_act) {
        state.run.sj[out][0] = sj_e[0];
        state.run.sj[out][1] = sj_e[1];
        state.run.sj[out][2] = sj_e[2];
      }
    }
    __syncwarp(mask);

    // Empty tiles also participate in both block barriers.
    if (kShare && lane == 0) counts[warp] = valid_count;
    for (int e0 = 0; e0 < (kShare ? E : valid_count); e0 += E) {
      const int sub = (e0 + E <= valid_count) ? E : (valid_count - e0);
      const bool do_y = lane < sub;
      const bool do_phi =
          (lane >= E && lane < E + sub) && (state.run.valid_act[e0 + (lane - E)] != 0);
      if constexpr (kMaxSpinL == kMaxL) {
        if (do_y || do_phi) {
          const int id = do_y ? lane : (lane - E);
          const float* vec = do_y ? state.run.u[e0 + id] : state.run.sj[e0 + id];
          Value* dst = do_y ? state.run.y[id] : state.run.phi[id];
          spherical_with_deriv_fast<kMaxL>(vec, dst, do_phi);
        }
      } else {
        if (do_y) {
          spherical_with_deriv_fast<kMaxL>(state.run.u[e0 + lane], state.run.y[lane]);
        } else if (do_phi) {
          const int id = lane - E;
          spherical_with_deriv_fast<kMaxSpinL>(state.run.sj[e0 + id], state.run.phi[id], true);
        }
      }
      if (do_phi) {
        const int id = lane - E;
        expand_primitives_inplace(v, state.run.sj[e0 + id], state.run.phi[id]);
      }
      if constexpr (kShare) {
        __syncthreads();
      } else {
        __syncwarp(mask);
      }

      #pragma unroll 1
      for (int source = 0; source < WarpsPerAtom; ++source) {
        const auto& tile = states[kShare ? source : warp].run;
        const int edges_in_tile = kShare ? counts[source] : sub;
        for (int se = 0; se < edges_in_tile; ++se) {
          const int e = e0 + se;
          const bool j_active = tile.valid_act[e] != 0;
          float w[MaxChunk], dw[MaxChunk];
          #pragma unroll
          for (int ck = 0; ck < MaxChunk; ++ck) {
            w[ck] = tile.w[e][(kShare ? warp * MaxChunk : 0) + ck];
            dw[ck] = tile.dw[e][(kShare ? warp * MaxChunk : 0) + ck];
          }
          // Split off the linear terms only when spin rows must fit in one warp.
          constexpr bool spin_rows = spin_capacity - 4 > harmonics;
          constexpr int first = spin_rows ? 4 : 1;
          float drad_pull = 0.0f, angular_pull[3] = {}, neighbor_pull[3] = {};
          if (lane < geometry_count) {
            const Value y = tile.y[se][lane];
            float w_cv = 0.0f, dw_cv = 0.0f;
            #pragma unroll
            for (int ck = 0; ck < MaxChunk; ++ck) {
              geometry_sum[ck] += w[ck] * y.value;
              w_cv += w[ck] * center_value[ck];
              dw_cv += dw[ck] * center_value[ck];
            }
            if (spin_rows && j_active) {
              float dot[MaxChunk] = {};
              // The first three spin primitives are linear, with diagonal Jacobian.
              #pragma unroll
              for (int d = 0; d < 3; ++d) {
                const Value phi = tile.phi[se][1 + d];
                float weighted = 0.0f;
                #pragma unroll
                for (int ck = 0; ck < MaxChunk; ++ck) {
                  const float entry = state.density[ck][1 + d][lane];
                  dot[ck] += entry * phi.value;
                  weighted += w[ck] * entry;
                }
                neighbor_pull[d] = weighted * y.value * phi.derivative[d];
              }
              #pragma unroll
              for (int ck = 0; ck < MaxChunk; ++ck) {
                w_cv += w[ck] * dot[ck];
                dw_cv += dw[ck] * dot[ck];
              }
            }
            drad_pull = dw_cv * y.value;
            angular_pull[0] = w_cv * y.derivative[0];
            angular_pull[1] = w_cv * y.derivative[1];
            angular_pull[2] = w_cv * y.derivative[2];
          }
          // Give the larger layout dimension to the warp. A row's derivative
          // is applied once after projecting all columns, in either orientation.
          static_assert(spin_capacity - first <= width && harmonics <= width);
          const int rows = spin_rows ? v.spin_components - first : geometry_count;
          const int cols = spin_rows ? harmonics : v.spin_components - first;
          if (j_active && lane < rows && cols > 0) {
            const Value row = spin_rows ? tile.phi[se][lane + first] : tile.y[se][lane];
            float projected[MaxChunk] = {};
            float gradient[3] = {};
            #pragma unroll 4
            for (int k = 0; k < cols; ++k) {
              const int a = first + (spin_rows ? lane : k);
              const int g = spin_rows ? k : lane;
              const Value col = spin_rows ? tile.y[se][g] : tile.phi[se][a];
              float weighted = 0.0f;
              #pragma unroll
              for (int ck = 0; ck < MaxChunk; ++ck) {
                const float entry = state.density[ck][a][g];
                projected[ck] += entry * col.value;
                weighted += w[ck] * entry;
              }
              #pragma unroll
              for (int d = 0; d < 3; ++d)
                gradient[d] += weighted * col.derivative[d];
            }
            float adjoint = 0.0f, radial = 0.0f;
            #pragma unroll
            for (int ck = 0; ck < MaxChunk; ++ck) {
              adjoint += w[ck] * projected[ck];
              radial += dw[ck] * projected[ck];
            }
            drad_pull += radial * row.value;
            #pragma unroll
            for (int d = 0; d < 3; ++d) {
              (spin_rows ? neighbor_pull : angular_pull)[d] += adjoint * row.derivative[d];
              (spin_rows ? angular_pull : neighbor_pull)[d] += gradient[d] * row.value;
            }
          }
          // Each butterfly halves both the lane group and its component count.
          // Lanes 0, 4, ..., 24 finish the seven original sum trees.
          float sums[8] = {drad_pull, angular_pull[0], angular_pull[1], angular_pull[2],
                           neighbor_pull[0], neighbor_pull[1], neighbor_pull[2], 0.0f};
          #pragma unroll
          for (int half = 4; half; half >>= 1) {
            const int offset = 4 * half;
            const bool upper = (lane & offset) != 0;
            #pragma unroll
            for (int c = 0; c < half; ++c) {
              const float lo = sums[c], hi = sums[c + half];
              sums[c] = (upper ? hi : lo) + __shfl_xor_sync(mask, upper ? lo : hi, offset);
            }
          }
          float sum = sums[0];
          sum += __shfl_down_sync(mask, sum, 2, 4);
          sum += __shfl_down_sync(mask, sum, 1, 4);
          if (lane % 4 == 0 && lane < 28)
            partial[kShare ? source : warp][kShare ? warp : 0][se][lane / 4] = sum;
        }
      }
      if constexpr (kShare) {
        __syncthreads();
      } else {
        __syncwarp(mask);
      }
      if (lane < sub) {
        float total[7] = {};
        #pragma unroll
        for (int w = 0; w < WarpsPerAtom; ++w)
          #pragma unroll
          for (int c = 0; c < 7; ++c)
            total[c] += partial[warp][w][lane][c];
        write_edge(state.run, e0 + lane, total[0], total + 1, total + 4);
      }
      __syncwarp(mask);
    }
  }
  float geometry_pull[3] = {};
  #pragma unroll
  for (int ck = 0; ck < MaxChunk; ++ck) {
    geometry_pull[0] += geometry_sum[ck] * center_gradient[ck][0];
    geometry_pull[1] += geometry_sum[ck] * center_gradient[ck][1];
    geometry_pull[2] += geometry_sum[ck] * center_gradient[ck][2];
  }
  #pragma unroll
  for (int offset = width / 2; offset > 0; offset /= 2)
    for (int d = 0; d < 3; ++d)
      geometry_pull[d] += __shfl_down_sync(mask, geometry_pull[d], offset);
  // The first E lanes now own the center contributions of their edges.
  #pragma unroll
  for (int offset = E / 2; offset; offset /= 2) {
    #pragma unroll
    for (int d = 0; d < 3; ++d)
      center_force[d] += __shfl_down_sync(mask, center_force[d], offset, E);
    if constexpr (CenterVirial) {
      #pragma unroll
      for (int k = 0; k < 9; ++k)
        center_virial[k] += __shfl_down_sync(mask, center_virial[k], offset, E);
    }
  }
  if (lane != 0) return;
  for (int d = 0; d < 3; ++d) {
    atomicAdd(force + d * n + i, center_force[d]);
    if (active[type_i])
      atomicAdd(mforce + d * n + i, -static_cast<double>(center_pull[d] + geometry_pull[d]));
  }
  if constexpr (CenterVirial)
    for (int k = 0; k < 9; ++k) atomicAdd(virial + k * n + i, center_virial[k]);
}

// General L=0 forward kernel: fuses up to 4 channels per chunk, tile=4, zero stack spill.
template<class Layout, int Tile = 4>
static __global__ void descriptors_l0_fused(
  Layout v, int atom_count, int n, int structural_dim, int types, int basis, Geometry box,
  const int* __restrict__ type, const int* __restrict__ active,
  const double* __restrict__ positions, const double* __restrict__ spins,
  const int* __restrict__ nn, const int* __restrict__ nl, const double* edges, int plane,
  const float* __restrict__ cutoffs, const float* __restrict__ angular,
  const float* __restrict__ parameters, float* moments, float* q) {
  const int num_chunks = (v.channels + 3) / 4;
  const int work = (blockIdx.x * blockDim.x + threadIdx.x) / Tile;
  const int lane = threadIdx.x % Tile;
  const int i = work / num_chunks;
  const int chunk_id = work % num_chunks;
  const unsigned mask = __ballot_sync(0xffffffff, i < atom_count);
  if (i >= atom_count) return;
  const int c_base = chunk_id * 4;
  const int chunk_c = (v.channels - c_base) < 4 ? (v.channels - c_base) : 4;

  float dens[4][3] = {};
  const int type_i = type[i];
  const int nn_i = nn[i];
  for (int neighbor = lane; neighbor < nn_i; neighbor += Tile) {
    const int slot = neighbor * n + i;
    const int j = nl[slot];
    const int type_j = type[j];
    const int pair = type_i * types + type_j;
    float r[3];
    displacement(n, i, j, slot, box, positions, edges, plane, r);
    const float distance = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    const float cutoff = cutoffs[pair];
    if (!(distance > 1.0e-12f && distance < cutoff)) continue;
    float w[4], dw[4];
    radial_fused_chunk<false, 4>(basis, pair, v.channels, c_base, chunk_c, cutoff, distance, angular, w, dw);
    const bool j_active = active[type_j] != 0;
    float s2 = 0.0f, s4 = 0.0f;
    if (j_active && v.spin_components > 1) {
      const float sx = static_cast<float>(spins[j]);
      const float sy = static_cast<float>(spins[n + j]);
      const float sz = static_cast<float>(spins[2 * n + j]);
      s2 = sx * sx + sy * sy + sz * sz;
      s4 = s2 * s2;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (k < chunk_c) {
        dens[k][0] += w[k];
        if (j_active && v.spin_components > 1) {
          dens[k][1] += w[k] * s2;
          if (v.spin_components > 2) dens[k][2] += w[k] * s4;
        }
      }
    }
  }
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
      #pragma unroll
      for (int offset = Tile / 2; offset > 0; offset /= 2) {
        dens[k][a] += __shfl_down_sync(mask, dens[k][a], offset, Tile);
      }
    }
  }
  if (lane != 0) return;
  float si[3];
  read_spin(n, i, type, active, spins, si);
  const float si2 = si[0] * si[0] + si[1] * si[1] + si[2] * si[2];
  const float phi_i[3] = {1.0f, si2, si2 * si2};
  const float* weights = parameters + types * types * v.channels * (basis + 1);
  const float* center = weights + v.path_count * v.channels;
  if (c_base == 0) {
    int column = structural_dim;
    for (int p = 1; p < v.primitive_count; ++p) {
      if (v.primitive(p).l == 0) q[(column++) * n + i] = phi_i[v.primitive(p).offset];
    }
  }
  const Sector sector = v.sector(0);
  for (int k = 0; k < chunk_c; ++k) {
    const int c = c_base + k;
    float h0 = 0.0f;
    for (int t = 0; t < v.term_count; ++t) {
      const Term term = v.term(t);
      const float product = term.neighbor ? dens[k][term.spin] : (dens[k][0] * phi_i[term.spin]);
      h0 += weights[term.path * v.channels + c] * term.coefficient * product;
    }
    for (int t = 0; t < v.center_count; ++t) {
      const Center term = v.center(t);
      h0 += center[term.weight * v.channels + c] * phi_i[term.primitive];
    }
    moments[c * n + i] = h0;
    q[(structural_dim + sector.norm_column + c) * n + i] = h0 * h0;
    if (sector.scalar_column >= 0) {
      q[(structural_dim + sector.scalar_column + c) * n + i] = h0;
    }
  }
}

// General L=0 backward kernel: fuses up to 4 channels per chunk, tile=4, zero stack spill.
template<class Layout, bool CenterVirial = false, int Tile = 4>
static __global__ void forces_l0_fused(
  Layout v, int atom_count, int n, int structural_dim, int types, int basis, Geometry box,
  const int* __restrict__ type, const int* __restrict__ active,
  const double* __restrict__ positions, const double* __restrict__ spins,
  const int* __restrict__ nn, const int* __restrict__ nl, const double* edges, int plane,
  const float* __restrict__ cutoffs, const float* __restrict__ angular,
  const float* __restrict__ parameters, const float* __restrict__ moments,
  const float* __restrict__ fp,
  double* force, double* mforce, double* virial, int virial_mode,
  float* virial_float, float* transfer) {
  const int num_chunks = (v.channels + 3) / 4;
  const int work = (blockIdx.x * blockDim.x + threadIdx.x) / Tile;
  const int lane = threadIdx.x % Tile;
  const int i = work / num_chunks;
  const int chunk_id = work % num_chunks;
  const unsigned mask = __ballot_sync(0xffffffff, i < atom_count);
  if (i >= atom_count) return;
  const int c_base = chunk_id * 4;
  const int chunk_c = (v.channels - c_base) < 4 ? (v.channels - c_base) : 4;
  const float* weights = parameters + types * types * v.channels * (basis + 1);
  const float* center = weights + v.path_count * v.channels;

  float dp[4][3] = {};
  float cg[4][3] = {};
  float center_pull[3] = {};
  double center_force[3] = {};
  double center_virial[CenterVirial ? 9 : 1] = {};

  if (lane == 0) {
    float si[3];
    read_spin(n, i, type, active, spins, si);
    const float si2 = si[0] * si[0] + si[1] * si[1] + si[2] * si[2];
    const float phi_val[3] = {1.0f, si2, si2 * si2};
    const float phi_der[3][3] = {
        {0.0f, 0.0f, 0.0f},
        {2.0f * si[0], 2.0f * si[1], 2.0f * si[2]},
        {4.0f * si2 * si[0], 4.0f * si2 * si[1], 4.0f * si2 * si[2]}};
    const Sector sector = v.sector(0);
    if (c_base == 0) {
      int column = structural_dim;
      for (int p = 1; p < v.primitive_count; ++p) {
        if (v.primitive(p).l == 0) {
          const float fpc = fp[column * n + i];
          const int off = v.primitive(p).offset;
          for (int d = 0; d < 3; ++d) center_pull[d] += fpc * phi_der[off][d];
          ++column;
        }
      }
    }
    for (int k = 0; k < chunk_c; ++k) {
      const int c = c_base + k;
      float pull0 = 2.0f * fp[(structural_dim + sector.norm_column + c) * n + i] * moments[c * n + i];
      if (sector.scalar_column >= 0) {
        pull0 += fp[(structural_dim + sector.scalar_column + c) * n + i];
      }
      for (int t = 0; t < v.center_count; ++t) {
        const Center term = v.center(t);
        const float wt = pull0 * center[term.weight * v.channels + c];
        for (int d = 0; d < 3; ++d) center_pull[d] += wt * phi_der[term.primitive][d];
      }
      for (int t = 0; t < v.term_count; ++t) {
        const Term term = v.term(t);
        const float adjoint = pull0 * weights[term.path * v.channels + c] * term.coefficient;
        if (term.neighbor) {
          dp[k][term.spin] += adjoint;
        } else {
          dp[k][0] += adjoint * phi_val[term.spin];
          for (int d = 0; d < 3; ++d) cg[k][d] += adjoint * phi_der[term.spin][d];
        }
      }
    }
  }
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
      dp[k][a] = __shfl_sync(mask, dp[k][a], 0, Tile);
      cg[k][a] = __shfl_sync(mask, cg[k][a], 0, Tile);
    }
  }

  const bool need_tensor = CenterVirial || virial_mode >= 2 || transfer != nullptr;
  const int type_i = type[i];
  const int nn_i = nn[i];
  for (int neighbor = lane; neighbor < nn_i; neighbor += Tile) {
    const int slot = neighbor * n + i;
    const int j = nl[slot];
    const int type_j = type[j];
    const int pair = type_i * types + type_j;
    float r[3];
    displacement(n, i, j, slot, box, positions, edges, plane, r);
    const float distance = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    const float cutoff = cutoffs[pair];
    if (!(distance > 1.0e-12f && distance < cutoff)) continue;
    const float rinv = 1.0f / distance;
    const float ux = r[0] * rinv, uy = r[1] * rinv, uz = r[2] * rinv;
    float w[4], dw[4];
    radial_fused_chunk<true, 4>(basis, pair, v.channels, c_base, chunk_c, cutoff, distance, angular, w, dw);
    const bool j_active = active[type_j] != 0;
    float drad_pull = 0.0f;
    float neighbor_pull[3] = {};
    float sx = 0.0f, sy = 0.0f, sz = 0.0f, s2 = 0.0f, s4 = 0.0f;
    if (j_active && v.spin_components > 1) {
      sx = static_cast<float>(spins[j]);
      sy = static_cast<float>(spins[n + j]);
      sz = static_cast<float>(spins[2 * n + j]);
      s2 = sx * sx + sy * sy + sz * sz;
      s4 = s2 * s2;
    }
    float w_sp1 = 0.0f, w_sp2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (k < chunk_c) {
        float val = dp[k][0];
        if (j_active && v.spin_components > 1) {
          val += dp[k][1] * s2;
          w_sp1 += w[k] * dp[k][1];
          if (v.spin_components > 2) {
            val += dp[k][2] * s4;
            w_sp2 += w[k] * dp[k][2];
          }
        }
        drad_pull += dw[k] * val;
        center_pull[0] += w[k] * cg[k][0];
        center_pull[1] += w[k] * cg[k][1];
        center_pull[2] += w[k] * cg[k][2];
      }
    }
    const float grad[3] = {drad_pull * ux, drad_pull * uy, drad_pull * uz};
    if (j_active && v.spin_components > 1) {
      const float sp_scale = 2.0f * w_sp1 + 4.0f * s2 * w_sp2;
      neighbor_pull[0] = sp_scale * sx;
      neighbor_pull[1] = sp_scale * sy;
      neighbor_pull[2] = sp_scale * sz;
    }
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
      center_force[d] += static_cast<double>(grad[d]);
      atomicAdd(force + d * n + j, -static_cast<double>(grad[d]));
      if (j_active && v.spin_components > 1) {
        atomicAdd(mforce + d * n + j, -static_cast<double>(neighbor_pull[d]));
      }
    }
    if (need_tensor) {
      #pragma unroll
      for (int a = 0; a < 3; ++a)
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
          const int raw_to_internal[9] = {0, 3, 4, 6, 1, 5, 7, 8, 2};
          const int kk = raw_to_internal[3 * a + b];
          const double value = -static_cast<double>(r[a]) * grad[b];
          if constexpr (CenterVirial) center_virial[kk] += value;
          if (virial_mode == 2) atomicAdd(virial + kk * n + j, value);
          if (virial_mode == 3) atomicAdd(virial_float + kk * n + j, static_cast<float>(value));
          if (transfer && j_active) atomicAdd(transfer + (3 * a + b) * n + j, -r[a] * neighbor_pull[b]);
        }
    }
  }
  #pragma unroll
  for (int d = 0; d < 3; ++d) {
    #pragma unroll
    for (int offset = Tile / 2; offset > 0; offset /= 2) {
      center_pull[d] += __shfl_down_sync(mask, center_pull[d], offset, Tile);
      center_force[d] += __shfl_down_sync(mask, center_force[d], offset, Tile);
    }
  }
  if constexpr (CenterVirial) {
    #pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      #pragma unroll
      for (int offset = Tile / 2; offset > 0; offset /= 2)
        center_virial[kk] += __shfl_down_sync(mask, center_virial[kk], offset, Tile);
      if (lane == 0) atomicAdd(virial + kk * n + i, center_virial[kk]);
    }
  }
  if (lane != 0) return;
  for (int d = 0; d < 3; ++d) atomicAdd(force + d * n + i, center_force[d]);
  if (active[type_i]) {
    for (int d = 0; d < 3; ++d) atomicAdd(mforce + d * n + i, -static_cast<double>(center_pull[d]));
  }
}

// Closed-form L=1 spin primitives for all S=1..4 (up to 9 components):
// {1, c1*sx, c1*sy, c1*sz, s2, c1*s2*sx, c1*s2*sy, c1*s2*sz, s4}.
__device__ __forceinline__ void l1_spin_primitives(
    const float s[3], float val[9], float der[9][3]) {
  constexpr float c1 = 1.7320508075688772f;
  const float sx = s[0], sy = s[1], sz = s[2];
  const float s2 = sx * sx + sy * sy + sz * sz;
  val[0] = 1.0f;
  val[1] = c1 * sx;
  val[2] = c1 * sy;
  val[3] = c1 * sz;
  val[4] = s2;
  val[5] = c1 * s2 * sx;
  val[6] = c1 * s2 * sy;
  val[7] = c1 * s2 * sz;
  val[8] = s2 * s2;
  der[0][0] = 0.0f; der[0][1] = 0.0f; der[0][2] = 0.0f;
  der[1][0] = c1;   der[1][1] = 0.0f; der[1][2] = 0.0f;
  der[2][0] = 0.0f; der[2][1] = c1;   der[2][2] = 0.0f;
  der[3][0] = 0.0f; der[3][1] = 0.0f; der[3][2] = c1;
  der[4][0] = 2.0f * sx; der[4][1] = 2.0f * sy; der[4][2] = 2.0f * sz;
  der[5][0] = c1 * (s2 + 2.0f * sx * sx); der[5][1] = 2.0f * c1 * sx * sy; der[5][2] = 2.0f * c1 * sx * sz;
  der[6][0] = 2.0f * c1 * sy * sx; der[6][1] = c1 * (s2 + 2.0f * sy * sy); der[6][2] = 2.0f * c1 * sy * sz;
  der[7][0] = 2.0f * c1 * sz * sx; der[7][1] = 2.0f * c1 * sz * sy; der[7][2] = c1 * (s2 + 2.0f * sz * sz);
  const float s4c = 4.0f * s2;
  der[8][0] = s4c * sx; der[8][1] = s4c * sy; der[8][2] = s4c * sz;
}

// General L=1 forward kernel: closed-form spin scalars, tile=4, SMEM output buffer, zero stack spill.
template<class Layout, int Tile = 4>
static __global__ void descriptors_l1_tiled(
  Layout v, int atom_count, int n, int structural_dim, int types, int basis, Geometry box,
  const int* __restrict__ type, const int* __restrict__ active,
  const double* __restrict__ positions, const double* __restrict__ spins,
  const int* __restrict__ nn, const int* __restrict__ nl, const double* edges, int plane,
  const float* __restrict__ cutoffs, const float* __restrict__ angular,
  const float* __restrict__ parameters, float* moments, float* q) {
  constexpr int groups = 128 / Tile;
  __shared__ float smem_dens[groups][4][9];
  __shared__ float smem_h[groups][16];
  __shared__ float smem_phi_i[groups][9];

  const int work = (blockIdx.x * blockDim.x + threadIdx.x) / Tile;
  const int lane = threadIdx.x % Tile;
  const int group = threadIdx.x / Tile;
  const int i = work / v.channels, c = work % v.channels;
  const unsigned mask = __ballot_sync(0xffffffff, i < atom_count);
  if (i >= atom_count) return;

  constexpr float c1 = 1.7320508075688772f;
  float dens[4][9] = {};
  const int type_i = type[i];
  const int nn_i = nn[i];
  for (int neighbor = lane; neighbor < nn_i; neighbor += Tile) {
    const int slot = neighbor * n + i;
    const int j = nl[slot];
    const int type_j = type[j];
    const int pair = type_i * types + type_j;
    float r[3], u[3];
    displacement(n, i, j, slot, box, positions, edges, plane, r);
    const float distance = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    const float cutoff = cutoffs[pair];
    if (!(distance > 1.0e-12f && distance < cutoff)) continue;
    const float rinv = 1.0f / distance;
    u[0] = r[0] * rinv; u[1] = r[1] * rinv; u[2] = r[2] * rinv;
    float weight = 0.0f, derivative = 0.0f;
    radial<Layout, false>(v, slot, plane, c, v.channels, basis, pair, cutoff, distance, angular, parameters, weight, derivative);
    const float wy0 = weight;
    const float wy1 = weight * (c1 * u[0]);
    const float wy2 = weight * (c1 * u[1]);
    const float wy3 = weight * (c1 * u[2]);
    dens[0][0] += wy0; dens[1][0] += wy1; dens[2][0] += wy2; dens[3][0] += wy3;
    if (active[type_j] != 0) {
      const float sx = static_cast<float>(spins[j]);
      const float sy = static_cast<float>(spins[n + j]);
      const float sz = static_cast<float>(spins[2 * n + j]);
      const float s2 = sx * sx + sy * sy + sz * sz;
      const float p1 = c1 * sx, p2 = c1 * sy, p3 = c1 * sz;
      const float p4 = s2;
      const float p5 = p1 * s2, p6 = p2 * s2, p7 = p3 * s2;
      const float p8 = s2 * s2;
      const float wy[4] = {wy0, wy1, wy2, wy3};
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        dens[g][1] += wy[g] * p1;
        dens[g][2] += wy[g] * p2;
        dens[g][3] += wy[g] * p3;
        dens[g][4] += wy[g] * p4;
        dens[g][5] += wy[g] * p5;
        dens[g][6] += wy[g] * p6;
        dens[g][7] += wy[g] * p7;
        dens[g][8] += wy[g] * p8;
      }
    }
  }
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    #pragma unroll
    for (int a = 0; a < 9; ++a) {
      #pragma unroll
      for (int offset = Tile / 2; offset > 0; offset /= 2) {
        dens[g][a] += __shfl_down_sync(mask, dens[g][a], offset, Tile);
      }
    }
  }
  if (lane != 0) return;
  #pragma unroll
  for (int g = 0; g < 4; ++g)
    #pragma unroll
    for (int a = 0; a < 9; ++a)
      smem_dens[group][g][a] = dens[g][a];
  float si[3];
  read_spin(n, i, type, active, spins, si);
  const float si2 = si[0] * si[0] + si[1] * si[1] + si[2] * si[2];
  smem_phi_i[group][0] = 1.0f;
  smem_phi_i[group][1] = c1 * si[0];
  smem_phi_i[group][2] = c1 * si[1];
  smem_phi_i[group][3] = c1 * si[2];
  smem_phi_i[group][4] = si2;
  smem_phi_i[group][5] = c1 * si2 * si[0];
  smem_phi_i[group][6] = c1 * si2 * si[1];
  smem_phi_i[group][7] = c1 * si2 * si[2];
  smem_phi_i[group][8] = si2 * si2;
  #pragma unroll
  for (int m = 0; m < 16; ++m) smem_h[group][m] = 0.0f;
  const float* weights = parameters + types * types * v.channels * (basis + 1);
  const float* center = weights + v.path_count * v.channels;
  for (int t = 0; t < v.term_count; ++t) {
    const Term term = v.term(t);
    const float product = term.neighbor
        ? smem_dens[group][term.geometry][term.spin]
        : smem_dens[group][term.geometry][0] * smem_phi_i[group][term.spin];
    smem_h[group][term.output] += weights[term.path * v.channels + c] * term.coefficient * product;
  }
  for (int t = 0; t < v.center_count; ++t) {
    const Center term = v.center(t);
    smem_h[group][term.output] += center[term.weight * v.channels + c] * smem_phi_i[group][term.primitive];
  }
  for (int m = 0; m < v.components; ++m) moments[(c * v.components + m) * n + i] = smem_h[group][m];
  if (c == 0) {
    int column = structural_dim;
    for (int p = 1; p < v.primitive_count; ++p)
      if (v.primitive(p).l == 0) q[(column++) * n + i] = smem_phi_i[group][v.primitive(p).offset];
  }
  for (int k = 0; k < v.sector_count; ++k) {
    const Sector sector = v.sector(k);
    float norm = 0.0f;
    for (int m = 0; m < sector.size; ++m) {
      const float hm = smem_h[group][sector.offset + m];
      norm += hm * hm;
    }
    q[(structural_dim + sector.norm_column + c) * n + i] = norm / sector.size;
    if (sector.scalar_column >= 0)
      q[(structural_dim + sector.scalar_column + c) * n + i] = smem_h[group][sector.offset];
  }
}

// General L=1 backward kernel: fuses up to 4 channels in SMEM, tile=8, closed-form
// 8-scalar spin polynomial, hoisted center_grad (zero per-edge center_grad reads), zero stack spill.
template<class Layout, bool CenterVirial = false, int Tile = 8, int BlockSize = 64>
static __global__ void forces_l1_fused(
  Layout v, int atom_count, int n, int structural_dim, int types, int basis, Geometry box,
  const int* __restrict__ type, const int* __restrict__ active,
  const double* __restrict__ positions, const double* __restrict__ spins,
  const int* __restrict__ nn, const int* __restrict__ nl, const double* edges, int plane,
  const float* __restrict__ cutoffs, const float* __restrict__ angular,
  const float* __restrict__ parameters, const float* __restrict__ moments,
  const float* __restrict__ fp,
  double* force, double* mforce, double* virial, int virial_mode,
  float* virial_float, float* transfer) {
  constexpr int groups_per_block = BlockSize / Tile;
  struct GroupState {
    float dp[4][4][9];   // [chunk_k][g=0..3][a=0..8]
    float cg[4][4][3];   // [chunk_k][g=0..3][d=0..2]
    float pull[4][16];   // setup scratch
    float phi_val[9];
    float phi_der[9][3];
  };
  __shared__ GroupState states[groups_per_block];

  const int num_chunks = (v.channels + 3) / 4;
  const int work = (blockIdx.x * blockDim.x + threadIdx.x) / Tile;
  const int lane = threadIdx.x % Tile;
  const int group = threadIdx.x / Tile;
  const int i = work / num_chunks;
  const int chunk_id = work % num_chunks;
  const int quarter = (threadIdx.x & 31) / Tile;
  const unsigned tile_mask = 0xffu << (quarter * Tile);
  if (i >= atom_count) return;
  const int c_base = chunk_id * 4;
  const int chunk_c = (v.channels - c_base) < 4 ? (v.channels - c_base) : 4;
  const float* weights = parameters + types * types * v.channels * (basis + 1);
  const float* center = weights + v.path_count * v.channels;
  GroupState& st = states[group];

  float center_pull[3] = {};
  double center_force[3] = {};
  double center_virial[CenterVirial ? 9 : 1] = {};

  for (int idx = lane; idx < 4 * 4 * 9; idx += Tile) {
    const int k = idx / 36;
    const int rem = idx - k * 36;
    st.dp[k][rem / 9][rem % 9] = 0.0f;
  }
  for (int idx = lane; idx < 4 * 4 * 3; idx += Tile) {
    const int k = idx / 12;
    const int rem = idx - k * 12;
    st.cg[k][rem / 3][rem % 3] = 0.0f;
  }
  if (lane == 0) {
    float si[3];
    read_spin(n, i, type, active, spins, si);
    l1_spin_primitives(si, st.phi_val, st.phi_der);
  }
  __syncwarp(tile_mask);

  constexpr float c1 = 1.7320508075688772f;
  if (lane < chunk_c) {
    const int k = lane;
    const int c = c_base + k;
    for (int m = 0; m < 16; ++m) st.pull[k][m] = 0.0f;
    for (int s_idx = 0; s_idx < v.sector_count; ++s_idx) {
      const Sector sector = v.sector(s_idx);
      const float derivative =
          2.0f * fp[(structural_dim + sector.norm_column + c) * n + i] / sector.size;
      for (int m = 0; m < sector.size; ++m)
        st.pull[k][sector.offset + m] = derivative * moments[(c * v.components + sector.offset + m) * n + i];
      if (sector.scalar_column >= 0)
        st.pull[k][sector.offset] += fp[(structural_dim + sector.scalar_column + c) * n + i];
    }
    for (int t = 0; t < v.center_count; ++t) {
      const Center term = v.center(t);
      const float wt = st.pull[k][term.output] * center[term.weight * v.channels + c];
      center_pull[0] += wt * st.phi_der[term.primitive][0];
      center_pull[1] += wt * st.phi_der[term.primitive][1];
      center_pull[2] += wt * st.phi_der[term.primitive][2];
    }
    if (c == 0) {
      int column = structural_dim;
      for (int p = 1; p < v.primitive_count; ++p)
        if (v.primitive(p).l == 0) {
          const float fpc = fp[column * n + i];
          const int off = v.primitive(p).offset;
          center_pull[0] += fpc * st.phi_der[off][0];
          center_pull[1] += fpc * st.phi_der[off][1];
          center_pull[2] += fpc * st.phi_der[off][2];
          ++column;
        }
    }
    for (int t = 0; t < v.term_count; ++t) {
      const Term term = v.term(t);
      const float adjoint = st.pull[k][term.output] * weights[term.path * v.channels + c] * term.coefficient;
      if (term.neighbor) {
        st.dp[k][term.geometry][term.spin] += adjoint;
      } else {
        st.dp[k][term.geometry][0] += adjoint * st.phi_val[term.spin];
        st.cg[k][term.geometry][0] += adjoint * st.phi_der[term.spin][0];
        st.cg[k][term.geometry][1] += adjoint * st.phi_der[term.spin][1];
        st.cg[k][term.geometry][2] += adjoint * st.phi_der[term.spin][2];
      }
    }
    // Fold sqrt(3) into l=1 neighbor spin weights once so edge loop uses pure Cartesian monomials.
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      st.dp[k][g][1] *= c1; st.dp[k][g][2] *= c1; st.dp[k][g][3] *= c1;
      st.dp[k][g][5] *= c1; st.dp[k][g][6] *= c1; st.dp[k][g][7] *= c1;
    }
  }
  __syncwarp(tile_mask);

  float geom_sum[4][4] = {};
  const bool need_tensor = CenterVirial || virial_mode >= 2 || transfer != nullptr;
  const int type_i = type[i];
  const int nn_i = nn[i];
  for (int neighbor = lane; neighbor < nn_i; neighbor += Tile) {
    const int slot = neighbor * n + i;
    const int j = nl[slot];
    const int type_j = type[j];
    const int pair = type_i * types + type_j;
    float r[3], u[3];
    displacement(n, i, j, slot, box, positions, edges, plane, r);
    const float distance = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    const float cutoff = cutoffs[pair];
    if (!(distance > 1.0e-12f && distance < cutoff)) continue;
    const float rinv = 1.0f / distance;
    u[0] = r[0] * rinv; u[1] = r[1] * rinv; u[2] = r[2] * rinv;
    const float yv[4] = {1.0f, c1 * u[0], c1 * u[1], c1 * u[2]};
    float w[4], dw[4];
    radial_fused_chunk<true, 4>(basis, pair, v.channels, c_base, chunk_c, cutoff, distance, angular, w, dw);
    const bool j_active = active[type_j] != 0;
    float drad_pull = 0.0f;
    float angular_pull[3] = {};
    float neighbor_pull[3] = {};

    if (j_active) {
      const float sx = static_cast<float>(spins[j]);
      const float sy = static_cast<float>(spins[n + j]);
      const float sz = static_cast<float>(spins[2 * n + j]);
      const float s2 = sx * sx + sy * sy + sz * sz;
      const float s4 = s2 * s2;
      float wb1 = 0.0f, wb2 = 0.0f, wb3 = 0.0f, wb4 = 0.0f;
      float wb5 = 0.0f, wb6 = 0.0f, wb7 = 0.0f, wb8 = 0.0f;
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float yg = yv[g];
        float w0 = 0.0f, d0 = 0.0f;
        float w1 = 0.0f, d1 = 0.0f, w2 = 0.0f, d2 = 0.0f, w3 = 0.0f, d3 = 0.0f;
        float w4 = 0.0f, d4 = 0.0f;
        float w5 = 0.0f, d5 = 0.0f, w6 = 0.0f, d6 = 0.0f, w7 = 0.0f, d7 = 0.0f;
        float w8 = 0.0f, d8 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          if (k < chunk_c) {
            const float wk = w[k], dwk = dw[k];
            geom_sum[k][g] += wk * yg;
            const float a0 = st.dp[k][g][0]; w0 += wk * a0; d0 += dwk * a0;
            const float a1 = st.dp[k][g][1]; w1 += wk * a1; d1 += dwk * a1;
            const float a2 = st.dp[k][g][2]; w2 += wk * a2; d2 += dwk * a2;
            const float a3 = st.dp[k][g][3]; w3 += wk * a3; d3 += dwk * a3;
            const float a4 = st.dp[k][g][4]; w4 += wk * a4; d4 += dwk * a4;
            const float a5 = st.dp[k][g][5]; w5 += wk * a5; d5 += dwk * a5;
            const float a6 = st.dp[k][g][6]; w6 += wk * a6; d6 += dwk * a6;
            const float a7 = st.dp[k][g][7]; w7 += wk * a7; d7 += dwk * a7;
            const float a8 = st.dp[k][g][8]; w8 += wk * a8; d8 += dwk * a8;
          }
        }
        const float w_val = w0 + (w1 * sx + w2 * sy + w3 * sz) +
            s2 * (w4 + (w5 * sx + w6 * sy + w7 * sz) + w8 * s2);
        const float d_val = d0 + (d1 * sx + d2 * sy + d3 * sz) +
            s2 * (d4 + (d5 * sx + d6 * sy + d7 * sz) + d8 * s2);
        drad_pull += d_val * yg;
        if (g == 1) angular_pull[0] = c1 * w_val;
        else if (g == 2) angular_pull[1] = c1 * w_val;
        else if (g == 3) angular_pull[2] = c1 * w_val;
        wb1 += yg * w1; wb2 += yg * w2; wb3 += yg * w3; wb4 += yg * w4;
        wb5 += yg * w5; wb6 += yg * w6; wb7 += yg * w7; wb8 += yg * w8;
      }
      const float rad_s = 2.0f * (wb4 + (wb5 * sx + wb6 * sy + wb7 * sz) + 2.0f * wb8 * s2);
      neighbor_pull[0] = wb1 + s2 * wb5 + rad_s * sx;
      neighbor_pull[1] = wb2 + s2 * wb6 + rad_s * sy;
      neighbor_pull[2] = wb3 + s2 * wb7 + rad_s * sz;
      (void)s4;
    } else {
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float yg = yv[g];
        float w_val = 0.0f, d_val = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          if (k < chunk_c) {
            const float wk = w[k];
            geom_sum[k][g] += wk * yg;
            const float e0 = st.dp[k][g][0];
            w_val += wk * e0;
            d_val += dw[k] * e0;
          }
        }
        drad_pull += d_val * yg;
        if (g == 1) angular_pull[0] = c1 * w_val;
        else if (g == 2) angular_pull[1] = c1 * w_val;
        else if (g == 3) angular_pull[2] = c1 * w_val;
      }
    }

    const float longitudinal =
        angular_pull[0] * u[0] + angular_pull[1] * u[1] + angular_pull[2] * u[2];
    float grad[3];
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
      grad[d] = drad_pull * u[d] + (angular_pull[d] - longitudinal * u[d]) * rinv;
      center_force[d] += static_cast<double>(grad[d]);
      atomicAdd(force + d * n + j, -static_cast<double>(grad[d]));
      if (j_active) atomicAdd(mforce + d * n + j, -static_cast<double>(neighbor_pull[d]));
    }
    if (need_tensor) {
      #pragma unroll
      for (int a = 0; a < 3; ++a)
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
          const int raw_to_internal[9] = {0, 3, 4, 6, 1, 5, 7, 8, 2};
          const int kk = raw_to_internal[3 * a + b];
          const double value = -static_cast<double>(r[a]) * grad[b];
          if constexpr (CenterVirial) center_virial[kk] += value;
          if (virial_mode == 2) atomicAdd(virial + kk * n + j, value);
          if (virial_mode == 3) atomicAdd(virial_float + kk * n + j, static_cast<float>(value));
          if (transfer && j_active) atomicAdd(transfer + (3 * a + b) * n + j, -r[a] * neighbor_pull[b]);
        }
    }
  }
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      #pragma unroll
      for (int offset = Tile / 2; offset > 0; offset /= 2) {
        geom_sum[k][g] += __shfl_down_sync(tile_mask, geom_sum[k][g], offset, Tile);
      }
    }
  }
  #pragma unroll
  for (int d = 0; d < 3; ++d) {
    #pragma unroll
    for (int offset = Tile / 2; offset > 0; offset /= 2) {
      center_pull[d] += __shfl_down_sync(tile_mask, center_pull[d], offset, Tile);
      center_force[d] += __shfl_down_sync(tile_mask, center_force[d], offset, Tile);
    }
  }
  if constexpr (CenterVirial) {
    #pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      #pragma unroll
      for (int offset = Tile / 2; offset > 0; offset /= 2)
        center_virial[kk] += __shfl_down_sync(tile_mask, center_virial[kk], offset, Tile);
      if (lane == 0) atomicAdd(virial + kk * n + i, center_virial[kk]);
    }
  }
  if (lane != 0) return;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (k < chunk_c) {
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        center_pull[0] += geom_sum[k][g] * st.cg[k][g][0];
        center_pull[1] += geom_sum[k][g] * st.cg[k][g][1];
        center_pull[2] += geom_sum[k][g] * st.cg[k][g][2];
      }
    }
  }
  for (int d = 0; d < 3; ++d) atomicAdd(force + d * n + i, center_force[d]);
  if (active[type_i]) {
    for (int d = 0; d < 3; ++d) atomicAdd(mforce + d * n + i, -static_cast<double>(center_pull[d]));
  }
}

// General L=2, S<=2, C>=2 full-warp (3x10 = 30-lane) fused forward kernel:
// 32-edge lockstep prep (branchless phi), 9-register/thread single-pass accumulation
// (zero switch divergence, zero lane-0 serialization), 1-shot 3-channel contraction,
// optional geometric moment store for O(1) center-spin pullback in forces_fused3.
template<class Layout, bool StoreGeometric = false, int BlockSize = 128>
static __global__ void descriptors_s2_c3_warp(
  Layout v, int atom_count, int n, int structural_dim, int types, int basis, Geometry box,
  const int* __restrict__ type, const int* __restrict__ active,
  const double* __restrict__ positions, const double* __restrict__ spins,
  const int* __restrict__ nn, const int* __restrict__ nl, const double* edges, int plane,
  const float* __restrict__ cutoffs, const float* __restrict__ angular,
  const float* __restrict__ parameters, float* moments, float* q,
  const int* __restrict__ coop_index,
  const CompactTerm* __restrict__ fwd_terms) {
  constexpr int width = 32;
  constexpr int groups = BlockSize / width;
  constexpr int G = 9;
  constexpr int MaxChunk = 3;
  static_assert(Layout::harmonic_capacity == G && Layout::spin_capacity <= 10);
  struct State {
    union {
      struct {
        int act[width];
        float w[width][MaxChunk];
        float y[width][G];
        float phi[width][10];
      } batch;
      struct {
        float density[MaxChunk][10][G];
        float phi_i[10];
        float h[MaxChunk][Layout::component_capacity];
      } out;
    };
  };
  __shared__ State states[groups];
  const int lane = threadIdx.x & 31;
  const int group = threadIdx.x >> 5;
  const int work = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int num_chunks = (v.channels + MaxChunk - 1) / MaxChunk;
  const int i = work / num_chunks;
  const int chunk_id = work % num_chunks;
  if (i >= atom_count) return;
  const int c_base = chunk_id * MaxChunk;
  const int chunk_c = (v.channels - c_base) < MaxChunk ? (v.channels - c_base) : MaxChunk;
  constexpr unsigned mask = 0xffffffffu;
  State& state = states[group];

  const int my_ck = lane / 10;
  const int my_a = lane - my_ck * 10;
  const bool active_acc = (lane < 30) && (my_ck < chunk_c) && (my_a < v.spin_components);

  float dens_reg[G] = {};
  const int type_i = type[i];
  const int nn_i = nn[i];

  constexpr float c1 = 1.7320508075688772f;
  constexpr float c2a = 3.8729833462074170f;
  constexpr float c2b = 1.1180339887498949f;
  constexpr float c2c = 2.2360679774997898f;
  constexpr float c2d = 1.9364916731037085f;

  for (int base = 0; base < nn_i; base += width) {
    const int chunk = (base + width <= nn_i) ? width : (nn_i - base);
    bool is_valid = false;
    int j_act = 0;
    float w_e[MaxChunk] = {}, dw_dummy[MaxChunk];
    float y_e[G];
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    if (lane < chunk) {
      const int slot = (base + lane) * n + i;
      const int j = nl[slot];
      const int type_j = type[j];
      const int pair = type_i * types + type_j;
      float r[3], u[3];
      displacement(n, i, j, slot, box, positions, edges, plane, r);
      const float distance = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
      const float cutoff = cutoffs[pair];
      if (distance > 1.0e-12f && distance < cutoff) {
        is_valid = true;
        const float rinv = 1.0f / distance;
        u[0] = r[0] * rinv; u[1] = r[1] * rinv; u[2] = r[2] * rinv;
        spherical_values_fast<2>(u, y_e);
        radial_fused_chunk<false, MaxChunk>(
            basis, pair, v.channels, c_base, chunk_c, cutoff, distance, angular, w_e, dw_dummy);
        j_act = active[type_j] != 0 ? 1 : 0;
        if (j_act) {
          sx = static_cast<float>(spins[j]);
          sy = static_cast<float>(spins[n + j]);
          sz = static_cast<float>(spins[2 * n + j]);
        }
      }
    }
    const unsigned valid_bits = __ballot_sync(mask, is_valid);
    const int valid_count = __popc(valid_bits);
    if (is_valid) {
      const int out = __popc(valid_bits & ((1u << lane) - 1u));
      state.batch.act[out] = j_act;
      #pragma unroll
      for (int k = 0; k < MaxChunk; ++k) state.batch.w[out][k] = w_e[k];
      #pragma unroll
      for (int g = 0; g < G; ++g) state.batch.y[out][g] = y_e[g];
      state.batch.phi[out][0] = 1.0f;
      if (j_act) {
        const float x2 = sx * sx, y2 = sy * sy, z2 = sz * sz;
        state.batch.phi[out][1] = c1 * sx;
        state.batch.phi[out][2] = c1 * sy;
        state.batch.phi[out][3] = c1 * sz;
        state.batch.phi[out][4] = x2 + y2 + z2;
        state.batch.phi[out][5] = c2a * sx * sz;
        state.batch.phi[out][6] = c2a * sx * sy;
        state.batch.phi[out][7] = c2c * y2 - c2b * (x2 + z2);
        state.batch.phi[out][8] = c2a * sy * sz;
        state.batch.phi[out][9] = c2d * (z2 - x2);
      }
    }
    __syncwarp(mask);

    if (active_acc) {
      for (int e = 0; e < valid_count; ++e) {
        if (my_a == 0 || state.batch.act[e]) {
          const float wp = state.batch.w[e][my_ck] * state.batch.phi[e][my_a];
          #pragma unroll
          for (int g = 0; g < G; ++g) dens_reg[g] += wp * state.batch.y[e][g];
        }
      }
    }
    __syncwarp(mask);
  }

  if (active_acc) {
    #pragma unroll
    for (int g = 0; g < G; ++g) state.out.density[my_ck][my_a][g] = dens_reg[g];
    if constexpr (StoreGeometric) {
      if (my_a == 0) {
        const int c = c_base + my_ck;
        #pragma unroll
        for (int g = 0; g < G; ++g) {
          moments[(v.channels * v.components + c * G + g) * n + i] = dens_reg[g];
        }
      }
    }
  } else if (lane == 31) {
    float si[3];
    read_spin(n, i, type, active, spins, si);
    const float sx = si[0], sy = si[1], sz = si[2];
    const float x2 = sx * sx, y2 = sy * sy, z2 = sz * sz;
    state.out.phi_i[0] = 1.0f;
    state.out.phi_i[1] = c1 * sx;
    state.out.phi_i[2] = c1 * sy;
    state.out.phi_i[3] = c1 * sz;
    state.out.phi_i[4] = x2 + y2 + z2;
    state.out.phi_i[5] = c2a * sx * sz;
    state.out.phi_i[6] = c2a * sx * sy;
    state.out.phi_i[7] = c2c * y2 - c2b * (x2 + z2);
    state.out.phi_i[8] = c2a * sy * sz;
    state.out.phi_i[9] = c2d * (z2 - x2);
    if (c_base == 0) {
      int column = structural_dim;
      for (int p = 1; p < v.primitive_count; ++p)
        if (v.primitive(p).l == 0) q[(column++) * n + i] = state.out.phi_i[v.primitive(p).offset];
    }
  }
  __syncwarp(mask);

  const int* fwd_offsets =
      coop_index + (G + v.spin_components + 1 + v.term_count + 26 + v.harmonic_count);
  const float* weights = parameters + types * types * v.channels * (basis + 1);
  const float* center = weights + v.path_count * v.channels;

  // Single pass over fwd_terms shared across all chunk_c channels simultaneously.
  for (int m = lane; m < v.components; m += width) {
    float acc[MaxChunk] = {};
    for (int k = fwd_offsets[m]; k < fwd_offsets[m + 1]; ++k) {
      const CompactTerm ct = fwd_terms[k];
      const int geom = static_cast<int>(ct.packed & 0x1fu);
      const int spin = static_cast<int>((ct.packed >> 5) & 0x3fu);
      const int nb = static_cast<int>((ct.packed >> 11) & 0x1u);
      const int path = static_cast<int>((ct.packed >> 22) & 0x3ffu);
      const float phi_s = nb ? 0.0f : state.out.phi_i[spin];
      #pragma unroll
      for (int ck = 0; ck < MaxChunk; ++ck) {
        if (ck < chunk_c) {
          const float product = nb
              ? state.out.density[ck][spin][geom]
              : state.out.density[ck][0][geom] * phi_s;
          acc[ck] += weights[path * v.channels + (c_base + ck)] * ct.coefficient * product;
        }
      }
    }
    #pragma unroll
    for (int ck = 0; ck < MaxChunk; ++ck) {
      if (ck < chunk_c) state.out.h[ck][m] = acc[ck];
    }
  }
  __syncwarp(mask);

  if (lane < chunk_c) {
    const int ck = lane;
    const int c = c_base + ck;
    for (int t = 0; t < v.center_count; ++t) {
      const Center term = v.center(t);
      state.out.h[ck][term.output] += center[term.weight * v.channels + c] * state.out.phi_i[term.primitive];
    }
  }
  __syncwarp(mask);

  const int total_moments = chunk_c * v.components;
  for (int idx = lane; idx < total_moments; idx += width) {
    const int ck = idx / v.components;
    const int m = idx - ck * v.components;
    moments[((c_base + ck) * v.components + m) * n + i] = state.out.h[ck][m];
  }
  const int total_sectors = chunk_c * v.sector_count;
  for (int idx = lane; idx < total_sectors; idx += width) {
    const int ck = idx / v.sector_count;
    const int k = idx - ck * v.sector_count;
    const int c = c_base + ck;
    const Sector sector = v.sector(k);
    float norm = 0.0f;
    for (int m = 0; m < sector.size; ++m) {
      const float hm = state.out.h[ck][sector.offset + m];
      norm += hm * hm;
    }
    q[(structural_dim + sector.norm_column + c) * n + i] = norm / sector.size;
    if (sector.scalar_column >= 0) {
      q[(structural_dim + sector.scalar_column + c) * n + i] = state.out.h[ck][sector.offset];
    }
  }
}

// General L=2,3, S<=2 half-warp forward kernel: 16-lane compacted edge batch,
// branchless precomputed phi (zero switch divergence, zero lane-0 serialization),
// up to MaxChunk fused channels, register density accumulation, race-free 8-byte CompactTerm contraction.
template<class Layout, int MaxL, int MaxChunk = 3, int BlockSize = 64>
static __global__ void descriptors_s2_halfwarp(
  Layout v, int atom_count, int n, int structural_dim, int types, int basis, Geometry box,
  const int* __restrict__ type, const int* __restrict__ active,
  const double* __restrict__ positions, const double* __restrict__ spins,
  const int* __restrict__ nn, const int* __restrict__ nl, const double* edges, int plane,
  const float* __restrict__ cutoffs, const float* __restrict__ angular,
  const float* __restrict__ parameters, float* moments, float* q,
  const int* __restrict__ coop_index,
  const CompactTerm* __restrict__ fwd_terms) {
  constexpr int width = 16;
  constexpr int groups = BlockSize / width;
  constexpr int G = (MaxL + 1) * (MaxL + 1);
  static_assert(G == Layout::harmonic_capacity && Layout::spin_capacity <= 10);
  struct State {
    union {
      struct {
        int act[16];
        float w[16][MaxChunk];
        float y[16][G];
        float phi[16][10];
      } batch;
      struct {
        float density[10][G];
        float phi_i[10];
        float h[Layout::component_capacity];
      } out;
    };
  };
  __shared__ State states[groups];
  const int lane = threadIdx.x & 15;
  const int group = threadIdx.x / width;
  const int shift = threadIdx.x & 16;
  const unsigned half_mask = shift ? 0xffff0000u : 0x0000ffffu;
  const int work = (blockIdx.x * blockDim.x + threadIdx.x) / width;
  const int num_chunks = (v.channels + MaxChunk - 1) / MaxChunk;
  const int i = work / num_chunks;
  const int chunk_id = work % num_chunks;
  if (i >= atom_count) return;
  const int c_base = chunk_id * MaxChunk;
  const int chunk_c = (v.channels - c_base) < MaxChunk ? (v.channels - c_base) : MaxChunk;
  State& state = states[group];

  float dens_reg[MaxChunk][G] = {};
  const int type_i = type[i];
  const int nn_i = nn[i];

  constexpr float c1 = 1.7320508075688772f;
  constexpr float c2a = 3.8729833462074170f;
  constexpr float c2b = 1.1180339887498949f;
  constexpr float c2c = 2.2360679774997898f;
  constexpr float c2d = 1.9364916731037085f;

  for (int base = 0; base < nn_i; base += width) {
    const int chunk = (base + width <= nn_i) ? width : (nn_i - base);
    bool is_valid = false;
    int j_act = 0;
    float w_e[MaxChunk] = {}, dw_dummy[MaxChunk];
    float y_e[G];
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    if (lane < chunk) {
      const int slot = (base + lane) * n + i;
      const int j = nl[slot];
      const int type_j = type[j];
      const int pair = type_i * types + type_j;
      float r[3], u[3];
      displacement(n, i, j, slot, box, positions, edges, plane, r);
      const float distance = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
      const float cutoff = cutoffs[pair];
      if (distance > 1.0e-12f && distance < cutoff) {
        is_valid = true;
        const float rinv = 1.0f / distance;
        u[0] = r[0] * rinv; u[1] = r[1] * rinv; u[2] = r[2] * rinv;
        spherical_values_fast<MaxL>(u, y_e);
        radial_fused_chunk<false, MaxChunk>(
            basis, pair, v.channels, c_base, chunk_c, cutoff, distance, angular, w_e, dw_dummy);
        j_act = active[type_j] != 0 ? 1 : 0;
        if (j_act) {
          sx = static_cast<float>(spins[j]);
          sy = static_cast<float>(spins[n + j]);
          sz = static_cast<float>(spins[2 * n + j]);
        }
      }
    }
    const unsigned valid_bits = __ballot_sync(half_mask, is_valid) >> shift;
    const int valid_count = __popc(valid_bits);
    if (is_valid) {
      const int out = __popc(valid_bits & ((1u << lane) - 1u));
      state.batch.act[out] = j_act;
      #pragma unroll
      for (int k = 0; k < MaxChunk; ++k) state.batch.w[out][k] = w_e[k];
      #pragma unroll
      for (int g = 0; g < G; ++g) state.batch.y[out][g] = y_e[g];
      state.batch.phi[out][0] = 1.0f;
      if (j_act) {
        const float x2 = sx * sx, y2 = sy * sy, z2 = sz * sz;
        state.batch.phi[out][1] = c1 * sx;
        state.batch.phi[out][2] = c1 * sy;
        state.batch.phi[out][3] = c1 * sz;
        state.batch.phi[out][4] = x2 + y2 + z2;
        state.batch.phi[out][5] = c2a * sx * sz;
        state.batch.phi[out][6] = c2a * sx * sy;
        state.batch.phi[out][7] = c2c * y2 - c2b * (x2 + z2);
        state.batch.phi[out][8] = c2a * sy * sz;
        state.batch.phi[out][9] = c2d * (z2 - x2);
      }
    }
    __syncwarp(half_mask);

    if (lane < v.spin_components) {
      for (int e = 0; e < valid_count; ++e) {
        if (lane == 0 || state.batch.act[e]) {
          const float pa = state.batch.phi[e][lane];
          #pragma unroll
          for (int k = 0; k < MaxChunk; ++k) {
            if (k < chunk_c) {
              const float wp = state.batch.w[e][k] * pa;
              #pragma unroll
              for (int g = 0; g < G; ++g) dens_reg[k][g] += wp * state.batch.y[e][g];
            }
          }
        }
      }
    }
    __syncwarp(half_mask);
  }

  if (lane == 0) {
    float si[3];
    read_spin(n, i, type, active, spins, si);
    const float sx = si[0], sy = si[1], sz = si[2];
    const float x2 = sx * sx, y2 = sy * sy, z2 = sz * sz;
    state.out.phi_i[0] = 1.0f;
    state.out.phi_i[1] = c1 * sx;
    state.out.phi_i[2] = c1 * sy;
    state.out.phi_i[3] = c1 * sz;
    state.out.phi_i[4] = x2 + y2 + z2;
    state.out.phi_i[5] = c2a * sx * sz;
    state.out.phi_i[6] = c2a * sx * sy;
    state.out.phi_i[7] = c2c * y2 - c2b * (x2 + z2);
    state.out.phi_i[8] = c2a * sy * sz;
    state.out.phi_i[9] = c2d * (z2 - x2);
    if (c_base == 0) {
      int column = structural_dim;
      for (int p = 1; p < v.primitive_count; ++p)
        if (v.primitive(p).l == 0) q[(column++) * n + i] = state.out.phi_i[v.primitive(p).offset];
    }
  }
  const int* fwd_offsets =
      coop_index + (G + v.spin_components + 1 + v.term_count + 26 + v.harmonic_count);
  const float* weights = parameters + types * types * v.channels * (basis + 1);
  const float* center = weights + v.path_count * v.channels;

  for (int ck = 0; ck < chunk_c; ++ck) {
    const int c = c_base + ck;
    if (lane < v.spin_components) {
      #pragma unroll
      for (int g = 0; g < G; ++g) {
        float val = dens_reg[0][g];
        if constexpr (MaxChunk > 1) {
          if (ck == 1) val = dens_reg[1][g];
        }
        if constexpr (MaxChunk > 2) {
          if (ck == 2) val = dens_reg[2][g];
        }
        state.out.density[lane][g] = val;
      }
    }
    __syncwarp(half_mask);
    for (int m = lane; m < v.components; m += width) {
      float acc = 0.0f;
      for (int k = fwd_offsets[m]; k < fwd_offsets[m + 1]; ++k) {
        const CompactTerm ct = fwd_terms[k];
        const int geom = static_cast<int>(ct.packed & 0x1fu);
        const int spin = static_cast<int>((ct.packed >> 5) & 0x3fu);
        const int nb = static_cast<int>((ct.packed >> 11) & 0x1u);
        const int path = static_cast<int>((ct.packed >> 22) & 0x3ffu);
        const float product = nb
            ? state.out.density[spin][geom]
            : state.out.density[0][geom] * state.out.phi_i[spin];
        acc += weights[path * v.channels + c] * ct.coefficient * product;
      }
      state.out.h[m] = acc;
    }
    __syncwarp(half_mask);
    if (lane == 0) {
      for (int t = 0; t < v.center_count; ++t) {
        const Center term = v.center(t);
        state.out.h[term.output] += center[term.weight * v.channels + c] * state.out.phi_i[term.primitive];
      }
    }
    __syncwarp(half_mask);
    for (int m = lane; m < v.components; m += width) {
      moments[(c * v.components + m) * n + i] = state.out.h[m];
    }
    for (int k = lane; k < v.sector_count; k += width) {
      const Sector sector = v.sector(k);
      float norm = 0.0f;
      for (int m = 0; m < sector.size; ++m) {
        const float hm = state.out.h[sector.offset + m];
        norm += hm * hm;
      }
      q[(structural_dim + sector.norm_column + c) * n + i] = norm / sector.size;
      if (sector.scalar_column >= 0) {
        q[(structural_dim + sector.scalar_column + c) * n + i] = state.out.h[sector.offset];
      }
    }
    __syncwarp(half_mask);
  }
}

// General L=2,3, S<=2 edge-parallel backward kernel: Tile=8, fuses up to MaxChunk channels,
// race-free 8-byte CompactTerm setup, Cartesian quadratic spin contraction, hoisted center_grad, zero spill.
template<class Layout, int MaxL, int MaxChunk = 3, bool CenterVirial = false, int Tile = 8, int BlockSize = 64>
static __global__ void forces_s2_fused(
  Layout v, int atom_count, int n, int structural_dim, int types, int basis, Geometry box,
  const int* __restrict__ type, const int* __restrict__ active,
  const double* __restrict__ positions, const double* __restrict__ spins,
  const int* __restrict__ nn, const int* __restrict__ nl, const double* edges, int plane,
  const float* __restrict__ cutoffs, const float* __restrict__ angular,
  const float* __restrict__ parameters, const float* __restrict__ moments,
  const float* __restrict__ fp,
  double* force, double* mforce, double* virial, int virial_mode,
  float* virial_float, float* transfer,
  const int* __restrict__ coop_index,
  const CompactTerm* __restrict__ rev_terms) {
  constexpr int groups = BlockSize / Tile;
  constexpr int G = (MaxL + 1) * (MaxL + 1);
  constexpr bool kHoistCenterGrad = (MaxChunk * G <= 27);
  static_assert(G == Layout::harmonic_capacity && Layout::spin_capacity <= 10);
  struct GroupState {
    float edge_pull[MaxChunk][G][10];
    float center_grad[MaxChunk][G][3];
    float pull[Layout::component_capacity];
    Value phi_i[10];
  };
  __shared__ GroupState states[groups];

  const int num_chunks = (v.channels + MaxChunk - 1) / MaxChunk;
  const int work = (blockIdx.x * blockDim.x + threadIdx.x) / Tile;
  const int lane = threadIdx.x % Tile;
  const int group = threadIdx.x / Tile;
  const int i = work / num_chunks;
  const int chunk_id = work % num_chunks;
  const int quarter = (threadIdx.x & 31) / Tile;
  const unsigned tile_mask = 0xffu << (quarter * Tile);
  if (i >= atom_count) return;
  const int c_base = chunk_id * MaxChunk;
  const int chunk_c = (v.channels - c_base) < MaxChunk ? (v.channels - c_base) : MaxChunk;
  const float* weights = parameters + types * types * v.channels * (basis + 1);
  const float* center = weights + v.path_count * v.channels;
  GroupState& st = states[group];

  float center_pull[3] = {};
  double center_force[3] = {};
  double center_virial[CenterVirial ? 9 : 1] = {};

  if (lane == 0) {
    float si[3];
    read_spin(n, i, type, active, spins, si);
    Value ys[9];
    spherical_with_deriv_fast<2>(si, ys);
    const float s2 = si[0] * si[0] + si[1] * si[1] + si[2] * si[2];
    st.phi_i[0] = ys[0];
    st.phi_i[1] = ys[1]; st.phi_i[2] = ys[2]; st.phi_i[3] = ys[3];
    st.phi_i[4] = {s2, {2.0f * si[0], 2.0f * si[1], 2.0f * si[2]}};
    st.phi_i[5] = ys[4]; st.phi_i[6] = ys[5]; st.phi_i[7] = ys[6];
    st.phi_i[8] = ys[7]; st.phi_i[9] = ys[8];
  }
  __syncwarp(tile_mask);

  constexpr float c1 = 1.7320508075688772f;
  constexpr float c2a = 3.8729833462074170f;
  constexpr float c2b = 1.1180339887498949f;
  constexpr float c2c = 2.2360679774997898f;
  constexpr float c2d = 1.9364916731037085f;

  #pragma unroll
  for (int ck = 0; ck < MaxChunk; ++ck) {
    if (ck >= chunk_c) break;
    const int c = c_base + ck;
    for (int idx = lane; idx < G * 10; idx += Tile) {
      st.edge_pull[ck][idx / 10][idx % 10] = 0.0f;
    }
    for (int idx = lane; idx < G * 3; idx += Tile) {
      st.center_grad[ck][idx / 3][idx % 3] = 0.0f;
    }
    for (int k = 0; k < v.sector_count; ++k) {
      const Sector sector = v.sector(k);
      const float derivative =
          2.0f * fp[(structural_dim + sector.norm_column + c) * n + i] / sector.size;
      for (int m = lane; m < sector.size; m += Tile)
        st.pull[sector.offset + m] = derivative * moments[(c * v.components + sector.offset + m) * n + i];
      if (lane == 0 && sector.scalar_column >= 0)
        st.pull[sector.offset] += fp[(structural_dim + sector.scalar_column + c) * n + i];
    }
    __syncwarp(tile_mask);

    if (lane == 0) {
      for (int t = 0; t < v.center_count; ++t) {
        const Center term = v.center(t);
        const float wt = st.pull[term.output] * center[term.weight * v.channels + c];
        center_pull[0] += wt * st.phi_i[term.primitive].derivative[0];
        center_pull[1] += wt * st.phi_i[term.primitive].derivative[1];
        center_pull[2] += wt * st.phi_i[term.primitive].derivative[2];
      }
      if (c == 0) {
        int column = structural_dim;
        for (int p = 1; p < v.primitive_count; ++p)
          if (v.primitive(p).l == 0) {
            const float fpc = fp[column * n + i];
            const int off = v.primitive(p).offset;
            center_pull[0] += fpc * st.phi_i[off].derivative[0];
            center_pull[1] += fpc * st.phi_i[off].derivative[1];
            center_pull[2] += fpc * st.phi_i[off].derivative[2];
            ++column;
          }
      }
    }
    for (int g = lane; g < G; g += Tile) {
      float cv = 0.0f, cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f;
      for (int k = coop_index[g]; k < coop_index[g + 1]; ++k) {
        const CompactTerm ct = rev_terms[k];
        const int spin = static_cast<int>((ct.packed >> 5) & 0x3fu);
        const int out = static_cast<int>((ct.packed >> 12) & 0x3ffu);
        const int path = static_cast<int>((ct.packed >> 22) & 0x3ffu);
        const float adjoint = st.pull[out] * weights[path * v.channels + c] * ct.coefficient;
        cv += adjoint * st.phi_i[spin].value;
        cg0 += adjoint * st.phi_i[spin].derivative[0];
        cg1 += adjoint * st.phi_i[spin].derivative[1];
        cg2 += adjoint * st.phi_i[spin].derivative[2];
      }
      st.edge_pull[ck][g][0] = cv;
      st.center_grad[ck][g][0] = cg0;
      st.center_grad[ck][g][1] = cg1;
      st.center_grad[ck][g][2] = cg2;
    }
    for (int a = 1 + lane; a < v.spin_components; a += Tile) {
      for (int k = coop_index[G + a]; k < coop_index[G + a + 1]; ++k) {
        const CompactTerm ct = rev_terms[k];
        const int geom = static_cast<int>(ct.packed & 0x1fu);
        const int out = static_cast<int>((ct.packed >> 12) & 0x3ffu);
        const int path = static_cast<int>((ct.packed >> 22) & 0x3ffu);
        st.edge_pull[ck][geom][a] +=
            st.pull[out] * weights[path * v.channels + c] * ct.coefficient;
      }
    }
    __syncwarp(tile_mask);

    for (int g = lane; g < G; g += Tile) {
      const float a0 = st.edge_pull[ck][g][1];
      const float a1 = st.edge_pull[ck][g][2];
      const float a2 = st.edge_pull[ck][g][3];
      const float a3 = st.edge_pull[ck][g][4];
      const float a4 = st.edge_pull[ck][g][5];
      const float a5 = st.edge_pull[ck][g][6];
      const float a6 = st.edge_pull[ck][g][7];
      const float a7 = st.edge_pull[ck][g][8];
      const float a8 = st.edge_pull[ck][g][9];
      st.edge_pull[ck][g][1] = c1 * a0;
      st.edge_pull[ck][g][2] = c1 * a1;
      st.edge_pull[ck][g][3] = c1 * a2;
      st.edge_pull[ck][g][4] = a3 - c2b * a6 - c2d * a8;
      st.edge_pull[ck][g][5] = a3 + c2c * a6;
      st.edge_pull[ck][g][6] = a3 - c2b * a6 + c2d * a8;
      st.edge_pull[ck][g][7] = c2a * a5;
      st.edge_pull[ck][g][8] = c2a * a4;
      st.edge_pull[ck][g][9] = c2a * a7;
    }
    __syncwarp(tile_mask);
  }

  float geom_sum[kHoistCenterGrad ? MaxChunk : 1][kHoistCenterGrad ? G : 1] = {};
  const bool need_tensor = CenterVirial || virial_mode >= 2 || transfer != nullptr;
  const int type_i = type[i];
  const int nn_i = nn[i];
  for (int neighbor = lane; neighbor < nn_i; neighbor += Tile) {
    const int slot = neighbor * n + i;
    const int j = nl[slot];
    const int type_j = type[j];
    const int pair = type_i * types + type_j;
    float r[3], u[3];
    displacement(n, i, j, slot, box, positions, edges, plane, r);
    const float distance = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    const float cutoff = cutoffs[pair];
    if (!(distance > 1.0e-12f && distance < cutoff)) continue;
    const float rinv = 1.0f / distance;
    u[0] = r[0] * rinv; u[1] = r[1] * rinv; u[2] = r[2] * rinv;
    Value y[G];
    spherical_with_deriv_fast<MaxL>(u, y);
    float w[MaxChunk], dw[MaxChunk];
    radial_fused_chunk<true, MaxChunk>(
        basis, pair, v.channels, c_base, chunk_c, cutoff, distance, angular, w, dw);
    const bool j_active = active[type_j] != 0;
    float drad_pull = 0.0f;
    float angular_pull[3] = {};
    float neighbor_pull[3] = {};

    if (j_active) {
      const float s0 = static_cast<float>(spins[j]);
      const float s1 = static_cast<float>(spins[n + j]);
      const float s2 = static_cast<float>(spins[2 * n + j]);
      const float P[9] = {s0, s1, s2, s0 * s0, s1 * s1, s2 * s2, s0 * s1, s0 * s2, s1 * s2};
      float wy_a[9] = {};
      #pragma unroll
      for (int g = 0; g < G; ++g) {
        const float yg = y[g].value;
        float w_val = 0.0f, d_val = 0.0f;
        #pragma unroll
        for (int ck = 0; ck < MaxChunk; ++ck) {
          if (ck < chunk_c) {
            const float wk = w[ck], dwk = dw[ck];
            const float e0 = st.edge_pull[ck][g][0];
            w_val += wk * e0;
            d_val += dwk * e0;
            if constexpr (kHoistCenterGrad) {
              geom_sum[ck][g] += wk * yg;
            } else {
              const float wyg = wk * yg;
              center_pull[0] += wyg * st.center_grad[ck][g][0];
              center_pull[1] += wyg * st.center_grad[ck][g][1];
              center_pull[2] += wyg * st.center_grad[ck][g][2];
            }
          }
        }
        #pragma unroll
        for (int m = 0; m < 9; ++m) {
          float wa = 0.0f, da = 0.0f;
          #pragma unroll
          for (int ck = 0; ck < MaxChunk; ++ck) {
            if (ck < chunk_c) {
              const float am = st.edge_pull[ck][g][m + 1];
              wa += w[ck] * am;
              da += dw[ck] * am;
            }
          }
          w_val += wa * P[m];
          d_val += da * P[m];
          wy_a[m] += yg * wa;
        }
        drad_pull += d_val * yg;
        angular_pull[0] += w_val * y[g].derivative[0];
        angular_pull[1] += w_val * y[g].derivative[1];
        angular_pull[2] += w_val * y[g].derivative[2];
      }
      neighbor_pull[0] = wy_a[0] + 2.0f * wy_a[3] * s0 + wy_a[6] * s1 + wy_a[7] * s2;
      neighbor_pull[1] = wy_a[1] + 2.0f * wy_a[4] * s1 + wy_a[6] * s0 + wy_a[8] * s2;
      neighbor_pull[2] = wy_a[2] + 2.0f * wy_a[5] * s2 + wy_a[7] * s0 + wy_a[8] * s1;
    } else {
      #pragma unroll
      for (int g = 0; g < G; ++g) {
        const float yg = y[g].value;
        float w_val = 0.0f, d_val = 0.0f;
        #pragma unroll
        for (int ck = 0; ck < MaxChunk; ++ck) {
          if (ck < chunk_c) {
            const float wk = w[ck];
            const float e0 = st.edge_pull[ck][g][0];
            w_val += wk * e0;
            d_val += dw[ck] * e0;
            if constexpr (kHoistCenterGrad) {
              geom_sum[ck][g] += wk * yg;
            } else {
              const float wyg = wk * yg;
              center_pull[0] += wyg * st.center_grad[ck][g][0];
              center_pull[1] += wyg * st.center_grad[ck][g][1];
              center_pull[2] += wyg * st.center_grad[ck][g][2];
            }
          }
        }
        drad_pull += d_val * yg;
        angular_pull[0] += w_val * y[g].derivative[0];
        angular_pull[1] += w_val * y[g].derivative[1];
        angular_pull[2] += w_val * y[g].derivative[2];
      }
    }

    const float longitudinal =
        angular_pull[0] * u[0] + angular_pull[1] * u[1] + angular_pull[2] * u[2];
    float grad[3];
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
      grad[d] = drad_pull * u[d] + (angular_pull[d] - longitudinal * u[d]) * rinv;
      center_force[d] += static_cast<double>(grad[d]);
      atomicAdd(force + d * n + j, -static_cast<double>(grad[d]));
      if (j_active) atomicAdd(mforce + d * n + j, -static_cast<double>(neighbor_pull[d]));
    }
    if (need_tensor) {
      #pragma unroll
      for (int a = 0; a < 3; ++a)
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
          const int raw_to_internal[9] = {0, 3, 4, 6, 1, 5, 7, 8, 2};
          const int kk = raw_to_internal[3 * a + b];
          const double value = -static_cast<double>(r[a]) * grad[b];
          if constexpr (CenterVirial) center_virial[kk] += value;
          if (virial_mode == 2) atomicAdd(virial + kk * n + j, value);
          if (virial_mode == 3) atomicAdd(virial_float + kk * n + j, static_cast<float>(value));
          if (transfer && j_active) atomicAdd(transfer + (3 * a + b) * n + j, -r[a] * neighbor_pull[b]);
        }
    }
  }
  if constexpr (kHoistCenterGrad) {
    #pragma unroll
    for (int ck = 0; ck < MaxChunk; ++ck) {
      #pragma unroll
      for (int g = 0; g < G; ++g) {
        #pragma unroll
        for (int offset = Tile / 2; offset > 0; offset /= 2) {
          geom_sum[ck][g] += __shfl_down_sync(tile_mask, geom_sum[ck][g], offset, Tile);
        }
      }
    }
  }
  #pragma unroll
  for (int d = 0; d < 3; ++d) {
    #pragma unroll
    for (int offset = Tile / 2; offset > 0; offset /= 2) {
      center_pull[d] += __shfl_down_sync(tile_mask, center_pull[d], offset, Tile);
      center_force[d] += __shfl_down_sync(tile_mask, center_force[d], offset, Tile);
    }
  }
  if constexpr (CenterVirial) {
    #pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      #pragma unroll
      for (int offset = Tile / 2; offset > 0; offset /= 2)
        center_virial[kk] += __shfl_down_sync(tile_mask, center_virial[kk], offset, Tile);
      if (lane == 0) atomicAdd(virial + kk * n + i, center_virial[kk]);
    }
  }
  if (lane != 0) return;
  if constexpr (kHoistCenterGrad) {
    #pragma unroll
    for (int ck = 0; ck < MaxChunk; ++ck) {
      if (ck < chunk_c) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
          center_pull[0] += geom_sum[ck][g] * st.center_grad[ck][g][0];
          center_pull[1] += geom_sum[ck][g] * st.center_grad[ck][g][1];
          center_pull[2] += geom_sum[ck][g] * st.center_grad[ck][g][2];
        }
      }
    }
  }
  for (int d = 0; d < 3; ++d) atomicAdd(force + d * n + i, center_force[d]);
  if (active[type_i]) {
    for (int d = 0; d < 3; ++d) atomicAdd(mforce + d * n + i, -static_cast<double>(center_pull[d]));
  }
}

// Use the same edge sharing as in the force kernel, with values only.
// Each warp accumulates its own channels in registers before projection.
template<class Layout, int MaxChunk = 1, int BlockSize = 128, int WarpsPerAtom = 1>
static __global__ void descriptors_components_fast(
  Layout v, int atom_count, int n, int structural_dim, int types, int basis, Geometry box,
  const int* __restrict__ type, const int* __restrict__ active,
  const double* __restrict__ positions, const double* __restrict__ spins,
  const int* __restrict__ nn, const int* __restrict__ nl, const double* edges, int plane,
  const float* __restrict__ cutoffs, const float* __restrict__ angular,
  const float* __restrict__ parameters, float* moments, float* q,
  const int* __restrict__ coop_index,
  const CompactTerm* __restrict__ fwd_terms, ProjectionView projection) {
  constexpr bool kShare = WarpsPerAtom > 1;
  constexpr int width = 32, groups = BlockSize / width;
  static_assert(!kShare || groups == WarpsPerAtom);
  constexpr int radial_width = WarpsPerAtom * MaxChunk;
  constexpr int G = Layout::harmonic_capacity;
  constexpr int P = Layout::spin_capacity;
  constexpr int kMaxL = harmonics_to_max_l<G>();
  constexpr int kSpinCapMaxL = spin_capacity_to_max_l<P>();
  constexpr int kMaxSpinL = (kMaxL < kSpinCapMaxL) ? kMaxL : kSpinCapMaxL;
  static_assert(
      (kMaxSpinL + 1) * (kMaxSpinL + 1) + spin_rank_padding(kMaxSpinL) <= P,
      "spin harmonic buffer too small for kMaxSpinL");
  constexpr int B = 8;
  struct State {
    union {
      struct {
        int act[B];
        float u[B][3];
        float sj[B][3];
        float w[B][radial_width];
        float y[B][G];
        float phi[B][P];
      } batch;
      struct {
        float density[P][G];
        float phi_i[P];
        float h[Layout::component_capacity];
      } out;
    };
  };
  __shared__ State states[groups];
  __shared__ int counts[WarpsPerAtom];
  const int warp = threadIdx.x / width;
  const int lane = threadIdx.x % width;
  const int work = (blockIdx.x * blockDim.x + threadIdx.x) / width;
  const int num_chunks = (v.channels + MaxChunk - 1) / MaxChunk;
  const int i = kShare ? blockIdx.x : work / num_chunks;
  const int chunk_id = kShare ? warp : work % num_chunks;
  if (i >= atom_count) return;
  const int c_base = chunk_id * MaxChunk;
  const int chunk_c = (v.channels - c_base) < MaxChunk ? (v.channels - c_base) : MaxChunk;
  constexpr unsigned mask = 0xffffffff;
  State& state = states[warp];

  float dens_reg[MaxChunk][P] = {};
  const int type_i = type[i];
  const int nn_i = nn[i];
  // Each warp owns a channel group and prepares a disjoint neighbor tile.
  for (int start = 0; start < nn_i; start += B * WarpsPerAtom) {
    const int base = start + (kShare ? warp * B : 0);
    const int chunk = (base + B <= nn_i) ? B : (nn_i - base);
    bool is_valid = false;
    int j_act = 0;
    float u_e[3] = {}, sj_e[3] = {};
    float w_e[radial_width] = {}, dw_dummy[radial_width];
    if (lane < chunk) {
      const int slot = (base + lane) * n + i;
      const int j = nl[slot];
      const int type_j = type[j];
      const int pair = type_i * types + type_j;
      float r[3];
      displacement(n, i, j, slot, box, positions, edges, plane, r);
      const float distance = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
      const float cutoff = cutoffs[pair];
      if (distance > 1.0e-12f && distance < cutoff) {
        is_valid = true;
        const float rinv = 1.0f / distance;
        u_e[0] = r[0] * rinv; u_e[1] = r[1] * rinv; u_e[2] = r[2] * rinv;
        radial_fused_chunk<false, radial_width>(
            basis, pair, v.channels, kShare ? 0 : c_base, kShare ? v.channels : chunk_c,
            cutoff, distance, angular, w_e, dw_dummy);
        j_act = active[type_j] != 0 ? 1 : 0;
        if (j_act) {
          sj_e[0] = static_cast<float>(spins[j]);
          sj_e[1] = static_cast<float>(spins[n + j]);
          sj_e[2] = static_cast<float>(spins[2 * n + j]);
        }
      }
    }
    const unsigned valid_bits = __ballot_sync(mask, is_valid);
    const int valid_count = __popc(valid_bits);
    if (is_valid) {
      const int out = __popc(valid_bits & ((1u << lane) - 1u));
      state.batch.act[out] = j_act;
      state.batch.u[out][0] = u_e[0]; state.batch.u[out][1] = u_e[1]; state.batch.u[out][2] = u_e[2];
      #pragma unroll
      for (int ck = 0; ck < radial_width; ++ck) state.batch.w[out][ck] = w_e[ck];
      if (j_act) {
        state.batch.sj[out][0] = sj_e[0]; state.batch.sj[out][1] = sj_e[1]; state.batch.sj[out][2] = sj_e[2];
      }
    }
    __syncwarp(mask);

    const bool do_y = lane < valid_count;
    const bool do_phi = (lane >= B && lane < B + valid_count) && (state.batch.act[lane - B] != 0);
    if constexpr (kMaxSpinL == kMaxL) {
      if (do_y || do_phi) {
        const int id = do_y ? lane : (lane - B);
        const float* vec = do_y ? state.batch.u[id] : state.batch.sj[id];
        float* dst = do_y ? state.batch.y[id] : state.batch.phi[id];
        spherical_values_fast<kMaxL>(vec, dst, do_phi);
      }
    } else {
      if (do_y) {
        spherical_values_fast<kMaxL>(state.batch.u[lane], state.batch.y[lane]);
      } else if (do_phi) {
        const int id = lane - B;
        spherical_values_fast<kMaxSpinL>(state.batch.sj[id], state.batch.phi[id], true);
      }
    }
    if (do_phi) {
      const int id = lane - B;
      expand_primitives_inplace(v, state.batch.sj[id], state.batch.phi[id]);
    }
    if constexpr (kShare) {
      if (lane == 0) counts[warp] = valid_count;
      __syncthreads();
    } else {
      __syncwarp(mask);
    }

    if (lane < G) {
      #pragma unroll 1
      for (int source = 0; source < WarpsPerAtom; ++source) {
        const auto& tile = states[kShare ? source : warp].batch;
        const int size = kShare ? counts[source] : valid_count;
        for (int e = 0; e < size; ++e) {
          const float y_g = tile.y[e][lane];
          const int act = tile.act[e];
          #pragma unroll
          for (int ck = 0; ck < MaxChunk; ++ck) {
            if (ck < chunk_c) {
              const float wy = tile.w[e][(kShare ? c_base : 0) + ck] * y_g;
              dens_reg[ck][0] += wy;
              if (act) {
                #pragma unroll
                for (int a = 1; a < P; ++a) {
                  if (a < v.spin_components) {
                    dens_reg[ck][a] += wy * tile.phi[e][a];
                  }
                }
              }
            }
          }
        }
      }
    }
    if constexpr (kShare) {
      __syncthreads();
    } else {
      __syncwarp(mask);
    }
  }

  if (lane == 0) {
    float si[3];
    read_spin(n, i, type, active, spins, si);
    spherical_values_fast<kMaxSpinL>(si, state.out.phi_i, true);
    expand_primitives_inplace(v, si, state.out.phi_i);
    if (c_base == 0) {
      int column = structural_dim;
      for (int p = 1; p < v.primitive_count; ++p)
        if (v.primitive(p).l == 0) q[(column++) * n + i] = state.out.phi_i[v.primitive(p).offset];
    }
  }
  const int geometry_count = (v.lmax + 1) * (v.lmax + 1);
  const int* fwd_offsets =
      coop_index + (geometry_count + v.spin_components + 1 + v.term_count + 26 + v.harmonic_count);
  const float* weights = parameters + types * types * v.channels * (basis + 1);
  const float* center = weights + v.path_count * v.channels;

  for (int ck = 0; ck < chunk_c; ++ck) {
    const int c = c_base + ck;
    if (lane < G) {
      #pragma unroll
      for (int a = 0; a < P; ++a) {
        if (a < v.spin_components) {
          float val = dens_reg[0][a];
          if constexpr (MaxChunk > 1) {
            if (ck == 1) val = dens_reg[1][a];
          }
          state.out.density[a][lane] = val;
        }
      }
    }
    __syncwarp(mask);
    if (kMaxL > 2 && projection.neighbor_weights) {
      for (int r = lane; r < v.components; r += width) {
        const ProjectionRow row = projection.rows[r];
        float acc = 0.0f;
        for (int k = 0; k < row.count; ++k) {
          const int index = row.begin + (k * v.channels + c) * width;
          const ProjectionTerm t = projection.terms[index];
          const float local = state.out.density[0][t.input] * state.out.phi_i[t.center_spin];
          acc += t.weight * local;
          acc += projection.neighbor_weights[index] * state.out.density[t.center_spin][t.input];
        }
        state.out.h[row.output] = acc;
      }
    } else {
      for (int m = lane; m < v.components; m += width) {
        float acc = 0.0f;
        for (int k = fwd_offsets[m]; k < fwd_offsets[m + 1]; ++k) {
          const CompactTerm ct = fwd_terms[k];
          const int geom = static_cast<int>(ct.packed & 0x1fu);
          const int spin = static_cast<int>((ct.packed >> 5) & 0x3fu);
          const int nb = static_cast<int>((ct.packed >> 11) & 0x1u);
          const int path = static_cast<int>((ct.packed >> 22) & 0x3ffu);
          const float product = nb
              ? state.out.density[spin][geom]
              : state.out.density[0][geom] * state.out.phi_i[spin];
          acc += weights[path * v.channels + c] * ct.coefficient * product;
        }
        state.out.h[m] = acc;
      }
    }
    __syncwarp(mask);
    if (lane == 0) {
      for (int t = 0; t < v.center_count; ++t) {
        const Center term = v.center(t);
        state.out.h[term.output] += center[term.weight * v.channels + c] * state.out.phi_i[term.primitive];
      }
    }
    __syncwarp(mask);
    for (int m = lane; m < v.components; m += width) {
      moments[(c * v.components + m) * n + i] = state.out.h[m];
    }
    for (int k = lane; k < v.sector_count; k += width) {
      const Sector sector = v.sector(k);
      float norm = 0.0f;
      for (int m = 0; m < sector.size; ++m) {
        const float hm = state.out.h[sector.offset + m];
        norm += hm * hm;
      }
      q[(structural_dim + sector.norm_column + c) * n + i] = norm / sector.size;
      if (sector.scalar_column >= 0) {
        q[(structural_dim + sector.scalar_column + c) * n + i] = state.out.h[sector.offset];
      }
    }
    __syncwarp(mask);
  }
}
} // namespace nep_adapters::spin_density
