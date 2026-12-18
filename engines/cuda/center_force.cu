#include <stdexcept>
#include <string>

#include "angular_moments.cuh"
#include "angular_pull.cuh"
#include "force_pipeline.hpp"
#include "structure_dispatch.hpp"

namespace nep_adapters::cuda_backend {
namespace {

static_assert(structure::center_threads == 4 * 32);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
  return x;
}

// One block owns a center. Each lane keeps its edge derivatives across the network.
template <int Orders, int Radial>
__global__ void center_pipeline(DeviceModelView model, DeviceWorkspaceView workspace,
                                const float* transposed, const int* centers, int types,
                                int radial_basis_count, int angular_basis_count, int dim,
                                int hidden, int version, BodyChannelConfig body) {
  const int atom = centers[blockIdx.x], lane = threadIdx.x, warp = lane >> 5,
            warp_lane = lane & 31, stride = workspace.atom_capacity;
  const int type = workspace.types[atom], radial_neighbors = workspace.nn_radial[atom],
            angular_neighbors = workspace.nn_angular[atom];
  if (type < 0 || type >= types)
    return;
  __shared__ float radial_sums[4][Radial], q[structure::center_threads],
      delta[structure::center_threads], fp[structure::center_threads], energies[4],
      output[4][12];
  __shared__ float harmonics[structure::angular_slots][25],
      edge_weights[structure::angular_slots][Orders], sums[Orders][24], pulls[Orders][24];
  const double* p = workspace.positions_soa3;
  int radial_neighbor = 0, angular_neighbor = 0;
  float xr[3] = {}, xa[3] = {}, u[3] = {}, radial_g[Radial] = {}, radial_deriv[Radial] = {},
        angular_g[Orders] = {}, angular_deriv[Orders] = {};
  float radial_scale = 0, inv_r = 0, inv_cutoff = 0;
  if (lane < radial_neighbors) {
    radial_neighbor = workspace.nl_radial_slot_major[atom + stride * lane];
    int tj = workspace.types[radial_neighbor], pair = type * types + tj;
    float r2 = 0;
#pragma unroll
    for (int v = 0; v < 3; v++) {
      xr[v] = p[stride * v + radial_neighbor] - p[stride * v + atom];
      r2 += xr[v] * xr[v];
    }
    float r = sqrtf(r2), rc = model.cutoff_radial_pair[pair];
    radial_scale = r > 0 ? 1.f / (r * rc) : 0.f;
    CenterMajorAngularCoefficients c{model.descriptor_coefficients, types * types, pair};
    evaluate_angular_radial_response<Radial>(radial_basis_count, rc, r, c, radial_g,
                                             radial_deriv);
  }
#pragma unroll
  for (int n = 0; n < Radial; n++) {
    float z = warp_sum(radial_g[n]);
    if (warp_lane == 0)
      radial_sums[warp][n] = z;
  }
  // Start angular edges from the opposite end so separate warps can work in parallel.
  const int slot = structure::center_threads - 1 - lane;
  if (slot < angular_neighbors) {
    angular_neighbor = workspace.nl_angular_slot_major[atom + stride * slot];
    int tj = workspace.types[angular_neighbor], pair = type * types + tj;
    float r2 = 0;
#pragma unroll
    for (int v = 0; v < 3; v++) {
      xa[v] = p[stride * v + angular_neighbor] - p[stride * v + atom];
      r2 += xa[v] * xa[v];
    }
    float r = sqrtf(r2), rc = model.cutoff_angular_pair[pair];
    inv_r = r > 0 ? 1.f / r : 0.f;
    inv_cutoff = 1.f / rc;
    CenterMajorAngularCoefficients c{model.angular_coefficients_center_type_major +
                                         type * Orders * angular_basis_count * types,
                                     types, tj};
    evaluate_angular_radial_response<Orders>(angular_basis_count, rc, r, c, angular_g,
                                             angular_deriv);
#pragma unroll
    for (int n = 0; n < Orders; n++) edge_weights[slot][n] = angular_g[n];
#pragma unroll
    for (int v = 0; v < 3; v++) u[v] = xa[v] * inv_r;
    float y[24] = {};
    accumulate_s_l1(u[0], u[1], u[2], 1.f, y);
    accumulate_s_l2(u[0], u[1], u[2], 1.f, y);
    accumulate_s_l3(u[0], u[1], u[2], 1.f, y);
    accumulate_s_l4(u[0], u[1], u[2], 1.f, y);
#pragma unroll
    for (int h = 0; h < 24; h++) harmonics[slot][h] = y[h];
  }
  __syncthreads();
  if (lane < Radial)
    q[lane] = radial_sums[0][lane] + radial_sums[1][lane] + radial_sums[2][lane] +
              radial_sums[3][lane];
  for (int v = lane; v < Orders * 24; v += structure::center_threads) {
    int n = v / 24, h = v % 24;
    float sum = 0;
#pragma unroll 4
    for (int j = 0; j < angular_neighbors; j++) sum += harmonics[j][h] * edge_weights[j][n];
    sums[n][h] = sum;
  }
  __syncthreads();
  if (lane < Orders) {
    int c = Radial + lane;
    const float* s = sums[lane];
    q[c] = find_q_l1(s);
    c += Orders;
    if (body.l_max_3body >= 2) {
      q[c] = find_q_l2(s);
      c += Orders;
    }
    if (body.l_max_3body >= 3) {
      q[c] = find_q_l3(s);
      c += Orders;
    }
    if (body.l_max_3body >= 4) {
      q[c] = find_q_l4(s);
      c += Orders;
    }
    if (body.has_q_222) {
      q[c] = find_q_222(s);
      c += Orders;
    }
    if (body.has_q_1111) {
      q[c] = find_q_1111(s);
      c += Orders;
    }
    if (body.has_q_112) {
      q[c] = find_q_112(s);
      c += Orders;
    }
    if (body.has_q_123) {
      q[c] = find_q_123(s);
      c += Orders;
    }
    if (body.has_q_233) {
      q[c] = find_q_233(s);
      c += Orders;
    }
    if (body.has_q_134) {
      q[c] = find_q_134(s);
    }
  }
  __syncthreads();

  // The two layouts make consecutive threads read consecutive weights in both passes.
  int len = (dim + 2) * hidden + (version == 5);
  auto weights = model.ann_type_major_qscaled + len * type;
  float energy = 0;
  if (lane < hidden) {
    float dot = 0;
#pragma unroll 8
    for (int d = 0; d < dim; d++)
      dot += transposed[(type * dim + d) * hidden + lane] * q[d];
    float val = tanhf(dot - weights[dim * hidden + lane]),
          w1 = weights[dim * hidden + hidden + lane];
    delta[lane] = w1 * (1 - val * val);
    energy = val * w1;
  }
  energy = warp_sum(energy);
  if (!warp_lane)
    energies[warp] = energy;
  __syncthreads();
  if (!lane)
    workspace.potential[atom] = double(energies[0] + energies[1] + energies[2] +
                                       energies[3] - (version == 5 ? weights[len - 1] : 0) -
                                       model.ann_type_major_qscaled[types * len]) +
                                (model.spin_baseline ? model.spin_baseline[type] : 0.);
  if (lane < dim) {
    float z = 0;
#pragma unroll 8
    for (int h = 0; h < hidden; h++) z += delta[h] * weights[h * dim + lane];
    fp[lane] = z;
  }
  __syncthreads();
  if (lane < Orders) {
    float f[10] = {};
#pragma unroll
    for (int c = 0; c < 10; ++c)
      if (Radial + lane + c * Orders < dim)
        f[c] = fp[Radial + lane + c * Orders];
    build_angular_pull(body.l_max_3body, body.has_q_222, body.has_q_1111, body.has_q_112,
                       body.has_q_123, body.has_q_233, body.has_q_134, sums[lane], f,
                       pulls[lane]);
  }
  __syncthreads();

  // Scatter neighbor forces once per edge, then sum the center contribution.
  float fa[3] = {}, fr[3] = {};
  if (lane < radial_neighbors) {
    float scale = 0;
#pragma unroll
    for (int n = 0; n < Radial; n++) scale += fp[n] * radial_deriv[n];
#pragma unroll
    for (int v = 0; v < 3; v++) {
      fr[v] = xr[v] * (scale * radial_scale);
      atomicAdd(workspace.force_soa3 + v * stride + radial_neighbor, -double(fr[v]));
    }
  }
  if (slot < angular_neighbors) {
    float radial = 0, grad[3] = {};
#pragma unroll
    for (int h = 0; h < 24; h++) {
      float g = 0, d = 0;
#pragma unroll
      for (int n = 0; n < Orders; n++) {
        float z = pulls[n][h];
        g += z * angular_g[n];
        d += z * angular_deriv[n];
      }
      accumulate_angular_component(h, g, d, u, radial, grad);
    }
    float proj = grad[0] * u[0] + grad[1] * u[1] + grad[2] * u[2];
#pragma unroll
    for (int v = 0; v < 3; v++) {
      fa[v] = radial * inv_cutoff * u[v] + (grad[v] - u[v] * proj) * inv_r;
      atomicAdd(workspace.force_soa3 + v * stride + angular_neighbor, -double(fa[v]));
    }
  }

  // Force, then the internal nine-component virial.
#pragma unroll
  for (int v = 0; v < 12; v++) {
    constexpr int X[] = {0, 1, 2, 0, 0, 1, 1, 2, 2};
    constexpr int Y[] = {0, 1, 2, 1, 2, 2, 0, 0, 1};
    float z;
    if (v < 3)
      z = fr[v] + fa[v];
    else
      z = -xr[X[v - 3]] * fr[Y[v - 3]] - xa[X[v - 3]] * fa[Y[v - 3]];
    z = warp_sum(z);
    if (warp_lane == 0)
      output[warp][v] = z;
  }
  __syncthreads();
  if (lane < 12) {
    float v = output[0][lane] + output[1][lane] + output[2][lane] + output[3][lane];
    if (lane < 3)
      atomicAdd(workspace.force_soa3 + stride * lane + atom, double(v));
    else
      workspace.virial_soa9[(lane - 3) * stride + atom] = double(v);
  }
}

}  // namespace

void compute_center_forces(const ModelProtocol& p, const ForceEvaluationRequest& request,
                           const DeviceModelView& model,
                           const DeviceWorkspaceView& workspace, cudaStream_t stream) {
  const size_t forward_size =
      static_cast<size_t>(p.num_types) * p.hidden_neurons * p.descriptor_dim;
  if (!model.ann_type_major_qscaled ||
      model.ann_type_major_qscaled_count < p.ann_parameter_count + forward_size)
    throw std::runtime_error("missing transposed ANN input weights");
  structure::dispatch_orders(p.n_max_radial, [&](auto radial) {
    structure::dispatch_orders(p.n_max_angular, [&](auto count) {
      if constexpr (decltype(count)::value >= structure::min_center_orders)
        center_pipeline<decltype(count)::value, decltype(radial)::value>
            <<<request.indexed_center_count, structure::center_threads, 0, stream>>>(
                model, workspace, model.ann_type_major_qscaled + p.ann_parameter_count,
                request.indexed_centers, p.num_types, p.basis_size_radial + 1,
                p.basis_size_angular + 1, p.descriptor_dim, p.hidden_neurons, p.version,
                p.body_channels);
    });
  });
  auto status = cudaGetLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("center force kernel: ") +
                             cudaGetErrorString(status));
}
}  // namespace nep_adapters::cuda_backend
