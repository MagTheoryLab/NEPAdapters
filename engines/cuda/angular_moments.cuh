#pragma once

#include "angular_harmonics.cuh"
#include "model_protocol.hpp"

#include <cuda_runtime.h>

namespace nep_adapters::cuda_backend {
namespace {

__device__ __forceinline__ void accumulate_s_l1(
    float x,
    float y,
    float z,
    float gn,
    float* s) {
  s[0] += z * gn;
  s[1] += x * gn;
  s[2] += y * gn;
}

__device__ __forceinline__ void accumulate_s_l2(
    float x,
    float y,
    float z,
    float gn,
    float* s) {
  s[3] += (-1.0f + 3.0f * z * z) * gn;
  s[4] += z * x * gn;
  s[5] += z * y * gn;
  s[6] += (x * x - y * y) * gn;
  s[7] += (2.0f * x * y) * gn;
}

__device__ __forceinline__ void accumulate_s_l3(
    float x,
    float y,
    float z,
    float gn,
    float* s) {
  const float x2_minus_y2 = x * x - y * y;
  const float two_xy = 2.0f * x * y;
  const float x3_minus_3xy2 = x * x2_minus_y2 - y * two_xy;
  const float three_x2y_minus_y3 = x * two_xy + y * x2_minus_y2;
  s[8] += (-3.0f * z + 5.0f * z * z * z) * gn;
  s[9] += (-1.0f + 5.0f * z * z) * x * gn;
  s[10] += (-1.0f + 5.0f * z * z) * y * gn;
  s[11] += z * x2_minus_y2 * gn;
  s[12] += z * two_xy * gn;
  s[13] += x3_minus_3xy2 * gn;
  s[14] += three_x2y_minus_y3 * gn;
}

__device__ __forceinline__ void accumulate_s_l4(
    float x,
    float y,
    float z,
    float gn,
    float* s) {
  const float z2 = z * z;
  const float x2_minus_y2 = x * x - y * y;
  const float two_xy = 2.0f * x * y;
  const float x3_minus_3xy2 = x * x2_minus_y2 - y * two_xy;
  const float three_x2y_minus_y3 = x * two_xy + y * x2_minus_y2;
  const float x4_minus_6x2y2_plus_y4 =
      x * x3_minus_3xy2 - y * three_x2y_minus_y3;
  const float four_x3y_minus_4xy3 =
      x * three_x2y_minus_y3 + y * x3_minus_3xy2;
  s[15] += (3.0f - 30.0f * z2 + 35.0f * z2 * z2) * gn;
  s[16] += (-3.0f * z + 7.0f * z * z2) * x * gn;
  s[17] += (-3.0f * z + 7.0f * z * z2) * y * gn;
  s[18] += (-1.0f + 7.0f * z2) * x2_minus_y2 * gn;
  s[19] += (-1.0f + 7.0f * z2) * two_xy * gn;
  s[20] += z * x3_minus_3xy2 * gn;
  s[21] += z * three_x2y_minus_y3 * gn;
  s[22] += x4_minus_6x2y2_plus_y4 * gn;
  s[23] += four_x3y_minus_4xy3 * gn;
}

__device__ __forceinline__ float find_q_l1(const float* s) {
  return 0.238732414637843f * s[0] * s[0] +
         2.0f *
             (0.119366207318922f * s[1] * s[1] +
              0.119366207318922f * s[2] * s[2]);
}

__device__ __forceinline__ float find_q_l2(const float* s) {
  return 0.099471839432435f * s[3] * s[3] +
         2.0f *
             (0.596831036594608f * s[4] * s[4] +
              0.596831036594608f * s[5] * s[5] +
              0.149207759148652f * s[6] * s[6] +
              0.149207759148652f * s[7] * s[7]);
}

__device__ __forceinline__ float find_q_l3(const float* s) {
  return 0.139260575205408f * s[8] * s[8] +
         2.0f *
             (0.104445431404056f * s[9] * s[9] +
              0.104445431404056f * s[10] * s[10] +
              1.044454314040563f * s[11] * s[11] +
              1.044454314040563f * s[12] * s[12] +
              0.174075719006761f * s[13] * s[13] +
              0.174075719006761f * s[14] * s[14]);
}

__device__ __forceinline__ float find_q_l4(const float* s) {
  return 0.011190581936149f * s[15] * s[15] +
         2.0f *
             (0.223811638722978f * s[16] * s[16] +
              0.223811638722978f * s[17] * s[17] +
              0.111905819361489f * s[18] * s[18] +
              0.111905819361489f * s[19] * s[19] +
              1.566681471060845f * s[20] * s[20] +
              1.566681471060845f * s[21] * s[21] +
              0.195835183882606f * s[22] * s[22] +
              0.195835183882606f * s[23] * s[23]);
}

__device__ __forceinline__ float find_q_222(const float* s) {
  return -0.007499480826664f * s[3] * s[3] * s[3] +
         -0.134990654879954f * s[3] * (s[4] * s[4] + s[5] * s[5]) +
         0.067495327439977f * s[3] * (s[6] * s[6] + s[7] * s[7]) +
         0.404971964639861f * s[6] * (s[5] * s[5] - s[4] * s[4]) +
         -0.809943929279723f * s[4] * s[5] * s[7];
}

__device__ __forceinline__ float find_q_1111(const float* s) {
  const float s0_sq = s[0] * s[0];
  const float s12_sq = s[1] * s[1] + s[2] * s[2];
  return 0.026596810706114f * s0_sq * s0_sq +
         0.053193621412227f * s0_sq * s12_sq +
         0.026596810706114f * s12_sq * s12_sq;
}

__device__ __forceinline__ float find_q_112(const float* s) {
  return 0.027493550848847f * s[0] * s[0] * s[3] +
         0.164961305093080f * s[0] * (s[1] * s[4] + s[2] * s[5]) +
         -0.013746775424423f * s[3] * (s[1] * s[1] + s[2] * s[2]) +
         0.041240326273270f * s[6] * (s[1] * s[1] - s[2] * s[2]) +
         0.082480652546540f * s[1] * s[2] * s[7];
}

__device__ __forceinline__ float find_q_123(const float* s) {
  float value = 0.0f;
  value += -0.168362926992344f *
           (s[12] * s[2] * s[4] - s[11] * s[2] * s[5] +
            s[1] * s[11] * s[4] + s[1] * s[12] * s[5]);
  value += -0.084181463496172f * (s[0] * s[11] * s[6] + s[0] * s[12] * s[7]);
  value += -0.042090731748086f *
           (s[14] * s[2] * s[6] - s[13] * s[2] * s[7] +
            s[1] * s[13] * s[6] + s[1] * s[14] * s[7]);
  value += -0.067345170796937f * (s[10] * s[0] * s[5] + s[0] * s[4] * s[9]);
  value += -0.016836292699234f *
           (s[10] * s[2] * s[3] + s[0] * s[3] * s[8] +
            s[1] * s[3] * s[9]);
  value += -0.008418146349617f *
           (s[10] * s[2] * s[6] - s[10] * s[1] * s[7] -
            s[2] * s[7] * s[9] - s[1] * s[6] * s[9]);
  value += -0.033672585398469f * (-s[2] * s[5] * s[8] - s[1] * s[4] * s[8]);
  return value;
}

__device__ __forceinline__ float find_q_233(const float* s) {
  float value = 0.0f;
  value += 0.008572620635186f * (s[3] * s[8] * s[8]);
  value += 0.009644198214584f * (s[10] * s[10] * s[3] + s[3] * s[9] * s[9]);
  value += 0.019288396429168f * (-s[10] * s[10] * s[6] + s[6] * s[9] * s[9]);
  value += 0.025717861905558f * (s[4] * s[8] * s[9] + s[10] * s[5] * s[8]);
  value += 0.026789439484956f * (-s[13] * s[13] * s[3] - s[14] * s[14] * s[3]);
  value += 0.032147327381947f *
           (-s[14] * s[7] * s[9] - s[13] * s[6] * s[9] -
            s[10] * s[14] * s[6] + s[10] * s[13] * s[7]);
  value += 0.038576792858337f * (s[10] * s[7] * s[9]);
  value += 0.128589309527790f * (-s[11] * s[6] * s[8] - s[12] * s[7] * s[8]);
  value += 0.192883964291685f *
           (s[11] * s[4] * s[9] + s[12] * s[5] * s[9] +
            s[10] * s[12] * s[4] - s[10] * s[11] * s[5]);
  value += 0.321473273819474f *
           (s[12] * s[14] * s[4] + s[11] * s[14] * s[5] +
            s[13] * s[11] * s[4] - s[13] * s[12] * s[5]);
  return value;
}

__device__ __forceinline__ float find_q_134(const float* s) {
  return 0.003645164295772f * (-s[10] * s[15] * s[2] - s[1] * s[15] * s[9]) +
         0.004860219061029f * (s[0] * s[15] * s[8]) +
         0.006075273826286f *
             (-s[1] * s[13] * s[18] - s[1] * s[14] * s[19] -
              s[2] * s[14] * s[18] + s[2] * s[13] * s[19]) +
         0.018225821478859f *
             (-s[10] * s[18] * s[2] + s[1] * s[10] * s[19] +
              s[1] * s[18] * s[9] + s[2] * s[19] * s[9]) +
         0.024301095305146f * (s[1] * s[16] * s[8] + s[2] * s[17] * s[8]) +
         0.036451642957719f *
             (s[0] * s[10] * s[17] + s[0] * s[16] * s[9] -
              s[1] * s[11] * s[16] - s[1] * s[12] * s[17] -
              s[2] * s[12] * s[16] + s[2] * s[11] * s[17]) +
         0.042526916784005f *
             (s[1] * s[13] * s[22] + s[1] * s[14] * s[23] -
              s[2] * s[14] * s[22] + s[2] * s[13] * s[23]) +
         0.072903285915437f * (s[0] * s[11] * s[18] + s[0] * s[12] * s[19]) +
         0.085053833568010f * (s[0] * s[13] * s[20] + s[0] * s[14] * s[21]) +
         0.255161500704030f *
             (s[1] * s[11] * s[20] + s[1] * s[12] * s[21] -
              s[2] * s[12] * s[20] + s[2] * s[11] * s[21]);
}

// A channel contains all orders. Consecutive orders are contiguous in the
// center kernel and separated by atom_capacity in the staged descriptor.
template <int MaxL>
__device__ __forceinline__ void write_angular_channels(
    BodyChannelConfig body, const float* sums, float* first, int channel_stride) {
  int channel = 0;
  const auto write = [&](float value) { first[channel++ * channel_stride] = value; };
  if (body.l_max_3body >= 1) write(find_q_l1(sums));
  if (body.l_max_3body >= 2) write(find_q_l2(sums));
  if (body.l_max_3body >= 3) write(find_q_l3(sums));
  if (body.l_max_3body >= 4) write(find_q_l4(sums));
  if constexpr (MaxL >= 5) write(angular_harmonics::invariant<5>(sums));
  if constexpr (MaxL >= 6) write(angular_harmonics::invariant<6>(sums));
  if constexpr (MaxL >= 7) write(angular_harmonics::invariant<7>(sums));
  if constexpr (MaxL >= 8) write(angular_harmonics::invariant<8>(sums));
  if (body.has_q_222) write(find_q_222(sums));
  if (body.has_q_1111) write(find_q_1111(sums));
  if (body.has_q_112) write(find_q_112(sums));
  if (body.has_q_123) write(find_q_123(sums));
  if (body.has_q_233) write(find_q_233(sums));
  if (body.has_q_134) write(find_q_134(sums));
}

}  // namespace
}  // namespace nep_adapters::cuda_backend
