#pragma once

#include "angular_harmonics.cuh"
#include "radial_basis_device.cuh"

#include <cuda_runtime.h>

namespace nep_adapters::cuda_backend {
namespace {

// Only L <= 4 has cross-component derivatives that require shared staging.
constexpr int kCoupledComponents = 24;

__device__ __forceinline__ void add_unit_spherical_derivative_accumulated(
    float gn_scale,
    float gnp_scale,
    float y_value,
    float grad_x,
    float grad_y,
    float grad_z,
    float& radial_sum,
    float* grad_sum) {
  radial_sum += gnp_scale * y_value;
  grad_sum[0] += gn_scale * grad_x;
  grad_sum[1] += gn_scale * grad_y;
  grad_sum[2] += gn_scale * grad_z;
}

struct AngularPullScales {
  float l1[3];
  float l2[5];
  float l3[7];
  float l4[9];
};

__device__ __forceinline__ AngularPullScales find_q1111_pull(
    float fp,
    const float* sum) {
  constexpr float c0 = 0.026596810706114f;
  constexpr float c1 = 0.053193621412227f;
  constexpr float c2 = 0.026596810706114f;
  const float s0_sq = sum[0] * sum[0];
  const float s12_sq = sum[1] * sum[1] + sum[2] * sum[2];
  const float scales[3] = {
      fp * (4.0f * c0 * sum[0] * s0_sq + 2.0f * c1 * sum[0] * s12_sq),
      fp * (2.0f * c1 * s0_sq * sum[1] + 4.0f * c2 * s12_sq * sum[1]),
      fp * (2.0f * c1 * s0_sq * sum[2] + 4.0f * c2 * s12_sq * sum[2]),
  };
  AngularPullScales result = {};
#pragma unroll
  for (int alpha = 0; alpha < 3; ++alpha) {
    result.l1[alpha] = scales[alpha];
  }
  return result;
}

__device__ __forceinline__ AngularPullScales find_q222_pull(
    float fp,
    const float* sum) {
  constexpr float c0 = -0.007499480826664f;
  constexpr float c1 = -0.134990654879954f;
  constexpr float c2 = 0.067495327439977f;
  constexpr float c3 = 0.404971964639861f;
  constexpr float c4 = -0.809943929279723f;
  const float s3 = sum[3];
  const float s4 = sum[4];
  const float s5 = sum[5];
  const float s6 = sum[6];
  const float s7 = sum[7];
  AngularPullScales result = {};
  result.l2[0] = fp *
      (3.0f * c0 * s3 * s3 + c1 * (s4 * s4 + s5 * s5) +
       c2 * (s6 * s6 + s7 * s7));
  result.l2[1] = fp *
      (2.0f * c1 * s3 * s4 - 2.0f * c3 * s6 * s4 + c4 * s5 * s7);
  result.l2[2] = fp *
      (2.0f * c1 * s3 * s5 + 2.0f * c3 * s6 * s5 + c4 * s4 * s7);
  result.l2[3] = fp *
      (2.0f * c2 * s3 * s6 + c3 * (s5 * s5 - s4 * s4));
  result.l2[4] = fp * (2.0f * c2 * s3 * s7 + c4 * s4 * s5);
  return result;
}

__device__ __forceinline__ AngularPullScales find_q112_pull(
    float fp,
    const float* sum) {
  constexpr float c0 = 0.027493550848847f;
  constexpr float c1 = 0.164961305093080f;
  constexpr float c2 = -0.013746775424423f;
  constexpr float c3 = 0.041240326273270f;
  constexpr float c4 = 0.082480652546540f;
  const float s0 = sum[0];
  const float s1 = sum[1];
  const float s2 = sum[2];
  const float s3 = sum[3];
  const float s4 = sum[4];
  const float s5 = sum[5];
  const float s6 = sum[6];
  const float s7 = sum[7];
  const float l1_scales[3] = {
      fp * (2.0f * c0 * s0 * s3 + c1 * (s1 * s4 + s2 * s5)),
      fp * (c1 * s0 * s4 + 2.0f * c2 * s3 * s1 +
            2.0f * c3 * s6 * s1 + c4 * s2 * s7),
      fp * (c1 * s0 * s5 + 2.0f * c2 * s3 * s2 -
            2.0f * c3 * s6 * s2 + c4 * s1 * s7),
  };
  const float l2_scales[5] = {
      fp * (c0 * s0 * s0 + c2 * (s1 * s1 + s2 * s2)),
      fp * c1 * s0 * s1,
      fp * c1 * s0 * s2,
      fp * c3 * (s1 * s1 - s2 * s2),
      fp * c4 * s1 * s2,
  };
  AngularPullScales result = {};
#pragma unroll
  for (int alpha = 0; alpha < 3; ++alpha) {
    result.l1[alpha] = l1_scales[alpha];
  }
#pragma unroll
  for (int alpha = 0; alpha < 5; ++alpha) {
    result.l2[alpha] = l2_scales[alpha];
  }
  return result;
}

__device__ __forceinline__ AngularPullScales find_q123_pull(
    float fp,
    const float* sum) {
  const float s0 = sum[0];
  const float s1 = sum[1];
  const float s2 = sum[2];
  const float s3 = sum[3];
  const float s4 = sum[4];
  const float s5 = sum[5];
  const float s6 = sum[6];
  const float s7 = sum[7];
  const float s8 = sum[8];
  const float s9 = sum[9];
  const float s10 = sum[10];
  const float s11 = sum[11];
  const float s12 = sum[12];
  const float s13 = sum[13];
  const float s14 = sum[14];
  const float l1_scales[3] = {
      fp * (-0.084181463496172f * s11 * s6 -
            0.084181463496172f * s12 * s7 -
            0.067345170796937f * s10 * s5 -
            0.067345170796937f * s4 * s9 -
            0.016836292699234f * s3 * s8),
      fp * (-0.168362926992344f * s11 * s4 -
            0.168362926992344f * s12 * s5 -
            0.042090731748086f * s13 * s6 -
            0.042090731748086f * s14 * s7 -
            0.016836292699234f * s3 * s9 +
            0.008418146349617f * s10 * s7 +
            0.008418146349617f * s6 * s9 +
            0.033672585398469f * s4 * s8),
      fp * (-0.168362926992344f * s12 * s4 +
            0.168362926992344f * s11 * s5 -
            0.042090731748086f * s14 * s6 +
            0.042090731748086f * s13 * s7 -
            0.016836292699234f * s10 * s3 -
            0.008418146349617f * s10 * s6 +
            0.008418146349617f * s7 * s9 +
            0.033672585398469f * s5 * s8),
  };
  const float l2_scales[5] = {
      fp * (-0.016836292699234f * s10 * s2 -
            0.016836292699234f * s0 * s8 -
            0.016836292699234f * s1 * s9),
      fp * (-0.168362926992344f * s12 * s2 -
            0.168362926992344f * s1 * s11 -
            0.067345170796937f * s0 * s9 +
            0.033672585398469f * s1 * s8),
      fp * (0.168362926992344f * s11 * s2 -
            0.168362926992344f * s1 * s12 -
            0.067345170796937f * s10 * s0 +
            0.033672585398469f * s2 * s8),
      fp * (-0.084181463496172f * s0 * s11 -
            0.042090731748086f * s14 * s2 -
            0.042090731748086f * s1 * s13 -
            0.008418146349617f * s10 * s2 +
            0.008418146349617f * s1 * s9),
      fp * (-0.084181463496172f * s0 * s12 +
            0.042090731748086f * s13 * s2 -
            0.042090731748086f * s1 * s14 +
            0.008418146349617f * s10 * s1 +
            0.008418146349617f * s2 * s9),
  };
  const float l3_scales[7] = {
      fp * (-0.016836292699234f * s0 * s3 +
            0.033672585398469f * s2 * s5 +
            0.033672585398469f * s1 * s4),
      fp * (-0.067345170796937f * s0 * s4 -
            0.016836292699234f * s1 * s3 +
            0.008418146349617f * s2 * s7 +
            0.008418146349617f * s1 * s6),
      fp * (-0.067345170796937f * s0 * s5 -
            0.016836292699234f * s2 * s3 -
            0.008418146349617f * s2 * s6 +
            0.008418146349617f * s1 * s7),
      fp * (0.168362926992344f * s2 * s5 -
            0.168362926992344f * s1 * s4 -
            0.084181463496172f * s0 * s6),
      fp * (-0.168362926992344f * s2 * s4 -
            0.168362926992344f * s1 * s5 -
            0.084181463496172f * s0 * s7),
      fp * (0.042090731748086f * s2 * s7 -
            0.042090731748086f * s1 * s6),
      fp * (-0.042090731748086f * s2 * s6 -
            0.042090731748086f * s1 * s7),
  };
  AngularPullScales result = {};
#pragma unroll
  for (int alpha = 0; alpha < 3; ++alpha) {
    result.l1[alpha] = l1_scales[alpha];
  }
#pragma unroll
  for (int alpha = 0; alpha < 5; ++alpha) {
    result.l2[alpha] = l2_scales[alpha];
  }
#pragma unroll
  for (int alpha = 0; alpha < 7; ++alpha) {
    result.l3[alpha] = l3_scales[alpha];
  }
  return result;
}

__device__ __forceinline__ AngularPullScales find_q233_pull(
    float fp,
    const float* sum) {
  const float s3 = sum[3];
  const float s4 = sum[4];
  const float s5 = sum[5];
  const float s6 = sum[6];
  const float s7 = sum[7];
  const float s8 = sum[8];
  const float s9 = sum[9];
  const float s10 = sum[10];
  const float s11 = sum[11];
  const float s12 = sum[12];
  const float s13 = sum[13];
  const float s14 = sum[14];
  const float l2_scales[5] = {
      fp * (0.008572620635186f * s8 * s8 +
            0.009644198214584f * s10 * s10 +
            0.009644198214584f * s9 * s9 -
            0.026789439484956f * s13 * s13 -
            0.026789439484956f * s14 * s14),
      fp * (0.025717861905558f * s8 * s9 +
            0.192883964291685f * s11 * s9 +
            0.192883964291685f * s10 * s12 +
            0.321473273819474f * s12 * s14 +
            0.321473273819474f * s13 * s11),
      fp * (0.025717861905558f * s10 * s8 +
            0.192883964291685f * s12 * s9 -
            0.192883964291685f * s10 * s11 +
            0.321473273819474f * s11 * s14 -
            0.321473273819474f * s13 * s12),
      fp * (-0.019288396429168f * s10 * s10 +
            0.019288396429168f * s9 * s9 -
            0.032147327381947f * s13 * s9 -
            0.032147327381947f * s10 * s14 -
            0.128589309527790f * s11 * s8),
      fp * (-0.032147327381947f * s14 * s9 +
            0.032147327381947f * s10 * s13 +
            0.038576792858337f * s10 * s9 -
            0.128589309527790f * s12 * s8),
  };
  const float l3_scales[7] = {
      fp * (0.017145241270372f * s3 * s8 +
            0.025717861905558f * s4 * s9 +
            0.025717861905558f * s10 * s5 -
            0.128589309527790f * s11 * s6 -
            0.128589309527790f * s12 * s7),
      fp * (0.019288396429168f * s3 * s9 +
            0.038576792858336f * s6 * s9 +
            0.025717861905558f * s4 * s8 -
            0.032147327381947f * s14 * s7 -
            0.032147327381947f * s13 * s6 +
            0.038576792858337f * s10 * s7 +
            0.192883964291685f * s11 * s4 +
            0.192883964291685f * s12 * s5),
      fp * (0.019288396429168f * s10 * s3 -
            0.038576792858336f * s10 * s6 +
            0.025717861905558f * s5 * s8 -
            0.032147327381947f * s14 * s6 +
            0.032147327381947f * s13 * s7 +
            0.038576792858337f * s7 * s9 +
            0.192883964291685f * s12 * s4 -
            0.192883964291685f * s11 * s5),
      fp * (-0.128589309527790f * s6 * s8 +
            0.192883964291685f * s4 * s9 -
            0.192883964291685f * s10 * s5 +
            0.321473273819474f * s14 * s5 +
            0.321473273819474f * s13 * s4),
      fp * (-0.128589309527790f * s7 * s8 +
            0.192883964291685f * s5 * s9 +
            0.192883964291685f * s10 * s4 +
            0.321473273819474f * s14 * s4 -
            0.321473273819474f * s13 * s5),
      fp * (-0.053578878969912f * s13 * s3 -
            0.032147327381947f * s6 * s9 +
            0.032147327381947f * s10 * s7 +
            0.321473273819474f * s11 * s4 -
            0.321473273819474f * s12 * s5),
      fp * (-0.053578878969912f * s14 * s3 -
            0.032147327381947f * s7 * s9 -
            0.032147327381947f * s10 * s6 +
            0.321473273819474f * s12 * s4 +
            0.321473273819474f * s11 * s5),
  };
  AngularPullScales result = {};
#pragma unroll
  for (int alpha = 0; alpha < 5; ++alpha) {
    result.l2[alpha] = l2_scales[alpha];
  }
#pragma unroll
  for (int alpha = 0; alpha < 7; ++alpha) {
    result.l3[alpha] = l3_scales[alpha];
  }
  return result;
}

__device__ __forceinline__ AngularPullScales find_q134_pull(
    float fp,
    const float* sum) {
  const float s0 = sum[0];
  const float s1 = sum[1];
  const float s2 = sum[2];
  const float s8 = sum[8];
  const float s9 = sum[9];
  const float s10 = sum[10];
  const float s11 = sum[11];
  const float s12 = sum[12];
  const float s13 = sum[13];
  const float s14 = sum[14];
  const float s15 = sum[15];
  const float s16 = sum[16];
  const float s17 = sum[17];
  const float s18 = sum[18];
  const float s19 = sum[19];
  const float s20 = sum[20];
  const float s21 = sum[21];
  const float s22 = sum[22];
  const float s23 = sum[23];
  const float l1_scales[3] = {
      fp * (0.004860219061029f * s15 * s8 +
            0.036451642957719f * s10 * s17 +
            0.036451642957719f * s16 * s9 +
            0.072903285915437f * s11 * s18 +
            0.072903285915437f * s12 * s19 +
            0.085053833568010f * s13 * s20 +
            0.085053833568010f * s14 * s21),
      fp * (-0.003645164295772f * s15 * s9 -
            0.006075273826286f * s13 * s18 -
            0.006075273826286f * s14 * s19 +
            0.018225821478859f * s10 * s19 +
            0.018225821478859f * s18 * s9 +
            0.024301095305146f * s16 * s8 -
            0.036451642957719f * s11 * s16 -
            0.036451642957719f * s12 * s17 +
            0.042526916784005f * s13 * s22 +
            0.042526916784005f * s14 * s23 +
            0.255161500704030f * s11 * s20 +
            0.255161500704030f * s12 * s21),
      fp * (-0.003645164295772f * s10 * s15 -
            0.006075273826286f * s14 * s18 +
            0.006075273826286f * s13 * s19 -
            0.018225821478859f * s10 * s18 +
            0.018225821478859f * s19 * s9 +
            0.024301095305146f * s17 * s8 -
            0.036451642957719f * s12 * s16 +
            0.036451642957719f * s11 * s17 -
            0.042526916784005f * s14 * s22 +
            0.042526916784005f * s13 * s23 -
            0.255161500704030f * s12 * s20 +
            0.255161500704030f * s11 * s21),
  };
  const float l3_scales[7] = {
      fp * (0.004860219061029f * s0 * s15 +
            0.024301095305146f * s1 * s16 +
            0.024301095305146f * s2 * s17),
      fp * (-0.003645164295772f * s1 * s15 +
            0.018225821478859f * s1 * s18 +
            0.018225821478859f * s2 * s19 +
            0.036451642957719f * s0 * s16),
      fp * (-0.003645164295772f * s15 * s2 -
            0.018225821478859f * s18 * s2 +
            0.018225821478859f * s1 * s19 +
            0.036451642957719f * s0 * s17),
      fp * (-0.036451642957719f * s1 * s16 +
            0.036451642957719f * s2 * s17 +
            0.072903285915437f * s0 * s18 +
            0.255161500704030f * s1 * s20 +
            0.255161500704030f * s2 * s21),
      fp * (-0.036451642957719f * s1 * s17 -
            0.036451642957719f * s2 * s16 +
            0.072903285915437f * s0 * s19 +
            0.255161500704030f * s1 * s21 -
            0.255161500704030f * s2 * s20),
      fp * (-0.006075273826286f * s1 * s18 +
            0.006075273826286f * s2 * s19 +
            0.042526916784005f * s1 * s22 +
            0.042526916784005f * s2 * s23 +
            0.085053833568010f * s0 * s20),
      fp * (-0.006075273826286f * s1 * s19 -
            0.006075273826286f * s2 * s18 +
            0.042526916784005f * s1 * s23 -
            0.042526916784005f * s2 * s22 +
            0.085053833568010f * s0 * s21),
  };
  const float l4_scales[9] = {
      fp * (-0.003645164295772f * s10 * s2 -
            0.003645164295772f * s1 * s9 +
            0.004860219061029f * s0 * s8),
      fp * (0.024301095305146f * s1 * s8 +
            0.036451642957719f * s0 * s9 -
            0.036451642957719f * s1 * s11 -
            0.036451642957719f * s2 * s12),
      fp * (0.024301095305146f * s2 * s8 +
            0.036451642957719f * s0 * s10 -
            0.036451642957719f * s1 * s12 +
            0.036451642957719f * s2 * s11),
      fp * (-0.006075273826286f * s1 * s13 -
            0.006075273826286f * s2 * s14 -
            0.018225821478859f * s10 * s2 +
            0.018225821478859f * s1 * s9 +
            0.072903285915437f * s0 * s11),
      fp * (-0.006075273826286f * s1 * s14 +
            0.006075273826286f * s2 * s13 +
            0.018225821478859f * s1 * s10 +
            0.018225821478859f * s2 * s9 +
            0.072903285915437f * s0 * s12),
      fp * (0.085053833568010f * s0 * s13 +
            0.255161500704030f * s1 * s11 -
            0.255161500704030f * s2 * s12),
      fp * (0.085053833568010f * s0 * s14 +
            0.255161500704030f * s1 * s12 +
            0.255161500704030f * s2 * s11),
      fp * (0.042526916784005f * s1 * s13 -
            0.042526916784005f * s2 * s14),
      fp * (0.042526916784005f * s1 * s14 +
            0.042526916784005f * s2 * s13),
  };
  AngularPullScales result = {};
#pragma unroll
  for (int alpha = 0; alpha < 3; ++alpha) {
    result.l1[alpha] = l1_scales[alpha];
  }
#pragma unroll
  for (int alpha = 0; alpha < 7; ++alpha) {
    result.l3[alpha] = l3_scales[alpha];
  }
#pragma unroll
  for (int alpha = 0; alpha < 9; ++alpha) {
    result.l4[alpha] = l4_scales[alpha];
  }
  return result;
}

__device__ __forceinline__ int regular_channel(int alpha) {
  if (alpha < 3) {
    return 0;
  }
  if (alpha < 8) {
    return 1;
  }
  if (alpha < 15) {
    return 2;
  }
  return 3;
}

__device__ __forceinline__ float regular_weight(int alpha) {
  switch (alpha) {
    case 0:
      return 2.0f * 0.238732414637843f;
    case 1:
    case 2:
      return 4.0f * 0.119366207318922f;
    case 3:
      return 2.0f * 0.099471839432435f;
    case 4:
    case 5:
      return 4.0f * 0.596831036594608f;
    case 6:
    case 7:
      return 4.0f * 0.149207759148652f;
    case 8:
      return 2.0f * 0.139260575205408f;
    case 9:
    case 10:
      return 4.0f * 0.104445431404056f;
    case 11:
    case 12:
      return 4.0f * 1.044454314040563f;
    case 13:
    case 14:
      return 4.0f * 0.174075719006761f;
    case 15:
      return 2.0f * 0.011190581936149f;
    case 16:
    case 17:
      return 4.0f * 0.223811638722978f;
    case 18:
    case 19:
      return 4.0f * 0.111905819361489f;
    case 20:
    case 21:
      return 4.0f * 1.566681471060845f;
    default:
      return 4.0f * 0.195835183882606f;
  }
}

__device__ __forceinline__ int regular_channel_extended(int alpha) {
  if (alpha < 35) {
    return 4;
  }
  if (alpha < 48) {
    return 5;
  }
  if (alpha < 63) {
    return 6;
  }
  return 7;
}

__device__ __forceinline__ float regular_weight_extended(int alpha) {
  const int channel = regular_channel_extended(alpha);
  const int first_component = (channel + 1) * (channel + 1) - 1;
  const float multiplicity = alpha == first_component ? 2.0f : 4.0f;
  return multiplicity * angular_harmonics::kC3B[alpha];
}

__device__ __forceinline__ void add_pull_scales(
    const AngularPullScales& source,
    float* target) {
#pragma unroll
  for (int alpha = 0; alpha < 3; ++alpha) {
    target[alpha] += source.l1[alpha];
  }
#pragma unroll
  for (int alpha = 0; alpha < 5; ++alpha) {
    target[3 + alpha] += source.l2[alpha];
  }
#pragma unroll
  for (int alpha = 0; alpha < 7; ++alpha) {
    target[8 + alpha] += source.l3[alpha];
  }
#pragma unroll
  for (int alpha = 0; alpha < 9; ++alpha) {
    target[15 + alpha] += source.l4[alpha];
  }
}

__device__ __noinline__ void build_angular_pull(
    int l_max_3body,
    int has_q_222,
    int has_q_1111,
    int has_q_112,
    int has_q_123,
    int has_q_233,
    int has_q_134,
    const float* sum,
    const float* fp_channels,
    float* pull) {
  const int abc_count = (l_max_3body + 1) * (l_max_3body + 1) - 1;
#pragma unroll
  for (int alpha = 0; alpha < kCoupledComponents; ++alpha) {
    pull[alpha] = alpha < abc_count
        ? regular_weight(alpha) * sum[alpha] *
              fp_channels[regular_channel(alpha)]
        : 0.0f;
  }

  int channel = l_max_3body;
  if (has_q_222) {
    add_pull_scales(find_q222_pull(fp_channels[channel], sum), pull);
    ++channel;
  }
  if (has_q_1111) {
    add_pull_scales(find_q1111_pull(fp_channels[channel], sum), pull);
    ++channel;
  }
  if (has_q_112) {
    add_pull_scales(find_q112_pull(fp_channels[channel], sum), pull);
    ++channel;
  }
  if (has_q_123) {
    add_pull_scales(find_q123_pull(fp_channels[channel], sum), pull);
    ++channel;
  }
  if (has_q_233) {
    add_pull_scales(find_q233_pull(fp_channels[channel], sum), pull);
    ++channel;
  }
  if (has_q_134) {
    add_pull_scales(find_q134_pull(fp_channels[channel], sum), pull);
  }
}

__device__ __forceinline__ void accumulate_angular_component(
    int alpha,
    float gn_scale,
    float gnp_scale,
    const float* unit,
    float& radial_sum,
    float* grad_sum) {
  const float x = unit[0];
  const float y = unit[1];
  const float z = unit[2];
  const float x2 = x * x;
  const float y2 = y * y;
  const float z2 = z * z;
  const float x2_minus_y2 = x2 - y2;
  const float two_xy = 2.0f * x * y;
  const float x3_minus_3xy2 = x * x2_minus_y2 - y * two_xy;
  const float three_x2y_minus_y3 = x * two_xy + y * x2_minus_y2;

  switch (alpha) {
    case 0:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, z, 0.0f, 0.0f, 1.0f, radial_sum, grad_sum);
      break;
    case 1:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, x, 1.0f, 0.0f, 0.0f, radial_sum, grad_sum);
      break;
    case 2:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, y, 0.0f, 1.0f, 0.0f, radial_sum, grad_sum);
      break;
    case 3:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, -1.0f + 3.0f * z2,
          0.0f, 0.0f, 6.0f * z, radial_sum, grad_sum);
      break;
    case 4:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, z * x, z, 0.0f, x, radial_sum, grad_sum);
      break;
    case 5:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, z * y, 0.0f, z, y, radial_sum, grad_sum);
      break;
    case 6:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, x2_minus_y2,
          2.0f * x, -2.0f * y, 0.0f, radial_sum, grad_sum);
      break;
    case 7:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, two_xy,
          2.0f * y, 2.0f * x, 0.0f, radial_sum, grad_sum);
      break;
    case 8:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, -3.0f * z + 5.0f * z * z2,
          0.0f, 0.0f, -3.0f + 15.0f * z2, radial_sum, grad_sum);
      break;
    case 9: {
      const float a = -1.0f + 5.0f * z2;
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, a * x,
          a, 0.0f, 10.0f * x * z, radial_sum, grad_sum);
      break;
    }
    case 10: {
      const float a = -1.0f + 5.0f * z2;
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, a * y,
          0.0f, a, 10.0f * y * z, radial_sum, grad_sum);
      break;
    }
    case 11:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, z * x2_minus_y2,
          2.0f * x * z, -2.0f * y * z, x2_minus_y2,
          radial_sum, grad_sum);
      break;
    case 12:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, z * two_xy,
          2.0f * y * z, 2.0f * x * z, two_xy,
          radial_sum, grad_sum);
      break;
    case 13:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, x3_minus_3xy2,
          3.0f * x2 - 3.0f * y2, -6.0f * x * y, 0.0f,
          radial_sum, grad_sum);
      break;
    case 14:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, three_x2y_minus_y3,
          6.0f * x * y, 3.0f * x2 - 3.0f * y2, 0.0f,
          radial_sum, grad_sum);
      break;
    case 15:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, 3.0f - 30.0f * z2 + 35.0f * z2 * z2,
          0.0f, 0.0f, -60.0f * z + 140.0f * z * z2,
          radial_sum, grad_sum);
      break;
    case 16: {
      const float z_factor = -3.0f * z + 7.0f * z * z2;
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, z_factor * x,
          z_factor, 0.0f, (-3.0f + 21.0f * z2) * x,
          radial_sum, grad_sum);
      break;
    }
    case 17: {
      const float z_factor = -3.0f * z + 7.0f * z * z2;
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, z_factor * y,
          0.0f, z_factor, (-3.0f + 21.0f * z2) * y,
          radial_sum, grad_sum);
      break;
    }
    case 18: {
      const float a = -1.0f + 7.0f * z2;
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, a * x2_minus_y2,
          2.0f * x * a, -2.0f * y * a, 14.0f * z * x2_minus_y2,
          radial_sum, grad_sum);
      break;
    }
    case 19: {
      const float a = -1.0f + 7.0f * z2;
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, a * two_xy,
          2.0f * y * a, 2.0f * x * a, 14.0f * z * two_xy,
          radial_sum, grad_sum);
      break;
    }
    case 20:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, z * x3_minus_3xy2,
          z * (3.0f * x2 - 3.0f * y2), z * (-6.0f * x * y),
          x3_minus_3xy2, radial_sum, grad_sum);
      break;
    case 21:
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, z * three_x2y_minus_y3,
          z * 6.0f * x * y, z * (3.0f * x2 - 3.0f * y2),
          three_x2y_minus_y3, radial_sum, grad_sum);
      break;
    case 22: {
      const float value = x * x3_minus_3xy2 - y * three_x2y_minus_y3;
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, value,
          4.0f * x * x2 - 12.0f * x * y2,
          -12.0f * x2 * y + 4.0f * y * y2, 0.0f,
          radial_sum, grad_sum);
      break;
    }
    default: {
      const float value = x * three_x2y_minus_y3 + y * x3_minus_3xy2;
      add_unit_spherical_derivative_accumulated(
          gn_scale, gnp_scale, value,
          12.0f * x2 * y - 4.0f * y * y2,
          4.0f * x * x2 - 12.0f * x * y2, 0.0f,
          radial_sum, grad_sum);
      break;
    }
  }
}

// Keep the model-size specialization inside reusable fixed-extent primitives;
// the pull construction and edge traversal remain one algorithm.
struct TypePairAngularCoefficients {
  const float* pair = nullptr;

  __device__ __forceinline__ float load(
      int n, int k, int basis_count) const {
    return pair[n * basis_count + k];
  }
};

struct CenterMajorAngularCoefficients {
  const float* center = nullptr;
  int num_types = 0;
  int neighbor_type = 0;

  __device__ __forceinline__ float load(
      int n, int k, int basis_count) const {
    return center[
        (n * basis_count + k) * num_types + neighbor_type];
  }
};

template <int NCount, typename Coefficients>
__device__ __forceinline__ void accumulate_angular_radial_basis(
    int basis_count,
    int k,
    float fn,
    float fnp,
    const Coefficients& coefficients,
    float (&gn)[NCount],
    float (&gnp)[NCount]) {
#pragma unroll
  for (int n = 0; n < NCount; ++n) {
    const float coefficient = coefficients.load(n, k, basis_count);
    gn[n] += fn * coefficient;
    gnp[n] += fnp * coefficient;
  }
}

template <int NCount, typename Coefficients>
__device__ __forceinline__ void evaluate_angular_radial_response(
    int basis_count,
    float cutoff_angular,
    float r,
    const Coefficients& coefficients,
    float (&gn)[NCount],
    float (&gnp)[NCount]) {
  if (r >= cutoff_angular) {
    return;
  }
  float r_scaled = 0.0f;
  float fc = 0.0f;
  float dfc_dx = 0.0f;
  radial_basis::cutoff_value_and_scaled_derivative(
      cutoff_angular, r, r_scaled, fc, dfc_dx);
  accumulate_angular_radial_basis<NCount>(
      basis_count,
      0,
      fc,
      dfc_dx,
      coefficients,
      gn,
      gnp);
  if (basis_count == 1) {
    return;
  }

  const float radial_offset = r_scaled - 1.0f;
  const float x = 2.0f * radial_offset * radial_offset - 1.0f;
  float fn = (x + 1.0f) * 0.5f;
  float fnp = 2.0f * radial_offset * fc + fn * dfc_dx;
  fn *= fc;
  accumulate_angular_radial_basis<NCount>(
      basis_count,
      1,
      fn,
      fnp,
      coefficients,
      gn,
      gnp);

  float t0 = 1.0f;
  float t1 = x;
  float u0 = 1.0f;
  float u1 = 2.0f * x;
  for (int k = 2; k < basis_count; ++k) {
    const float t2 = 2.0f * x * t1 - t0;
    fn = (t2 + 1.0f) * 0.5f;
    fnp = static_cast<float>(k) * u1 * 2.0f * radial_offset;
    fnp = fnp * fc + fn * dfc_dx;
    fn *= fc;
    accumulate_angular_radial_basis<NCount>(
        basis_count,
        k,
        fn,
        fnp,
        coefficients,
        gn,
        gnp);

    t0 = t1;
    t1 = t2;
    const float u2 = 2.0f * x * u1 - u0;
    u0 = u1;
    u1 = u2;
  }
}

}  // namespace
}  // namespace nep_adapters::cuda_backend
