/* Adapted from GPUMD c516 cd6ed6b9. SPDX-License-Identifier: LGPL-3.0-or-later */
#pragma once

namespace nep_adapters::spin_density {

// A spin rank l follows the lower ranks of the same degree. The gap grows by
// the number of homogeneous monomials of degree l-2 at each new rank.
__host__ __device__ constexpr int spin_rank_padding(int l) {
  return (l - 1) * l * (l + 1) / 6;
}

// Closed-form e3nn component-normalized real solid harmonics for l <= 4.
// Exact match to the monomial table in engines/common/spin_density_tables.hpp.
template<int MaxL>
__device__ __forceinline__ void spherical_values_fast(const float* x, float* y_val, bool spin = false) {
  static_assert(MaxL >= 0 && MaxL <= 4);
  const float ux = x[0], uy = x[1], uz = x[2];
  y_val[0] = 1.0f;
  if constexpr (MaxL >= 1) {
    constexpr float c1 = 1.7320508075688772f;
    y_val[1] = c1 * ux;
    y_val[2] = c1 * uy;
    y_val[3] = c1 * uz;
  }
  if constexpr (MaxL >= 2) {
    if (spin) y_val += spin_rank_padding(2) - spin_rank_padding(1);
    const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
    const float r2xz = x2 + z2;
    constexpr float c2a = 3.8729833462074170f;
    constexpr float c2b = 1.1180339887498949f;
    constexpr float c2c = 2.2360679774997898f;
    constexpr float c2d = 1.9364916731037085f;
    y_val[4] = c2a * ux * uz;
    y_val[5] = c2a * ux * uy;
    y_val[6] = c2c * y2 - c2b * r2xz;
    y_val[7] = c2a * uy * uz;
    y_val[8] = c2d * (z2 - x2);
    if constexpr (MaxL >= 3) {
      if (spin) y_val += spin_rank_padding(3) - spin_rank_padding(2);
      constexpr float c3a = 6.2749501990055663f;
      constexpr float c3b = 2.0916500663351880f;
      constexpr float c3c = 10.246950765959587f;
      constexpr float c3d = 6.4807406984078559f;
      constexpr float c3e = 1.6201851746019647f;
      constexpr float c3f = 2.6457513110645934f;
      constexpr float c3g = 3.9686269665968879f;
      constexpr float c3h = 5.1234753829797963f;
      const float x3 = x2 * ux, y3 = y2 * uy, z3 = z2 * uz;
      y_val[9] = c3a * ux * z2 - c3b * x3;
      y_val[10] = c3c * ux * uy * uz;
      y_val[11] = ux * (c3d * y2 - c3e * r2xz);
      y_val[12] = c3f * y3 - c3g * uy * r2xz;
      y_val[13] = uz * (c3d * y2 - c3e * r2xz);
      y_val[14] = c3h * uy * (z2 - x2);
      y_val[15] = c3b * z3 - c3a * x2 * uz;
      if constexpr (MaxL >= 4) {
        if (spin) y_val += spin_rank_padding(4) - spin_rank_padding(3);
        constexpr float c4a = 8.8741196746494264f;
        constexpr float c4b = 18.824850597016678f;
        constexpr float c4c = 6.2749501990055663f;
        constexpr float c4d = 20.124611797498094f;
        constexpr float c4e = 3.3541019662496834f;
        constexpr float c4f = 9.4868329805051452f;
        constexpr float c4g = 7.1151247353788563f;
        constexpr float c4h = 10.062305898749043f;
        constexpr float c4i = 1.6770509831248412f;
        constexpr float c4j = 2.2185299186623557f;
        constexpr float c4k = 13.311179511974146f;
        const float x4 = x2 * x2, y4 = y2 * y2, z4 = z2 * z2;
        y_val[16] = c4a * ux * uz * (z2 - x2);
        y_val[17] = uy * (c4b * ux * z2 - c4c * x3);
        y_val[18] = ux * uz * (c4d * y2 - c4e * r2xz);
        y_val[19] = ux * uy * (c4f * y2 - c4g * r2xz);
        y_val[20] = 3.0f * y4 - 9.0f * y2 * r2xz + 1.125f * r2xz * r2xz;
        y_val[21] = uy * uz * (c4f * y2 - c4g * r2xz);
        y_val[22] = c4h * y2 * (z2 - x2) + c4i * (x4 - z4);
        y_val[23] = uy * (c4c * z3 - c4b * x2 * uz);
        y_val[24] = c4j * (x4 + z4) - c4k * x2 * z2;
      }
    }
  }
}

template<int MaxL, class ValueT>
__device__ __forceinline__ void spherical_with_deriv_fast(const float* x, ValueT* y, bool spin = false) {
  static_assert(MaxL >= 0 && MaxL <= 4);
  const float ux = x[0], uy = x[1], uz = x[2];
  y[0] = {1.0f, {0.0f, 0.0f, 0.0f}};
  if constexpr (MaxL >= 1) {
    constexpr float c1 = 1.7320508075688772f;
    y[1] = {c1 * ux, {c1, 0.0f, 0.0f}};
    y[2] = {c1 * uy, {0.0f, c1, 0.0f}};
    y[3] = {c1 * uz, {0.0f, 0.0f, c1}};
  }
  if constexpr (MaxL >= 2) {
    if (spin) y += spin_rank_padding(2) - spin_rank_padding(1);
    const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
    const float r2xz = x2 + z2;
    constexpr float c2a = 3.8729833462074170f;
    constexpr float c2b = 1.1180339887498949f;
    constexpr float c2c = 2.2360679774997898f;
    constexpr float c2d = 1.9364916731037085f;
    y[4] = {c2a * ux * uz, {c2a * uz, 0.0f, c2a * ux}};
    y[5] = {c2a * ux * uy, {c2a * uy, c2a * ux, 0.0f}};
    y[6] = {c2c * y2 - c2b * r2xz, {-2.0f * c2b * ux, 2.0f * c2c * uy, -2.0f * c2b * uz}};
    y[7] = {c2a * uy * uz, {0.0f, c2a * uz, c2a * uy}};
    y[8] = {c2d * (z2 - x2), {-2.0f * c2d * ux, 0.0f, 2.0f * c2d * uz}};
    if constexpr (MaxL >= 3) {
      if (spin) y += spin_rank_padding(3) - spin_rank_padding(2);
      constexpr float c3a = 6.2749501990055663f;
      constexpr float c3b = 2.0916500663351880f;
      constexpr float c3c = 10.246950765959587f;
      constexpr float c3d = 6.4807406984078559f;
      constexpr float c3e = 1.6201851746019647f;
      constexpr float c3f = 2.6457513110645934f;
      constexpr float c3g = 3.9686269665968879f;
      constexpr float c3h = 5.1234753829797963f;
      const float x3 = x2 * ux, y3 = y2 * uy, z3 = z2 * uz;
      const float xy = ux * uy, xz = ux * uz, yz = uy * uz;
      y[9] = {c3a * ux * z2 - c3b * x3,
              {c3a * z2 - 3.0f * c3b * x2, 0.0f, 2.0f * c3a * xz}};
      y[10] = {c3c * xy * uz, {c3c * yz, c3c * xz, c3c * xy}};
      y[11] = {ux * (c3d * y2 - c3e * r2xz),
               {c3d * y2 - c3e * (3.0f * x2 + z2), 2.0f * c3d * xy, -2.0f * c3e * xz}};
      y[12] = {c3f * y3 - c3g * uy * r2xz,
               {-2.0f * c3g * xy, 3.0f * c3f * y2 - c3g * r2xz, -2.0f * c3g * yz}};
      y[13] = {uz * (c3d * y2 - c3e * r2xz),
               {-2.0f * c3e * xz, 2.0f * c3d * yz, c3d * y2 - c3e * (x2 + 3.0f * z2)}};
      y[14] = {c3h * uy * (z2 - x2),
               {-2.0f * c3h * xy, c3h * (z2 - x2), 2.0f * c3h * yz}};
      y[15] = {c3b * z3 - c3a * x2 * uz,
               {-2.0f * c3a * xz, 0.0f, 3.0f * c3b * z2 - c3a * x2}};
      if constexpr (MaxL >= 4) {
        if (spin) y += spin_rank_padding(4) - spin_rank_padding(3);
        constexpr float c4a = 8.8741196746494264f;
        constexpr float c4b = 18.824850597016678f;
        constexpr float c4c = 6.2749501990055663f;
        constexpr float c4d = 20.124611797498094f;
        constexpr float c4e = 3.3541019662496834f;
        constexpr float c4f = 9.4868329805051452f;
        constexpr float c4g = 7.1151247353788563f;
        constexpr float c4h = 10.062305898749043f;
        constexpr float c4i = 1.6770509831248412f;
        constexpr float c4j = 2.2185299186623557f;
        constexpr float c4k = 13.311179511974146f;
        const float x4 = x2 * x2, y4 = y2 * y2, z4 = z2 * z2;
        const float xyz = xy * uz;
        y[16] = {c4a * xz * (z2 - x2),
                 {c4a * uz * (z2 - 3.0f * x2), 0.0f, c4a * ux * (3.0f * z2 - x2)}};
        y[17] = {uy * (c4b * ux * z2 - c4c * x3),
                 {c4b * uy * z2 - 3.0f * c4c * x2 * uy, c4b * ux * z2 - c4c * x3, 2.0f * c4b * xyz}};
        y[18] = {xz * (c4d * y2 - c4e * r2xz),
                 {c4d * y2 * uz - c4e * uz * (3.0f * x2 + z2), 2.0f * c4d * xyz,
                  c4d * ux * y2 - c4e * ux * (x2 + 3.0f * z2)}};
        y[19] = {xy * (c4f * y2 - c4g * r2xz),
                 {c4f * y3 - c4g * uy * (3.0f * x2 + z2), 3.0f * c4f * ux * y2 - c4g * ux * r2xz,
                  -2.0f * c4g * xyz}};
        y[20] = {3.0f * y4 - 9.0f * y2 * r2xz + 1.125f * r2xz * r2xz,
                 {4.5f * ux * r2xz - 18.0f * ux * y2, 12.0f * y3 - 18.0f * uy * r2xz,
                  4.5f * uz * r2xz - 18.0f * y2 * uz}};
        y[21] = {yz * (c4f * y2 - c4g * r2xz),
                 {-2.0f * c4g * xyz, 3.0f * c4f * y2 * uz - c4g * uz * r2xz,
                  c4f * y3 - c4g * uy * (x2 + 3.0f * z2)}};
        y[22] = {c4h * y2 * (z2 - x2) + c4i * (x4 - z4),
                 {4.0f * c4i * x3 - 2.0f * c4h * ux * y2, 2.0f * c4h * uy * (z2 - x2),
                  2.0f * c4h * y2 * uz - 4.0f * c4i * z3}};
        y[23] = {uy * (c4c * z3 - c4b * x2 * uz),
                 {-2.0f * c4b * xyz, c4c * z3 - c4b * x2 * uz, 3.0f * c4c * uy * z2 - c4b * x2 * uy}};
        y[24] = {c4j * (x4 + z4) - c4k * x2 * z2,
                 {4.0f * c4j * x3 - 2.0f * c4k * ux * z2, 0.0f, 4.0f * c4j * z3 - 2.0f * c4k * x2 * uz}};
      }
    }
  }
}

template<class ValueT>
__device__ __forceinline__ ValueT component_harmonic_fast(const float* x, int comp) {
  const float ux = x[0], uy = x[1], uz = x[2];
  if (comp == 0) return {1.0f, {0.0f, 0.0f, 0.0f}};
  constexpr float c1 = 1.7320508075688772f;
  if (comp == 1) return {c1 * ux, {c1, 0.0f, 0.0f}};
  if (comp == 2) return {c1 * uy, {0.0f, c1, 0.0f}};
  if (comp == 3) return {c1 * uz, {0.0f, 0.0f, c1}};
  const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
  const float r2xz = x2 + z2;
  constexpr float c2a = 3.8729833462074170f;
  constexpr float c2b = 1.1180339887498949f;
  constexpr float c2c = 2.2360679774997898f;
  constexpr float c2d = 1.9364916731037085f;
  if (comp == 4) return {c2a * ux * uz, {c2a * uz, 0.0f, c2a * ux}};
  if (comp == 5) return {c2a * ux * uy, {c2a * uy, c2a * ux, 0.0f}};
  if (comp == 6) return {c2c * y2 - c2b * r2xz, {-2.0f * c2b * ux, 2.0f * c2c * uy, -2.0f * c2b * uz}};
  if (comp == 7) return {c2a * uy * uz, {0.0f, c2a * uz, c2a * uy}};
  if (comp == 8) return {c2d * (z2 - x2), {-2.0f * c2d * ux, 0.0f, 2.0f * c2d * uz}};
  const float x3 = x2 * ux, y3 = y2 * uy, z3 = z2 * uz;
  const float xy = ux * uy, xz = ux * uz, yz = uy * uz;
  constexpr float c3a = 6.2749501990055663f;
  constexpr float c3b = 2.0916500663351880f;
  constexpr float c3c = 10.246950765959587f;
  constexpr float c3d = 6.4807406984078559f;
  constexpr float c3e = 1.6201851746019647f;
  constexpr float c3f = 2.6457513110645934f;
  constexpr float c3g = 3.9686269665968879f;
  constexpr float c3h = 5.1234753829797963f;
  if (comp == 9) return {c3a * ux * z2 - c3b * x3, {c3a * z2 - 3.0f * c3b * x2, 0.0f, 2.0f * c3a * xz}};
  if (comp == 10) return {c3c * xy * uz, {c3c * yz, c3c * xz, c3c * xy}};
  if (comp == 11) return {ux * (c3d * y2 - c3e * r2xz), {c3d * y2 - c3e * (3.0f * x2 + z2), 2.0f * c3d * xy, -2.0f * c3e * xz}};
  if (comp == 12) return {c3f * y3 - c3g * uy * r2xz, {-2.0f * c3g * xy, 3.0f * c3f * y2 - c3g * r2xz, -2.0f * c3g * yz}};
  if (comp == 13) return {uz * (c3d * y2 - c3e * r2xz), {-2.0f * c3e * xz, 2.0f * c3d * yz, c3d * y2 - c3e * (x2 + 3.0f * z2)}};
  if (comp == 14) return {c3h * uy * (z2 - x2), {-2.0f * c3h * xy, c3h * (z2 - x2), 2.0f * c3h * yz}};
  if (comp == 15) return {c3b * z3 - c3a * x2 * uz, {-2.0f * c3a * xz, 0.0f, 3.0f * c3b * z2 - c3a * x2}};
  const float x4 = x2 * x2, y4 = y2 * y2, z4 = z2 * z2;
  const float xyz = xy * uz;
  constexpr float c4a = 8.8741196746494264f;
  constexpr float c4b = 18.824850597016678f;
  constexpr float c4c = 6.2749501990055663f;
  constexpr float c4d = 20.124611797498094f;
  constexpr float c4e = 3.3541019662496834f;
  constexpr float c4f = 9.4868329805051452f;
  constexpr float c4g = 7.1151247353788563f;
  constexpr float c4h = 10.062305898749043f;
  constexpr float c4i = 1.6770509831248412f;
  constexpr float c4j = 2.2185299186623557f;
  constexpr float c4k = 13.311179511974146f;
  switch (comp) {
    case 16: return {c4a * xz * (z2 - x2), {c4a * uz * (z2 - 3.0f * x2), 0.0f, c4a * ux * (3.0f * z2 - x2)}};
    case 17: return {uy * (c4b * ux * z2 - c4c * x3), {c4b * uy * z2 - 3.0f * c4c * x2 * uy, c4b * ux * z2 - c4c * x3, 2.0f * c4b * xyz}};
    case 18: return {xz * (c4d * y2 - c4e * r2xz), {c4d * y2 * uz - c4e * uz * (3.0f * x2 + z2), 2.0f * c4d * xyz, c4d * ux * y2 - c4e * ux * (x2 + 3.0f * z2)}};
    case 19: return {xy * (c4f * y2 - c4g * r2xz), {c4f * y3 - c4g * uy * (3.0f * x2 + z2), 3.0f * c4f * ux * y2 - c4g * ux * r2xz, -2.0f * c4g * xyz}};
    case 20: return {3.0f * y4 - 9.0f * y2 * r2xz + 1.125f * r2xz * r2xz, {4.5f * ux * r2xz - 18.0f * ux * y2, 12.0f * y3 - 18.0f * uy * r2xz, 4.5f * uz * r2xz - 18.0f * y2 * uz}};
    case 21: return {yz * (c4f * y2 - c4g * r2xz), {-2.0f * c4g * xyz, 3.0f * c4f * y2 * uz - c4g * uz * r2xz, c4f * y3 - c4g * uy * (x2 + 3.0f * z2)}};
    case 22: return {c4h * y2 * (z2 - x2) + c4i * (x4 - z4), {4.0f * c4i * x3 - 2.0f * c4h * ux * y2, 2.0f * c4h * uy * (z2 - x2), 2.0f * c4h * y2 * uz - 4.0f * c4i * z3}};
    case 23: return {uy * (c4c * z3 - c4b * x2 * uz), {-2.0f * c4b * xyz, c4c * z3 - c4b * x2 * uz, 3.0f * c4c * uy * z2 - c4b * x2 * uy}};
    case 24: return {c4j * (x4 + z4) - c4k * x2 * z2, {4.0f * c4j * x3 - 2.0f * c4k * ux * z2, 0.0f, 4.0f * c4j * z3 - 2.0f * c4k * x2 * uz}};
    default: return {};
  }
}

__device__ __forceinline__ float component_harmonic_value_fast(const float* x, int comp) {
  const float ux = x[0], uy = x[1], uz = x[2];
  if (comp == 0) return 1.0f;
  constexpr float c1 = 1.7320508075688772f;
  if (comp == 1) return c1 * ux;
  if (comp == 2) return c1 * uy;
  if (comp == 3) return c1 * uz;
  const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
  const float r2xz = x2 + z2;
  constexpr float c2a = 3.8729833462074170f;
  constexpr float c2b = 1.1180339887498949f;
  constexpr float c2c = 2.2360679774997898f;
  constexpr float c2d = 1.9364916731037085f;
  if (comp == 4) return c2a * ux * uz;
  if (comp == 5) return c2a * ux * uy;
  if (comp == 6) return c2c * y2 - c2b * r2xz;
  if (comp == 7) return c2a * uy * uz;
  if (comp == 8) return c2d * (z2 - x2);
  const float x3 = x2 * ux, y3 = y2 * uy, z3 = z2 * uz;
  constexpr float c3a = 6.2749501990055663f;
  constexpr float c3b = 2.0916500663351880f;
  constexpr float c3c = 10.246950765959587f;
  constexpr float c3d = 6.4807406984078559f;
  constexpr float c3e = 1.6201851746019647f;
  constexpr float c3f = 2.6457513110645934f;
  constexpr float c3g = 3.9686269665968879f;
  constexpr float c3h = 5.1234753829797963f;
  if (comp == 9) return c3a * ux * z2 - c3b * x3;
  if (comp == 10) return c3c * ux * uy * uz;
  if (comp == 11) return ux * (c3d * y2 - c3e * r2xz);
  if (comp == 12) return c3f * y3 - c3g * uy * r2xz;
  if (comp == 13) return uz * (c3d * y2 - c3e * r2xz);
  if (comp == 14) return c3h * uy * (z2 - x2);
  if (comp == 15) return c3b * z3 - c3a * x2 * uz;
  const float x4 = x2 * x2, y4 = y2 * y2, z4 = z2 * z2;
  constexpr float c4a = 8.8741196746494264f;
  constexpr float c4b = 18.824850597016678f;
  constexpr float c4c = 6.2749501990055663f;
  constexpr float c4d = 20.124611797498094f;
  constexpr float c4e = 3.3541019662496834f;
  constexpr float c4f = 9.4868329805051452f;
  constexpr float c4g = 7.1151247353788563f;
  constexpr float c4h = 10.062305898749043f;
  constexpr float c4i = 1.6770509831248412f;
  constexpr float c4j = 2.2185299186623557f;
  constexpr float c4k = 13.311179511974146f;
  switch (comp) {
    case 16: return c4a * ux * uz * (z2 - x2);
    case 17: return uy * (c4b * ux * z2 - c4c * x3);
    case 18: return ux * uz * (c4d * y2 - c4e * r2xz);
    case 19: return ux * uy * (c4f * y2 - c4g * r2xz);
    case 20: return 3.0f * y4 - 9.0f * y2 * r2xz + 1.125f * r2xz * r2xz;
    case 21: return uy * uz * (c4f * y2 - c4g * r2xz);
    case 22: return c4h * y2 * (z2 - x2) + c4i * (x4 - z4);
    case 23: return uy * (c4c * z3 - c4b * x2 * uz);
    case 24: return c4j * (x4 + z4) - c4k * x2 * z2;
    default: return 0.0f;
  }
}

}  // namespace nep_adapters::spin_density
