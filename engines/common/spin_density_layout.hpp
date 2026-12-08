/* Adapted from GPUMD c516 cd6ed6b9. SPDX-License-Identifier: LGPL-3.0-or-later */
#pragma once
#include "spin_density_tables.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <tuple>
#include <vector>

namespace nep_adapters::spin_density {
struct Primitive { int degree, l, offset; };
struct Sector { int l, parity, time, offset, norm_column, scalar_column, size; };
struct Term { int geometry, spin, output, path, neighbor; float coefficient; };
struct alignas(8) CompactTerm {
  std::uint32_t packed;
  float coefficient;
  static inline CompactTerm pack(const Term& t) {
    const std::uint32_t p =
        (static_cast<std::uint32_t>(t.geometry) & 0x1fu) |
        ((static_cast<std::uint32_t>(t.spin) & 0x3fu) << 5) |
        ((static_cast<std::uint32_t>(t.neighbor) & 0x1u) << 11) |
        ((static_cast<std::uint32_t>(t.output) & 0x3ffu) << 12) |
        ((static_cast<std::uint32_t>(t.path) & 0x3ffu) << 22);
    return {p, t.coefficient};
  }
};
struct Center { int primitive, output, weight; };
struct View {
  int channels, order, lmax, primitive_count, spin_components, components;
  int sector_count, term_count, center_count, path_count, local_count, dimension;
  const Primitive* primitives;
  const Sector* sectors;
  const Term* terms;
  const Center* centers;
  const Harmonic* harmonics;
  int harmonic_count;
};
struct Layout {
  static constexpr int kMaxPrimsPerJ = 8;
  struct NoSocGroup {
    int g = 0, j = 0, sec_offset = 0;
    int norm_column = -1, scalar_column = -1, size = 0;
    int center_count = 0;
    int neighbor_count = 0;
    int center_prim_offset[kMaxPrimsPerJ]{};
    int center_path[kMaxPrimsPerJ]{};
    int center_weight_idx[kMaxPrimsPerJ]{};
    int neighbor_prim_offset[kMaxPrimsPerJ]{};
    int neighbor_path[kMaxPrimsPerJ]{};
  };
  struct SocCgEntry {
    std::uint8_t ba = 0, m = 0;  // ba = b * (2*g + 1) + a
    double value = 0.0;
  };
  struct SocBlock {
    int g = 0, j = 0, o = 0;
    int sec_offset = 0;
    int cg_begin = 0, cg_end = 0;
    int center_count = 0;
    int neighbor_count = 0;
    int center_prim_offset[kMaxPrimsPerJ]{};
    int center_path[kMaxPrimsPerJ]{};
    int neighbor_prim_offset[kMaxPrimsPerJ]{};
    int neighbor_path[kMaxPrimsPerJ]{};
  };

  std::vector<Primitive> primitives;
  std::vector<Sector> sectors;
  std::vector<Term> terms;
  std::vector<Center> centers;
  std::vector<NoSocGroup> nosoc_groups;
  std::vector<SocCgEntry> soc_cg_entries;
  std::vector<SocCgEntry> soc_cg_entries_by_ba;
  std::vector<SocBlock> soc_blocks;
  int channels, order, lmax, soc = 1, spin_components = 0, components = 0;
  int path_count = 0, local_count = 0, dimension = 0;
  Layout(int c, int l, int s, int soc_in = 1) : channels(c), order(s), lmax(l), soc(soc_in) {
    for (int d = 0; d <= s; ++d)
      for (int j = d % 2; j <= std::min(d, l); j += 2) {
        primitives.push_back({d, j, spin_components});
        spin_components += 2 * j + 1;
        if (d && j == 0) ++local_count;
      }
    if (!soc) {
      // Keep the spatial and spin irreps separate: each sector transforms as
      // D^g(R_space) x D^j(R_spin). Only its full Frobenius norm is invariant.
      // Degrees with the same spin rank can mix, as can center/neighbor spins.
      dimension = local_count;
      for (int g = 0; g <= l; ++g) {
        for (int j = 0; j <= std::min(l, s); ++j) {
          const int width = (2*g+1)*(2*j+1);
          int scalar = -1;
          if (g == 0 && j == 0) { scalar = dimension; dimension += c; }
          const int offset = components;
          const int norm_col = dimension;
          sectors.push_back({j, g%2 ? -1 : 1, j%2 ? -1 : 1,
                             offset, norm_col, scalar, width});
          dimension += c;
          components += width;
          NoSocGroup group;
          group.g = g;
          group.j = j;
          group.sec_offset = offset;
          group.norm_column = norm_col;
          group.scalar_column = scalar;
          group.size = width;
          for (int p = 0; p < static_cast<int>(primitives.size()); ++p) {
            const auto& primitive = primitives[p];
            if (primitive.l != j) continue;
            for (int site = 0; site < (primitive.degree ? 2 : 1); ++site) {
              if (site == 0) {
                const int idx = group.center_count++;
                group.center_prim_offset[idx] = primitive.offset;
                group.center_path[idx] = path_count;
                group.center_weight_idx[idx] = (g == 0 && p > 0) ? (p - 1) : -1;
              } else {
                const int idx = group.neighbor_count++;
                group.neighbor_prim_offset[idx] = primitive.offset;
                group.neighbor_path[idx] = path_count;
              }
              for (int m = 0; m < 2*g+1; ++m)
                for (int a = 0; a < 2*j+1; ++a)
                  terms.push_back({g*g+m, primitive.offset+a,
                    offset+m*(2*j+1)+a, path_count, site, 1.0f});
              ++path_count;
            }
            // An on-site spin tensor has spatial rank zero only.
            if (g == 0 && p > 0)
              for (int a = 0; a < 2*j+1; ++a)
                centers.push_back({primitive.offset+a, offset+a, p-1});
          }
          nosoc_groups.push_back(group);
        }
      }
      return;
    }
    using Key = std::tuple<int, int, int>;
    std::vector<Key> keys;
    for (int g = 0; g <= l; ++g)
      for (const auto& p : primitives)
        for (int o = std::abs(g - p.l); o <= std::min(g + p.l, l); ++o)
          keys.emplace_back(o, g % 2 ? -1 : 1, p.degree % 2 ? -1 : 1);
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    dimension = local_count;
    for (const auto& key : keys) {
      int j, parity, time;
      std::tie(j, parity, time) = key;
      int scalar = -1;
      if (key == Key(0, 1, 1)) { scalar = dimension; dimension += c; }
      sectors.push_back({j, parity, time, components, dimension, scalar, 2*j+1});
      dimension += c;
      components += 2 * j + 1;
    }
    const int l_span = l + 1;
    std::vector<int> block_index(static_cast<std::size_t>(l_span) * l_span * l_span, -1);
    for (int g = 0; g <= l; ++g)
      for (const auto& p : primitives)
        for (int site = 0; site < (p.degree ? 2 : 1); ++site)
          for (int o = std::abs(g - p.l); o <= std::min(g + p.l, l); ++o) {
            const Key key(o, g % 2 ? -1 : 1, p.degree % 2 ? -1 : 1);
            const auto& sector = sectors[std::lower_bound(keys.begin(), keys.end(), key) - keys.begin()];
            const std::size_t flat =
                (static_cast<std::size_t>(g) * l_span + static_cast<std::size_t>(p.l)) * l_span +
                static_cast<std::size_t>(o);
            int bi = block_index[flat];
            if (bi < 0) {
              bi = static_cast<int>(soc_blocks.size());
              block_index[flat] = bi;
              SocBlock blk;
              blk.g = g;
              blk.j = p.l;
              blk.o = o;
              blk.sec_offset = sector.offset;
              blk.cg_begin = static_cast<int>(soc_cg_entries.size());
              const int dg_blk = 2 * g + 1;
              for (const auto& cg : couplings) {
                if (cg.l1 == g && cg.l2 == p.l && cg.lout == o) {
                  soc_cg_entries.push_back({
                      static_cast<std::uint8_t>(cg.b * dg_blk + cg.a),
                      static_cast<std::uint8_t>(cg.m),
                      static_cast<double>(static_cast<float>(cg.value))});
                }
              }
              std::sort(
                  soc_cg_entries.begin() + blk.cg_begin,
                  soc_cg_entries.end(),
                  [](const SocCgEntry& lhs, const SocCgEntry& rhs) {
                    return lhs.m != rhs.m ? lhs.m < rhs.m : lhs.ba < rhs.ba;
                  });
              blk.cg_end = static_cast<int>(soc_cg_entries.size());
              soc_cg_entries_by_ba.insert(
                  soc_cg_entries_by_ba.end(),
                  soc_cg_entries.begin() + blk.cg_begin,
                  soc_cg_entries.end());
              std::sort(
                  soc_cg_entries_by_ba.begin() + blk.cg_begin,
                  soc_cg_entries_by_ba.end(),
                  [](const SocCgEntry& lhs, const SocCgEntry& rhs) {
                    return lhs.ba != rhs.ba ? lhs.ba < rhs.ba : lhs.m < rhs.m;
                  });
              soc_blocks.push_back(blk);
            }
            auto& blk = soc_blocks[static_cast<std::size_t>(bi)];
            if (site == 0) {
              const int idx = blk.center_count++;
              blk.center_prim_offset[idx] = p.offset;
              blk.center_path[idx] = path_count;
            } else {
              const int idx = blk.neighbor_count++;
              blk.neighbor_prim_offset[idx] = p.offset;
              blk.neighbor_path[idx] = path_count;
            }
            for (const auto& cg : couplings)
              if (cg.l1 == g && cg.l2 == p.l && cg.lout == o)
                terms.push_back({g*g+cg.a, p.offset+cg.b, sector.offset+cg.m,
                                 path_count, site, static_cast<float>(cg.value)});
            ++path_count;
          }
    for (const auto& sector : sectors)
      for (int p = 1; p < static_cast<int>(primitives.size()); ++p) {
        const auto& primitive = primitives[p];
        if (sector.l == primitive.l && sector.parity == 1 &&
            sector.time == (primitive.degree % 2 ? -1 : 1))
          for (int m = 0; m < 2 * primitive.l + 1; ++m)
            centers.push_back({primitive.offset+m, sector.offset+m, p-1});
      }
  }
  int tail_parameter_count() const {
    return channels * (path_count + static_cast<int>(primitives.size()) - 1);
  }
  int parameter_count(int radial_channels) const {
    return channels * radial_channels + tail_parameter_count();
  }
  int independent_parameter_count(int types, int basis_count) const {
    return types * types * channels * basis_count + tail_parameter_count();
  }
};
} // namespace nep_adapters::spin_density
