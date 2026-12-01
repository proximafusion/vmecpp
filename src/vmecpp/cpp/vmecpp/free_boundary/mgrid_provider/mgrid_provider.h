// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#ifndef VMECPP_FREE_BOUNDARY_MGRID_PROVIDER_MGRID_PROVIDER_H_
#define VMECPP_FREE_BOUNDARY_MGRID_PROVIDER_MGRID_PROVIDER_H_

#include <Eigen/Dense>
#include <filesystem>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "vmecpp/common/makegrid_lib/makegrid_lib.h"
#include "vmecpp/common/sizes/sizes.h"

namespace vmecpp {

class MGridProvider {
 public:
  MGridProvider();

  // Load an mgrid NetCDF file and accumulate coil contributions weighted by
  // `coil_currents`. When `target_nzeta > 0`, requires `kp % target_nzeta == 0`
  // and keeps only the strided planes `0, stride, 2*stride, ...`
  // (`stride = kp / target_nzeta`), setting `numPhi = target_nzeta`.
  absl::Status LoadFile(const std::filesystem::path& filename,
                        const Eigen::VectorXd& coil_currents,
                        int target_nzeta = 0);

  // May return an error status, when the response table resolution doesn't
  // match coil_currents.size()
  absl::Status LoadFields(
      const makegrid::MagneticFieldResponseTable& magnetic_response_table,
      const Eigen::VectorXd& coil_currents);

  // Interpolate at the points (r[i], phi[i], z[i]); a MagneticFieldFunction.
  // Each phi must lie on the toroidal grid; error if a point is outside the
  // grid in R or Z.
  [[nodiscard]] absl::Status interpolate(const Eigen::VectorXd& r,
                                         const Eigen::VectorXd& phi,
                                         const Eigen::VectorXd& z,
                                         Eigen::VectorXd& m_interpBr,
                                         Eigen::VectorXd& m_interpBp,
                                         Eigen::VectorXd& m_interpBz) const;

  // mgrid internals below

  Eigen::VectorXd bR;
  Eigen::VectorXd bP;
  Eigen::VectorXd bZ;

  int nfp;

  int numR;
  double minR;
  double maxR;
  double deltaR;

  int numZ;
  double minZ;
  double maxZ;
  double deltaZ;

  int numPhi;

  int nextcur;

  std::string mgrid_mode;

  // Names of the coil groups, one per response table, as written by MAKEGRID
  // into the mgrid file's coil_group variable. Empty when the field came from
  // an in-memory response table, which carries no names.
  std::vector<std::string> coil_group_names;

  bool IsLoaded() const { return has_mgrid_loaded_; }

 private:
  // Size the accumulation arrays to the current grid and clear them.
  void ResetAccumulatedField();

  // Add one in-memory response table's contribution, weighted by its current.
  // `contribution_at(linear_index)` returns that circuit's {b_r, b_p, b_z} at
  // one grid point.
  template <typename ContributionAt>
  void AccumulateCircuit(double coil_current, ContributionAt contribution_at) {
    const int num_grid_points = numPhi * numZ * numR;
    for (int linear_index = 0; linear_index < num_grid_points; ++linear_index) {
      const auto [b_r, b_p, b_z] = contribution_at(linear_index);
      AccumulateWeighted(bR[linear_index], b_r, coil_current);
      AccumulateWeighted(bP[linear_index], b_p, coil_current);
      AccumulateWeighted(bZ[linear_index], b_z, coil_current);
    }  // linear_index
  }

  // Add `value * coil_current` to `m_destination`.
  static void AccumulateWeighted(double& m_destination, double value,
                                 double coil_current) {
    m_destination += value * coil_current;
  }

  bool has_mgrid_loaded_;
};

}  // namespace vmecpp

#endif  // VMECPP_FREE_BOUNDARY_MGRID_PROVIDER_MGRID_PROVIDER_H_
