// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#include "vmecpp/free_boundary/mgrid_provider/mgrid_provider.h"

#include <netcdf.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/strings/str_format.h"
#include "util/netcdf_io/netcdf_io.h"
#include "vmecpp/common/makegrid_lib/makegrid_lib.h"
#include "vmecpp/common/util/util.h"

namespace vmecpp {

using netcdf_io::NetcdfCheckArray3DShape;
using netcdf_io::NetcdfReadArray3DSlab;
using netcdf_io::NetcdfReadDouble;
using netcdf_io::NetcdfReadInt;
using netcdf_io::NetcdfReadString;

namespace {

// The product of the given grid dimensions, rejected when it does not fit the
// int the field arrays are indexed with.
absl::StatusOr<int> CheckedGridPointCount(const std::string& grid_name,
                                          std::initializer_list<int> sizes) {
  int product = 1;
  for (const int size : sizes) {
    if (size <= 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "The %s grid has a non-positive dimension %d.", grid_name, size));
    }
    if (product > std::numeric_limits<int>::max() / size) {
      return absl::OutOfRangeError(
          absl::StrFormat("The %s grid has more than %d points.", grid_name,
                          std::numeric_limits<int>::max()));
    }
    product *= size;
  }
  return product;
}

// Owns an open NetCDF file id and closes it in the destructor unless Close()
// already did.
class ScopedNcFile {
 public:
  explicit ScopedNcFile(int ncid) : ncid_(ncid) {}
  ~ScopedNcFile() {
    if (ncid_ >= 0) {
      nc_close(ncid_);
    }
  }

  ScopedNcFile(const ScopedNcFile&) = delete;
  ScopedNcFile& operator=(const ScopedNcFile&) = delete;

  int get() const { return ncid_; }

  absl::Status Close() {
    if (ncid_ < 0) {
      return absl::OkStatus();
    }
    const absl::Status status =
        nc_close(ncid_) == NC_NOERR
            ? absl::OkStatus()
            : absl::InternalError("Failed to close NetCDF file.");
    // A failed close is not retried by the destructor.
    ncid_ = -1;
    return status;
  }

 private:
  int ncid_ = -1;
};

}  // namespace

void MGridProvider::ResetAccumulatedField() {
  const int num_grid_points = numPhi * numZ * numR;
  bR.setZero(num_grid_points);
  bP.setZero(num_grid_points);
  bZ.setZero(num_grid_points);
}

MGridProvider::MGridProvider() {
  nfp = -1;

  numR = -1;
  minR = 0.0;
  maxR = 0.0;
  deltaR = 0.0;

  numZ = -1;
  minZ = 0.0;
  maxZ = 0.0;
  deltaZ = 0.0;

  numPhi = -1;

  nextcur = -1;

  has_mgrid_loaded_ = false;

  mgrid_mode = "";
}

absl::Status MGridProvider::LoadFile(const std::filesystem::path& filename,
                                     const Eigen::VectorXd& coil_currents,
                                     int target_nzeta) {
  // Reject an impossible striding request before touching the file system.
  if (target_nzeta < 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("target_nzeta must be >= 0, but is %d.", target_nzeta));
  }

  {  // try to open file in order to check if it is accessible
    if (!std::filesystem::exists(filename)) {
      return absl::NotFoundError(
          absl::StrFormat("Could not find '%s'.", filename.string()));
    }
    std::ifstream fp(filename);
    if (!fp.is_open()) {
      return absl::PermissionDeniedError(absl::StrFormat(
          "Mgrid file '%s' exists, but could not be opened for reading.",
          filename.string()));
    }
  }

  int ncid = 0;
  // path::c_str() is wchar_t* on Windows; nc_open takes a narrow string.
  const std::string filename_str = filename.string();
  if (nc_open(filename_str.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) {
    return absl::InternalError(
        absl::StrFormat("NetCDF couldn't open '%s', despite passing "
                        "preconditions. The file may be corrupted.",
                        filename.string()));
  }

  // The handle is closed on every path, including exceptions.
  ScopedNcFile nc_file(ncid);

  auto with_context = [&filename](const absl::Status& s) {
    return absl::Status(s.code(),
                        absl::StrFormat("While reading mgrid file '%s': %s",
                                        filename.string(), s.message()));
  };

  absl::StatusOr<int> nfp_or = NetcdfReadInt(nc_file.get(), "nfp");

  absl::StatusOr<int> num_r_or = NetcdfReadInt(nc_file.get(), "ir");
  absl::StatusOr<double> min_r_or = NetcdfReadDouble(nc_file.get(), "rmin");
  absl::StatusOr<double> max_r_or = NetcdfReadDouble(nc_file.get(), "rmax");

  absl::StatusOr<int> num_z_or = NetcdfReadInt(nc_file.get(), "jz");
  absl::StatusOr<double> min_z_or = NetcdfReadDouble(nc_file.get(), "zmin");
  absl::StatusOr<double> max_z_or = NetcdfReadDouble(nc_file.get(), "zmax");

  absl::StatusOr<int> num_phi_or = NetcdfReadInt(nc_file.get(), "kp");

  absl::StatusOr<int> nextcur_or = NetcdfReadInt(nc_file.get(), "nextcur");

  absl::StatusOr<std::string> mgrid_mode_or =
      NetcdfReadString(nc_file.get(), "mgrid_mode");

  absl::Status read_status;
  read_status.Update(nfp_or.status());
  read_status.Update(num_r_or.status());
  read_status.Update(min_r_or.status());
  read_status.Update(max_r_or.status());
  read_status.Update(num_z_or.status());
  read_status.Update(min_z_or.status());
  read_status.Update(max_z_or.status());
  read_status.Update(num_phi_or.status());
  read_status.Update(nextcur_or.status());
  read_status.Update(mgrid_mode_or.status());
  if (!read_status.ok()) {
    return with_context(read_status);
  }

  // The grid and the coil count size everything below; validate them like
  // IsValidMakegridParameters does.
  absl::Status header_status;
  if (*nfp_or < 1) {
    header_status.Update(absl::InvalidArgumentError(
        absl::StrFormat("nfp must be > 0, but is %d", *nfp_or)));
  }
  if (*nextcur_or < 1) {
    header_status.Update(absl::InvalidArgumentError(
        absl::StrFormat("nextcur must be > 0, but is %d", *nextcur_or)));
  }
  if (*num_r_or < 2) {
    header_status.Update(absl::InvalidArgumentError(
        absl::StrFormat("ir must be > 1, but is %d", *num_r_or)));
  }
  if (*num_z_or < 2) {
    header_status.Update(absl::InvalidArgumentError(
        absl::StrFormat("jz must be > 1, but is %d", *num_z_or)));
  }
  if (*num_phi_or < 1) {
    header_status.Update(absl::InvalidArgumentError(
        absl::StrFormat("kp must be > 0, but is %d", *num_phi_or)));
  }
  if (*max_r_or <= *min_r_or) {
    header_status.Update(absl::InvalidArgumentError(
        absl::StrFormat("R grid extent must be positive, but is from rmin = "
                        "% .3e to rmax = % .3e",
                        *min_r_or, *max_r_or)));
  }
  if (*max_z_or <= *min_z_or) {
    header_status.Update(absl::InvalidArgumentError(
        absl::StrFormat("Z grid extent must be positive, but is from zmin = "
                        "% .3e to zmax = % .3e",
                        *min_z_or, *max_z_or)));
  }
  if (!header_status.ok()) {
    return with_context(header_status);
  }

  // On-disk kp is file_num_phi; resolved_num_phi is the retained plane count.
  // target_nzeta == 0 keeps all planes.
  const int file_num_phi = *num_phi_or;
  int phi_stride = 1;
  int resolved_num_phi = file_num_phi;
  if (target_nzeta > 0) {
    if (file_num_phi < target_nzeta) {
      return with_context(absl::InvalidArgumentError(absl::StrFormat(
          "Requested target nzeta = %d, but MGridProvider has %d phi grid "
          "points, fewer than requested.",
          target_nzeta, file_num_phi)));
    }
    if (file_num_phi % target_nzeta != 0) {
      return with_context(absl::InvalidArgumentError(absl::StrFormat(
          "Requested target nzeta = %d, but MGridProvider has %d phi grid "
          "points, which is not an integer multiple of the requested nzeta.",
          target_nzeta, file_num_phi)));
    }
    phi_stride = file_num_phi / target_nzeta;
    resolved_num_phi = target_nzeta;
  }

  if (coil_currents.size() != *nextcur_or) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Number of currents %d does not match number of mgrid "
                        "coil fields nextcur=%d.",
                        coil_currents.size(), *nextcur_or));
  }

  // coil_group is a [groups][string width] character array with right-padded
  // names; both lengths come from the file.
  std::vector<std::string> loaded_coil_group_names;
  {
    int id_coil_group = 0;
    int num_dimensions = 0;
    std::array<int, 2> coil_group_dimensions = {0, 0};
    size_t num_groups = 0;
    size_t string_width = 0;
    if (nc_inq_varid(nc_file.get(), "coil_group", &id_coil_group) == NC_NOERR &&
        nc_inq_varndims(nc_file.get(), id_coil_group, &num_dimensions) ==
            NC_NOERR &&
        num_dimensions == 2 &&
        nc_inq_vardimid(nc_file.get(), id_coil_group,
                        coil_group_dimensions.data()) == NC_NOERR &&
        nc_inq_dimlen(nc_file.get(), coil_group_dimensions[0], &num_groups) ==
            NC_NOERR &&
        nc_inq_dimlen(nc_file.get(), coil_group_dimensions[1], &string_width) ==
            NC_NOERR &&
        string_width > 0) {
      // Groups the file does not declare up to nextcur stay empty.
      std::vector<char> raw(
          std::max(num_groups, static_cast<size_t>(*nextcur_or)) *
          string_width);
      if (nc_get_var_text(nc_file.get(), id_coil_group, raw.data()) ==
          NC_NOERR) {
        loaded_coil_group_names.reserve(*nextcur_or);
        for (int i = 0; i < *nextcur_or; ++i) {
          std::string name(raw.data() + static_cast<size_t>(i) * string_width,
                           string_width);
          size_t end = name.size();
          while (end > 0 && name[end - 1] <= 0x20) {
            --end;
          }
          name.erase(end);
          loaded_coil_group_names.push_back(name);
        }
      }
    }
  }

  // Size the staged arrays before committing any member state.
  const absl::StatusOr<int> num_grid_points_or =
      CheckedGridPointCount("mgrid", {resolved_num_phi, *num_z_or, *num_r_or});
  const absl::StatusOr<int> num_slab_points_or =
      CheckedGridPointCount("mgrid slab", {*num_z_or, *num_r_or});
  absl::Status grid_status;
  grid_status.Update(num_grid_points_or.status());
  grid_status.Update(num_slab_points_or.status());
  if (!grid_status.ok()) {
    return with_context(grid_status);
  }

  // Validate every circuit's variables, including circuits with zero current,
  // against the on-disk kp.
  absl::Status shape_status;
  for (int i = 0; i < *nextcur_or; ++i) {
    shape_status.Update(NetcdfCheckArray3DShape(
        nc_file.get(), absl::StrFormat("br_%03d", i + 1), file_num_phi,
        *num_z_or, *num_r_or));
    shape_status.Update(NetcdfCheckArray3DShape(
        nc_file.get(), absl::StrFormat("bp_%03d", i + 1), file_num_phi,
        *num_z_or, *num_r_or));
    shape_status.Update(NetcdfCheckArray3DShape(
        nc_file.get(), absl::StrFormat("bz_%03d", i + 1), file_num_phi,
        *num_z_or, *num_r_or));
  }
  if (!shape_status.ok()) {
    return with_context(shape_status);
  }

  // Stage the replacement state; it is committed after the file is closed.
  const int loaded_num_grid_points = *num_grid_points_or;
  const int loaded_num_slab_points = *num_slab_points_or;
  const int loaded_nfp = *nfp_or;
  const int loaded_num_r = *num_r_or;
  const double loaded_min_r = *min_r_or;
  const double loaded_max_r = *max_r_or;
  const int loaded_num_z = *num_z_or;
  const double loaded_min_z = *min_z_or;
  const double loaded_max_z = *max_z_or;
  const int loaded_num_phi = resolved_num_phi;
  const int loaded_nextcur = *nextcur_or;
  std::string loaded_mgrid_mode = *mgrid_mode_or;

  // One scratch slab, reused for every component and every circuit.
  std::vector<double> slab(loaded_num_slab_points);
  Eigen::VectorXd loaded_bR = Eigen::VectorXd::Zero(loaded_num_grid_points);
  Eigen::VectorXd loaded_bP = Eigen::VectorXd::Zero(loaded_num_grid_points);
  Eigen::VectorXd loaded_bZ = Eigen::VectorXd::Zero(loaded_num_grid_points);

  // combine coil contributions, weighted by coil currents
  for (int i = 0; i < loaded_nextcur; ++i) {
    // for each coil group:
    // stream one [1, numZ, numR] slab of "br_%03d", "bp_%03d", "bz_%03d"
    // from i=1, 2, ..., nextcur
    std::string br_variable = absl::StrFormat("br_%03d", i + 1);
    std::string bp_variable = absl::StrFormat("bp_%03d", i + 1);
    std::string bz_variable = absl::StrFormat("bz_%03d", i + 1);

    // A zero current contributes nothing; skip its slab reads.
    if (coil_currents[i] == 0.0) {
      continue;
    }

    for (int index_phi = 0; index_phi < loaded_num_phi; ++index_phi) {
      // Read one [1, numZ, numR] hyperslab of the on-disk plane selected by
      // the stride, accumulate it, then reuse the same buffer for the next
      // component.
      const int file_phi = index_phi * phi_stride;
      const auto read_and_accumulate =
          [&](const std::string& variable_name,
              Eigen::VectorXd& m_destination) -> absl::Status {
        absl::Status slab_status = NetcdfReadArray3DSlab(
            nc_file.get(), variable_name, file_phi, file_num_phi, loaded_num_z,
            loaded_num_r, slab.data());
        if (!slab_status.ok()) {
          return slab_status;
        }
        const int offset = index_phi * loaded_num_slab_points;
        for (int linear_index = 0; linear_index < loaded_num_slab_points;
             ++linear_index) {
          AccumulateWeighted(m_destination[offset + linear_index],
                             slab[linear_index], coil_currents[i]);
        }
        return absl::OkStatus();
      };

      absl::Status read_status;
      read_status.Update(read_and_accumulate(br_variable, loaded_bR));
      read_status.Update(read_and_accumulate(bp_variable, loaded_bP));
      read_status.Update(read_and_accumulate(bz_variable, loaded_bZ));
      if (!read_status.ok()) {
        return with_context(read_status);
      }
    }  // index_phi
  }  // nextcur

  absl::Status close_status = nc_file.Close();
  if (!close_status.ok()) {
    return close_status;
  }

  // Commit the staged state.
  nfp = loaded_nfp;

  numR = loaded_num_r;
  minR = loaded_min_r;
  maxR = loaded_max_r;
  deltaR = (maxR - minR) / (numR - 1.0);

  numZ = loaded_num_z;
  minZ = loaded_min_z;
  maxZ = loaded_max_z;
  deltaZ = (maxZ - minZ) / (numZ - 1.0);

  numPhi = loaded_num_phi;

  nextcur = loaded_nextcur;

  coil_group_names = std::move(loaded_coil_group_names);

  mgrid_mode = std::move(loaded_mgrid_mode);

  bR = std::move(loaded_bR);
  bP = std::move(loaded_bP);
  bZ = std::move(loaded_bZ);

  has_mgrid_loaded_ = true;

  return absl::OkStatus();
}

absl::Status MGridProvider::LoadFields(
    const makegrid::MagneticFieldResponseTable& magnetic_response_table,
    const Eigen::VectorXd& coil_currents) {
  const auto& mgrid_params = magnetic_response_table.parameters;
  if (coil_currents.size() != magnetic_response_table.b_p.rows()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Number of currents %d does not match number of coil fields in the "
        "response table %d.",
        coil_currents.size(), magnetic_response_table.b_p.rows()));
  }
  const Eigen::Index num_grid_points =
      static_cast<Eigen::Index>(mgrid_params.number_of_phi_grid_points) *
      mgrid_params.number_of_z_grid_points *
      mgrid_params.number_of_r_grid_points;
  if (magnetic_response_table.b_p.cols() != num_grid_points) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "The response table holds %d values per coil field, but its parameters "
        "declare %d grid points.",
        magnetic_response_table.b_p.cols(), num_grid_points));
  }

  nfp = mgrid_params.number_of_field_periods;

  numR = mgrid_params.number_of_r_grid_points;
  minR = mgrid_params.r_grid_minimum;
  maxR = mgrid_params.r_grid_maximum;
  deltaR = (maxR - minR) / (numR - 1.0);

  numZ = mgrid_params.number_of_z_grid_points;
  minZ = mgrid_params.z_grid_minimum;
  maxZ = mgrid_params.z_grid_maximum;
  deltaZ = (maxZ - minZ) / (numZ - 1.0);

  numPhi = mgrid_params.number_of_phi_grid_points;

  nextcur = static_cast<int>(coil_currents.size());

  // an in-memory response table carries no coil group names
  coil_group_names.clear();

  if (mgrid_params.normalize_by_currents) {
    mgrid_mode = "S";
  } else {
    mgrid_mode = "R";
  }

  ResetAccumulatedField();

  // combine coil contributions, weighted by coil currents
  for (int i = 0; i < nextcur; ++i) {
    AccumulateCircuit(coil_currents[i], [&](int linear_index) {
      return std::make_tuple(magnetic_response_table.b_r(i, linear_index),
                             magnetic_response_table.b_p(i, linear_index),
                             magnetic_response_table.b_z(i, linear_index));
    });
  }  // nextcur

  has_mgrid_loaded_ = true;

  return absl::OkStatus();
}

// interpolate mgrid file at the given points
absl::Status MGridProvider::interpolate(const Eigen::VectorXd& rLCFS,
                                        const Eigen::VectorXd& phiLCFS,
                                        const Eigen::VectorXd& zLCFS,
                                        Eigen::VectorXd& m_interpBr,
                                        Eigen::VectorXd& m_interpBp,
                                        Eigen::VectorXd& m_interpBz) const {
  CHECK(has_mgrid_loaded_) << "no mgrid loaded";

  const Eigen::Index num_points = rLCFS.size();
  if (num_points == 0) {
    return absl::OkStatus();
  }

  // toroidal grid index per unit of phi
  const double phi_to_index = nfp * numPhi / (2.0 * M_PI);

  // Validate all phi coordinates first (preserving first-error semantics) and
  // bucket point indices by toroidal plane k so every plane's Lagrange stencil
  // stays resident in cache instead of jumping across planes.
  std::vector<int> plane_of_point(static_cast<std::size_t>(num_points));
  std::vector<int> plane_counts(static_cast<std::size_t>(numPhi), 0);
  for (Eigen::Index kl = 0; kl < num_points; ++kl) {
    const double phi_index = phiLCFS[kl] * phi_to_index;
    const double phi_index_rounded = std::round(phi_index);
    if (std::abs(phi_index - phi_index_rounded) > 1.0e-8) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "MGridProvider::interpolate: phi = %.15g is not on the toroidal "
          "grid of %d points per field period.",
          phiLCFS[kl], numPhi));
    }
    const int k =
        ((static_cast<int>(phi_index_rounded) % numPhi) + numPhi) % numPhi;
    plane_of_point[static_cast<std::size_t>(kl)] = k;
    ++plane_counts[static_cast<std::size_t>(k)];
  }

  std::vector<int> plane_offsets(static_cast<std::size_t>(numPhi + 1), 0);
  for (int k = 0; k < numPhi; ++k) {
    plane_offsets[static_cast<std::size_t>(k + 1)] =
        plane_offsets[static_cast<std::size_t>(k)] +
        plane_counts[static_cast<std::size_t>(k)];
  }
  std::vector<int> cursor = plane_offsets;
  std::vector<Eigen::Index> point_order(static_cast<std::size_t>(num_points));
  for (Eigen::Index kl = 0; kl < num_points; ++kl) {
    const int k = plane_of_point[static_cast<std::size_t>(kl)];
    point_order[static_cast<std::size_t>(
        cursor[static_cast<std::size_t>(k)]++)] = kl;
  }

  // Use a centred four-node stencil, shifted inward at the grid edges.
  // Smaller tables use the polynomial supported by their available nodes.
  const int r_nodes = std::min(4, numR);
  const int z_nodes = std::min(4, numZ);
  const double* const bR_data = bR.data();
  const double* const bP_data = bP.data();
  const double* const bZ_data = bZ.data();
  const std::size_t plane_stride =
      static_cast<std::size_t>(numZ) * static_cast<std::size_t>(numR);

  const auto weights = [](double u, int nodes) -> std::array<double, 4> {
    if (nodes == 4) {
      return {-(u - 1) * (u - 2) * (u - 3) / 6, u * (u - 2) * (u - 3) / 2,
              -u * (u - 1) * (u - 3) / 2, u * (u - 1) * (u - 2) / 6};
    }
    std::array<double, 4> result{};
    for (int i = 0; i < nodes; ++i) {
      result[i] = 1.0;
      for (int j = 0; j < nodes; ++j) {
        if (i != j) result[i] *= (u - j) / (i - j);
      }
    }
    return result;
  };

  bool exceedGridSizeR = false;
  bool exceedGridSizeZ = false;
  for (int k = 0; k < numPhi; ++k) {
    const int start = plane_offsets[static_cast<std::size_t>(k)];
    const int end = plane_offsets[static_cast<std::size_t>(k + 1)];
    if (start == end) {
      continue;
    }

    const std::size_t plane_base = static_cast<std::size_t>(k) * plane_stride;
    const double* const bR_plane = bR_data + plane_base;
    const double* const bP_plane = bP_data + plane_base;
    const double* const bZ_plane = bZ_data + plane_base;

    for (int pos = start; pos < end; ++pos) {
      const Eigen::Index kl = point_order[static_cast<std::size_t>(pos)];

      // check if plasma boundary exceeds pre-computed grid
      if (rLCFS[kl] < minR || rLCFS[kl] > maxR) {
        exceedGridSizeR = true;
      }
      if (zLCFS[kl] < minZ || zLCFS[kl] > maxZ) {
        exceedGridSizeZ = true;
      }

      // crop to available grid
      const double r = std::max(minR, std::min(rLCFS[kl], maxR));
      const double z = std::max(minZ, std::min(zLCFS[kl], maxZ));

      const double r_index = (r - minR) / deltaR;
      const double z_index = (z - minZ) / deltaZ;
      const int r_start =
          std::clamp(static_cast<int>(floor(r_index)) - 1, 0, numR - r_nodes);
      const int z_start =
          std::clamp(static_cast<int>(floor(z_index)) - 1, 0, numZ - z_nodes);
      const auto r_weights = weights(r_index - r_start, r_nodes);
      const auto z_weights = weights(z_index - z_start, z_nodes);

      double br = 0.0;
      double bp = 0.0;
      double bz = 0.0;
      for (int j = 0; j < z_nodes; ++j) {
        const std::size_t row = static_cast<std::size_t>(z_start + j) *
                                    static_cast<std::size_t>(numR) +
                                static_cast<std::size_t>(r_start);
        for (int i = 0; i < r_nodes; ++i) {
          const double weight = r_weights[i] * z_weights[j];
          br += weight * bR_plane[row + static_cast<std::size_t>(i)];
          bp += weight * bP_plane[row + static_cast<std::size_t>(i)];
          bz += weight * bZ_plane[row + static_cast<std::size_t>(i)];
        }
      }
      m_interpBr[kl] = br;
      m_interpBp[kl] = bp;
      m_interpBz[kl] = bz;
    }  // pos
  }  // k

  absl::Status status = absl::OkStatus();
  if (exceedGridSizeR || exceedGridSizeZ) {
    // The clamped field no longer represents the coils outside the grid.
    // TODO(jons): automatically evaluate B outside of grid based on coil
    // definitions and Biot-Savart
    // --> will only get slower, but more robust (and accurate?)
    // --> would also require to always have coil geometry inside mgrid file for
    // on-the-fly re-evaluation...
    const double min_r = rLCFS.minCoeff();
    const double max_r = rLCFS.maxCoeff();
    const double min_z = zLCFS.minCoeff();
    const double max_z = zLCFS.maxCoeff();

    std::string exceeded_extents;
    if (exceedGridSizeR) {
      exceeded_extents += absl::StrFormat(
          " R: boundary [% .6e, % .6e] against grid [% .6e, % .6e].", min_r,
          max_r, minR, maxR);
    }
    if (exceedGridSizeZ) {
      exceeded_extents += absl::StrFormat(
          " Z: boundary [% .6e, % .6e] against grid [% .6e, % .6e].", min_z,
          max_z, minZ, maxZ);
    }

    // kFailedPrecondition so return_outputs_even_if_not_converged recovers.
    status = absl::FailedPreconditionError(absl::StrFormat(
        "MGridProvider::interpolate: the plasma boundary exceeded the vacuum "
        "field grid, so the interpolated field was clamped to the grid edge "
        "and is not physically meaningful.%s Enlarge the mgrid domain so that "
        "it contains the plasma boundary at every iteration.",
        exceeded_extents));
  }

  return status;
}

}  // namespace vmecpp
