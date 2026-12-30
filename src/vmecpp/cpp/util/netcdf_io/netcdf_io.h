// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#ifndef UTIL_NETCDF_IO_NETCDF_IO_H_
#define UTIL_NETCDF_IO_NETCDF_IO_H_

#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"

namespace netcdf_io {

// Read a scalar `bool` variable in Fortran VMEC style from the (opened) NetCDF
// file identified by `ncid`. It is expected that the value is stored in a
// scalar `int` variable named `<variable_name>__logical__`.
absl::StatusOr<bool> NetcdfReadBool(int ncid, const std::string& variable_name);

// Read a scalar `char` variable from the (opened) NetCDF file identified by
// `ncid`. It is expected that the value is stored in a length-1 `char` array.
absl::StatusOr<char> NetcdfReadChar(int ncid, const std::string& variable_name);

// Read a scalar `int` variable  from the (opened) NetCDF file identified by
// `ncid`.
absl::StatusOr<int> NetcdfReadInt(int ncid, const std::string& variable_name);

// Read a scalar `double` variable  from the (opened) NetCDF file identified by
// `ncid`.
absl::StatusOr<double> NetcdfReadDouble(int ncid,
                                        const std::string& variable_name);

// Read a string from the (opened) NetCDF file identified by `ncid`.
// It is expected that the data is stored as a rank-1 `char` array.
// Whitespace at the start and end of the `char` array is stripped.
absl::StatusOr<std::string> NetcdfReadString(int ncid,
                                             const std::string& variable_name);

// Read a rank-1 `double` array from the (opened) NetCDF file identified by
// `ncid`.
absl::StatusOr<std::vector<double> > NetcdfReadArray1D(
    int ncid, const std::string& variable_name);

// Read a rank-2 `double` array from the (opened) NetCDF file identified by
// `ncid`.
absl::StatusOr<std::vector<std::vector<double> > > NetcdfReadArray2D(
    int ncid, const std::string& variable_name);

// Read a rank-3 `double` array from the (opened) NetCDF file identified by
// `ncid`.
absl::StatusOr<std::vector<std::vector<std::vector<double> > > >
NetcdfReadArray3D(int ncid, const std::string& variable_name);

// Check that `variable_name` is a rank-3 variable with exactly the given
// dimensions, without reading its data.
absl::Status NetcdfCheckArray3DShape(int ncid, const std::string& variable_name,
                                     int expected_dim0, int expected_dim1,
                                     int expected_dim2);

// Read the `index0`-th slab `[1, dim1, dim2]` of the rank-3 `double` variable
// `variable_name` into `m_slab`, which must hold `dim1 * dim2` doubles. The
// slab is written in the same (dim1, dim2) row-major order as
// NetcdfReadArray3D. The variable's shape is validated on every call.
absl::Status NetcdfReadArray3DSlab(int ncid, const std::string& variable_name,
                                   int index0, int dim0, int dim1, int dim2,
                                   double* m_slab);

}  // namespace netcdf_io

#endif  // UTIL_NETCDF_IO_NETCDF_IO_H_
