// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#ifndef VMECPP_FREE_BOUNDARY_NESTOR_NESTOR_CUDA_H_
#define VMECPP_FREE_BOUNDARY_NESTOR_NESTOR_CUDA_H_

#ifdef VMECPP_USE_CUDA

#include <memory>
#include <span>

#include "absl/status/status.h"

namespace vmecpp {

class MGridProvider;
class Sizes;

// Reports whether a CUDA device is usable and CUDA NESTOR has not been
// disabled via VMECPP_DISABLE_CUDA_NESTOR=1.
bool NestorCudaAvailable();

// Per-run GPU workspace for the NESTOR free-boundary vacuum solver.
// Releases all device and pinned host buffers upon destruction.
class NestorCudaState {
 public:
  NestorCudaState();
  ~NestorCudaState();
  NestorCudaState(const NestorCudaState&) = delete;
  NestorCudaState& operator=(const NestorCudaState&) = delete;

  // Runs one NESTOR vacuum solve on the GPU and writes the vacuum scalar
  // potential, surface |B_vac|^2/2, cylindrical vacuum field components,
  // surface-averaged covariant currents, and error status.
  void RunUpdate(const Sizes& vac_s, const MGridProvider& mgrid,
                 std::span<const double> rCC, std::span<const double> rSS,
                 std::span<const double> zSC, std::span<const double> zCS,
                 int sign_of_jacobian, std::span<const double> rAxis,
                 std::span<const double> zAxis, double* bSubUVac,
                 double* bSubVVac, double net_toroidal_current, int ivacskip,
                 std::span<double> bvec_share, std::span<double> bsqvac_share,
                 std::span<double> vac_br_share, std::span<double> vac_bp_share,
                 std::span<double> vac_bz_share);

  const absl::Status& LastStatus() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vmecpp

#endif  // VMECPP_USE_CUDA

#endif  // VMECPP_FREE_BOUNDARY_NESTOR_NESTOR_CUDA_H_
