// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#ifndef VMECPP_FREE_BOUNDARY_NESTOR_NESTOR_H_
#define VMECPP_FREE_BOUNDARY_NESTOR_NESTOR_H_

#include <Eigen/Dense>
#include <span>

#include "vmecpp/common/fourier_basis_fast_toroidal/fourier_basis_fast_toroidal.h"
#include "vmecpp/common/sizes/sizes.h"
#include "vmecpp/common/util/util.h"
#include "vmecpp/free_boundary/external_magnetic_field/external_magnetic_field.h"
#include "vmecpp/free_boundary/free_boundary_base/free_boundary_base.h"
#include "vmecpp/free_boundary/laplace_solver/laplace_solver.h"
#include "vmecpp/free_boundary/regularized_integrals/regularized_integrals.h"
#include "vmecpp/free_boundary/singular_integrals/singular_integrals.h"
#include "vmecpp/free_boundary/tangential_partitioning/tangential_partitioning.h"

namespace vmecpp {

#ifdef VMECPP_USE_CUDA
class MGridProvider;
class NestorCudaState;
#endif  // VMECPP_USE_CUDA

class Nestor : public FreeBoundaryBase {
 public:
  Nestor(const Sizes* s, const TangentialPartitioning* tp,
         const MagneticFieldFunction* magnetic_field,
         std::span<double> matrixShare, std::span<double> bvecShare,
         std::span<double> bSqVacShare,
         Eigen::PartialPivLU<Eigen::MatrixXd>* lu_decomposition,
         std::span<double> vacuum_b_r_share,
         std::span<double> vacuum_b_phi_share,
         std::span<double> vacuum_b_z_share, std::span<double> reduce_slots
#ifdef VMECPP_USE_CUDA
         ,
         const MGridProvider* mgrid = nullptr,
         NestorCudaState* cuda_state = nullptr
#endif  // VMECPP_USE_CUDA
  );

  absl::StatusOr<bool> update(
      const std::span<const double> rCC, const std::span<const double> rSS,
      const std::span<const double> rSC, const std::span<const double> rCS,
      const std::span<const double> zSC, const std::span<const double> zCS,
      const std::span<const double> zCC, const std::span<const double> zSS,
      int signOfJacobian, const std::span<const double> rAxis,
      const std::span<const double> zAxis, double* bSubUVac, double* bSubVVac,
      double netToroidalCurrent, int ivacskip,
      const VmecCheckpoint& vmec_checkpoint = VmecCheckpoint::NONE,
      bool at_checkpoint_iteration = false) final;

  const SingularIntegrals& GetSingularIntegrals() const;
  const RegularizedIntegrals& GetRegularizedIntegrals() const;
  const LaplaceSolver& GetLaplaceSolver() const;

  // tangential derivatives of scalar magnetic potential
  Eigen::VectorXd potU;
  Eigen::VectorXd potV;

  // covariant magnetic field components on surface
  Eigen::VectorXd bSubU;
  Eigen::VectorXd bSubV;

 private:
  // tangential Fourier resolution
  // 0 : ntor
  const int nf;
  // 0 : (mpol + 1)
  const int mf;

  SingularIntegrals si_;
  RegularizedIntegrals ri_;
  LaplaceSolver ls_;

  std::span<double> bvecShare;

  // one row per thread for SumOverThreads
  std::span<double> reduce_slots_;

#ifdef VMECPP_USE_CUDA
  const MGridProvider* mgrid_ = nullptr;
  NestorCudaState* cuda_state_ = nullptr;
#endif  // VMECPP_USE_CUDA
};

}  // namespace vmecpp

#endif  // VMECPP_FREE_BOUNDARY_NESTOR_NESTOR_H_
