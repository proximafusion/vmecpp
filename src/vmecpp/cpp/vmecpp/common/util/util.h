// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#ifndef VMECPP_COMMON_UTIL_UTIL_H_
#define VMECPP_COMMON_UTIL_UTIL_H_

#include <Eigen/Dense>  // VectorXd, Matrix
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "vmecpp/vmec/vmec_constants/vmec_algorithm_constants.h"

#ifdef _OPENMP
#include <omp.h>
#endif  // _OPENMP

namespace vmecpp {

// Eigen defaults to column-major ordering, but we prefer row-major for two
// reasons:
// - the data will be mostly handled as numpy arrays via pybind11, and numpy's
// default is row-major
// - lots of code in output_quantities.cc expects row-major when iterating over
// elements with a linear index
using RowMatrixXd =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// Folds one contribution per thread into a shared total: every thread writes
// its own row of `m_slots`, then a single thread sums the rows in thread order.
//
// A critical section admits the threads in whichever order they arrive, so the
// floating-point sum it produces varies from run to run. The order here is the
// thread id, so the total is the same on every run at a given thread count.
//
// Every thread of the team must call this with the same arguments. The barrier
// that ends the fold publishes `m_total`, so no further barrier is needed
// before reading it.
inline void SumOverThreads(const double *contribution, int width, int thread_id,
                           int num_threads, double *m_slots, double *m_total) {
  double *row = m_slots + thread_id * width;
  for (int i = 0; i < width; ++i) {
    row[i] = contribution[i];
  }
#ifdef _OPENMP
#pragma omp barrier
#pragma omp single
#endif  // _OPENMP
  {
    for (int i = 0; i < width; ++i) {
      m_total[i] = 0.0;
    }
    for (int t = 0; t < num_threads; ++t) {
      const double *slot = m_slots + t * width;
      for (int i = 0; i < width; ++i) {
        m_total[i] += slot[i];
      }
    }
  }
}

inline Eigen::VectorXd ToEigenVector(const std::vector<double> &v) {
  return Eigen::Map<const Eigen::VectorXd>(v.data(),
                                           static_cast<Eigen::Index>(v.size()));
}

inline Eigen::VectorXi ToEigenVector(const std::vector<int> &v) {
  return Eigen::Map<const Eigen::VectorXi>(v.data(),
                                           static_cast<Eigen::Index>(v.size()));
}

inline vmecpp::RowMatrixXd ToEigenMatrix(const std::vector<double> &v,
                                         Eigen::Index size1,
                                         Eigen::Index size2) {
  return Eigen::Map<const vmecpp::RowMatrixXd>(v.data(), size1, size2);
}

// Convert a rectangular nested STL vector to the corresponding Eigen matrix
inline vmecpp::RowMatrixXd ToEigenMatrix(
    const std::vector<std::vector<double>> &v) {
  const std::size_t outer_size = v.size();
  CHECK_GT(outer_size, 0u);
  const std::size_t inner_size = v[0].size();
  for (const auto &row : v) {
    CHECK_EQ(row.size(), inner_size);
  }

  vmecpp::RowMatrixXd m(outer_size, inner_size);

  for (int i = 0; i < m.rows(); ++i) {
    for (int j = 0; j < m.cols(); ++j) {
      m(i, j) = v[i][j];
    }
  }

  return m;
}

enum class VmecCheckpoint : std::uint8_t {
  NONE = 0,

  // ------ initial guess and static members
  RADIAL_PROFILES_EVAL,
  SPECTRAL_CONSTRAINT,
  SETUP_INITIAL_STATE,

  // ------ related to updateEnergy
  FOURIER_GEOMETRY_TO_START_WITH,
  INV_DFT_GEOMETRY,
  JACOBIAN,
  METRIC,
  VOLUME,
  B_CONTRA,
  B_CO,
  ENERGY,

  // ------ related to updateForces
  RADIAL_FORCE_BALANCE,
  HYBRID_LAMBDA_FORCE,
  REALSPACE_FORCES,
  UPDATE_RADIAL_PRECONDITIONER,
  UPDATE_FORCE_NORMS,
  UPDATE_TCON,
  ALIAS,
  FWD_DFT_FORCES,

  // ------ Nestor free-boundary contribution
  VAC1_VACUUM,
  VAC1_SURFACE,
  VAC1_BEXTERN,
  VAC1_ANALYT,
  VAC1_GREENF,
  VAC1_FOURP,
  VAC1_FOURI_SYMM,
  VAC1_FOURI_KV_DFT,
  VAC1_FOURI_KU_DFT,
  VAC1_SOLVER,
  VAC1_BSQVAC,

  RBSQ,

  // ------ back in updateFwdModel
  PHYSICAL_FORCES,
  INVARIANT_RESIDUALS,
  APPLY_M1_PRECONDITIONER,
  ASSEMBLE_RZ_PRECONDITIONER,
  APPLY_RADIAL_PRECONDITIONER,
  PRECONDITIONED_RESIDUALS,

  // ------ closing the iteration loop
  PRINTOUT,
  EVOLVE,

  // ------ interpolation between multi-grid steps
  INTERP,

  // ------ computation of output quantities
  BCOVAR_FILEOUT,
  BSS,
  LOWPASS_BCOVARIANT,
  EXTRAPOLATE_BSUBS,
  JXBOUT,
  MERCIER,
  THREED1_FIRST_TABLE,
  THREED1_GEOMAG,
  THREED1_VOLUMETRICS,
  THREED1_AXIS,
  THREED1_BETAS,
  THREED1_SHAFRANOV_INTEGRALS
};

enum class VmecStatus : std::uint8_t {
  // no fatal error but convergence was not reached
  NORMAL_TERMINATION = 0,
  BAD_JACOBIAN = 1,
  // the iteration callback stopped the run before convergence; more_iter_flag
  // in VMEC 8.52
  MORE_ITERATIONS_NEEDED = 2,  // NOLINT(readability-identifier-naming)
  JACOBIAN_75_TIMES_BAD = 4,
  // A physical inconsistency was detected deep in the MHD model (e.g. a
  // degenerate flux-surface geometry or a free-boundary current mismatch)
  // that the solver has no retry strategy for.
  UNRECOVERABLE_ERROR = 5,
  // everything went well, VMEC++ converged
  SUCCESSFUL_TERMINATION = 11
};

enum class VacuumPressureState : std::int8_t {
  // No vacuum pressure
  kOff = -1,

  // No vacuum pressure yet, force free-boundary update, but ignore the result
  // in this force-balance computation.
  kInitializing = 0,

  // vacuum pressure turned on.
  // soft restart equilibrium calculation by returning BAD_JACOBIAN in the
  // process of reducing rCon0,zCon0 *= 0.9;
  kInitialized = 1,

  // vacuum pressure turned on, R and Z force residuals still above 1e-3
  // full vacuum update in every iteration; ivac == 2 in VMEC 8.52
  kActive = 2,

  // vacuum pressure turned on, R and Z force residuals below 1e-3
  // vacuum update every nvacskip iterations; ivac > 2 in VMEC 8.52
  kSettled = 3
};

int VmecStatusCode(const VmecStatus vmec_status);

std::string VmecStatusAsString(const VmecStatus vmec_status);

// vacuum magnetic permeability in Vs/Am (CODATA-2018)
// TODO(jons): In the long term, we should use the CODATA value,
// as it is the official value after re-definition of the SI system.
// However, for now, use the old definition for 1:1 comparison against Fortran
// VMEC.
// static constexpr double MU_0 = 1.25663706212e-6;
static constexpr double MU_0 = 4.0e-7 * M_PI;

// ----------------------
// simple math
int signum(int x);

// ----------------------
// tri-diagonal solvers

// Solve a tri-diagonal system of equations:
// for k in range(nRHS):
//
//   a[j]*x[k,j+1] + d[j]*x[k,j] + b[j]*x[k,j-1] = c[k,j] for j = jMin, jMin+1,
//   ..., (jMax-1)
//
// a,d,b contain the tri-diagonal matrix and are modified in-place
// m_c_data: RHS on entry, solution on exit. Layout: [k * c_stride + j]
// Access: c[k][j] = m_c_data[k * c_stride + j], c_stride typically = ns
void TridiagonalSolveSerial(std::span<double> m_a, std::span<double> m_d,
                            std::span<double> m_b, double *m_c_data,
                            int c_stride, int jMin, int jMax, int nRHS);

// OpenMP-enabled tri-diagonal solver
//
// Solve a tri-diagonal system of equations:
//
// for k in range(nRHS):
//   b[j]*x[k,j-1] + d[j]*x[k,j] + a[j]*x[k,j+1] = c[k,j] for j = jMin, jMin+1,
// ..., (jMax-1)
//
// using the Thomas algorithm from:
//   https://en.wikipedia.org/wiki/Tridiagonal_matrix_algorithm
// This works in-place and does not need extra arrays !
//
// a,d,b contain the tri-diagonal matrix and is modified in-place
// c     contains the RHS on entry and the solution vectors on exit
void TridiagonalSolveOpenMP(
    std::vector<double> &m_ar, std::vector<double> &m_dr,
    std::vector<double> &m_br, std::vector<std::span<double>> &m_cr,
    std::vector<double> &m_az, std::vector<double> &m_dz,
    std::vector<double> &m_bz, std::vector<std::span<double>> &m_cz,
    const std::vector<int> &jMin, int jMax, int mnmax, int nRHS,
    std::vector<std::mutex> &m_mutices, int ncpu, int myid, int nsMinF,
    int nsMaxF, std::vector<double> &m_handover_ar,
    std::vector<std::vector<double>> &m_handover_cr,
    std::vector<double> &m_handover_az,
    std::vector<std::vector<double>> &m_handover_cz);

// ----------------------
// VMEC-specific

// Compute the number of threads for the radial solve at the given radial
// resolution. The count is passed to the parallel region as a num_threads
// clause; the process-wide OpenMP thread count is left alone.
int vmec_adjust_num_threads(int max_threads, int num_surfaces_to_distribute);

// Number of threads the OpenMP runtime grants a parallel region that requests
// requested_threads from the calling context. OMP_THREAD_LIMIT and the active
// nesting levels can make it smaller than the request; without OpenMP it is 1.
int GrantedThreads(int requested_threads);

// Initializes absl logging for the standalone and Python entry points: all
// messages down to INFO go to stderr as plain text, without prefixes.
// Must be called once, before any logging.
void InitializeUserLogging();

// Block-tridiagonal solver factored from both ends toward the middle surface so
// top and bottom sweeps and panel updates run concurrently across C++ threads.
// Fixed-width column panels keep multi-worker results bit-for-bit identical to
// single-worker execution.
class TwistedBlockFactors {
 public:
  TwistedBlockFactors(int ns, std::vector<Eigen::VectorXi> members,
                      std::vector<Eigen::PartialPivLU<Eigen::MatrixXd>> lu,
                      std::vector<Eigen::MatrixXd> lower,
                      std::vector<Eigen::MatrixXd> upper,
                      std::vector<Eigen::MatrixXd> u_hat,
                      std::vector<Eigen::MatrixXd> l_hat);

  static TwistedBlockFactors Factor(const double *flat, int ns, int width,
                                    std::vector<Eigen::VectorXi> members,
                                    int num_workers);

  Eigen::VectorXd SolveVector(
      const Eigen::Ref<const Eigen::VectorXd> &rhs) const;

  Eigen::MatrixXd SolveMatrix(const Eigen::Ref<const Eigen::MatrixXd> &rhs,
                              int num_workers) const;

 private:
  int ns_;
  int mid_;
  std::vector<int> offsets_;
  std::vector<Eigen::VectorXi> members_;
  std::vector<Eigen::PartialPivLU<Eigen::MatrixXd>> lu_;
  std::vector<Eigen::MatrixXd> lower_;
  std::vector<Eigen::MatrixXd> upper_;
  std::vector<Eigen::MatrixXd> u_hat_;
  std::vector<Eigen::MatrixXd> l_hat_;
};

}  // namespace vmecpp

#endif  // VMECPP_COMMON_UTIL_UTIL_H_
