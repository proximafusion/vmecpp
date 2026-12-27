// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#ifndef VMECPP_COMMON_FLOW_CONTROL_FLOW_CONTROL_H_
#define VMECPP_COMMON_FLOW_CONTROL_FLOW_CONTROL_H_

#include <Eigen/Dense>
#include <cstdint>
#include <optional>
#include <vector>

namespace vmecpp {

// enumerates values of `restart_reason`
// was `irst` = 1, 2, 3, 4 in Fortran VMEC
enum class RestartReason : std::uint8_t {
  // irst == 1, no restart required, instead make backup of current state vector
  // when calling Vmec::RestartIteration
  NO_RESTART = 1,

  // irst == 2, bad Jacobian, flux surfaces are overlapping
  BAD_JACOBIAN = 2,

  // irst == 3, bad progress, residuals not decaying as expected
  BAD_PROGRESS = 3,

  // irst == 4, huge initial forces, flux surfaces are too close to each other
  // (but not overlapping yet)
  HUGE_INITIAL_FORCES = 4
};

RestartReason RestartReasonFromInt(int restart_reason);

class FlowControl {
 public:
  // ns4: number of iterations between update of radial preconditioner matrix
  static constexpr int kPreconditionerUpdateInterval = 25;

  FlowControl(bool lfreeb, double delt, int num_grids,
              std::optional<int> max_threads = std::nullopt);

  int max_threads() const;

  const bool lfreeb;

  // was called `irst` in Fortran VMEC
  RestartReason restart_reason;

  // current ns in algorithm
  int ns;

  int neqs;
  int neqs_old;

  bool haveToFlipTheta;

  int ijacob;

  int multi_ns_grid;

  // ------ current multi-grid step settings

  // radial resolution of current multi-grid step
  int nsval;

  // radial grid spacing of flux surfaces: 1.0 / (ns - 1.0)
  double deltaS;

  // current force tolerance
  double ftolv;

  // current maximum number of iterations
  int niterv;

  // --------- end: current multi-grid step settings

  int num_surfaces_to_distribute;

  // for initialize_radial and interp
  int ns_min;
  int ns_old;

  double delt0r;

  // Cumulative force residuals (radial, vertical and lambda)
  // Populated by `evalFResInvar`
  double fsqr, fsqz, fsql;

  // Time-trace of the invariant force residuals during convergence
  // fsqt = (force_residual_r + force_residual_z + force_residual_lambda)
  std::vector<double> force_residual_r;
  std::vector<double> force_residual_z;
  std::vector<double> force_residual_lambda;

  // Sum of the normalized squared R and Z force residuals on the LCFS.
  double lcfs_force = 0.0;

  // Preconditioned cumulative force residuals (radial, vertical and lambda)
  // Populated by `evalFResPrecd`
  double fsqr1, fsqz1, fsql1;
  double fsq;

  std::vector<double> mhd_energy;

  // Time-trace of the force at the vacuum boundary (only for free-boundary)
  std::vector<double> delbsq;
  // Time-trace of the R and Z force residuals on the LCFS (only for
  // free-boundary)
  std::vector<double> lcfs_force_timetrace;
  // Time-trace of the restart reasons, for debugging purposes. Each restart is
  // a pair of <iteration, reason> (e.g. to see how many jacobian resets
  // occurred)
  std::vector<RestartReason> restart_reasons;

  // Running minimum of the preconditioned residual sum (fsq).
  double res0;
  // Running minimum of the invariant residual sum (fsqr + fsqz + fsql); used
  // only by the PARVMEC time-step control.
  double res1;

  Eigen::Vector3d fResInvar;
  Eigen::Vector3d fResPrecd;

#ifdef VMECPP_USE_CUDA
  // Per-configuration state for batched CUDA runs; single-equilibrium runs use
  // the scalar fields above.
  std::vector<RestartReason> restart_reason_per_cfg;
  std::vector<std::uint8_t> active_per_cfg;
  std::vector<double> fsqr_per_cfg, fsqz_per_cfg, fsql_per_cfg;
  std::vector<double> lcfs_force_per_cfg;
  std::vector<double> fsqr1_per_cfg, fsqz1_per_cfg, fsql1_per_cfg;
  std::vector<Eigen::Vector3d> fResInvar_per_cfg;
  std::vector<Eigen::Vector3d> fResPrecd_per_cfg;
  std::vector<int> ijacob_per_cfg;
  std::vector<int> iter2_per_cfg;
  std::vector<std::uint8_t> converged_per_cfg;

  std::vector<std::vector<double>> force_residual_r_per_cfg;
  std::vector<std::vector<double>> force_residual_z_per_cfg;
  std::vector<std::vector<double>> force_residual_lambda_per_cfg;
  std::vector<std::vector<double>> lcfs_force_timetrace_per_cfg;
  std::vector<std::vector<double>> mhd_energy_per_cfg;
  std::vector<std::vector<double>> delbsq_per_cfg;
  std::vector<std::vector<RestartReason>> restart_reasons_per_cfg;

  bool per_cfg_control = false;
  std::vector<double> delt0r_per_cfg;
  std::vector<int> iter1_per_cfg;
  std::vector<double> res0_per_cfg;
  std::vector<double> res1_per_cfg;
  std::vector<int> niter_per_cfg;
  std::vector<std::uint8_t> failed_per_cfg;
  std::vector<std::uint8_t> timed_out_per_cfg;

  void ResizeForBatch(int n_cfg);
  void ResetActivePerCfgForNextStage(double delt);
#endif  // VMECPP_USE_CUDA

 private:
  const int max_threads_;
};

}  // namespace vmecpp

#endif  // VMECPP_COMMON_FLOW_CONTROL_FLOW_CONTROL_H_
