// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#include "vmecpp/vmec/ideal_mhd_model/fft_toroidal_cuda_common.cuh"

namespace vmecpp {

namespace {
__global__ void k_lambda_b_half_snapshot(int ns_h, int lambda_stride,
                                         const double* __restrict__ bLambda,
                                         double* __restrict__ b_half) {
  const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (k < lambda_stride) {
    b_half[k] = (k >= 1 && k <= ns_h) ? bLambda[k] : 0.0;
  }
}

__global__ void k_scale_rzcon0(int total, double factor,
                               double* __restrict__ rCon0,
                               double* __restrict__ zCon0) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < total) {
    rCon0[i] *= factor;
    zCon0[i] *= factor;
  }
}

__global__ void k_apply_rbsq_edge(
    int nZnT, int row_off, const double* __restrict__ rbsq,
    const double* __restrict__ ruFull, const double* __restrict__ zuFull,
    double* __restrict__ armn_e, double* __restrict__ armn_o,
    double* __restrict__ azmn_e, double* __restrict__ azmn_o) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nZnT) {
    return;
  }
  const int idx = row_off + i;
  const double bsq = rbsq[i];
  const double ar = zuFull[idx] * bsq;
  const double az = ruFull[idx] * bsq;
  armn_e[idx] += ar;
  armn_o[idx] += ar;
  azmn_e[idx] -= az;
  azmn_o[idx] -= az;
}

__global__ void k_lambda_m0_gather(int ns_con_local, int mpol, int ntor,
                                   int nsMinF, int ns_total,
                                   const double* __restrict__ flcs,
                                   double* __restrict__ m0_c) {
  const int n = static_cast<int>(blockIdx.y) + 1;
  const int jF_local = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_local >= ns_con_local || n > ntor || jF_local + nsMinF >= ns_total) {
    return;
  }
  m0_c[static_cast<std::size_t>(n) * ns_total + (jF_local + nsMinF)] =
      flcs[static_cast<std::size_t>(jF_local) * mpol * (ntor + 1) + n];
}

__global__ void k_lambda_m0_solve(int mpol, int ntor, int nfp, int nsMinF,
                                  int ns_total, double checkerboard_terms,
                                  double step_scale,
                                  const double* __restrict__ b_half,
                                  double* __restrict__ m0_c,
                                  double* __restrict__ m0_a,
                                  double* __restrict__ flcs) {
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) + 1;
  if (n > ntor) {
    return;
  }
  const int ns = ns_total;
  const double tnn = static_cast<double>(n * nfp * n * nfp);
  double* c = m0_c + static_cast<std::size_t>(n) * ns;
  double* a = m0_a + static_cast<std::size_t>(n) * ns;
  const double diagonal_factor =
      __dadd_rn(0.25, __dmul_rn(0.5, checkerboard_terms));

  auto coefficients = [&](int j, double& m_aj, double& m_dj, double& m_bj) {
    const double a_in = __dmul_rn(tnn, b_half[j]);
    const double a_out = __dmul_rn(tnn, b_half[j + 1]);
    m_bj = __dmul_rn(0.25, a_in);
    m_aj = __dmul_rn(0.25, a_out);
    m_dj = __dmul_rn(diagonal_factor, __dadd_rn(a_in, a_out));
    if (j == 1) {
      m_dj = __dadd_rn(m_dj, __dmul_rn(__dmul_rn(0.25, tnn), b_half[1]));
    }
  };

  double aj = 0.0;
  double dj = 0.0;
  double bj = 0.0;
  coefficients(1, aj, dj, bj);
  const double d1 = dj;
  a[1] = __ddiv_rn(aj, d1);
  for (int j = 2; j < ns - 1; ++j) {
    coefficients(j, aj, dj, bj);
    a[j] = __ddiv_rn(aj, __dsub_rn(dj, __dmul_rn(a[j - 1], bj)));
  }
  c[1] = __ddiv_rn(c[1], d1);
  for (int j = 2; j < ns; ++j) {
    coefficients(j, aj, dj, bj);
    const double denominator = __dsub_rn(dj, __dmul_rn(a[j - 1], bj));
    c[j] = __ddiv_rn(__dsub_rn(c[j], __dmul_rn(c[j - 1], bj)), denominator);
  }
  for (int j = ns - 2; j > 0; --j) {
    c[j] = __dsub_rn(c[j], __dmul_rn(a[j], c[j + 1]));
  }
  for (int j = (nsMinF > 1 ? nsMinF : 1); j < ns; ++j) {
    flcs[static_cast<std::size_t>(j - nsMinF) * mpol * (ntor + 1) + n] =
        __dmul_rn(c[j], step_scale);
  }
}
}  // namespace

void ComputeJacobianAndMetricCuda(const RadialPartitioning& r, const Sizes& s,
                                  const Eigen::VectorXd& sqrtSH, double deltaS,
                                  double dSHalfDsInterp, bool& m_bad_jacobian) {
  auto& S = State();
  const int ns_h = r.nsMaxH - r.nsMinH;
  const int nZnT = s.nZnT;
  const int jF_in_offset = r.nsMinH - r.nsMinF1;
  if (ns_h <= 0) {
    m_bad_jacobian = false;
    return;
  }

  S.EnsureJacobianAndMetricBuffers(ns_h, nZnT);
  S.EnsureScalarBuffers();

  if (!S.sqrtSH_staged) {
    CudaCheck(cudaMemcpyAsync(S.bufs.d_sqrtSH.data(), sqrtSH.data(),
                              sizeof(double) * ns_h, cudaMemcpyHostToDevice,
                              S.stream),
              "h2d sqrtSH");
    S.sqrtSH_staged = true;
  }

  constexpr int kTpb = 64;
  const dim3 blocks((nZnT + kTpb - 1) / kTpb, ns_h, 1);
  k_jacobian_and_metric<<<blocks, kTpb, 0, S.stream>>>(
      S.ns_local_cached, ns_h, jF_in_offset, nZnT, s.lthreed, S.d_r1_e,
      S.d_r1_o, S.d_ru_e, S.d_ru_o, S.d_z1_e, S.d_z1_o, S.d_zu_e, S.d_zu_o,
      S.d_rv_e, S.d_rv_o, S.d_zv_e, S.d_zv_o, S.d_sqrtSF,
      S.bufs.d_sqrtSH.data(), deltaS, dSHalfDsInterp, S.bufs.d_r12.data(),
      S.bufs.d_ru12.data(), S.bufs.d_zu12.data(), S.bufs.d_rs.data(),
      S.bufs.d_zs.data(), S.bufs.d_tau.data(), S.bufs.d_gsqrt.data(),
      S.bufs.d_guu.data(), S.bufs.d_guv.data(), S.bufs.d_gvv.data());
  CudaCheck(cudaGetLastError(), "k_jacobian_and_metric launch");

  k_tau_minmax<<<1, 256, 0, S.stream>>>(ns_h * nZnT, S.bufs.d_tau.data(),
                                        S.bufs.d_jac_minmax.data());
  CudaCheck(cudaGetLastError(), "k_tau_minmax launch");

  std::array<double, 2> minmax{};
  CudaCheck(cudaMemcpyAsync(minmax.data(), S.bufs.d_jac_minmax.data(),
                            sizeof(minmax), cudaMemcpyDeviceToHost, S.stream),
            "d2h jac minmax");
  CudaCheck(cudaStreamSynchronize(S.stream), "jac stream sync");

  const double prod = minmax[0] * minmax[1];
  m_bad_jacobian = (prod < 0.0) || !std::isfinite(prod);
}

void UpdateDifferentialVolumeCuda(const RadialPartitioning& r, const Sizes& s,
                                  double signOfJacobian,
                                  const Eigen::VectorXd& wInt) {
  auto& S = State();
  const int ns_h = r.nsMaxH - r.nsMinH;
  if (ns_h <= 0) {
    return;
  }
  S.EnsureWIntStaged(s.nThetaEff, wInt.data());
  S.EnsureDVdsHBuffer(ns_h);

  k_update_dvdsh<<<ns_h, 32, 0, S.stream>>>(
      ns_h, s.nZnT, s.nThetaEff, signOfJacobian, S.bufs.d_gsqrt.data(),
      S.bufs.d_wInt.data(), S.bufs.d_dVdsH.data());
  CudaCheck(cudaGetLastError(), "k_update_dvdsh launch");
}

void ComputeBCoCuda(const RadialPartitioning& r, const Sizes& s) {
  auto& S = State();
  const int ns_h = r.nsMaxH - r.nsMinH;
  const int nZnT = s.nZnT;
  if (ns_h <= 0) {
    return;
  }
  S.EnsureBCoBuffers(ns_h, nZnT);

  constexpr int kTpb = 64;
  const dim3 blocks((nZnT + kTpb - 1) / kTpb, ns_h, 1);
  k_compute_bco<<<blocks, kTpb, 0, S.stream>>>(
      ns_h, nZnT, s.lthreed, S.bufs.d_guu.data(), S.bufs.d_guv.data(),
      S.bufs.d_gvv.data(), S.bufs.d_bsupu.data(), S.bufs.d_bsupv.data(),
      S.bufs.d_bsubu.data(), S.bufs.d_bsubv.data());
  CudaCheck(cudaGetLastError(), "k_compute_bco launch");
}

void RadialForceBalanceCuda(const RadialPartitioning& r, const Sizes& s,
                            double signOfJacobian, double deltaS,
                            const Eigen::VectorXd& wInt) {
  auto& S = State();
  const int ns_h = r.nsMaxH - r.nsMinH;
  const int ns_local = r.nsMaxF1 - r.nsMinF1;
  const int nsi = r.nsMaxFi - r.nsMinFi;
  if (ns_h <= 0 || nsi <= 0) {
    return;
  }
  S.EnsureWIntStaged(s.nThetaEff, wInt.data());
  S.EnsureRadialForceBalanceBuffers(ns_h, nsi, ns_local);

  k_buco_bvco<<<ns_h, 32, 0, S.stream>>>(
      ns_h, s.nZnT, s.nThetaEff, S.bufs.d_bsubu.data(), S.bufs.d_bsubv.data(),
      S.bufs.d_wInt.data(), S.bufs.d_bucoH.data(), S.bufs.d_bvcoH.data());
  CudaCheck(cudaGetLastError(), "k_buco_bvco launch");

  const double signByDeltaS = signOfJacobian / deltaS;
  const double invDeltaS = 1.0 / deltaS;
  const int offset_jH = r.nsMinFi - r.nsMinH;
  const int offset_jF = r.nsMinFi - r.nsMinF1;
  constexpr int kTpb = 64;
  k_radial_interior<<<(nsi + kTpb - 1) / kTpb, kTpb, 0, S.stream>>>(
      ns_h, ns_local, nsi, offset_jH, offset_jF, signByDeltaS, invDeltaS,
      S.bufs.d_bucoH.data(), S.bufs.d_bvcoH.data(), S.bufs.d_presH.data(),
      S.bufs.d_dVdsH.data(), S.bufs.d_chipF.data(), S.bufs.d_phipF.data(),
      S.bufs.d_jcurvF.data(), S.bufs.d_jcuruF.data(), S.bufs.d_presgradF.data(),
      S.bufs.d_dVdsF.data(), S.bufs.d_equiF.data());
  CudaCheck(cudaGetLastError(), "k_radial_interior launch");
}

void RzConIntoVolumeCuda(const RadialPartitioning& r, const Sizes& s,
                         const FlowControl& fc) {
  auto& S = State();
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  const int nZnT = s.nZnT;
  if (ns_con_local <= 0 || r.nsMaxF1 != fc.ns) {
    return;
  }
  S.EnsureRzCon0Buffers(ns_con_local, nZnT);

  const int lcfs_con_local = fc.ns - 1 - r.nsMinF;
  const int jMin_con = (r.nsMinF == 0) ? 1 : 0;
  const int nsMinF_minus_nsMinF1 = r.nsMinF - r.nsMinF1;

  constexpr int kTpb = 64;
  const dim3 blocks((nZnT + kTpb - 1) / kTpb, ns_con_local, 1);
  k_rzcon_into_volume<<<blocks, kTpb, 0, S.stream>>>(
      ns_con_local, nZnT, jMin_con, lcfs_con_local, nsMinF_minus_nsMinF1,
      S.d_rCon, S.d_zCon, S.d_sqrtSF, S.bufs.d_rCon0.data(),
      S.bufs.d_zCon0.data());
  CudaCheck(cudaGetLastError(), "k_rzcon_into_volume launch");
}

void InvalidateStagedCurrHCuda() { State().currH_staged = false; }

void ComputeBContraCuda(const RadialPartitioning& r, const Sizes& s,
                        const FlowControl& fc, int ncurr, double lamscale,
                        const Eigen::VectorXd& phipF,
                        const Eigen::VectorXd& phipH,
                        const Eigen::VectorXd& currH,
                        const Eigen::VectorXd& iotaH_in) {
  auto& S = State();
  const int ns_h = r.nsMaxH - r.nsMinH;
  const int ns_local = r.nsMaxF1 - r.nsMinF1;
  const int nZnT = s.nZnT;
  if (ns_h <= 0) {
    return;
  }
  S.EnsureBContraBuffers(ns_h, nZnT, ns_local);

  if (!S.phipF_staged) {
    CudaCheck(cudaMemcpyAsync(S.bufs.d_phipF.data(), phipF.data(),
                              sizeof(double) * ns_local, cudaMemcpyHostToDevice,
                              S.stream),
              "h2d phipF");
    S.phipF_staged = true;
  }
  if (!S.phipH_staged) {
    CudaCheck(cudaMemcpyAsync(S.bufs.d_phipH.data(), phipH.data(),
                              sizeof(double) * ns_h, cudaMemcpyHostToDevice,
                              S.stream),
              "h2d phipH");
    S.phipH_staged = true;
  }
  if (ncurr == 1) {
    if (!S.currH_staged) {
      CudaCheck(cudaMemcpyAsync(S.bufs.d_currH.data(), currH.data(),
                                sizeof(double) * ns_h, cudaMemcpyHostToDevice,
                                S.stream),
                "h2d currH");
      S.currH_staged = true;
    }
    if (!S.iotaH_seeded) {
      CudaCheck(cudaMemcpyAsync(S.bufs.d_iotaH.data(), iotaH_in.data(),
                                sizeof(double) * ns_h, cudaMemcpyHostToDevice,
                                S.stream),
                "h2d iotaH seed");
      S.iotaH_seeded = true;
    }
  } else if (!S.iotaH_seeded) {
    CudaCheck(cudaMemcpyAsync(S.bufs.d_iotaH_in.data(), iotaH_in.data(),
                              sizeof(double) * ns_h, cudaMemcpyHostToDevice,
                              S.stream),
              "h2d iotaH_in");
    S.iotaH_seeded = true;
  }

  const int jF_first = r.nsMinH - r.nsMinF1;
  const int jF_last_excl = r.nsMaxH + 1 - r.nsMinF1;
  const int phipF_jOff = r.nsMinH - r.nsMinF1;
  const int ns_mut = jF_last_excl - jF_first;
  if (ns_mut > 0) {
    constexpr int kTpb = 64;
    const dim3 blocks((nZnT + kTpb - 1) / kTpb, ns_mut, 1);
    k_bcontra_mutate_lambda<<<blocks, kTpb, 0, S.stream>>>(
        jF_first, jF_last_excl, nZnT, phipF_jOff, s.lthreed, lamscale, S.d_lu_e,
        S.d_lu_o, S.d_lv_e, S.d_lv_o, S.bufs.d_phipF.data());
    CudaCheck(cudaGetLastError(), "k_bcontra_mutate_lambda launch");
  }

  {
    constexpr int kTpb = 64;
    const dim3 blocks((nZnT + kTpb - 1) / kTpb, ns_h, 1);
    k_bcontra_bsupuv<<<blocks, kTpb, 0, S.stream>>>(
        ns_h, r.nsMinH - r.nsMinF1, nZnT, s.lthreed, S.d_lu_e, S.d_lu_o,
        S.d_lv_e, S.d_lv_o, S.bufs.d_sqrtSH.data(), S.bufs.d_gsqrt.data(),
        S.bufs.d_bsupu.data(), S.bufs.d_bsupv.data());
    CudaCheck(cudaGetLastError(), "k_bcontra_bsupuv launch");
  }

  if (ncurr == 1) {
    S.EnsureWIntStaged(s.nThetaEff, s.wInt.data());
    k_bcontra_jvplasma_reduce<<<ns_h, 32, 0, S.stream>>>(
        ns_h, nZnT, s.nThetaEff, s.lthreed, S.bufs.d_guu.data(),
        S.bufs.d_guv.data(), S.bufs.d_bsupu.data(), S.bufs.d_bsupv.data(),
        S.bufs.d_gsqrt.data(), S.bufs.d_wInt.data(), S.bufs.d_jvPlasma.data(),
        S.bufs.d_avg_guu_gsqrt.data());
    CudaCheck(cudaGetLastError(), "k_bcontra_jvplasma_reduce launch");
  }

  {
    constexpr int kTpb = 64;
    k_bcontra_chipH_iotaH<<<(ns_h + kTpb - 1) / kTpb, kTpb, 0, S.stream>>>(
        ns_h, ncurr, S.bufs.d_phipH.data(), S.bufs.d_currH.data(),
        S.bufs.d_iotaH_in.data(), S.bufs.d_jvPlasma.data(),
        S.bufs.d_avg_guu_gsqrt.data(), S.bufs.d_chipH.data(),
        S.bufs.d_iotaH.data());
    CudaCheck(cudaGetLastError(), "k_bcontra_chipH_iotaH launch");
  }

  {
    constexpr int kTpb = 32;
    k_bcontra_chipF_iotaF<<<(ns_local + kTpb - 1) / kTpb, kTpb, 0, S.stream>>>(
        ns_local, r.nsMinFi - r.nsMinF1, r.nsMaxFi - r.nsMinF1,
        (r.nsMinF1 == 0) ? 1 : 0, (r.nsMaxF1 == fc.ns) ? 1 : 0,
        r.nsMaxF1 - 1 - r.nsMinF1, r.nsMaxH - 1 - r.nsMinH,
        S.bufs.d_chipH.data(), S.bufs.d_iotaH.data(), S.bufs.d_chipF.data(),
        S.bufs.d_iotaF.data());
    CudaCheck(cudaGetLastError(), "k_bcontra_chipF_iotaF launch");
  }

  {
    constexpr int kTpb = 64;
    const dim3 blocks((nZnT + kTpb - 1) / kTpb, ns_h, 1);
    k_bcontra_bsupu_add_chip<<<blocks, kTpb, 0, S.stream>>>(
        ns_h, nZnT, S.bufs.d_chipH.data(), S.bufs.d_gsqrt.data(),
        S.bufs.d_bsupu.data());
    CudaCheck(cudaGetLastError(), "k_bcontra_bsupu_add_chip launch");
  }
}

void ComputePreconditioningMatrixCuda(
    const RadialPartitioning& r, const Sizes& s, const FlowControl& fc,
    double deltaS, int kEvenParity, int kOddParity, const Eigen::VectorXd& sm,
    const Eigen::VectorXd& sp, Eigen::VectorXd& m_axm, Eigen::VectorXd& m_axd,
    Eigen::VectorXd& m_bxm, Eigen::VectorXd& m_bxd, Eigen::VectorXd& m_cxd,
    int side) {
  auto& S = State();
  const int ns_h = r.nsMaxH - r.nsMinH;
  const int ns_local = r.nsMaxF1 - r.nsMinF1;
  const int ns_force_local = r.nsMaxF - r.nsMinF;
  if (ns_h <= 0 || ns_force_local <= 0) {
    return;
  }
  S.EnsurePrecondMatrixBuffers(ns_h, ns_force_local);
  S.EnsureWIntStaged(s.nThetaEff, s.wInt.data());

  const double* d_xs = (side == 0) ? S.bufs.d_zs.data() : S.bufs.d_rs.data();
  const double* d_xu12 =
      (side == 0) ? S.bufs.d_zu12.data() : S.bufs.d_ru12.data();
  const double* d_xu_e = (side == 0) ? S.d_zu_e : S.d_ru_e;
  const double* d_xu_o = (side == 0) ? S.d_zu_o : S.d_ru_o;
  const double* d_x1_o = (side == 0) ? S.d_z1_o : S.d_r1_o;

  if (!S.pm_sm_staged) {
    CudaCheck(
        cudaMemcpyAsync(S.bufs.d_pm_sm.data(), sm.data(), sizeof(double) * ns_h,
                        cudaMemcpyHostToDevice, S.stream),
        "h2d pm_sm");
    S.pm_sm_staged = true;
  }
  if (!S.pm_sp_staged) {
    CudaCheck(
        cudaMemcpyAsync(S.bufs.d_pm_sp.data(), sp.data(), sizeof(double) * ns_h,
                        cudaMemcpyHostToDevice, S.stream),
        "h2d pm_sp");
    S.pm_sp_staged = true;
  }

  constexpr double kPFactor = -4.0;
  k_pm_half_reductions<<<ns_h, 32, 0, S.stream>>>(
      ns_local, ns_h, s.nZnT, s.nThetaEff, kPFactor, deltaS, r.nsMinH,
      r.nsMinF1, S.bufs.d_r12.data(), S.bufs.d_totalPressure.data(),
      S.bufs.d_tau.data(), S.bufs.d_wInt.data(), d_xu12, d_xu_e, d_xu_o, d_x1_o,
      d_xs, S.bufs.d_sqrtSH.data(), S.bufs.d_bsupv.data(),
      S.bufs.d_gsqrt.data(), S.bufs.d_ax_scratch.data(),
      S.bufs.d_bx_scratch.data(), S.bufs.d_cx_scratch.data());
  CudaCheck(cudaGetLastError(), "k_pm_half_reductions launch");

  constexpr int kTpb = 64;
  k_pm_assemble_half<<<(ns_h + kTpb - 1) / kTpb, kTpb, 0, S.stream>>>(
      ns_h, kEvenParity, kOddParity, S.bufs.d_ax_scratch.data(),
      S.bufs.d_bx_scratch.data(), S.bufs.d_pm_sm.data(), S.bufs.d_pm_sp.data(),
      S.bufs.d_pm_axm.data(), S.bufs.d_pm_bxm.data());
  CudaCheck(cudaGetLastError(), "k_pm_assemble_half launch");

  k_pm_assemble_full<<<(ns_force_local + kTpb - 1) / kTpb, kTpb, 0, S.stream>>>(
      ns_h, ns_force_local, fc.ns, kEvenParity, kOddParity, r.nsMinF, r.nsMinH,
      S.bufs.d_ax_scratch.data(), S.bufs.d_bx_scratch.data(),
      S.bufs.d_cx_scratch.data(), S.bufs.d_pm_sm.data(), S.bufs.d_pm_sp.data(),
      S.bufs.d_pm_axd.data(), S.bufs.d_pm_bxd.data(), S.bufs.d_pm_cxd.data());
  CudaCheck(cudaGetLastError(), "k_pm_assemble_full launch");

  double* dst_axm =
      (side == 0) ? S.bufs.d_pmat_arm.data() : S.bufs.d_pmat_azm.data();
  double* dst_axd =
      (side == 0) ? S.bufs.d_pmat_ard.data() : S.bufs.d_pmat_azd.data();
  double* dst_bxm =
      (side == 0) ? S.bufs.d_pmat_brm.data() : S.bufs.d_pmat_bzm.data();
  double* dst_bxd =
      (side == 0) ? S.bufs.d_pmat_brd.data() : S.bufs.d_pmat_bzd.data();
  const std::size_t half_bytes = sizeof(double) * ns_h * 2;
  const std::size_t full_bytes = sizeof(double) * ns_force_local * 2;
  const std::size_t cxd_bytes = sizeof(double) * ns_force_local;

  CudaCheck(cudaMemcpyAsync(dst_axm, S.bufs.d_pm_axm.data(), half_bytes,
                            cudaMemcpyDeviceToDevice, S.stream),
            "d2d pmat axm");
  CudaCheck(cudaMemcpyAsync(dst_axd, S.bufs.d_pm_axd.data(), full_bytes,
                            cudaMemcpyDeviceToDevice, S.stream),
            "d2d pmat axd");
  CudaCheck(cudaMemcpyAsync(dst_bxm, S.bufs.d_pm_bxm.data(), half_bytes,
                            cudaMemcpyDeviceToDevice, S.stream),
            "d2d pmat bxm");
  CudaCheck(cudaMemcpyAsync(dst_bxd, S.bufs.d_pm_bxd.data(), full_bytes,
                            cudaMemcpyDeviceToDevice, S.stream),
            "d2d pmat bxd");
  CudaCheck(cudaMemcpyAsync(S.bufs.d_pmat_cxd.data(), S.bufs.d_pm_cxd.data(),
                            cxd_bytes, cudaMemcpyDeviceToDevice, S.stream),
            "d2d pmat cxd");

  CudaCheck(cudaMemcpyAsync(m_axm.data(), S.bufs.d_pm_axm.data(), half_bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "d2h pm axm");
  CudaCheck(cudaMemcpyAsync(m_axd.data(), S.bufs.d_pm_axd.data(), full_bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "d2h pm axd");
  CudaCheck(cudaMemcpyAsync(m_bxm.data(), S.bufs.d_pm_bxm.data(), half_bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "d2h pm bxm");
  CudaCheck(cudaMemcpyAsync(m_bxd.data(), S.bufs.d_pm_bxd.data(), full_bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "d2h pm bxd");
  CudaCheck(cudaMemcpyAsync(m_cxd.data(), S.bufs.d_pm_cxd.data(), cxd_bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "d2h pm cxd");
}

void UpdateLambdaPreconditionerCuda(const RadialPartitioning& r, const Sizes& s,
                                    double lambdaPreconditionerScale,
                                    double lamscale,
                                    double checkerboard_terms) {
  auto& S = State();
  const int ns_h = r.nsMaxH - r.nsMinH;
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  if (ns_h <= 0 || ns_con_local <= 0) {
    return;
  }
  S.EnsureLambdaPrecondBuffers(ns_con_local, s.mpol, s.ntor);
  S.EnsureWIntStaged(s.nThetaEff, s.wInt.data());

  const int lambda_stride = ns_con_local + 1;
  k_ulp_half_reductions<<<ns_h, 32, 0, S.stream>>>(
      ns_h, lambda_stride, s.nZnT, s.nThetaEff, s.lthreed, S.bufs.d_guu.data(),
      S.bufs.d_guv.data(), S.bufs.d_gvv.data(), S.bufs.d_gsqrt.data(),
      S.bufs.d_wInt.data(), S.bufs.d_bLambda.data(), S.bufs.d_dLambda.data(),
      S.bufs.d_cLambda.data());
  CudaCheck(cudaGetLastError(), "k_ulp_half_reductions launch");

  if (checkerboard_terms >= 0.0) {
    S.EnsureLambdaM0Buffers(lambda_stride, r.nsMaxFIncludingLcfs, s.ntor);
    constexpr int kTpb = 64;
    k_lambda_b_half_snapshot<<<(lambda_stride + kTpb - 1) / kTpb, kTpb, 0,
                               S.stream>>>(ns_h, lambda_stride,
                                           S.bufs.d_bLambda.data(),
                                           S.bufs.d_lambda_b_half.data());
    CudaCheck(cudaGetLastError(), "k_lambda_b_half_snapshot launch");
  }

  k_ulp_axis_extrap<<<1, 1, 0, S.stream>>>(
      (r.nsMinF == 0) ? 1 : 0, S.bufs.d_bLambda.data(), S.bufs.d_dLambda.data(),
      S.bufs.d_cLambda.data());
  CudaCheck(cudaGetLastError(), "k_ulp_axis_extrap launch");

  {
    const int jMin = (r.nsMinF == 0) ? 1 : 0;
    const int nsMinH_off = r.nsMinF - r.nsMinH;
    constexpr int kTpb = 64;
    k_ulp_full_grid_average<<<(ns_con_local + kTpb - 1) / kTpb, kTpb, 0,
                              S.stream>>>(
        ns_con_local, jMin, nsMinH_off, S.bufs.d_bLambda.data(),
        S.bufs.d_dLambda.data(), S.bufs.d_cLambda.data(),
        S.bufs.d_bLambda.data(), S.bufs.d_dLambda.data(),
        S.bufs.d_cLambda.data());
    CudaCheck(cudaGetLastError(), "k_ulp_full_grid_average launch");
  }

  const double pFactor = lambdaPreconditionerScale / (lamscale * lamscale);
  {
    const int jMin = (r.nsMinF == 0) ? 1 : 0;
    const int sqrtSF_off = r.nsMinF - r.nsMinF1;
    constexpr int kTpbM = 16;
    const dim3 blocks((s.mpol + kTpbM - 1) / kTpbM, s.ntor + 1, ns_con_local);
    k_ulp_assemble<<<blocks, kTpbM, 0, S.stream>>>(
        ns_con_local, jMin, s.mpol, s.ntor, s.nfp, pFactor,
        S.bufs.d_bLambda.data(), S.bufs.d_dLambda.data(),
        S.bufs.d_cLambda.data(), S.d_sqrtSF, sqrtSF_off,
        S.bufs.d_lambdaPreconditioner.data());
    CudaCheck(cudaGetLastError(), "k_ulp_assemble launch");
  }
}

void ComputeMHDForcesCuda(const RadialPartitioning& r, const Sizes& s,
                          const FlowControl& fc, bool lfreeb, double deltaS) {
  auto& S = State();
  const int ns_force_local = r.nsMaxF - r.nsMinF;
  if (ns_force_local <= 0) {
    return;
  }
  S.EnsureMHDForceBuffers(ns_force_local, s.nZnT, s.lthreed);

  const int jMaxRZ =
      lfreeb ? std::min(r.nsMaxF, fc.ns) : std::min(r.nsMaxF, fc.ns - 1);
  constexpr int kTpb = 64;
  const dim3 blocks((s.nZnT + kTpb - 1) / kTpb, ns_force_local, 1);
  k_compute_mhd_forces<<<blocks, kTpb, 0, S.stream>>>(
      S.ns_local_cached, ns_force_local, s.nZnT, s.lthreed, r.nsMinF, r.nsMinF1,
      r.nsMinH, r.nsMaxH, jMaxRZ, deltaS, S.d_r1_e, S.d_r1_o, S.d_ru_e,
      S.d_ru_o, S.d_rv_e, S.d_rv_o, S.d_zu_e, S.d_zu_o, S.d_zv_e, S.d_zv_o,
      S.d_z1_o, S.bufs.d_r12.data(), S.bufs.d_ru12.data(), S.bufs.d_zu12.data(),
      S.bufs.d_rs.data(), S.bufs.d_zs.data(), S.bufs.d_tau.data(),
      S.bufs.d_totalPressure.data(), S.bufs.d_gsqrt.data(),
      S.bufs.d_bsupu.data(), S.bufs.d_bsupv.data(), S.d_sqrtSF,
      S.bufs.d_sqrtSH.data(), S.bufs.d_armn_e.data(), S.bufs.d_armn_o.data(),
      S.bufs.d_azmn_e.data(), S.bufs.d_azmn_o.data(), S.bufs.d_brmn_e.data(),
      S.bufs.d_brmn_o.data(), S.bufs.d_bzmn_e.data(), S.bufs.d_bzmn_o.data(),
      S.bufs.d_crmn_e.data(), S.bufs.d_crmn_o.data(), S.bufs.d_czmn_e.data(),
      S.bufs.d_czmn_o.data());
  CudaCheck(cudaGetLastError(), "k_compute_mhd_forces launch");
}

void ComputeForceNormsCuda(const RadialPartitioning& r, const Sizes& s,
                           const FlowControl& fc, double magneticEnergy,
                           double thermalEnergy, double plasmaVolume,
                           double lamscale, double forceNorm1_host,
                           double& m_fNormRZ_out, double& m_fNormL_out,
                           double& m_fNorm1_out) {
  auto& S = State();
  const int ns_h = r.nsMaxH - r.nsMinH;
  if (ns_h <= 0) {
    m_fNormRZ_out = 0.0;
    m_fNormL_out = 0.0;
    m_fNorm1_out = 0.0;
    return;
  }
  S.EnsureForceNormBuffers(ns_h);
  S.EnsureScalarBuffers();
  S.EnsureWIntStaged(s.nThetaEff, s.wInt.data());

  k_force_norm_partials<<<ns_h, 32, 0, S.stream>>>(
      ns_h, s.nZnT, s.nThetaEff, r.nsMinH, r.nsMaxH - 1, fc.ns - 2,
      S.bufs.d_guu.data(), S.bufs.d_r12.data(), S.bufs.d_bsubu.data(),
      S.bufs.d_bsubv.data(), S.bufs.d_wInt.data(),
      S.bufs.d_forceNormRZ_partial.data(), S.bufs.d_forceNormL_partial.data());
  CudaCheck(cudaGetLastError(), "k_force_norm_partials launch");

  k_force_norm_final_reduce<<<1, 256, 0, S.stream>>>(
      ns_h, S.bufs.d_forceNormRZ_partial.data(),
      S.bufs.d_forceNormL_partial.data(), S.bufs.d_fnorm_scalars.data());
  CudaCheck(cudaGetLastError(), "k_force_norm_final_reduce launch");

  std::array<double, 2> sums{};
  CudaCheck(cudaMemcpyAsync(sums.data(), S.bufs.d_fnorm_scalars.data(),
                            sizeof(sums), cudaMemcpyDeviceToHost, S.stream),
            "d2h fnorm scalars");
  CudaCheck(cudaStreamSynchronize(S.stream), "fnorm stream sync");

  const double energyDensity =
      std::max(magneticEnergy, thermalEnergy) / plasmaVolume;
  m_fNormRZ_out = 1.0 / (sums[0] * energyDensity * energyDensity);
  m_fNormL_out = 1.0 / (sums[1] * lamscale * lamscale);
  m_fNorm1_out = 1.0 / forceNorm1_host;
}

void HybridLambdaForceCuda(const RadialPartitioning& r, const Sizes& s,
                           double lamscale,
                           const Eigen::VectorXd& radialBlending) {
  auto& S = State();
  const int ns_local = r.nsMaxF1 - r.nsMinF1;
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  const int ns_h = r.nsMaxH - r.nsMinH;
  if (ns_con_local <= 0) {
    return;
  }
  S.EnsureHybridLambdaBuffers(ns_local, ns_con_local, s.nZnT);

  if (!S.radialBlending_staged) {
    CudaCheck(cudaMemcpyAsync(S.bufs.d_radialBlending.data(),
                              radialBlending.data(), sizeof(double) * ns_local,
                              cudaMemcpyHostToDevice, S.stream),
              "h2d radialBlending");
    S.radialBlending_staged = true;
  }

  constexpr int kTpb = 64;
  const dim3 blocks((s.nZnT + kTpb - 1) / kTpb, ns_con_local, 1);
  k_hybrid_lambda_force<<<blocks, kTpb, 0, S.stream>>>(
      ns_local, ns_h, ns_con_local, s.nZnT, s.lthreed, r.nsMinF, r.nsMinF1,
      r.nsMinH, ns_h, lamscale, S.bufs.d_bsubu.data(), S.bufs.d_bsubv.data(),
      S.bufs.d_gvv.data(), S.bufs.d_gsqrt.data(), S.bufs.d_guv.data(),
      S.bufs.d_bsupu.data(), S.d_lu_e, S.d_lu_o, S.d_sqrtSF,
      S.bufs.d_sqrtSH.data(), S.bufs.d_radialBlending.data(),
      S.bufs.d_blmn_e.data(), S.bufs.d_blmn_o.data(), S.bufs.d_clmn_e.data(),
      S.bufs.d_clmn_o.data());
  CudaCheck(cudaGetLastError(), "k_hybrid_lambda_force launch");
}

void PressureAndEnergiesCuda(const RadialPartitioning& r, const Sizes& s,
                             const FlowControl& fc, double deltaS,
                             double adiabaticIndex,
                             const Eigen::VectorXd& massH,
                             double& m_thermalEnergy_out,
                             double& m_magneticEnergy_out,
                             double& m_mhdEnergy_out) {
  auto& S = State();
  const int ns_h = r.nsMaxH - r.nsMinH;
  if (ns_h <= 0) {
    m_thermalEnergy_out = 0.0;
    m_magneticEnergy_out = 0.0;
    m_mhdEnergy_out = 0.0;
    return;
  }
  S.EnsurePressureBuffers(ns_h, s.nZnT);
  S.EnsureScalarBuffers();
  S.EnsureWIntStaged(s.nThetaEff, s.wInt.data());

  if (!S.massH_staged) {
    CudaCheck(cudaMemcpyAsync(S.bufs.d_massH.data(), massH.data(),
                              sizeof(double) * ns_h, cudaMemcpyHostToDevice,
                              S.stream),
              "h2d massH");
    S.massH_staged = true;
  }

  {
    constexpr int kTpb = 32;
    k_pres_compute_and_thermal<<<(ns_h + kTpb - 1) / kTpb, kTpb, 0, S.stream>>>(
        ns_h, adiabaticIndex, r.nsMinH, r.nsMaxH - 1, fc.ns - 2,
        S.bufs.d_massH.data(), S.bufs.d_dVdsH.data(), S.bufs.d_presH.data(),
        S.bufs.d_thermal_partial.data());
    CudaCheck(cudaGetLastError(), "k_pres_compute_and_thermal launch");
  }

  k_pres_magnetic_partial_inline<<<ns_h, 32, 0, S.stream>>>(
      ns_h, s.nZnT, s.nThetaEff, r.nsMinH, r.nsMaxH - 1, fc.ns - 2,
      S.bufs.d_gsqrt.data(), S.bufs.d_bsupu.data(), S.bufs.d_bsubu.data(),
      S.bufs.d_bsupv.data(), S.bufs.d_bsubv.data(), S.bufs.d_wInt.data(),
      S.bufs.d_magnetic_partial.data());
  CudaCheck(cudaGetLastError(), "k_pres_magnetic_partial_inline launch");

  {
    constexpr int kTpb = 64;
    const dim3 b((s.nZnT + kTpb - 1) / kTpb, ns_h, 1);
    k_pres_totalpres_init_with_presH<<<b, kTpb, 0, S.stream>>>(
        ns_h, s.nZnT, S.bufs.d_bsupu.data(), S.bufs.d_bsubu.data(),
        S.bufs.d_bsupv.data(), S.bufs.d_bsubv.data(), S.bufs.d_presH.data(),
        S.bufs.d_totalPressure.data());
    CudaCheck(cudaGetLastError(), "k_pres_totalpres_init_with_presH launch");
  }

  k_pres_final_reduce<<<1, 256, 0, S.stream>>>(
      ns_h, deltaS, adiabaticIndex, S.bufs.d_thermal_partial.data(),
      S.bufs.d_magnetic_partial.data(), S.bufs.d_pressure_scalars.data());
  CudaCheck(cudaGetLastError(), "k_pres_final_reduce launch");

  CudaCheck(cudaMemcpyAsync(&m_thermalEnergy_out,
                            &S.bufs.d_pressure_scalars.data()[0],
                            sizeof(double), cudaMemcpyDeviceToHost, S.stream),
            "d2h pressure thermal");
  CudaCheck(cudaMemcpyAsync(&m_magneticEnergy_out,
                            &S.bufs.d_pressure_scalars.data()[1],
                            sizeof(double), cudaMemcpyDeviceToHost, S.stream),
            "d2h pressure magnetic");
  CudaCheck(
      cudaMemcpyAsync(&m_mhdEnergy_out, &S.bufs.d_pressure_scalars.data()[2],
                      sizeof(double), cudaMemcpyDeviceToHost, S.stream),
      "d2h pressure mhd");
}

void ComputeInitialVolumeCuda(const RadialPartitioning& r,
                              const FlowControl& fc, double deltaS,
                              double& m_voli_out) {
  auto& S = State();
  const int ns_h = r.nsMaxH - r.nsMinH;
  if (ns_h <= 0) {
    m_voli_out = 0.0;
    return;
  }
  S.EnsureScalarBuffers();

  constexpr double kTwoPi = 2.0 * std::numbers::pi;
  const double mult = deltaS * kTwoPi * kTwoPi;
  k_volume_reduce<<<1, 1, 0, S.stream>>>(ns_h, mult, r.nsMaxH - 1, fc.ns - 2,
                                         r.nsMinH, S.bufs.d_dVdsH.data(),
                                         S.bufs.d_scalar.data());
  CudaCheck(cudaGetLastError(), "k_volume_reduce launch voli");
  CudaCheck(cudaMemcpyAsync(&m_voli_out, S.bufs.d_scalar.data(), sizeof(double),
                            cudaMemcpyDeviceToHost, S.stream),
            "d2h voli");
  CudaCheck(cudaStreamSynchronize(S.stream), "voli stream sync");
}

void UpdateVolumeCuda(const RadialPartitioning& r, const FlowControl& fc,
                      double deltaS, double& m_plasmaVolume_out) {
  auto& S = State();
  const int ns_h = r.nsMaxH - r.nsMinH;
  if (ns_h <= 0) {
    m_plasmaVolume_out = 0.0;
    return;
  }
  S.EnsureScalarBuffers();

  k_volume_reduce<<<1, 1, 0, S.stream>>>(ns_h, deltaS, r.nsMaxH - 1, fc.ns - 2,
                                         r.nsMinH, S.bufs.d_dVdsH.data(),
                                         S.bufs.d_scalar.data());
  CudaCheck(cudaGetLastError(), "k_volume_reduce launch plasmaVolume");
  CudaCheck(cudaMemcpyAsync(&m_plasmaVolume_out, S.bufs.d_scalar.data(),
                            sizeof(double), cudaMemcpyDeviceToHost, S.stream),
            "d2h plasmaVolume");
  CudaCheck(cudaStreamSynchronize(S.stream), "plasmaVolume stream sync");
}

void ConstraintForceMultiplierCuda(const RadialPartitioning& r, const Sizes& s,
                                   const FlowControl& fc, double tcon0,
                                   Eigen::VectorXd& m_tcon_out) {
  auto& S = State();
  const int ns_force_local = r.nsMaxF - r.nsMinF;
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  if (ns_force_local <= 0) {
    return;
  }
  S.EnsureConstraintMultiplierBuffers(ns_force_local, ns_con_local, s.nZnT);
  S.EnsureWIntStaged(s.nThetaEff, s.wInt.data());

  double tcon_multiplier =
      tcon0 * (1.0 + fc.ns * (1.0 / 60.0 + fc.ns / (200.0 * 120.0)));
  tcon_multiplier /= 16.0;
  const double tcon_factor =
      tcon_multiplier * (32.0 * fc.deltaS) * (32.0 * fc.deltaS);

  const int jMin = (r.nsMinF == 0) ? 1 : 0;
  k_constraint_force_multiplier<<<ns_force_local, 32, 0, S.stream>>>(
      ns_force_local, s.nZnT, s.nThetaEff, jMin, /*kEven=*/0, tcon_factor,
      S.bufs.d_ruFull.data(), S.bufs.d_zuFull.data(), S.bufs.d_pmat_ard.data(),
      S.bufs.d_pmat_azd.data(), S.bufs.d_wInt.data(), S.bufs.d_tcon.data());
  CudaCheck(cudaGetLastError(), "k_constraint_force_multiplier launch");

  if (r.nsMaxF1 == fc.ns && ns_con_local >= 2) {
    const int last = (r.nsMaxF1 - 1) - r.nsMinF;
    k_halve_tcon_lcfs<<<1, 1, 0, S.stream>>>(last, S.bufs.d_tcon.data());
    CudaCheck(cudaGetLastError(), "k_halve_tcon_lcfs launch");
  }

  CudaCheck(cudaMemcpyAsync(m_tcon_out.data(), S.bufs.d_tcon.data(),
                            sizeof(double) * ns_force_local,
                            cudaMemcpyDeviceToHost, S.stream),
            "d2h tcon");
}

void EffectiveConstraintForceCuda(const RadialPartitioning& r, const Sizes& s) {
  auto& S = State();
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  if (ns_con_local <= 0) {
    return;
  }
  S.EnsureConstraintMultiplierBuffers(r.nsMaxF - r.nsMinF, ns_con_local,
                                      s.nZnT);
  S.EnsureRzCon0Buffers(ns_con_local, s.nZnT);

  const int jMin = (r.nsMinF == 0) ? 1 : 0;
  constexpr int kTpb = 64;
  const dim3 b((s.nZnT + kTpb - 1) / kTpb, ns_con_local, 1);
  k_effective_constraint_force<<<b, kTpb, 0, S.stream>>>(
      ns_con_local, s.nZnT, jMin, S.d_rCon, S.bufs.d_rCon0.data(), S.d_zCon,
      S.bufs.d_zCon0.data(), S.bufs.d_ruFull.data(), S.bufs.d_zuFull.data(),
      S.bufs.d_gConEff.data());
  CudaCheck(cudaGetLastError(), "k_effective_constraint_force launch");
}

void ScaleRZCon0Cuda(double factor) {
  auto& S = State();
  if (S.stream == nullptr || !S.bufs.d_rCon0) {
    return;
  }
  const int total = S.rzcon0_ns_con_cached * S.rzcon0_nZnT_cached;
  if (total <= 0) {
    return;
  }
  constexpr int kTpb = 256;
  k_scale_rzcon0<<<(total + kTpb - 1) / kTpb, kTpb, 0, S.stream>>>(
      total, factor, S.bufs.d_rCon0.data(), S.bufs.d_zCon0.data());
  CudaCheck(cudaGetLastError(), "k_scale_rzcon0 launch");
}

void FlushVacuumHostDataCuda(const RadialPartitioning& r, const Sizes& s,
                             Eigen::VectorXd& m_r1_e, Eigen::VectorXd& m_r1_o,
                             Eigen::VectorXd& m_z1_e,
                             Eigen::VectorXd& m_totalPressure,
                             Eigen::VectorXd& m_presH, Eigen::VectorXd& m_bucoH,
                             Eigen::VectorXd& m_bvcoH) {
  auto& S = State();
  if (S.stream == nullptr || S.d_r1_e == nullptr) {
    return;
  }
  const int nZnT = s.nZnT;
  const int ns_local = r.nsMaxF1 - r.nsMinF1;
  const int ns_h = r.nsMaxH - r.nsMinH;
  const std::size_t row_bytes = sizeof(double) * static_cast<std::size_t>(nZnT);

  if (r.nsMinF1 == 0) {
    CudaCheck(cudaMemcpyAsync(m_r1_e.data(), S.d_r1_e, row_bytes,
                              cudaMemcpyDeviceToHost, S.stream),
              "d2h r1_e axis row");
    CudaCheck(cudaMemcpyAsync(m_z1_e.data(), S.d_z1_e, row_bytes,
                              cudaMemcpyDeviceToHost, S.stream),
              "d2h z1_e axis row");
  }
  const std::size_t lcfs_off =
      static_cast<std::size_t>(ns_local - 1) * static_cast<std::size_t>(nZnT);
  CudaCheck(cudaMemcpyAsync(m_r1_e.data() + lcfs_off, S.d_r1_e + lcfs_off,
                            row_bytes, cudaMemcpyDeviceToHost, S.stream),
            "d2h r1_e lcfs row");
  CudaCheck(cudaMemcpyAsync(m_r1_o.data() + lcfs_off, S.d_r1_o + lcfs_off,
                            row_bytes, cudaMemcpyDeviceToHost, S.stream),
            "d2h r1_o lcfs row");
  if (S.bufs.d_totalPressure && ns_h >= 2) {
    const std::size_t off =
        static_cast<std::size_t>(ns_h - 2) * static_cast<std::size_t>(nZnT);
    CudaCheck(cudaMemcpyAsync(m_totalPressure.data() + off,
                              S.bufs.d_totalPressure.data() + off,
                              2 * row_bytes, cudaMemcpyDeviceToHost, S.stream),
              "d2h totalPressure edge rows");
  }
  if (S.bufs.d_presH && ns_h > 0 && m_presH.size() >= ns_h) {
    CudaCheck(cudaMemcpyAsync(m_presH.data(), S.bufs.d_presH.data(),
                              sizeof(double) * ns_h, cudaMemcpyDeviceToHost,
                              S.stream),
              "d2h presH");
  }
  if (S.bufs.d_bucoH && ns_h > 0 && m_bucoH.size() >= ns_h) {
    CudaCheck(cudaMemcpyAsync(m_bucoH.data(), S.bufs.d_bucoH.data(),
                              sizeof(double) * ns_h, cudaMemcpyDeviceToHost,
                              S.stream),
              "d2h bucoH");
  }
  if (S.bufs.d_bvcoH && ns_h > 0 && m_bvcoH.size() >= ns_h) {
    CudaCheck(cudaMemcpyAsync(m_bvcoH.data(), S.bufs.d_bvcoH.data(),
                              sizeof(double) * ns_h, cudaMemcpyDeviceToHost,
                              S.stream),
              "d2h bvcoH");
  }
  CudaCheck(cudaStreamSynchronize(S.stream), "vacuum host-data sync");
}

void StageRbsqCuda(const Eigen::VectorXd& rBSq) {
  auto& S = State();
  if (S.stream == nullptr) {
    return;
  }
  const std::size_t count = static_cast<std::size_t>(rBSq.size());
  S.bufs.d_rbsq.Ensure(count, "alloc d_rbsq");
  CudaCheck(
      cudaMemcpyAsync(S.bufs.d_rbsq.data(), rBSq.data(), sizeof(double) * count,
                      cudaMemcpyHostToDevice, S.stream),
      "h2d rbsq");
  S.rbsq_staged = true;
}

void AssembleTotalForcesCuda(const RadialPartitioning& r, const Sizes& s,
                             bool vacuum_edge) {
  auto& S = State();
  const int ns_force_local = r.nsMaxF - r.nsMinF;
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  if (ns_force_local <= 0) {
    return;
  }
  S.EnsureConstraintMultiplierBuffers(ns_force_local, ns_con_local, s.nZnT);
  S.EnsureRzCon0Buffers(ns_con_local, s.nZnT);

  if (vacuum_edge && S.bufs.d_rbsq && S.rbsq_staged) {
    constexpr int kEdgeTpb = 128;
    const int edge_row_off = (ns_force_local - 1) * s.nZnT;
    k_apply_rbsq_edge<<<(s.nZnT + kEdgeTpb - 1) / kEdgeTpb, kEdgeTpb, 0,
                        S.stream>>>(
        s.nZnT, edge_row_off, S.bufs.d_rbsq.data(), S.bufs.d_ruFull.data(),
        S.bufs.d_zuFull.data(), S.bufs.d_armn_e.data(), S.bufs.d_armn_o.data(),
        S.bufs.d_azmn_e.data(), S.bufs.d_azmn_o.data());
    CudaCheck(cudaGetLastError(), "k_apply_rbsq_edge launch");
  }

  constexpr int kTpb = 64;
  const dim3 b((s.nZnT + kTpb - 1) / kTpb, ns_force_local, 1);
  k_assemble_total_forces<<<b, kTpb, 0, S.stream>>>(
      ns_force_local, s.nZnT, r.nsMinF - r.nsMinF1, S.d_rCon,
      S.bufs.d_rCon0.data(), S.d_zCon, S.bufs.d_zCon0.data(),
      S.bufs.d_gCon.data(), S.bufs.d_ruFull.data(), S.bufs.d_zuFull.data(),
      S.d_sqrtSF, S.bufs.d_brmn_e.data(), S.bufs.d_brmn_o.data(),
      S.bufs.d_bzmn_e.data(), S.bufs.d_bzmn_o.data(), S.bufs.d_frcon_e.data(),
      S.bufs.d_frcon_o.data(), S.bufs.d_fzcon_e.data(),
      S.bufs.d_fzcon_o.data());
  CudaCheck(cudaGetLastError(), "k_assemble_total_forces launch");
}

void ApplyLambdaPreconditionerCuda(const RadialPartitioning& r, const Sizes& s,
                                   double checkerboard_terms,
                                   double step_scale) {
  auto& S = State();
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  if (ns_con_local <= 0) {
    return;
  }
  cudaStream_t st = S.stream;
  const int ns_total = r.nsMaxFIncludingLcfs;
  const bool m0_tridiagonal =
      checkerboard_terms >= 0.0 && s.lthreed && s.ntor >= 1;
  if (m0_tridiagonal) {
    S.EnsureLambdaM0Buffers(ns_con_local + 1, ns_total, s.ntor);
    constexpr int kTpb = 32;
    const dim3 b((ns_con_local + kTpb - 1) / kTpb, s.ntor, 1);
    k_lambda_m0_gather<<<b, kTpb, 0, st>>>(
        ns_con_local, s.mpol, s.ntor, r.nsMinF, ns_total,
        S.bufs.d_decomposed_flcs.data(), S.bufs.d_lambda_m0_c.data());
    CudaCheck(cudaGetLastError(), "k_lambda_m0_gather launch");
  }

  {
    constexpr int kTpb = 16;
    const dim3 b((s.ntor + 1 + kTpb - 1) / kTpb, s.mpol, ns_con_local);
    k_apply_lambda_preconditioner<<<b, kTpb, 0, st>>>(
        ns_con_local, s.mpol, s.ntor, s.lthreed,
        S.bufs.d_lambdaPreconditioner.data(), S.bufs.d_decomposed_flsc.data(),
        S.bufs.d_decomposed_flcs.data());
    CudaCheck(cudaGetLastError(), "k_apply_lambda_preconditioner launch");
  }

  if (m0_tridiagonal) {
    constexpr int kTpb = 32;
    k_lambda_m0_solve<<<(s.ntor + kTpb - 1) / kTpb, kTpb, 0, st>>>(
        s.mpol, s.ntor, s.nfp, r.nsMinF, ns_total, checkerboard_terms,
        step_scale, S.bufs.d_lambda_b_half.data(), S.bufs.d_lambda_m0_c.data(),
        S.bufs.d_lambda_m0_a.data(), S.bufs.d_decomposed_flcs.data());
    CudaCheck(cudaGetLastError(), "k_lambda_m0_solve launch");
  }
}

void AssembleRZPreconditionerCuda(const RadialPartitioning& r, const Sizes& s,
                                  const FlowControl& fc, int jMax) {
  auto& S = State();
  const int ns_force_local = r.nsMaxF - r.nsMinF;
  const int mnsize = s.mpol * (s.ntor + 1);
  if (ns_force_local <= 0 || mnsize <= 0) {
    return;
  }
  const int ns_total = fc.ns;
  const int num_basis = s.lthreed ? 2 : 1;
  S.EnsureRZBuffers(mnsize, ns_total, num_basis);

  const int lcfs_owning = (r.nsMaxF == fc.ns) ? 1 : 0;
  constexpr double kEdgePedestal = 0.05;
  constexpr double kFac = 0.25;
  const double mult_fact = std::min(kFac, kFac * fc.deltaS * 15.0);

  constexpr int kTpb = 32;
  const dim3 b(mnsize, (ns_total + kTpb - 1) / kTpb, 1);
  k_assemble_rz_preconditioner<<<b, kTpb, 0, S.stream>>>(
      s.mpol, s.ntor, s.nfp, ns_total, ns_force_local, r.nsMinF, r.nsMinH,
      r.nsMaxH, jMax, lcfs_owning, kEdgePedestal, mult_fact,
      S.bufs.d_pmat_arm.data(), S.bufs.d_pmat_brm.data(),
      S.bufs.d_pmat_azm.data(), S.bufs.d_pmat_bzm.data(),
      S.bufs.d_pmat_ard.data(), S.bufs.d_pmat_brd.data(),
      S.bufs.d_pmat_azd.data(), S.bufs.d_pmat_bzd.data(),
      S.bufs.d_pmat_cxd.data(), S.bufs.d_rz_aR.data(), S.bufs.d_rz_dR.data(),
      S.bufs.d_rz_bR.data(), S.bufs.d_rz_aZ.data(), S.bufs.d_rz_dZ.data(),
      S.bufs.d_rz_bZ.data(), S.bufs.d_rz_jMin.data());
  CudaCheck(cudaGetLastError(), "k_assemble_rz_preconditioner launch");
}

void ApplyRZPreconditionerCuda(const RadialPartitioning& r, const Sizes& s,
                               const FlowControl& fc, int jMaxRZ) {
  auto& S = State();
  const int ns_force_local = r.nsMaxF - r.nsMinF;
  const int mnsize = s.mpol * (s.ntor + 1);
  if (ns_force_local <= 0 || mnsize <= 0) {
    return;
  }
  const int ns_total = fc.ns;
  const int num_basis = s.lthreed ? 2 : 1;
  cudaStream_t st = S.stream;
  S.EnsureRZBuffers(mnsize, ns_total, num_basis);

  double* d_cR = S.bufs.d_rz_cR.data();
  double* d_cZ = S.bufs.d_rz_cZ.data();
  const int* d_jMin = S.bufs.d_rz_jMin.data();

  {
    constexpr int kTpb = 32;
    const dim3 b((ns_total + kTpb - 1) / kTpb, mnsize, 1);
    k_rz_transpose_in<<<b, kTpb, 0, st>>>(
        ns_force_local, s.mpol, s.ntor, ns_total, num_basis, r.nsMinF,
        s.lthreed, S.bufs.d_decomposed_frcc.data(),
        S.bufs.d_decomposed_frss.data(), S.bufs.d_decomposed_fzsc.data(),
        S.bufs.d_decomposed_fzcs.data(), d_cR, d_cZ);
    CudaCheck(cudaGetLastError(), "k_rz_transpose_in launch");
  }

  if (jMaxRZ > 1024) {
    constexpr int kTpbBlk = 128;
    const std::size_t blk_smem =
        static_cast<std::size_t>(jMaxRZ) * sizeof(double);
    const int blk_max_smem = S.MaxOptinSharedMemory();
    if (blk_smem > static_cast<std::size_t>(blk_max_smem)) {
      CudaCheck(cudaErrorInvalidValue,
                "rz radial solve: ns exceeds device shared-memory capacity");
    }
    if (blk_smem > static_cast<std::size_t>(48 * 1024)) {
      CudaCheck(
          cudaFuncSetAttribute(k_apply_rz_thomas_block,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(blk_smem)),
          "cudaFuncSetAttribute thomas_block");
    }
    k_apply_rz_thomas_block<<<mnsize, kTpbBlk, blk_smem, st>>>(
        mnsize, ns_total, num_basis, d_jMin, jMaxRZ, S.bufs.d_rz_aR.data(),
        S.bufs.d_rz_dR.data(), S.bufs.d_rz_bR.data(), d_cR);
    CudaCheck(cudaGetLastError(), "k_apply_rz_thomas_block R");
    k_apply_rz_thomas_block<<<mnsize, kTpbBlk, blk_smem, st>>>(
        mnsize, ns_total, num_basis, d_jMin, jMaxRZ, S.bufs.d_rz_aZ.data(),
        S.bufs.d_rz_dZ.data(), S.bufs.d_rz_bZ.data(), d_cZ);
    CudaCheck(cudaGetLastError(), "k_apply_rz_thomas_block Z");
  } else {
    int pcr_threads = 32;
    while (pcr_threads < jMaxRZ) {
      pcr_threads <<= 1;
    }
    pcr_threads = std::min(pcr_threads, 1024);
    const std::size_t pcr_smem =
        5 * static_cast<std::size_t>(ns_total) * sizeof(double);
    k_apply_rz_pcr<<<mnsize, pcr_threads, pcr_smem, st>>>(
        mnsize, ns_total, num_basis, d_jMin, jMaxRZ, S.bufs.d_rz_aR.data(),
        S.bufs.d_rz_dR.data(), S.bufs.d_rz_bR.data(), d_cR);
    CudaCheck(cudaGetLastError(), "k_apply_rz_pcr R");
    k_apply_rz_pcr<<<mnsize, pcr_threads, pcr_smem, st>>>(
        mnsize, ns_total, num_basis, d_jMin, jMaxRZ, S.bufs.d_rz_aZ.data(),
        S.bufs.d_rz_dZ.data(), S.bufs.d_rz_bZ.data(), d_cZ);
    CudaCheck(cudaGetLastError(), "k_apply_rz_pcr Z");
  }

  {
    constexpr int kTpb = 32;
    const dim3 b((ns_force_local + kTpb - 1) / kTpb, mnsize, 1);
    k_rz_transpose_out<<<b, kTpb, 0, st>>>(
        ns_force_local, s.mpol, s.ntor, ns_total, num_basis, r.nsMinF,
        s.lthreed, d_cR, d_cZ, S.bufs.d_decomposed_frcc.data(),
        S.bufs.d_decomposed_frss.data(), S.bufs.d_decomposed_fzsc.data(),
        S.bufs.d_decomposed_fzcs.data());
    CudaCheck(cudaGetLastError(), "k_rz_transpose_out launch");
  }
}

void DeAliasConstraintForceCuda(const RadialPartitioning& r, const Sizes& s,
                                const Eigen::VectorXd& faccon) {
  auto& S = State();
  const int ns_force_local = r.nsMaxF - r.nsMinF;
  if (ns_force_local <= 0) {
    return;
  }
  cudaStream_t st = S.stream;
  S.EnsureDealiasBuffers(s.mpol, s.ntor, ns_force_local);

  if (!S.dealias_faccon_staged) {
    CudaCheck(
        cudaMemcpyAsync(S.bufs.d_dealias_faccon.data(), faccon.data(),
                        sizeof(double) * s.mpol, cudaMemcpyHostToDevice, st),
        "h2d faccon");
    S.dealias_faccon_staged = true;
  }

  const int nnyq2_plus_1 = s.nnyq2 + 1;
  {
    constexpr int kTpb = 16;
    const dim3 b((s.ntor + 1 + kTpb - 1) / kTpb, s.mpol, ns_force_local);
    k_dealias_fwd<<<b, kTpb, 0, st>>>(
        ns_force_local, s.mpol, s.ntor, s.nZeta, s.nThetaReduced, s.nThetaEff,
        nnyq2_plus_1, S.bufs.d_gConEff.data(), S.bufs.d_tcon.data(),
        S.bufs.d_sinmui.data(), S.bufs.d_cosmui.data(),
        S.bufs.d_dealias_cosnv.data(), S.bufs.d_dealias_sinnv.data(),
        S.bufs.d_dealias_gsc.data(), S.bufs.d_dealias_gcs.data());
    CudaCheck(cudaGetLastError(), "k_dealias_fwd launch");
  }

  {
    constexpr int kTpb = 32;
    const dim3 b((s.nThetaReduced + kTpb - 1) / kTpb, s.nZeta, ns_force_local);
    k_dealias_inv<<<b, kTpb, 0, st>>>(
        ns_force_local, s.mpol, s.ntor, s.nZeta, s.nThetaReduced, s.nThetaEff,
        nnyq2_plus_1, S.bufs.d_dealias_gsc.data(), S.bufs.d_dealias_gcs.data(),
        S.bufs.d_sinmu.data(), S.bufs.d_cosmu.data(),
        S.bufs.d_dealias_cosnv.data(), S.bufs.d_dealias_sinnv.data(),
        S.bufs.d_dealias_faccon.data(), S.bufs.d_gCon.data());
    CudaCheck(cudaGetLastError(), "k_dealias_inv launch");
  }
}

}  // namespace vmecpp
