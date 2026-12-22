// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#include "vmecpp/vmec/ideal_mhd_model/fft_toroidal_cuda_common.cuh"

namespace vmecpp {

namespace {
__global__ void k_copy_active_cfg(
    int n_config, std::size_t per_cfg, const double* __restrict__ src,
    double* __restrict__ dst,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (config >= n_config || i >= per_cfg) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const std::size_t off = static_cast<std::size_t>(config) * per_cfg + i;
  dst[off] = src[off];
}

__global__ void k_lambda_b_half_snapshot(
    int n_config, int ns_h, int lambda_stride,
    const double* __restrict__ bLambda, double* __restrict__ b_half,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (config >= n_config || k >= lambda_stride) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const std::size_t idx = static_cast<std::size_t>(config) * lambda_stride +
                          static_cast<std::size_t>(k);
  b_half[idx] = (k >= 1 && k <= ns_h) ? bLambda[idx] : 0.0;
}

__global__ void k_scale_rzcon0(
    int n_config, int per_cfg, double factor, double* __restrict__ rCon0,
    double* __restrict__ zCon0,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= per_cfg) {
    return;
  }
  const std::size_t idx =
      static_cast<std::size_t>(config) * per_cfg + static_cast<std::size_t>(i);
  rCon0[idx] *= factor;
  zCon0[idx] *= factor;
}

__global__ void k_apply_rbsq_edge(
    int n_config, int nZnT, int row_off, int con_stride, int force_stride,
    const double* __restrict__ rbsq, const double* __restrict__ ruFull,
    const double* __restrict__ zuFull, double* __restrict__ armn_e,
    double* __restrict__ armn_o, double* __restrict__ azmn_e,
    double* __restrict__ azmn_o,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nZnT) {
    return;
  }
  const std::size_t idx_con = static_cast<std::size_t>(config) * con_stride +
                              static_cast<std::size_t>(row_off + i);
  const std::size_t idx_force =
      static_cast<std::size_t>(config) * force_stride +
      static_cast<std::size_t>(row_off + i);
  const double bsq = rbsq[static_cast<std::size_t>(config) * nZnT +
                          static_cast<std::size_t>(i)];
  const double ar = zuFull[idx_con] * bsq;
  const double az = ruFull[idx_con] * bsq;
  armn_e[idx_force] += ar;
  armn_o[idx_force] += ar;
  azmn_e[idx_force] -= az;
  azmn_o[idx_force] -= az;
}

__global__ void k_lambda_m0_gather(
    int n_config, int ns_local, int ns_con_local, int mpol, int ntor,
    int nsMinF, int ns_total, const double* __restrict__ flcs,
    double* __restrict__ m0_c,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int n = static_cast<int>(blockIdx.y) + 1;
  const int jF_local = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_local >= ns_con_local || n > ntor || jF_local + nsMinF >= ns_total) {
    return;
  }
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_local * mpol * (ntor + 1);
  const std::size_t row = static_cast<std::size_t>(config) * (ntor + 1) +
                          static_cast<std::size_t>(n);
  m0_c[row * ns_total + static_cast<std::size_t>(jF_local + nsMinF)] =
      flcs[cfg_spec + static_cast<std::size_t>(jF_local) * mpol * (ntor + 1) +
           n];
}

__global__ void k_lambda_m0_solve(
    int n_config, int ns_local, int mpol, int ntor, int nfp, int nsMinF,
    int ns_total, int lambda_stride, double checkerboard_terms,
    double lambda_preconditioner_scale, double lamscale,
    const double* __restrict__ d_lamscale_per_cfg,
    const double* __restrict__ b_half, double* __restrict__ m0_c,
    double* __restrict__ m0_a, double* __restrict__ flcs,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) + 1;
  if (n > ntor) {
    return;
  }
  const double lam_c =
      (d_lamscale_per_cfg != nullptr) ? d_lamscale_per_cfg[config] : lamscale;
  const double step_scale = lambda_preconditioner_scale / (lam_c * lam_c);
  const int ns = ns_total;
  const double tnn = static_cast<double>(n * nfp * n * nfp);
  const double* lb = b_half + static_cast<std::size_t>(config) * lambda_stride;
  const std::size_t row = static_cast<std::size_t>(config) * (ntor + 1) +
                          static_cast<std::size_t>(n);
  double* c = m0_c + row * ns;
  double* a = m0_a + row * ns;
  const double diagonal_factor =
      __dadd_rn(0.25, __dmul_rn(0.5, checkerboard_terms));

  auto coefficients = [&](int j, double& m_aj, double& m_dj, double& m_bj) {
    const double a_in = __dmul_rn(tnn, lb[j]);
    const double a_out = __dmul_rn(tnn, lb[j + 1]);
    m_bj = __dmul_rn(0.25, a_in);
    m_aj = __dmul_rn(0.25, a_out);
    m_dj = __dmul_rn(diagonal_factor, __dadd_rn(a_in, a_out));
    if (j == 1) {
      m_dj = __dadd_rn(m_dj, __dmul_rn(__dmul_rn(0.25, tnn), lb[1]));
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
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_local * mpol * (ntor + 1);
  for (int j = (nsMinF > 1 ? nsMinF : 1); j < ns; ++j) {
    flcs[cfg_spec + static_cast<std::size_t>(j - nsMinF) * mpol * (ntor + 1) +
         n] = __dmul_rn(c[j], step_scale);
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

  const std::uint8_t* active_mask = S.ActiveMaskPtr();
  constexpr int kTpb = 64;
  const dim3 blocks((nZnT + kTpb - 1) / kTpb, ns_h, S.n_config_max);
  k_jacobian_and_metric<<<blocks, kTpb, 0, S.stream>>>(
      S.n_config_max, S.ns_local_cached, ns_h, jF_in_offset, nZnT, s.lthreed,
      S.d_r1_e, S.d_r1_o, S.d_ru_e, S.d_ru_o, S.d_z1_e, S.d_z1_o, S.d_zu_e,
      S.d_zu_o, S.d_rv_e, S.d_rv_o, S.d_zv_e, S.d_zv_o, S.d_sqrtSF,
      S.bufs.d_sqrtSH.data(), deltaS, dSHalfDsInterp, S.bufs.d_r12.data(),
      S.bufs.d_ru12.data(), S.bufs.d_zu12.data(), S.bufs.d_rs.data(),
      S.bufs.d_zs.data(), S.bufs.d_tau.data(), S.bufs.d_gsqrt.data(),
      S.bufs.d_guu.data(), S.bufs.d_guv.data(), S.bufs.d_gvv.data(),
      active_mask);
  CudaCheck(cudaGetLastError(), "k_jacobian_and_metric launch");

  k_tau_minmax<<<S.n_config_max, 256, 0, S.stream>>>(
      S.n_config_max, ns_h * nZnT, S.bufs.d_tau.data(),
      S.bufs.d_jac_minmax.data(), active_mask);
  CudaCheck(cudaGetLastError(), "k_tau_minmax launch");

  const int n_cfg = S.n_config_max;
  if (static_cast<int>(S.jac_minmax_cache.size()) != 2 * n_cfg) {
    S.jac_minmax_cache.assign(static_cast<std::size_t>(2) * n_cfg, 0.0);
  }
  CudaCheck(
      cudaMemcpyAsync(S.jac_minmax_cache.data(), S.bufs.d_jac_minmax.data(),
                      sizeof(double) * S.jac_minmax_cache.size(),
                      cudaMemcpyDeviceToHost, S.stream),
      "d2h jac minmax");
  CudaCheck(cudaStreamSynchronize(S.stream), "jac stream sync");

  const double prod = S.jac_minmax_cache[0] * S.jac_minmax_cache[1];
  m_bad_jacobian = (prod < 0.0) || !std::isfinite(prod);
}

std::vector<std::uint8_t> BadJacobianPerCfgCuda(int n_cfg) {
  const auto& cache = State().jac_minmax_cache;
  std::vector<std::uint8_t> bad;
  if (n_cfg <= 0 || static_cast<int>(cache.size()) != 2 * n_cfg) {
    return bad;
  }
  bad.resize(static_cast<std::size_t>(n_cfg));
  for (int c = 0; c < n_cfg; ++c) {
    const double prod = cache[2 * c] * cache[2 * c + 1];
    bad[c] = (prod < 0.0 || !std::isfinite(prod)) ? 1 : 0;
  }
  return bad;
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

  const dim3 blocks(ns_h, 1, S.n_config_max);
  k_update_dvdsh<<<blocks, 32, 0, S.stream>>>(
      S.n_config_max, ns_h, s.nZnT, s.nThetaEff, signOfJacobian,
      S.bufs.d_gsqrt.data(), S.bufs.d_wInt.data(), S.bufs.d_dVdsH.data(),
      S.ActiveMaskPtr());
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
  const dim3 blocks((nZnT + kTpb - 1) / kTpb, ns_h, S.n_config_max);
  k_compute_bco<<<blocks, kTpb, 0, S.stream>>>(
      S.n_config_max, ns_h, nZnT, s.lthreed, S.bufs.d_guu.data(),
      S.bufs.d_guv.data(), S.bufs.d_gvv.data(), S.bufs.d_bsupu.data(),
      S.bufs.d_bsupv.data(), S.bufs.d_bsubu.data(), S.bufs.d_bsubv.data(),
      S.ActiveMaskPtr());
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

  const std::uint8_t* active_mask = S.ActiveMaskPtr();
  const dim3 blocks1(ns_h, 1, S.n_config_max);
  k_buco_bvco<<<blocks1, 32, 0, S.stream>>>(
      S.n_config_max, ns_h, s.nZnT, s.nThetaEff, S.bufs.d_bsubu.data(),
      S.bufs.d_bsubv.data(), S.bufs.d_wInt.data(), S.bufs.d_bucoH.data(),
      S.bufs.d_bvcoH.data(), active_mask);
  CudaCheck(cudaGetLastError(), "k_buco_bvco launch");

  const double signByDeltaS = signOfJacobian / deltaS;
  const double invDeltaS = 1.0 / deltaS;
  const int offset_jH = r.nsMinFi - r.nsMinH;
  const int offset_jF = r.nsMinFi - r.nsMinF1;
  constexpr int kTpb = 64;
  const dim3 blocks2((nsi + kTpb - 1) / kTpb, S.n_config_max, 1);
  k_radial_interior<<<blocks2, kTpb, 0, S.stream>>>(
      S.n_config_max, ns_h, ns_local, nsi, offset_jH, offset_jF, signByDeltaS,
      invDeltaS, S.bufs.d_bucoH.data(), S.bufs.d_bvcoH.data(),
      S.bufs.d_presH.data(), S.bufs.d_dVdsH.data(), S.bufs.d_chipF.data(),
      S.bufs.d_phipF.data(), S.bufs.d_jcurvF.data(), S.bufs.d_jcuruF.data(),
      S.bufs.d_presgradF.data(), S.bufs.d_dVdsF.data(), S.bufs.d_equiF.data(),
      active_mask);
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
  const dim3 blocks((nZnT + kTpb - 1) / kTpb, ns_con_local, S.n_config_max);
  k_rzcon_into_volume<<<blocks, kTpb, 0, S.stream>>>(
      S.n_config_max, ns_con_local, nZnT, jMin_con, lcfs_con_local,
      nsMinF_minus_nsMinF1, S.d_rCon, S.d_zCon, S.d_sqrtSF,
      S.bufs.d_rCon0.data(), S.bufs.d_zCon0.data(), S.ActiveMaskPtr());
  CudaCheck(cudaGetLastError(), "k_rzcon_into_volume launch");
}

void InvalidateStagedCurrHCuda() {
  auto& S = State();
  S.currH_staged = false;
  if (S.initialized && S.stream != nullptr) {
    S.DestroyGraphs(/*call_cuda_api=*/true);
  }
}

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
  S.EnsureLamscaleStaged(lamscale);

  const bool have_batch_profs = S.batch_prof_ncfg > 0 &&
                                S.batch_prof_nsf == ns_local &&
                                S.batch_prof_nsh == ns_h;
  if (!S.phipF_staged) {
    for (int cfg = 0; cfg < S.n_config_max; ++cfg) {
      const double* src =
          (have_batch_profs && cfg < S.batch_prof_ncfg)
              ? S.batch_phipF.data() + static_cast<std::size_t>(cfg) * ns_local
              : phipF.data();
      CudaCheck(
          cudaMemcpyAsync(
              S.bufs.d_phipF.data() + static_cast<std::size_t>(cfg) * ns_local,
              src, sizeof(double) * ns_local, cudaMemcpyHostToDevice, S.stream),
          "h2d phipF");
    }
    S.phipF_staged = true;
  }
  if (!S.phipH_staged) {
    for (int cfg = 0; cfg < S.n_config_max; ++cfg) {
      const double* src =
          (have_batch_profs && cfg < S.batch_prof_ncfg)
              ? S.batch_phipH.data() + static_cast<std::size_t>(cfg) * ns_h
              : phipH.data();
      CudaCheck(
          cudaMemcpyAsync(
              S.bufs.d_phipH.data() + static_cast<std::size_t>(cfg) * ns_h, src,
              sizeof(double) * ns_h, cudaMemcpyHostToDevice, S.stream),
          "h2d phipH");
    }
    S.phipH_staged = true;
  }
  if (ncurr == 1) {
    if (!S.currH_staged) {
      for (int cfg = 0; cfg < S.n_config_max; ++cfg) {
        const double* src =
            (have_batch_profs && cfg < S.batch_prof_ncfg)
                ? S.batch_currH.data() + static_cast<std::size_t>(cfg) * ns_h
                : currH.data();
        CudaCheck(
            cudaMemcpyAsync(
                S.bufs.d_currH.data() + static_cast<std::size_t>(cfg) * ns_h,
                src, sizeof(double) * ns_h, cudaMemcpyHostToDevice, S.stream),
            "h2d currH");
      }
      S.currH_staged = true;
    }
    if (!S.iotaH_seeded) {
      for (int cfg = 0; cfg < S.n_config_max; ++cfg) {
        const double* src =
            (have_batch_profs && cfg < S.batch_prof_ncfg)
                ? S.batch_iotaH.data() + static_cast<std::size_t>(cfg) * ns_h
                : iotaH_in.data();
        CudaCheck(
            cudaMemcpyAsync(
                S.bufs.d_iotaH.data() + static_cast<std::size_t>(cfg) * ns_h,
                src, sizeof(double) * ns_h, cudaMemcpyHostToDevice, S.stream),
            "h2d iotaH seed");
      }
      S.iotaH_seeded = true;
    }
  } else if (!S.iotaH_seeded) {
    for (int cfg = 0; cfg < S.n_config_max; ++cfg) {
      const double* src =
          (have_batch_profs && cfg < S.batch_prof_ncfg)
              ? S.batch_iotaH.data() + static_cast<std::size_t>(cfg) * ns_h
              : iotaH_in.data();
      CudaCheck(
          cudaMemcpyAsync(
              S.bufs.d_iotaH_in.data() + static_cast<std::size_t>(cfg) * ns_h,
              src, sizeof(double) * ns_h, cudaMemcpyHostToDevice, S.stream),
          "h2d iotaH_in");
    }
    S.iotaH_seeded = true;
  }

  const std::uint8_t* active_mask = S.ActiveMaskPtr();
  const int jF_first = r.nsMinH - r.nsMinF1;
  const int jF_last_excl = r.nsMaxH + 1 - r.nsMinF1;
  const int phipF_jOff = r.nsMinH - r.nsMinF1;
  const int ns_mut = jF_last_excl - jF_first;
  if (ns_mut > 0) {
    constexpr int kTpb = 64;
    const dim3 blocks((nZnT + kTpb - 1) / kTpb, ns_mut, S.n_config_max);
    k_bcontra_mutate_lambda<<<blocks, kTpb, 0, S.stream>>>(
        S.n_config_max, ns_local, jF_first, jF_last_excl, nZnT, phipF_jOff,
        s.lthreed, lamscale, S.bufs.d_lamscale_per_cfg.data(), S.d_lu_e,
        S.d_lu_o, S.d_lv_e, S.d_lv_o, S.bufs.d_phipF.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_bcontra_mutate_lambda launch");
  }

  {
    constexpr int kTpb = 64;
    const dim3 blocks((nZnT + kTpb - 1) / kTpb, ns_h, S.n_config_max);
    k_bcontra_bsupuv<<<blocks, kTpb, 0, S.stream>>>(
        S.n_config_max, ns_local, ns_h, r.nsMinH - r.nsMinF1, nZnT, s.lthreed,
        S.d_lu_e, S.d_lu_o, S.d_lv_e, S.d_lv_o, S.bufs.d_sqrtSH.data(),
        S.bufs.d_gsqrt.data(), S.bufs.d_bsupu.data(), S.bufs.d_bsupv.data(),
        active_mask);
    CudaCheck(cudaGetLastError(), "k_bcontra_bsupuv launch");
  }

  if (ncurr == 1) {
    S.EnsureWIntStaged(s.nThetaEff, s.wInt.data());
    const dim3 blocks(ns_h, 1, S.n_config_max);
    k_bcontra_jvplasma_reduce<<<blocks, 32, 0, S.stream>>>(
        S.n_config_max, ns_h, nZnT, s.nThetaEff, s.lthreed, S.bufs.d_guu.data(),
        S.bufs.d_guv.data(), S.bufs.d_bsupu.data(), S.bufs.d_bsupv.data(),
        S.bufs.d_gsqrt.data(), S.bufs.d_wInt.data(), S.bufs.d_jvPlasma.data(),
        S.bufs.d_avg_guu_gsqrt.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_bcontra_jvplasma_reduce launch");
  }

  {
    constexpr int kTpb = 64;
    const dim3 blocks((ns_h + kTpb - 1) / kTpb, S.n_config_max, 1);
    k_bcontra_chipH_iotaH<<<blocks, kTpb, 0, S.stream>>>(
        S.n_config_max, ns_h, ncurr, S.bufs.d_phipH.data(),
        S.bufs.d_currH.data(), S.bufs.d_iotaH_in.data(),
        S.bufs.d_jvPlasma.data(), S.bufs.d_avg_guu_gsqrt.data(),
        S.bufs.d_chipH.data(), S.bufs.d_iotaH.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_bcontra_chipH_iotaH launch");
  }

  {
    constexpr int kTpb = 32;
    const dim3 blocks((ns_local + kTpb - 1) / kTpb, S.n_config_max, 1);
    k_bcontra_chipF_iotaF<<<blocks, kTpb, 0, S.stream>>>(
        S.n_config_max, ns_h, ns_local, r.nsMinFi - r.nsMinF1,
        r.nsMaxFi - r.nsMinF1, (r.nsMinF1 == 0) ? 1 : 0,
        (r.nsMaxF1 == fc.ns) ? 1 : 0, r.nsMaxF1 - 1 - r.nsMinF1,
        r.nsMaxH - 1 - r.nsMinH, S.bufs.d_chipH.data(), S.bufs.d_iotaH.data(),
        S.bufs.d_chipF.data(), S.bufs.d_iotaF.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_bcontra_chipF_iotaF launch");
  }

  {
    constexpr int kTpb = 64;
    const dim3 blocks((nZnT + kTpb - 1) / kTpb, ns_h, S.n_config_max);
    k_bcontra_bsupu_add_chip<<<blocks, kTpb, 0, S.stream>>>(
        S.n_config_max, ns_h, nZnT, S.bufs.d_chipH.data(),
        S.bufs.d_gsqrt.data(), S.bufs.d_bsupu.data(), active_mask);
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
    for (int cfg = 0; cfg < S.n_config_max; ++cfg) {
      CudaCheck(cudaMemcpyAsync(S.bufs.d_pm_sm.data() +
                                    static_cast<std::size_t>(cfg) * ns_h,
                                sm.data(), sizeof(double) * ns_h,
                                cudaMemcpyHostToDevice, S.stream),
                "h2d pm_sm");
    }
    S.pm_sm_staged = true;
  }
  if (!S.pm_sp_staged) {
    for (int cfg = 0; cfg < S.n_config_max; ++cfg) {
      CudaCheck(cudaMemcpyAsync(S.bufs.d_pm_sp.data() +
                                    static_cast<std::size_t>(cfg) * ns_h,
                                sp.data(), sizeof(double) * ns_h,
                                cudaMemcpyHostToDevice, S.stream),
                "h2d pm_sp");
    }
    S.pm_sp_staged = true;
  }

  const std::uint8_t* active_mask = S.ActiveMaskPtr();
  constexpr double kPFactor = -4.0;
  const dim3 red_b(ns_h, 1, S.n_config_max);
  k_pm_half_reductions<<<red_b, 32, 0, S.stream>>>(
      S.n_config_max, ns_local, ns_h, s.nZnT, s.nThetaEff, kPFactor, deltaS,
      r.nsMinH, r.nsMinF1, S.bufs.d_r12.data(), S.bufs.d_totalPressure.data(),
      S.bufs.d_tau.data(), S.bufs.d_wInt.data(), d_xu12, d_xu_e, d_xu_o, d_x1_o,
      d_xs, S.bufs.d_sqrtSH.data(), S.bufs.d_bsupv.data(),
      S.bufs.d_gsqrt.data(), S.bufs.d_ax_scratch.data(),
      S.bufs.d_bx_scratch.data(), S.bufs.d_cx_scratch.data(), active_mask);
  CudaCheck(cudaGetLastError(), "k_pm_half_reductions launch");

  constexpr int kTpb = 64;
  const dim3 half_b((ns_h + kTpb - 1) / kTpb, S.n_config_max, 1);
  k_pm_assemble_half<<<half_b, kTpb, 0, S.stream>>>(
      S.n_config_max, ns_h, kEvenParity, kOddParity, S.bufs.d_ax_scratch.data(),
      S.bufs.d_bx_scratch.data(), S.bufs.d_pm_sm.data(), S.bufs.d_pm_sp.data(),
      S.bufs.d_pm_axm.data(), S.bufs.d_pm_bxm.data(), active_mask);
  CudaCheck(cudaGetLastError(), "k_pm_assemble_half launch");

  const dim3 full_b((ns_force_local + kTpb - 1) / kTpb, S.n_config_max, 1);
  k_pm_assemble_full<<<full_b, kTpb, 0, S.stream>>>(
      S.n_config_max, ns_h, ns_force_local, fc.ns, kEvenParity, kOddParity,
      r.nsMinF, r.nsMinH, S.bufs.d_ax_scratch.data(),
      S.bufs.d_bx_scratch.data(), S.bufs.d_cx_scratch.data(),
      S.bufs.d_pm_sm.data(), S.bufs.d_pm_sp.data(), S.bufs.d_pm_axd.data(),
      S.bufs.d_pm_bxd.data(), S.bufs.d_pm_cxd.data(), active_mask);
  CudaCheck(cudaGetLastError(), "k_pm_assemble_full launch");

  double* dst_axm =
      (side == 0) ? S.bufs.d_pmat_arm.data() : S.bufs.d_pmat_azm.data();
  double* dst_axd =
      (side == 0) ? S.bufs.d_pmat_ard.data() : S.bufs.d_pmat_azd.data();
  double* dst_bxm =
      (side == 0) ? S.bufs.d_pmat_brm.data() : S.bufs.d_pmat_bzm.data();
  double* dst_bxd =
      (side == 0) ? S.bufs.d_pmat_brd.data() : S.bufs.d_pmat_bzd.data();

  auto snapshot = [&](double* dst, const double* src, std::size_t per_cfg,
                      const char* what) {
    if (active_mask != nullptr) {
      constexpr int kCopyTpb = 256;
      const dim3 grid(
          static_cast<unsigned int>((per_cfg + kCopyTpb - 1) / kCopyTpb),
          S.n_config_max, 1);
      k_copy_active_cfg<<<grid, kCopyTpb, 0, S.stream>>>(
          S.n_config_max, per_cfg, src, dst, active_mask);
      CudaCheck(cudaGetLastError(), what);
    } else {
      CudaCheck(cudaMemcpyAsync(dst, src,
                                sizeof(double) *
                                    static_cast<std::size_t>(S.n_config_max) *
                                    per_cfg,
                                cudaMemcpyDeviceToDevice, S.stream),
                what);
    }
  };
  snapshot(dst_axm, S.bufs.d_pm_axm.data(), static_cast<std::size_t>(ns_h) * 2,
           "d2d pmat axm");
  snapshot(dst_axd, S.bufs.d_pm_axd.data(),
           static_cast<std::size_t>(ns_force_local) * 2, "d2d pmat axd");
  snapshot(dst_bxm, S.bufs.d_pm_bxm.data(), static_cast<std::size_t>(ns_h) * 2,
           "d2d pmat bxm");
  snapshot(dst_bxd, S.bufs.d_pm_bxd.data(),
           static_cast<std::size_t>(ns_force_local) * 2, "d2d pmat bxd");
  snapshot(S.bufs.d_pmat_cxd.data(), S.bufs.d_pm_cxd.data(),
           static_cast<std::size_t>(ns_force_local), "d2d pmat cxd");

  const std::size_t half_bytes_one = sizeof(double) * ns_h * 2;
  const std::size_t full_bytes_one = sizeof(double) * ns_force_local * 2;
  const std::size_t cxd_bytes_one = sizeof(double) * ns_force_local;
  CudaCheck(cudaMemcpyAsync(m_axm.data(), dst_axm, half_bytes_one,
                            cudaMemcpyDeviceToHost, S.stream),
            "d2h pm axm");
  CudaCheck(cudaMemcpyAsync(m_axd.data(), dst_axd, full_bytes_one,
                            cudaMemcpyDeviceToHost, S.stream),
            "d2h pm axd");
  CudaCheck(cudaMemcpyAsync(m_bxm.data(), dst_bxm, half_bytes_one,
                            cudaMemcpyDeviceToHost, S.stream),
            "d2h pm bxm");
  CudaCheck(cudaMemcpyAsync(m_bxd.data(), dst_bxd, full_bytes_one,
                            cudaMemcpyDeviceToHost, S.stream),
            "d2h pm bxd");
  CudaCheck(cudaMemcpyAsync(m_cxd.data(), S.bufs.d_pmat_cxd.data(),
                            cxd_bytes_one, cudaMemcpyDeviceToHost, S.stream),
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
  S.EnsureLamscaleStaged(lamscale);

  const std::uint8_t* active_mask = S.ActiveMaskPtr();
  const int lambda_stride = ns_con_local + 1;
  const dim3 red_b(ns_h, 1, S.n_config_max);
  k_ulp_half_reductions<<<red_b, 32, 0, S.stream>>>(
      S.n_config_max, ns_h, lambda_stride, s.nZnT, s.nThetaEff, s.lthreed,
      S.bufs.d_guu.data(), S.bufs.d_guv.data(), S.bufs.d_gvv.data(),
      S.bufs.d_gsqrt.data(), S.bufs.d_wInt.data(), S.bufs.d_bLambda.data(),
      S.bufs.d_dLambda.data(), S.bufs.d_cLambda.data(), active_mask);
  CudaCheck(cudaGetLastError(), "k_ulp_half_reductions launch");

  if (checkerboard_terms >= 0.0) {
    S.EnsureLambdaM0Buffers(lambda_stride, r.nsMaxFIncludingLcfs, s.ntor);
    constexpr int kTpb = 64;
    const dim3 snap_b((lambda_stride + kTpb - 1) / kTpb, S.n_config_max, 1);
    k_lambda_b_half_snapshot<<<snap_b, kTpb, 0, S.stream>>>(
        S.n_config_max, ns_h, lambda_stride, S.bufs.d_bLambda.data(),
        S.bufs.d_lambda_b_half.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_lambda_b_half_snapshot launch");
  }

  k_ulp_axis_extrap<<<S.n_config_max, 1, 0, S.stream>>>(
      S.n_config_max, lambda_stride, (r.nsMinF == 0) ? 1 : 0,
      S.bufs.d_bLambda.data(), S.bufs.d_dLambda.data(), S.bufs.d_cLambda.data(),
      active_mask);
  CudaCheck(cudaGetLastError(), "k_ulp_axis_extrap launch");

  {
    const int jMin = (r.nsMinF == 0) ? 1 : 0;
    const int nsMinH_off = r.nsMinF - r.nsMinH;
    constexpr int kTpb = 64;
    const dim3 avg_b((ns_con_local + kTpb - 1) / kTpb, S.n_config_max, 1);
    k_ulp_full_grid_average<<<avg_b, kTpb, 0, S.stream>>>(
        S.n_config_max, lambda_stride, ns_con_local, jMin, nsMinH_off,
        S.bufs.d_bLambda.data(), S.bufs.d_dLambda.data(),
        S.bufs.d_cLambda.data(), S.bufs.d_bLambda.data(),
        S.bufs.d_dLambda.data(), S.bufs.d_cLambda.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_ulp_full_grid_average launch");
  }

  {
    const int jMin = (r.nsMinF == 0) ? 1 : 0;
    const int sqrtSF_off = r.nsMinF - r.nsMinF1;
    constexpr int kTpbM = 16;
    const dim3 blocks((s.mpol + kTpbM - 1) / kTpbM, s.ntor + 1,
                      ns_con_local * S.n_config_max);
    k_ulp_assemble<<<blocks, kTpbM, 0, S.stream>>>(
        S.n_config_max, ns_con_local, lambda_stride, jMin, s.mpol, s.ntor,
        s.nfp, lambdaPreconditionerScale, lamscale,
        S.bufs.d_lamscale_per_cfg.data(), S.bufs.d_bLambda.data(),
        S.bufs.d_dLambda.data(), S.bufs.d_cLambda.data(), S.d_sqrtSF,
        sqrtSF_off, S.bufs.d_lambdaPreconditioner.data(), active_mask);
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
  if ((ns_force_local % 2) == 0) {
    const dim3 blocks_p((s.nZnT + kTpb - 1) / kTpb, ns_force_local / 2,
                        S.n_config_max);
    const dim3 tpb_p(kTpb, 2, 1);
    constexpr std::size_t kSmemBytes = sizeof(double) * 10 * kTpb;
    k_compute_mhd_forces_pair<<<blocks_p, tpb_p, kSmemBytes, S.stream>>>(
        S.n_config_max, S.ns_local_cached, ns_force_local, s.nZnT, s.lthreed,
        r.nsMinF, r.nsMinF1, r.nsMinH, r.nsMaxH, jMaxRZ, deltaS, S.d_r1_e,
        S.d_r1_o, S.d_ru_e, S.d_ru_o, S.d_rv_e, S.d_rv_o, S.d_zu_e, S.d_zu_o,
        S.d_zv_e, S.d_zv_o, S.d_z1_o, S.bufs.d_r12.data(), S.bufs.d_ru12.data(),
        S.bufs.d_zu12.data(), S.bufs.d_rs.data(), S.bufs.d_zs.data(),
        S.bufs.d_tau.data(), S.bufs.d_totalPressure.data(),
        S.bufs.d_gsqrt.data(), S.bufs.d_bsupu.data(), S.bufs.d_bsupv.data(),
        S.d_sqrtSF, S.bufs.d_sqrtSH.data(), S.bufs.d_armn_e.data(),
        S.bufs.d_armn_o.data(), S.bufs.d_azmn_e.data(), S.bufs.d_azmn_o.data(),
        S.bufs.d_brmn_e.data(), S.bufs.d_brmn_o.data(), S.bufs.d_bzmn_e.data(),
        S.bufs.d_bzmn_o.data(), S.bufs.d_crmn_e.data(), S.bufs.d_crmn_o.data(),
        S.bufs.d_czmn_e.data(), S.bufs.d_czmn_o.data(), S.ActiveMaskPtr());
    CudaCheck(cudaGetLastError(), "k_compute_mhd_forces_pair launch");
  } else {
    const dim3 blocks((s.nZnT + kTpb - 1) / kTpb, ns_force_local,
                      S.n_config_max);
    k_compute_mhd_forces<<<blocks, kTpb, 0, S.stream>>>(
        S.n_config_max, S.ns_local_cached, ns_force_local, s.nZnT, s.lthreed,
        r.nsMinF, r.nsMinF1, r.nsMinH, r.nsMaxH, jMaxRZ, deltaS, S.d_r1_e,
        S.d_r1_o, S.d_ru_e, S.d_ru_o, S.d_rv_e, S.d_rv_o, S.d_zu_e, S.d_zu_o,
        S.d_zv_e, S.d_zv_o, S.d_z1_o, S.bufs.d_r12.data(), S.bufs.d_ru12.data(),
        S.bufs.d_zu12.data(), S.bufs.d_rs.data(), S.bufs.d_zs.data(),
        S.bufs.d_tau.data(), S.bufs.d_totalPressure.data(),
        S.bufs.d_gsqrt.data(), S.bufs.d_bsupu.data(), S.bufs.d_bsupv.data(),
        S.d_sqrtSF, S.bufs.d_sqrtSH.data(), S.bufs.d_armn_e.data(),
        S.bufs.d_armn_o.data(), S.bufs.d_azmn_e.data(), S.bufs.d_azmn_o.data(),
        S.bufs.d_brmn_e.data(), S.bufs.d_brmn_o.data(), S.bufs.d_bzmn_e.data(),
        S.bufs.d_bzmn_o.data(), S.bufs.d_crmn_e.data(), S.bufs.d_crmn_o.data(),
        S.bufs.d_czmn_e.data(), S.bufs.d_czmn_o.data(), S.ActiveMaskPtr());
    CudaCheck(cudaGetLastError(), "k_compute_mhd_forces launch");
  }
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

  const std::uint8_t* active_mask = S.ActiveMaskPtr();
  const dim3 blocks(ns_h, 1, S.n_config_max);
  k_force_norm_partials<<<blocks, 32, 0, S.stream>>>(
      S.n_config_max, ns_h, s.nZnT, s.nThetaEff, r.nsMinH, r.nsMaxH - 1,
      fc.ns - 2, S.bufs.d_guu.data(), S.bufs.d_r12.data(),
      S.bufs.d_bsubu.data(), S.bufs.d_bsubv.data(), S.bufs.d_wInt.data(),
      S.bufs.d_forceNormRZ_partial.data(), S.bufs.d_forceNormL_partial.data(),
      active_mask);
  CudaCheck(cudaGetLastError(), "k_force_norm_partials launch");

  k_force_norm_final_reduce<<<S.n_config_max, 256, 0, S.stream>>>(
      S.n_config_max, ns_h, S.bufs.d_forceNormRZ_partial.data(),
      S.bufs.d_forceNormL_partial.data(), S.bufs.d_fnorm_scalars.data(),
      active_mask);
  CudaCheck(cudaGetLastError(), "k_force_norm_final_reduce launch");

  const int n_cfg = S.n_config_max;
  if (static_cast<int>(S.fnorm_scalars_cache.size()) != 2 * n_cfg) {
    S.fnorm_scalars_cache.assign(static_cast<std::size_t>(2) * n_cfg, 0.0);
  }
  CudaCheck(cudaMemcpyAsync(S.fnorm_scalars_cache.data(),
                            S.bufs.d_fnorm_scalars.data(),
                            sizeof(double) * S.fnorm_scalars_cache.size(),
                            cudaMemcpyDeviceToHost, S.stream),
            "d2h fnorm scalars");

  if (S.pts_x_initialized && S.bufs.d_pts_x_rcc) {
    S.EnsureFnorm1Buffer();
    const int ns_local_x = r.nsMaxF1 - r.nsMinF1;
    k_rz_norm_per_cfg<<<S.n_config_max, 1, 0, S.stream>>>(
        S.n_config_max, ns_local_x, r.nsMinF - r.nsMinF1,
        r.nsMaxFIncludingLcfs - r.nsMinF, s.mpol, s.ntor, s.lthreed,
        S.bufs.d_pts_x_rcc.data(), S.bufs.d_pts_x_rss.data(),
        S.bufs.d_pts_x_zsc.data(), S.bufs.d_pts_x_zcs.data(),
        S.bufs.d_fnorm1.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_rz_norm_per_cfg launch");
    S.fnorm1_device_filled = true;
    if (static_cast<int>(S.fnorm1_per_cfg_cache.size()) != n_cfg) {
      S.fnorm1_per_cfg_cache.assign(static_cast<std::size_t>(n_cfg), 0.0);
    }
    CudaCheck(cudaMemcpyAsync(S.fnorm1_per_cfg_cache.data(),
                              S.bufs.d_fnorm1.data(), sizeof(double) * n_cfg,
                              cudaMemcpyDeviceToHost, S.stream),
              "d2h fnorm1 per-cfg");
  }

  CudaCheck(cudaStreamSynchronize(S.stream), "fnorm stream sync");
  S.CommitPressureScalarsIfSynced();

  const double mag_e = (S.pressure_scalars_cache.size() >= 3)
                           ? S.pressure_scalars_cache[1]
                           : magneticEnergy;
  const double thm_e = (S.pressure_scalars_cache.size() >= 3)
                           ? S.pressure_scalars_cache[0]
                           : thermalEnergy;
  const double energyDensity = std::max(mag_e, thm_e) / plasmaVolume;
  m_fNormRZ_out =
      1.0 / (S.fnorm_scalars_cache[0] * energyDensity * energyDensity);
  m_fNormL_out = 1.0 / (S.fnorm_scalars_cache[1] * lamscale * lamscale);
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
  S.EnsureLamscaleStaged(lamscale);

  if (!S.radialBlending_staged) {
    for (int cfg = 0; cfg < S.n_config_max; ++cfg) {
      CudaCheck(
          cudaMemcpyAsync(S.bufs.d_radialBlending.data() +
                              static_cast<std::size_t>(cfg) * ns_local,
                          radialBlending.data(), sizeof(double) * ns_local,
                          cudaMemcpyHostToDevice, S.stream),
          "h2d radialBlending");
    }
    S.radialBlending_staged = true;
  }

  constexpr int kTpb = 64;
  const dim3 blocks((s.nZnT + kTpb - 1) / kTpb, ns_con_local, S.n_config_max);
  k_hybrid_lambda_force<<<blocks, kTpb, 0, S.stream>>>(
      S.n_config_max, ns_local, ns_h, ns_con_local, s.nZnT, s.lthreed, r.nsMinF,
      r.nsMinF1, r.nsMinH, ns_h, lamscale, S.bufs.d_lamscale_per_cfg.data(),
      S.bufs.d_bsubu.data(), S.bufs.d_bsubv.data(), S.bufs.d_gvv.data(),
      S.bufs.d_gsqrt.data(), S.bufs.d_guv.data(), S.bufs.d_bsupu.data(),
      S.d_lu_e, S.d_lu_o, S.d_sqrtSF, S.bufs.d_sqrtSH.data(),
      S.bufs.d_radialBlending.data(), S.bufs.d_blmn_e.data(),
      S.bufs.d_blmn_o.data(), S.bufs.d_clmn_e.data(), S.bufs.d_clmn_o.data(),
      S.ActiveMaskPtr());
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
    const bool have_batch_mass =
        S.batch_prof_ncfg > 0 && S.batch_prof_nsh == ns_h;
    for (int cfg = 0; cfg < S.n_config_max; ++cfg) {
      const double* src =
          (have_batch_mass && cfg < S.batch_prof_ncfg)
              ? S.batch_massH.data() + static_cast<std::size_t>(cfg) * ns_h
              : massH.data();
      CudaCheck(
          cudaMemcpyAsync(
              S.bufs.d_massH.data() + static_cast<std::size_t>(cfg) * ns_h, src,
              sizeof(double) * ns_h, cudaMemcpyHostToDevice, S.stream),
          "h2d massH");
    }
    S.massH_staged = true;
  }

  const std::uint8_t* active_mask = S.ActiveMaskPtr();
  {
    constexpr int kTpb = 32;
    const dim3 b((ns_h + kTpb - 1) / kTpb, S.n_config_max, 1);
    k_pres_compute_and_thermal<<<b, kTpb, 0, S.stream>>>(
        S.n_config_max, ns_h, adiabaticIndex, r.nsMinH, r.nsMaxH - 1, fc.ns - 2,
        S.bufs.d_massH.data(), S.bufs.d_dVdsH.data(), S.bufs.d_presH.data(),
        S.bufs.d_thermal_partial.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_pres_compute_and_thermal launch");
  }

  {
    const dim3 b(ns_h, 1, S.n_config_max);
    k_pres_magnetic_partial_inline<<<b, 32, 0, S.stream>>>(
        S.n_config_max, ns_h, s.nZnT, s.nThetaEff, r.nsMinH, r.nsMaxH - 1,
        fc.ns - 2, S.bufs.d_gsqrt.data(), S.bufs.d_bsupu.data(),
        S.bufs.d_bsubu.data(), S.bufs.d_bsupv.data(), S.bufs.d_bsubv.data(),
        S.bufs.d_wInt.data(), S.bufs.d_magnetic_partial.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_pres_magnetic_partial_inline launch");
  }

  {
    constexpr int kTpb = 64;
    const dim3 b((s.nZnT + kTpb - 1) / kTpb, ns_h, S.n_config_max);
    k_pres_totalpres_init_with_presH<<<b, kTpb, 0, S.stream>>>(
        S.n_config_max, ns_h, s.nZnT, S.bufs.d_bsupu.data(),
        S.bufs.d_bsubu.data(), S.bufs.d_bsupv.data(), S.bufs.d_bsubv.data(),
        S.bufs.d_presH.data(), S.bufs.d_totalPressure.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_pres_totalpres_init_with_presH launch");
  }

  k_pres_final_reduce<<<S.n_config_max, 256, 0, S.stream>>>(
      S.n_config_max, ns_h, deltaS, adiabaticIndex,
      S.bufs.d_thermal_partial.data(), S.bufs.d_magnetic_partial.data(),
      S.bufs.d_pressure_scalars.data(), active_mask);
  CudaCheck(cudaGetLastError(), "k_pres_final_reduce launch");

  // Stage into page-locked memory owned by CudaToroidalState so captured seg2
  // graphs never retain external Vmec member addresses or pageable vectors.
  (void)m_thermalEnergy_out;
  (void)m_magneticEnergy_out;
  (void)m_mhdEnergy_out;
  const std::size_t scalar_count = static_cast<std::size_t>(3) * S.n_config_max;
  CudaCheck(cudaMemcpyAsync(S.bufs.h_pressure_scalars.data(),
                            S.bufs.d_pressure_scalars.data(),
                            sizeof(double) * scalar_count,
                            cudaMemcpyDeviceToHost, S.stream),
            "d2h pressure scalars pinned");
  S.pressure_scalars_pending = true;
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
  k_volume_reduce<<<S.n_config_max, 1, 0, S.stream>>>(
      S.n_config_max, ns_h, mult, r.nsMaxH - 1, fc.ns - 2, r.nsMinH,
      S.bufs.d_dVdsH.data(), S.bufs.d_scalar.data(), S.ActiveMaskPtr());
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

  k_volume_reduce<<<S.n_config_max, 1, 0, S.stream>>>(
      S.n_config_max, ns_h, deltaS, r.nsMaxH - 1, fc.ns - 2, r.nsMinH,
      S.bufs.d_dVdsH.data(), S.bufs.d_scalar.data(), S.ActiveMaskPtr());
  CudaCheck(cudaGetLastError(), "k_volume_reduce launch plasmaVolume");
  const int n_cfg = S.n_config_max;
  if (static_cast<int>(S.plasma_volume_cache.size()) != n_cfg) {
    S.plasma_volume_cache.assign(static_cast<std::size_t>(n_cfg), 0.0);
  }
  CudaCheck(
      cudaMemcpyAsync(S.plasma_volume_cache.data(), S.bufs.d_scalar.data(),
                      sizeof(double) * n_cfg, cudaMemcpyDeviceToHost, S.stream),
      "d2h plasmaVolume");
  CudaCheck(cudaStreamSynchronize(S.stream), "plasmaVolume stream sync");
  S.CommitPressureScalarsIfSynced();
  m_plasmaVolume_out = S.plasma_volume_cache[0];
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

  const std::uint8_t* active_mask = S.ActiveMaskPtr();
  const int jMin = (r.nsMinF == 0) ? 1 : 0;
  const dim3 b(ns_force_local, 1, S.n_config_max);
  k_constraint_force_multiplier<<<b, 32, 0, S.stream>>>(
      S.n_config_max, ns_con_local, ns_force_local, s.nZnT, s.nThetaEff, jMin,
      /*kEven=*/0, tcon_factor, S.bufs.d_ruFull.data(), S.bufs.d_zuFull.data(),
      S.bufs.d_pmat_ard.data(), S.bufs.d_pmat_azd.data(), S.bufs.d_wInt.data(),
      S.bufs.d_tcon.data(), active_mask);
  CudaCheck(cudaGetLastError(), "k_constraint_force_multiplier launch");

  if (r.nsMaxF1 == fc.ns && ns_con_local >= 2) {
    const int last = (r.nsMaxF1 - 1) - r.nsMinF;
    k_halve_tcon_lcfs<<<S.n_config_max, 1, 0, S.stream>>>(
        S.n_config_max, ns_con_local, last, S.bufs.d_tcon.data(), active_mask);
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
  const dim3 b((s.nZnT + kTpb - 1) / kTpb, ns_con_local, S.n_config_max);
  k_effective_constraint_force<<<b, kTpb, 0, S.stream>>>(
      S.n_config_max, ns_con_local, s.nZnT, jMin, S.d_rCon,
      S.bufs.d_rCon0.data(), S.d_zCon, S.bufs.d_zCon0.data(),
      S.bufs.d_ruFull.data(), S.bufs.d_zuFull.data(), S.bufs.d_gConEff.data(),
      S.ActiveMaskPtr());
  CudaCheck(cudaGetLastError(), "k_effective_constraint_force launch");
}

void ScaleRZCon0Cuda(double factor) {
  auto& S = State();
  if (S.stream == nullptr || !S.bufs.d_rCon0) {
    return;
  }
  const int per_cfg = S.rzcon0_ns_con_cached * S.rzcon0_nZnT_cached;
  if (per_cfg <= 0) {
    return;
  }
  constexpr int kTpb = 256;
  const dim3 grid((per_cfg + kTpb - 1) / kTpb, S.n_config_max, 1);
  k_scale_rzcon0<<<grid, kTpb, 0, S.stream>>>(
      S.n_config_max, per_cfg, factor, S.bufs.d_rCon0.data(),
      S.bufs.d_zCon0.data(), S.ActiveMaskPtr());
  CudaCheck(cudaGetLastError(), "k_scale_rzcon0 launch");
}

void FlushVacuumHostDataCuda(int cfg, const RadialPartitioning& r,
                             const Sizes& s, Eigen::VectorXd& m_r1_e,
                             Eigen::VectorXd& m_r1_o, Eigen::VectorXd& m_z1_e,
                             Eigen::VectorXd& m_totalPressure,
                             Eigen::VectorXd& m_presH, Eigen::VectorXd& m_bucoH,
                             Eigen::VectorXd& m_bvcoH) {
  auto& S = State();
  if (S.stream == nullptr || S.d_r1_e == nullptr || cfg < 0 ||
      cfg >= S.n_config_max) {
    return;
  }
  const int nZnT = s.nZnT;
  const int ns_local = r.nsMaxF1 - r.nsMinF1;
  const int ns_h = r.nsMaxH - r.nsMinH;
  const std::size_t row_bytes = sizeof(double) * static_cast<std::size_t>(nZnT);
  const std::size_t cfg_full =
      static_cast<std::size_t>(cfg) * ns_local * static_cast<std::size_t>(nZnT);
  const std::size_t cfg_half =
      static_cast<std::size_t>(cfg) * ns_h * static_cast<std::size_t>(nZnT);
  const std::size_t cfg_prof = static_cast<std::size_t>(cfg) * ns_h;

  if (r.nsMinF1 == 0) {
    CudaCheck(cudaMemcpyAsync(m_r1_e.data(), S.d_r1_e + cfg_full, row_bytes,
                              cudaMemcpyDeviceToHost, S.stream),
              "d2h r1_e axis row");
    CudaCheck(cudaMemcpyAsync(m_z1_e.data(), S.d_z1_e + cfg_full, row_bytes,
                              cudaMemcpyDeviceToHost, S.stream),
              "d2h z1_e axis row");
  }
  const std::size_t lcfs_off =
      static_cast<std::size_t>(ns_local - 1) * static_cast<std::size_t>(nZnT);
  CudaCheck(
      cudaMemcpyAsync(m_r1_e.data() + lcfs_off, S.d_r1_e + cfg_full + lcfs_off,
                      row_bytes, cudaMemcpyDeviceToHost, S.stream),
      "d2h r1_e lcfs row");
  CudaCheck(
      cudaMemcpyAsync(m_r1_o.data() + lcfs_off, S.d_r1_o + cfg_full + lcfs_off,
                      row_bytes, cudaMemcpyDeviceToHost, S.stream),
      "d2h r1_o lcfs row");
  if (S.bufs.d_totalPressure && ns_h >= 2) {
    const std::size_t off =
        static_cast<std::size_t>(ns_h - 2) * static_cast<std::size_t>(nZnT);
    CudaCheck(cudaMemcpyAsync(m_totalPressure.data() + off,
                              S.bufs.d_totalPressure.data() + cfg_half + off,
                              2 * row_bytes, cudaMemcpyDeviceToHost, S.stream),
              "d2h totalPressure edge rows");
  }
  if (S.bufs.d_presH && ns_h > 0 && m_presH.size() >= ns_h) {
    CudaCheck(cudaMemcpyAsync(m_presH.data(), S.bufs.d_presH.data() + cfg_prof,
                              sizeof(double) * ns_h, cudaMemcpyDeviceToHost,
                              S.stream),
              "d2h presH");
  }
  if (S.bufs.d_bucoH && ns_h > 0 && m_bucoH.size() >= ns_h) {
    CudaCheck(cudaMemcpyAsync(m_bucoH.data(), S.bufs.d_bucoH.data() + cfg_prof,
                              sizeof(double) * ns_h, cudaMemcpyDeviceToHost,
                              S.stream),
              "d2h bucoH");
  }
  if (S.bufs.d_bvcoH && ns_h > 0 && m_bvcoH.size() >= ns_h) {
    CudaCheck(cudaMemcpyAsync(m_bvcoH.data(), S.bufs.d_bvcoH.data() + cfg_prof,
                              sizeof(double) * ns_h, cudaMemcpyDeviceToHost,
                              S.stream),
              "d2h bvcoH");
  }
  CudaCheck(cudaStreamSynchronize(S.stream), "vacuum host-data sync");
}

void StageRbsqCuda(int cfg, const Eigen::VectorXd& rBSq) {
  auto& S = State();
  if (S.stream == nullptr || cfg < 0 || cfg >= S.n_config_max) {
    return;
  }
  const int per_cfg = static_cast<int>(rBSq.size());
  const std::size_t total = static_cast<std::size_t>(S.n_config_max) *
                            static_cast<std::size_t>(per_cfg);
  S.bufs.d_rbsq.Ensure(total, "alloc d_rbsq");
  if (S.rbsq_per_cfg_cached != per_cfg) {
    CudaCheck(cudaMemsetAsync(S.bufs.d_rbsq.data(), 0, sizeof(double) * total,
                              S.stream),
              "zero d_rbsq");
    S.rbsq_per_cfg_cached = per_cfg;
  }
  CudaCheck(cudaMemcpyAsync(
                S.bufs.d_rbsq.data() + static_cast<std::size_t>(cfg) *
                                           static_cast<std::size_t>(per_cfg),
                rBSq.data(), sizeof(double) * per_cfg, cudaMemcpyHostToDevice,
                S.stream),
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

  const std::uint8_t* active_mask = S.ActiveMaskPtr();
  if (vacuum_edge && S.bufs.d_rbsq && S.rbsq_staged) {
    constexpr int kEdgeTpb = 128;
    const int edge_row_off = (ns_force_local - 1) * s.nZnT;
    const dim3 eb((s.nZnT + kEdgeTpb - 1) / kEdgeTpb, S.n_config_max, 1);
    k_apply_rbsq_edge<<<eb, kEdgeTpb, 0, S.stream>>>(
        S.n_config_max, s.nZnT, edge_row_off, ns_con_local * s.nZnT,
        ns_force_local * s.nZnT, S.bufs.d_rbsq.data(), S.bufs.d_ruFull.data(),
        S.bufs.d_zuFull.data(), S.bufs.d_armn_e.data(), S.bufs.d_armn_o.data(),
        S.bufs.d_azmn_e.data(), S.bufs.d_azmn_o.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_apply_rbsq_edge launch");
  }

  constexpr int kTpb = 64;
  const dim3 b((s.nZnT + kTpb - 1) / kTpb, ns_force_local, S.n_config_max);
  k_assemble_total_forces<<<b, kTpb, 0, S.stream>>>(
      S.n_config_max, ns_con_local, ns_force_local, s.nZnT,
      r.nsMinF - r.nsMinF1, S.d_rCon, S.bufs.d_rCon0.data(), S.d_zCon,
      S.bufs.d_zCon0.data(), S.bufs.d_gCon.data(), S.bufs.d_ruFull.data(),
      S.bufs.d_zuFull.data(), S.d_sqrtSF, S.bufs.d_brmn_e.data(),
      S.bufs.d_brmn_o.data(), S.bufs.d_bzmn_e.data(), S.bufs.d_bzmn_o.data(),
      S.bufs.d_frcon_e.data(), S.bufs.d_frcon_o.data(), S.bufs.d_fzcon_e.data(),
      S.bufs.d_fzcon_o.data(), active_mask);
  CudaCheck(cudaGetLastError(), "k_assemble_total_forces launch");
}

void ApplyLambdaPreconditionerCuda(const RadialPartitioning& r, const Sizes& s,
                                   double checkerboard_terms,
                                   double lambda_preconditioner_scale,
                                   double lamscale) {
  auto& S = State();
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  if (ns_con_local <= 0) {
    return;
  }
  cudaStream_t st = S.stream;
  S.EnsureLamscaleStaged(lamscale);
  const std::uint8_t* active_mask = S.ActiveMaskPtr();
  const int ns_total = r.nsMaxFIncludingLcfs;
  const bool m0_tridiagonal =
      checkerboard_terms >= 0.0 && s.lthreed && s.ntor >= 1;
  if (m0_tridiagonal) {
    S.EnsureLambdaM0Buffers(ns_con_local + 1, ns_total, s.ntor);
    constexpr int kTpb = 32;
    const dim3 b((ns_con_local + kTpb - 1) / kTpb, s.ntor, S.n_config_max);
    k_lambda_m0_gather<<<b, kTpb, 0, st>>>(
        S.n_config_max, S.ns_local_cached, ns_con_local, s.mpol, s.ntor,
        r.nsMinF, ns_total, S.bufs.d_decomposed_flcs.data(),
        S.bufs.d_lambda_m0_c.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_lambda_m0_gather launch");
  }

  {
    constexpr int kTpb = 16;
    const dim3 b((s.ntor + 1 + kTpb - 1) / kTpb, s.mpol,
                 ns_con_local * S.n_config_max);
    k_apply_lambda_preconditioner<<<b, kTpb, 0, st>>>(
        S.n_config_max, S.ns_local_cached, ns_con_local, s.mpol, s.ntor,
        s.lthreed, S.bufs.d_lambdaPreconditioner.data(),
        S.bufs.d_decomposed_flsc.data(), S.bufs.d_decomposed_flcs.data(),
        active_mask);
    CudaCheck(cudaGetLastError(), "k_apply_lambda_preconditioner launch");
  }

  if (m0_tridiagonal) {
    constexpr int kTpb = 32;
    const dim3 b((s.ntor + kTpb - 1) / kTpb, S.n_config_max, 1);
    k_lambda_m0_solve<<<b, kTpb, 0, st>>>(
        S.n_config_max, S.ns_local_cached, s.mpol, s.ntor, s.nfp, r.nsMinF,
        ns_total, ns_con_local + 1, checkerboard_terms,
        lambda_preconditioner_scale, lamscale, S.bufs.d_lamscale_per_cfg.data(),
        S.bufs.d_lambda_b_half.data(), S.bufs.d_lambda_m0_c.data(),
        S.bufs.d_lambda_m0_a.data(), S.bufs.d_decomposed_flcs.data(),
        active_mask);
    CudaCheck(cudaGetLastError(), "k_lambda_m0_solve launch");
  }
}

void AssembleRZPreconditionerCuda(const RadialPartitioning& r, const Sizes& s,
                                  const FlowControl& fc, int jMax) {
  auto& S = State();
  const int ns_force_local = r.nsMaxF - r.nsMinF;
  const int ns_h = r.nsMaxH - r.nsMinH;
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
  const dim3 b(mnsize, (ns_total + kTpb - 1) / kTpb, S.n_config_max);
  k_assemble_rz_preconditioner<<<b, kTpb, 0, S.stream>>>(
      S.n_config_max, ns_h, s.mpol, s.ntor, s.nfp, ns_total, ns_force_local,
      r.nsMinF, r.nsMinH, r.nsMaxH, jMax, lcfs_owning, kEdgePedestal, mult_fact,
      S.bufs.d_pmat_arm.data(), S.bufs.d_pmat_brm.data(),
      S.bufs.d_pmat_azm.data(), S.bufs.d_pmat_bzm.data(),
      S.bufs.d_pmat_ard.data(), S.bufs.d_pmat_brd.data(),
      S.bufs.d_pmat_azd.data(), S.bufs.d_pmat_bzd.data(),
      S.bufs.d_pmat_cxd.data(), S.bufs.d_rz_aR.data(), S.bufs.d_rz_dR.data(),
      S.bufs.d_rz_bR.data(), S.bufs.d_rz_aZ.data(), S.bufs.d_rz_dZ.data(),
      S.bufs.d_rz_bZ.data(), S.bufs.d_rz_jMin.data(), S.ActiveMaskPtr());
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
  const std::uint8_t* active_mask = S.ActiveMaskPtr();

  {
    constexpr int kTpb = 32;
    const dim3 b((ns_total + kTpb - 1) / kTpb, mnsize, S.n_config_max);
    k_rz_transpose_in<<<b, kTpb, 0, st>>>(
        S.n_config_max, S.ns_local_cached, ns_force_local, s.mpol, s.ntor,
        ns_total, num_basis, r.nsMinF, s.lthreed,
        S.bufs.d_decomposed_frcc.data(), S.bufs.d_decomposed_frss.data(),
        S.bufs.d_decomposed_fzsc.data(), S.bufs.d_decomposed_fzcs.data(), d_cR,
        d_cZ, active_mask);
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
    if (blk_smem > static_cast<std::size_t>(48 * 1024) &&
        static_cast<int>(blk_smem) > S.thomas_smem_attr_cached) {
      CudaCheck(
          cudaFuncSetAttribute(k_apply_rz_thomas_block,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(blk_smem)),
          "cudaFuncSetAttribute thomas_block");
      S.thomas_smem_attr_cached = static_cast<int>(blk_smem);
    }
    const int total_rows = S.n_config_max * mnsize;
    k_apply_rz_thomas_block<<<total_rows, kTpbBlk, blk_smem, st>>>(
        S.n_config_max, mnsize, ns_total, num_basis, d_jMin, jMaxRZ,
        S.bufs.d_rz_aR.data(), S.bufs.d_rz_dR.data(), S.bufs.d_rz_bR.data(),
        d_cR, active_mask);
    CudaCheck(cudaGetLastError(), "k_apply_rz_thomas_block R");
    k_apply_rz_thomas_block<<<total_rows, kTpbBlk, blk_smem, st>>>(
        S.n_config_max, mnsize, ns_total, num_basis, d_jMin, jMaxRZ,
        S.bufs.d_rz_aZ.data(), S.bufs.d_rz_dZ.data(), S.bufs.d_rz_bZ.data(),
        d_cZ, active_mask);
    CudaCheck(cudaGetLastError(), "k_apply_rz_thomas_block Z");
  } else {
    int pcr_threads = 32;
    while (pcr_threads < jMaxRZ) {
      pcr_threads <<= 1;
    }
    pcr_threads = std::min(pcr_threads, 1024);
    const std::size_t pcr_smem =
        5 * static_cast<std::size_t>(ns_total) * sizeof(double);
    const dim3 pcr_grid(mnsize, S.n_config_max, 1);
    k_apply_rz_pcr<<<pcr_grid, pcr_threads, pcr_smem, st>>>(
        S.n_config_max, mnsize, ns_total, num_basis, d_jMin, jMaxRZ,
        S.bufs.d_rz_aR.data(), S.bufs.d_rz_dR.data(), S.bufs.d_rz_bR.data(),
        d_cR, active_mask);
    CudaCheck(cudaGetLastError(), "k_apply_rz_pcr R");
    k_apply_rz_pcr<<<pcr_grid, pcr_threads, pcr_smem, st>>>(
        S.n_config_max, mnsize, ns_total, num_basis, d_jMin, jMaxRZ,
        S.bufs.d_rz_aZ.data(), S.bufs.d_rz_dZ.data(), S.bufs.d_rz_bZ.data(),
        d_cZ, active_mask);
    CudaCheck(cudaGetLastError(), "k_apply_rz_pcr Z");
  }

  {
    constexpr int kTpb = 32;
    const dim3 b((ns_force_local + kTpb - 1) / kTpb, mnsize, S.n_config_max);
    k_rz_transpose_out<<<b, kTpb, 0, st>>>(
        S.n_config_max, S.ns_local_cached, ns_force_local, s.mpol, s.ntor,
        ns_total, num_basis, r.nsMinF, s.lthreed, d_cR, d_cZ,
        S.bufs.d_decomposed_frcc.data(), S.bufs.d_decomposed_frss.data(),
        S.bufs.d_decomposed_fzsc.data(), S.bufs.d_decomposed_fzcs.data(),
        active_mask);
    CudaCheck(cudaGetLastError(), "k_rz_transpose_out launch");
  }
}

void DeAliasConstraintForceCuda(const RadialPartitioning& r, const Sizes& s,
                                const Eigen::VectorXd& faccon) {
  auto& S = State();
  const int ns_force_local = r.nsMaxF - r.nsMinF;
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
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

  const std::uint8_t* active_mask = S.ActiveMaskPtr();
  const int nnyq2_plus_1 = s.nnyq2 + 1;
  {
    constexpr int kTpb = 16;
    const dim3 b((s.ntor + 1 + kTpb - 1) / kTpb, s.mpol,
                 ns_force_local * S.n_config_max);
    k_dealias_fwd<<<b, kTpb, 0, st>>>(
        S.n_config_max, ns_force_local, ns_con_local, s.mpol, s.ntor, s.nZeta,
        s.nThetaReduced, s.nThetaEff, nnyq2_plus_1, S.bufs.d_gConEff.data(),
        S.bufs.d_tcon.data(), S.bufs.d_sinmui.data(), S.bufs.d_cosmui.data(),
        S.bufs.d_dealias_cosnv.data(), S.bufs.d_dealias_sinnv.data(),
        S.bufs.d_dealias_gsc.data(), S.bufs.d_dealias_gcs.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_dealias_fwd launch");
  }

  {
    const int ks_per_warp = (s.nThetaReduced > 0) ? (32 / s.nThetaReduced) : 0;
    if (ks_per_warp >= 2 && (32 % s.nThetaReduced) == 0) {
      const dim3 bp(1, (s.nZeta + ks_per_warp - 1) / ks_per_warp,
                    ns_force_local * S.n_config_max);
      const dim3 tp(32, 1, 1);
      k_dealias_inv_packed<<<bp, tp, 0, st>>>(
          S.n_config_max, ns_force_local, ns_con_local, s.mpol, s.ntor, s.nZeta,
          s.nThetaReduced, s.nThetaEff, nnyq2_plus_1,
          S.bufs.d_dealias_gsc.data(), S.bufs.d_dealias_gcs.data(),
          S.bufs.d_sinmu.data(), S.bufs.d_cosmu.data(),
          S.bufs.d_dealias_cosnv.data(), S.bufs.d_dealias_sinnv.data(),
          S.bufs.d_dealias_faccon.data(), S.bufs.d_gCon.data(), active_mask);
      CudaCheck(cudaGetLastError(), "k_dealias_inv_packed launch");
    } else {
      constexpr int kTpb = 32;
      const dim3 b((s.nThetaReduced + kTpb - 1) / kTpb, s.nZeta,
                   ns_force_local * S.n_config_max);
      k_dealias_inv<<<b, kTpb, 0, st>>>(
          S.n_config_max, ns_force_local, ns_con_local, s.mpol, s.ntor, s.nZeta,
          s.nThetaReduced, s.nThetaEff, nnyq2_plus_1,
          S.bufs.d_dealias_gsc.data(), S.bufs.d_dealias_gcs.data(),
          S.bufs.d_sinmu.data(), S.bufs.d_cosmu.data(),
          S.bufs.d_dealias_cosnv.data(), S.bufs.d_dealias_sinnv.data(),
          S.bufs.d_dealias_faccon.data(), S.bufs.d_gCon.data(), active_mask);
      CudaCheck(cudaGetLastError(), "k_dealias_inv launch");
    }
  }
}

}  // namespace vmecpp
