// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#include "vmecpp/vmec/ideal_mhd_model/fft_toroidal_cuda_common.cuh"

namespace vmecpp {

namespace {
__global__ void k_z2d_identity_nzeta1(int n,
                                      const cufftDoubleComplex* __restrict__ X,
                                      double* __restrict__ Y) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    Y[i] = X[i].x;
  }
}

__global__ void k_d2z_identity_nzeta1(int n, const double* __restrict__ Y,
                                      cufftDoubleComplex* __restrict__ X) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    X[i].x = Y[i];
    X[i].y = 0.0;
  }
}

void StageScalxcBroadcast(CudaToroidalState& m_state,
                          const Eigen::VectorXd& scalxc) {
  const int scalxc_len = static_cast<int>(scalxc.size());
  m_state.EnsureScalxcBuffer(scalxc_len);
  if (!m_state.scalxc_staged) {
    for (int cfg = 0; cfg < m_state.n_config_max; ++cfg) {
      CudaCheck(cudaMemcpyAsync(m_state.bufs.d_scalxc.data() +
                                    static_cast<std::size_t>(cfg) * scalxc_len,
                                scalxc.data(), sizeof(double) * scalxc_len,
                                cudaMemcpyHostToDevice, m_state.stream),
                "h2d scalxc broadcast");
    }
    m_state.scalxc_staged = true;
  }
}
}  // namespace

void FourierToReal3DSymmFastPoloidalCuda(const FourierGeometry& physical_x,
                                         const Eigen::VectorXd& xmpq,
                                         const RadialPartitioning& r,
                                         const Sizes& s,
                                         const RadialProfiles& rp,
                                         const FourierBasisFastPoloidal& fb) {
  auto& S = State();
  S.EnsureInitialized();

  const int ns_local = r.nsMaxF1 - r.nsMinF1;
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  if (ns_local <= 0) {
    return;
  }
  const int mpol = s.mpol;
  const int ntor = s.ntor;
  const int nhalf = s.nZeta / 2 + 1;
  const int nZeta = s.nZeta;
  const int nfp = s.nfp;
  const int nThetaReduced = s.nThetaReduced;
  const int nThetaEff = s.nThetaEff;
  const int n_cfg = S.n_config_run;

  if (S.ns_local_cached != ns_local || S.ns_con_local_cached != ns_con_local ||
      S.mpol_cached != mpol || S.ntor_cached != ntor ||
      S.nhalf_cached != nhalf || S.nZeta_cached != nZeta ||
      S.nThetaReduced_cached != nThetaReduced ||
      S.nThetaEff_cached != nThetaEff || S.n_config_max != n_cfg) {
    S.Reshape(ns_local, ns_con_local, mpol, ntor, nhalf, nZeta, nThetaReduced,
              nThetaEff, n_cfg);
    S.StageBasis(nhalf, mpol, nThetaReduced, fb.nscale.data(), fb.cosmu.data(),
                 fb.sinmu.data(), fb.cosmum.data(), fb.sinmum.data());
    S.StageBasisI(mpol, nThetaReduced, fb.cosmui.data(), fb.sinmui.data(),
                  fb.cosmumi.data(), fb.sinmumi.data());
    S.StageToroidalBasis(nZeta, s.nnyq2 + 1, fb.cosnv.data(), fb.sinnv.data());
    S.EnsureFourierForcesBuffers(ns_local, mpol, ntor);
  }

  cudaStream_t st = S.stream;

  const std::size_t one_spec_elems =
      static_cast<std::size_t>(ns_local) * mpol * (ntor + 1);
  const std::size_t one_spec_bytes = sizeof(double) * one_spec_elems;
  const std::size_t block_spec_elems =
      static_cast<std::size_t>(n_cfg) * one_spec_elems;
  double* h = S.bufs.h_specs_pinned.data();

  if (!S.specs_populated_from_device) {
    const std::array<const double*, 6> src = {
        physical_x.rmncc.data(), physical_x.rmnss.data(),
        physical_x.zmnsc.data(), physical_x.zmncs.data(),
        physical_x.lmnsc.data(), physical_x.lmncs.data()};
    if (S.batch_inputs_loaded < 0) {
      if (!S.batch_inputs_mem.empty() && S.batch_mem_shape[0] == n_cfg &&
          S.batch_mem_shape[1] == ns_local && S.batch_mem_shape[2] == mpol &&
          S.batch_mem_shape[3] == ntor) {
        const std::size_t total = S.batch_inputs_mem.size();
        S.bufs.h_batch_inputs_pinned.Ensure(total,
                                            "alloc h_batch_inputs_pinned");
        std::memcpy(S.bufs.h_batch_inputs_pinned.data(),
                    S.batch_inputs_mem.data(), sizeof(double) * total);
        S.batch_inputs_n_cfg = n_cfg;
        S.batch_inputs_one_spec_doubles = one_spec_elems;
        S.batch_inputs_loaded = 1;
      } else {
        S.batch_inputs_loaded = 0;
      }
    }

    if (S.batch_inputs_loaded == 1 && !S.batch_inputs_consumed) {
      const double* staged = S.bufs.h_batch_inputs_pinned.data();
      for (int sp = 0; sp < 6; ++sp) {
        const bool absent_2d = !s.lthreed && (sp == 1 || sp == 3 || sp == 5);
        for (int cfg = 0; cfg < n_cfg; ++cfg) {
          double* dst = h + static_cast<std::size_t>(sp) * block_spec_elems +
                        static_cast<std::size_t>(cfg) * one_spec_elems;
          if (absent_2d) {
            std::memset(dst, 0, one_spec_bytes);
          } else {
            const double* src_cfg =
                staged +
                static_cast<std::size_t>(sp) * n_cfg *
                    S.batch_inputs_one_spec_doubles +
                static_cast<std::size_t>(cfg) * S.batch_inputs_one_spec_doubles;
            std::memcpy(dst, src_cfg, one_spec_bytes);
          }
        }
      }
      S.batch_inputs_consumed = true;
    } else {
      for (int sp = 0; sp < 6; ++sp) {
        const bool absent_2d = !s.lthreed && (sp == 1 || sp == 3 || sp == 5);
        for (int cfg = 0; cfg < n_cfg; ++cfg) {
          double* dst = h + static_cast<std::size_t>(sp) * block_spec_elems +
                        static_cast<std::size_t>(cfg) * one_spec_elems;
          if (absent_2d) {
            std::memset(dst, 0, one_spec_bytes);
          } else {
            std::memcpy(dst, src[sp], one_spec_bytes);
          }
        }
      }
    }
  }

  std::memcpy(h + 6 * block_spec_elems, xmpq.data(), sizeof(double) * mpol);
  double* h_sqrtSF = h + 6 * block_spec_elems + mpol;
  for (int cfg = 0; cfg < n_cfg; ++cfg) {
    std::memcpy(h_sqrtSF + static_cast<std::size_t>(cfg) * ns_local,
                rp.sqrtSF.data(), sizeof(double) * ns_local);
  }

  if (S.specs_populated_from_device) {
    const std::size_t spec_elems = 6 * block_spec_elems;
    const std::size_t tail_bytes =
        sizeof(double) *
        (static_cast<std::size_t>(mpol) +
         static_cast<std::size_t>(n_cfg) * static_cast<std::size_t>(ns_local));
    CudaCheck(cudaMemcpyAsync(S.bufs.d_specs_block.data() + spec_elems,
                              S.bufs.h_specs_pinned.data() + spec_elems,
                              tail_bytes, cudaMemcpyHostToDevice, st),
              "h2d specs_block tail");
    S.specs_populated_from_device = false;
  } else {
    CudaCheck(cudaMemcpyAsync(S.bufs.d_specs_block.data(),
                              S.bufs.h_specs_pinned.data(), S.specs_block_bytes,
                              cudaMemcpyHostToDevice, st),
              "h2d specs_block");
  }

  const std::uint8_t* active_mask = S.ActiveMaskPtr();

  constexpr int kFillTpb = 256;
  const dim3 fill_blocks((kBatch * nhalf + kFillTpb - 1) / kFillTpb, mpol,
                         ns_local * S.n_config_max);
  k_fill_spectra<<<fill_blocks, kFillTpb, 0, st>>>(
      S.n_config_max, ns_local, mpol, ntor, nhalf, nfp, r.nsMinF1, S.d_rmncc,
      S.d_rmnss, S.d_zmnsc, S.d_zmncs, S.d_lmnsc, S.d_lmncs,
      S.bufs.d_nscale.data(), S.bufs.d_X.data(), active_mask);
  CudaCheck(cudaGetLastError(), "k_fill_spectra launch");

  if (nZeta == 1) {
    const int total_batches = S.n_config_max * ns_local * mpol * kBatch;
    constexpr int kTpb = 256;
    k_z2d_identity_nzeta1<<<(total_batches + kTpb - 1) / kTpb, kTpb, 0, st>>>(
        total_batches, S.bufs.d_X.data(), S.bufs.d_Y.data());
    CudaCheck(cudaGetLastError(), "k_z2d_identity_nzeta1");
  } else {
    CufftCheck(cufftExecZ2D(S.cufft_plan, S.bufs.d_X.data(), S.bufs.d_Y.data()),
               "cufftExecZ2D");
  }

  {
    constexpr int kWarpsPerBlock = 4;
    const int z_total = ns_local * S.n_config_max;
    const int z_blocks = (z_total + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const int ks_per_warp = (nThetaReduced > 0) ? (32 / nThetaReduced) : 0;
    const std::size_t pk_smem = sizeof(double) * kWarpsPerBlock *
                                static_cast<std::size_t>(ks_per_warp) * mpol *
                                kBatch;
    if (ks_per_warp >= 2 && (32 % nThetaReduced) == 0 && pk_smem <= 24 * 1024) {
      const dim3 pk_blocks(1, (nZeta + ks_per_warp - 1) / ks_per_warp,
                           z_blocks);
      const dim3 pk_tpb(32, kWarpsPerBlock, 1);
      k_scatter_main_and_con_packed<<<pk_blocks, pk_tpb, pk_smem, st>>>(
          S.n_config_max, ns_local, ns_con_local, mpol, nZeta, nThetaReduced,
          nThetaEff, S.bufs.d_Y.data(), S.bufs.d_cosmu.data(),
          S.bufs.d_sinmu.data(), S.bufs.d_cosmum.data(), S.bufs.d_sinmum.data(),
          S.d_xmpq, S.d_sqrtSF, S.d_r1_e, S.d_r1_o, S.d_ru_e, S.d_ru_o,
          S.d_rv_e, S.d_rv_o, S.d_z1_e, S.d_z1_o, S.d_zu_e, S.d_zu_o, S.d_zv_e,
          S.d_zv_o, S.d_lu_e, S.d_lu_o, S.d_lv_e, S.d_lv_o, S.d_rCon, S.d_zCon,
          active_mask);
      CudaCheck(cudaGetLastError(), "k_scatter_main_and_con_packed launch");
    } else {
      const dim3 scatter_blocks((nThetaReduced + 31) / 32, nZeta, z_blocks);
      const dim3 scatter_tpb(32, kWarpsPerBlock, 1);
      const std::size_t smem_bytes =
          sizeof(double) * kWarpsPerBlock * mpol * kBatch;
      k_scatter_main_and_con<<<scatter_blocks, scatter_tpb, smem_bytes, st>>>(
          S.n_config_max, ns_local, ns_con_local, mpol, nZeta, nThetaReduced,
          nThetaEff, S.bufs.d_Y.data(), S.bufs.d_cosmu.data(),
          S.bufs.d_sinmu.data(), S.bufs.d_cosmum.data(), S.bufs.d_sinmum.data(),
          S.d_xmpq, S.d_sqrtSF, S.d_r1_e, S.d_r1_o, S.d_ru_e, S.d_ru_o,
          S.d_rv_e, S.d_rv_o, S.d_z1_e, S.d_z1_o, S.d_zu_e, S.d_zu_o, S.d_zv_e,
          S.d_zv_o, S.d_lu_e, S.d_lu_o, S.d_lv_e, S.d_lv_o, S.d_rCon, S.d_zCon,
          active_mask);
      CudaCheck(cudaGetLastError(), "k_scatter_main_and_con launch");
    }
  }

  const int nZnT = nZeta * nThetaEff;
  const int outer_idx = (ns_local - 1) * nZnT;
  const int inner_idx = (ns_local - 1) * nZnT + (nThetaReduced - 1);
  k_extract_geom_scalars<<<1, 1, 0, st>>>(S.d_r1_e, S.d_r1_o, S.d_z1_e,
                                          outer_idx, inner_idx,
                                          S.bufs.d_geom_scalars.data());
  CudaCheck(cudaGetLastError(), "k_extract_geom_scalars launch");
  CudaCheck(cudaMemcpyAsync(S.bufs.h_geom_scalars.data(),
                            S.bufs.d_geom_scalars.data(), 6 * sizeof(double),
                            cudaMemcpyDeviceToHost, st),
            "d2h geom_scalars");

  S.fwd_geom_pending = true;
  S.fwd_geom_outer_idx = outer_idx;
  S.fwd_geom_inner_idx = inner_idx;
}

void ForcesToFourier3DSymmFastPoloidalCuda(
    const RadialPartitioning& rp, const FlowControl& fc, const Sizes& s,
    VacuumPressureState vacuum_pressure_state) {
  auto& S = State();
  S.EnsureInitialized();

  const int ns_local = rp.nsMaxF1 - rp.nsMinF1;
  const int ns_force_local = rp.nsMaxF - rp.nsMinF;
  const int ns_con_local = rp.nsMaxFIncludingLcfs - rp.nsMinF;
  if (ns_local <= 0) {
    return;
  }
  const int mpol = s.mpol;
  const int ntor = s.ntor;
  const int nhalf = s.nZeta / 2 + 1;
  const int nZeta = s.nZeta;
  const int nfp = s.nfp;
  const int nThetaReduced = s.nThetaReduced;
  const int nThetaEff = s.nThetaEff;

  cudaStream_t st = S.stream;
  const int nsMinF_to_nsMinF1 = rp.nsMinF - rp.nsMinF1;
  const std::uint8_t* active_mask = S.ActiveMaskPtr();

  {
    constexpr int kTpb = 32;
    const dim3 b((nZeta + kTpb - 1) / kTpb, mpol * kBatch,
                 ns_local * S.n_config_max);
    k_inverse_fill<<<b, kTpb, 0, st>>>(
        S.n_config_max, ns_local, mpol, nZeta, nThetaReduced, nThetaEff,
        s.lthreed, nsMinF_to_nsMinF1, ns_force_local, ns_con_local, S.d_xmpq,
        S.bufs.d_cosmui.data(), S.bufs.d_sinmui.data(), S.bufs.d_cosmumi.data(),
        S.bufs.d_sinmumi.data(), S.bufs.d_armn_e.data(), S.bufs.d_armn_o.data(),
        S.bufs.d_azmn_e.data(), S.bufs.d_azmn_o.data(), S.bufs.d_brmn_e.data(),
        S.bufs.d_brmn_o.data(), S.bufs.d_bzmn_e.data(), S.bufs.d_bzmn_o.data(),
        S.bufs.d_blmn_e.data(), S.bufs.d_blmn_o.data(), S.bufs.d_crmn_e.data(),
        S.bufs.d_crmn_o.data(), S.bufs.d_czmn_e.data(), S.bufs.d_czmn_o.data(),
        S.bufs.d_clmn_e.data(), S.bufs.d_clmn_o.data(), S.bufs.d_frcon_e.data(),
        S.bufs.d_frcon_o.data(), S.bufs.d_fzcon_e.data(),
        S.bufs.d_fzcon_o.data(), S.bufs.d_Y.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_inverse_fill launch");
  }

  if (nZeta == 1) {
    const int total_batches = S.n_config_max * ns_local * mpol * kBatch;
    constexpr int kTpb = 256;
    k_d2z_identity_nzeta1<<<(total_batches + kTpb - 1) / kTpb, kTpb, 0, st>>>(
        total_batches, S.bufs.d_Y.data(), S.bufs.d_X.data());
    CudaCheck(cudaGetLastError(), "k_d2z_identity_nzeta1");
  } else {
    CufftCheck(
        cufftExecD2Z(S.cufft_plan_r2c, S.bufs.d_Y.data(), S.bufs.d_X.data()),
        "cufftExecD2Z");
  }

  int jMaxRZ_global = std::min(rp.nsMaxF, fc.ns - 1);
  if (fc.lfreeb && vacuum_pressure_state >= VacuumPressureState::kInitialized) {
    jMaxRZ_global = std::min(rp.nsMaxF, fc.ns);
  }
  const int jMaxRZ_local = std::clamp(jMaxRZ_global - rp.nsMinF1, 0, ns_local);
  const int jMinL_local = std::max(0, 1 - rp.nsMinF1);

  {
    constexpr int kTpb = 32;
    const dim3 b((ntor + kTpb) / kTpb, mpol, ns_local * S.n_config_max);
    k_inverse_scatter<<<b, kTpb, 0, st>>>(
        S.n_config_max, ns_local, mpol, ntor, nhalf, nfp, nZeta, s.lthreed,
        rp.nsMinF1, jMaxRZ_local, jMinL_local, S.bufs.d_X.data(),
        S.bufs.d_nscale.data(), S.bufs.d_frcc.data(), S.bufs.d_frss.data(),
        S.bufs.d_fzsc.data(), S.bufs.d_fzcs.data(), S.bufs.d_flsc.data(),
        S.bufs.d_flcs.data(), active_mask);
    CudaCheck(cudaGetLastError(), "k_inverse_scatter launch");
  }
}

void ComputeRuZuFullCuda(const RadialPartitioning& r, const Sizes& s) {
  auto& S = State();
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  const int nZnT = s.nZnT;
  if (ns_con_local <= 0) {
    return;
  }
  S.EnsureConstraintMultiplierBuffers(r.nsMaxF - r.nsMinF, ns_con_local, nZnT);

  const int nsMinF_to_nsMinF1 = r.nsMinF - r.nsMinF1;
  constexpr int kTpb = 64;
  const dim3 b((nZnT + kTpb - 1) / kTpb, ns_con_local, S.n_config_max);
  k_compute_ru_zu_full<<<b, kTpb, 0, S.stream>>>(
      S.n_config_max, S.ns_local_cached, ns_con_local, nZnT, nsMinF_to_nsMinF1,
      S.d_ru_e, S.d_ru_o, S.d_zu_e, S.d_zu_o, S.d_sqrtSF,
      S.bufs.d_ruFull.data(), S.bufs.d_zuFull.data(), S.ActiveMaskPtr());
  CudaCheck(cudaGetLastError(), "k_compute_ru_zu_full launch");
}

void MaskGeometryAboveCuda(const RadialPartitioning& r, const Sizes& s,
                           const FlowControl& fc, bool forces) {
  if (s.mpolGeometry >= s.mpol && s.ntorGeometry >= s.ntor) {
    return;
  }
  auto& S = State();
  const int modes = s.mpol * (s.ntor + 1);
  int ns_count = 0;
  std::size_t cfg_stride = 0;
  double* rcc = nullptr;
  double* rss = nullptr;
  double* zsc = nullptr;
  double* zcs = nullptr;
  if (forces) {
    ns_count =
        (r.nsMaxF1 == fc.ns) ? (fc.ns - r.nsMinF) : (r.nsMaxF - r.nsMinF);
    cfg_stride = static_cast<std::size_t>(S.ns_local_cached) * modes;
    rcc = S.bufs.d_decomposed_frcc.data();
    rss = S.bufs.d_decomposed_frss.data();
    zsc = S.bufs.d_decomposed_fzsc.data();
    zcs = S.bufs.d_decomposed_fzcs.data();
  } else {
    if (!S.pts_x_initialized || S.pts_x_size <= 0) {
      return;
    }
    ns_count = S.pts_x_size / modes;
    cfg_stride = static_cast<std::size_t>(S.pts_x_size);
    rcc = S.bufs.d_pts_x_rcc.data();
    rss = S.bufs.d_pts_x_rss.data();
    zsc = S.bufs.d_pts_x_zsc.data();
    zcs = S.bufs.d_pts_x_zcs.data();
  }
  if (ns_count <= 0 || rcc == nullptr || zsc == nullptr) {
    return;
  }
  constexpr int kTpb = 64;
  const dim3 b((modes + kTpb - 1) / kTpb, ns_count, S.n_config_max);
  k_mask_geometry_above<<<b, kTpb, 0, S.stream>>>(
      S.n_config_max, cfg_stride, ns_count, s.mpol, s.ntor, s.mpolGeometry,
      s.ntorGeometry, s.lthreed ? 1 : 0, rcc, rss, zsc, zcs, S.ActiveMaskPtr());
  CudaCheck(cudaGetLastError(), "k_mask_geometry_above launch");
}

void DecomposeAndConstrainCuda(const RadialPartitioning& r, const Sizes& s,
                               const FlowControl& fc, int iter2,
                               bool always_fix_m1_gauge, double m1ScalingFactor,
                               int sign_of_jacobian,
                               const Eigen::VectorXd& scalxc) {
  auto& S = State();
  const int ns_dec_local =
      (r.nsMaxF1 == fc.ns) ? (fc.ns - r.nsMinF) : (r.nsMaxF - r.nsMinF);
  const int ns_force_local = r.nsMaxF - r.nsMinF;
  const int mpol = s.mpol;
  const int ntor = s.ntor;
  if (ns_dec_local <= 0) {
    return;
  }
  cudaStream_t st = S.stream;

  S.EnsureDecomposedForcesBuffers(ns_dec_local, mpol, ntor);
  StageScalxcBroadcast(S, scalxc);

  const std::uint8_t* active_mask = S.ActiveMaskPtr();
  const int nsMin_to_nsMinF1 = r.nsMinF - r.nsMinF1;
  {
    constexpr int kTpb = 16;
    const dim3 b((ntor + 1 + kTpb - 1) / kTpb, mpol,
                 ns_dec_local * S.n_config_max);
    k_decompose_into<<<b, kTpb, 0, st>>>(
        S.n_config_max, ns_dec_local, S.ns_local_cached, mpol, ntor,
        nsMin_to_nsMinF1, s.lthreed, S.bufs.d_scalxc.data(),
        S.bufs.d_frcc.data(), S.bufs.d_frss.data(), S.bufs.d_fzsc.data(),
        S.bufs.d_fzcs.data(), S.bufs.d_flsc.data(), S.bufs.d_flcs.data(),
        S.bufs.d_decomposed_frcc.data(), S.bufs.d_decomposed_frss.data(),
        S.bufs.d_decomposed_fzsc.data(), S.bufs.d_decomposed_fzcs.data(),
        S.bufs.d_decomposed_flsc.data(), S.bufs.d_decomposed_flcs.data(),
        active_mask);
    CudaCheck(cudaGetLastError(), "k_decompose_into launch");
  }

  if (s.lthreed && ns_force_local > 0) {
    const bool batched = S.n_config_max > 1;
    auto zeroes_m1_z_force = [&](int cfg) {
      const double fsqz =
          batched && cfg < static_cast<int>(fc.fsqz_per_cfg.size())
              ? fc.fsqz_per_cfg[cfg]
              : fc.fsqz;
      const int cfg_iter2 =
          batched && fc.per_cfg_control &&
                  cfg < static_cast<int>(fc.iter2_per_cfg.size())
              ? fc.iter2_per_cfg[cfg]
              : iter2;
      return always_fix_m1_gauge || fsqz < 1.0e-6 || cfg_iter2 < 2;
    };
    const std::uint8_t* zero_flags = nullptr;
    int zero_all = 0;
    if (batched) {
      S.h_m1_zero_flags.assign(static_cast<std::size_t>(S.n_config_max), 0);
      for (int cfg = 0; cfg < S.n_config_max; ++cfg) {
        S.h_m1_zero_flags[cfg] = zeroes_m1_z_force(cfg) ? 1 : 0;
      }
      S.bufs.d_m1_zero_flags.Ensure(static_cast<std::size_t>(S.n_config_max),
                                    "alloc d_m1_zero_flags");
      CudaCheck(cudaMemcpyAsync(S.bufs.d_m1_zero_flags.data(),
                                S.h_m1_zero_flags.data(), S.n_config_max,
                                cudaMemcpyHostToDevice, st),
                "h2d m1 zero flags");
      zero_flags = S.bufs.d_m1_zero_flags.data();
    } else {
      zero_all = zeroes_m1_z_force(0) ? 1 : 0;
    }
    constexpr int kTpb = 32;
    const dim3 b((ntor + 1 + kTpb - 1) / kTpb, ns_force_local, S.n_config_max);
    const double sigma = -static_cast<double>(sign_of_jacobian);
    k_m1_constraint_gated<<<b, kTpb, 0, st>>>(
        S.n_config_max, S.ns_local_cached, ns_force_local, mpol, ntor,
        m1ScalingFactor, sigma, zero_flags, zero_all,
        S.bufs.d_decomposed_frss.data(), S.bufs.d_decomposed_fzcs.data(),
        active_mask);
    CudaCheck(cudaGetLastError(), "k_m1_constraint_gated launch");
  }
}

void ApplyM1PreconditionerCuda(const RadialPartitioning& r, const Sizes& s) {
  if (!s.lthreed) {
    return;
  }
  auto& S = State();
  const int ns_force_local = r.nsMaxF - r.nsMinF;
  if (ns_force_local <= 0) {
    return;
  }
  constexpr int kTpb = 32;
  const dim3 b((s.ntor + 1 + kTpb - 1) / kTpb, ns_force_local, S.n_config_max);
  k_apply_m1_preconditioner<<<b, kTpb, 0, S.stream>>>(
      S.n_config_max, S.ns_local_cached, ns_force_local, s.mpol, s.ntor,
      S.bufs.d_pmat_ard.data(), S.bufs.d_pmat_brd.data(),
      S.bufs.d_pmat_azd.data(), S.bufs.d_pmat_bzd.data(),
      S.bufs.d_decomposed_frss.data(), S.bufs.d_decomposed_fzcs.data(),
      S.ActiveMaskPtr());
  CudaCheck(cudaGetLastError(), "k_apply_m1_preconditioner launch");
}

void PrepareStagePtsXCuda(const RadialPartitioning& r, const Sizes& s,
                          const FourierBasisFastPoloidal& fb,
                          const FlowControl& fc, const Eigen::VectorXd& scalxc,
                          double* m_dec_x_rcc, double* m_dec_x_rss,
                          double* m_dec_x_zsc, double* m_dec_x_zcs,
                          double* m_dec_x_lsc, double* m_dec_x_lcs) {
  auto& S = State();
  S.EnsureInitialized();
  const int ns_local = r.nsMaxF1 - r.nsMinF1;
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  if (ns_local <= 0 || ns_con_local <= 0) {
    return;
  }
  const int mpol = s.mpol;
  const int ntor = s.ntor;
  const int nhalf = s.nZeta / 2 + 1;
  const int n_cfg = S.n_config_run;
  if (S.ns_local_cached != ns_local || S.ns_con_local_cached != ns_con_local ||
      S.mpol_cached != mpol || S.ntor_cached != ntor ||
      S.nhalf_cached != nhalf || S.nZeta_cached != s.nZeta ||
      S.nThetaReduced_cached != s.nThetaReduced ||
      S.nThetaEff_cached != s.nThetaEff || S.n_config_max != n_cfg) {
    S.Reshape(ns_local, ns_con_local, mpol, ntor, nhalf, s.nZeta,
              s.nThetaReduced, s.nThetaEff, n_cfg);
    S.StageBasis(nhalf, mpol, s.nThetaReduced, fb.nscale.data(),
                 fb.cosmu.data(), fb.sinmu.data(), fb.cosmum.data(),
                 fb.sinmum.data());
    S.StageBasisI(mpol, s.nThetaReduced, fb.cosmui.data(), fb.sinmui.data(),
                  fb.cosmumi.data(), fb.sinmumi.data());
    S.StageToroidalBasis(s.nZeta, s.nnyq2 + 1, fb.cosnv.data(),
                         fb.sinnv.data());
    S.EnsureFourierForcesBuffers(ns_local, mpol, ntor);
  }
  S.EnsurePTSBuffers(ns_con_local, ns_local, mpol, ntor);
  StageScalxcBroadcast(S, scalxc);

  const bool will_upscale = S.batch_distinct_run && S.pts_x_prev_valid &&
                            S.pts_x_prev_ns > 0 && S.pts_x_prev_size > 0;
  S.pts_init_only = true;
  PerformTimeStepCuda(r, s, fc, /*velocity_scale=*/0.0,
                      /*conjugation_parameter=*/0.0, /*time_step=*/0.0,
                      /*fnorm1=*/0.0, /*iter_phase=*/0, m_dec_x_rcc,
                      m_dec_x_rss, m_dec_x_zsc, m_dec_x_zcs, m_dec_x_lsc,
                      m_dec_x_lcs);
  S.pts_init_only = false;

  if (will_upscale && m_dec_x_rcc != nullptr) {
    FlushDecomposedXToHostCuda(0, ns_local, mpol, ntor, s.lthreed, m_dec_x_rcc,
                               m_dec_x_rss, m_dec_x_zsc, m_dec_x_zcs,
                               m_dec_x_lsc, m_dec_x_lcs);
  }
}

void RecomposeToPhysicalCuda(const RadialPartitioning& r, const Sizes& s,
                             int sign_of_jacobian,
                             const Eigen::VectorXd& scalxc,
                             const double* dec_x_rcc, const double* dec_x_rss,
                             const double* dec_x_zsc, const double* dec_x_zcs,
                             const double* dec_x_lsc, const double* dec_x_lcs) {
  auto& S = State();
  if (!S.bufs.d_specs_block) {
    return;
  }
  const int ns_local = r.nsMaxF1 - r.nsMinF1;
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  if (ns_local <= 0) {
    return;
  }
  const int mpol = s.mpol;
  const int ntor = s.ntor;
  cudaStream_t st = S.stream;
  S.EnsurePTSBuffers(ns_con_local, ns_local, mpol, ntor);
  StageScalxcBroadcast(S, scalxc);

  if (!S.pts_x_initialized) {
    const std::size_t one_spec_elems =
        static_cast<std::size_t>(ns_local) * mpol * (ntor + 1);
    const std::size_t x_bytes_one = sizeof(double) * one_spec_elems;
    const bool dec_x_loaded =
        !S.batch_dec_x_mem.empty() && S.batch_mem_shape[0] == S.n_config_max &&
        S.batch_mem_shape[1] == ns_local && S.batch_mem_shape[2] == mpol &&
        S.batch_mem_shape[3] == ntor && S.n_config_max > 1;
    const std::array<double*, 6> dst_x = {
        S.bufs.d_pts_x_rcc.data(), S.bufs.d_pts_x_rss.data(),
        S.bufs.d_pts_x_zsc.data(), S.bufs.d_pts_x_zcs.data(),
        S.bufs.d_pts_x_lsc.data(), S.bufs.d_pts_x_lcs.data()};
    if (dec_x_loaded) {
      for (int sp = 0; sp < 6; ++sp) {
        const bool absent_2d = !s.lthreed && (sp == 1 || sp == 3 || sp == 5);
        for (int cfg = 0; cfg < S.n_config_max; ++cfg) {
          double* dst =
              dst_x[sp] + static_cast<std::size_t>(cfg) * one_spec_elems;
          if (absent_2d) {
            CudaCheck(cudaMemsetAsync(dst, 0, x_bytes_one, st),
                      "zero pts_x 2d slot");
          } else {
            const double* src =
                S.batch_dec_x_mem.data() +
                static_cast<std::size_t>(sp) * S.n_config_max * one_spec_elems +
                static_cast<std::size_t>(cfg) * one_spec_elems;
            CudaCheck(cudaMemcpyAsync(dst, src, x_bytes_one,
                                      cudaMemcpyHostToDevice, st),
                      "h2d per-cfg dec_x");
          }
        }
      }
    } else {
      const std::array<const double*, 6> src_x = {
          dec_x_rcc, dec_x_rss, dec_x_zsc, dec_x_zcs, dec_x_lsc, dec_x_lcs};
      for (int sp = 0; sp < 6; ++sp) {
        const bool absent_2d = src_x[sp] == nullptr ||
                               (!s.lthreed && (sp == 1 || sp == 3 || sp == 5));
        for (int cfg = 0; cfg < S.n_config_max; ++cfg) {
          double* dst =
              dst_x[sp] + static_cast<std::size_t>(cfg) * one_spec_elems;
          if (absent_2d) {
            CudaCheck(cudaMemsetAsync(dst, 0, x_bytes_one, st),
                      "zero pts_x 2d slot");
          } else {
            CudaCheck(cudaMemcpyAsync(dst, src_x[sp], x_bytes_one,
                                      cudaMemcpyHostToDevice, st),
                      "h2d pts_x init");
          }
        }
      }
    }
    S.pts_x_initialized = true;
    EnsurePTSBackupBuffers(S);
  }

  const std::uint8_t* active_mask = S.ActiveMaskPtr();

  {
    constexpr int kTpb = 16;
    const dim3 b((ntor + 1 + kTpb - 1) / kTpb, mpol, ns_local * S.n_config_max);
    k_decompose_into<<<b, kTpb, 0, st>>>(
        S.n_config_max, ns_local, ns_local, mpol, ntor,
        /*nsMin_to_nsMinF1=*/0, s.lthreed, S.bufs.d_scalxc.data(),
        S.bufs.d_pts_x_rcc.data(), S.bufs.d_pts_x_rss.data(),
        S.bufs.d_pts_x_zsc.data(), S.bufs.d_pts_x_zcs.data(),
        S.bufs.d_pts_x_lsc.data(), S.bufs.d_pts_x_lcs.data(), S.d_rmncc,
        S.d_rmnss, S.d_zmnsc, S.d_zmncs, S.d_lmnsc, S.d_lmncs, active_mask);
    CudaCheck(cudaGetLastError(), "k_decompose_into recompose launch");
  }

  if (s.lthreed) {
    constexpr int kTpb = 32;
    const dim3 b((ntor + 1 + kTpb - 1) / kTpb, ns_local, S.n_config_max);
    k_m1_constraint<<<b, kTpb, 0, st>>>(S.n_config_max, ns_local, ns_local,
                                        mpol, ntor, /*scalingFactor=*/1.0,
                                        -static_cast<double>(sign_of_jacobian),
                                        S.d_rmnss, S.d_zmncs, active_mask);
    CudaCheck(cudaGetLastError(), "k_m1_constraint recompose launch");
  }

  if (r.nsMinF1 == 0) {
    constexpr int kTpb = 16;
    const dim3 b((ntor + 1 + kTpb - 1) / kTpb, 1, S.n_config_max);
    k_extrapolate_towards_axis<<<b, kTpb, 0, st>>>(
        S.n_config_max, ns_local, mpol, ntor, s.lthreed, S.d_rmncc, S.d_rmnss,
        S.d_zmnsc, S.d_zmncs, S.d_lmnsc, S.d_lmncs, active_mask);
    CudaCheck(cudaGetLastError(), "k_extrapolate_towards_axis launch");
  }

  S.specs_populated_from_device = true;
}

}  // namespace vmecpp
