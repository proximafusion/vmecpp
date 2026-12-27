// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#include "vmecpp/vmec/ideal_mhd_model/fft_toroidal_cuda_common.cuh"

namespace vmecpp {

void ResidualsCuda(const RadialPartitioning& r, const Sizes& s,
                   const FlowControl& fc, bool includeEdgeRZForces,
                   double& m_fResR_out, double& m_fResZ_out,
                   double& m_fResL_out, bool is_precd, double* m_fResLcfs_out,
                   const std::vector<std::uint8_t>* edge_per_cfg) {
  auto& S = State();
  const int ns_dec_local =
      (r.nsMaxF1 == fc.ns) ? (fc.ns - r.nsMinF) : (r.nsMaxF - r.nsMinF);
  if (ns_dec_local <= 0) {
    m_fResR_out = 0.0;
    m_fResZ_out = 0.0;
    m_fResL_out = 0.0;
    if (m_fResLcfs_out != nullptr) {
      *m_fResLcfs_out = 0.0;
    }
    return;
  }
  cudaStream_t st = S.stream;
  S.EnsureScalarBuffers();

  int jMaxRZ = std::min(r.nsMaxF, fc.ns - 1);
  const int jMaxRZ_edge = (r.nsMaxF1 == fc.ns) ? fc.ns : jMaxRZ;
  const bool per_cfg_edge =
      edge_per_cfg != nullptr &&
      static_cast<int>(edge_per_cfg->size()) == S.n_config_max;
  if (includeEdgeRZForces && !per_cfg_edge) {
    jMaxRZ = jMaxRZ_edge;
  }
  const int jMaxIncludeBoundary = (r.nsMaxF1 == fc.ns) ? fc.ns : r.nsMaxF;
  const int jLocal_max_rz = std::clamp(jMaxRZ - r.nsMinF, 0, ns_dec_local);
  const int jLocal_max_rz_edge =
      std::clamp(jMaxRZ_edge - r.nsMinF, 0, ns_dec_local);
  const int jLocal_max_boundary =
      std::clamp(jMaxIncludeBoundary - r.nsMinF, 0, ns_dec_local);
  const int jLocal_lcfs =
      (!is_precd && r.nsMaxF == fc.ns) ? (fc.ns - 1 - r.nsMinF) : -1;

  const std::uint8_t* d_edge = nullptr;
  if (per_cfg_edge) {
    S.EnsurePerCfgControlBuffers();
    CudaCheck(
        cudaMemcpyAsync(S.bufs.d_edge_per_cfg.data(), edge_per_cfg->data(),
                        sizeof(std::uint8_t) * S.n_config_max,
                        cudaMemcpyHostToDevice, st),
        "h2d per-cfg edge forces");
    d_edge = S.bufs.d_edge_per_cfg.data();
  }

  if (S.residuals_k_run < 0) {
    S.residuals_k_run =
        std::max(1, CudaToroidalState::kResidualsKPartitions / S.n_config_max);
  }
  const int n_partitions = S.residuals_k_run;
  const std::uint8_t* active_mask = S.ActiveMaskPtr();

  const dim3 partials_grid(n_partitions, S.n_config_max);
  k_residuals_par_K<<<partials_grid, 256, 0, st>>>(
      S.n_config_max, S.ns_local_cached, jLocal_max_rz, jLocal_max_boundary,
      jLocal_lcfs, s.mpol, s.ntor, s.lthreed, n_partitions,
      S.bufs.d_decomposed_frcc.data(), S.bufs.d_decomposed_frss.data(),
      S.bufs.d_decomposed_fzsc.data(), S.bufs.d_decomposed_fzcs.data(),
      S.bufs.d_decomposed_flsc.data(), S.bufs.d_decomposed_flcs.data(),
      S.bufs.d_residuals_partials_K.data(), active_mask, jLocal_max_rz_edge,
      d_edge);
  CudaCheck(cudaGetLastError(), "k_residuals_par_K launch");

  k_residuals_finalize_K<<<S.n_config_max, 32, 0, st>>>(
      S.n_config_max, n_partitions, S.bufs.d_residuals_partials_K.data(),
      S.bufs.d_residuals_partial.data(), active_mask);
  CudaCheck(cudaGetLastError(), "k_residuals_finalize_K launch");

  const int n_cfg = S.n_config_max;
  std::vector<double>& cache =
      is_precd ? S.residuals_precd_cache : S.residuals_invar_cache;
  if (static_cast<int>(cache.size()) != kResidualsScalars * n_cfg) {
    cache.assign(static_cast<std::size_t>(kResidualsScalars) * n_cfg, 0.0);
  }
  CudaCheck(cudaMemcpyAsync(cache.data(), S.bufs.d_residuals_partial.data(),
                            sizeof(double) * cache.size(),
                            cudaMemcpyDeviceToHost, st),
            "d2h residuals");
  CudaCheck(cudaStreamSynchronize(st), "residuals stream sync");
  S.CommitPressureScalarsIfSynced();
  m_fResR_out = cache[0];
  m_fResZ_out = cache[1];
  m_fResL_out = cache[2];
  if (m_fResLcfs_out != nullptr) {
    *m_fResLcfs_out = cache[3];
  }
}

void PerformTimeStepCuda(const RadialPartitioning& r, const Sizes& s,
                         const FlowControl& fc, double velocity_scale,
                         double conjugation_parameter, double time_step,
                         double fnorm1, int iter_phase, const double* dec_x_rcc,
                         const double* dec_x_rss, const double* dec_x_zsc,
                         const double* dec_x_zcs, const double* dec_x_lsc,
                         const double* dec_x_lcs) {
  auto& S = State();
  const int ns_local = r.nsMaxF1 - r.nsMinF1;
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  const int mpol = s.mpol;
  const int ntor = s.ntor;
  if (ns_con_local <= 0) {
    return;
  }
  cudaStream_t st = S.stream;
  S.EnsurePTSBuffers(ns_con_local, ns_local, mpol, ntor);

  const std::size_t one_spec_elems =
      static_cast<std::size_t>(ns_local) * mpol * (ntor + 1);
  const std::size_t x_bytes_one = sizeof(double) * one_spec_elems;
  const std::size_t v_bytes_all = sizeof(double) *
                                  static_cast<std::size_t>(S.n_config_max) *
                                  ns_con_local * mpol * (ntor + 1);

  if (!S.pts_v_initialized) {
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_rcc.data(), 0, v_bytes_all, st),
              "zero pts_v_rcc");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_rss.data(), 0, v_bytes_all, st),
              "zero pts_v_rss");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_zsc.data(), 0, v_bytes_all, st),
              "zero pts_v_zsc");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_zcs.data(), 0, v_bytes_all, st),
              "zero pts_v_zcs");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_lsc.data(), 0, v_bytes_all, st),
              "zero pts_v_lsc");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_lcs.data(), 0, v_bytes_all, st),
              "zero pts_v_lcs");
    S.pts_v_initialized = true;
  }

  if (!S.pts_x_initialized) {
    bool initialized_by_upscale = false;
    if (S.batch_distinct_run && S.pts_x_prev_valid && S.pts_x_prev_ns > 0 &&
        S.pts_x_prev_size > 0 && S.bufs.d_scalxc) {
      if (!S.scalxc_prev_valid || !S.bufs.d_scalxc_prev) {
        throw std::runtime_error(
            "CUDA multigrid upscale without the previous stage's scalxc");
      }
      const int ns_old = S.pts_x_prev_ns;
      const int ns_new = ns_local;
      const int scalxc_len_per_cfg = ns_new * 2;
      const int n_cfg = S.n_config_max;
      constexpr int kTpb = 32;
      const dim3 sc_b((ntor + 1 + kTpb - 1) / kTpb, mpol, ns_old * n_cfg);
      k_scale_prev_by_scalxc<<<sc_b, kTpb, 0, st>>>(
          n_cfg, ns_old, mpol, ntor, S.scalxc_prev_len,
          S.bufs.d_pts_x_prev_rcc.data(), S.bufs.d_pts_x_prev_rss.data(),
          S.bufs.d_pts_x_prev_zsc.data(), S.bufs.d_pts_x_prev_zcs.data(),
          S.bufs.d_pts_x_prev_lsc.data(), S.bufs.d_pts_x_prev_lcs.data(),
          S.bufs.d_scalxc_prev.data());
      CudaCheck(cudaGetLastError(), "k_scale_prev_by_scalxc launch");

      const dim3 ax_b((ntor + 1 + kTpb - 1) / kTpb, (mpol + 1) / 2, n_cfg);
      k_axis_extrapolate_odd_m_prev<<<ax_b, kTpb, 0, st>>>(
          n_cfg, ns_old, mpol, ntor, S.bufs.d_pts_x_prev_rcc.data(),
          S.bufs.d_pts_x_prev_rss.data(), S.bufs.d_pts_x_prev_zsc.data(),
          S.bufs.d_pts_x_prev_zcs.data(), S.bufs.d_pts_x_prev_lsc.data(),
          S.bufs.d_pts_x_prev_lcs.data());
      CudaCheck(cudaGetLastError(), "k_axis_extrapolate_odd_m_prev launch");

      const dim3 in_b((ntor + 1 + kTpb - 1) / kTpb, mpol, ns_new * n_cfg);
      k_radial_interpolate_pts_x<<<in_b, kTpb, 0, st>>>(
          n_cfg, ns_old, ns_new, mpol, ntor, scalxc_len_per_cfg,
          S.bufs.d_pts_x_prev_rcc.data(), S.bufs.d_pts_x_prev_rss.data(),
          S.bufs.d_pts_x_prev_zsc.data(), S.bufs.d_pts_x_prev_zcs.data(),
          S.bufs.d_pts_x_prev_lsc.data(), S.bufs.d_pts_x_prev_lcs.data(),
          S.bufs.d_pts_x_rcc.data(), S.bufs.d_pts_x_rss.data(),
          S.bufs.d_pts_x_zsc.data(), S.bufs.d_pts_x_zcs.data(),
          S.bufs.d_pts_x_lsc.data(), S.bufs.d_pts_x_lcs.data(),
          S.bufs.d_scalxc.data());
      CudaCheck(cudaGetLastError(), "k_radial_interpolate_pts_x launch");

      S.pts_x_prev_valid = false;
      S.scalxc_prev_valid = false;
      initialized_by_upscale = true;
    }

    if (!initialized_by_upscale) {
      const bool dec_x_loaded =
          !S.batch_dec_x_mem.empty() &&
          S.batch_mem_shape[0] == S.n_config_max &&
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
                  static_cast<std::size_t>(sp) * S.n_config_max *
                      one_spec_elems +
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
          const bool absent_2d =
              src_x[sp] == nullptr ||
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
    }
    S.pts_x_initialized = true;
    EnsurePTSBackupBuffers(S);
  }

  if (S.pts_init_only) {
    return;
  }

  const std::uint8_t* active_mask = S.ActiveMaskPtr();
  const double* d_fac_b1_for_step = nullptr;
  const double* d_time_step_for_step = nullptr;
  const std::uint8_t* d_phase_for_step = nullptr;
  if (S.n_config_max > 1) {
    S.EnsureTimestepBuffers(time_step);
    S.StageFnorm1(fnorm1);
    if (fc.per_cfg_control &&
        static_cast<int>(fc.delt0r_per_cfg.size()) == S.n_config_max) {
      S.EnsurePerCfgControlBuffers();
      std::vector<std::uint8_t> phases(static_cast<std::size_t>(S.n_config_max),
                                       1);
      for (int c = 0; c < S.n_config_max; ++c) {
        if (S.timestep_first_call_after_reset ||
            fc.iter2_per_cfg[c] == fc.iter1_per_cfg[c]) {
          phases[c] = 0;
        }
      }
      CudaCheck(cudaMemcpyAsync(S.bufs.d_time_step_per_cfg.data(),
                                fc.delt0r_per_cfg.data(),
                                sizeof(double) * S.n_config_max,
                                cudaMemcpyHostToDevice, st),
                "h2d per-cfg time step");
      CudaCheck(cudaMemcpyAsync(S.bufs.d_phase_per_cfg.data(), phases.data(),
                                sizeof(std::uint8_t) * S.n_config_max,
                                cudaMemcpyHostToDevice, st),
                "h2d per-cfg ring reset");
      d_time_step_for_step = S.bufs.d_time_step_per_cfg.data();
      d_phase_for_step = S.bufs.d_phase_per_cfg.data();
    }
    const int phase =
        (iter_phase == 0 || S.timestep_first_call_after_reset) ? 0 : 1;
    k_update_timestep<<<S.n_config_max, 32, 0, st>>>(
        S.n_config_max, phase, time_step, S.bufs.d_fnorm1.data(), fc.deltaS,
        S.bufs.d_residuals_partial.data(), S.bufs.d_inv_tau.data(),
        S.bufs.d_prev_fsq.data(), S.bufs.d_fac_b1.data(), active_mask,
        d_time_step_for_step, d_phase_for_step);
    CudaCheck(cudaGetLastError(), "k_update_timestep launch");
    S.timestep_first_call_after_reset = false;
    d_fac_b1_for_step = S.bufs.d_fac_b1.data();
  }

  const int nsMinF_to_nsMinF1 = r.nsMinF - r.nsMinF1;
  constexpr int kTpb = 16;
  const dim3 b((ntor + 1 + kTpb - 1) / kTpb, mpol,
               ns_con_local * S.n_config_max);
  k_perform_time_step<<<b, kTpb, 0, st>>>(
      S.n_config_max, ns_local, ns_con_local, mpol, ntor, nsMinF_to_nsMinF1,
      s.lthreed, velocity_scale, conjugation_parameter, time_step,
      S.bufs.d_decomposed_frcc.data(), S.bufs.d_decomposed_frss.data(),
      S.bufs.d_decomposed_fzsc.data(), S.bufs.d_decomposed_fzcs.data(),
      S.bufs.d_decomposed_flsc.data(), S.bufs.d_decomposed_flcs.data(),
      S.bufs.d_pts_v_rcc.data(), S.bufs.d_pts_v_rss.data(),
      S.bufs.d_pts_v_zsc.data(), S.bufs.d_pts_v_zcs.data(),
      S.bufs.d_pts_v_lsc.data(), S.bufs.d_pts_v_lcs.data(),
      S.bufs.d_pts_x_rcc.data(), S.bufs.d_pts_x_rss.data(),
      S.bufs.d_pts_x_zsc.data(), S.bufs.d_pts_x_zcs.data(),
      S.bufs.d_pts_x_lsc.data(), S.bufs.d_pts_x_lcs.data(), d_fac_b1_for_step,
      active_mask, d_time_step_for_step);
  CudaCheck(cudaGetLastError(), "k_perform_time_step launch");
}

void StagePhaseDActiveCuda(const std::vector<std::uint8_t>& active_per_cfg) {
  auto& S = State();
  if (active_per_cfg.empty() || S.n_config_max <= 1 || S.stream == nullptr) {
    return;
  }
  S.EnsureActivePerCfgBuffer();
  const int n =
      std::min(static_cast<int>(active_per_cfg.size()), S.n_config_max);
  bool changed = false;
  if (static_cast<int>(S.h_active_staged.size()) != n) {
    S.h_active_staged.assign(static_cast<std::size_t>(n), 1);
    changed = true;
  }
  for (int c = 0; c < n; ++c) {
    if (S.h_active_staged[c] != active_per_cfg[c]) {
      S.h_active_staged[c] = active_per_cfg[c];
      changed = true;
    }
  }
  if (changed) {
    CudaCheck(cudaMemcpyAsync(
                  S.bufs.d_active_per_cfg.data(), S.h_active_staged.data(),
                  sizeof(std::uint8_t) * n, cudaMemcpyHostToDevice, S.stream),
              "h2d d_active_per_cfg");
  }
}

int CudaMaxRadialResolution() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    return 1024;
  }
  int max_smem = 0;
  if (cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             dev) != cudaSuccess ||
      max_smem <= 0) {
    return 1024;
  }
  const int blk_limit = max_smem / static_cast<int>(sizeof(double));
  return std::max(1024, blk_limit);
}

bool CudaVramBudgetCuda(long long n_cfg, long long ns, long long mpol,
                        long long ntor, long long nZeta, long long nThetaEff,
                        long long* m_needed_bytes, long long* m_free_bytes) {
  long long needed =
      CudaBudgetRawBytes(n_cfg, ns, mpol, ntor, nZeta, nThetaEff);
  needed += needed / 8 + (256LL << 20);
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    if (m_needed_bytes != nullptr) {
      *m_needed_bytes = needed;
    }
    if (m_free_bytes != nullptr) {
      *m_free_bytes = -1;
    }
    return true;
  }
  int current_device = 0;
  std::size_t free_sz = 0;
  std::size_t total_sz = 0;
  if (cudaGetDevice(&current_device) != cudaSuccess ||
      cudaMemGetInfo(&free_sz, &total_sz) != cudaSuccess) {
    if (m_needed_bytes != nullptr) {
      *m_needed_bytes = needed;
    }
    if (m_free_bytes != nullptr) {
      *m_free_bytes = -1;
    }
    return true;
  }
  const auto& S = State();
  const long long reclaimable =
      (S.initialized && S.active_device == current_device)
          ? S.high_water_budget_bytes
          : 0;
  if (m_needed_bytes != nullptr) {
    *m_needed_bytes = needed;
  }
  if (m_free_bytes != nullptr) {
    *m_free_bytes = static_cast<long long>(free_sz);
  }
  return needed <= static_cast<long long>(free_sz) + reclaimable;
}

bool PtsXInitializedCuda() {
  const auto& S = State();
  return S.stream != nullptr && S.pts_x_initialized;
}

bool PtsXMatchesCuda(int ns_local, int mpol, int ntor) {
  const auto& S = State();
  return S.stream != nullptr && S.pts_x_initialized &&
         S.pts_x_size == ns_local * mpol * (ntor + 1);
}

}  // namespace vmecpp
