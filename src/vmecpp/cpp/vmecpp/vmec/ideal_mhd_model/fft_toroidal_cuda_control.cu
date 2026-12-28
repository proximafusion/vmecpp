// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#include "vmecpp/vmec/ideal_mhd_model/fft_toroidal_cuda_common.cuh"

namespace vmecpp {

void ResidualsCuda(const RadialPartitioning& r, const Sizes& s,
                   const FlowControl& fc, bool includeEdgeRZForces,
                   double& m_fResR_out, double& m_fResZ_out,
                   double& m_fResL_out, bool is_precd, double* m_fResLcfs_out) {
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
  if (includeEdgeRZForces && r.nsMaxF1 == fc.ns) {
    jMaxRZ = fc.ns;
  }
  const int jMaxIncludeBoundary = (r.nsMaxF1 == fc.ns) ? fc.ns : r.nsMaxF;
  const int jLocal_max_rz = std::clamp(jMaxRZ - r.nsMinF, 0, ns_dec_local);
  const int jLocal_max_boundary =
      std::clamp(jMaxIncludeBoundary - r.nsMinF, 0, ns_dec_local);
  const int jLocal_lcfs =
      (!is_precd && r.nsMaxF == fc.ns) ? (fc.ns - 1 - r.nsMinF) : -1;

  constexpr int kPartitions = CudaToroidalState::kResidualsKPartitions;
  k_residuals_par_K<<<kPartitions, 256, 0, st>>>(
      jLocal_max_rz, jLocal_max_boundary, jLocal_lcfs, s.mpol, s.ntor,
      s.lthreed, kPartitions, S.bufs.d_decomposed_frcc.data(),
      S.bufs.d_decomposed_frss.data(), S.bufs.d_decomposed_fzsc.data(),
      S.bufs.d_decomposed_fzcs.data(), S.bufs.d_decomposed_flsc.data(),
      S.bufs.d_decomposed_flcs.data(), S.bufs.d_residuals_partials_K.data());
  CudaCheck(cudaGetLastError(), "k_residuals_par_K launch");

  k_residuals_finalize_K<<<1, 32, 0, st>>>(kPartitions,
                                           S.bufs.d_residuals_partials_K.data(),
                                           S.bufs.d_residuals_partial.data());
  CudaCheck(cudaGetLastError(), "k_residuals_finalize_K launch");

  std::array<double, kResidualsScalars> host_res{};
  CudaCheck(cudaMemcpyAsync(host_res.data(), S.bufs.d_residuals_partial.data(),
                            sizeof(host_res), cudaMemcpyDeviceToHost, st),
            "d2h residuals");
  CudaCheck(cudaStreamSynchronize(st), "residuals stream sync");
  m_fResR_out = host_res[0];
  m_fResZ_out = host_res[1];
  m_fResL_out = host_res[2];
  if (m_fResLcfs_out != nullptr) {
    *m_fResLcfs_out = host_res[3];
  }
}

void PerformTimeStepCuda(const RadialPartitioning& r, const Sizes& s,
                         double velocity_scale, double conjugation_parameter,
                         double time_step, const double* dec_x_rcc,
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

  const std::size_t v_bytes = sizeof(double) *
                              static_cast<std::size_t>(ns_con_local) * mpol *
                              (ntor + 1);
  const std::size_t x_bytes =
      sizeof(double) * static_cast<std::size_t>(ns_local) * mpol * (ntor + 1);

  if (!S.pts_v_initialized) {
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_rcc.data(), 0, v_bytes, st),
              "zero pts_v_rcc");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_rss.data(), 0, v_bytes, st),
              "zero pts_v_rss");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_zsc.data(), 0, v_bytes, st),
              "zero pts_v_zsc");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_zcs.data(), 0, v_bytes, st),
              "zero pts_v_zcs");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_lsc.data(), 0, v_bytes, st),
              "zero pts_v_lsc");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_lcs.data(), 0, v_bytes, st),
              "zero pts_v_lcs");
    S.pts_v_initialized = true;
  }

  if (!S.pts_x_initialized) {
    const std::array<const double*, 6> src_x = {
        dec_x_rcc, dec_x_rss, dec_x_zsc, dec_x_zcs, dec_x_lsc, dec_x_lcs};
    const std::array<double*, 6> dst_x = {
        S.bufs.d_pts_x_rcc.data(), S.bufs.d_pts_x_rss.data(),
        S.bufs.d_pts_x_zsc.data(), S.bufs.d_pts_x_zcs.data(),
        S.bufs.d_pts_x_lsc.data(), S.bufs.d_pts_x_lcs.data()};
    for (int i = 0; i < 6; ++i) {
      if (src_x[i] == nullptr) {
        CudaCheck(cudaMemsetAsync(dst_x[i], 0, x_bytes, st),
                  "zero pts_x 2d slot");
      } else {
        CudaCheck(cudaMemcpyAsync(dst_x[i], src_x[i], x_bytes,
                                  cudaMemcpyHostToDevice, st),
                  "h2d pts_x init");
      }
    }
    S.pts_x_initialized = true;
    EnsurePTSBackupBuffers(S);
  }

  const int nsMinF_to_nsMinF1 = r.nsMinF - r.nsMinF1;
  constexpr int kTpb = 16;
  const dim3 b((ntor + 1 + kTpb - 1) / kTpb, mpol, ns_con_local);
  k_perform_time_step<<<b, kTpb, 0, st>>>(
      ns_local, ns_con_local, mpol, ntor, nsMinF_to_nsMinF1, s.lthreed,
      velocity_scale, conjugation_parameter, time_step,
      S.bufs.d_decomposed_frcc.data(), S.bufs.d_decomposed_frss.data(),
      S.bufs.d_decomposed_fzsc.data(), S.bufs.d_decomposed_fzcs.data(),
      S.bufs.d_decomposed_flsc.data(), S.bufs.d_decomposed_flcs.data(),
      S.bufs.d_pts_v_rcc.data(), S.bufs.d_pts_v_rss.data(),
      S.bufs.d_pts_v_zsc.data(), S.bufs.d_pts_v_zcs.data(),
      S.bufs.d_pts_v_lsc.data(), S.bufs.d_pts_v_lcs.data(),
      S.bufs.d_pts_x_rcc.data(), S.bufs.d_pts_x_rss.data(),
      S.bufs.d_pts_x_zsc.data(), S.bufs.d_pts_x_zcs.data(),
      S.bufs.d_pts_x_lsc.data(), S.bufs.d_pts_x_lcs.data());
  CudaCheck(cudaGetLastError(), "k_perform_time_step launch");

  if (!s.lthreed) {
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_x_rss.data(), 0, x_bytes, st),
              "zero 2d x_rss");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_x_zcs.data(), 0, x_bytes, st),
              "zero 2d x_zcs");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_x_lcs.data(), 0, x_bytes, st),
              "zero 2d x_lcs");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_rss.data(), 0, v_bytes, st),
              "zero 2d v_rss");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_zcs.data(), 0, v_bytes, st),
              "zero 2d v_zcs");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_lcs.data(), 0, v_bytes, st),
              "zero 2d v_lcs");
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

bool CudaVramBudgetCuda(long long ns, long long mpol, long long ntor,
                        long long nZeta, long long nThetaEff,
                        long long* m_needed_bytes, long long* m_free_bytes) {
  long long needed = CudaBudgetRawBytes(ns, mpol, ntor, nZeta, nThetaEff);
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
