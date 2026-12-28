// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#include "vmecpp/vmec/ideal_mhd_model/fft_toroidal_cuda_common.cuh"

namespace vmecpp {

namespace {
__global__ void k_backup_pts_x(
    int total, const double* __restrict__ x_rcc,
    const double* __restrict__ x_rss, const double* __restrict__ x_zsc,
    const double* __restrict__ x_zcs, const double* __restrict__ x_lsc,
    const double* __restrict__ x_lcs, double* __restrict__ bx_rcc,
    double* __restrict__ bx_rss, double* __restrict__ bx_zsc,
    double* __restrict__ bx_zcs, double* __restrict__ bx_lsc,
    double* __restrict__ bx_lcs) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= total) {
    return;
  }
  bx_rcc[i] = x_rcc[i];
  bx_rss[i] = x_rss[i];
  bx_zsc[i] = x_zsc[i];
  bx_zcs[i] = x_zcs[i];
  bx_lsc[i] = x_lsc[i];
  bx_lcs[i] = x_lcs[i];
}
}  // namespace

void FlushDVdsHToHostCuda(int ns_h, double* m_dVdsH_host) {
  auto& S = State();
  if (!S.bufs.d_dVdsH || S.stream == nullptr || ns_h <= 0) {
    return;
  }
  if (S.ns_h_cached > 0 && S.ns_h_cached < ns_h) {
    ns_h = S.ns_h_cached;
  }
  std::vector<double> staged(ns_h, 0.0);
  CudaCheck(
      cudaMemcpyAsync(staged.data(), S.bufs.d_dVdsH.data(),
                      sizeof(double) * ns_h, cudaMemcpyDeviceToHost, S.stream),
      "d2h dVdsH");
  CudaCheck(cudaStreamSynchronize(S.stream), "dVdsH sync");
  if (m_dVdsH_host != nullptr) {
    std::memcpy(m_dVdsH_host, staged.data(), sizeof(double) * ns_h);
  }
}

void FlushForOutputQuantitiesCuda(
    const RadialPartitioning& r, const Sizes& s, const FlowControl& fc,
    double* m_gsqrt_host, double* m_guu_host, double* m_guv_host,
    double* m_gvv_host, double* m_bsubu_host, double* m_bsubv_host,
    double* m_bsupu_host, double* m_bsupv_host, double* m_totalPressure_host,
    double* m_r12_host, double* m_ru12_host, double* m_zu12_host,
    double* m_rs_host, double* m_zs_host, double* m_r1_e_host,
    double* m_r1_o_host, double* m_z1_e_host, double* m_z1_o_host,
    double* m_ru_e_host, double* m_ru_o_host, double* m_zu_e_host,
    double* m_zu_o_host, double* m_rv_e_host, double* m_rv_o_host,
    double* m_zv_e_host, double* m_zv_o_host, double* m_ruFull_host,
    double* m_zuFull_host, double* m_blmn_e_host, double* m_presH_host,
    double* m_dVdsH_host, double* m_bvcoH_host, double* m_bucoH_host,
    double* m_jcurvF_host, double* m_jcuruF_host, double* m_presgradF_host,
    double* m_dVdsF_host, double* m_equiF_host, double* m_chipH_host,
    double* m_iotaH_host, double* m_chipF_host, double* m_iotaF_host) {
  auto& S = State();
  const int ns_h = r.nsMaxH - r.nsMinH;
  const int ns_local = r.nsMaxF1 - r.nsMinF1;
  const int ns_force_local =
      (r.nsMaxF1 == fc.ns) ? (fc.ns - r.nsMinF) : (r.nsMaxF - r.nsMinF);
  const int nsi = r.nsMaxFi - r.nsMinFi;
  const int nZnT = s.nZnT;
  if (ns_h <= 0 || S.stream == nullptr) {
    return;
  }
  cudaStream_t st = S.stream;
  const std::size_t half_bytes =
      sizeof(double) * static_cast<std::size_t>(ns_h) * nZnT;
  const std::size_t full_bytes =
      sizeof(double) * static_cast<std::size_t>(ns_local) * nZnT;
  const std::size_t force_bytes =
      sizeof(double) * static_cast<std::size_t>(ns_force_local) * nZnT;
  const std::size_t presH_bytes = sizeof(double) * ns_h;
  const std::size_t nsi_bytes = sizeof(double) * std::max(0, nsi);
  const std::size_t chipF_bytes = sizeof(double) * ns_local;

  auto d2h = [&](double* host, const double* dev, std::size_t bytes,
                 const char* name) {
    if (host != nullptr && dev != nullptr && bytes > 0) {
      CudaCheck(cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, st),
                name);
    }
  };

  d2h(m_gsqrt_host, S.bufs.d_gsqrt.data(), half_bytes, "flush gsqrt");
  d2h(m_guu_host, S.bufs.d_guu.data(), half_bytes, "flush guu");
  d2h(m_guv_host, S.bufs.d_guv.data(), half_bytes, "flush guv");
  d2h(m_gvv_host, S.bufs.d_gvv.data(), half_bytes, "flush gvv");
  d2h(m_bsubu_host, S.bufs.d_bsubu.data(), half_bytes, "flush bsubu");
  d2h(m_bsubv_host, S.bufs.d_bsubv.data(), half_bytes, "flush bsubv");
  d2h(m_bsupu_host, S.bufs.d_bsupu.data(), half_bytes, "flush bsupu");
  d2h(m_bsupv_host, S.bufs.d_bsupv.data(), half_bytes, "flush bsupv");
  d2h(m_totalPressure_host, S.bufs.d_totalPressure.data(), half_bytes,
      "flush totalPressure");
  d2h(m_r12_host, S.bufs.d_r12.data(), half_bytes, "flush r12");
  d2h(m_ru12_host, S.bufs.d_ru12.data(), half_bytes, "flush ru12");
  d2h(m_zu12_host, S.bufs.d_zu12.data(), half_bytes, "flush zu12");
  d2h(m_rs_host, S.bufs.d_rs.data(), half_bytes, "flush rs");
  d2h(m_zs_host, S.bufs.d_zs.data(), half_bytes, "flush zs");

  d2h(m_r1_e_host, S.d_r1_e, full_bytes, "flush r1_e");
  d2h(m_r1_o_host, S.d_r1_o, full_bytes, "flush r1_o");
  d2h(m_z1_e_host, S.d_z1_e, full_bytes, "flush z1_e");
  d2h(m_z1_o_host, S.d_z1_o, full_bytes, "flush z1_o");
  d2h(m_ru_e_host, S.d_ru_e, full_bytes, "flush ru_e");
  d2h(m_ru_o_host, S.d_ru_o, full_bytes, "flush ru_o");
  d2h(m_zu_e_host, S.d_zu_e, full_bytes, "flush zu_e");
  d2h(m_zu_o_host, S.d_zu_o, full_bytes, "flush zu_o");
  if (s.lthreed) {
    d2h(m_rv_e_host, S.d_rv_e, full_bytes, "flush rv_e");
    d2h(m_rv_o_host, S.d_rv_o, full_bytes, "flush rv_o");
    d2h(m_zv_e_host, S.d_zv_e, full_bytes, "flush zv_e");
    d2h(m_zv_o_host, S.d_zv_o, full_bytes, "flush zv_o");
  }
  d2h(m_ruFull_host, S.bufs.d_ruFull.data(), force_bytes, "flush ruFull");
  d2h(m_zuFull_host, S.bufs.d_zuFull.data(), force_bytes, "flush zuFull");
  d2h(m_blmn_e_host, S.bufs.d_blmn_e.data(), force_bytes, "flush blmn_e");

  d2h(m_presH_host, S.bufs.d_presH.data(), presH_bytes, "flush presH");
  d2h(m_dVdsH_host, S.bufs.d_dVdsH.data(), presH_bytes, "flush dVdsH");
  d2h(m_bvcoH_host, S.bufs.d_bvcoH.data(), presH_bytes, "flush bvcoH");
  d2h(m_bucoH_host, S.bufs.d_bucoH.data(), presH_bytes, "flush bucoH");

  d2h(m_chipH_host, S.bufs.d_chipH.data(), presH_bytes, "flush chipH");
  d2h(m_iotaH_host, S.bufs.d_iotaH.data(), presH_bytes, "flush iotaH");
  d2h(m_chipF_host, S.bufs.d_chipF.data(), chipF_bytes, "flush chipF");
  d2h(m_iotaF_host, S.bufs.d_iotaF.data(), chipF_bytes, "flush iotaF");

  if (nsi > 0) {
    d2h(m_jcurvF_host, S.bufs.d_jcurvF.data(), nsi_bytes, "flush jcurvF");
    d2h(m_jcuruF_host, S.bufs.d_jcuruF.data(), nsi_bytes, "flush jcuruF");
    d2h(m_presgradF_host, S.bufs.d_presgradF.data(), nsi_bytes,
        "flush presgradF");
    d2h(m_dVdsF_host, S.bufs.d_dVdsF.data(), nsi_bytes, "flush dVdsF");
    d2h(m_equiF_host, S.bufs.d_equiF.data(), nsi_bytes, "flush equiF");
  }

  CudaCheck(cudaStreamSynchronize(st), "flush output_quantities sync");
}

void EnsurePTSBackupBuffers(CudaToroidalState& m_state) {
  if (m_state.pts_x_backup_initialized || !m_state.bufs.d_pts_x_rcc ||
      m_state.pts_x_size <= 0) {
    return;
  }
  const std::size_t alloc_elems = m_state.bufs.d_pts_x_rcc.capacity();
  m_state.bufs.d_pts_x_backup_rcc.Ensure(alloc_elems,
                                         "alloc d_pts_x_backup_rcc");
  m_state.bufs.d_pts_x_backup_rss.Ensure(alloc_elems,
                                         "alloc d_pts_x_backup_rss");
  m_state.bufs.d_pts_x_backup_zsc.Ensure(alloc_elems,
                                         "alloc d_pts_x_backup_zsc");
  m_state.bufs.d_pts_x_backup_zcs.Ensure(alloc_elems,
                                         "alloc d_pts_x_backup_zcs");
  m_state.bufs.d_pts_x_backup_lsc.Ensure(alloc_elems,
                                         "alloc d_pts_x_backup_lsc");
  m_state.bufs.d_pts_x_backup_lcs.Ensure(alloc_elems,
                                         "alloc d_pts_x_backup_lcs");
  constexpr int kTpb = 256;
  const int total = m_state.pts_x_size;
  k_backup_pts_x<<<(total + kTpb - 1) / kTpb, kTpb, 0, m_state.stream>>>(
      total, m_state.bufs.d_pts_x_rcc.data(), m_state.bufs.d_pts_x_rss.data(),
      m_state.bufs.d_pts_x_zsc.data(), m_state.bufs.d_pts_x_zcs.data(),
      m_state.bufs.d_pts_x_lsc.data(), m_state.bufs.d_pts_x_lcs.data(),
      m_state.bufs.d_pts_x_backup_rcc.data(),
      m_state.bufs.d_pts_x_backup_rss.data(),
      m_state.bufs.d_pts_x_backup_zsc.data(),
      m_state.bufs.d_pts_x_backup_zcs.data(),
      m_state.bufs.d_pts_x_backup_lsc.data(),
      m_state.bufs.d_pts_x_backup_lcs.data());
  CudaCheck(cudaGetLastError(), "k_backup_pts_x init launch");
  m_state.pts_x_backup_initialized = true;
}

void SnapshotEvaluatedPtsXCuda() {
  auto& S = State();
  if (S.stream == nullptr || !S.bufs.d_pts_x_rcc || !S.pts_x_initialized) {
    return;
  }
  const std::size_t alloc_elems = S.bufs.d_pts_x_rcc.capacity();
  S.bufs.d_pts_x_evaluated_rcc.Ensure(alloc_elems,
                                      "alloc d_pts_x_evaluated_rcc");
  S.bufs.d_pts_x_evaluated_rss.Ensure(alloc_elems,
                                      "alloc d_pts_x_evaluated_rss");
  S.bufs.d_pts_x_evaluated_zsc.Ensure(alloc_elems,
                                      "alloc d_pts_x_evaluated_zsc");
  S.bufs.d_pts_x_evaluated_zcs.Ensure(alloc_elems,
                                      "alloc d_pts_x_evaluated_zcs");
  S.bufs.d_pts_x_evaluated_lsc.Ensure(alloc_elems,
                                      "alloc d_pts_x_evaluated_lsc");
  S.bufs.d_pts_x_evaluated_lcs.Ensure(alloc_elems,
                                      "alloc d_pts_x_evaluated_lcs");
  constexpr int kTpb = 256;
  const int total = S.pts_x_size;
  k_backup_pts_x<<<(total + kTpb - 1) / kTpb, kTpb, 0, S.stream>>>(
      total, S.bufs.d_pts_x_rcc.data(), S.bufs.d_pts_x_rss.data(),
      S.bufs.d_pts_x_zsc.data(), S.bufs.d_pts_x_zcs.data(),
      S.bufs.d_pts_x_lsc.data(), S.bufs.d_pts_x_lcs.data(),
      S.bufs.d_pts_x_evaluated_rcc.data(), S.bufs.d_pts_x_evaluated_rss.data(),
      S.bufs.d_pts_x_evaluated_zsc.data(), S.bufs.d_pts_x_evaluated_zcs.data(),
      S.bufs.d_pts_x_evaluated_lsc.data(), S.bufs.d_pts_x_evaluated_lcs.data());
  CudaCheck(cudaGetLastError(), "k_backup_pts_x evaluated launch");
  S.pts_x_evaluated_valid = true;
}

void BackupPtsXCuda(bool from_evaluated) {
  auto& S = State();
  if (S.stream == nullptr || !S.bufs.d_pts_x_rcc || !S.pts_x_initialized) {
    return;
  }
  EnsurePTSBackupBuffers(S);
  const bool evaluated = from_evaluated && S.pts_x_evaluated_valid;
  constexpr int kTpb = 256;
  const int total = S.pts_x_size;
  k_backup_pts_x<<<(total + kTpb - 1) / kTpb, kTpb, 0, S.stream>>>(
      total,
      evaluated ? S.bufs.d_pts_x_evaluated_rcc.data()
                : S.bufs.d_pts_x_rcc.data(),
      evaluated ? S.bufs.d_pts_x_evaluated_rss.data()
                : S.bufs.d_pts_x_rss.data(),
      evaluated ? S.bufs.d_pts_x_evaluated_zsc.data()
                : S.bufs.d_pts_x_zsc.data(),
      evaluated ? S.bufs.d_pts_x_evaluated_zcs.data()
                : S.bufs.d_pts_x_zcs.data(),
      evaluated ? S.bufs.d_pts_x_evaluated_lsc.data()
                : S.bufs.d_pts_x_lsc.data(),
      evaluated ? S.bufs.d_pts_x_evaluated_lcs.data()
                : S.bufs.d_pts_x_lcs.data(),
      S.bufs.d_pts_x_backup_rcc.data(), S.bufs.d_pts_x_backup_rss.data(),
      S.bufs.d_pts_x_backup_zsc.data(), S.bufs.d_pts_x_backup_zcs.data(),
      S.bufs.d_pts_x_backup_lsc.data(), S.bufs.d_pts_x_backup_lcs.data());
  CudaCheck(cudaGetLastError(), "k_backup_pts_x launch");
}

void RestorePtsXFromBackupCuda() {
  auto& S = State();
  if (S.stream == nullptr || !S.bufs.d_pts_x_rcc ||
      !S.pts_x_backup_initialized) {
    return;
  }
  constexpr int kTpb = 256;
  const int total = S.pts_x_size;
  k_backup_pts_x<<<(total + kTpb - 1) / kTpb, kTpb, 0, S.stream>>>(
      total, S.bufs.d_pts_x_backup_rcc.data(), S.bufs.d_pts_x_backup_rss.data(),
      S.bufs.d_pts_x_backup_zsc.data(), S.bufs.d_pts_x_backup_zcs.data(),
      S.bufs.d_pts_x_backup_lsc.data(), S.bufs.d_pts_x_backup_lcs.data(),
      S.bufs.d_pts_x_rcc.data(), S.bufs.d_pts_x_rss.data(),
      S.bufs.d_pts_x_zsc.data(), S.bufs.d_pts_x_zcs.data(),
      S.bufs.d_pts_x_lsc.data(), S.bufs.d_pts_x_lcs.data());
  CudaCheck(cudaGetLastError(), "k_backup_pts_x restore launch");
  if (S.bufs.d_pts_v_rcc && S.pts_v_size > 0) {
    const std::size_t v_bytes =
        sizeof(double) * static_cast<std::size_t>(S.pts_v_size);
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_rcc.data(), 0, v_bytes, S.stream),
              "zero v_rcc");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_rss.data(), 0, v_bytes, S.stream),
              "zero v_rss");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_zsc.data(), 0, v_bytes, S.stream),
              "zero v_zsc");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_zcs.data(), 0, v_bytes, S.stream),
              "zero v_zcs");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_lsc.data(), 0, v_bytes, S.stream),
              "zero v_lsc");
    CudaCheck(cudaMemsetAsync(S.bufs.d_pts_v_lcs.data(), 0, v_bytes, S.stream),
              "zero v_lcs");
  }
}

void InvalidatePtsXCuda() {
  auto& S = State();
  if (S.stream == nullptr) {
    return;
  }
  S.pts_x_initialized = false;
  S.pts_v_initialized = false;
  S.pts_x_backup_initialized = false;
  S.pts_x_evaluated_valid = false;
}

void FlushDecomposedXToHostCuda(int ns_local, int mpol, int ntor, bool lthreed,
                                double* m_dec_x_rcc, double* m_dec_x_rss,
                                double* m_dec_x_zsc, double* m_dec_x_zcs,
                                double* m_dec_x_lsc, double* m_dec_x_lcs) {
  auto& S = State();
  if (S.stream == nullptr || !S.bufs.d_pts_x_rcc || !S.pts_x_initialized) {
    return;
  }
  const std::size_t elems =
      static_cast<std::size_t>(ns_local) * mpol * (ntor + 1);
  if (elems != static_cast<std::size_t>(S.pts_x_size)) {
    return;
  }
  const std::size_t bytes = sizeof(double) * elems;
  CudaCheck(cudaMemcpyAsync(m_dec_x_rcc, S.bufs.d_pts_x_rcc.data(), bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "flush dec_x rcc");
  CudaCheck(cudaMemcpyAsync(m_dec_x_zsc, S.bufs.d_pts_x_zsc.data(), bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "flush dec_x zsc");
  CudaCheck(cudaMemcpyAsync(m_dec_x_lsc, S.bufs.d_pts_x_lsc.data(), bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "flush dec_x lsc");
  if (lthreed) {
    CudaCheck(cudaMemcpyAsync(m_dec_x_rss, S.bufs.d_pts_x_rss.data(), bytes,
                              cudaMemcpyDeviceToHost, S.stream),
              "flush dec_x rss");
    CudaCheck(cudaMemcpyAsync(m_dec_x_zcs, S.bufs.d_pts_x_zcs.data(), bytes,
                              cudaMemcpyDeviceToHost, S.stream),
              "flush dec_x zcs");
    CudaCheck(cudaMemcpyAsync(m_dec_x_lcs, S.bufs.d_pts_x_lcs.data(), bytes,
                              cudaMemcpyDeviceToHost, S.stream),
              "flush dec_x lcs");
  }
  CudaCheck(cudaStreamSynchronize(S.stream), "flush dec_x sync");
}

void FlushBackupXToHostCuda(int ns_local, int mpol, int ntor, bool lthreed,
                            double* m_rcc, double* m_rss, double* m_zsc,
                            double* m_zcs, double* m_lsc, double* m_lcs) {
  auto& S = State();
  if (S.stream == nullptr || !S.bufs.d_pts_x_backup_rcc ||
      !S.pts_x_backup_initialized) {
    return;
  }
  const std::size_t elems =
      static_cast<std::size_t>(ns_local) * mpol * (ntor + 1);
  if (elems != static_cast<std::size_t>(S.pts_x_size)) {
    return;
  }
  const std::size_t bytes = sizeof(double) * elems;
  CudaCheck(cudaMemcpyAsync(m_rcc, S.bufs.d_pts_x_backup_rcc.data(), bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "flush backup rcc");
  CudaCheck(cudaMemcpyAsync(m_zsc, S.bufs.d_pts_x_backup_zsc.data(), bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "flush backup zsc");
  CudaCheck(cudaMemcpyAsync(m_lsc, S.bufs.d_pts_x_backup_lsc.data(), bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "flush backup lsc");
  if (lthreed) {
    CudaCheck(cudaMemcpyAsync(m_rss, S.bufs.d_pts_x_backup_rss.data(), bytes,
                              cudaMemcpyDeviceToHost, S.stream),
              "flush backup rss");
    CudaCheck(cudaMemcpyAsync(m_zcs, S.bufs.d_pts_x_backup_zcs.data(), bytes,
                              cudaMemcpyDeviceToHost, S.stream),
              "flush backup zcs");
    CudaCheck(cudaMemcpyAsync(m_lcs, S.bufs.d_pts_x_backup_lcs.data(), bytes,
                              cudaMemcpyDeviceToHost, S.stream),
              "flush backup lcs");
  }
  CudaCheck(cudaStreamSynchronize(S.stream), "flush backup sync");
}

}  // namespace vmecpp
