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

__global__ void k_restore_pts_x_per_cfg(
    int n_cfg, int pts_x_size, const std::uint8_t* __restrict__ mask,
    double* __restrict__ dst_rcc, double* __restrict__ dst_rss,
    double* __restrict__ dst_zsc, double* __restrict__ dst_zcs,
    double* __restrict__ dst_lsc, double* __restrict__ dst_lcs,
    const double* __restrict__ src_rcc, const double* __restrict__ src_rss,
    const double* __restrict__ src_zsc, const double* __restrict__ src_zcs,
    const double* __restrict__ src_lsc, const double* __restrict__ src_lcs) {
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || mask[cfg] == 0) {
    return;
  }
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= pts_x_size) {
    return;
  }
  const std::size_t off =
      static_cast<std::size_t>(cfg) * pts_x_size + static_cast<std::size_t>(i);
  dst_rcc[off] = src_rcc[off];
  dst_rss[off] = src_rss[off];
  dst_zsc[off] = src_zsc[off];
  dst_zcs[off] = src_zcs[off];
  dst_lsc[off] = src_lsc[off];
  dst_lcs[off] = src_lcs[off];
}

__global__ void k_zero_pts_v_per_cfg(
    int n_cfg, int pts_v_size, const std::uint8_t* __restrict__ mask,
    double* __restrict__ v_rcc, double* __restrict__ v_rss,
    double* __restrict__ v_zsc, double* __restrict__ v_zcs,
    double* __restrict__ v_lsc, double* __restrict__ v_lcs) {
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || mask[cfg] == 0) {
    return;
  }
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= pts_v_size) {
    return;
  }
  const std::size_t off =
      static_cast<std::size_t>(cfg) * pts_v_size + static_cast<std::size_t>(i);
  v_rcc[off] = 0.0;
  v_rss[off] = 0.0;
  v_zsc[off] = 0.0;
  v_zcs[off] = 0.0;
  v_lsc[off] = 0.0;
  v_lcs[off] = 0.0;
}
}  // namespace

void FlushDVdsHToHostCuda(int cfg, int ns_h, double* m_dVdsH_host) {
  auto& S = State();
  if (!S.bufs.d_dVdsH || S.stream == nullptr || ns_h <= 0 || cfg < 0 ||
      cfg >= S.n_config_max) {
    return;
  }
  const int ns_h_stride = (S.ns_h_cached > 0) ? S.ns_h_cached : ns_h;
  const int copy_ns_h = std::min(ns_h, ns_h_stride);
  std::vector<double> staged(static_cast<std::size_t>(copy_ns_h), 0.0);
  CudaCheck(
      cudaMemcpyAsync(
          staged.data(),
          S.bufs.d_dVdsH.data() + static_cast<std::size_t>(cfg) * ns_h_stride,
          sizeof(double) * copy_ns_h, cudaMemcpyDeviceToHost, S.stream),
      "d2h dVdsH");
  CudaCheck(cudaStreamSynchronize(S.stream), "dVdsH sync");
  if (m_dVdsH_host != nullptr) {
    std::memcpy(m_dVdsH_host, staged.data(), sizeof(double) * copy_ns_h);
  }
}

void FlushConfigForOutputQuantitiesCuda(
    int cfg, const RadialPartitioning& r, const Sizes& s, const FlowControl& fc,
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
  const int ns_con_local = r.nsMaxFIncludingLcfs - r.nsMinF;
  const int ns_force_local =
      (r.nsMaxF1 == fc.ns) ? (fc.ns - r.nsMinF) : (r.nsMaxF - r.nsMinF);
  const int nsi = r.nsMaxFi - r.nsMinFi;
  const int nZnT = s.nZnT;
  if (ns_h <= 0 || S.stream == nullptr || cfg < 0 || cfg >= S.n_config_max) {
    return;
  }
  cudaStream_t st = S.stream;
  const std::size_t half_elems = static_cast<std::size_t>(ns_h) * nZnT;
  const std::size_t full_elems = static_cast<std::size_t>(ns_local) * nZnT;
  const std::size_t con_elems = static_cast<std::size_t>(ns_con_local) * nZnT;
  const std::size_t force_elems =
      static_cast<std::size_t>(ns_force_local) * nZnT;
  const std::size_t presH_elems = static_cast<std::size_t>(ns_h);
  const std::size_t nsi_elems = static_cast<std::size_t>(std::max(0, nsi));
  const std::size_t chipF_elems = static_cast<std::size_t>(ns_local);

  const std::size_t cfg_sz = static_cast<std::size_t>(cfg);
  auto d2h_strided = [&](double* host, const double* dev,
                         std::size_t stride_elems, std::size_t copy_elems,
                         const char* name) {
    if (host != nullptr && dev != nullptr && copy_elems > 0) {
      CudaCheck(cudaMemcpyAsync(host, dev + cfg_sz * stride_elems,
                                sizeof(double) * copy_elems,
                                cudaMemcpyDeviceToHost, st),
                name);
    }
  };

  d2h_strided(m_gsqrt_host, S.bufs.d_gsqrt.data(), half_elems, half_elems,
              "flush gsqrt");
  d2h_strided(m_guu_host, S.bufs.d_guu.data(), half_elems, half_elems,
              "flush guu");
  d2h_strided(m_guv_host, S.bufs.d_guv.data(), half_elems, half_elems,
              "flush guv");
  d2h_strided(m_gvv_host, S.bufs.d_gvv.data(), half_elems, half_elems,
              "flush gvv");
  d2h_strided(m_bsubu_host, S.bufs.d_bsubu.data(), half_elems, half_elems,
              "flush bsubu");
  d2h_strided(m_bsubv_host, S.bufs.d_bsubv.data(), half_elems, half_elems,
              "flush bsubv");
  d2h_strided(m_bsupu_host, S.bufs.d_bsupu.data(), half_elems, half_elems,
              "flush bsupu");
  d2h_strided(m_bsupv_host, S.bufs.d_bsupv.data(), half_elems, half_elems,
              "flush bsupv");
  d2h_strided(m_totalPressure_host, S.bufs.d_totalPressure.data(), half_elems,
              half_elems, "flush totalPressure");
  d2h_strided(m_r12_host, S.bufs.d_r12.data(), half_elems, half_elems,
              "flush r12");
  d2h_strided(m_ru12_host, S.bufs.d_ru12.data(), half_elems, half_elems,
              "flush ru12");
  d2h_strided(m_zu12_host, S.bufs.d_zu12.data(), half_elems, half_elems,
              "flush zu12");
  d2h_strided(m_rs_host, S.bufs.d_rs.data(), half_elems, half_elems,
              "flush rs");
  d2h_strided(m_zs_host, S.bufs.d_zs.data(), half_elems, half_elems,
              "flush zs");

  d2h_strided(m_r1_e_host, S.d_r1_e, full_elems, full_elems, "flush r1_e");
  d2h_strided(m_r1_o_host, S.d_r1_o, full_elems, full_elems, "flush r1_o");
  d2h_strided(m_z1_e_host, S.d_z1_e, full_elems, full_elems, "flush z1_e");
  d2h_strided(m_z1_o_host, S.d_z1_o, full_elems, full_elems, "flush z1_o");
  d2h_strided(m_ru_e_host, S.d_ru_e, full_elems, full_elems, "flush ru_e");
  d2h_strided(m_ru_o_host, S.d_ru_o, full_elems, full_elems, "flush ru_o");
  d2h_strided(m_zu_e_host, S.d_zu_e, full_elems, full_elems, "flush zu_e");
  d2h_strided(m_zu_o_host, S.d_zu_o, full_elems, full_elems, "flush zu_o");
  if (s.lthreed) {
    d2h_strided(m_rv_e_host, S.d_rv_e, full_elems, full_elems, "flush rv_e");
    d2h_strided(m_rv_o_host, S.d_rv_o, full_elems, full_elems, "flush rv_o");
    d2h_strided(m_zv_e_host, S.d_zv_e, full_elems, full_elems, "flush zv_e");
    d2h_strided(m_zv_o_host, S.d_zv_o, full_elems, full_elems, "flush zv_o");
  }
  d2h_strided(m_ruFull_host, S.bufs.d_ruFull.data(), con_elems, force_elems,
              "flush ruFull");
  d2h_strided(m_zuFull_host, S.bufs.d_zuFull.data(), con_elems, force_elems,
              "flush zuFull");
  d2h_strided(m_blmn_e_host, S.bufs.d_blmn_e.data(), con_elems, force_elems,
              "flush blmn_e");

  d2h_strided(m_presH_host, S.bufs.d_presH.data(), presH_elems, presH_elems,
              "flush presH");
  d2h_strided(m_dVdsH_host, S.bufs.d_dVdsH.data(), presH_elems, presH_elems,
              "flush dVdsH");
  d2h_strided(m_bvcoH_host, S.bufs.d_bvcoH.data(), presH_elems, presH_elems,
              "flush bvcoH");
  d2h_strided(m_bucoH_host, S.bufs.d_bucoH.data(), presH_elems, presH_elems,
              "flush bucoH");

  d2h_strided(m_chipH_host, S.bufs.d_chipH.data(), presH_elems, presH_elems,
              "flush chipH");
  d2h_strided(m_iotaH_host, S.bufs.d_iotaH.data(), presH_elems, presH_elems,
              "flush iotaH");
  d2h_strided(m_chipF_host, S.bufs.d_chipF.data(), chipF_elems, chipF_elems,
              "flush chipF");
  d2h_strided(m_iotaF_host, S.bufs.d_iotaF.data(), chipF_elems, chipF_elems,
              "flush iotaF");

  if (nsi > 0) {
    d2h_strided(m_jcurvF_host, S.bufs.d_jcurvF.data(), nsi_elems, nsi_elems,
                "flush jcurvF");
    d2h_strided(m_jcuruF_host, S.bufs.d_jcuruF.data(), nsi_elems, nsi_elems,
                "flush jcuruF");
    d2h_strided(m_presgradF_host, S.bufs.d_presgradF.data(), nsi_elems,
                nsi_elems, "flush presgradF");
    d2h_strided(m_dVdsF_host, S.bufs.d_dVdsF.data(), nsi_elems, nsi_elems,
                "flush dVdsF");
    d2h_strided(m_equiF_host, S.bufs.d_equiF.data(), nsi_elems, nsi_elems,
                "flush equiF");
  }

  if (cfg == 0 && S.n_config_max > 1 && S.pts_x_initialized) {
    const int n_out = S.n_config_max;
    const int ns_out = S.ns_local_cached;
    const int mpol_out = S.mpol_cached;
    const int ntor_out = S.ntor_cached;
    const std::size_t per_spec_doubles =
        static_cast<std::size_t>(ns_out) * mpol_out * (ntor_out + 1);
    const std::size_t block_doubles =
        static_cast<std::size_t>(n_out) * per_spec_doubles;
    const std::size_t total_doubles = 6 * block_doubles;
    S.batch_outputs_mem.assign(total_doubles, 0.0);
    const std::array<const double*, 6> d_specs = {
        S.bufs.d_pts_x_rcc.data(), S.bufs.d_pts_x_rss.data(),
        S.bufs.d_pts_x_zsc.data(), S.bufs.d_pts_x_zcs.data(),
        S.bufs.d_pts_x_lsc.data(), S.bufs.d_pts_x_lcs.data()};
    for (int sp = 0; sp < 6; ++sp) {
      if (d_specs[sp] != nullptr) {
        CudaCheck(
            cudaMemcpyAsync(S.batch_outputs_mem.data() +
                                static_cast<std::size_t>(sp) * block_doubles,
                            d_specs[sp], sizeof(double) * block_doubles,
                            cudaMemcpyDeviceToHost, st),
            "batch outputs D2H");
      }
    }
    S.batch_outputs_shape = {n_out, ns_out, mpol_out, ntor_out};
  }

  CudaCheck(cudaStreamSynchronize(st), "flush output_quantities sync");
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
  FlushConfigForOutputQuantitiesCuda(
      /*cfg=*/0, r, s, fc, m_gsqrt_host, m_guu_host, m_guv_host, m_gvv_host,
      m_bsubu_host, m_bsubv_host, m_bsupu_host, m_bsupv_host,
      m_totalPressure_host, m_r12_host, m_ru12_host, m_zu12_host, m_rs_host,
      m_zs_host, m_r1_e_host, m_r1_o_host, m_z1_e_host, m_z1_o_host,
      m_ru_e_host, m_ru_o_host, m_zu_e_host, m_zu_o_host, m_rv_e_host,
      m_rv_o_host, m_zv_e_host, m_zv_o_host, m_ruFull_host, m_zuFull_host,
      m_blmn_e_host, m_presH_host, m_dVdsH_host, m_bvcoH_host, m_bucoH_host,
      m_jcurvF_host, m_jcuruF_host, m_presgradF_host, m_dVdsF_host,
      m_equiF_host, m_chipH_host, m_iotaH_host, m_chipF_host, m_iotaF_host);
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
  const int total = static_cast<int>(
      static_cast<std::size_t>(m_state.n_config_max) * m_state.pts_x_size);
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
  const int total =
      static_cast<int>(static_cast<std::size_t>(S.n_config_max) * S.pts_x_size);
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

void SnapshotEvaluatedPtsXPerCfgCuda(const std::vector<std::uint8_t>& mask) {
  auto& S = State();
  if (S.stream == nullptr || !S.bufs.d_pts_x_rcc || !S.pts_x_initialized ||
      static_cast<int>(mask.size()) != S.n_config_max) {
    return;
  }
  if (std::find(mask.begin(), mask.end(), 1) == mask.end()) {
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
  S.EnsurePerCfgControlBuffers();
  CudaCheck(cudaMemcpyAsync(S.bufs.d_copy_mask.data(), mask.data(),
                            sizeof(std::uint8_t) * S.n_config_max,
                            cudaMemcpyHostToDevice, S.stream),
            "h2d snapshot mask");
  constexpr int kTpb = 256;
  const dim3 grid((S.pts_x_size + kTpb - 1) / kTpb, S.n_config_max, 1);
  k_restore_pts_x_per_cfg<<<grid, kTpb, 0, S.stream>>>(
      S.n_config_max, S.pts_x_size, S.bufs.d_copy_mask.data(),
      S.bufs.d_pts_x_evaluated_rcc.data(), S.bufs.d_pts_x_evaluated_rss.data(),
      S.bufs.d_pts_x_evaluated_zsc.data(), S.bufs.d_pts_x_evaluated_zcs.data(),
      S.bufs.d_pts_x_evaluated_lsc.data(), S.bufs.d_pts_x_evaluated_lcs.data(),
      S.bufs.d_pts_x_rcc.data(), S.bufs.d_pts_x_rss.data(),
      S.bufs.d_pts_x_zsc.data(), S.bufs.d_pts_x_zcs.data(),
      S.bufs.d_pts_x_lsc.data(), S.bufs.d_pts_x_lcs.data());
  CudaCheck(cudaGetLastError(), "k_restore_pts_x_per_cfg snapshot launch");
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
  const int total =
      static_cast<int>(static_cast<std::size_t>(S.n_config_max) * S.pts_x_size);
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

void BackupPtsXPerCfgCuda(const std::vector<std::uint8_t>& mask,
                          bool from_evaluated) {
  auto& S = State();
  if (S.stream == nullptr || !S.bufs.d_pts_x_rcc || !S.pts_x_initialized ||
      static_cast<int>(mask.size()) != S.n_config_max) {
    return;
  }
  if (std::find(mask.begin(), mask.end(), 1) == mask.end()) {
    return;
  }
  EnsurePTSBackupBuffers(S);
  const bool evaluated = from_evaluated && S.pts_x_evaluated_valid;
  S.EnsurePerCfgControlBuffers();
  CudaCheck(cudaMemcpyAsync(S.bufs.d_copy_mask.data(), mask.data(),
                            sizeof(std::uint8_t) * S.n_config_max,
                            cudaMemcpyHostToDevice, S.stream),
            "h2d backup mask");
  constexpr int kTpb = 256;
  const dim3 grid((S.pts_x_size + kTpb - 1) / kTpb, S.n_config_max, 1);
  k_restore_pts_x_per_cfg<<<grid, kTpb, 0, S.stream>>>(
      S.n_config_max, S.pts_x_size, S.bufs.d_copy_mask.data(),
      S.bufs.d_pts_x_backup_rcc.data(), S.bufs.d_pts_x_backup_rss.data(),
      S.bufs.d_pts_x_backup_zsc.data(), S.bufs.d_pts_x_backup_zcs.data(),
      S.bufs.d_pts_x_backup_lsc.data(), S.bufs.d_pts_x_backup_lcs.data(),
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
                : S.bufs.d_pts_x_lcs.data());
  CudaCheck(cudaGetLastError(), "k_restore_pts_x_per_cfg backup launch");
}

void RestorePtsXFromBackupCuda() {
  auto& S = State();
  if (S.stream == nullptr || !S.bufs.d_pts_x_rcc ||
      !S.pts_x_backup_initialized) {
    return;
  }
  constexpr int kTpb = 256;
  const int total =
      static_cast<int>(static_cast<std::size_t>(S.n_config_max) * S.pts_x_size);
  k_backup_pts_x<<<(total + kTpb - 1) / kTpb, kTpb, 0, S.stream>>>(
      total, S.bufs.d_pts_x_backup_rcc.data(), S.bufs.d_pts_x_backup_rss.data(),
      S.bufs.d_pts_x_backup_zsc.data(), S.bufs.d_pts_x_backup_zcs.data(),
      S.bufs.d_pts_x_backup_lsc.data(), S.bufs.d_pts_x_backup_lcs.data(),
      S.bufs.d_pts_x_rcc.data(), S.bufs.d_pts_x_rss.data(),
      S.bufs.d_pts_x_zsc.data(), S.bufs.d_pts_x_zcs.data(),
      S.bufs.d_pts_x_lsc.data(), S.bufs.d_pts_x_lcs.data());
  CudaCheck(cudaGetLastError(), "k_backup_pts_x restore launch");
  if (S.bufs.d_pts_v_rcc && S.pts_v_size > 0) {
    const std::size_t v_bytes = sizeof(double) *
                                static_cast<std::size_t>(S.n_config_max) *
                                static_cast<std::size_t>(S.pts_v_size);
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

void RestorePtsXFromBackupPerCfgCuda(const std::vector<std::uint8_t>& mask) {
  auto& S = State();
  if (S.stream == nullptr || !S.bufs.d_pts_x_rcc ||
      !S.pts_x_backup_initialized ||
      static_cast<int>(mask.size()) != S.n_config_max) {
    return;
  }
  if (std::find(mask.begin(), mask.end(), 1) == mask.end()) {
    return;
  }
  S.EnsureRestartMaskBuffer();
  CudaCheck(cudaMemcpyAsync(S.bufs.d_restart_mask.data(), mask.data(),
                            sizeof(std::uint8_t) * S.n_config_max,
                            cudaMemcpyHostToDevice, S.stream),
            "h2d restart mask");
  constexpr int kTpb = 256;
  const dim3 grid_x((S.pts_x_size + kTpb - 1) / kTpb, S.n_config_max, 1);
  k_restore_pts_x_per_cfg<<<grid_x, kTpb, 0, S.stream>>>(
      S.n_config_max, S.pts_x_size, S.bufs.d_restart_mask.data(),
      S.bufs.d_pts_x_rcc.data(), S.bufs.d_pts_x_rss.data(),
      S.bufs.d_pts_x_zsc.data(), S.bufs.d_pts_x_zcs.data(),
      S.bufs.d_pts_x_lsc.data(), S.bufs.d_pts_x_lcs.data(),
      S.bufs.d_pts_x_backup_rcc.data(), S.bufs.d_pts_x_backup_rss.data(),
      S.bufs.d_pts_x_backup_zsc.data(), S.bufs.d_pts_x_backup_zcs.data(),
      S.bufs.d_pts_x_backup_lsc.data(), S.bufs.d_pts_x_backup_lcs.data());
  CudaCheck(cudaGetLastError(), "k_restore_pts_x_per_cfg launch");
  if (S.bufs.d_pts_v_rcc && S.pts_v_size > 0) {
    const dim3 grid_v((S.pts_v_size + kTpb - 1) / kTpb, S.n_config_max, 1);
    k_zero_pts_v_per_cfg<<<grid_v, kTpb, 0, S.stream>>>(
        S.n_config_max, S.pts_v_size, S.bufs.d_restart_mask.data(),
        S.bufs.d_pts_v_rcc.data(), S.bufs.d_pts_v_rss.data(),
        S.bufs.d_pts_v_zsc.data(), S.bufs.d_pts_v_zcs.data(),
        S.bufs.d_pts_v_lsc.data(), S.bufs.d_pts_v_lcs.data());
    CudaCheck(cudaGetLastError(), "k_zero_pts_v_per_cfg launch");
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

void FlushDecomposedXToHostCuda(int cfg, int ns_local, int mpol, int ntor,
                                bool lthreed, double* m_dec_x_rcc,
                                double* m_dec_x_rss, double* m_dec_x_zsc,
                                double* m_dec_x_zcs, double* m_dec_x_lsc,
                                double* m_dec_x_lcs) {
  auto& S = State();
  if (S.stream == nullptr || !S.bufs.d_pts_x_rcc || !S.pts_x_initialized ||
      cfg < 0 || cfg >= S.n_config_max) {
    return;
  }
  const std::size_t elems =
      static_cast<std::size_t>(ns_local) * mpol * (ntor + 1);
  if (elems != static_cast<std::size_t>(S.pts_x_size)) {
    return;
  }
  const std::size_t off = static_cast<std::size_t>(cfg) * elems;
  const std::size_t bytes = sizeof(double) * elems;
  CudaCheck(cudaMemcpyAsync(m_dec_x_rcc, S.bufs.d_pts_x_rcc.data() + off, bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "flush dec_x rcc");
  CudaCheck(cudaMemcpyAsync(m_dec_x_zsc, S.bufs.d_pts_x_zsc.data() + off, bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "flush dec_x zsc");
  CudaCheck(cudaMemcpyAsync(m_dec_x_lsc, S.bufs.d_pts_x_lsc.data() + off, bytes,
                            cudaMemcpyDeviceToHost, S.stream),
            "flush dec_x lsc");
  if (lthreed) {
    CudaCheck(cudaMemcpyAsync(m_dec_x_rss, S.bufs.d_pts_x_rss.data() + off,
                              bytes, cudaMemcpyDeviceToHost, S.stream),
              "flush dec_x rss");
    CudaCheck(cudaMemcpyAsync(m_dec_x_zcs, S.bufs.d_pts_x_zcs.data() + off,
                              bytes, cudaMemcpyDeviceToHost, S.stream),
              "flush dec_x zcs");
    CudaCheck(cudaMemcpyAsync(m_dec_x_lcs, S.bufs.d_pts_x_lcs.data() + off,
                              bytes, cudaMemcpyDeviceToHost, S.stream),
              "flush dec_x lcs");
  }
  CudaCheck(cudaStreamSynchronize(S.stream), "flush dec_x sync");
}

void FlushBackupXToHostCuda(int cfg, int ns_local, int mpol, int ntor,
                            bool lthreed, double* m_rcc, double* m_rss,
                            double* m_zsc, double* m_zcs, double* m_lsc,
                            double* m_lcs) {
  auto& S = State();
  if (S.stream == nullptr || !S.bufs.d_pts_x_backup_rcc ||
      !S.pts_x_backup_initialized || cfg < 0 || cfg >= S.n_config_max) {
    return;
  }
  const std::size_t elems =
      static_cast<std::size_t>(ns_local) * mpol * (ntor + 1);
  if (elems != static_cast<std::size_t>(S.pts_x_size)) {
    return;
  }
  const std::size_t off = static_cast<std::size_t>(cfg) * elems;
  const std::size_t bytes = sizeof(double) * elems;
  CudaCheck(cudaMemcpyAsync(m_rcc, S.bufs.d_pts_x_backup_rcc.data() + off,
                            bytes, cudaMemcpyDeviceToHost, S.stream),
            "flush backup rcc");
  CudaCheck(cudaMemcpyAsync(m_zsc, S.bufs.d_pts_x_backup_zsc.data() + off,
                            bytes, cudaMemcpyDeviceToHost, S.stream),
            "flush backup zsc");
  CudaCheck(cudaMemcpyAsync(m_lsc, S.bufs.d_pts_x_backup_lsc.data() + off,
                            bytes, cudaMemcpyDeviceToHost, S.stream),
            "flush backup lsc");
  if (lthreed) {
    CudaCheck(cudaMemcpyAsync(m_rss, S.bufs.d_pts_x_backup_rss.data() + off,
                              bytes, cudaMemcpyDeviceToHost, S.stream),
              "flush backup rss");
    CudaCheck(cudaMemcpyAsync(m_zcs, S.bufs.d_pts_x_backup_zcs.data() + off,
                              bytes, cudaMemcpyDeviceToHost, S.stream),
              "flush backup zcs");
    CudaCheck(cudaMemcpyAsync(m_lcs, S.bufs.d_pts_x_backup_lcs.data() + off,
                              bytes, cudaMemcpyDeviceToHost, S.stream),
              "flush backup lcs");
  }
  CudaCheck(cudaStreamSynchronize(S.stream), "flush backup sync");
}

}  // namespace vmecpp
