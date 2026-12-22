// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#include "vmecpp/vmec/ideal_mhd_model/fft_toroidal_cuda_common.cuh"

namespace vmecpp {

__global__ void k_fill_spectra(
    int n_config, int ns_local, int mpol, int ntor, int nhalf, int nfp,
    int nsMinF1_offset, const double* __restrict__ rmncc,
    const double* __restrict__ rmnss, const double* __restrict__ zmnsc,
    const double* __restrict__ zmncs, const double* __restrict__ lmnsc,
    const double* __restrict__ lmncs, const double* __restrict__ nscale,
    cufftDoubleComplex* __restrict__ X,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int z_idx = static_cast<int>(blockIdx.z);
  const int config = z_idx / ns_local;
  const int jF_local = z_idx - config * ns_local;
  if (config >= n_config || jF_local >= ns_local) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int m = static_cast<int>(blockIdx.y);
  const int qn = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (qn >= kBatch * nhalf) {
    return;
  }
  const int q = qn / nhalf;
  const int n = qn % nhalf;
  const std::size_t cfg_x =
      static_cast<std::size_t>(config) * ns_local * mpol * kBatch * nhalf;
  const std::size_t dst_idx =
      cfg_x + static_cast<std::size_t>(
                  ((jF_local * mpol + m) * kBatch + q) * nhalf + n);

  const int jF_global = jF_local + nsMinF1_offset;
  const int jMin = (m == 0 || m == 1) ? 0 : 1;
  if (jF_global < jMin || n > ntor) {
    X[dst_idx].x = 0.0;
    X[dst_idx].y = 0.0;
    return;
  }

  const double ns_n = nscale[n];
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_local * mpol * (ntor + 1);
  const std::size_t spec_base =
      cfg_spec +
      static_cast<std::size_t>((jF_local * mpol + m) * (ntor + 1) + n);

  double re = 0.0;
  double im = 0.0;
  switch (q) {
    case kRmkcc: {
      const double s = rmncc[spec_base];
      re = (n == 0) ? s * ns_n : s * ns_n * 0.5;
      break;
    }
    case kRmkss: {
      const double s = rmnss[spec_base];
      im = (n == 0) ? 0.0 : -s * ns_n * 0.5;
      break;
    }
    case kRmkccN: {
      const double s = rmncc[spec_base];
      im = (n == 0) ? 0.0 : s * static_cast<double>(n * nfp) * ns_n * 0.5;
      break;
    }
    case kRmkssN: {
      const double s = rmnss[spec_base];
      re = (n == 0) ? 0.0 : s * static_cast<double>(n * nfp) * ns_n * 0.5;
      break;
    }
    case kZmksc: {
      const double s = zmnsc[spec_base];
      re = (n == 0) ? s * ns_n : s * ns_n * 0.5;
      break;
    }
    case kZmkcs: {
      const double s = zmncs[spec_base];
      im = (n == 0) ? 0.0 : -s * ns_n * 0.5;
      break;
    }
    case kZmkscN: {
      const double s = zmnsc[spec_base];
      im = (n == 0) ? 0.0 : s * static_cast<double>(n * nfp) * ns_n * 0.5;
      break;
    }
    case kZmkcsN: {
      const double s = zmncs[spec_base];
      re = (n == 0) ? 0.0 : s * static_cast<double>(n * nfp) * ns_n * 0.5;
      break;
    }
    case kLmksc: {
      const double s = lmnsc[spec_base];
      re = (n == 0) ? s * ns_n : s * ns_n * 0.5;
      break;
    }
    case kLmkcs: {
      const double s = lmncs[spec_base];
      im = (n == 0) ? 0.0 : -s * ns_n * 0.5;
      break;
    }
    case kLmkscN: {
      const double s = lmnsc[spec_base];
      im = (n == 0) ? 0.0 : s * static_cast<double>(n * nfp) * ns_n * 0.5;
      break;
    }
    case kLmkcsN: {
      const double s = lmncs[spec_base];
      re = (n == 0) ? 0.0 : s * static_cast<double>(n * nfp) * ns_n * 0.5;
      break;
    }
  }
  X[dst_idx].x = re;
  X[dst_idx].y = im;
}

__global__ __launch_bounds__(128, 5) void k_scatter_main_and_con(
    int n_config, int ns_local, int ns_con_local, int mpol, int nZeta,
    int nThetaReduced, int nThetaEff, const double* __restrict__ Y,
    const double* __restrict__ cosmu, const double* __restrict__ sinmu,
    const double* __restrict__ cosmum, const double* __restrict__ sinmum,
    const double* __restrict__ xmpq, const double* __restrict__ sqrtSF,
    double* __restrict__ r1_e, double* __restrict__ r1_o,
    double* __restrict__ ru_e, double* __restrict__ ru_o,
    double* __restrict__ rv_e, double* __restrict__ rv_o,
    double* __restrict__ z1_e, double* __restrict__ z1_o,
    double* __restrict__ zu_e, double* __restrict__ zu_o,
    double* __restrict__ zv_e, double* __restrict__ zv_o,
    double* __restrict__ lu_e, double* __restrict__ lu_o,
    double* __restrict__ lv_e, double* __restrict__ lv_o,
    double* __restrict__ rCon, double* __restrict__ zCon,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int warp_id = static_cast<int>(threadIdx.y);
  const int z_global = static_cast<int>(blockIdx.z * blockDim.y) + warp_id;
  const int config = z_global / ns_local;
  const int jF_local = z_global - config * ns_local;
  if (config >= n_config || jF_local >= ns_local) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int k = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);

  const std::size_t cfg_y =
      static_cast<std::size_t>(config) * ns_local * mpol * kBatch * nZeta;
  const std::size_t cfg_full =
      static_cast<std::size_t>(config) * ns_local * nZeta * nThetaEff;
  const std::size_t cfg_con =
      static_cast<std::size_t>(config) * ns_con_local * nZeta * nThetaEff;

  extern __shared__ double s_Y_block[];
  double* s_Y = s_Y_block + static_cast<std::size_t>(warp_id) * mpol * kBatch;

  const int total_slots = mpol * kBatch;
  for (int t = lane; t < total_slots; t += 32) {
    const int m_local = t / kBatch;
    const int q_local = t - m_local * kBatch;
    const std::size_t y_base =
        static_cast<std::size_t>((jF_local * mpol + m_local) * kBatch);
    s_Y[t] =
        Y[cfg_y + (y_base + static_cast<std::size_t>(q_local)) * nZeta + k];
  }
  __syncwarp();

  const int l = static_cast<int>(blockIdx.x * blockDim.x) + lane;
  if (l >= nThetaReduced) {
    return;
  }

  double r1e_acc = 0.0;
  double r1o_acc = 0.0;
  double rue_acc = 0.0;
  double ruo_acc = 0.0;
  double rve_acc = 0.0;
  double rvo_acc = 0.0;
  double z1e_acc = 0.0;
  double z1o_acc = 0.0;
  double zue_acc = 0.0;
  double zuo_acc = 0.0;
  double zve_acc = 0.0;
  double zvo_acc = 0.0;
  double lue_acc = 0.0;
  double luo_acc = 0.0;
  double lve_acc = 0.0;
  double lvo_acc = 0.0;
  double rcon_acc = 0.0;
  double zcon_acc = 0.0;

  const double sqrtSF_jF = sqrtSF[jF_local];

  for (int m = 0; m < mpol; ++m) {
    const double rmkcc = s_Y[m * kBatch + kRmkcc];
    const double rmkss = s_Y[m * kBatch + kRmkss];
    const double rmkccN = s_Y[m * kBatch + kRmkccN];
    const double rmkssN = s_Y[m * kBatch + kRmkssN];
    const double zmksc = s_Y[m * kBatch + kZmksc];
    const double zmkcs = s_Y[m * kBatch + kZmkcs];
    const double zmkscN = s_Y[m * kBatch + kZmkscN];
    const double zmkcsN = s_Y[m * kBatch + kZmkcsN];
    const double lmksc = s_Y[m * kBatch + kLmksc];
    const double lmkcs = s_Y[m * kBatch + kLmkcs];
    const double lmkscN = s_Y[m * kBatch + kLmkscN];
    const double lmkcsN = s_Y[m * kBatch + kLmkcsN];

    const int bml = m * nThetaReduced + l;
    const double cmu = cosmu[bml];
    const double smu = sinmu[bml];
    const double cmum = cosmum[bml];
    const double smum = sinmum[bml];
    const bool m_even = ((m & 1) == 0);

    const double r1_contrib = rmkcc * cmu + rmkss * smu;
    const double ru_contrib = rmkcc * smum + rmkss * cmum;
    const double rv_contrib = rmkccN * cmu + rmkssN * smu;
    const double z1_contrib = zmksc * smu + zmkcs * cmu;
    const double zu_contrib = zmksc * cmum + zmkcs * smum;
    const double zv_contrib = zmkscN * smu + zmkcsN * cmu;
    const double lu_contrib = lmksc * cmum + lmkcs * smum;
    const double lv_contrib = -(lmkscN * smu + lmkcsN * cmu);
    if (m_even) {
      r1e_acc += r1_contrib;
      rue_acc += ru_contrib;
      rve_acc += rv_contrib;
      z1e_acc += z1_contrib;
      zue_acc += zu_contrib;
      zve_acc += zv_contrib;
      lue_acc += lu_contrib;
      lve_acc += lv_contrib;
    } else {
      r1o_acc += r1_contrib;
      ruo_acc += ru_contrib;
      rvo_acc += rv_contrib;
      z1o_acc += z1_contrib;
      zuo_acc += zu_contrib;
      zvo_acc += zv_contrib;
      luo_acc += lu_contrib;
      lvo_acc += lv_contrib;
    }
    const double con_factor = m_even ? xmpq[m] : xmpq[m] * sqrtSF_jF;
    rcon_acc += r1_contrib * con_factor;
    zcon_acc += z1_contrib * con_factor;
  }

  const std::size_t local_idx =
      static_cast<std::size_t>((jF_local * nZeta + k) * nThetaEff + l);
  const std::size_t idx = cfg_full + local_idx;
  r1_e[idx] = r1e_acc;
  r1_o[idx] = r1o_acc;
  ru_e[idx] = rue_acc;
  ru_o[idx] = ruo_acc;
  rv_e[idx] = rve_acc;
  rv_o[idx] = rvo_acc;
  z1_e[idx] = z1e_acc;
  z1_o[idx] = z1o_acc;
  zu_e[idx] = zue_acc;
  zu_o[idx] = zuo_acc;
  zv_e[idx] = zve_acc;
  zv_o[idx] = zvo_acc;
  lu_e[idx] = lue_acc;
  lu_o[idx] = luo_acc;
  lv_e[idx] = lve_acc;
  lv_o[idx] = lvo_acc;
  if (jF_local < ns_con_local) {
    rCon[cfg_con + local_idx] = rcon_acc;
    zCon[cfg_con + local_idx] = zcon_acc;
  }
}

__global__ __launch_bounds__(128, 5) void k_scatter_main_and_con_packed(
    int n_config, int ns_local, int ns_con_local, int mpol, int nZeta,
    int nThetaReduced, int nThetaEff, const double* __restrict__ Y,
    const double* __restrict__ cosmu, const double* __restrict__ sinmu,
    const double* __restrict__ cosmum, const double* __restrict__ sinmum,
    const double* __restrict__ xmpq, const double* __restrict__ sqrtSF,
    double* __restrict__ r1_e, double* __restrict__ r1_o,
    double* __restrict__ ru_e, double* __restrict__ ru_o,
    double* __restrict__ rv_e, double* __restrict__ rv_o,
    double* __restrict__ z1_e, double* __restrict__ z1_o,
    double* __restrict__ zu_e, double* __restrict__ zu_o,
    double* __restrict__ zv_e, double* __restrict__ zv_o,
    double* __restrict__ lu_e, double* __restrict__ lu_o,
    double* __restrict__ lv_e, double* __restrict__ lv_o,
    double* __restrict__ rCon, double* __restrict__ zCon,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int warp_id = static_cast<int>(threadIdx.y);
  const int z_global = static_cast<int>(blockIdx.z * blockDim.y) + warp_id;
  const int config = z_global / ns_local;
  const int jF_local = z_global - config * ns_local;
  if (config >= n_config || jF_local >= ns_local) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int lane = static_cast<int>(threadIdx.x);
  const int ks_per_warp = static_cast<int>(blockDim.x) / nThetaReduced;

  const std::size_t cfg_y =
      static_cast<std::size_t>(config) * ns_local * mpol * kBatch * nZeta;
  const std::size_t cfg_full =
      static_cast<std::size_t>(config) * ns_local * nZeta * nThetaEff;
  const std::size_t cfg_con =
      static_cast<std::size_t>(config) * ns_con_local * nZeta * nThetaEff;

  extern __shared__ double s_Y_block[];
  const int tile = mpol * kBatch;
  double* s_Y_warp =
      s_Y_block + static_cast<std::size_t>(warp_id) * ks_per_warp * tile;

  const int total_slots = ks_per_warp * tile;
  for (int t = lane; t < total_slots; t += 32) {
    const int which_kk = t / tile;
    const int within = t - which_kk * tile;
    const int m_local = within / kBatch;
    const int q_local = within - m_local * kBatch;
    const int k_load = static_cast<int>(blockIdx.y) * ks_per_warp + which_kk;
    double val = 0.0;
    if (k_load < nZeta) {
      const std::size_t y_base =
          static_cast<std::size_t>((jF_local * mpol + m_local) * kBatch);
      val = Y[cfg_y + (y_base + static_cast<std::size_t>(q_local)) * nZeta +
              k_load];
    }
    s_Y_warp[t] = val;
  }
  __syncwarp();

  const int kk = lane / nThetaReduced;
  const int l = lane - kk * nThetaReduced;
  const int k = static_cast<int>(blockIdx.y) * ks_per_warp + kk;
  if (kk >= ks_per_warp || k >= nZeta || l >= nThetaReduced) {
    return;
  }
  const double* s_Y = s_Y_warp + static_cast<std::size_t>(kk) * tile;

  double r1e_acc = 0.0;
  double r1o_acc = 0.0;
  double rue_acc = 0.0;
  double ruo_acc = 0.0;
  double rve_acc = 0.0;
  double rvo_acc = 0.0;
  double z1e_acc = 0.0;
  double z1o_acc = 0.0;
  double zue_acc = 0.0;
  double zuo_acc = 0.0;
  double zve_acc = 0.0;
  double zvo_acc = 0.0;
  double lue_acc = 0.0;
  double luo_acc = 0.0;
  double lve_acc = 0.0;
  double lvo_acc = 0.0;
  double rcon_acc = 0.0;
  double zcon_acc = 0.0;

  const double sqrtSF_jF = sqrtSF[jF_local];

  for (int m = 0; m < mpol; ++m) {
    const double rmkcc = s_Y[m * kBatch + kRmkcc];
    const double rmkss = s_Y[m * kBatch + kRmkss];
    const double rmkccN = s_Y[m * kBatch + kRmkccN];
    const double rmkssN = s_Y[m * kBatch + kRmkssN];
    const double zmksc = s_Y[m * kBatch + kZmksc];
    const double zmkcs = s_Y[m * kBatch + kZmkcs];
    const double zmkscN = s_Y[m * kBatch + kZmkscN];
    const double zmkcsN = s_Y[m * kBatch + kZmkcsN];
    const double lmksc = s_Y[m * kBatch + kLmksc];
    const double lmkcs = s_Y[m * kBatch + kLmkcs];
    const double lmkscN = s_Y[m * kBatch + kLmkscN];
    const double lmkcsN = s_Y[m * kBatch + kLmkcsN];

    const int bml = m * nThetaReduced + l;
    const double cmu = cosmu[bml];
    const double smu = sinmu[bml];
    const double cmum = cosmum[bml];
    const double smum = sinmum[bml];
    const bool m_even = ((m & 1) == 0);

    const double r1_contrib = rmkcc * cmu + rmkss * smu;
    const double ru_contrib = rmkcc * smum + rmkss * cmum;
    const double rv_contrib = rmkccN * cmu + rmkssN * smu;
    const double z1_contrib = zmksc * smu + zmkcs * cmu;
    const double zu_contrib = zmksc * cmum + zmkcs * smum;
    const double zv_contrib = zmkscN * smu + zmkcsN * cmu;
    const double lu_contrib = lmksc * cmum + lmkcs * smum;
    const double lv_contrib = -(lmkscN * smu + lmkcsN * cmu);
    if (m_even) {
      r1e_acc += r1_contrib;
      rue_acc += ru_contrib;
      rve_acc += rv_contrib;
      z1e_acc += z1_contrib;
      zue_acc += zu_contrib;
      zve_acc += zv_contrib;
      lue_acc += lu_contrib;
      lve_acc += lv_contrib;
    } else {
      r1o_acc += r1_contrib;
      ruo_acc += ru_contrib;
      rvo_acc += rv_contrib;
      z1o_acc += z1_contrib;
      zuo_acc += zu_contrib;
      zvo_acc += zv_contrib;
      luo_acc += lu_contrib;
      lvo_acc += lv_contrib;
    }
    const double con_factor = m_even ? xmpq[m] : xmpq[m] * sqrtSF_jF;
    rcon_acc += r1_contrib * con_factor;
    zcon_acc += z1_contrib * con_factor;
  }

  const std::size_t local_idx =
      static_cast<std::size_t>((jF_local * nZeta + k) * nThetaEff + l);
  const std::size_t idx = cfg_full + local_idx;
  r1_e[idx] = r1e_acc;
  r1_o[idx] = r1o_acc;
  ru_e[idx] = rue_acc;
  ru_o[idx] = ruo_acc;
  rv_e[idx] = rve_acc;
  rv_o[idx] = rvo_acc;
  z1_e[idx] = z1e_acc;
  z1_o[idx] = z1o_acc;
  zu_e[idx] = zue_acc;
  zu_o[idx] = zuo_acc;
  zv_e[idx] = zve_acc;
  zv_o[idx] = zvo_acc;
  lu_e[idx] = lue_acc;
  lu_o[idx] = luo_acc;
  lv_e[idx] = lve_acc;
  lv_o[idx] = lvo_acc;
  if (jF_local < ns_con_local) {
    rCon[cfg_con + local_idx] = rcon_acc;
    zCon[cfg_con + local_idx] = zcon_acc;
  }
}

__global__ void k_extrapolate_towards_axis(
    int n_config, int ns_local, int mpol, int ntor, bool lthreed,
    double* __restrict__ rmncc, double* __restrict__ rmnss,
    double* __restrict__ zmnsc, double* __restrict__ zmncs,
    double* __restrict__ lmnsc, double* __restrict__ lmncs,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config || ns_local < 2) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (n > ntor) {
    return;
  }

  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_local * mpol * (ntor + 1);
  const std::size_t axis0 = cfg_spec + static_cast<std::size_t>(n);
  const std::size_t axis1 = cfg_spec + static_cast<std::size_t>((ntor + 1) + n);
  const std::size_t firstSurface0 =
      cfg_spec + static_cast<std::size_t>(mpol * (ntor + 1) + n);
  const std::size_t firstSurface1 =
      cfg_spec + static_cast<std::size_t>((mpol + 1) * (ntor + 1) + n);

  rmncc[axis1] = rmncc[firstSurface1];
  zmnsc[axis1] = zmnsc[firstSurface1];
  lmnsc[axis1] = lmnsc[firstSurface1];
  if (lthreed) {
    rmnss[axis1] = rmnss[firstSurface1];
    zmncs[axis1] = zmncs[firstSurface1];
    lmncs[axis1] = lmncs[firstSurface1];
    lmncs[axis0] = lmncs[firstSurface0];
  }
}

__global__ void k_scale_prev_by_scalxc(
    int n_config, int ns_old, int mpol, int ntor, int scalxc_old_len_per_cfg,
    double* __restrict__ prev_rcc, double* __restrict__ prev_rss,
    double* __restrict__ prev_zsc, double* __restrict__ prev_zcs,
    double* __restrict__ prev_lsc, double* __restrict__ prev_lcs,
    const double* __restrict__ scalxc_old) {
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (n > ntor) {
    return;
  }
  const int m = static_cast<int>(blockIdx.y);
  const int j_cfg = static_cast<int>(blockIdx.z);
  const int cfg = j_cfg / ns_old;
  const int j = j_cfg - cfg * ns_old;
  if (cfg >= n_config || m >= mpol) {
    return;
  }
  const std::size_t per_cfg =
      static_cast<std::size_t>(ns_old) * mpol * (ntor + 1);
  const std::size_t idx =
      static_cast<std::size_t>(cfg) * per_cfg +
      (static_cast<std::size_t>(j) * mpol + m) * (ntor + 1) + n;
  const std::size_t idx_scal =
      static_cast<std::size_t>(cfg) * scalxc_old_len_per_cfg +
      static_cast<std::size_t>(j) * 2 + (m & 1);
  const double s = scalxc_old[idx_scal];
  prev_rcc[idx] = __dmul_rn(prev_rcc[idx], s);
  prev_rss[idx] = __dmul_rn(prev_rss[idx], s);
  prev_zsc[idx] = __dmul_rn(prev_zsc[idx], s);
  prev_zcs[idx] = __dmul_rn(prev_zcs[idx], s);
  prev_lsc[idx] = __dmul_rn(prev_lsc[idx], s);
  prev_lcs[idx] = __dmul_rn(prev_lcs[idx], s);
}

__global__ void k_axis_extrapolate_odd_m_prev(
    int n_config, int ns_old, int mpol, int ntor, double* __restrict__ prev_rcc,
    double* __restrict__ prev_rss, double* __restrict__ prev_zsc,
    double* __restrict__ prev_zcs, double* __restrict__ prev_lsc,
    double* __restrict__ prev_lcs) {
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (n > ntor) {
    return;
  }
  const int m = static_cast<int>(blockIdx.y) * 2 + 1;
  const int cfg = static_cast<int>(blockIdx.z);
  if (m >= mpol || cfg >= n_config || ns_old < 3) {
    return;
  }
  const std::size_t per_cfg =
      static_cast<std::size_t>(ns_old) * mpol * (ntor + 1);
  const std::size_t base = static_cast<std::size_t>(cfg) * per_cfg +
                           static_cast<std::size_t>(m) * (ntor + 1) + n;
  const std::size_t row_stride = static_cast<std::size_t>(mpol) * (ntor + 1);
  const std::size_t idx_js0 = base;
  const std::size_t idx_js1 = base + row_stride;
  const std::size_t idx_js2 = base + 2 * row_stride;

  prev_rcc[idx_js0] = 2.0 * prev_rcc[idx_js1] - prev_rcc[idx_js2];
  prev_rss[idx_js0] = 2.0 * prev_rss[idx_js1] - prev_rss[idx_js2];
  prev_zsc[idx_js0] = 2.0 * prev_zsc[idx_js1] - prev_zsc[idx_js2];
  prev_zcs[idx_js0] = 2.0 * prev_zcs[idx_js1] - prev_zcs[idx_js2];
  prev_lsc[idx_js0] = 2.0 * prev_lsc[idx_js1] - prev_lsc[idx_js2];
  prev_lcs[idx_js0] = 2.0 * prev_lcs[idx_js1] - prev_lcs[idx_js2];
}

__global__ void k_radial_interpolate_pts_x(
    int n_config, int ns_old, int ns_new, int mpol, int ntor,
    int scalxc_len_per_cfg, const double* __restrict__ old_rcc,
    const double* __restrict__ old_rss, const double* __restrict__ old_zsc,
    const double* __restrict__ old_zcs, const double* __restrict__ old_lsc,
    const double* __restrict__ old_lcs, double* __restrict__ new_rcc,
    double* __restrict__ new_rss, double* __restrict__ new_zsc,
    double* __restrict__ new_zcs, double* __restrict__ new_lsc,
    double* __restrict__ new_lcs, const double* __restrict__ scalxc) {
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (n > ntor) {
    return;
  }
  const int m = static_cast<int>(blockIdx.y);
  const int jNew_cfg = static_cast<int>(blockIdx.z);
  const int cfg = jNew_cfg / ns_new;
  const int jNew = jNew_cfg - cfg * ns_new;
  if (cfg >= n_config || jNew >= ns_new || m >= mpol) {
    return;
  }

  const std::size_t per_cfg_new =
      static_cast<std::size_t>(ns_new) * mpol * (ntor + 1);
  const std::size_t idx_new =
      static_cast<std::size_t>(cfg) * per_cfg_new +
      (static_cast<std::size_t>(jNew) * mpol + m) * (ntor + 1) + n;
  const int m_parity = m & 1;

  if (m_parity == 1 && jNew == 0) {
    new_rcc[idx_new] = 0.0;
    new_rss[idx_new] = 0.0;
    new_zsc[idx_new] = 0.0;
    new_zcs[idx_new] = 0.0;
    new_lsc[idx_new] = 0.0;
    new_lcs[idx_new] = 0.0;
    return;
  }

  const double hs_old =
      (ns_old > 1) ? 1.0 / static_cast<double>(ns_old - 1) : 1.0;
  const int js1 = (jNew * (ns_old - 1)) / (ns_new - 1);
  const int js2 = (js1 + 1 > ns_old - 1) ? (ns_old - 1) : (js1 + 1);
  const double sj =
      (ns_new > 1) ? static_cast<double>(jNew) / static_cast<double>(ns_new - 1)
                   : 0.0;
  const double s1 = static_cast<double>(js1) * hs_old;
  double xint = (sj - s1) / hs_old;
  if (xint > 1.0) {
    xint = 1.0;
  }
  if (xint < 0.0) {
    xint = 0.0;
  }

  const std::size_t per_cfg_old =
      static_cast<std::size_t>(ns_old) * mpol * (ntor + 1);
  const std::size_t idx_js1 =
      static_cast<std::size_t>(cfg) * per_cfg_old +
      (static_cast<std::size_t>(js1) * mpol + m) * (ntor + 1) + n;
  const std::size_t idx_js2 =
      static_cast<std::size_t>(cfg) * per_cfg_old +
      (static_cast<std::size_t>(js2) * mpol + m) * (ntor + 1) + n;
  const std::size_t idx_scal =
      static_cast<std::size_t>(cfg) * scalxc_len_per_cfg +
      static_cast<std::size_t>(jNew) * 2 + m_parity;
  const double scal_new = scalxc[idx_scal];
  const double w0 = 1.0 - xint;
  const double w1 = xint;

  new_rcc[idx_new] = __ddiv_rn(__dadd_rn(__dmul_rn(w0, old_rcc[idx_js1]),
                                         __dmul_rn(w1, old_rcc[idx_js2])),
                               scal_new);
  new_rss[idx_new] = __ddiv_rn(__dadd_rn(__dmul_rn(w0, old_rss[idx_js1]),
                                         __dmul_rn(w1, old_rss[idx_js2])),
                               scal_new);
  new_zsc[idx_new] = __ddiv_rn(__dadd_rn(__dmul_rn(w0, old_zsc[idx_js1]),
                                         __dmul_rn(w1, old_zsc[idx_js2])),
                               scal_new);
  new_zcs[idx_new] = __ddiv_rn(__dadd_rn(__dmul_rn(w0, old_zcs[idx_js1]),
                                         __dmul_rn(w1, old_zcs[idx_js2])),
                               scal_new);
  new_lsc[idx_new] = __ddiv_rn(__dadd_rn(__dmul_rn(w0, old_lsc[idx_js1]),
                                         __dmul_rn(w1, old_lsc[idx_js2])),
                               scal_new);
  new_lcs[idx_new] = __ddiv_rn(__dadd_rn(__dmul_rn(w0, old_lcs[idx_js1]),
                                         __dmul_rn(w1, old_lcs[idx_js2])),
                               scal_new);
}

__global__ void k_update_timestep(
    int n_config, int iter_phase, double time_step,
    const double* __restrict__ d_fnorm1, double fsql_scale,
    const double* __restrict__ d_residuals_partial,
    double* __restrict__ d_inv_tau, double* __restrict__ d_prev_fsq,
    double* __restrict__ d_fac_b1,
    const std::uint8_t* __restrict__ d_active_per_cfg,
    const double* __restrict__ d_time_step_per_cfg,
    const std::uint8_t* __restrict__ d_phase_per_cfg) {
  const int cfg = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (cfg >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[cfg] == 0) {
    return;
  }
  const double dt =
      (d_time_step_per_cfg != nullptr) ? d_time_step_per_cfg[cfg] : time_step;
  const int phase = (d_phase_per_cfg != nullptr)
                        ? static_cast<int>(d_phase_per_cfg[cfg])
                        : iter_phase;
  constexpr int kND = 10;
  double fsq1 = 0.0;
  if (tid == 0) {
    const double* res =
        d_residuals_partial + static_cast<std::size_t>(cfg) * kResidualsScalars;
    const double fnorm1 = d_fnorm1[cfg];
    fsq1 = res[0] * fnorm1 + res[1] * fnorm1 + res[2] * fsql_scale;
  }
  fsq1 = __shfl_sync(0xffffffff, fsq1, 0);

  double* inv_tau_cfg = d_inv_tau + static_cast<std::size_t>(cfg) * kND;
  double entry = (tid < kND) ? inv_tau_cfg[tid] : 0.0;
  if (phase == 0) {
    if (tid < kND) {
      entry = 0.15 / dt;
    }
  } else {
    const double next_entry = __shfl_down_sync(0xffffffff, entry, 1);
    if (tid < kND - 1) {
      entry = next_entry;
    }
    double new_entry = 0.0;
    if (tid == 0) {
      const double prev_fsq_val = d_prev_fsq[cfg];
      double invtau_num = 0.0;
      if (fsq1 != 0.0 && prev_fsq_val != 0.0) {
        const double ratio = fsq1 / prev_fsq_val;
        if (ratio > 0.0) {
          const double logr = fabs(log(ratio));
          invtau_num = (logr < 0.15) ? logr : 0.15;
        }
      }
      new_entry = invtau_num / dt;
    }
    new_entry = __shfl_sync(0xffffffff, new_entry, 0);
    if (tid == kND - 1) {
      entry = new_entry;
    }
  }
  if (tid < kND) {
    inv_tau_cfg[tid] = entry;
  }
  __syncwarp();
  if (tid == 0) {
    double sum = 0.0;
    for (int i = 0; i < kND; ++i) {
      sum += inv_tau_cfg[i];
    }
    const double otav = sum / kND;
    const double dtau = dt * otav / 2.0;
    const double b1 = 1.0 - dtau;
    const double fac = 1.0 / (1.0 + dtau);
    d_fac_b1[static_cast<std::size_t>(cfg) * 2 + 0] = fac;
    d_fac_b1[static_cast<std::size_t>(cfg) * 2 + 1] = b1;
    d_prev_fsq[cfg] = fsq1;
  }
}

__global__ void k_perform_time_step(
    int n_config, int ns_local, int ns_con_local, int mpol, int ntor,
    int nsMinF_to_nsMinF1, bool lthreed, double velocity_scale,
    double conjugation_parameter, double time_step,
    const double* __restrict__ f_rcc, const double* __restrict__ f_rss,
    const double* __restrict__ f_zsc, const double* __restrict__ f_zcs,
    const double* __restrict__ f_lsc, const double* __restrict__ f_lcs,
    double* __restrict__ v_rcc, double* __restrict__ v_rss,
    double* __restrict__ v_zsc, double* __restrict__ v_zcs,
    double* __restrict__ v_lsc, double* __restrict__ v_lcs,
    double* __restrict__ x_rcc, double* __restrict__ x_rss,
    double* __restrict__ x_zsc, double* __restrict__ x_zcs,
    double* __restrict__ x_lsc, double* __restrict__ x_lcs,
    const double* __restrict__ d_fac_b1,
    const std::uint8_t* __restrict__ d_active_per_cfg,
    const double* __restrict__ d_time_step_per_cfg) {
  const int z_idx = static_cast<int>(blockIdx.z);
  const int config = z_idx / ns_con_local;
  const int jF_v_local = z_idx - config * ns_con_local;
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int m = static_cast<int>(blockIdx.y);
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_v_local >= ns_con_local || m >= mpol || n > ntor) {
    return;
  }

  const int jF_full_local = jF_v_local + nsMinF_to_nsMinF1;
  if (jF_full_local < 0 || jF_full_local >= ns_local) {
    return;
  }

  double fac_use = velocity_scale;
  double b1_use = conjugation_parameter;
  if (d_fac_b1 != nullptr) {
    fac_use = d_fac_b1[static_cast<std::size_t>(config) * 2 + 0];
    b1_use = d_fac_b1[static_cast<std::size_t>(config) * 2 + 1];
  }
  const double dt = (d_time_step_per_cfg != nullptr)
                        ? d_time_step_per_cfg[config]
                        : time_step;

  const std::size_t cfg_v =
      static_cast<std::size_t>(config) * ns_con_local * mpol * (ntor + 1);
  const std::size_t cfg_x =
      static_cast<std::size_t>(config) * ns_local * mpol * (ntor + 1);
  const std::size_t idx_v =
      cfg_v +
      static_cast<std::size_t>((jF_v_local * mpol + m) * (ntor + 1) + n);
  const std::size_t idx_x =
      cfg_x +
      static_cast<std::size_t>((jF_full_local * mpol + m) * (ntor + 1) + n);

  {
    const double v_new = fac_use * (b1_use * v_rcc[idx_v] + dt * f_rcc[idx_v]);
    v_rcc[idx_v] = v_new;
    x_rcc[idx_x] += dt * v_new;
  }
  {
    const double v_new = fac_use * (b1_use * v_zsc[idx_v] + dt * f_zsc[idx_v]);
    v_zsc[idx_v] = v_new;
    x_zsc[idx_x] += dt * v_new;
  }
  {
    const double v_new = fac_use * (b1_use * v_lsc[idx_v] + dt * f_lsc[idx_v]);
    v_lsc[idx_v] = v_new;
    x_lsc[idx_x] += dt * v_new;
  }
  if (lthreed) {
    {
      const double v_new =
          fac_use * (b1_use * v_rss[idx_v] + dt * f_rss[idx_v]);
      v_rss[idx_v] = v_new;
      x_rss[idx_x] += dt * v_new;
    }
    {
      const double v_new =
          fac_use * (b1_use * v_zcs[idx_v] + dt * f_zcs[idx_v]);
      v_zcs[idx_v] = v_new;
      x_zcs[idx_x] += dt * v_new;
    }
    {
      const double v_new =
          fac_use * (b1_use * v_lcs[idx_v] + dt * f_lcs[idx_v]);
      v_lcs[idx_v] = v_new;
      x_lcs[idx_x] += dt * v_new;
    }
  }
}

__global__ void k_extract_geom_scalars(const double* __restrict__ d_r1_e,
                                       const double* __restrict__ d_r1_o,
                                       const double* __restrict__ d_z1_e,
                                       int outer_idx, int inner_idx,
                                       double* __restrict__ d_out) {
  d_out[0] = d_r1_e[outer_idx];
  d_out[1] = d_r1_o[outer_idx];
  d_out[2] = d_r1_e[inner_idx];
  d_out[3] = d_r1_o[inner_idx];
  d_out[4] = d_r1_e[0];
  d_out[5] = d_z1_e[0];
}

__global__ void k_jacobian_and_metric(
    int n_config, int ns_local, int ns_h, int jF_in_offset, int nZnT,
    bool lthreed, const double* __restrict__ r1_e,
    const double* __restrict__ r1_o, const double* __restrict__ ru_e,
    const double* __restrict__ ru_o, const double* __restrict__ z1_e,
    const double* __restrict__ z1_o, const double* __restrict__ zu_e,
    const double* __restrict__ zu_o, const double* __restrict__ rv_e,
    const double* __restrict__ rv_o, const double* __restrict__ zv_e,
    const double* __restrict__ zv_o, const double* __restrict__ sqrtSF,
    const double* __restrict__ sqrtSH, double deltaS, double dSHalfDsInterp,
    double* __restrict__ r12, double* __restrict__ ru12,
    double* __restrict__ zu12, double* __restrict__ rs, double* __restrict__ zs,
    double* __restrict__ tau, double* __restrict__ gsqrt,
    double* __restrict__ guu, double* __restrict__ guv,
    double* __restrict__ gvv,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH_local = static_cast<int>(blockIdx.y);
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jH_local >= ns_h || kl >= nZnT) {
    return;
  }

  const int jF_in = jH_local + jF_in_offset;
  const int jF_out = jF_in + 1;
  if (jF_out >= ns_local) {
    return;
  }

  const std::size_t cfg_full =
      static_cast<std::size_t>(config) * ns_local * nZnT;
  const std::size_t cfg_half = static_cast<std::size_t>(config) * ns_h * nZnT;

  const std::size_t i_in = cfg_full + static_cast<std::size_t>(jF_in) * nZnT +
                           static_cast<std::size_t>(kl);
  const std::size_t i_out = cfg_full + static_cast<std::size_t>(jF_out) * nZnT +
                            static_cast<std::size_t>(kl);
  const std::size_t iHalf = cfg_half +
                            static_cast<std::size_t>(jH_local) * nZnT +
                            static_cast<std::size_t>(kl);

  const double r1e_i = r1_e[i_in];
  const double r1o_i = r1_o[i_in];
  const double z1e_i = z1_e[i_in];
  const double z1o_i = z1_o[i_in];
  const double rue_i = ru_e[i_in];
  const double ruo_i = ru_o[i_in];
  const double zue_i = zu_e[i_in];
  const double zuo_i = zu_o[i_in];
  const double r1e_o = r1_e[i_out];
  const double r1o_o = r1_o[i_out];
  const double z1e_o = z1_e[i_out];
  const double z1o_o = z1_o[i_out];
  const double rue_o = ru_e[i_out];
  const double ruo_o = ru_o[i_out];
  const double zue_o = zu_e[i_out];
  const double zuo_o = zu_o[i_out];

  const double sH = sqrtSH[jH_local];

  const double r12_v = 0.5 * ((r1e_i + r1e_o) + sH * (r1o_i + r1o_o));
  const double ru12_v = 0.5 * ((rue_i + rue_o) + sH * (ruo_i + ruo_o));
  const double zu12_v = 0.5 * ((zue_i + zue_o) + sH * (zuo_i + zuo_o));
  const double rs_v = ((r1e_o - r1e_i) + sH * (r1o_o - r1o_i)) / deltaS;
  const double zs_v = ((z1e_o - z1e_i) + sH * (z1o_o - z1o_i)) / deltaS;

  const double tau1 = ru12_v * zs_v - rs_v * zu12_v;
  const double tau2 =
      ruo_o * z1o_o + ruo_i * z1o_i - zuo_o * r1o_o - zuo_i * r1o_i +
      (rue_o * z1o_o + rue_i * z1o_i - zue_o * r1o_o - zue_i * r1o_i) / sH;
  const double tau_v = tau1 + dSHalfDsInterp * tau2;

  r12[iHalf] = r12_v;
  ru12[iHalf] = ru12_v;
  zu12[iHalf] = zu12_v;
  rs[iHalf] = rs_v;
  zs[iHalf] = zs_v;
  tau[iHalf] = tau_v;

  const double sqrtSF_i = sqrtSF[jF_in];
  const double sqrtSF_o = sqrtSF[jF_out];
  const double sF_i = sqrtSF_i * sqrtSF_i;
  const double sF_o = sqrtSF_o * sqrtSF_o;

  const double gsqrt_v = tau_v * r12_v;
  const double guu_v =
      0.5 * ((rue_i * rue_i + zue_i * zue_i) + (rue_o * rue_o + zue_o * zue_o) +
             sF_i * (ruo_i * ruo_i + zuo_i * zuo_i) +
             sF_o * (ruo_o * ruo_o + zuo_o * zuo_o)) +
      sH * ((rue_i * ruo_i + zue_i * zuo_i) + (rue_o * ruo_o + zue_o * zuo_o));

  double gvv_v = 0.5 * (r1e_i * r1e_i + r1e_o * r1e_o + sF_i * r1o_i * r1o_i +
                        sF_o * r1o_o * r1o_o) +
                 sH * (r1e_i * r1o_i + r1e_o * r1o_o);
  double guv_v = 0.0;
  if (lthreed) {
    const double rve_i = rv_e[i_in];
    const double rvo_i = rv_o[i_in];
    const double zve_i = zv_e[i_in];
    const double zvo_i = zv_o[i_in];
    const double rve_o = rv_e[i_out];
    const double rvo_o = rv_o[i_out];
    const double zve_o = zv_e[i_out];
    const double zvo_o = zv_o[i_out];

    guv_v = 0.5 *
            ((rue_i * rve_i + zue_i * zve_i) + (rue_o * rve_o + zue_o * zve_o) +
             sF_i * (ruo_i * rvo_i + zuo_i * zvo_i) +
             sF_o * (ruo_o * rvo_o + zuo_o * zvo_o) +
             sH * ((rue_i * rvo_i + zue_i * zvo_i) +
                   (rue_o * rvo_o + zue_o * zvo_o) +
                   (rve_i * ruo_i + zve_i * zuo_i) +
                   (rve_o * ruo_o + zve_o * zuo_o)));

    gvv_v += 0.5 * ((rve_i * rve_i + zve_i * zve_i) +
                    (rve_o * rve_o + zve_o * zve_o) +
                    sF_i * (rvo_i * rvo_i + zvo_i * zvo_i) +
                    sF_o * (rvo_o * rvo_o + zvo_o * zvo_o)) +
             sH * ((rve_i * rvo_i + zve_i * zvo_i) +
                   (rve_o * rvo_o + zve_o * zvo_o));
  }

  gsqrt[iHalf] = gsqrt_v;
  guu[iHalf] = guu_v;
  gvv[iHalf] = gvv_v;
  guv[iHalf] = guv_v;
}

__global__ void k_update_dvdsh(
    int n_config, int ns_h, int nZnT, int nThetaEff, double signOfJacobian,
    const double* __restrict__ gsqrt, const double* __restrict__ wInt,
    double* __restrict__ dVdsH,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH_local = static_cast<int>(blockIdx.x);
  if (jH_local >= ns_h) {
    return;
  }
  const int lane = static_cast<int>(threadIdx.x);
  const std::size_t base =
      (static_cast<std::size_t>(config) * ns_h + jH_local) *
      static_cast<std::size_t>(nZnT);
  double acc = 0.0;
  for (int kl = lane; kl < nZnT; kl += 32) {
    acc += gsqrt[base + static_cast<std::size_t>(kl)] * wInt[kl % nThetaEff];
  }
  for (int delta = 16; delta > 0; delta >>= 1) {
    acc += __shfl_xor_sync(0xffffffff, acc, delta);
  }
  if (lane == 0) {
    dVdsH[static_cast<std::size_t>(config) * ns_h + jH_local] =
        signOfJacobian * acc;
  }
}

__global__ void k_buco_bvco(int n_config, int ns_h, int nZnT, int nThetaEff,
                            const double* __restrict__ bsubu,
                            const double* __restrict__ bsubv,
                            const double* __restrict__ wInt,
                            double* __restrict__ bucoH,
                            double* __restrict__ bvcoH,
                            const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH_local = static_cast<int>(blockIdx.x);
  if (jH_local >= ns_h || threadIdx.x != 0) {
    return;
  }
  const std::size_t base =
      (static_cast<std::size_t>(config) * ns_h + jH_local) *
      static_cast<std::size_t>(nZnT);
  double accu = 0.0;
  double accv = 0.0;
  for (int kl = 0; kl < nZnT; ++kl) {
    const double w = wInt[kl % nThetaEff];
    accu += bsubu[base + static_cast<std::size_t>(kl)] * w;
    accv += bsubv[base + static_cast<std::size_t>(kl)] * w;
  }
  const std::size_t out = static_cast<std::size_t>(config) * ns_h + jH_local;
  bucoH[out] = accu;
  bvcoH[out] = accv;
}

__global__ void k_radial_interior(
    int n_config, int ns_h, int ns_local, int nsi, int nsMinFi_to_nsMinH_offset,
    int nsMinFi_to_nsMinF1_offset, double signByDeltaS, double invDeltaS,
    const double* __restrict__ bucoH, const double* __restrict__ bvcoH,
    const double* __restrict__ presH, const double* __restrict__ dVdsH,
    const double* __restrict__ chipF, const double* __restrict__ phipF,
    double* __restrict__ jcurvF, double* __restrict__ jcuruF,
    double* __restrict__ presgradF, double* __restrict__ dVdsF,
    double* __restrict__ equiF,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jFi_local = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jFi_local >= nsi) {
    return;
  }
  const int jH_idx = jFi_local + nsMinFi_to_nsMinH_offset;
  const int jF_idx = jFi_local + nsMinFi_to_nsMinF1_offset;
  if (jH_idx < 1 || jH_idx >= ns_h || jF_idx < 0 || jF_idx >= ns_local) {
    return;
  }
  const std::size_t cfg_h = static_cast<std::size_t>(config) * ns_h;
  const std::size_t cfg_f = static_cast<std::size_t>(config) * ns_local;
  const std::size_t cfg_i = static_cast<std::size_t>(config) * nsi;
  const double jcv =
      signByDeltaS * (bucoH[cfg_h + jH_idx] - bucoH[cfg_h + jH_idx - 1]);
  const double jcu =
      -signByDeltaS * (bvcoH[cfg_h + jH_idx] - bvcoH[cfg_h + jH_idx - 1]);
  const double pg =
      (presH[cfg_h + jH_idx] - presH[cfg_h + jH_idx - 1]) * invDeltaS;
  const double dV = 0.5 * (dVdsH[cfg_h + jH_idx] + dVdsH[cfg_h + jH_idx - 1]);
  jcurvF[cfg_i + jFi_local] = jcv;
  jcuruF[cfg_i + jFi_local] = jcu;
  presgradF[cfg_i + jFi_local] = pg;
  dVdsF[cfg_i + jFi_local] = dV;
  equiF[cfg_i + jFi_local] =
      (chipF[cfg_f + jF_idx] * jcv - phipF[cfg_f + jF_idx] * jcu) / dV + pg;
}

__global__ void k_pm_half_reductions(
    int n_config, int ns_local, int ns_h, int nZnT, int nThetaEff,
    double pFactor, double deltaS, int nsMinH, int nsMinF1,
    const double* __restrict__ r12, const double* __restrict__ totalPressure,
    const double* __restrict__ tau, const double* __restrict__ wInt,
    const double* __restrict__ xu12, const double* __restrict__ xu_e,
    const double* __restrict__ xu_o, const double* __restrict__ x1_o,
    const double* __restrict__ xs, const double* __restrict__ sqrtSH,
    const double* __restrict__ bsupv, const double* __restrict__ gsqrt,
    double* __restrict__ ax_scratch, double* __restrict__ bx_scratch,
    double* __restrict__ cx_scratch,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH = static_cast<int>(blockIdx.x);
  if (jH >= ns_h) {
    return;
  }
  const double sH = sqrtSH[jH];
  const int jH_global = jH + nsMinH;
  const int jF_in_local = jH_global - nsMinF1;
  const int jF_out_local = jF_in_local + 1;
  if (jF_out_local >= ns_local) {
    return;
  }
  const std::size_t cfg_half = static_cast<std::size_t>(config) * ns_h * nZnT;
  const std::size_t cfg_full =
      static_cast<std::size_t>(config) * ns_local * nZnT;

  __shared__ double s_ax0[32];
  __shared__ double s_ax1[32];
  __shared__ double s_ax2[32];
  __shared__ double s_ax3[32];
  __shared__ double s_bx0[32];
  __shared__ double s_bx1[32];
  __shared__ double s_bx2[32];
  __shared__ double s_cx[32];

  double ax0 = 0.0;
  double ax1 = 0.0;
  double ax2 = 0.0;
  double ax3 = 0.0;
  double bx0 = 0.0;
  double bx1 = 0.0;
  double bx2 = 0.0;
  double cxv = 0.0;
  const double invSH = 1.0 / sH;
  for (int kl = static_cast<int>(threadIdx.x); kl < nZnT;
       kl += static_cast<int>(blockDim.x)) {
    const std::size_t iHalf = cfg_half + static_cast<std::size_t>(jH) * nZnT +
                              static_cast<std::size_t>(kl);
    const std::size_t iFull_0 = cfg_full +
                                static_cast<std::size_t>(jF_in_local) * nZnT +
                                static_cast<std::size_t>(kl);
    const std::size_t iFull_1 = cfg_full +
                                static_cast<std::size_t>(jF_out_local) * nZnT +
                                static_cast<std::size_t>(kl);
    const double w = wInt[kl % nThetaEff];
    const double pTau =
        pFactor * r12[iHalf] * totalPressure[iHalf] / tau[iHalf] * w;
    const double t1a = xu12[iHalf] / deltaS;
    const double t2a = 0.25 * (xu_e[iFull_1] * invSH + xu_o[iFull_1]) * invSH;
    const double t3a = 0.25 * (xu_e[iFull_0] * invSH + xu_o[iFull_0]) * invSH;
    ax0 += pTau * t1a * t1a;
    ax1 += pTau * (t1a + t2a) * (-t1a + t3a);
    ax2 += pTau * (t1a + t2a) * (t1a + t2a);
    ax3 += pTau * (-t1a + t3a) * (-t1a + t3a);
    const double t1b = 0.5 * (xs[iHalf] + 0.5 * invSH * x1_o[iFull_1]);
    const double t2b = 0.5 * (xs[iHalf] + 0.5 * invSH * x1_o[iFull_0]);
    bx0 += pTau * t1b * t2b;
    bx1 += pTau * t1b * t1b;
    bx2 += pTau * t2b * t2b;
    const double bv = bsupv[iHalf];
    cxv += 0.25 * pFactor * bv * bv * gsqrt[iHalf] * w;
  }
  const int tid = static_cast<int>(threadIdx.x);
  s_ax0[tid] = ax0;
  s_ax1[tid] = ax1;
  s_ax2[tid] = ax2;
  s_ax3[tid] = ax3;
  s_bx0[tid] = bx0;
  s_bx1[tid] = bx1;
  s_bx2[tid] = bx2;
  s_cx[tid] = cxv;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0;
       stride >>= 1) {
    if (tid < stride) {
      s_ax0[tid] += s_ax0[tid + stride];
      s_ax1[tid] += s_ax1[tid + stride];
      s_ax2[tid] += s_ax2[tid + stride];
      s_ax3[tid] += s_ax3[tid + stride];
      s_bx0[tid] += s_bx0[tid + stride];
      s_bx1[tid] += s_bx1[tid + stride];
      s_bx2[tid] += s_bx2[tid + stride];
      s_cx[tid] += s_cx[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const std::size_t base_h = static_cast<std::size_t>(config) * ns_h + jH;
    ax_scratch[base_h * 4 + 0] = s_ax0[0];
    ax_scratch[base_h * 4 + 1] = s_ax1[0];
    ax_scratch[base_h * 4 + 2] = s_ax2[0];
    ax_scratch[base_h * 4 + 3] = s_ax3[0];
    bx_scratch[base_h * 3 + 0] = s_bx0[0];
    bx_scratch[base_h * 3 + 1] = s_bx1[0];
    bx_scratch[base_h * 3 + 2] = s_bx2[0];
    cx_scratch[base_h] = s_cx[0];
  }
}

__global__ void k_pm_assemble_half(
    int n_config, int ns_h, int kEven, int kOdd, const double* __restrict__ ax,
    const double* __restrict__ bx, const double* __restrict__ sm,
    const double* __restrict__ sp, double* __restrict__ m_axm,
    double* __restrict__ m_bxm,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jH >= ns_h) {
    return;
  }
  const std::size_t cfg_h = static_cast<std::size_t>(config) * ns_h;
  const std::size_t h_idx = cfg_h + jH;
  const double sm_sp = sm[h_idx] * sp[h_idx];
  m_axm[h_idx * 2 + kEven] = -ax[h_idx * 4 + 0];
  m_axm[h_idx * 2 + kOdd] = ax[h_idx * 4 + 1] * sm_sp;
  m_bxm[h_idx * 2 + kEven] = bx[h_idx * 3 + 0];
  m_bxm[h_idx * 2 + kOdd] = bx[h_idx * 3 + 0] * sm_sp;
}

__global__ void k_pm_assemble_full(
    int n_config, int ns_h, int ns_force_local, int ns_total, int kEven,
    int kOdd, int nsMinF, int nsMinH, const double* __restrict__ ax,
    const double* __restrict__ bx, const double* __restrict__ cx,
    const double* __restrict__ sm, const double* __restrict__ sp,
    double* __restrict__ m_axd, double* __restrict__ m_bxd,
    double* __restrict__ m_cxd,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF_local = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_local >= ns_force_local) {
    return;
  }
  const int jF = jF_local + nsMinF;
  const int jH_i = (jF - 1) - nsMinH;
  const int jH_o = jF - nsMinH;
  const bool i_valid = (jF > 0 && jH_i >= 0 && jH_i < ns_h);
  const bool o_valid = (jF < ns_total - 1 && jH_o >= 0 && jH_o < ns_h);
  const std::size_t cfg_h = static_cast<std::size_t>(config) * ns_h;
  const std::size_t cfg_f = static_cast<std::size_t>(config) * ns_force_local;
  const std::size_t hi = cfg_h + static_cast<std::size_t>(jH_i);
  const std::size_t ho = cfg_h + static_cast<std::size_t>(jH_o);
  const std::size_t fi = cfg_f + static_cast<std::size_t>(jF_local);
  const double sm_i = i_valid ? sm[hi] : 0.0;
  const double sp_o = o_valid ? sp[ho] : 0.0;

  m_axd[fi * 2 + kEven] =
      (i_valid ? ax[hi * 4 + 0] : 0.0) + (o_valid ? ax[ho * 4 + 0] : 0.0);
  m_axd[fi * 2 + kOdd] = (i_valid ? ax[hi * 4 + 2] * sm_i * sm_i : 0.0) +
                         (o_valid ? ax[ho * 4 + 3] * sp_o * sp_o : 0.0);
  m_bxd[fi * 2 + kEven] =
      (i_valid ? bx[hi * 3 + 1] : 0.0) + (o_valid ? bx[ho * 3 + 2] : 0.0);
  m_bxd[fi * 2 + kOdd] = (i_valid ? bx[hi * 3 + 1] * sm_i * sm_i : 0.0) +
                         (o_valid ? bx[ho * 3 + 2] * sp_o * sp_o : 0.0);
  m_cxd[fi] = (i_valid ? cx[hi] : 0.0) + (o_valid ? cx[ho] : 0.0);
}

__global__ void k_ulp_half_reductions(
    int n_config, int ns_h, int lambda_stride, int nZnT, int nThetaEff,
    bool lthreed, const double* __restrict__ guu,
    const double* __restrict__ guv, const double* __restrict__ gvv,
    const double* __restrict__ gsqrt, const double* __restrict__ wInt,
    double* __restrict__ bLambda, double* __restrict__ dLambda,
    double* __restrict__ cLambda,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH = static_cast<int>(blockIdx.x);
  if (jH >= ns_h || jH + 1 >= lambda_stride) {
    return;
  }
  const std::size_t cfg_half = static_cast<std::size_t>(config) * ns_h * nZnT;
  __shared__ double s_b[32];
  __shared__ double s_d[32];
  __shared__ double s_c[32];
  double accb = 0.0;
  double accd = 0.0;
  double accc = 0.0;
  for (int kl = static_cast<int>(threadIdx.x); kl < nZnT;
       kl += static_cast<int>(blockDim.x)) {
    const std::size_t i = cfg_half + static_cast<std::size_t>(jH) * nZnT +
                          static_cast<std::size_t>(kl);
    const double w = wInt[kl % nThetaEff];
    const double inv_g = 1.0 / gsqrt[i];
    accb += guu[i] * inv_g * w;
    accc += gvv[i] * inv_g * w;
    if (lthreed) {
      accd += guv[i] * inv_g * w;
    }
  }
  const int tid = static_cast<int>(threadIdx.x);
  s_b[tid] = accb;
  s_d[tid] = accd;
  s_c[tid] = accc;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0;
       stride >>= 1) {
    if (tid < stride) {
      s_b[tid] += s_b[tid + stride];
      s_d[tid] += s_d[tid + stride];
      s_c[tid] += s_c[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const std::size_t out =
        static_cast<std::size_t>(config) * lambda_stride + jH + 1;
    bLambda[out] = s_b[0];
    cLambda[out] = s_c[0];
    dLambda[out] = lthreed ? s_d[0] : 0.0;
  }
}

__global__ void k_ulp_axis_extrap(
    int n_config, int lambda_stride, int axis_present,
    double* __restrict__ bLambda, double* __restrict__ dLambda,
    double* __restrict__ cLambda,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.x);
  if (config >= n_config || threadIdx.x != 0 || !axis_present) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const std::size_t base = static_cast<std::size_t>(config) * lambda_stride;
  bLambda[base + 0] = bLambda[base + 1];
  dLambda[base + 0] = dLambda[base + 1];
  cLambda[base + 0] = cLambda[base + 1];
}

__global__ void k_ulp_full_grid_average(
    int n_config, int lambda_stride, int ns_con_local, int jMin,
    int nsMinH_offset, const double* __restrict__ bLambda_in,
    const double* __restrict__ dLambda_in,
    const double* __restrict__ cLambda_in, double* __restrict__ bLambda_out,
    double* __restrict__ dLambda_out, double* __restrict__ cLambda_out,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF_local = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_local < jMin || jF_local >= ns_con_local) {
    return;
  }
  const std::size_t base = static_cast<std::size_t>(config) * lambda_stride;
  const int jH_in_off = jF_local + nsMinH_offset;
  bLambda_out[base + jF_local] =
      0.5 * (bLambda_in[base + jH_in_off + 1] + bLambda_in[base + jH_in_off]);
  dLambda_out[base + jF_local] =
      0.5 * (dLambda_in[base + jH_in_off + 1] + dLambda_in[base + jH_in_off]);
  cLambda_out[base + jF_local] =
      0.5 * (cLambda_in[base + jH_in_off + 1] + cLambda_in[base + jH_in_off]);
}

__global__ void k_ulp_assemble(
    int n_config, int ns_con_local, int lambda_stride, int jMin, int mpol,
    int ntor, int nfp, double lambda_preconditioner_scale, double lamscale,
    const double* __restrict__ d_lamscale_per_cfg,
    const double* __restrict__ bLambda, const double* __restrict__ dLambda,
    const double* __restrict__ cLambda, const double* __restrict__ sqrtSF,
    int sqrtSF_off, double* __restrict__ lambdaPreconditioner,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int z_idx = static_cast<int>(blockIdx.z);
  const int config = z_idx / ns_con_local;
  const int jF_local = z_idx - config * ns_con_local;
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int n = static_cast<int>(blockIdx.y);
  const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_local >= ns_con_local || n > ntor || m >= mpol) {
    return;
  }
  const std::size_t cfg_lp =
      static_cast<std::size_t>(config) * ns_con_local * mpol * (ntor + 1);
  const std::size_t idx_mn =
      cfg_lp + static_cast<std::size_t>((jF_local * mpol + m) * (ntor + 1) + n);
  if (jF_local < jMin || (m == 0 && n == 0)) {
    lambdaPreconditioner[idx_mn] = 0.0;
    return;
  }
  const double lam_c =
      (d_lamscale_per_cfg != nullptr) ? d_lamscale_per_cfg[config] : lamscale;
  const double pFactor = lambda_preconditioner_scale / (lam_c * lam_c);
  const double tnn =
      static_cast<double>(n * nfp) * static_cast<double>(n * nfp);
  const int tmm = m * m;
  double pwr = static_cast<double>(tmm) / (16.0 * 16.0);
  if (pwr > 8.0) {
    pwr = 8.0;
  }
  const double tmn = 2.0 * m * n * nfp;
  const std::size_t base = static_cast<std::size_t>(config) * lambda_stride;
  const double b = bLambda[base + jF_local];
  const double d = dLambda[base + jF_local];
  const double c = cLambda[base + jF_local];
  double faclam = tnn * b + tmn * copysign(d, b) + static_cast<double>(tmm) * c;
  if (faclam == 0.0) {
    faclam = -1.0e-10;
  }
  const double sFjF = sqrtSF[jF_local + sqrtSF_off];
  lambdaPreconditioner[idx_mn] = pFactor / faclam * pow(sFjF, pwr);
}

__global__ __launch_bounds__(64, 12) void k_compute_mhd_forces(
    int n_config, int ns_local, int ns_force_local, int nZnT, bool lthreed,
    int nsMinF, int nsMinF1, int nsMinH, int nsMaxH, int jMaxRZ, double deltaS,
    const double* __restrict__ r1_e, const double* __restrict__ r1_o,
    const double* __restrict__ ru_e, const double* __restrict__ ru_o,
    const double* __restrict__ rv_e, const double* __restrict__ rv_o,
    const double* __restrict__ zu_e, const double* __restrict__ zu_o,
    const double* __restrict__ zv_e, const double* __restrict__ zv_o,
    const double* __restrict__ z1_o, const double* __restrict__ r12,
    const double* __restrict__ ru12, const double* __restrict__ zu12,
    const double* __restrict__ rs, const double* __restrict__ zs,
    const double* __restrict__ tau, const double* __restrict__ totalPressure,
    const double* __restrict__ gsqrt, const double* __restrict__ bsupu,
    const double* __restrict__ bsupv, const double* __restrict__ sqrtSF,
    const double* __restrict__ sqrtSH, double* __restrict__ armn_e,
    double* __restrict__ armn_o, double* __restrict__ azmn_e,
    double* __restrict__ azmn_o, double* __restrict__ brmn_e,
    double* __restrict__ brmn_o, double* __restrict__ bzmn_e,
    double* __restrict__ bzmn_o, double* __restrict__ crmn_e,
    double* __restrict__ crmn_o, double* __restrict__ czmn_e,
    double* __restrict__ czmn_o,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF_local = static_cast<int>(blockIdx.y);
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_local >= ns_force_local || kl >= nZnT) {
    return;
  }
  const int ns_h_total = nsMaxH - nsMinH;
  const std::size_t cfg_full =
      static_cast<std::size_t>(config) * ns_local * nZnT;
  const std::size_t cfg_half =
      static_cast<std::size_t>(config) * ns_h_total * nZnT;
  const std::size_t cfg_force =
      static_cast<std::size_t>(config) * ns_force_local * nZnT;
  const std::size_t f_idx = cfg_force +
                            static_cast<std::size_t>(jF_local) * nZnT +
                            static_cast<std::size_t>(kl);
  const int jF_global = jF_local + nsMinF;

  if (jF_global >= jMaxRZ) {
    armn_e[f_idx] = 0.0;
    armn_o[f_idx] = 0.0;
    azmn_e[f_idx] = 0.0;
    azmn_o[f_idx] = 0.0;
    brmn_e[f_idx] = 0.0;
    brmn_o[f_idx] = 0.0;
    bzmn_e[f_idx] = 0.0;
    bzmn_o[f_idx] = 0.0;
    if (lthreed) {
      crmn_e[f_idx] = 0.0;
      crmn_o[f_idx] = 0.0;
      czmn_e[f_idx] = 0.0;
      czmn_o[f_idx] = 0.0;
    }
    return;
  }

  const int jH_in_local = jF_global - 1 - nsMinH;
  const int jH_out_local = jF_global - nsMinH;

  double sqrtSHi = 1.0;
  double sqrtSHo = 1.0;
  double P_i = 0.0;
  double rup_i = 0.0;
  double zup_i = 0.0;
  double rsp_i = 0.0;
  double zsp_i = 0.0;
  double taup_i = 0.0;
  double gbubu_i = 0.0;
  double gbubv_i = 0.0;
  double gbvbv_i = 0.0;
  if (jF_global > 0 && jH_in_local >= 0 && jH_in_local < ns_h_total) {
    const std::size_t i_in = cfg_half +
                             static_cast<std::size_t>(jH_in_local) * nZnT +
                             static_cast<std::size_t>(kl);
    const double tp = totalPressure[i_in];
    P_i = r12[i_in] * tp;
    rup_i = ru12[i_in] * P_i;
    zup_i = zu12[i_in] * P_i;
    rsp_i = rs[i_in] * P_i;
    zsp_i = zs[i_in] * P_i;
    taup_i = tau[i_in] * tp;
    const double g = gsqrt[i_in];
    const double bu = bsupu[i_in];
    const double bv = bsupv[i_in];
    gbubu_i = g * bu * bu;
    gbubv_i = g * bu * bv;
    gbvbv_i = g * bv * bv;
    sqrtSHi = sqrtSH[jH_in_local];
  }

  double P_o = 0.0;
  double rup_o = 0.0;
  double zup_o = 0.0;
  double rsp_o = 0.0;
  double zsp_o = 0.0;
  double taup_o = 0.0;
  double gbubu_o = 0.0;
  double gbubv_o = 0.0;
  double gbvbv_o = 0.0;
  if (jH_out_local >= 0 && jH_out_local < ns_h_total) {
    const std::size_t i_out = cfg_half +
                              static_cast<std::size_t>(jH_out_local) * nZnT +
                              static_cast<std::size_t>(kl);
    const double tp = totalPressure[i_out];
    P_o = r12[i_out] * tp;
    rup_o = ru12[i_out] * P_o;
    zup_o = zu12[i_out] * P_o;
    rsp_o = rs[i_out] * P_o;
    zsp_o = zs[i_out] * P_o;
    taup_o = tau[i_out] * tp;
    const double g = gsqrt[i_out];
    const double bu = bsupu[i_out];
    const double bv = bsupv[i_out];
    gbubu_o = g * bu * bu;
    gbubv_o = g * bu * bv;
    gbvbv_o = g * bv * bv;
    sqrtSHo = sqrtSH[jH_out_local];
  }

  const int jF_full_local = jF_global - nsMinF1;
  if (jF_full_local < 0 || jF_full_local >= ns_local) {
    return;
  }
  const std::size_t g_idx = cfg_full +
                            static_cast<std::size_t>(jF_full_local) * nZnT +
                            static_cast<std::size_t>(kl);
  const double r1e = r1_e[g_idx];
  const double r1o = r1_o[g_idx];
  const double rue = ru_e[g_idx];
  const double ruo = ru_o[g_idx];
  const double zue = zu_e[g_idx];
  const double zuo = zu_o[g_idx];
  const double z1o = z1_o[g_idx];

  const double sqrtSF_jF = sqrtSF[jF_full_local];
  const double sFull = sqrtSF_jF * sqrtSF_jF;

  const double invDS = 1.0 / deltaS;
  const double invSHo = 1.0 / sqrtSHo;
  const double invSHi = 1.0 / sqrtSHi;
  const double P_avg = 0.5 * (P_o + P_i);
  const double P_wavg = 0.5 * (P_o * invSHo + P_i * invSHi);
  const double gbubu_avg = 0.5 * (gbubu_o + gbubu_i);
  const double gbubu_wavg = 0.5 * (gbubu_o * sqrtSHo + gbubu_i * sqrtSHi);
  const double gbvbv_avg = 0.5 * (gbvbv_o + gbvbv_i);
  const double gbvbv_wavg = 0.5 * (gbvbv_o * sqrtSHo + gbvbv_i * sqrtSHi);

  const double armn_e_v = (zup_o - zup_i) * invDS + 0.5 * (taup_o + taup_i) -
                          gbvbv_avg * r1e - gbvbv_wavg * r1o;
  const double armn_o_v = (zup_o * sqrtSHo - zup_i * sqrtSHi) * invDS -
                          0.5 * P_wavg * zue - 0.5 * P_avg * zuo +
                          0.5 * (taup_o * sqrtSHo + taup_i * sqrtSHi) -
                          gbvbv_wavg * r1e - gbvbv_avg * r1o * sFull;

  const double azmn_e_v = -(rup_o - rup_i) * invDS;
  const double azmn_o_v = -(rup_o * sqrtSHo - rup_i * sqrtSHi) * invDS +
                          0.5 * P_wavg * rue + 0.5 * P_avg * ruo;

  double brmn_e_v = 0.5 * (zsp_o + zsp_i) + 0.5 * P_wavg * z1o -
                    gbubu_avg * rue - gbubu_wavg * ruo;
  double brmn_o_v = 0.5 * (zsp_o * sqrtSHo + zsp_i * sqrtSHi) +
                    0.5 * P_avg * z1o - gbubu_wavg * rue -
                    gbubu_avg * ruo * sFull;

  double bzmn_e_v = -0.5 * (rsp_o + rsp_i) - 0.5 * P_wavg * r1o -
                    gbubu_avg * zue - gbubu_wavg * zuo;
  double bzmn_o_v = -0.5 * (rsp_o * sqrtSHo + rsp_i * sqrtSHi) -
                    0.5 * P_avg * r1o - gbubu_wavg * zue -
                    gbubu_avg * zuo * sFull;

  if (lthreed) {
    const double gbubv_avg = 0.5 * (gbubv_o + gbubv_i);
    const double gbubv_wavg = 0.5 * (gbubv_o * sqrtSHo + gbubv_i * sqrtSHi);
    const double rve = rv_e[g_idx];
    const double rvo = rv_o[g_idx];
    const double zve = zv_e[g_idx];
    const double zvo = zv_o[g_idx];

    brmn_e_v -= gbubv_avg * rve + gbubv_wavg * rvo;
    brmn_o_v -= gbubv_wavg * rve + gbubv_avg * rvo * sFull;
    bzmn_e_v -= gbubv_avg * zve + gbubv_wavg * zvo;
    bzmn_o_v -= gbubv_wavg * zve + gbubv_avg * zvo * sFull;

    crmn_e[f_idx] =
        gbubv_avg * rue + gbubv_wavg * ruo + gbvbv_avg * rve + gbvbv_wavg * rvo;
    crmn_o[f_idx] = gbubv_wavg * rue + gbubv_avg * ruo * sFull +
                    gbvbv_wavg * rve + gbvbv_avg * rvo * sFull;
    czmn_e[f_idx] =
        gbubv_avg * zue + gbubv_wavg * zuo + gbvbv_avg * zve + gbvbv_wavg * zvo;
    czmn_o[f_idx] = gbubv_wavg * zue + gbubv_avg * zuo * sFull +
                    gbvbv_wavg * zve + gbvbv_avg * zvo * sFull;
  }

  armn_e[f_idx] = armn_e_v;
  armn_o[f_idx] = armn_o_v;
  azmn_e[f_idx] = azmn_e_v;
  azmn_o[f_idx] = azmn_o_v;
  brmn_e[f_idx] = brmn_e_v;
  brmn_o[f_idx] = brmn_o_v;
  bzmn_e[f_idx] = bzmn_e_v;
  bzmn_o[f_idx] = bzmn_o_v;
}

__global__ __launch_bounds__(128, 6) void k_compute_mhd_forces_pair(
    int n_config, int ns_local, int ns_force_local, int nZnT, bool lthreed,
    int nsMinF, int nsMinF1, int nsMinH, int nsMaxH, int jMaxRZ, double deltaS,
    const double* __restrict__ r1_e, const double* __restrict__ r1_o,
    const double* __restrict__ ru_e, const double* __restrict__ ru_o,
    const double* __restrict__ rv_e, const double* __restrict__ rv_o,
    const double* __restrict__ zu_e, const double* __restrict__ zu_o,
    const double* __restrict__ zv_e, const double* __restrict__ zv_o,
    const double* __restrict__ z1_o, const double* __restrict__ r12,
    const double* __restrict__ ru12, const double* __restrict__ zu12,
    const double* __restrict__ rs, const double* __restrict__ zs,
    const double* __restrict__ tau, const double* __restrict__ totalPressure,
    const double* __restrict__ gsqrt, const double* __restrict__ bsupu,
    const double* __restrict__ bsupv, const double* __restrict__ sqrtSF,
    const double* __restrict__ sqrtSH, double* __restrict__ armn_e,
    double* __restrict__ armn_o, double* __restrict__ azmn_e,
    double* __restrict__ azmn_o, double* __restrict__ brmn_e,
    double* __restrict__ brmn_o, double* __restrict__ bzmn_e,
    double* __restrict__ bzmn_o, double* __restrict__ crmn_e,
    double* __restrict__ crmn_o, double* __restrict__ czmn_e,
    double* __restrict__ czmn_o,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF_pair = static_cast<int>(blockIdx.y);
  const int my_jF_offset = static_cast<int>(threadIdx.y);
  const int jF_local = jF_pair * 2 + my_jF_offset;
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int ns_h_total = nsMaxH - nsMinH;
  const std::size_t cfg_full =
      static_cast<std::size_t>(config) * ns_local * nZnT;
  const std::size_t cfg_half =
      static_cast<std::size_t>(config) * ns_h_total * nZnT;
  const std::size_t cfg_force =
      static_cast<std::size_t>(config) * ns_force_local * nZnT;

  const int jF_lo_global = jF_pair * 2 + nsMinF;
  const int jH_shared_local = jF_lo_global - nsMinH;
  const bool shared_valid =
      (jH_shared_local >= 0 && jH_shared_local < ns_h_total);

  const int sj = static_cast<int>(threadIdx.x);
  const int sw = static_cast<int>(blockDim.x);
  extern __shared__ double s_pair_buf[];
  double* s_tp = s_pair_buf + 0 * sw;
  double* s_r12 = s_pair_buf + 1 * sw;
  double* s_ru12 = s_pair_buf + 2 * sw;
  double* s_zu12 = s_pair_buf + 3 * sw;
  double* s_rs = s_pair_buf + 4 * sw;
  double* s_zs = s_pair_buf + 5 * sw;
  double* s_tau = s_pair_buf + 6 * sw;
  double* s_gsqrt = s_pair_buf + 7 * sw;
  double* s_bsupu = s_pair_buf + 8 * sw;
  double* s_bsupv = s_pair_buf + 9 * sw;

  if (my_jF_offset == 0 && shared_valid && kl < nZnT) {
    const std::size_t i_shared =
        cfg_half + static_cast<std::size_t>(jH_shared_local) * nZnT +
        static_cast<std::size_t>(kl);
    s_tp[sj] = totalPressure[i_shared];
    s_r12[sj] = r12[i_shared];
    s_ru12[sj] = ru12[i_shared];
    s_zu12[sj] = zu12[i_shared];
    s_rs[sj] = rs[i_shared];
    s_zs[sj] = zs[i_shared];
    s_tau[sj] = tau[i_shared];
    s_gsqrt[sj] = gsqrt[i_shared];
    s_bsupu[sj] = bsupu[i_shared];
    s_bsupv[sj] = bsupv[i_shared];
  }
  __syncthreads();

  if (jF_local >= ns_force_local || kl >= nZnT) {
    return;
  }
  const std::size_t f_idx = cfg_force +
                            static_cast<std::size_t>(jF_local) * nZnT +
                            static_cast<std::size_t>(kl);
  const int jF_global = jF_local + nsMinF;

  if (jF_global >= jMaxRZ) {
    armn_e[f_idx] = 0.0;
    armn_o[f_idx] = 0.0;
    azmn_e[f_idx] = 0.0;
    azmn_o[f_idx] = 0.0;
    brmn_e[f_idx] = 0.0;
    brmn_o[f_idx] = 0.0;
    bzmn_e[f_idx] = 0.0;
    bzmn_o[f_idx] = 0.0;
    if (lthreed) {
      crmn_e[f_idx] = 0.0;
      crmn_o[f_idx] = 0.0;
      czmn_e[f_idx] = 0.0;
      czmn_o[f_idx] = 0.0;
    }
    return;
  }

  const int jH_in_local = jF_global - 1 - nsMinH;
  const int jH_out_local = jF_global - nsMinH;
  const bool jH_in_is_shared = (jH_in_local == jH_shared_local) && shared_valid;
  const bool jH_out_is_shared =
      (jH_out_local == jH_shared_local) && shared_valid;

  double sqrtSHi = 1.0;
  double sqrtSHo = 1.0;
  double P_i = 0.0;
  double rup_i = 0.0;
  double zup_i = 0.0;
  double rsp_i = 0.0;
  double zsp_i = 0.0;
  double taup_i = 0.0;
  double gbubu_i = 0.0;
  double gbubv_i = 0.0;
  double gbvbv_i = 0.0;
  if (jF_global > 0 && jH_in_local >= 0 && jH_in_local < ns_h_total) {
    double tp;
    double r12v;
    double ru12v;
    double zu12v;
    double rsv;
    double zsv;
    double tauv;
    double gv;
    double bu;
    double bv;
    if (jH_in_is_shared) {
      tp = s_tp[sj];
      r12v = s_r12[sj];
      ru12v = s_ru12[sj];
      zu12v = s_zu12[sj];
      rsv = s_rs[sj];
      zsv = s_zs[sj];
      tauv = s_tau[sj];
      gv = s_gsqrt[sj];
      bu = s_bsupu[sj];
      bv = s_bsupv[sj];
    } else {
      const std::size_t i_in = cfg_half +
                               static_cast<std::size_t>(jH_in_local) * nZnT +
                               static_cast<std::size_t>(kl);
      tp = totalPressure[i_in];
      r12v = r12[i_in];
      ru12v = ru12[i_in];
      zu12v = zu12[i_in];
      rsv = rs[i_in];
      zsv = zs[i_in];
      tauv = tau[i_in];
      gv = gsqrt[i_in];
      bu = bsupu[i_in];
      bv = bsupv[i_in];
    }
    P_i = r12v * tp;
    rup_i = ru12v * P_i;
    zup_i = zu12v * P_i;
    rsp_i = rsv * P_i;
    zsp_i = zsv * P_i;
    taup_i = tauv * tp;
    gbubu_i = gv * bu * bu;
    gbubv_i = gv * bu * bv;
    gbvbv_i = gv * bv * bv;
    sqrtSHi = sqrtSH[jH_in_local];
  }

  double P_o = 0.0;
  double rup_o = 0.0;
  double zup_o = 0.0;
  double rsp_o = 0.0;
  double zsp_o = 0.0;
  double taup_o = 0.0;
  double gbubu_o = 0.0;
  double gbubv_o = 0.0;
  double gbvbv_o = 0.0;
  if (jH_out_local >= 0 && jH_out_local < ns_h_total) {
    double tp;
    double r12v;
    double ru12v;
    double zu12v;
    double rsv;
    double zsv;
    double tauv;
    double gv;
    double bu;
    double bv;
    if (jH_out_is_shared) {
      tp = s_tp[sj];
      r12v = s_r12[sj];
      ru12v = s_ru12[sj];
      zu12v = s_zu12[sj];
      rsv = s_rs[sj];
      zsv = s_zs[sj];
      tauv = s_tau[sj];
      gv = s_gsqrt[sj];
      bu = s_bsupu[sj];
      bv = s_bsupv[sj];
    } else {
      const std::size_t i_out = cfg_half +
                                static_cast<std::size_t>(jH_out_local) * nZnT +
                                static_cast<std::size_t>(kl);
      tp = totalPressure[i_out];
      r12v = r12[i_out];
      ru12v = ru12[i_out];
      zu12v = zu12[i_out];
      rsv = rs[i_out];
      zsv = zs[i_out];
      tauv = tau[i_out];
      gv = gsqrt[i_out];
      bu = bsupu[i_out];
      bv = bsupv[i_out];
    }
    P_o = r12v * tp;
    rup_o = ru12v * P_o;
    zup_o = zu12v * P_o;
    rsp_o = rsv * P_o;
    zsp_o = zsv * P_o;
    taup_o = tauv * tp;
    gbubu_o = gv * bu * bu;
    gbubv_o = gv * bu * bv;
    gbvbv_o = gv * bv * bv;
    sqrtSHo = sqrtSH[jH_out_local];
  }

  const int jF_full_local = jF_global - nsMinF1;
  if (jF_full_local < 0 || jF_full_local >= ns_local) {
    return;
  }
  const std::size_t g_idx = cfg_full +
                            static_cast<std::size_t>(jF_full_local) * nZnT +
                            static_cast<std::size_t>(kl);
  const double r1e = r1_e[g_idx];
  const double r1o = r1_o[g_idx];
  const double rue = ru_e[g_idx];
  const double ruo = ru_o[g_idx];
  const double zue = zu_e[g_idx];
  const double zuo = zu_o[g_idx];
  const double z1o = z1_o[g_idx];

  const double sqrtSF_jF = sqrtSF[jF_full_local];
  const double sFull = sqrtSF_jF * sqrtSF_jF;

  const double invDS = 1.0 / deltaS;
  const double invSHo = 1.0 / sqrtSHo;
  const double invSHi = 1.0 / sqrtSHi;
  const double P_avg = 0.5 * (P_o + P_i);
  const double P_wavg = 0.5 * (P_o * invSHo + P_i * invSHi);
  const double gbubu_avg = 0.5 * (gbubu_o + gbubu_i);
  const double gbubu_wavg = 0.5 * (gbubu_o * sqrtSHo + gbubu_i * sqrtSHi);
  const double gbvbv_avg = 0.5 * (gbvbv_o + gbvbv_i);
  const double gbvbv_wavg = 0.5 * (gbvbv_o * sqrtSHo + gbvbv_i * sqrtSHi);

  const double armn_e_v = (zup_o - zup_i) * invDS + 0.5 * (taup_o + taup_i) -
                          gbvbv_avg * r1e - gbvbv_wavg * r1o;
  const double armn_o_v = (zup_o * sqrtSHo - zup_i * sqrtSHi) * invDS -
                          0.5 * P_wavg * zue - 0.5 * P_avg * zuo +
                          0.5 * (taup_o * sqrtSHo + taup_i * sqrtSHi) -
                          gbvbv_wavg * r1e - gbvbv_avg * r1o * sFull;

  const double azmn_e_v = -(rup_o - rup_i) * invDS;
  const double azmn_o_v = -(rup_o * sqrtSHo - rup_i * sqrtSHi) * invDS +
                          0.5 * P_wavg * rue + 0.5 * P_avg * ruo;

  double brmn_e_v = 0.5 * (zsp_o + zsp_i) + 0.5 * P_wavg * z1o -
                    gbubu_avg * rue - gbubu_wavg * ruo;
  double brmn_o_v = 0.5 * (zsp_o * sqrtSHo + zsp_i * sqrtSHi) +
                    0.5 * P_avg * z1o - gbubu_wavg * rue -
                    gbubu_avg * ruo * sFull;

  double bzmn_e_v = -0.5 * (rsp_o + rsp_i) - 0.5 * P_wavg * r1o -
                    gbubu_avg * zue - gbubu_wavg * zuo;
  double bzmn_o_v = -0.5 * (rsp_o * sqrtSHo + rsp_i * sqrtSHi) -
                    0.5 * P_avg * r1o - gbubu_wavg * zue -
                    gbubu_avg * zuo * sFull;

  if (lthreed) {
    const double gbubv_avg = 0.5 * (gbubv_o + gbubv_i);
    const double gbubv_wavg = 0.5 * (gbubv_o * sqrtSHo + gbubv_i * sqrtSHi);
    const double rve = rv_e[g_idx];
    const double rvo = rv_o[g_idx];
    const double zve = zv_e[g_idx];
    const double zvo = zv_o[g_idx];

    brmn_e_v -= gbubv_avg * rve + gbubv_wavg * rvo;
    brmn_o_v -= gbubv_wavg * rve + gbubv_avg * rvo * sFull;
    bzmn_e_v -= gbubv_avg * zve + gbubv_wavg * zvo;
    bzmn_o_v -= gbubv_wavg * zve + gbubv_avg * zvo * sFull;

    crmn_e[f_idx] =
        gbubv_avg * rue + gbubv_wavg * ruo + gbvbv_avg * rve + gbvbv_wavg * rvo;
    crmn_o[f_idx] = gbubv_wavg * rue + gbubv_avg * ruo * sFull +
                    gbvbv_wavg * rve + gbvbv_avg * rvo * sFull;
    czmn_e[f_idx] =
        gbubv_avg * zue + gbubv_wavg * zuo + gbvbv_avg * zve + gbvbv_wavg * zvo;
    czmn_o[f_idx] = gbubv_wavg * zue + gbubv_avg * zuo * sFull +
                    gbvbv_wavg * zve + gbvbv_avg * zvo * sFull;
  }

  armn_e[f_idx] = armn_e_v;
  armn_o[f_idx] = armn_o_v;
  azmn_e[f_idx] = azmn_e_v;
  azmn_o[f_idx] = azmn_o_v;
  brmn_e[f_idx] = brmn_e_v;
  brmn_o[f_idx] = brmn_o_v;
  bzmn_e[f_idx] = bzmn_e_v;
  bzmn_o[f_idx] = bzmn_o_v;
}

__global__ void k_force_norm_partials(
    int n_config, int ns_h, int nZnT, int nThetaEff, int nsMinH,
    int nsMaxH_minus_1, int ns_minus_2, const double* __restrict__ guu,
    const double* __restrict__ r12, const double* __restrict__ bsubu,
    const double* __restrict__ bsubv, const double* __restrict__ wInt,
    double* __restrict__ partial_RZ, double* __restrict__ partial_L,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH = static_cast<int>(blockIdx.x);
  if (jH >= ns_h || threadIdx.x != 0) {
    return;
  }
  const int jH_global = jH + nsMinH;
  const bool unique = (jH_global < nsMaxH_minus_1) || (jH_global == ns_minus_2);
  double acc_rz = 0.0;
  double acc_l = 0.0;
  if (unique) {
    const std::size_t base = (static_cast<std::size_t>(config) * ns_h + jH) *
                             static_cast<std::size_t>(nZnT);
    for (int kl = 0; kl < nZnT; ++kl) {
      const std::size_t i = base + static_cast<std::size_t>(kl);
      const double w = wInt[kl % nThetaEff];
      const double r12v = r12[i];
      acc_rz += guu[i] * r12v * r12v * w;
      const double bu = bsubu[i];
      const double bv = bsubv[i];
      acc_l += (bu * bu + bv * bv) * w;
    }
  }
  const std::size_t out = static_cast<std::size_t>(config) * ns_h + jH;
  partial_RZ[out] = acc_rz;
  partial_L[out] = acc_l;
}

__global__ void k_hybrid_lambda_force(
    int n_config, int ns_local, int ns_h, int ns_con_local, int nZnT,
    bool lthreed, int nsMinF, int nsMinF1_off, int nsMinH_off,
    int nsMaxH_minus_nsMinH, double lamscale,
    const double* __restrict__ d_lamscale_per_cfg,
    const double* __restrict__ bsubu, const double* __restrict__ bsubv,
    const double* __restrict__ gvv, const double* __restrict__ gsqrt,
    const double* __restrict__ guv, const double* __restrict__ bsupu,
    const double* __restrict__ lu_e, const double* __restrict__ lu_o,
    const double* __restrict__ sqrtSF, const double* __restrict__ sqrtSH,
    const double* __restrict__ radialBlending, double* __restrict__ blmn_e,
    double* __restrict__ blmn_o, double* __restrict__ clmn_e,
    double* __restrict__ clmn_o,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF_local = static_cast<int>(blockIdx.y);
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_local >= ns_con_local || kl >= nZnT) {
    return;
  }

  const std::size_t cfg_half = static_cast<std::size_t>(config) * ns_h * nZnT;
  const std::size_t cfg_full =
      static_cast<std::size_t>(config) * ns_local * nZnT;
  const std::size_t cfg_con =
      static_cast<std::size_t>(config) * ns_con_local * nZnT;

  const int jF_global = jF_local + nsMinF;
  const int jH_in_local = (jF_global - 1) - nsMinH_off;
  const int jH_out_local = jF_global - nsMinH_off;
  const int half_bound =
      (ns_h < nsMaxH_minus_nsMinH) ? ns_h : nsMaxH_minus_nsMinH;

  double bsubu_i = 0.0;
  double bsubv_i = 0.0;
  double gvv_gsqrt_i = 0.0;
  double guv_bsupu_i = 0.0;
  double sqrtSHi = 0.0;
  if (jF_global > 0 && jH_in_local >= 0 && jH_in_local < half_bound) {
    const std::size_t i_in = cfg_half +
                             static_cast<std::size_t>(jH_in_local) * nZnT +
                             static_cast<std::size_t>(kl);
    bsubu_i = bsubu[i_in];
    bsubv_i = bsubv[i_in];
    gvv_gsqrt_i = gvv[i_in] / gsqrt[i_in];
    if (lthreed) {
      guv_bsupu_i = guv[i_in] * bsupu[i_in];
    }
    sqrtSHi = sqrtSH[jH_in_local];
  }

  double bsubu_o = 0.0;
  double bsubv_o = 0.0;
  double gvv_gsqrt_o = 0.0;
  double guv_bsupu_o = 0.0;
  double sqrtSHo = 0.0;
  if (jH_out_local >= 0 && jH_out_local < half_bound) {
    const std::size_t i_out = cfg_half +
                              static_cast<std::size_t>(jH_out_local) * nZnT +
                              static_cast<std::size_t>(kl);
    bsubu_o = bsubu[i_out];
    bsubv_o = bsubv[i_out];
    gvv_gsqrt_o = gvv[i_out] / gsqrt[i_out];
    if (lthreed) {
      guv_bsupu_o = guv[i_out] * bsupu[i_out];
    }
    sqrtSHo = sqrtSH[jH_out_local];
  }

  const int jF_local_full = jF_global - nsMinF1_off;
  if (jF_local_full < 0 || jF_local_full >= ns_local) {
    return;
  }
  const std::size_t i_full = cfg_full +
                             static_cast<std::size_t>(jF_local_full) * nZnT +
                             static_cast<std::size_t>(kl);
  const double lue = lu_e[i_full];
  const double luo = lu_o[i_full];

  const double gvv_gsqrt_lu =
      0.5 * (gvv_gsqrt_i + gvv_gsqrt_o) * lue +
      0.5 * (gvv_gsqrt_i * sqrtSHi + gvv_gsqrt_o * sqrtSHo) * luo;
  double bsubv_alternative = gvv_gsqrt_lu;
  if (lthreed) {
    bsubv_alternative += 0.5 * (guv_bsupu_i + guv_bsupu_o);
  }
  const double bsubv_average = 0.5 * (bsubv_o + bsubv_i);
  const double rb = radialBlending[static_cast<std::size_t>(config) * ns_local +
                                   jF_local_full];
  const double lam_c =
      (d_lamscale_per_cfg != nullptr) ? d_lamscale_per_cfg[config] : lamscale;
  double blmn = bsubv_average * (1.0 - rb) + bsubv_alternative * rb;
  if (jF_global > 0) {
    blmn *= -lam_c;
  }
  const double sqrtSF_jF = sqrtSF[jF_local_full];
  const std::size_t out_idx = cfg_con +
                              static_cast<std::size_t>(jF_local) * nZnT +
                              static_cast<std::size_t>(kl);
  blmn_e[out_idx] = blmn;
  blmn_o[out_idx] = blmn * sqrtSF_jF;

  if (lthreed) {
    double clmn = 0.5 * (bsubu_o + bsubu_i);
    if (jF_global > 0) {
      clmn *= -lam_c;
    }
    clmn_e[out_idx] = clmn;
    clmn_o[out_idx] = clmn * sqrtSF_jF;
  }
}

__global__ void k_pres_compute_and_thermal(
    int n_config, int ns_h, double gamma, int nsMinH, int nsMaxH_minus_1,
    int ns_minus_2, const double* __restrict__ massH,
    const double* __restrict__ dVdsH, double* __restrict__ presH,
    double* __restrict__ thermal_partial,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jH >= ns_h) {
    return;
  }
  const std::size_t idx = static_cast<std::size_t>(config) * ns_h + jH;
  const double dV = dVdsH[idx];
  const double pres = massH[idx] / pow(dV, gamma);
  presH[idx] = pres;
  const int jH_global = jH + nsMinH;
  const bool unique = (jH_global < nsMaxH_minus_1) || (jH_global == ns_minus_2);
  thermal_partial[idx] = unique ? (pres * dV) : 0.0;
}

__global__ void k_pres_magnetic_partial_inline(
    int n_config, int ns_h, int nZnT, int nThetaEff, int nsMinH,
    int nsMaxH_minus_1, int ns_minus_2, const double* __restrict__ gsqrt,
    const double* __restrict__ bsupu, const double* __restrict__ bsubu,
    const double* __restrict__ bsupv, const double* __restrict__ bsubv,
    const double* __restrict__ wInt, double* __restrict__ magnetic_partial,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH = static_cast<int>(blockIdx.x);
  if (jH >= ns_h || threadIdx.x != 0) {
    return;
  }
  const int jH_global = jH + nsMinH;
  const bool unique = (jH_global < nsMaxH_minus_1) || (jH_global == ns_minus_2);
  double acc = 0.0;
  if (unique) {
    const std::size_t base = (static_cast<std::size_t>(config) * ns_h + jH) *
                             static_cast<std::size_t>(nZnT);
    for (int kl = 0; kl < nZnT; ++kl) {
      const std::size_t i = base + static_cast<std::size_t>(kl);
      const double mag_pressure =
          0.5 * (bsupu[i] * bsubu[i] + bsupv[i] * bsubv[i]);
      acc += gsqrt[i] * mag_pressure * wInt[kl % nThetaEff];
    }
  }
  magnetic_partial[static_cast<std::size_t>(config) * ns_h + jH] = acc;
}

__global__ void k_pres_totalpres_init_with_presH(
    int n_config, int ns_h, int nZnT, const double* __restrict__ bsupu,
    const double* __restrict__ bsubu, const double* __restrict__ bsupv,
    const double* __restrict__ bsubv, const double* __restrict__ presH,
    double* __restrict__ totalPressure,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH = static_cast<int>(blockIdx.y);
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jH >= ns_h || kl >= nZnT) {
    return;
  }
  const std::size_t cfg_prof = static_cast<std::size_t>(config) * ns_h;
  const std::size_t i = (cfg_prof + jH) * nZnT + static_cast<std::size_t>(kl);
  totalPressure[i] =
      0.5 * (bsupu[i] * bsubu[i] + bsupv[i] * bsubv[i]) + presH[cfg_prof + jH];
}

__global__ void k_volume_reduce(
    int n_config, int ns_h, double multiplier, int nsMaxH_minus_1,
    int ns_minus_2, int nsMinH, const double* __restrict__ dVdsH,
    double* __restrict__ out_scalar,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.x);
  if (config >= n_config || threadIdx.x != 0) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const std::size_t cfg_prof = static_cast<std::size_t>(config) * ns_h;
  double acc = 0.0;
  for (int jH = 0; jH < ns_h; ++jH) {
    const int jH_global = jH + nsMinH;
    if (jH_global < nsMaxH_minus_1 || jH_global == ns_minus_2) {
      acc += dVdsH[cfg_prof + jH];
    }
  }
  out_scalar[config] = acc * multiplier;
}

__global__ void k_bcontra_mutate_lambda(
    int n_config, int ns_local, int jF_first, int jF_last_excl, int nZnT,
    int phipF_jOff, bool lthreed, double lamscale,
    const double* __restrict__ d_lamscale_per_cfg, double* __restrict__ lu_e,
    double* __restrict__ lu_o, double* __restrict__ lv_e,
    double* __restrict__ lv_o, const double* __restrict__ phipF,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF_local = static_cast<int>(blockIdx.y) + jF_first;
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_local >= jF_last_excl || kl >= nZnT) {
    return;
  }
  const double lam_c =
      (d_lamscale_per_cfg != nullptr) ? d_lamscale_per_cfg[config] : lamscale;
  const std::size_t cfg_full =
      static_cast<std::size_t>(config) * ns_local * nZnT;
  const std::size_t cfg_prof = static_cast<std::size_t>(config) * ns_local;
  const std::size_t idx = cfg_full + static_cast<std::size_t>(jF_local) * nZnT +
                          static_cast<std::size_t>(kl);
  lu_e[idx] = lu_e[idx] * lam_c +
              phipF[cfg_prof + static_cast<std::size_t>(jF_local - phipF_jOff)];
  lu_o[idx] *= lam_c;
  if (lthreed) {
    lv_e[idx] *= lam_c;
    lv_o[idx] *= lam_c;
  }
}

__global__ void k_bcontra_bsupuv(
    int n_config, int ns_local, int ns_h, int jF_in_offset, int nZnT,
    bool lthreed, const double* __restrict__ lu_e,
    const double* __restrict__ lu_o, const double* __restrict__ lv_e,
    const double* __restrict__ lv_o, const double* __restrict__ sqrtSH,
    const double* __restrict__ gsqrt, double* __restrict__ bsupu,
    double* __restrict__ bsupv,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH_local = static_cast<int>(blockIdx.y);
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jH_local >= ns_h || kl >= nZnT) {
    return;
  }

  const std::size_t cfg_full =
      static_cast<std::size_t>(config) * ns_local * nZnT;
  const std::size_t cfg_half = static_cast<std::size_t>(config) * ns_h * nZnT;
  const int jF_in = jH_local + jF_in_offset;
  const int jF_out = jF_in + 1;
  const std::size_t iHalf = cfg_half +
                            static_cast<std::size_t>(jH_local) * nZnT +
                            static_cast<std::size_t>(kl);
  const std::size_t i_in = cfg_full + static_cast<std::size_t>(jF_in) * nZnT +
                           static_cast<std::size_t>(kl);
  const std::size_t i_out = cfg_full + static_cast<std::size_t>(jF_out) * nZnT +
                            static_cast<std::size_t>(kl);

  const double sH = sqrtSH[jH_local];
  const double inv_g = 1.0 / gsqrt[iHalf];

  double bsupu_v = 0.0;
  if (lthreed) {
    bsupu_v = 0.5 *
              ((lv_e[i_in] + lv_e[i_out]) + sH * (lv_o[i_in] + lv_o[i_out])) *
              inv_g;
  }
  const double bsupv_v =
      0.5 * ((lu_e[i_in] + lu_e[i_out]) + sH * (lu_o[i_in] + lu_o[i_out])) *
      inv_g;
  bsupu[iHalf] = bsupu_v;
  bsupv[iHalf] = bsupv_v;
}

__global__ void k_bcontra_jvplasma_reduce(
    int n_config, int ns_h, int nZnT, int nThetaEff, bool lthreed,
    const double* __restrict__ guu, const double* __restrict__ guv,
    const double* __restrict__ bsupu, const double* __restrict__ bsupv,
    const double* __restrict__ gsqrt, const double* __restrict__ wInt,
    double* __restrict__ jvPlasma, double* __restrict__ avg_guu_gsqrt,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH_local = static_cast<int>(blockIdx.x);
  if (jH_local >= ns_h) {
    return;
  }
  const std::size_t base =
      (static_cast<std::size_t>(config) * ns_h + jH_local) *
      static_cast<std::size_t>(nZnT);
  __shared__ double s_jv[32];
  __shared__ double s_avg[32];
  double acc_jv = 0.0;
  double acc_avg = 0.0;
  for (int kl = static_cast<int>(threadIdx.x); kl < nZnT;
       kl += static_cast<int>(blockDim.x)) {
    const std::size_t i = base + static_cast<std::size_t>(kl);
    const double w = wInt[kl % nThetaEff];
    const double gu = guu[i];
    double term = gu * bsupu[i];
    if (lthreed) {
      term += guv[i] * bsupv[i];
    }
    acc_jv += term * w;
    acc_avg += (gu / gsqrt[i]) * w;
  }
  const int tid = static_cast<int>(threadIdx.x);
  s_jv[tid] = acc_jv;
  s_avg[tid] = acc_avg;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0;
       stride >>= 1) {
    if (tid < stride) {
      s_jv[tid] += s_jv[tid + stride];
      s_avg[tid] += s_avg[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const std::size_t out = static_cast<std::size_t>(config) * ns_h + jH_local;
    jvPlasma[out] = s_jv[0];
    avg_guu_gsqrt[out] = s_avg[0];
  }
}

__global__ void k_bcontra_chipH_iotaH(
    int n_config, int ns_h, int ncurr, const double* __restrict__ phipH,
    const double* __restrict__ currH, const double* __restrict__ iotaH_in,
    const double* __restrict__ jvPlasma,
    const double* __restrict__ avg_guu_gsqrt, double* __restrict__ chipH,
    double* __restrict__ iotaH,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH_local = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jH_local >= ns_h) {
    return;
  }
  const std::size_t idx = static_cast<std::size_t>(config) * ns_h + jH_local;
  const double pH = phipH[idx];
  if (ncurr == 1) {
    const double denom = avg_guu_gsqrt[idx];
    double newChip = chipH[idx];
    if (denom != 0.0) {
      newChip = (currH[idx] - jvPlasma[idx]) / denom;
    }
    chipH[idx] = newChip;
    if (pH != 0.0) {
      iotaH[idx] = newChip / pH;
    }
  } else {
    const double iv = iotaH_in[idx];
    chipH[idx] = iv * pH;
    iotaH[idx] = iv;
  }
}

__global__ void k_bcontra_chipF_iotaF(
    int n_config, int ns_h, int ns_local, int nsMinFi_off, int nsMaxFi_off,
    int axis_present, int lcfs_present, int last_jF_local, int last_jH_local,
    const double* __restrict__ chipH, const double* __restrict__ iotaH,
    double* __restrict__ chipF, double* __restrict__ iotaF,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF_local = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_local >= ns_local) {
    return;
  }
  const std::size_t cfg_h = static_cast<std::size_t>(config) * ns_h;
  const std::size_t cfg_f = static_cast<std::size_t>(config) * ns_local;
  if (jF_local >= nsMinFi_off && jF_local < nsMaxFi_off) {
    chipF[cfg_f + jF_local] =
        0.5 * (chipH[cfg_h + jF_local] + chipH[cfg_h + jF_local - 1]);
    iotaF[cfg_f + jF_local] =
        0.5 * (iotaH[cfg_h + jF_local] + iotaH[cfg_h + jF_local - 1]);
  }
  if (axis_present && jF_local == 0) {
    chipF[cfg_f + 0] = 1.5 * chipH[cfg_h + 0] - 0.5 * chipH[cfg_h + 1];
    iotaF[cfg_f + 0] = 1.5 * iotaH[cfg_h + 0] - 0.5 * iotaH[cfg_h + 1];
  }
  if (lcfs_present && jF_local == last_jF_local) {
    chipF[cfg_f + jF_local] = 1.5 * chipH[cfg_h + last_jH_local] -
                              0.5 * chipH[cfg_h + last_jH_local - 1];
    iotaF[cfg_f + jF_local] = 1.5 * iotaH[cfg_h + last_jH_local] -
                              0.5 * iotaH[cfg_h + last_jH_local - 1];
  }
}

__global__ void k_bcontra_bsupu_add_chip(
    int n_config, int ns_h, int nZnT, const double* __restrict__ chipH,
    const double* __restrict__ gsqrt, double* __restrict__ bsupu,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH_local = static_cast<int>(blockIdx.y);
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jH_local >= ns_h || kl >= nZnT) {
    return;
  }
  const std::size_t cfg_prof = static_cast<std::size_t>(config) * ns_h;
  const std::size_t iHalf =
      (cfg_prof + jH_local) * nZnT + static_cast<std::size_t>(kl);
  bsupu[iHalf] += chipH[cfg_prof + jH_local] / gsqrt[iHalf];
}

__global__ void k_rzcon_into_volume(
    int n_config, int ns_con_local, int nZnT, int jMin_con, int lcfs_con_local,
    int nsMinF_minus_nsMinF1, const double* __restrict__ rCon,
    const double* __restrict__ zCon, const double* __restrict__ sqrtSF,
    double* __restrict__ rCon0, double* __restrict__ zCon0,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF_con_local = static_cast<int>(blockIdx.y);
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (kl >= nZnT || jF_con_local < jMin_con || jF_con_local >= ns_con_local) {
    return;
  }
  const std::size_t cfg_con =
      static_cast<std::size_t>(config) * ns_con_local * nZnT;
  const double s = sqrtSF[jF_con_local + nsMinF_minus_nsMinF1];
  const double sFull = s * s;
  const std::size_t idx = cfg_con +
                          static_cast<std::size_t>(jF_con_local) * nZnT +
                          static_cast<std::size_t>(kl);
  const std::size_t lcfs_idx = cfg_con +
                               static_cast<std::size_t>(lcfs_con_local) * nZnT +
                               static_cast<std::size_t>(kl);
  rCon0[idx] = rCon[lcfs_idx] * sFull;
  zCon0[idx] = zCon[lcfs_idx] * sFull;
}

__global__ void k_inverse_fill(
    int n_config, int ns_local, int mpol, int nZeta, int nThetaReduced,
    int nThetaEff, bool lthreed, int nsMinF_to_nsMinF1, int ns_force_local,
    int ns_con_local, const double* __restrict__ xmpq,
    const double* __restrict__ cosmui, const double* __restrict__ sinmui,
    const double* __restrict__ cosmumi, const double* __restrict__ sinmumi,
    const double* __restrict__ armn_e, const double* __restrict__ armn_o,
    const double* __restrict__ azmn_e, const double* __restrict__ azmn_o,
    const double* __restrict__ brmn_e, const double* __restrict__ brmn_o,
    const double* __restrict__ bzmn_e, const double* __restrict__ bzmn_o,
    const double* __restrict__ blmn_e, const double* __restrict__ blmn_o,
    const double* __restrict__ crmn_e, const double* __restrict__ crmn_o,
    const double* __restrict__ czmn_e, const double* __restrict__ czmn_o,
    const double* __restrict__ clmn_e, const double* __restrict__ clmn_o,
    const double* __restrict__ frcon_e, const double* __restrict__ frcon_o,
    const double* __restrict__ fzcon_e, const double* __restrict__ fzcon_o,
    double* __restrict__ Y, const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int z_idx = static_cast<int>(blockIdx.z);
  const int config = z_idx / ns_local;
  const int jF_local = z_idx - config * ns_local;
  if (config >= n_config || jF_local >= ns_local) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int mq = static_cast<int>(blockIdx.y);
  const int m = mq / kBatch;
  const int q = mq % kBatch;
  const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (k >= nZeta || m >= mpol) {
    return;
  }

  const int jF_force_local = jF_local - nsMinF_to_nsMinF1;
  const bool force_valid =
      (jF_force_local >= 0 && jF_force_local < ns_force_local);
  const bool con_valid = (jF_force_local >= 0 && jF_force_local < ns_con_local);
  const bool m_even = ((m & 1) == 0);
  const double xmpq_m = xmpq[m];

  const std::size_t cfg_force =
      static_cast<std::size_t>(config) * ns_force_local * nZeta * nThetaEff;
  const std::size_t cfg_con =
      static_cast<std::size_t>(config) * ns_con_local * nZeta * nThetaEff;
  const std::size_t cfg_y =
      static_cast<std::size_t>(config) * ns_local * mpol * kBatch * nZeta;

  double acc = 0.0;
  for (int l = 0; l < nThetaReduced; ++l) {
    const int basis_ml = m * nThetaReduced + l;
    const double cmui = cosmui[basis_ml];
    const double smui = sinmui[basis_ml];
    const double cmumi = cosmumi[basis_ml];
    const double smumi = sinmumi[basis_ml];

    const std::size_t local_kl =
        (force_valid || con_valid)
            ? static_cast<std::size_t>(
                  (jF_force_local * nZeta + k) * nThetaEff + l)
            : 0;
    const std::size_t f_kl = cfg_force + local_kl;
    const std::size_t c_kl = cfg_con + local_kl;

    switch (q) {
      case kRmkcc:
        if (force_valid) {
          const double armn = m_even ? armn_e[f_kl] : armn_o[f_kl];
          const double brmn = m_even ? brmn_e[f_kl] : brmn_o[f_kl];
          const double frcon = m_even ? frcon_e[f_kl] : frcon_o[f_kl];
          acc += (armn + xmpq_m * frcon) * cmui + brmn * smumi;
        }
        break;
      case kRmkss:
        if (lthreed && force_valid) {
          const double armn = m_even ? armn_e[f_kl] : armn_o[f_kl];
          const double brmn = m_even ? brmn_e[f_kl] : brmn_o[f_kl];
          const double frcon = m_even ? frcon_e[f_kl] : frcon_o[f_kl];
          acc += (armn + xmpq_m * frcon) * smui + brmn * cmumi;
        }
        break;
      case kRmkccN:
        if (lthreed && force_valid) {
          const double crmn = m_even ? crmn_e[f_kl] : crmn_o[f_kl];
          acc -= crmn * cmui;
        }
        break;
      case kRmkssN:
        if (lthreed && force_valid) {
          const double crmn = m_even ? crmn_e[f_kl] : crmn_o[f_kl];
          acc -= crmn * smui;
        }
        break;
      case kZmksc:
        if (force_valid) {
          const double azmn = m_even ? azmn_e[f_kl] : azmn_o[f_kl];
          const double bzmn = m_even ? bzmn_e[f_kl] : bzmn_o[f_kl];
          const double fzcon = m_even ? fzcon_e[f_kl] : fzcon_o[f_kl];
          acc += (azmn + xmpq_m * fzcon) * smui + bzmn * cmumi;
        }
        break;
      case kZmkcs:
        if (lthreed && force_valid) {
          const double azmn = m_even ? azmn_e[f_kl] : azmn_o[f_kl];
          const double bzmn = m_even ? bzmn_e[f_kl] : bzmn_o[f_kl];
          const double fzcon = m_even ? fzcon_e[f_kl] : fzcon_o[f_kl];
          acc += (azmn + xmpq_m * fzcon) * cmui + bzmn * smumi;
        }
        break;
      case kZmkscN:
        if (lthreed && force_valid) {
          const double czmn = m_even ? czmn_e[f_kl] : czmn_o[f_kl];
          acc -= czmn * smui;
        }
        break;
      case kZmkcsN:
        if (lthreed && force_valid) {
          const double czmn = m_even ? czmn_e[f_kl] : czmn_o[f_kl];
          acc -= czmn * cmui;
        }
        break;
      case kLmksc:
        if (con_valid) {
          const double blmn = m_even ? blmn_e[c_kl] : blmn_o[c_kl];
          acc += blmn * cmumi;
        }
        break;
      case kLmkcs:
        if (lthreed && con_valid) {
          const double blmn = m_even ? blmn_e[c_kl] : blmn_o[c_kl];
          acc += blmn * smumi;
        }
        break;
      case kLmkscN:
        if (lthreed && con_valid) {
          const double clmn = m_even ? clmn_e[c_kl] : clmn_o[c_kl];
          acc -= clmn * smui;
        }
        break;
      case kLmkcsN:
        if (lthreed && con_valid) {
          const double clmn = m_even ? clmn_e[c_kl] : clmn_o[c_kl];
          acc -= clmn * cmui;
        }
        break;
    }
  }
  Y[cfg_y + static_cast<std::size_t>(
                ((jF_local * mpol + m) * kBatch + q) * nZeta + k)] = acc;
}

__global__ void k_inverse_scatter(
    int n_config, int ns_local, int mpol, int ntor, int nhalf, int nfp,
    int nZeta, bool lthreed, int nsMinF1_offset, int jMaxRZ_local,
    int jMinL_local, const cufftDoubleComplex* __restrict__ X,
    const double* __restrict__ nscale, double* __restrict__ frcc,
    double* __restrict__ frss, double* __restrict__ fzsc,
    double* __restrict__ fzcs, double* __restrict__ flsc,
    double* __restrict__ flcs,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  (void)nZeta;
  const int z_idx = static_cast<int>(blockIdx.z);
  const int config = z_idx / ns_local;
  const int jF_local = z_idx - config * ns_local;
  if (config >= n_config || jF_local >= ns_local) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int m = static_cast<int>(blockIdx.y);
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (n > ntor || m >= mpol) {
    return;
  }

  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_local * mpol * (ntor + 1);
  const std::size_t spec_idx =
      cfg_spec +
      static_cast<std::size_t>((jF_local * mpol + m) * (ntor + 1) + n);
  const bool at_axis = (jF_local + nsMinF1_offset) == 0;
  const bool write_rz = (jF_local < jMaxRZ_local) && (!at_axis || m == 0);
  const bool write_lambda = (jF_local >= jMinL_local) && (!at_axis || m == 0);

  if (!write_rz) {
    frcc[spec_idx] = 0.0;
    fzsc[spec_idx] = 0.0;
    if (lthreed) {
      frss[spec_idx] = 0.0;
      fzcs[spec_idx] = 0.0;
    }
  }
  if (!write_lambda) {
    flsc[spec_idx] = 0.0;
    if (lthreed) {
      flcs[spec_idx] = 0.0;
    }
  }
  if (!write_rz && !write_lambda) {
    return;
  }

  const double ns_n = nscale[n];
  const double nfp_n = static_cast<double>(n * nfp);
  const std::size_t cfg_x =
      static_cast<std::size_t>(config) * ns_local * mpol * kBatch * nhalf;
  const std::size_t x_base =
      cfg_x +
      static_cast<std::size_t>((jF_local * mpol + m) * kBatch * nhalf + n);

  if (write_rz) {
    const cufftDoubleComplex x_rcc =
        X[x_base + static_cast<std::size_t>(kRmkcc) * nhalf];
    const cufftDoubleComplex x_zsc =
        X[x_base + static_cast<std::size_t>(kZmksc) * nhalf];
    const cufftDoubleComplex x_rccN =
        X[x_base + static_cast<std::size_t>(kRmkccN) * nhalf];
    const cufftDoubleComplex x_zscN =
        X[x_base + static_cast<std::size_t>(kZmkscN) * nhalf];
    frcc[spec_idx] = ns_n * (x_rcc.x + nfp_n * x_rccN.y);
    fzsc[spec_idx] = ns_n * (x_zsc.x + nfp_n * x_zscN.y);
    if (lthreed) {
      const cufftDoubleComplex x_rss =
          X[x_base + static_cast<std::size_t>(kRmkss) * nhalf];
      const cufftDoubleComplex x_zcs =
          X[x_base + static_cast<std::size_t>(kZmkcs) * nhalf];
      const cufftDoubleComplex x_rssN =
          X[x_base + static_cast<std::size_t>(kRmkssN) * nhalf];
      const cufftDoubleComplex x_zcsN =
          X[x_base + static_cast<std::size_t>(kZmkcsN) * nhalf];
      frss[spec_idx] = ns_n * (-x_rss.y + nfp_n * x_rssN.x);
      fzcs[spec_idx] = ns_n * (-x_zcs.y + nfp_n * x_zcsN.x);
    }
  }
  if (write_lambda) {
    const cufftDoubleComplex x_lsc =
        X[x_base + static_cast<std::size_t>(kLmksc) * nhalf];
    const cufftDoubleComplex x_lscN =
        X[x_base + static_cast<std::size_t>(kLmkscN) * nhalf];
    flsc[spec_idx] = ns_n * (x_lsc.x + nfp_n * x_lscN.y);
    if (lthreed) {
      const cufftDoubleComplex x_lcs =
          X[x_base + static_cast<std::size_t>(kLmkcs) * nhalf];
      const cufftDoubleComplex x_lcsN =
          X[x_base + static_cast<std::size_t>(kLmkcsN) * nhalf];
      flcs[spec_idx] = ns_n * (-x_lcs.y + nfp_n * x_lcsN.x);
    }
  }
}

__global__ void k_compute_ru_zu_full(
    int n_config, int ns_local, int ns_con_local, int nZnT,
    int nsMinF_to_nsMinF1, const double* __restrict__ ru_e,
    const double* __restrict__ ru_o, const double* __restrict__ zu_e,
    const double* __restrict__ zu_o, const double* __restrict__ sqrtSF,
    double* __restrict__ ruFull, double* __restrict__ zuFull,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF_con = static_cast<int>(blockIdx.y);
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_con >= ns_con_local || kl >= nZnT) {
    return;
  }
  const int jF_full = jF_con + nsMinF_to_nsMinF1;
  const std::size_t src =
      (static_cast<std::size_t>(config) * ns_local + jF_full) * nZnT +
      static_cast<std::size_t>(kl);
  const std::size_t dst =
      (static_cast<std::size_t>(config) * ns_con_local + jF_con) * nZnT +
      static_cast<std::size_t>(kl);
  const double s = sqrtSF[jF_full];
  ruFull[dst] = ru_e[src] + s * ru_o[src];
  zuFull[dst] = zu_e[src] + s * zu_o[src];
}

__global__ void k_constraint_force_multiplier(
    int n_config, int ns_con_local, int ns_force_local, int nZnT, int nThetaEff,
    int jMin, int kEven, double tcon_factor, const double* __restrict__ ruFull,
    const double* __restrict__ zuFull, const double* __restrict__ ard,
    const double* __restrict__ azd, const double* __restrict__ wInt,
    double* __restrict__ tcon,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF = static_cast<int>(blockIdx.x);
  if (jF >= ns_force_local) {
    return;
  }
  const std::size_t cfg_con =
      static_cast<std::size_t>(config) * ns_con_local * nZnT;
  const std::size_t cfg_prof = static_cast<std::size_t>(config) * ns_con_local;
  if (jF < jMin) {
    if (threadIdx.x == 0) {
      tcon[cfg_prof + jF] = 0.0;
    }
    return;
  }
  __shared__ double s_ar[32];
  __shared__ double s_az[32];
  double acc_ar = 0.0;
  double acc_az = 0.0;
  for (int kl = static_cast<int>(threadIdx.x); kl < nZnT;
       kl += static_cast<int>(blockDim.x)) {
    const std::size_t idx = cfg_con + static_cast<std::size_t>(jF) * nZnT +
                            static_cast<std::size_t>(kl);
    const double w = wInt[kl % nThetaEff];
    const double r = ruFull[idx];
    const double z = zuFull[idx];
    acc_ar += r * r * w;
    acc_az += z * z * w;
  }
  const int tid = static_cast<int>(threadIdx.x);
  s_ar[tid] = acc_ar;
  s_az[tid] = acc_az;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0;
       stride >>= 1) {
    if (tid < stride) {
      s_ar[tid] += s_ar[tid + stride];
      s_az[tid] += s_az[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const double arN = s_ar[0];
    const double azN = s_az[0];
    const std::size_t cfg_pmat =
        static_cast<std::size_t>(config) * ns_force_local * 2;
    const double ar_e =
        (arN != 0.0) ? fabs(ard[cfg_pmat + jF * 2 + kEven] / arN) : 0.0;
    const double az_e =
        (azN != 0.0) ? fabs(azd[cfg_pmat + jF * 2 + kEven] / azN) : 0.0;
    tcon[cfg_prof + jF] = ((ar_e < az_e) ? ar_e : az_e) * tcon_factor;
  }
}

__global__ void k_halve_tcon_lcfs(
    int n_config, int tcon_stride, int last_idx, double* __restrict__ tcon,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.x);
  if (config >= n_config || threadIdx.x != 0) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const std::size_t cfg = static_cast<std::size_t>(config) * tcon_stride;
  tcon[cfg + last_idx] = 0.5 * tcon[cfg + last_idx - 1];
}

__global__ void k_effective_constraint_force(
    int n_config, int ns_con_local, int nZnT, int jMin,
    const double* __restrict__ rCon, const double* __restrict__ rCon0,
    const double* __restrict__ zCon, const double* __restrict__ zCon0,
    const double* __restrict__ ruFull, const double* __restrict__ zuFull,
    double* __restrict__ gConEff,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF = static_cast<int>(blockIdx.y);
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF >= ns_con_local || kl >= nZnT) {
    return;
  }
  const std::size_t idx =
      (static_cast<std::size_t>(config) * ns_con_local + jF) * nZnT +
      static_cast<std::size_t>(kl);
  if (jF < jMin) {
    gConEff[idx] = 0.0;
    return;
  }
  gConEff[idx] = (rCon[idx] - rCon0[idx]) * ruFull[idx] +
                 (zCon[idx] - zCon0[idx]) * zuFull[idx];
}

__global__ void k_assemble_total_forces(
    int n_config, int ns_con_local, int ns_force_local, int nZnT,
    int nsMinF_to_nsMinF1, const double* __restrict__ rCon,
    const double* __restrict__ rCon0, const double* __restrict__ zCon,
    const double* __restrict__ zCon0, const double* __restrict__ gCon,
    const double* __restrict__ ruFull, const double* __restrict__ zuFull,
    const double* __restrict__ sqrtSF, double* __restrict__ brmn_e,
    double* __restrict__ brmn_o, double* __restrict__ bzmn_e,
    double* __restrict__ bzmn_o, double* __restrict__ frcon_e,
    double* __restrict__ frcon_o, double* __restrict__ fzcon_e,
    double* __restrict__ fzcon_o,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF = static_cast<int>(blockIdx.y);
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF >= ns_force_local || kl >= nZnT) {
    return;
  }
  const std::size_t idx_con =
      (static_cast<std::size_t>(config) * ns_con_local + jF) * nZnT +
      static_cast<std::size_t>(kl);
  const std::size_t idx_force =
      (static_cast<std::size_t>(config) * ns_force_local + jF) * nZnT +
      static_cast<std::size_t>(kl);
  const double gc = gCon[idx_con];
  const double brcon = (rCon[idx_con] - rCon0[idx_con]) * gc;
  const double bzcon = (zCon[idx_con] - zCon0[idx_con]) * gc;
  const double sF = sqrtSF[jF + nsMinF_to_nsMinF1];
  brmn_e[idx_force] += brcon;
  bzmn_e[idx_force] += bzcon;
  brmn_o[idx_force] += brcon * sF;
  bzmn_o[idx_force] += bzcon * sF;
  const double frce = ruFull[idx_con] * gc;
  const double fzce = zuFull[idx_con] * gc;
  frcon_e[idx_force] = frce;
  fzcon_e[idx_force] = fzce;
  frcon_o[idx_force] = frce * sF;
  fzcon_o[idx_force] = fzce * sF;
}

__global__ void k_compute_bco(
    int n_config, int ns_h, int nZnT, bool lthreed,
    const double* __restrict__ guu, const double* __restrict__ guv,
    const double* __restrict__ gvv, const double* __restrict__ bsupu,
    const double* __restrict__ bsupv, double* __restrict__ bsubu,
    double* __restrict__ bsubv,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jH_local = static_cast<int>(blockIdx.y);
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jH_local >= ns_h || kl >= nZnT) {
    return;
  }
  const std::size_t i =
      (static_cast<std::size_t>(config) * ns_h + jH_local) * nZnT +
      static_cast<std::size_t>(kl);
  const double bsupu_v = bsupu[i];
  const double bsupv_v = bsupv[i];
  if (lthreed) {
    bsubu[i] = guu[i] * bsupu_v + guv[i] * bsupv_v;
    bsubv[i] = guv[i] * bsupu_v + gvv[i] * bsupv_v;
  } else {
    bsubu[i] = guu[i] * bsupu_v;
    bsubv[i] = gvv[i] * bsupv_v;
  }
}

__global__ void k_apply_m1_preconditioner(
    int n_config, int ns_local, int ns_force_local, int mpol, int ntor,
    const double* __restrict__ ard, const double* __restrict__ brd,
    const double* __restrict__ azd, const double* __restrict__ bzd,
    double* __restrict__ frss, double* __restrict__ fzcs,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF_local = static_cast<int>(blockIdx.y);
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_local >= ns_force_local || n > ntor) {
    return;
  }
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_local * mpol * (ntor + 1);
  const std::size_t cfg_pmat =
      static_cast<std::size_t>(config) * ns_force_local * 2;
  const std::size_t ard_idx =
      cfg_pmat + static_cast<std::size_t>(jF_local * 2 + 1);
  const double a_r = ard[ard_idx];
  const double b_r = brd[ard_idx];
  const double a_z = azd[ard_idx];
  const double b_z = bzd[ard_idx];
  const double denom = a_r + b_r + a_z + b_z;
  if (denom == 0.0) {
    return;
  }
  const std::size_t idx_mn =
      cfg_spec +
      static_cast<std::size_t>(((jF_local * mpol + 1) * (ntor + 1)) + n);
  frss[idx_mn] *= (a_r + b_r) / denom;
  fzcs[idx_mn] *= (a_z + b_z) / denom;
}

__global__ void k_apply_lambda_preconditioner(
    int n_config, int ns_local, int ns_con_local, int mpol, int ntor,
    bool lthreed, const double* __restrict__ lambdaPreconditioner,
    double* __restrict__ flsc, double* __restrict__ flcs,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int z_idx = static_cast<int>(blockIdx.z);
  const int config = z_idx / ns_con_local;
  const int jF_local = z_idx - config * ns_con_local;
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int m = static_cast<int>(blockIdx.y);
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_local >= ns_con_local || m >= mpol || n > ntor) {
    return;
  }
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_local * mpol * (ntor + 1);
  const std::size_t cfg_lp =
      static_cast<std::size_t>(config) * ns_con_local * mpol * (ntor + 1);
  const std::size_t local_mn =
      static_cast<std::size_t>(((jF_local * mpol + m) * (ntor + 1)) + n);
  const double scale = lambdaPreconditioner[cfg_lp + local_mn];
  const std::size_t idx_mn = cfg_spec + local_mn;
  flsc[idx_mn] *= scale;
  if (lthreed) {
    flcs[idx_mn] *= scale;
  }
}

__global__ void k_rz_transpose_in(
    int n_config, int ns_local, int ns_force_local, int mpol, int ntor,
    int ns_total, int num_basis, int nsMinF, bool lthreed,
    const double* __restrict__ frcc, const double* __restrict__ frss,
    const double* __restrict__ fzsc, const double* __restrict__ fzcs,
    double* __restrict__ cR, double* __restrict__ cZ,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int mnsize = mpol * (ntor + 1);
  const int mn = static_cast<int>(blockIdx.y);
  const int jF = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (mn >= mnsize || jF >= ns_total) {
    return;
  }
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_local * mnsize;
  const std::size_t cfg_thomas =
      static_cast<std::size_t>(config) * mnsize * num_basis * ns_total;
  const int jF_local = jF - nsMinF;
  const std::size_t idx_b0 =
      cfg_thomas +
      static_cast<std::size_t>((mn * num_basis + 0) * ns_total + jF);
  if (jF_local < 0 || jF_local >= ns_force_local) {
    cR[idx_b0] = 0.0;
    cZ[idx_b0] = 0.0;
    if (lthreed) {
      const std::size_t idx_b1 =
          cfg_thomas +
          static_cast<std::size_t>((mn * num_basis + 1) * ns_total + jF);
      cR[idx_b1] = 0.0;
      cZ[idx_b1] = 0.0;
    }
    return;
  }
  const std::size_t idx_spec =
      cfg_spec + static_cast<std::size_t>(jF_local * mnsize + mn);
  cR[idx_b0] = frcc[idx_spec];
  cZ[idx_b0] = fzsc[idx_spec];
  if (lthreed) {
    const std::size_t idx_b1 =
        cfg_thomas +
        static_cast<std::size_t>((mn * num_basis + 1) * ns_total + jF);
    cR[idx_b1] = frss[idx_spec];
    cZ[idx_b1] = fzcs[idx_spec];
  }
}

__global__ void k_rz_transpose_out(
    int n_config, int ns_local, int ns_force_local, int mpol, int ntor,
    int ns_total, int num_basis, int nsMinF, bool lthreed,
    const double* __restrict__ cR, const double* __restrict__ cZ,
    double* __restrict__ frcc, double* __restrict__ frss,
    double* __restrict__ fzsc, double* __restrict__ fzcs,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int mnsize = mpol * (ntor + 1);
  const int mn = static_cast<int>(blockIdx.y);
  const int jF_local = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (mn >= mnsize || jF_local >= ns_force_local) {
    return;
  }
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_local * mnsize;
  const std::size_t cfg_thomas =
      static_cast<std::size_t>(config) * mnsize * num_basis * ns_total;
  const int jF = jF_local + nsMinF;
  const std::size_t idx_spec =
      cfg_spec + static_cast<std::size_t>(jF_local * mnsize + mn);
  frcc[idx_spec] = cR[cfg_thomas + static_cast<std::size_t>(
                                       (mn * num_basis + 0) * ns_total + jF)];
  fzsc[idx_spec] = cZ[cfg_thomas + static_cast<std::size_t>(
                                       (mn * num_basis + 0) * ns_total + jF)];
  if (lthreed) {
    frss[idx_spec] = cR[cfg_thomas + static_cast<std::size_t>(
                                         (mn * num_basis + 1) * ns_total + jF)];
    fzcs[idx_spec] = cZ[cfg_thomas + static_cast<std::size_t>(
                                         (mn * num_basis + 1) * ns_total + jF)];
  }
}

__global__ void k_dealias_fwd(
    int n_config, int ns_force_local, int ns_con_local, int mpol, int ntor,
    int nZeta, int nThetaReduced, int nThetaEff, int nnyq2_plus_1,
    const double* __restrict__ gConEff, const double* __restrict__ tcon,
    const double* __restrict__ sinmui, const double* __restrict__ cosmui,
    const double* __restrict__ cosnv, const double* __restrict__ sinnv,
    double* __restrict__ gsc, double* __restrict__ gcs,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int z_idx = static_cast<int>(blockIdx.z);
  const int config = z_idx / ns_force_local;
  const int jF = z_idx - config * ns_force_local;
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int m = static_cast<int>(blockIdx.y);
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF >= ns_force_local || m >= mpol || n > ntor) {
    return;
  }
  const std::size_t cfg_con_g =
      static_cast<std::size_t>(config) * ns_con_local * nZeta * nThetaEff;
  const std::size_t cfg_tcon = static_cast<std::size_t>(config) * ns_con_local;
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_force_local * mpol * (ntor + 1);
  const std::size_t idx_mn =
      cfg_spec + static_cast<std::size_t>((jF * mpol + m) * (ntor + 1) + n);
  if (m == 0 || m >= mpol - 1) {
    gsc[idx_mn] = 0.0;
    gcs[idx_mn] = 0.0;
    return;
  }
  const double t = tcon[cfg_tcon + jF];
  double acc_sc = 0.0;
  double acc_cs = 0.0;
  for (int k = 0; k < nZeta; ++k) {
    double w0 = 0.0;
    double w1 = 0.0;
    for (int l = 0; l < nThetaReduced; ++l) {
      const double g =
          gConEff[cfg_con_g +
                  static_cast<std::size_t>((jF * nZeta + k) * nThetaEff + l)];
      const int bml = m * nThetaReduced + l;
      w0 += g * sinmui[bml];
      w1 += g * cosmui[bml];
    }
    const int kn = k * nnyq2_plus_1 + n;
    acc_sc += cosnv[kn] * w0;
    acc_cs += sinnv[kn] * w1;
  }
  gsc[idx_mn] = acc_sc * t;
  gcs[idx_mn] = acc_cs * t;
}

__global__ void k_dealias_inv(
    int n_config, int ns_force_local, int ns_con_local, int mpol, int ntor,
    int nZeta, int nThetaReduced, int nThetaEff, int nnyq2_plus_1,
    const double* __restrict__ gsc, const double* __restrict__ gcs,
    const double* __restrict__ sinmu, const double* __restrict__ cosmu,
    const double* __restrict__ cosnv, const double* __restrict__ sinnv,
    const double* __restrict__ faccon, double* __restrict__ m_gCon,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int z_idx = static_cast<int>(blockIdx.z);
  const int config = z_idx / ns_force_local;
  const int jF = z_idx - config * ns_force_local;
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int k = static_cast<int>(blockIdx.y);
  const int l = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF >= ns_force_local || k >= nZeta || l >= nThetaReduced) {
    return;
  }
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_force_local * mpol * (ntor + 1);
  const std::size_t cfg_grid =
      static_cast<std::size_t>(config) * ns_con_local * nZeta * nThetaEff;
  double acc = 0.0;
  for (int m = 1; m < mpol - 1; ++m) {
    const double fac = faccon[m];
    if (fac == 0.0) {
      continue;
    }
    double w0 = 0.0;
    double w1 = 0.0;
    const std::size_t idx_base =
        cfg_spec + static_cast<std::size_t>((jF * mpol + m) * (ntor + 1));
    for (int n = 0; n <= ntor; ++n) {
      const int kn = k * nnyq2_plus_1 + n;
      w0 += gsc[idx_base + static_cast<std::size_t>(n)] * cosnv[kn];
      w1 += gcs[idx_base + static_cast<std::size_t>(n)] * sinnv[kn];
    }
    const int bml = m * nThetaReduced + l;
    acc += fac * (w0 * sinmu[bml] + w1 * cosmu[bml]);
  }
  m_gCon[cfg_grid +
         static_cast<std::size_t>((jF * nZeta + k) * nThetaEff + l)] = acc;
}

__global__ void k_dealias_inv_packed(
    int n_config, int ns_force_local, int ns_con_local, int mpol, int ntor,
    int nZeta, int nThetaReduced, int nThetaEff, int nnyq2_plus_1,
    const double* __restrict__ gsc, const double* __restrict__ gcs,
    const double* __restrict__ sinmu, const double* __restrict__ cosmu,
    const double* __restrict__ cosnv, const double* __restrict__ sinnv,
    const double* __restrict__ faccon, double* __restrict__ m_gCon,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  int ks_per_warp = static_cast<int>(blockDim.x) / nThetaReduced;
  if (ks_per_warp < 1) {
    ks_per_warp = 1;
  }
  const int z_idx = static_cast<int>(blockIdx.z);
  const int config = z_idx / ns_force_local;
  const int jF = z_idx - config * ns_force_local;
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int kk = static_cast<int>(threadIdx.x) / nThetaReduced;
  const int l = static_cast<int>(threadIdx.x) - kk * nThetaReduced;
  const int k = static_cast<int>(blockIdx.y) * ks_per_warp + kk;
  if (jF >= ns_force_local || kk >= ks_per_warp || k >= nZeta ||
      l >= nThetaReduced) {
    return;
  }
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_force_local * mpol * (ntor + 1);
  const std::size_t cfg_grid =
      static_cast<std::size_t>(config) * ns_con_local * nZeta * nThetaEff;
  double acc = 0.0;
  for (int m = 1; m < mpol - 1; ++m) {
    const double fac = faccon[m];
    if (fac == 0.0) {
      continue;
    }
    double w0 = 0.0;
    double w1 = 0.0;
    const std::size_t idx_base =
        cfg_spec + static_cast<std::size_t>((jF * mpol + m) * (ntor + 1));
    for (int n = 0; n <= ntor; ++n) {
      const int kn = k * nnyq2_plus_1 + n;
      w0 += gsc[idx_base + static_cast<std::size_t>(n)] * cosnv[kn];
      w1 += gcs[idx_base + static_cast<std::size_t>(n)] * sinnv[kn];
    }
    const int bml = m * nThetaReduced + l;
    acc += fac * (w0 * sinmu[bml] + w1 * cosmu[bml]);
  }
  m_gCon[cfg_grid +
         static_cast<std::size_t>((jF * nZeta + k) * nThetaEff + l)] = acc;
}

__global__ void k_decompose_into(
    int n_config, int ns_dec_local, int ns_local, int mpol, int ntor,
    int nsMin_to_nsMinF1, bool lthreed, const double* __restrict__ scalxc,
    const double* __restrict__ phys_frcc, const double* __restrict__ phys_frss,
    const double* __restrict__ phys_fzsc, const double* __restrict__ phys_fzcs,
    const double* __restrict__ phys_flsc, const double* __restrict__ phys_flcs,
    double* __restrict__ dec_frcc, double* __restrict__ dec_frss,
    double* __restrict__ dec_fzsc, double* __restrict__ dec_fzcs,
    double* __restrict__ dec_flsc, double* __restrict__ dec_flcs,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int z_idx = static_cast<int>(blockIdx.z);
  const int config = z_idx / ns_dec_local;
  const int jF_dec = z_idx - config * ns_dec_local;
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int m = static_cast<int>(blockIdx.y);
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_dec >= ns_dec_local || m >= mpol || n > ntor) {
    return;
  }
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_local * mpol * (ntor + 1);
  const std::size_t idx =
      cfg_spec + static_cast<std::size_t>((jF_dec * mpol + m) * (ntor + 1) + n);
  const double scal = scalxc[(jF_dec + nsMin_to_nsMinF1) * 2 + (m & 1)];
  dec_frcc[idx] = phys_frcc[idx] * scal;
  dec_fzsc[idx] = phys_fzsc[idx] * scal;
  dec_flsc[idx] = phys_flsc[idx] * scal;
  if (lthreed) {
    dec_frss[idx] = phys_frss[idx] * scal;
    dec_fzcs[idx] = phys_fzcs[idx] * scal;
    dec_flcs[idx] = phys_flcs[idx] * scal;
  }
}

__global__ void k_m1_constraint(
    int n_config, int ns_local, int ns_force_local, int mpol, int ntor,
    double scalingFactor, double sigma, double* __restrict__ dec_frss,
    double* __restrict__ dec_fzcs,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF_force = static_cast<int>(blockIdx.y);
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_force >= ns_force_local || n > ntor) {
    return;
  }
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_local * mpol * (ntor + 1);
  const std::size_t idx =
      cfg_spec +
      static_cast<std::size_t>((jF_force * mpol + 1) * (ntor + 1) + n);
  const double old_rss = dec_frss[idx];
  const double old_zcs = dec_fzcs[idx];
  dec_frss[idx] = (old_rss + sigma * old_zcs) * scalingFactor;
  dec_fzcs[idx] = (sigma * old_rss - old_zcs) * scalingFactor;
}

__global__ void k_m1_constraint_gated(
    int n_config, int ns_local, int ns_force_local, int mpol, int ntor,
    double scalingFactor, double sigma,
    const std::uint8_t* __restrict__ zero_flags, int zero_all,
    double* __restrict__ dec_frss, double* __restrict__ dec_fzcs,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int jF_force = static_cast<int>(blockIdx.y);
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (jF_force >= ns_force_local || n > ntor) {
    return;
  }
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_local * mpol * (ntor + 1);
  const std::size_t idx =
      cfg_spec +
      static_cast<std::size_t>((jF_force * mpol + 1) * (ntor + 1) + n);
  const double old_rss = dec_frss[idx];
  const double old_zcs = dec_fzcs[idx];
  dec_frss[idx] = (old_rss + sigma * old_zcs) * scalingFactor;
  const bool zeroed =
      (zero_flags != nullptr) ? (zero_flags[config] != 0) : (zero_all != 0);
  dec_fzcs[idx] = zeroed ? 0.0 : (sigma * old_rss - old_zcs) * scalingFactor;
}

__global__ void k_mask_geometry_above(
    int n_config, std::size_t cfg_stride, int ns_count, int mpol, int ntor,
    int mpol_geometry, int ntor_geometry, int lthreed, double* __restrict__ rcc,
    double* __restrict__ rss, double* __restrict__ zsc,
    double* __restrict__ zcs,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int j = static_cast<int>(blockIdx.y);
  const int idx_mn = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (j >= ns_count || idx_mn >= mpol * (ntor + 1)) {
    return;
  }
  const int m = idx_mn / (ntor + 1);
  const int n = idx_mn - m * (ntor + 1);
  if (m < mpol_geometry && n <= ntor_geometry) {
    return;
  }
  const std::size_t idx = static_cast<std::size_t>(config) * cfg_stride +
                          static_cast<std::size_t>(j) * mpol * (ntor + 1) +
                          idx_mn;
  rcc[idx] = 0.0;
  zsc[idx] = 0.0;
  if (lthreed != 0) {
    rss[idx] = 0.0;
    zcs[idx] = 0.0;
  }
}

__global__ void k_pres_final_reduce(
    int n_config, int ns_h, double deltaS, double adiabaticIndex,
    const double* __restrict__ thermal_partial,
    const double* __restrict__ magnetic_partial,
    double* __restrict__ scalars_out,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.x);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const std::size_t cfg_prof = static_cast<std::size_t>(config) * ns_h;
  __shared__ double s_t[256];
  __shared__ double s_m[256];
  double acc_t = 0.0;
  double acc_m = 0.0;
  const int tid = static_cast<int>(threadIdx.x);
  for (int jH = tid; jH < ns_h; jH += static_cast<int>(blockDim.x)) {
    acc_t += thermal_partial[cfg_prof + jH];
    acc_m += magnetic_partial[cfg_prof + jH];
  }
  s_t[tid] = acc_t;
  s_m[tid] = acc_m;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0;
       stride >>= 1) {
    if (tid < stride) {
      s_t[tid] += s_t[tid + stride];
      s_m[tid] += s_m[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const double thermal = s_t[0] * deltaS;
    const double magnetic = fabs(s_m[0]) * deltaS;
    scalars_out[config * 3 + 0] = thermal;
    scalars_out[config * 3 + 1] = magnetic;
    scalars_out[config * 3 + 2] = magnetic + thermal / (adiabaticIndex - 1.0);
  }
}

__global__ void k_rz_norm_per_cfg(
    int n_config, int ns_local, int j_begin, int j_count, int mpol, int ntor,
    bool lthreed, const double* __restrict__ d_x_rcc,
    const double* __restrict__ d_x_rss, const double* __restrict__ d_x_zsc,
    const double* __restrict__ d_x_zcs, double* __restrict__ d_fnorm1,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int cfg = static_cast<int>(blockIdx.x);
  if (cfg >= n_config || threadIdx.x != 0) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[cfg] == 0) {
    return;
  }
  const std::size_t base =
      static_cast<std::size_t>(cfg) * ns_local * mpol * (ntor + 1);
  double norm2 = 0.0;
  for (int j = 0; j < j_count; ++j) {
    for (int m = 0; m < mpol; ++m) {
      for (int n = 0; n <= ntor; ++n) {
        const std::size_t idx =
            base +
            (static_cast<std::size_t>(j_begin + j) * mpol + m) * (ntor + 1) + n;
        if (n > 0 || m > 0) {
          norm2 += d_x_rcc[idx] * d_x_rcc[idx];
        }
        norm2 += d_x_zsc[idx] * d_x_zsc[idx];
        if (lthreed) {
          norm2 += d_x_rss[idx] * d_x_rss[idx];
          norm2 += d_x_zcs[idx] * d_x_zcs[idx];
        }
      }
    }
  }
  d_fnorm1[cfg] = 1.0 / norm2;
}

__global__ void k_force_norm_final_reduce(
    int n_config, int ns_h, const double* __restrict__ rz_partial,
    const double* __restrict__ l_partial, double* __restrict__ scalars_out,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.x);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const std::size_t cfg_prof = static_cast<std::size_t>(config) * ns_h;
  __shared__ double s_rz[256];
  __shared__ double s_l[256];
  double acc_rz = 0.0;
  double acc_l = 0.0;
  const int tid = static_cast<int>(threadIdx.x);
  for (int jH = tid; jH < ns_h; jH += static_cast<int>(blockDim.x)) {
    acc_rz += rz_partial[cfg_prof + jH];
    acc_l += l_partial[cfg_prof + jH];
  }
  s_rz[tid] = acc_rz;
  s_l[tid] = acc_l;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0;
       stride >>= 1) {
    if (tid < stride) {
      s_rz[tid] += s_rz[tid + stride];
      s_l[tid] += s_l[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    scalars_out[config * 2 + 0] = s_rz[0];
    scalars_out[config * 2 + 1] = s_l[0];
  }
}

__global__ void k_residuals_par_K(
    int n_config, int ns_local, int jLocal_max_rz, int jLocal_max_boundary,
    int jLocal_lcfs, int mpol, int ntor, bool lthreed, int n_partitions,
    const double* __restrict__ frcc, const double* __restrict__ frss,
    const double* __restrict__ fzsc, const double* __restrict__ fzcs,
    const double* __restrict__ flsc, const double* __restrict__ flcs,
    double* __restrict__ partials_out,
    const std::uint8_t* __restrict__ d_active_per_cfg, int jLocal_max_rz_edge,
    const std::uint8_t* __restrict__ edge_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  const int partition = static_cast<int>(blockIdx.x);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  if (edge_per_cfg != nullptr && edge_per_cfg[config] != 0) {
    jLocal_max_rz = jLocal_max_rz_edge;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int num_mn = mpol * (ntor + 1);
  const std::size_t cfg_spec =
      static_cast<std::size_t>(config) * ns_local * num_mn;
  const int total = jLocal_max_boundary * num_mn;
  const int per_part = (total + n_partitions - 1) / n_partitions;
  const int part_lo = partition * per_part;
  const int part_hi = (part_lo + per_part < total) ? part_lo + per_part : total;

  double acc_R = 0.0;
  double acc_Z = 0.0;
  double acc_L = 0.0;
  double acc_lcfs = 0.0;
  for (int i = part_lo + tid; i < part_hi; i += static_cast<int>(blockDim.x)) {
    const int jLocal = i / num_mn;
    const bool in_rz = (jLocal < jLocal_max_rz);
    const bool at_lcfs = (jLocal == jLocal_lcfs);
    const std::size_t cidx = cfg_spec + static_cast<std::size_t>(i);
    const double v_rcc = frcc[cidx];
    const double v_zsc = fzsc[cidx];
    if (in_rz) {
      acc_R += v_rcc * v_rcc;
      acc_Z += v_zsc * v_zsc;
    }
    if (at_lcfs) {
      acc_lcfs += v_rcc * v_rcc + v_zsc * v_zsc;
    }
    const double v_lsc = flsc[cidx];
    acc_L += v_lsc * v_lsc;
    if (lthreed) {
      const double v_rss = frss[cidx];
      const double v_zcs = fzcs[cidx];
      if (in_rz) {
        acc_R += v_rss * v_rss;
        acc_Z += v_zcs * v_zcs;
      }
      if (at_lcfs) {
        acc_lcfs += v_rss * v_rss + v_zcs * v_zcs;
      }
      const double v_lcs = flcs[cidx];
      acc_L += v_lcs * v_lcs;
    }
  }
  __shared__ double s_R[256];
  __shared__ double s_Z[256];
  __shared__ double s_L[256];
  __shared__ double s_lcfs[256];
  s_R[tid] = acc_R;
  s_Z[tid] = acc_Z;
  s_L[tid] = acc_L;
  s_lcfs[tid] = acc_lcfs;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0;
       stride >>= 1) {
    if (tid < stride) {
      s_R[tid] += s_R[tid + stride];
      s_Z[tid] += s_Z[tid + stride];
      s_L[tid] += s_L[tid + stride];
      s_lcfs[tid] += s_lcfs[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const std::size_t base =
        (static_cast<std::size_t>(config) * n_partitions + partition) *
        kResidualsScalars;
    partials_out[base + 0] = s_R[0];
    partials_out[base + 1] = s_Z[0];
    partials_out[base + 2] = s_L[0];
    partials_out[base + 3] = s_lcfs[0];
  }
}

__global__ void k_residuals_finalize_K(
    int n_config, int n_partitions, const double* __restrict__ partials_in,
    double* __restrict__ scalars_out,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.x);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  double v_R = 0.0;
  double v_Z = 0.0;
  double v_L = 0.0;
  double v_lcfs = 0.0;
  if (tid < n_partitions) {
    const std::size_t base =
        (static_cast<std::size_t>(config) * n_partitions + tid) *
        kResidualsScalars;
    v_R = partials_in[base + 0];
    v_Z = partials_in[base + 1];
    v_L = partials_in[base + 2];
    v_lcfs = partials_in[base + 3];
  }
  for (int delta = 16; delta > 0; delta >>= 1) {
    v_R += __shfl_xor_sync(0xffffffff, v_R, delta);
    v_Z += __shfl_xor_sync(0xffffffff, v_Z, delta);
    v_L += __shfl_xor_sync(0xffffffff, v_L, delta);
    v_lcfs += __shfl_xor_sync(0xffffffff, v_lcfs, delta);
  }
  if (tid == 0) {
    const std::size_t out =
        static_cast<std::size_t>(config) * kResidualsScalars;
    scalars_out[out + 0] = v_R;
    scalars_out[out + 1] = v_Z;
    scalars_out[out + 2] = v_L;
    scalars_out[out + 3] = v_lcfs;
  }
}

__global__ void k_tau_minmax(
    int n_config, int total, const double* __restrict__ tau,
    double* __restrict__ out2,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.x);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const std::size_t cfg = static_cast<std::size_t>(config) * total;
  __shared__ double s_min[256];
  __shared__ double s_max[256];
  double mn = 1.0e300;
  double mx = -1.0e300;
  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < total; i += static_cast<int>(blockDim.x)) {
    const double t = tau[cfg + static_cast<std::size_t>(i)];
    if (t < mn) {
      mn = t;
    }
    if (t > mx) {
      mx = t;
    }
  }
  s_min[tid] = mn;
  s_max[tid] = mx;
  __syncthreads();
  for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0;
       stride >>= 1) {
    if (tid < stride) {
      if (s_min[tid + stride] < s_min[tid]) {
        s_min[tid] = s_min[tid + stride];
      }
      if (s_max[tid + stride] > s_max[tid]) {
        s_max[tid] = s_max[tid + stride];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    out2[config * 2 + 0] = s_min[0];
    out2[config * 2 + 1] = s_max[0];
  }
}

__global__ void k_apply_rz_pcr(
    int n_config, int mnsize, int ns_total, int num_basis,
    const int* __restrict__ jMin, int jMax, const double* __restrict__ a_in,
    const double* __restrict__ d_in, const double* __restrict__ b_in,
    double* __restrict__ c_inout,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.y);
  if (config >= n_config) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int mn = static_cast<int>(blockIdx.x);
  if (mn >= mnsize) {
    return;
  }
  const int j0 = jMin[mn];
  const int N = jMax - j0;
  if (N <= 0) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t cfg_mat =
      static_cast<std::size_t>(config) * mnsize * ns_total;
  const std::size_t cfg_c =
      static_cast<std::size_t>(config) * mnsize * num_basis * ns_total;

  extern __shared__ double smem[];
  double* s_a = smem;
  double* s_d = smem + ns_total;
  double* s_b = smem + 2 * ns_total;
  double* s_c = smem + 3 * ns_total;

  if (tid < N) {
    const int gi = tid + j0;
    s_a[tid] = a_in[cfg_mat + static_cast<std::size_t>(mn * ns_total + gi)];
    s_d[tid] = d_in[cfg_mat + static_cast<std::size_t>(mn * ns_total + gi)];
    s_b[tid] = b_in[cfg_mat + static_cast<std::size_t>(mn * ns_total + gi)];
    for (int ib = 0; ib < num_basis; ++ib) {
      s_c[tid * 2 + ib] =
          c_inout[cfg_c + static_cast<std::size_t>(
                              (mn * num_basis + ib) * ns_total + gi)];
    }
  }
  __syncthreads();

  for (int k = 1; k < N; k <<= 1) {
    double a_new = 0.0;
    double d_new = 0.0;
    double b_new = 0.0;
    double c_new0 = 0.0;
    double c_new1 = 0.0;
    if (tid < N) {
      const int i_prev = tid - k;
      const int i_next = tid + k;
      const double alpha = (i_prev >= 0) ? -s_b[tid] / s_d[i_prev] : 0.0;
      const double beta = (i_next < N) ? -s_a[tid] / s_d[i_next] : 0.0;
      d_new = s_d[tid];
      if (i_prev >= 0) {
        d_new += alpha * s_a[i_prev];
      }
      if (i_next < N) {
        d_new += beta * s_b[i_next];
      }
      b_new = (i_prev >= 0) ? alpha * s_b[i_prev] : 0.0;
      a_new = (i_next < N) ? beta * s_a[i_next] : 0.0;
      c_new0 = s_c[tid * 2 + 0];
      if (i_prev >= 0) {
        c_new0 += alpha * s_c[i_prev * 2 + 0];
      }
      if (i_next < N) {
        c_new0 += beta * s_c[i_next * 2 + 0];
      }
      if (num_basis == 2) {
        c_new1 = s_c[tid * 2 + 1];
        if (i_prev >= 0) {
          c_new1 += alpha * s_c[i_prev * 2 + 1];
        }
        if (i_next < N) {
          c_new1 += beta * s_c[i_next * 2 + 1];
        }
      }
    }
    __syncthreads();
    if (tid < N) {
      s_a[tid] = a_new;
      s_d[tid] = d_new;
      s_b[tid] = b_new;
      s_c[tid * 2 + 0] = c_new0;
      if (num_basis == 2) {
        s_c[tid * 2 + 1] = c_new1;
      }
    }
    __syncthreads();
  }

  if (tid < N) {
    const int gi = tid + j0;
    for (int ib = 0; ib < num_basis; ++ib) {
      c_inout[cfg_c +
              static_cast<std::size_t>((mn * num_basis + ib) * ns_total + gi)] =
          s_c[tid * 2 + ib] / s_d[tid];
    }
  }
}

__global__ void k_apply_rz_thomas_block(
    int n_config, int mnsize, int ns_total, int num_basis,
    const int* __restrict__ jMin, int jMax, const double* __restrict__ a_in,
    const double* __restrict__ d_in, const double* __restrict__ b_in,
    double* __restrict__ c_inout,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int row = static_cast<int>(blockIdx.x);
  const int config = row / mnsize;
  const int mn = row - config * mnsize;
  if (config >= n_config || mn >= mnsize) {
    return;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }
  const int j0 = jMin[mn];
  if (jMax - j0 <= 0) {
    return;
  }
  const std::size_t r0 =
      (static_cast<std::size_t>(config) * mnsize + mn) * ns_total;
  const std::size_t cfg_c =
      static_cast<std::size_t>(config) * mnsize * num_basis * ns_total;
  extern __shared__ double s_aloc[];

  for (int j = j0 + static_cast<int>(threadIdx.x); j < jMax;
       j += static_cast<int>(blockDim.x)) {
    s_aloc[j] = a_in[r0 + static_cast<std::size_t>(j)];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    s_aloc[j0] /= d_in[r0 + static_cast<std::size_t>(j0)];
    for (int j = j0 + 1; j < jMax - 1; ++j) {
      const double denominator =
          d_in[r0 + static_cast<std::size_t>(j)] -
          s_aloc[j - 1] * b_in[r0 + static_cast<std::size_t>(j)];
      s_aloc[j] /= denominator;
    }
  }
  __syncthreads();

  const int ib = static_cast<int>(threadIdx.x);
  if (ib < num_basis) {
    double* c = c_inout + cfg_c +
                static_cast<std::size_t>(mn * num_basis + ib) * ns_total;
    c[j0] /= d_in[r0 + static_cast<std::size_t>(j0)];
    for (int j = j0 + 1; j < jMax; ++j) {
      const double denominator =
          d_in[r0 + static_cast<std::size_t>(j)] -
          s_aloc[j - 1] * b_in[r0 + static_cast<std::size_t>(j)];
      c[j] = (c[j] - c[j - 1] * b_in[r0 + static_cast<std::size_t>(j)]) /
             denominator;
    }
    for (int j = jMax - 2; j >= j0; --j) {
      c[j] -= s_aloc[j] * c[j + 1];
    }
  }
}

__global__ void k_assemble_rz_preconditioner(
    int n_config, int ns_h, int mpol, int ntor, int nfp, int ns_total,
    int ns_force_local, int nsMinF, int nsMinH, int nsMaxH, int jMax,
    int lcfs_owning, double edge_pedestal, double mult_fact_zc00,
    const double* __restrict__ d_arm, const double* __restrict__ d_brm,
    const double* __restrict__ d_azm, const double* __restrict__ d_bzm,
    const double* __restrict__ d_ard, const double* __restrict__ d_brd,
    const double* __restrict__ d_azd, const double* __restrict__ d_bzd,
    const double* __restrict__ d_cxd, double* __restrict__ d_aR,
    double* __restrict__ d_dR, double* __restrict__ d_bR,
    double* __restrict__ d_aZ, double* __restrict__ d_dZ,
    double* __restrict__ d_bZ, int* __restrict__ d_jMin,
    const std::uint8_t* __restrict__ d_active_per_cfg) {
  const int config = static_cast<int>(blockIdx.z);
  const int mnsize = mpol * (ntor + 1);
  const int mn = static_cast<int>(blockIdx.x);
  const int jF = static_cast<int>(blockIdx.y * blockDim.x + threadIdx.x);
  if (config >= n_config || mn >= mnsize || jF >= ns_total) {
    return;
  }

  const int m = mn / (ntor + 1);
  const int n = mn % (ntor + 1);
  const int m_parity = m & 1;
  const int jMin_value = (m > 0) ? 1 : 0;

  if (config == 0 && jF == 0) {
    d_jMin[mn] = jMin_value;
  }
  if (d_active_per_cfg != nullptr && d_active_per_cfg[config] == 0) {
    return;
  }

  const std::size_t cfg_half_prof = static_cast<std::size_t>(config) * ns_h * 2;
  const std::size_t cfg_force_prof =
      static_cast<std::size_t>(config) * ns_force_local * 2;
  const std::size_t cfg_cxd = static_cast<std::size_t>(config) * ns_force_local;
  const std::size_t cfg_mat =
      static_cast<std::size_t>(config) * mnsize * ns_total;

  const std::size_t out_idx =
      cfg_mat + static_cast<std::size_t>(mn * ns_total + jF);
  const int nsMaxF = nsMinF + ns_force_local;
  const int jF_upper = (nsMaxF < jMax) ? nsMaxF : jMax;
  const bool in_range = (jF >= nsMinF) && (jF < jF_upper);

  if (!in_range || jF < jMin_value) {
    d_aR[out_idx] = 0.0;
    d_aZ[out_idx] = 0.0;
    d_dR[out_idx] = 0.0;
    d_dZ[out_idx] = 0.0;
    d_bR[out_idx] = 0.0;
    d_bZ[out_idx] = 0.0;
    return;
  }

  const std::size_t jF_local = static_cast<std::size_t>(jF - nsMinF);

  double a_R = 0.0;
  double a_Z = 0.0;
  if (jF < nsMaxH) {
    const int jH_o = jF - nsMinH;
    a_R = -(d_arm[cfg_half_prof + jH_o * 2 + m_parity] +
            d_brm[cfg_half_prof + jH_o * 2 + m_parity] * m * m);
    a_Z = -(d_azm[cfg_half_prof + jH_o * 2 + m_parity] +
            d_bzm[cfg_half_prof + jH_o * 2 + m_parity] * m * m);
  }

  double d_R = -(d_ard[cfg_force_prof + jF_local * 2 + m_parity] +
                 d_brd[cfg_force_prof + jF_local * 2 + m_parity] * m * m +
                 d_cxd[cfg_cxd + jF_local] * n * nfp * n * nfp);
  double d_Z = -(d_azd[cfg_force_prof + jF_local * 2 + m_parity] +
                 d_bzd[cfg_force_prof + jF_local * 2 + m_parity] * m * m +
                 d_cxd[cfg_cxd + jF_local] * n * nfp * n * nfp);

  double b_R = 0.0;
  double b_Z = 0.0;
  if (jF > 0) {
    const int jH_i = jF - 1 - nsMinH;
    b_R = -(d_arm[cfg_half_prof + jH_i * 2 + m_parity] +
            d_brm[cfg_half_prof + jH_i * 2 + m_parity] * m * m);
    b_Z = -(d_azm[cfg_half_prof + jH_i * 2 + m_parity] +
            d_bzm[cfg_half_prof + jH_i * 2 + m_parity] * m * m);
  }

  if (jF == 1 && m == 1) {
    d_R += b_R;
    d_Z += b_Z;
  }

  if (lcfs_owning != 0 && jF == ns_total - 1) {
    const double pedestal_mult =
        (m <= 1) ? (1.0 + edge_pedestal) : (1.0 + 2.0 * edge_pedestal);
    d_R *= pedestal_mult;
    d_Z *= pedestal_mult;
    if (m == 0 && n == 0) {
      d_Z *= (1.0 - mult_fact_zc00) / (1.0 + edge_pedestal);
    }
  }

  d_aR[out_idx] = a_R;
  d_aZ[out_idx] = a_Z;
  d_dR[out_idx] = d_R;
  d_dZ[out_idx] = d_Z;
  d_bR[out_idx] = b_R;
  d_bZ[out_idx] = b_Z;
}

}  // namespace vmecpp
