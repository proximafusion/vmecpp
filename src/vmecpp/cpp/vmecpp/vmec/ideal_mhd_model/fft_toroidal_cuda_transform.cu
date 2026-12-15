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

  if (S.ns_local_cached != ns_local || S.ns_con_local_cached != ns_con_local ||
      S.mpol_cached != mpol || S.ntor_cached != ntor ||
      S.nhalf_cached != nhalf || S.nZeta_cached != nZeta ||
      S.nThetaReduced_cached != nThetaReduced ||
      S.nThetaEff_cached != nThetaEff) {
    S.Reshape(ns_local, ns_con_local, mpol, ntor, nhalf, nZeta, nThetaReduced,
              nThetaEff);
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
  double* h = S.bufs.h_specs_pinned.data();

  if (!S.specs_populated_from_device) {
    const std::array<const double*, 6> src = {
        physical_x.rmncc.data(), physical_x.rmnss.data(),
        physical_x.zmnsc.data(), physical_x.zmncs.data(),
        physical_x.lmnsc.data(), physical_x.lmncs.data()};
    for (int sp = 0; sp < 6; ++sp) {
      const bool absent_2d = !s.lthreed && (sp == 1 || sp == 3 || sp == 5);
      double* dst = h + static_cast<std::size_t>(sp) * one_spec_elems;
      if (absent_2d) {
        std::memset(dst, 0, one_spec_bytes);
      } else {
        std::memcpy(dst, src[sp], one_spec_bytes);
      }
    }
  }

  std::memcpy(h + 6 * one_spec_elems, xmpq.data(), sizeof(double) * mpol);
  std::memcpy(h + 6 * one_spec_elems + mpol, rp.sqrtSF.data(),
              sizeof(double) * ns_local);

  if (S.specs_populated_from_device) {
    const std::size_t spec_elems = 6 * one_spec_elems;
    const std::size_t tail_bytes = sizeof(double) * (mpol + ns_local);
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

  constexpr int kFillTpb = 256;
  const dim3 fill_blocks((kBatch * nhalf + kFillTpb - 1) / kFillTpb, mpol,
                         ns_local);
  k_fill_spectra<<<fill_blocks, kFillTpb, 0, st>>>(
      ns_local, mpol, ntor, nhalf, nfp, r.nsMinF1, S.d_rmncc, S.d_rmnss,
      S.d_zmnsc, S.d_zmncs, S.d_lmnsc, S.d_lmncs, S.bufs.d_nscale.data(),
      S.bufs.d_X.data());
  CudaCheck(cudaGetLastError(), "k_fill_spectra launch");

  if (nZeta == 1) {
    const int total_batches = ns_local * mpol * kBatch;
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
    const int z_blocks = (ns_local + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const dim3 scatter_blocks((nThetaReduced + 31) / 32, nZeta, z_blocks);
    const dim3 scatter_tpb(32, kWarpsPerBlock, 1);
    const std::size_t smem_bytes =
        sizeof(double) * kWarpsPerBlock * mpol * kBatch;
    k_scatter_main_and_con<<<scatter_blocks, scatter_tpb, smem_bytes, st>>>(
        ns_local, mpol, nZeta, nThetaReduced, nThetaEff, S.bufs.d_Y.data(),
        S.bufs.d_cosmu.data(), S.bufs.d_sinmu.data(), S.bufs.d_cosmum.data(),
        S.bufs.d_sinmum.data(), S.d_xmpq, S.d_sqrtSF, S.d_r1_e, S.d_r1_o,
        S.d_ru_e, S.d_ru_o, S.d_rv_e, S.d_rv_o, S.d_z1_e, S.d_z1_o, S.d_zu_e,
        S.d_zu_o, S.d_zv_e, S.d_zv_o, S.d_lu_e, S.d_lu_o, S.d_lv_e, S.d_lv_o,
        S.d_rCon, S.d_zCon);
    CudaCheck(cudaGetLastError(), "k_scatter_main_and_con launch");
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

  {
    constexpr int kTpb = 32;
    const dim3 b((nZeta + kTpb - 1) / kTpb, mpol * kBatch, ns_local);
    k_inverse_fill<<<b, kTpb, 0, st>>>(
        ns_local, mpol, nZeta, nThetaReduced, nThetaEff, s.lthreed,
        nsMinF_to_nsMinF1, ns_force_local, ns_con_local, S.d_xmpq,
        S.bufs.d_cosmui.data(), S.bufs.d_sinmui.data(), S.bufs.d_cosmumi.data(),
        S.bufs.d_sinmumi.data(), S.bufs.d_armn_e.data(), S.bufs.d_armn_o.data(),
        S.bufs.d_azmn_e.data(), S.bufs.d_azmn_o.data(), S.bufs.d_brmn_e.data(),
        S.bufs.d_brmn_o.data(), S.bufs.d_bzmn_e.data(), S.bufs.d_bzmn_o.data(),
        S.bufs.d_blmn_e.data(), S.bufs.d_blmn_o.data(), S.bufs.d_crmn_e.data(),
        S.bufs.d_crmn_o.data(), S.bufs.d_czmn_e.data(), S.bufs.d_czmn_o.data(),
        S.bufs.d_clmn_e.data(), S.bufs.d_clmn_o.data(), S.bufs.d_frcon_e.data(),
        S.bufs.d_frcon_o.data(), S.bufs.d_fzcon_e.data(),
        S.bufs.d_fzcon_o.data(), S.bufs.d_Y.data());
    CudaCheck(cudaGetLastError(), "k_inverse_fill launch");
  }

  if (nZeta == 1) {
    const int total_batches = ns_local * mpol * kBatch;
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
    const dim3 b((ntor + kTpb) / kTpb, mpol, ns_local);
    k_inverse_scatter<<<b, kTpb, 0, st>>>(
        ns_local, mpol, ntor, nhalf, nfp, s.lthreed, rp.nsMinF1, jMaxRZ_local,
        jMinL_local, S.bufs.d_X.data(), S.bufs.d_nscale.data(),
        S.bufs.d_frcc.data(), S.bufs.d_frss.data(), S.bufs.d_fzsc.data(),
        S.bufs.d_fzcs.data(), S.bufs.d_flsc.data(), S.bufs.d_flcs.data());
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
  const dim3 b((nZnT + kTpb - 1) / kTpb, ns_con_local, 1);
  k_compute_ru_zu_full<<<b, kTpb, 0, S.stream>>>(
      ns_con_local, nZnT, nsMinF_to_nsMinF1, S.d_ru_e, S.d_ru_o, S.d_zu_e,
      S.d_zu_o, S.d_sqrtSF, S.bufs.d_ruFull.data(), S.bufs.d_zuFull.data());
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
  double* rcc = nullptr;
  double* rss = nullptr;
  double* zsc = nullptr;
  double* zcs = nullptr;
  if (forces) {
    ns_count =
        (r.nsMaxF1 == fc.ns) ? (fc.ns - r.nsMinF) : (r.nsMaxF - r.nsMinF);
    rcc = S.bufs.d_decomposed_frcc.data();
    rss = S.bufs.d_decomposed_frss.data();
    zsc = S.bufs.d_decomposed_fzsc.data();
    zcs = S.bufs.d_decomposed_fzcs.data();
  } else {
    if (!S.pts_x_initialized || S.pts_x_size <= 0) {
      return;
    }
    ns_count = S.pts_x_size / modes;
    rcc = S.bufs.d_pts_x_rcc.data();
    rss = S.bufs.d_pts_x_rss.data();
    zsc = S.bufs.d_pts_x_zsc.data();
    zcs = S.bufs.d_pts_x_zcs.data();
  }
  if (ns_count <= 0 || rcc == nullptr || zsc == nullptr) {
    return;
  }
  constexpr int kTpb = 64;
  const dim3 b((modes + kTpb - 1) / kTpb, ns_count, 1);
  k_mask_geometry_above<<<b, kTpb, 0, S.stream>>>(
      ns_count, s.mpol, s.ntor, s.mpolGeometry, s.ntorGeometry,
      s.lthreed ? 1 : 0, rcc, rss, zsc, zcs);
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
  const int scalxc_len = static_cast<int>(scalxc.size());
  if (ns_dec_local <= 0) {
    return;
  }
  cudaStream_t st = S.stream;

  S.EnsureDecomposedForcesBuffers(ns_dec_local, mpol, ntor);
  S.EnsureScalxcBuffer(scalxc_len);

  if (!S.scalxc_staged) {
    CudaCheck(cudaMemcpyAsync(S.bufs.d_scalxc.data(), scalxc.data(),
                              sizeof(double) * scalxc_len,
                              cudaMemcpyHostToDevice, st),
              "h2d scalxc");
    S.scalxc_staged = true;
  }

  const int nsMin_to_nsMinF1 = r.nsMinF - r.nsMinF1;
  {
    constexpr int kTpb = 16;
    const dim3 b((ntor + 1 + kTpb - 1) / kTpb, mpol, ns_dec_local);
    k_decompose_into<<<b, kTpb, 0, st>>>(
        ns_dec_local, mpol, ntor, nsMin_to_nsMinF1, s.lthreed,
        S.bufs.d_scalxc.data(), S.bufs.d_frcc.data(), S.bufs.d_frss.data(),
        S.bufs.d_fzsc.data(), S.bufs.d_fzcs.data(), S.bufs.d_flsc.data(),
        S.bufs.d_flcs.data(), S.bufs.d_decomposed_frcc.data(),
        S.bufs.d_decomposed_frss.data(), S.bufs.d_decomposed_fzsc.data(),
        S.bufs.d_decomposed_fzcs.data(), S.bufs.d_decomposed_flsc.data(),
        S.bufs.d_decomposed_flcs.data());
    CudaCheck(cudaGetLastError(), "k_decompose_into launch");
  }

  if (s.lthreed && ns_force_local > 0) {
    const int zero_z =
        (always_fix_m1_gauge || fc.fsqz < 1.0e-6 || iter2 < 2) ? 1 : 0;
    constexpr int kTpb = 32;
    const dim3 b((ntor + 1 + kTpb - 1) / kTpb, ns_force_local, 1);
    const double sigma = -static_cast<double>(sign_of_jacobian);
    k_m1_constraint_gated<<<b, kTpb, 0, st>>>(
        ns_force_local, mpol, ntor, m1ScalingFactor, sigma, zero_z,
        S.bufs.d_decomposed_frss.data(), S.bufs.d_decomposed_fzcs.data());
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
  const dim3 b((s.ntor + 1 + kTpb - 1) / kTpb, ns_force_local, 1);
  k_apply_m1_preconditioner<<<b, kTpb, 0, S.stream>>>(
      ns_force_local, s.mpol, s.ntor, S.bufs.d_pmat_ard.data(),
      S.bufs.d_pmat_brd.data(), S.bufs.d_pmat_azd.data(),
      S.bufs.d_pmat_bzd.data(), S.bufs.d_decomposed_frss.data(),
      S.bufs.d_decomposed_fzcs.data());
  CudaCheck(cudaGetLastError(), "k_apply_m1_preconditioner launch");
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
  const int scalxc_len = static_cast<int>(scalxc.size());
  cudaStream_t st = S.stream;
  S.EnsurePTSBuffers(ns_con_local, ns_local, mpol, ntor);
  S.EnsureScalxcBuffer(scalxc_len);

  if (!S.scalxc_staged) {
    CudaCheck(cudaMemcpyAsync(S.bufs.d_scalxc.data(), scalxc.data(),
                              sizeof(double) * scalxc_len,
                              cudaMemcpyHostToDevice, st),
              "h2d scalxc");
    S.scalxc_staged = true;
  }

  if (!S.pts_x_initialized) {
    const std::size_t x_bytes =
        sizeof(double) * static_cast<std::size_t>(ns_local) * mpol * (ntor + 1);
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

  {
    constexpr int kTpb = 16;
    const dim3 b((ntor + 1 + kTpb - 1) / kTpb, mpol, ns_local);
    k_decompose_into<<<b, kTpb, 0, st>>>(
        ns_local, mpol, ntor, /*nsMin_to_nsMinF1=*/0, s.lthreed,
        S.bufs.d_scalxc.data(), S.bufs.d_pts_x_rcc.data(),
        S.bufs.d_pts_x_rss.data(), S.bufs.d_pts_x_zsc.data(),
        S.bufs.d_pts_x_zcs.data(), S.bufs.d_pts_x_lsc.data(),
        S.bufs.d_pts_x_lcs.data(), S.d_rmncc, S.d_rmnss, S.d_zmnsc, S.d_zmncs,
        S.d_lmnsc, S.d_lmncs);
    CudaCheck(cudaGetLastError(), "k_decompose_into recompose launch");
  }

  if (s.lthreed) {
    constexpr int kTpb = 32;
    const dim3 b((ntor + 1 + kTpb - 1) / kTpb, ns_local, 1);
    k_m1_constraint<<<b, kTpb, 0, st>>>(
        ns_local, mpol, ntor, /*scalingFactor=*/1.0,
        -static_cast<double>(sign_of_jacobian), S.d_rmnss, S.d_zmncs);
    CudaCheck(cudaGetLastError(), "k_m1_constraint recompose launch");
  }

  if (r.nsMinF1 == 0) {
    constexpr int kTpb = 16;
    const dim3 b((ntor + 1 + kTpb - 1) / kTpb, 1, 1);
    k_extrapolate_towards_axis<<<b, kTpb, 0, st>>>(
        ns_local, mpol, ntor, s.lthreed, S.d_rmncc, S.d_rmnss, S.d_zmnsc,
        S.d_zmncs, S.d_lmnsc, S.d_lmncs);
    CudaCheck(cudaGetLastError(), "k_extrapolate_towards_axis launch");
  }

  S.specs_populated_from_device = true;
}

}  // namespace vmecpp
