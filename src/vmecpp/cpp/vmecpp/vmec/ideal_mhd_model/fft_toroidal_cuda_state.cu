// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#include "vmecpp/vmec/ideal_mhd_model/fft_toroidal_cuda_common.cuh"

namespace vmecpp {

long long CudaBudgetRawBytes(long long ns, long long mpol, long long ntor,
                             long long nZeta, long long nThetaEff) {
  const long long mn = mpol * (ntor + 1);
  const long long spec = ns * mn;
  const long long nZnT = nZeta * nThetaEff;
  const long long full = ns * nZnT;
  const long long half = std::max(0LL, ns - 1) * nZnT;
  const long long nhalf = nZeta / 2 + 1;
  const long long fft = 12 * ns * mpol * (2 * nhalf + nZeta);
  const long long doubles_needed =
      49 * spec + 44 * full + 15 * half + 2 * fft + 64 * ns;
  return doubles_needed * static_cast<long long>(sizeof(double));
}

CudaToroidalState& State() {
  thread_local CudaToroidalState state;
  return state;
}

void ResetCudaStateForNewVmecRun(int ns_max) {
  State().ResetForNewVmecRun(ns_max);
}

void ClearPtsXInitializedCuda() { State().pts_x_initialized = false; }

void ReleaseCudaWorkspace() { State().ReleaseAll(/*shutting_down=*/false); }

void FlushFwdGeomScalarsToHost(double* m_r1_e, double* m_r1_o, double* m_z1_e) {
  auto& S = State();
  if (!S.fwd_geom_pending) {
    return;
  }
  const int outer_idx = S.fwd_geom_outer_idx;
  const int inner_idx = S.fwd_geom_inner_idx;
  const double* h = S.bufs.h_geom_scalars.data();
  m_r1_e[outer_idx] = h[0];
  m_r1_o[outer_idx] = h[1];
  m_r1_e[inner_idx] = h[2];
  m_r1_o[inner_idx] = h[3];
  m_r1_e[0] = h[4];
  m_z1_e[0] = h[5];
  S.fwd_geom_pending = false;
}

}  // namespace vmecpp
