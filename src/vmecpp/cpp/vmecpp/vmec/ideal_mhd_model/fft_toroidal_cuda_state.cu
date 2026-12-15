// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#include "vmecpp/vmec/ideal_mhd_model/fft_toroidal_cuda_common.cuh"

namespace vmecpp {

long long CudaBudgetRawBytes(long long n_cfg, long long ns, long long mpol,
                             long long ntor, long long nZeta,
                             long long nThetaEff) {
  const long long mn = mpol * (ntor + 1);
  const long long spec = ns * mn;
  const long long nZnT = nZeta * nThetaEff;
  const long long full = ns * nZnT;
  const long long half = std::max(0LL, ns - 1) * nZnT;
  const long long nhalf = nZeta / 2 + 1;
  const long long fft = 12 * ns * mpol * (2 * nhalf + nZeta);
  const long long doubles_per_cfg =
      55 * spec + 44 * full + 15 * half + 2 * fft + 64 * ns;
  return std::max(1LL, n_cfg) * doubles_per_cfg *
         static_cast<long long>(sizeof(double));
}

CudaToroidalState& State() {
  thread_local CudaToroidalState state;
  return state;
}

int GetNConfigMaxCuda() { return State().n_config_run; }

const std::vector<double>& GetResidualsPerCfgCacheInvar() {
  return State().residuals_invar_cache;
}

const std::vector<double>& GetResidualsPerCfgCachePrecd() {
  return State().residuals_precd_cache;
}

const std::vector<double>& GetFnormScalarsPerCfgCache() {
  return State().fnorm_scalars_cache;
}

const std::vector<double>& GetJacMinmaxPerCfgCache() {
  return State().jac_minmax_cache;
}

const std::vector<double>& GetPressureScalarsPerCfgCache() {
  return State().pressure_scalars_cache;
}

const std::vector<double>& GetPlasmaVolumePerCfgCache() {
  return State().plasma_volume_cache;
}

const std::vector<double>& GetFnorm1PerCfgCache() {
  return State().fnorm1_per_cfg_cache;
}

const std::vector<double>& GetLamscalePerCfgCuda() {
  return State().batch_lamscale;
}

void ResetCudaStateForNewVmecRun(int ns_max, int n_config, bool distinct) {
  State().ResetForNewVmecRun(ns_max, std::max(1, n_config), distinct);
}

void ClearPtsXInitializedCuda() { State().pts_x_initialized = false; }

void ReleaseCudaWorkspace() { State().ReleaseAll(/*shutting_down=*/false); }

void SetBatchStagingCuda(const double* inputs, const double* dec_x, int n_cfg,
                         int ns, int mpol, int ntor) {
  auto& S = State();
  const std::size_t total = static_cast<std::size_t>(6) * n_cfg * ns * mpol *
                            static_cast<std::size_t>(ntor + 1);
  S.batch_inputs_mem.assign(inputs, inputs + total);
  S.batch_dec_x_mem.assign(dec_x, dec_x + total);
  S.batch_mem_shape = {n_cfg, ns, mpol, ntor};
}

void ClearBatchStagingCuda() {
  auto& S = State();
  S.batch_inputs_mem.clear();
  S.batch_inputs_mem.shrink_to_fit();
  S.batch_dec_x_mem.clear();
  S.batch_dec_x_mem.shrink_to_fit();
  S.batch_mem_shape = {0, 0, 0, 0};
}

void SetBatchProfilesCuda(int n_cfg, int ns_h, int ns_f, const double* phipF,
                          const double* phipH, const double* currH,
                          const double* iotaH, const double* massH,
                          const double* lamscale) {
  auto& S = State();
  S.batch_phipF.assign(phipF, phipF + static_cast<std::size_t>(n_cfg) * ns_f);
  S.batch_phipH.assign(phipH, phipH + static_cast<std::size_t>(n_cfg) * ns_h);
  S.batch_currH.assign(currH, currH + static_cast<std::size_t>(n_cfg) * ns_h);
  S.batch_iotaH.assign(iotaH, iotaH + static_cast<std::size_t>(n_cfg) * ns_h);
  S.batch_massH.assign(massH, massH + static_cast<std::size_t>(n_cfg) * ns_h);
  if (lamscale != nullptr) {
    S.batch_lamscale.assign(lamscale, lamscale + n_cfg);
  } else {
    S.batch_lamscale.clear();
  }
  S.batch_prof_ncfg = n_cfg;
  S.batch_prof_nsh = ns_h;
  S.batch_prof_nsf = ns_f;
  S.lamscale_staged = false;
}

void ClearBatchProfilesCuda() {
  auto& S = State();
  S.batch_phipF.clear();
  S.batch_phipF.shrink_to_fit();
  S.batch_phipH.clear();
  S.batch_phipH.shrink_to_fit();
  S.batch_currH.clear();
  S.batch_currH.shrink_to_fit();
  S.batch_iotaH.clear();
  S.batch_iotaH.shrink_to_fit();
  S.batch_massH.clear();
  S.batch_massH.shrink_to_fit();
  S.batch_lamscale.clear();
  S.batch_lamscale.shrink_to_fit();
  S.batch_prof_ncfg = 0;
  S.batch_prof_nsh = 0;
  S.batch_prof_nsf = 0;
  S.lamscale_staged = false;
}

bool GetBatchOutputSpectraCuda(std::vector<double>* m_out, int* m_n_cfg,
                               int* m_ns, int* m_mpol, int* m_ntor) {
  const auto& S = State();
  if (S.batch_outputs_mem.empty()) {
    return false;
  }
  if (m_out != nullptr) {
    *m_out = S.batch_outputs_mem;
  }
  if (m_n_cfg != nullptr) {
    *m_n_cfg = S.batch_outputs_shape[0];
  }
  if (m_ns != nullptr) {
    *m_ns = S.batch_outputs_shape[1];
  }
  if (m_mpol != nullptr) {
    *m_mpol = S.batch_outputs_shape[2];
  }
  if (m_ntor != nullptr) {
    *m_ntor = S.batch_outputs_shape[3];
  }
  return true;
}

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

void FlushPressureScalarsToHost(double& m_thermal_out, double& m_magnetic_out,
                                double& m_mhd_out, bool sync_stream) {
  auto& S = State();
  if (sync_stream && S.stream != nullptr) {
    CudaCheck(cudaStreamSynchronize(S.stream), "pressure scalars stream sync");
  }
  S.CommitPressureScalarsIfSynced();
  if (S.pressure_scalars_cache.size() >= 3) {
    m_thermal_out = S.pressure_scalars_cache[0];
    m_magnetic_out = S.pressure_scalars_cache[1];
    m_mhd_out = S.pressure_scalars_cache[2];
  }
}

namespace {
constexpr int kGraphWarmupCalls = 2;
}  // namespace

bool BeginUpdateSegment2GraphOrReplay(bool bypass_graph) {
  auto& S = State();
  if (S.stream == nullptr || bypass_graph) {
    if (S.seg2_warmup_calls < kGraphWarmupCalls && S.stream != nullptr) {
      S.seg2_warmup_calls += 1;
    }
    return false;
  }
  if (S.seg2_graph_captured) {
    CudaCheck(cudaGraphLaunch(S.seg2_graph_exec, S.stream),
              "seg2 graph launch (replay)");
    S.pressure_scalars_pending = true;
    return true;
  }
  if (S.seg2_warmup_calls < kGraphWarmupCalls) {
    S.seg2_warmup_calls += 1;
    return false;
  }
  CudaCheck(cudaStreamBeginCapture(S.stream, cudaStreamCaptureModeThreadLocal),
            "begin capture seg2 graph");
  S.seg2_in_capture = true;
  return false;
}

void EndUpdateSegment2GraphOrLaunch() {
  auto& S = State();
  if (S.stream == nullptr || !S.seg2_in_capture) {
    return;
  }
  CudaCheck(cudaStreamEndCapture(S.stream, &S.seg2_graph),
            "end capture seg2 graph");
  CudaCheck(cudaGraphInstantiate(&S.seg2_graph_exec, S.seg2_graph, 0),
            "graph instantiate seg2");
  S.seg2_graph_captured = true;
  S.seg2_in_capture = false;
  CudaCheck(cudaGraphLaunch(S.seg2_graph_exec, S.stream),
            "seg2 graph launch (first)");
  S.pressure_scalars_pending = true;
}

bool BeginUpdateSegment3GraphOrReplay(bool bypass_graph, bool vacuum_active) {
  auto& S = State();
  if (S.stream == nullptr) {
    return false;
  }
  const int key =
      (vacuum_active ? 1 : 0) | ((S.bufs.d_rbsq && S.rbsq_staged) ? 2 : 0);
  if (S.seg3_graph_captured && S.seg3_capture_key != key) {
    if (S.seg3_graph_exec != nullptr) {
      cudaGraphExecDestroy(S.seg3_graph_exec);
      S.seg3_graph_exec = nullptr;
    }
    if (S.seg3_graph != nullptr) {
      cudaGraphDestroy(S.seg3_graph);
      S.seg3_graph = nullptr;
    }
    S.seg3_graph_captured = false;
    S.seg3_warmup_calls = 0;
    S.seg3_capture_key = -1;
  }
  if (bypass_graph) {
    if (S.seg3_warmup_calls < kGraphWarmupCalls) {
      S.seg3_warmup_calls += 1;
    }
    return false;
  }
  if (S.seg3_graph_captured) {
    CudaCheck(cudaGraphLaunch(S.seg3_graph_exec, S.stream),
              "seg3 graph launch (replay)");
    return true;
  }
  if (S.seg3_warmup_calls < kGraphWarmupCalls) {
    S.seg3_warmup_calls += 1;
    return false;
  }
  S.seg3_pending_key = key;
  CudaCheck(cudaStreamBeginCapture(S.stream, cudaStreamCaptureModeThreadLocal),
            "begin capture seg3 graph");
  S.seg3_in_capture = true;
  return false;
}

void EndUpdateSegment3GraphOrLaunch() {
  auto& S = State();
  if (S.stream == nullptr || !S.seg3_in_capture) {
    return;
  }
  CudaCheck(cudaStreamEndCapture(S.stream, &S.seg3_graph),
            "end capture seg3 graph");
  CudaCheck(cudaGraphInstantiate(&S.seg3_graph_exec, S.seg3_graph, 0),
            "graph instantiate seg3");
  S.seg3_graph_captured = true;
  S.seg3_capture_key = S.seg3_pending_key;
  S.seg3_in_capture = false;
  CudaCheck(cudaGraphLaunch(S.seg3_graph_exec, S.stream),
            "seg3 graph launch (first)");
}

bool BeginUpdateSegment4GraphOrReplay(bool bypass_graph, int jMax) {
  auto& S = State();
  if (S.stream == nullptr) {
    return false;
  }
  if (S.seg4_graph_captured && jMax != S.seg4_last_jMax) {
    if (S.seg4_graph_exec != nullptr) {
      cudaGraphExecDestroy(S.seg4_graph_exec);
      S.seg4_graph_exec = nullptr;
    }
    if (S.seg4_graph != nullptr) {
      cudaGraphDestroy(S.seg4_graph);
      S.seg4_graph = nullptr;
    }
    S.seg4_graph_captured = false;
    S.seg4_warmup_calls = 0;
  }
  S.seg4_last_jMax = jMax;
  if (bypass_graph) {
    if (S.seg4_warmup_calls < kGraphWarmupCalls) {
      S.seg4_warmup_calls += 1;
    }
    return false;
  }
  if (S.seg4_graph_captured) {
    CudaCheck(cudaGraphLaunch(S.seg4_graph_exec, S.stream),
              "seg4 graph launch (replay)");
    return true;
  }
  if (S.seg4_warmup_calls < kGraphWarmupCalls) {
    S.seg4_warmup_calls += 1;
    return false;
  }
  CudaCheck(cudaStreamBeginCapture(S.stream, cudaStreamCaptureModeThreadLocal),
            "begin capture seg4 graph");
  S.seg4_in_capture = true;
  return false;
}

void EndUpdateSegment4GraphOrLaunch() {
  auto& S = State();
  if (S.stream == nullptr || !S.seg4_in_capture) {
    return;
  }
  CudaCheck(cudaStreamEndCapture(S.stream, &S.seg4_graph),
            "end capture seg4 graph");
  CudaCheck(cudaGraphInstantiate(&S.seg4_graph_exec, S.seg4_graph, 0),
            "graph instantiate seg4");
  S.seg4_graph_captured = true;
  S.seg4_in_capture = false;
  CudaCheck(cudaGraphLaunch(S.seg4_graph_exec, S.stream),
            "seg4 graph launch (first)");
}

}  // namespace vmecpp
