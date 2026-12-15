// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#ifndef VMECPP_VMEC_IDEAL_MHD_MODEL_FFT_TOROIDAL_CUDA_COMMON_CUH_
#define VMECPP_VMEC_IDEAL_MHD_MODEL_FFT_TOROIDAL_CUDA_COMMON_CUH_

#include "vmecpp/vmec/ideal_mhd_model/fft_toroidal_cuda.h"

#ifdef VMECPP_USE_CUDA

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vmecpp {

enum Slot {
  kRmkcc = 0,
  kRmkss = 1,
  kRmkccN = 2,
  kRmkssN = 3,
  kZmksc = 4,
  kZmkcs = 5,
  kZmkscN = 6,
  kZmkcsN = 7,
  kLmksc = 8,
  kLmkcs = 9,
  kLmkscN = 10,
  kLmkcsN = 11,
};
constexpr int kBatch = 12;
constexpr int kResidualsScalars = 4;

inline void CudaCheck(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::array<char, 256> msg{};
    std::snprintf(msg.data(), msg.size(),
                  "[fft_toroidal_cuda] CUDA error at %s: %s", what,
                  cudaGetErrorString(err));
    throw std::runtime_error(msg.data());
  }
}

inline void CufftCheck(cufftResult res, const char* what) {
  if (res != CUFFT_SUCCESS) {
    std::array<char, 256> msg{};
    std::snprintf(msg.data(), msg.size(),
                  "[fft_toroidal_cuda] cuFFT error at %s: %d", what,
                  static_cast<int>(res));
    throw std::runtime_error(msg.data());
  }
}

// RAII device buffer that grows monotonically across multigrid stages and
// releases its allocation on destruction.
template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        capacity_(std::exchange(other.capacity_, 0)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Release(/*shutting_down=*/false);
      ptr_ = std::exchange(other.ptr_, nullptr);
      capacity_ = std::exchange(other.capacity_, 0);
    }
    return *this;
  }

  ~DeviceBuffer() { Release(/*shutting_down=*/true); }

  bool Ensure(std::size_t count, const char* what) {
    if (count <= capacity_) {
      return false;
    }
    if (ptr_ != nullptr) {
      CudaCheck(cudaFree(ptr_), what);
      ptr_ = nullptr;
      capacity_ = 0;
    }
    CudaCheck(cudaMalloc(&ptr_, count * sizeof(T)), what);
    capacity_ = count;
    return true;
  }

  bool EnsureZeroed(std::size_t count, cudaStream_t stream, bool zero_always,
                    const char* what) {
    const bool grew = Ensure(count, what);
    if ((grew || zero_always) && count > 0) {
      CudaCheck(cudaMemsetAsync(ptr_, 0, count * sizeof(T), stream), what);
    }
    return grew;
  }

  void Release(bool shutting_down) noexcept {
    if (ptr_ != nullptr) {
      const cudaError_t err = cudaFree(ptr_);
      if (!shutting_down && err != cudaSuccess &&
          err != cudaErrorCudartUnloading) {
        cudaGetLastError();
      }
      ptr_ = nullptr;
      capacity_ = 0;
    }
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t capacity() const noexcept { return capacity_; }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }

 private:
  T* ptr_ = nullptr;
  std::size_t capacity_ = 0;
};

// RAII page-locked host buffer paired with DeviceBuffer.
template <typename T>
class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;

  PinnedBuffer(PinnedBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        capacity_(std::exchange(other.capacity_, 0)) {}

  PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
    if (this != &other) {
      Release(/*shutting_down=*/false);
      ptr_ = std::exchange(other.ptr_, nullptr);
      capacity_ = std::exchange(other.capacity_, 0);
    }
    return *this;
  }

  ~PinnedBuffer() { Release(/*shutting_down=*/true); }

  bool Ensure(std::size_t count, const char* what) {
    if (count <= capacity_) {
      return false;
    }
    if (ptr_ != nullptr) {
      CudaCheck(cudaFreeHost(ptr_), what);
      ptr_ = nullptr;
      capacity_ = 0;
    }
    CudaCheck(cudaMallocHost(&ptr_, count * sizeof(T)), what);
    capacity_ = count;
    return true;
  }

  void Release(bool shutting_down) noexcept {
    if (ptr_ != nullptr) {
      const cudaError_t err = cudaFreeHost(ptr_);
      if (!shutting_down && err != cudaSuccess &&
          err != cudaErrorCudartUnloading) {
        cudaGetLastError();
      }
      ptr_ = nullptr;
      capacity_ = 0;
    }
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t capacity() const noexcept { return capacity_; }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }

 private:
  T* ptr_ = nullptr;
  std::size_t capacity_ = 0;
};

long long CudaBudgetRawBytes(long long ns, long long mpol, long long ntor,
                             long long nZeta, long long nThetaEff);

struct CudaBuffers {
  DeviceBuffer<double> d_specs_block;
  PinnedBuffer<double> h_specs_pinned;

  DeviceBuffer<double> d_nscale;
  DeviceBuffer<double> d_cosmu;
  DeviceBuffer<double> d_sinmu;
  DeviceBuffer<double> d_cosmum;
  DeviceBuffer<double> d_sinmum;
  DeviceBuffer<double> d_cosmui;
  DeviceBuffer<double> d_sinmui;
  DeviceBuffer<double> d_cosmumi;
  DeviceBuffer<double> d_sinmumi;

  DeviceBuffer<double> d_frcc;
  DeviceBuffer<double> d_frss;
  DeviceBuffer<double> d_fzsc;
  DeviceBuffer<double> d_fzcs;
  DeviceBuffer<double> d_flsc;
  DeviceBuffer<double> d_flcs;

  DeviceBuffer<cufftDoubleComplex> d_X;
  DeviceBuffer<double> d_Y;

  DeviceBuffer<double> d_outputs_block;
  DeviceBuffer<double> d_geom_scalars;
  PinnedBuffer<double> h_geom_scalars;

  DeviceBuffer<double> d_r12;
  DeviceBuffer<double> d_ru12;
  DeviceBuffer<double> d_zu12;
  DeviceBuffer<double> d_rs;
  DeviceBuffer<double> d_zs;
  DeviceBuffer<double> d_tau;
  DeviceBuffer<double> d_sqrtSH;

  DeviceBuffer<double> d_gsqrt;
  DeviceBuffer<double> d_guu;
  DeviceBuffer<double> d_guv;
  DeviceBuffer<double> d_gvv;

  DeviceBuffer<double> d_wInt;
  DeviceBuffer<double> d_dVdsH;

  DeviceBuffer<double> d_bsubu;
  DeviceBuffer<double> d_bsubv;

  DeviceBuffer<double> d_bucoH;
  DeviceBuffer<double> d_bvcoH;
  DeviceBuffer<double> d_jcurvF;
  DeviceBuffer<double> d_jcuruF;
  DeviceBuffer<double> d_presgradF;
  DeviceBuffer<double> d_dVdsF;
  DeviceBuffer<double> d_equiF;
  DeviceBuffer<double> d_presH;
  DeviceBuffer<double> d_chipF;
  DeviceBuffer<double> d_phipF;

  DeviceBuffer<double> d_rCon0;
  DeviceBuffer<double> d_zCon0;

  DeviceBuffer<double> d_bsupu;
  DeviceBuffer<double> d_bsupv;
  DeviceBuffer<double> d_chipH;
  DeviceBuffer<double> d_iotaH;
  DeviceBuffer<double> d_iotaF;
  DeviceBuffer<double> d_phipH;
  DeviceBuffer<double> d_currH;
  DeviceBuffer<double> d_iotaH_in;
  DeviceBuffer<double> d_jvPlasma;
  DeviceBuffer<double> d_avg_guu_gsqrt;

  DeviceBuffer<double> d_massH;
  DeviceBuffer<double> d_totalPressure;
  DeviceBuffer<double> d_thermal_partial;
  DeviceBuffer<double> d_magnetic_partial;

  DeviceBuffer<double> d_radialBlending;
  DeviceBuffer<double> d_blmn_e;
  DeviceBuffer<double> d_blmn_o;
  DeviceBuffer<double> d_clmn_e;
  DeviceBuffer<double> d_clmn_o;

  DeviceBuffer<double> d_forceNormRZ_partial;
  DeviceBuffer<double> d_forceNormL_partial;

  DeviceBuffer<double> d_bLambda;
  DeviceBuffer<double> d_dLambda;
  DeviceBuffer<double> d_cLambda;
  DeviceBuffer<double> d_lambdaPreconditioner;
  DeviceBuffer<double> d_lambda_b_half;
  DeviceBuffer<double> d_lambda_m0_c;
  DeviceBuffer<double> d_lambda_m0_a;

  DeviceBuffer<double> d_ax_scratch;
  DeviceBuffer<double> d_bx_scratch;
  DeviceBuffer<double> d_cx_scratch;
  DeviceBuffer<double> d_pm_sm;
  DeviceBuffer<double> d_pm_sp;
  DeviceBuffer<double> d_pm_axm;
  DeviceBuffer<double> d_pm_axd;
  DeviceBuffer<double> d_pm_bxm;
  DeviceBuffer<double> d_pm_bxd;
  DeviceBuffer<double> d_pm_cxd;

  DeviceBuffer<double> d_pmat_arm;
  DeviceBuffer<double> d_pmat_brm;
  DeviceBuffer<double> d_pmat_ard;
  DeviceBuffer<double> d_pmat_brd;
  DeviceBuffer<double> d_pmat_azm;
  DeviceBuffer<double> d_pmat_bzm;
  DeviceBuffer<double> d_pmat_azd;
  DeviceBuffer<double> d_pmat_bzd;
  DeviceBuffer<double> d_pmat_cxd;

  DeviceBuffer<double> d_tcon;
  DeviceBuffer<double> d_ruFull;
  DeviceBuffer<double> d_zuFull;
  DeviceBuffer<double> d_rbsq;
  DeviceBuffer<double> d_gConEff;
  DeviceBuffer<double> d_gCon;
  DeviceBuffer<double> d_frcon_e;
  DeviceBuffer<double> d_frcon_o;
  DeviceBuffer<double> d_fzcon_e;
  DeviceBuffer<double> d_fzcon_o;

  DeviceBuffer<double> d_dealias_gsc;
  DeviceBuffer<double> d_dealias_gcs;
  DeviceBuffer<double> d_dealias_faccon;
  DeviceBuffer<double> d_dealias_cosnv;
  DeviceBuffer<double> d_dealias_sinnv;

  DeviceBuffer<double> d_decomposed_frcc;
  DeviceBuffer<double> d_decomposed_frss;
  DeviceBuffer<double> d_decomposed_fzsc;
  DeviceBuffer<double> d_decomposed_fzcs;
  DeviceBuffer<double> d_decomposed_flsc;
  DeviceBuffer<double> d_decomposed_flcs;
  DeviceBuffer<double> d_scalxc;

  DeviceBuffer<double> d_pts_v_rcc;
  DeviceBuffer<double> d_pts_v_rss;
  DeviceBuffer<double> d_pts_v_zsc;
  DeviceBuffer<double> d_pts_v_zcs;
  DeviceBuffer<double> d_pts_v_lsc;
  DeviceBuffer<double> d_pts_v_lcs;

  DeviceBuffer<double> d_pts_x_rcc;
  DeviceBuffer<double> d_pts_x_rss;
  DeviceBuffer<double> d_pts_x_zsc;
  DeviceBuffer<double> d_pts_x_zcs;
  DeviceBuffer<double> d_pts_x_lsc;
  DeviceBuffer<double> d_pts_x_lcs;

  DeviceBuffer<double> d_pts_x_backup_rcc;
  DeviceBuffer<double> d_pts_x_backup_rss;
  DeviceBuffer<double> d_pts_x_backup_zsc;
  DeviceBuffer<double> d_pts_x_backup_zcs;
  DeviceBuffer<double> d_pts_x_backup_lsc;
  DeviceBuffer<double> d_pts_x_backup_lcs;

  DeviceBuffer<double> d_pts_x_evaluated_rcc;
  DeviceBuffer<double> d_pts_x_evaluated_rss;
  DeviceBuffer<double> d_pts_x_evaluated_zsc;
  DeviceBuffer<double> d_pts_x_evaluated_zcs;
  DeviceBuffer<double> d_pts_x_evaluated_lsc;
  DeviceBuffer<double> d_pts_x_evaluated_lcs;

  DeviceBuffer<double> d_rz_aR;
  DeviceBuffer<double> d_rz_dR;
  DeviceBuffer<double> d_rz_bR;
  DeviceBuffer<double> d_rz_cR;
  DeviceBuffer<double> d_rz_aZ;
  DeviceBuffer<double> d_rz_dZ;
  DeviceBuffer<double> d_rz_bZ;
  DeviceBuffer<double> d_rz_cZ;
  DeviceBuffer<int> d_rz_jMin;

  DeviceBuffer<double> d_armn_e;
  DeviceBuffer<double> d_armn_o;
  DeviceBuffer<double> d_azmn_e;
  DeviceBuffer<double> d_azmn_o;
  DeviceBuffer<double> d_brmn_e;
  DeviceBuffer<double> d_brmn_o;
  DeviceBuffer<double> d_bzmn_e;
  DeviceBuffer<double> d_bzmn_o;
  DeviceBuffer<double> d_crmn_e;
  DeviceBuffer<double> d_crmn_o;
  DeviceBuffer<double> d_czmn_e;
  DeviceBuffer<double> d_czmn_o;

  DeviceBuffer<double> d_scalar;
  DeviceBuffer<double> d_pressure_scalars;
  DeviceBuffer<double> d_jac_minmax;
  DeviceBuffer<double> d_residuals_partial;
  DeviceBuffer<double> d_residuals_partials_K;
  DeviceBuffer<double> d_fnorm_scalars;
};

// Thread-local CUDA workspace owning one persistent stream, cuFFT plans, and
// monotonically grown device/pinned buffers for the calling thread.
struct CudaToroidalState {
  static constexpr int kResidualsKPartitions = 16;

  bool initialized = false;
  int active_device = -1;
  int max_optin_smem = -1;
  int ns_max_run = 0;

  int ns_local_cached = -1;
  int ns_con_local_cached = -1;
  int mpol_cached = -1;
  int ntor_cached = -1;
  int nhalf_cached = -1;
  int nThetaReduced_cached = -1;
  int nThetaEff_cached = -1;
  int nZeta_cached = -1;

  cudaStream_t stream = nullptr;
  cufftHandle cufft_plan = 0;
  cufftHandle cufft_plan_r2c = 0;

  CudaBuffers bufs;

  // Sub-pointers into bufs.d_specs_block for the current stage's ns_local.
  double* d_rmncc = nullptr;
  double* d_rmnss = nullptr;
  double* d_zmnsc = nullptr;
  double* d_zmncs = nullptr;
  double* d_lmnsc = nullptr;
  double* d_lmncs = nullptr;
  double* d_xmpq = nullptr;
  double* d_sqrtSF = nullptr;
  std::size_t specs_block_bytes = 0;

  // Sub-pointers into bufs.d_outputs_block for the current stage's ns_local.
  double* d_r1_e = nullptr;
  double* d_r1_o = nullptr;
  double* d_ru_e = nullptr;
  double* d_ru_o = nullptr;
  double* d_rv_e = nullptr;
  double* d_rv_o = nullptr;
  double* d_z1_e = nullptr;
  double* d_z1_o = nullptr;
  double* d_zu_e = nullptr;
  double* d_zu_o = nullptr;
  double* d_zv_e = nullptr;
  double* d_zv_o = nullptr;
  double* d_lu_e = nullptr;
  double* d_lu_o = nullptr;
  double* d_lv_e = nullptr;
  double* d_lv_o = nullptr;
  double* d_rCon = nullptr;
  double* d_zCon = nullptr;

  bool fwd_geom_pending = false;
  int fwd_geom_outer_idx = -1;
  int fwd_geom_inner_idx = -1;

  bool sqrtSH_staged = false;
  bool massH_staged = false;
  bool currH_staged = false;
  bool phipF_staged = false;
  bool phipH_staged = false;
  bool radialBlending_staged = false;
  bool pm_sm_staged = false;
  bool pm_sp_staged = false;
  bool scalxc_staged = false;
  bool dealias_faccon_staged = false;
  bool iotaH_seeded = false;

  int ns_h_cached = -1;
  int nZnT_cached = -1;
  int nThetaEff_for_wInt = -1;
  int rzcon0_ns_con_cached = -1;
  int rzcon0_nZnT_cached = -1;
  int lambda_precond_ns_con_cached = -1;
  int lambda_m0_stride_cached = -1;
  int lambda_m0_ns_cached = -1;
  int lambda_m0_ntor_cached = -1;
  int pmat_ns_h_cached = -1;
  int pmat_ns_force_local_cached = -1;
  int cm_ns_force_cached = -1;
  int cm_ns_con_cached = -1;
  int cm_nZnT_cached = -1;
  bool rbsq_staged = false;
  int dealias_nnyq2_plus_1_cached = -1;
  int decomposed_size_cached = -1;

  int pts_v_size = -1;
  int pts_x_size = -1;
  bool pts_v_initialized = false;
  bool pts_x_initialized = false;
  bool pts_x_backup_initialized = false;
  bool pts_x_evaluated_valid = false;
  bool specs_populated_from_device = false;

  int rz_mnsize_cached = -1;
  int rz_ns_total_cached = -1;
  int rz_num_basis_cached = -1;

  long long high_water_budget_bytes = 0;

  CudaToroidalState() = default;
  CudaToroidalState(const CudaToroidalState&) = delete;
  CudaToroidalState& operator=(const CudaToroidalState&) = delete;
  ~CudaToroidalState() { ReleaseAll(/*shutting_down=*/true); }

  void DestroyPlans() noexcept {
    if (cufft_plan != 0) {
      cufftDestroy(cufft_plan);
      cufft_plan = 0;
    }
    if (cufft_plan_r2c != 0) {
      cufftDestroy(cufft_plan_r2c);
      cufft_plan_r2c = 0;
    }
  }

  void ResetCachedShapes() noexcept {
    ns_local_cached = -1;
    ns_con_local_cached = -1;
    mpol_cached = -1;
    ntor_cached = -1;
    nhalf_cached = -1;
    nThetaReduced_cached = -1;
    nThetaEff_cached = -1;
    nZeta_cached = -1;
    d_rmncc = d_rmnss = d_zmnsc = d_zmncs = d_lmnsc = d_lmncs = nullptr;
    d_xmpq = d_sqrtSF = nullptr;
    specs_block_bytes = 0;
    d_r1_e = d_r1_o = d_ru_e = d_ru_o = d_rv_e = d_rv_o = nullptr;
    d_z1_e = d_z1_o = d_zu_e = d_zu_o = d_zv_e = d_zv_o = nullptr;
    d_lu_e = d_lu_o = d_lv_e = d_lv_o = nullptr;
    d_rCon = d_zCon = nullptr;
    fwd_geom_pending = false;
    sqrtSH_staged = false;
    massH_staged = false;
    currH_staged = false;
    phipF_staged = false;
    phipH_staged = false;
    radialBlending_staged = false;
    pm_sm_staged = false;
    pm_sp_staged = false;
    scalxc_staged = false;
    dealias_faccon_staged = false;
    iotaH_seeded = false;
    ns_h_cached = -1;
    nZnT_cached = -1;
    nThetaEff_for_wInt = -1;
    rzcon0_ns_con_cached = -1;
    rzcon0_nZnT_cached = -1;
    lambda_precond_ns_con_cached = -1;
    lambda_m0_stride_cached = -1;
    lambda_m0_ns_cached = -1;
    lambda_m0_ntor_cached = -1;
    pmat_ns_h_cached = -1;
    pmat_ns_force_local_cached = -1;
    cm_ns_force_cached = -1;
    cm_ns_con_cached = -1;
    cm_nZnT_cached = -1;
    rbsq_staged = false;
    dealias_nnyq2_plus_1_cached = -1;
    decomposed_size_cached = -1;
    pts_v_size = -1;
    pts_x_size = -1;
    pts_v_initialized = false;
    pts_x_initialized = false;
    pts_x_backup_initialized = false;
    pts_x_evaluated_valid = false;
    specs_populated_from_device = false;
    rz_mnsize_cached = -1;
    rz_ns_total_cached = -1;
    rz_num_basis_cached = -1;
  }

  void ReleaseAll(bool shutting_down) noexcept {
    if (!shutting_down) {
      DestroyPlans();
      if (stream != nullptr) {
        const cudaError_t err = cudaStreamDestroy(stream);
        if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
          cudaGetLastError();
        }
        stream = nullptr;
      }
      bufs = CudaBuffers{};
    } else {
      if (stream != nullptr) {
        const cudaError_t probe = cudaStreamQuery(stream);
        if (probe != cudaErrorCudartUnloading) {
          DestroyPlans();
          cudaStreamDestroy(stream);
        }
        stream = nullptr;
      }
    }
    ResetCachedShapes();
    high_water_budget_bytes = 0;
    initialized = false;
    active_device = -1;
    max_optin_smem = -1;
  }

  void EnsureInitialized() {
    int device_count = 0;
    CudaCheck(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device_count == 0) {
      throw std::runtime_error("[fft_toroidal_cuda] no CUDA device");
    }
    int current_device = 0;
    CudaCheck(cudaGetDevice(&current_device), "cudaGetDevice");
    if (initialized && active_device != current_device) {
      const int target_device = current_device;
      if (cudaSetDevice(active_device) == cudaSuccess) {
        ReleaseAll(/*shutting_down=*/false);
      }
      CudaCheck(cudaSetDevice(target_device), "cudaSetDevice");
    }
    if (!initialized) {
      active_device = current_device;
      max_optin_smem = -1;
      CudaCheck(cudaStreamCreate(&stream), "cudaStreamCreate");
      initialized = true;
    }
  }

  int MaxOptinSharedMemory() {
    EnsureInitialized();
    if (max_optin_smem < 0) {
      if (cudaDeviceGetAttribute(&max_optin_smem,
                                 cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                 active_device) != cudaSuccess) {
        max_optin_smem = 48 * 1024;
      }
    }
    return max_optin_smem;
  }

  int ReserveNs(int ns_current) const noexcept {
    return std::max(ns_current, ns_max_run);
  }

  // Reconfigures stage dimensions while reusing the persistent stream and any
  // device/pinned buffers whose capacity already covers the requested shape.
  void Reshape(int ns_local, int ns_con_local, int mpol, int ntor, int nhalf,
               int nZeta, int nThetaReduced, int nThetaEff) {
    EnsureInitialized();

    const int ns_alloc = ReserveNs(std::max(ns_local, ns_con_local));
    const long long target_budget =
        CudaBudgetRawBytes(ns_alloc, mpol, ntor, nZeta, nThetaEff);
    if (target_budget > high_water_budget_bytes &&
        high_water_budget_bytes > 0) {
      std::size_t free_sz = 0;
      std::size_t total_sz = 0;
      if (cudaMemGetInfo(&free_sz, &total_sz) == cudaSuccess &&
          static_cast<long long>(free_sz) < target_budget + (128LL << 20)) {
        DestroyPlans();
        bufs = CudaBuffers{};
        ResetCachedShapes();
        high_water_budget_bytes = 0;
      }
    }

    sqrtSH_staged = false;
    massH_staged = false;
    currH_staged = false;
    phipF_staged = false;
    phipH_staged = false;
    radialBlending_staged = false;
    pm_sm_staged = false;
    pm_sp_staged = false;
    scalxc_staged = false;
    dealias_faccon_staged = false;
    iotaH_seeded = false;
    rbsq_staged = false;
    fwd_geom_pending = false;

    ns_h_cached = -1;
    nZnT_cached = -1;
    nThetaEff_for_wInt = -1;
    dealias_nnyq2_plus_1_cached = -1;
    rzcon0_ns_con_cached = -1;
    rzcon0_nZnT_cached = -1;
    lambda_precond_ns_con_cached = -1;
    lambda_m0_stride_cached = -1;
    lambda_m0_ns_cached = -1;
    lambda_m0_ntor_cached = -1;
    pmat_ns_h_cached = -1;
    pmat_ns_force_local_cached = -1;
    cm_ns_force_cached = -1;
    cm_ns_con_cached = -1;
    cm_nZnT_cached = -1;
    decomposed_size_cached = -1;
    rz_mnsize_cached = -1;
    rz_ns_total_cached = -1;
    rz_num_basis_cached = -1;

    pts_v_size = -1;
    pts_x_size = -1;
    pts_v_initialized = false;
    pts_x_initialized = false;
    pts_x_backup_initialized = false;
    pts_x_evaluated_valid = false;
    specs_populated_from_device = false;

    const std::size_t alloc_spec_elems =
        static_cast<std::size_t>(ns_alloc) * mpol * (ntor + 1);
    const std::size_t alloc_specs_total =
        6 * alloc_spec_elems + static_cast<std::size_t>(mpol) + ns_alloc;
    bufs.d_specs_block.Ensure(alloc_specs_total, "alloc d_specs_block");
    bufs.h_specs_pinned.Ensure(alloc_specs_total, "alloc h_specs_pinned");

    const std::size_t one_spec_elems =
        static_cast<std::size_t>(ns_local) * mpol * (ntor + 1);
    specs_block_bytes =
        (6 * one_spec_elems + static_cast<std::size_t>(mpol) + ns_local) *
        sizeof(double);
    double* specs_base = bufs.d_specs_block.data();
    std::size_t off = 0;
    d_rmncc = specs_base + off;
    off += one_spec_elems;
    d_rmnss = specs_base + off;
    off += one_spec_elems;
    d_zmnsc = specs_base + off;
    off += one_spec_elems;
    d_zmncs = specs_base + off;
    off += one_spec_elems;
    d_lmnsc = specs_base + off;
    off += one_spec_elems;
    d_lmncs = specs_base + off;
    off += one_spec_elems;
    d_xmpq = specs_base + off;
    off += static_cast<std::size_t>(mpol);
    d_sqrtSF = specs_base + off;

    const std::size_t fft_x_alloc =
        static_cast<std::size_t>(ns_alloc) * mpol * kBatch * nhalf;
    const std::size_t fft_y_alloc =
        static_cast<std::size_t>(ns_alloc) * mpol * kBatch * nZeta;
    bufs.d_X.Ensure(fft_x_alloc, "alloc d_X");
    bufs.d_Y.Ensure(fft_y_alloc, "alloc d_Y");

    const std::size_t nZnT = static_cast<std::size_t>(nZeta) * nThetaEff;
    const std::size_t outputs_alloc =
        18 * static_cast<std::size_t>(ns_alloc) * nZnT;
    bufs.d_outputs_block.Ensure(outputs_alloc, "alloc d_outputs_block");
    bufs.d_geom_scalars.Ensure(6, "alloc d_geom_scalars");
    bufs.h_geom_scalars.Ensure(6, "alloc h_geom_scalars");

    const std::size_t main_elems = static_cast<std::size_t>(ns_local) * nZnT;
    const std::size_t con_elems = static_cast<std::size_t>(ns_con_local) * nZnT;
    double* out_base = bufs.d_outputs_block.data();
    off = 0;
    d_r1_e = out_base + off;
    off += main_elems;
    d_r1_o = out_base + off;
    off += main_elems;
    d_ru_e = out_base + off;
    off += main_elems;
    d_ru_o = out_base + off;
    off += main_elems;
    d_rv_e = out_base + off;
    off += main_elems;
    d_rv_o = out_base + off;
    off += main_elems;
    d_z1_e = out_base + off;
    off += main_elems;
    d_z1_o = out_base + off;
    off += main_elems;
    d_zu_e = out_base + off;
    off += main_elems;
    d_zu_o = out_base + off;
    off += main_elems;
    d_zv_e = out_base + off;
    off += main_elems;
    d_zv_o = out_base + off;
    off += main_elems;
    d_lu_e = out_base + off;
    off += main_elems;
    d_lu_o = out_base + off;
    off += main_elems;
    d_lv_e = out_base + off;
    off += main_elems;
    d_lv_o = out_base + off;
    off += main_elems;
    d_rCon = out_base + off;
    off += con_elems;
    d_zCon = out_base + off;

    DestroyPlans();
    if (nZeta > 1) {
      std::array<int, 1> n_dim = {nZeta};
      const int batch = ns_local * mpol * kBatch;
      CufftCheck(cufftPlanMany(&cufft_plan, 1, n_dim.data(), nullptr, 1, nhalf,
                               nullptr, 1, nZeta, CUFFT_Z2D, batch),
                 "cufftPlanMany Z2D");
      CufftCheck(cufftSetStream(cufft_plan, stream), "cufftSetStream Z2D");

      CufftCheck(cufftPlanMany(&cufft_plan_r2c, 1, n_dim.data(), nullptr, 1,
                               nZeta, nullptr, 1, nhalf, CUFFT_D2Z, batch),
                 "cufftPlanMany D2Z");
      CufftCheck(cufftSetStream(cufft_plan_r2c, stream), "cufftSetStream D2Z");
    }

    ns_local_cached = ns_local;
    ns_con_local_cached = ns_con_local;
    mpol_cached = mpol;
    ntor_cached = ntor;
    nhalf_cached = nhalf;
    nZeta_cached = nZeta;
    nThetaReduced_cached = nThetaReduced;
    nThetaEff_cached = nThetaEff;
    high_water_budget_bytes = std::max(high_water_budget_bytes, target_budget);
  }

  void StageBasis(int nhalf, int mpol, int nThetaReduced, const double* nscale,
                  const double* cosmu, const double* sinmu,
                  const double* cosmum, const double* sinmum) {
    const std::size_t pol_elems =
        static_cast<std::size_t>(mpol) * nThetaReduced;
    bufs.d_nscale.Ensure(nhalf, "alloc d_nscale");
    bufs.d_cosmu.Ensure(pol_elems, "alloc d_cosmu");
    bufs.d_sinmu.Ensure(pol_elems, "alloc d_sinmu");
    bufs.d_cosmum.Ensure(pol_elems, "alloc d_cosmum");
    bufs.d_sinmum.Ensure(pol_elems, "alloc d_sinmum");
    CudaCheck(
        cudaMemcpyAsync(bufs.d_nscale.data(), nscale, sizeof(double) * nhalf,
                        cudaMemcpyHostToDevice, stream),
        "h2d nscale");
    CudaCheck(
        cudaMemcpyAsync(bufs.d_cosmu.data(), cosmu, sizeof(double) * pol_elems,
                        cudaMemcpyHostToDevice, stream),
        "h2d cosmu");
    CudaCheck(
        cudaMemcpyAsync(bufs.d_sinmu.data(), sinmu, sizeof(double) * pol_elems,
                        cudaMemcpyHostToDevice, stream),
        "h2d sinmu");
    CudaCheck(cudaMemcpyAsync(bufs.d_cosmum.data(), cosmum,
                              sizeof(double) * pol_elems,
                              cudaMemcpyHostToDevice, stream),
              "h2d cosmum");
    CudaCheck(cudaMemcpyAsync(bufs.d_sinmum.data(), sinmum,
                              sizeof(double) * pol_elems,
                              cudaMemcpyHostToDevice, stream),
              "h2d sinmum");
  }

  void StageBasisI(int mpol, int nThetaReduced, const double* cosmui,
                   const double* sinmui, const double* cosmumi,
                   const double* sinmumi) {
    const std::size_t pol_elems =
        static_cast<std::size_t>(mpol) * nThetaReduced;
    bufs.d_cosmui.Ensure(pol_elems, "alloc d_cosmui");
    bufs.d_sinmui.Ensure(pol_elems, "alloc d_sinmui");
    bufs.d_cosmumi.Ensure(pol_elems, "alloc d_cosmumi");
    bufs.d_sinmumi.Ensure(pol_elems, "alloc d_sinmumi");
    CudaCheck(cudaMemcpyAsync(bufs.d_cosmui.data(), cosmui,
                              sizeof(double) * pol_elems,
                              cudaMemcpyHostToDevice, stream),
              "h2d cosmui");
    CudaCheck(cudaMemcpyAsync(bufs.d_sinmui.data(), sinmui,
                              sizeof(double) * pol_elems,
                              cudaMemcpyHostToDevice, stream),
              "h2d sinmui");
    CudaCheck(cudaMemcpyAsync(bufs.d_cosmumi.data(), cosmumi,
                              sizeof(double) * pol_elems,
                              cudaMemcpyHostToDevice, stream),
              "h2d cosmumi");
    CudaCheck(cudaMemcpyAsync(bufs.d_sinmumi.data(), sinmumi,
                              sizeof(double) * pol_elems,
                              cudaMemcpyHostToDevice, stream),
              "h2d sinmumi");
  }

  void StageToroidalBasis(int nZeta, int nnyq2_plus_1, const double* cosnv,
                          const double* sinnv) {
    const std::size_t cv_elems = static_cast<std::size_t>(nZeta) * nnyq2_plus_1;
    bufs.d_dealias_cosnv.Ensure(cv_elems, "alloc dealias cosnv");
    bufs.d_dealias_sinnv.Ensure(cv_elems, "alloc dealias sinnv");
    CudaCheck(cudaMemcpyAsync(bufs.d_dealias_cosnv.data(), cosnv,
                              sizeof(double) * cv_elems, cudaMemcpyHostToDevice,
                              stream),
              "h2d dealias cosnv");
    CudaCheck(cudaMemcpyAsync(bufs.d_dealias_sinnv.data(), sinnv,
                              sizeof(double) * cv_elems, cudaMemcpyHostToDevice,
                              stream),
              "h2d dealias sinnv");
    dealias_nnyq2_plus_1_cached = nnyq2_plus_1;
  }

  void EnsureFourierForcesBuffers(int ns_local, int mpol, int ntor) {
    const std::size_t alloc_elems =
        static_cast<std::size_t>(ReserveNs(ns_local)) * mpol * (ntor + 1);
    const std::size_t active_bytes =
        sizeof(double) * static_cast<std::size_t>(ns_local) * mpol * (ntor + 1);
    auto init_force = [&](DeviceBuffer<double>& buf) {
      buf.Ensure(alloc_elems, "alloc fForces buf");
      CudaCheck(cudaMemsetAsync(buf.data(), 0, active_bytes, stream),
                "zero fForces buf");
    };
    init_force(bufs.d_frcc);
    init_force(bufs.d_frss);
    init_force(bufs.d_fzsc);
    init_force(bufs.d_fzcs);
    init_force(bufs.d_flsc);
    init_force(bufs.d_flcs);
  }

  void EnsureJacobianAndMetricBuffers(int ns_h, int nZnT) {
    if (ns_h_cached == ns_h && nZnT_cached == nZnT && bufs.d_r12) {
      return;
    }
    const int ns_h_alloc = std::max(ns_h, ReserveNs(ns_h + 1) - 1);
    const std::size_t alloc_elems = static_cast<std::size_t>(ns_h_alloc) * nZnT;
    bufs.d_r12.Ensure(alloc_elems, "alloc d_r12");
    bufs.d_ru12.Ensure(alloc_elems, "alloc d_ru12");
    bufs.d_zu12.Ensure(alloc_elems, "alloc d_zu12");
    bufs.d_rs.Ensure(alloc_elems, "alloc d_rs");
    bufs.d_zs.Ensure(alloc_elems, "alloc d_zs");
    bufs.d_tau.Ensure(alloc_elems, "alloc d_tau");
    bufs.d_sqrtSH.Ensure(ns_h_alloc, "alloc d_sqrtSH");
    bufs.d_gsqrt.Ensure(alloc_elems, "alloc d_gsqrt");
    bufs.d_guu.Ensure(alloc_elems, "alloc d_guu");
    bufs.d_guv.Ensure(alloc_elems, "alloc d_guv");
    bufs.d_gvv.Ensure(alloc_elems, "alloc d_gvv");
    sqrtSH_staged = false;
    ns_h_cached = ns_h;
    nZnT_cached = nZnT;
  }

  void EnsureWIntStaged(int nThetaEff_in, const double* wInt) {
    if (nThetaEff_for_wInt == nThetaEff_in && bufs.d_wInt) {
      return;
    }
    bufs.d_wInt.Ensure(nThetaEff_in, "alloc d_wInt");
    CudaCheck(
        cudaMemcpyAsync(bufs.d_wInt.data(), wInt, sizeof(double) * nThetaEff_in,
                        cudaMemcpyHostToDevice, stream),
        "h2d wInt");
    nThetaEff_for_wInt = nThetaEff_in;
  }

  void EnsureDVdsHBuffer(int ns_h) {
    const int ns_h_alloc = std::max(ns_h, ReserveNs(ns_h + 1) - 1);
    bufs.d_dVdsH.Ensure(ns_h_alloc, "alloc d_dVdsH");
  }

  void EnsureBCoBuffers(int ns_h, int nZnT) {
    const int ns_h_alloc = std::max(ns_h, ReserveNs(ns_h + 1) - 1);
    const std::size_t alloc_elems = static_cast<std::size_t>(ns_h_alloc) * nZnT;
    bufs.d_bsubu.Ensure(alloc_elems, "alloc d_bsubu");
    bufs.d_bsubv.Ensure(alloc_elems, "alloc d_bsubv");
  }

  void EnsureScalarBuffers() {
    bufs.d_scalar.Ensure(1, "alloc d_scalar");
    bufs.d_pressure_scalars.Ensure(3, "alloc d_pressure_scalars");
    bufs.d_jac_minmax.Ensure(2, "alloc d_jac_minmax");
    bufs.d_fnorm_scalars.Ensure(2, "alloc d_fnorm_scalars");
    bufs.d_residuals_partial.Ensure(kResidualsScalars,
                                    "alloc d_residuals_partial");
    bufs.d_residuals_partials_K.Ensure(
        static_cast<std::size_t>(kResidualsKPartitions) * kResidualsScalars,
        "alloc d_residuals_partials_K");
  }

  void EnsureLambdaPrecondBuffers(int ns_con_local, int mpol, int ntor) {
    const int ns_alloc = ReserveNs(ns_con_local);
    const std::size_t alloc_stride = static_cast<std::size_t>(ns_alloc + 1);
    const std::size_t active_stride =
        static_cast<std::size_t>(ns_con_local + 1);
    const bool shape_changed = (lambda_precond_ns_con_cached != ns_con_local);
    bufs.d_bLambda.Ensure(alloc_stride, "alloc d_bLambda");
    bufs.d_dLambda.Ensure(alloc_stride, "alloc d_dLambda");
    bufs.d_cLambda.Ensure(alloc_stride, "alloc d_cLambda");
    if (shape_changed) {
      const std::size_t bytes = sizeof(double) * active_stride;
      CudaCheck(cudaMemsetAsync(bufs.d_bLambda.data(), 0, bytes, stream),
                "zero d_bLambda");
      CudaCheck(cudaMemsetAsync(bufs.d_dLambda.data(), 0, bytes, stream),
                "zero d_dLambda");
      CudaCheck(cudaMemsetAsync(bufs.d_cLambda.data(), 0, bytes, stream),
                "zero d_cLambda");
      lambda_precond_ns_con_cached = ns_con_local;
    }
    bufs.d_lambdaPreconditioner.Ensure(
        static_cast<std::size_t>(ns_alloc) * mpol * (ntor + 1),
        "alloc d_lambdaPreconditioner");
  }

  void EnsureLambdaM0Buffers(int lambda_stride, int ns, int ntor) {
    if (bufs.d_lambda_b_half && lambda_m0_stride_cached == lambda_stride &&
        lambda_m0_ns_cached == ns && lambda_m0_ntor_cached == ntor) {
      return;
    }
    const int ns_alloc = ReserveNs(ns);
    const std::size_t rows = static_cast<std::size_t>(ntor + 1);
    bufs.d_lambda_b_half.Ensure(static_cast<std::size_t>(ns_alloc + 1),
                                "alloc d_lambda_b_half");
    bufs.d_lambda_m0_c.Ensure(rows * ns_alloc, "alloc d_lambda_m0_c");
    bufs.d_lambda_m0_a.Ensure(rows * ns_alloc, "alloc d_lambda_m0_a");
    CudaCheck(cudaMemsetAsync(bufs.d_lambda_b_half.data(), 0,
                              sizeof(double) * lambda_stride, stream),
              "zero d_lambda_b_half");
    CudaCheck(cudaMemsetAsync(bufs.d_lambda_m0_c.data(), 0,
                              sizeof(double) * rows * ns, stream),
              "zero d_lambda_m0_c");
    CudaCheck(cudaMemsetAsync(bufs.d_lambda_m0_a.data(), 0,
                              sizeof(double) * rows * ns, stream),
              "zero d_lambda_m0_a");
    lambda_m0_stride_cached = lambda_stride;
    lambda_m0_ns_cached = ns;
    lambda_m0_ntor_cached = ntor;
  }

  void EnsurePrecondMatrixBuffers(int ns_h, int ns_force_local) {
    const int ns_alloc = ReserveNs(std::max(ns_h + 1, ns_force_local));
    bufs.d_ax_scratch.Ensure(static_cast<std::size_t>(ns_alloc) * 4,
                             "alloc d_ax_scratch");
    bufs.d_bx_scratch.Ensure(static_cast<std::size_t>(ns_alloc) * 3,
                             "alloc d_bx_scratch");
    bufs.d_cx_scratch.Ensure(ns_alloc, "alloc d_cx_scratch");
    bufs.d_pm_sm.Ensure(ns_alloc, "alloc d_pm_sm");
    bufs.d_pm_sp.Ensure(ns_alloc, "alloc d_pm_sp");
    bufs.d_pm_axm.Ensure(static_cast<std::size_t>(ns_alloc) * 2,
                         "alloc d_pm_axm");
    bufs.d_pm_axd.Ensure(static_cast<std::size_t>(ns_alloc) * 2,
                         "alloc d_pm_axd");
    bufs.d_pm_bxm.Ensure(static_cast<std::size_t>(ns_alloc) * 2,
                         "alloc d_pm_bxm");
    bufs.d_pm_bxd.Ensure(static_cast<std::size_t>(ns_alloc) * 2,
                         "alloc d_pm_bxd");
    bufs.d_pm_cxd.Ensure(ns_alloc, "alloc d_pm_cxd");

    bufs.d_pmat_arm.Ensure(static_cast<std::size_t>(ns_alloc) * 2,
                           "alloc d_pmat_arm");
    bufs.d_pmat_brm.Ensure(static_cast<std::size_t>(ns_alloc) * 2,
                           "alloc d_pmat_brm");
    bufs.d_pmat_ard.Ensure(static_cast<std::size_t>(ns_alloc) * 2,
                           "alloc d_pmat_ard");
    bufs.d_pmat_brd.Ensure(static_cast<std::size_t>(ns_alloc) * 2,
                           "alloc d_pmat_brd");
    bufs.d_pmat_azm.Ensure(static_cast<std::size_t>(ns_alloc) * 2,
                           "alloc d_pmat_azm");
    bufs.d_pmat_bzm.Ensure(static_cast<std::size_t>(ns_alloc) * 2,
                           "alloc d_pmat_bzm");
    bufs.d_pmat_azd.Ensure(static_cast<std::size_t>(ns_alloc) * 2,
                           "alloc d_pmat_azd");
    bufs.d_pmat_bzd.Ensure(static_cast<std::size_t>(ns_alloc) * 2,
                           "alloc d_pmat_bzd");
    bufs.d_pmat_cxd.Ensure(ns_alloc, "alloc d_pmat_cxd");

    if (pmat_ns_h_cached != ns_h ||
        pmat_ns_force_local_cached != ns_force_local) {
      const std::size_t half_bytes = sizeof(double) * ns_h * 2;
      const std::size_t full_bytes = sizeof(double) * ns_force_local * 2;
      const std::size_t cxd_bytes = sizeof(double) * ns_force_local;
      CudaCheck(cudaMemsetAsync(bufs.d_pmat_arm.data(), 0, half_bytes, stream),
                "zero d_pmat_arm");
      CudaCheck(cudaMemsetAsync(bufs.d_pmat_brm.data(), 0, half_bytes, stream),
                "zero d_pmat_brm");
      CudaCheck(cudaMemsetAsync(bufs.d_pmat_azm.data(), 0, half_bytes, stream),
                "zero d_pmat_azm");
      CudaCheck(cudaMemsetAsync(bufs.d_pmat_bzm.data(), 0, half_bytes, stream),
                "zero d_pmat_bzm");
      CudaCheck(cudaMemsetAsync(bufs.d_pmat_ard.data(), 0, full_bytes, stream),
                "zero d_pmat_ard");
      CudaCheck(cudaMemsetAsync(bufs.d_pmat_brd.data(), 0, full_bytes, stream),
                "zero d_pmat_brd");
      CudaCheck(cudaMemsetAsync(bufs.d_pmat_azd.data(), 0, full_bytes, stream),
                "zero d_pmat_azd");
      CudaCheck(cudaMemsetAsync(bufs.d_pmat_bzd.data(), 0, full_bytes, stream),
                "zero d_pmat_bzd");
      CudaCheck(cudaMemsetAsync(bufs.d_pmat_cxd.data(), 0, cxd_bytes, stream),
                "zero d_pmat_cxd");
      pmat_ns_h_cached = ns_h;
      pmat_ns_force_local_cached = ns_force_local;
    }
  }

  void ResetForNewVmecRun(int ns_max) {
    ns_max_run = std::max(0, ns_max);
    ResetCachedShapes();
  }

  void EnsureConstraintMultiplierBuffers(int ns_force_local, int ns_con_local,
                                         int nZnT) {
    const int ns_alloc = ReserveNs(std::max(ns_force_local, ns_con_local));
    const std::size_t grid_alloc = static_cast<std::size_t>(ns_alloc) * nZnT;
    bufs.d_tcon.Ensure(ns_alloc, "alloc d_tcon");
    bufs.d_ruFull.Ensure(grid_alloc, "alloc d_ruFull");
    bufs.d_zuFull.Ensure(grid_alloc, "alloc d_zuFull");
    bufs.d_gConEff.Ensure(grid_alloc, "alloc d_gConEff");
    bufs.d_gCon.Ensure(grid_alloc, "alloc d_gCon");
    bufs.d_frcon_e.Ensure(grid_alloc, "alloc d_frcon_e");
    bufs.d_frcon_o.Ensure(grid_alloc, "alloc d_frcon_o");
    bufs.d_fzcon_e.Ensure(grid_alloc, "alloc d_fzcon_e");
    bufs.d_fzcon_o.Ensure(grid_alloc, "alloc d_fzcon_o");
    if (cm_ns_force_cached != ns_force_local ||
        cm_ns_con_cached != ns_con_local || cm_nZnT_cached != nZnT) {
      const std::size_t con_bytes =
          sizeof(double) * static_cast<std::size_t>(ns_con_local) * nZnT;
      const std::size_t force_bytes =
          sizeof(double) * static_cast<std::size_t>(ns_force_local) * nZnT;
      CudaCheck(cudaMemsetAsync(bufs.d_tcon.data(), 0,
                                sizeof(double) * ns_con_local, stream),
                "zero d_tcon");
      CudaCheck(cudaMemsetAsync(bufs.d_ruFull.data(), 0, con_bytes, stream),
                "zero d_ruFull");
      CudaCheck(cudaMemsetAsync(bufs.d_zuFull.data(), 0, con_bytes, stream),
                "zero d_zuFull");
      CudaCheck(cudaMemsetAsync(bufs.d_gConEff.data(), 0, con_bytes, stream),
                "zero d_gConEff");
      CudaCheck(cudaMemsetAsync(bufs.d_gCon.data(), 0, con_bytes, stream),
                "zero d_gCon");
      CudaCheck(cudaMemsetAsync(bufs.d_frcon_e.data(), 0, force_bytes, stream),
                "zero d_frcon_e");
      CudaCheck(cudaMemsetAsync(bufs.d_frcon_o.data(), 0, force_bytes, stream),
                "zero d_frcon_o");
      CudaCheck(cudaMemsetAsync(bufs.d_fzcon_e.data(), 0, force_bytes, stream),
                "zero d_fzcon_e");
      CudaCheck(cudaMemsetAsync(bufs.d_fzcon_o.data(), 0, force_bytes, stream),
                "zero d_fzcon_o");
      cm_ns_force_cached = ns_force_local;
      cm_ns_con_cached = ns_con_local;
      cm_nZnT_cached = nZnT;
    }
  }

  void EnsureDecomposedForcesBuffers(int ns_dec_local, int mpol, int ntor) {
    const int size = ns_dec_local * mpol * (ntor + 1);
    if (decomposed_size_cached == size && bufs.d_decomposed_frcc) {
      return;
    }
    const std::size_t alloc_elems =
        static_cast<std::size_t>(ReserveNs(ns_dec_local)) * mpol * (ntor + 1);
    const std::size_t active_bytes = sizeof(double) * size;
    auto init_dec = [&](DeviceBuffer<double>& buf) {
      buf.Ensure(alloc_elems, "alloc decomposed f buf");
      CudaCheck(cudaMemsetAsync(buf.data(), 0, active_bytes, stream),
                "zero decomposed f buf");
    };
    init_dec(bufs.d_decomposed_frcc);
    init_dec(bufs.d_decomposed_frss);
    init_dec(bufs.d_decomposed_fzsc);
    init_dec(bufs.d_decomposed_fzcs);
    init_dec(bufs.d_decomposed_flsc);
    init_dec(bufs.d_decomposed_flcs);
    decomposed_size_cached = size;
  }

  void EnsureScalxcBuffer(int len) {
    const std::size_t alloc_len =
        static_cast<std::size_t>(std::max(len, ReserveNs(len / 2) * 2));
    bufs.d_scalxc.Ensure(alloc_len, "alloc d_scalxc");
  }

  void EnsurePTSBuffers(int ns_con_local, int ns_local, int mpol, int ntor) {
    const int v_size = ns_con_local * mpol * (ntor + 1);
    const int x_size = ns_local * mpol * (ntor + 1);
    if (bufs.d_pts_v_rcc && pts_v_size == v_size && pts_x_size == x_size) {
      return;
    }
    const std::size_t alloc_elems =
        static_cast<std::size_t>(ReserveNs(std::max(ns_con_local, ns_local))) *
        mpol * (ntor + 1);
    bufs.d_pts_v_rcc.Ensure(alloc_elems, "alloc d_pts_v_rcc");
    bufs.d_pts_v_rss.Ensure(alloc_elems, "alloc d_pts_v_rss");
    bufs.d_pts_v_zsc.Ensure(alloc_elems, "alloc d_pts_v_zsc");
    bufs.d_pts_v_zcs.Ensure(alloc_elems, "alloc d_pts_v_zcs");
    bufs.d_pts_v_lsc.Ensure(alloc_elems, "alloc d_pts_v_lsc");
    bufs.d_pts_v_lcs.Ensure(alloc_elems, "alloc d_pts_v_lcs");

    bufs.d_pts_x_rcc.Ensure(alloc_elems, "alloc d_pts_x_rcc");
    bufs.d_pts_x_rss.Ensure(alloc_elems, "alloc d_pts_x_rss");
    bufs.d_pts_x_zsc.Ensure(alloc_elems, "alloc d_pts_x_zsc");
    bufs.d_pts_x_zcs.Ensure(alloc_elems, "alloc d_pts_x_zcs");
    bufs.d_pts_x_lsc.Ensure(alloc_elems, "alloc d_pts_x_lsc");
    bufs.d_pts_x_lcs.Ensure(alloc_elems, "alloc d_pts_x_lcs");

    pts_v_size = v_size;
    pts_x_size = x_size;
    pts_v_initialized = false;
    pts_x_initialized = false;
    pts_x_backup_initialized = false;
    pts_x_evaluated_valid = false;
  }

  void EnsureRZBuffers(int mnsize, int ns_total, int num_basis) {
    if (rz_mnsize_cached == mnsize && rz_ns_total_cached == ns_total &&
        rz_num_basis_cached == num_basis && bufs.d_rz_aR) {
      return;
    }
    const int ns_alloc = ReserveNs(ns_total);
    const std::size_t row_alloc = static_cast<std::size_t>(mnsize) * ns_alloc;
    const std::size_t c_alloc = row_alloc * num_basis;
    bufs.d_rz_aR.Ensure(row_alloc, "alloc d_rz_aR");
    bufs.d_rz_dR.Ensure(row_alloc, "alloc d_rz_dR");
    bufs.d_rz_bR.Ensure(row_alloc, "alloc d_rz_bR");
    bufs.d_rz_cR.Ensure(c_alloc, "alloc d_rz_cR");
    bufs.d_rz_aZ.Ensure(row_alloc, "alloc d_rz_aZ");
    bufs.d_rz_dZ.Ensure(row_alloc, "alloc d_rz_dZ");
    bufs.d_rz_bZ.Ensure(row_alloc, "alloc d_rz_bZ");
    bufs.d_rz_cZ.Ensure(c_alloc, "alloc d_rz_cZ");
    bufs.d_rz_jMin.Ensure(mnsize, "alloc d_rz_jMin");
    rz_mnsize_cached = mnsize;
    rz_ns_total_cached = ns_total;
    rz_num_basis_cached = num_basis;
  }

  void EnsureDealiasBuffers(int mpol, int ntor, int ns_force_local) {
    const std::size_t gsc_alloc =
        static_cast<std::size_t>(ReserveNs(ns_force_local)) * mpol * (ntor + 1);
    bufs.d_dealias_gsc.Ensure(gsc_alloc, "alloc d_dealias_gsc");
    bufs.d_dealias_gcs.Ensure(gsc_alloc, "alloc d_dealias_gcs");
    bufs.d_dealias_faccon.Ensure(mpol, "alloc d_dealias_faccon");
  }

  void EnsureMHDForceBuffers(int ns_force_local, int nZnT, bool lthreed) {
    const std::size_t alloc_elems =
        static_cast<std::size_t>(ReserveNs(ns_force_local)) * nZnT;
    bufs.d_armn_e.Ensure(alloc_elems, "alloc d_armn_e");
    bufs.d_armn_o.Ensure(alloc_elems, "alloc d_armn_o");
    bufs.d_azmn_e.Ensure(alloc_elems, "alloc d_azmn_e");
    bufs.d_azmn_o.Ensure(alloc_elems, "alloc d_azmn_o");
    bufs.d_brmn_e.Ensure(alloc_elems, "alloc d_brmn_e");
    bufs.d_brmn_o.Ensure(alloc_elems, "alloc d_brmn_o");
    bufs.d_bzmn_e.Ensure(alloc_elems, "alloc d_bzmn_e");
    bufs.d_bzmn_o.Ensure(alloc_elems, "alloc d_bzmn_o");
    if (lthreed) {
      bufs.d_crmn_e.Ensure(alloc_elems, "alloc d_crmn_e");
      bufs.d_crmn_o.Ensure(alloc_elems, "alloc d_crmn_o");
      bufs.d_czmn_e.Ensure(alloc_elems, "alloc d_czmn_e");
      bufs.d_czmn_o.Ensure(alloc_elems, "alloc d_czmn_o");
    }
  }

  void EnsureForceNormBuffers(int ns_h) {
    const int ns_h_alloc = std::max(ns_h, ReserveNs(ns_h + 1) - 1);
    bufs.d_forceNormRZ_partial.Ensure(ns_h_alloc,
                                      "alloc d_forceNormRZ_partial");
    bufs.d_forceNormL_partial.Ensure(ns_h_alloc, "alloc d_forceNormL_partial");
  }

  void EnsureHybridLambdaBuffers(int ns_local, int ns_con_local, int nZnT) {
    const int ns_alloc = ReserveNs(std::max(ns_local, ns_con_local));
    const std::size_t con_alloc = static_cast<std::size_t>(ns_alloc) * nZnT;
    bufs.d_radialBlending.Ensure(ns_alloc, "alloc d_radialBlending");
    bufs.d_blmn_e.Ensure(con_alloc, "alloc d_blmn_e");
    bufs.d_blmn_o.Ensure(con_alloc, "alloc d_blmn_o");
    bufs.d_clmn_e.Ensure(con_alloc, "alloc d_clmn_e");
    bufs.d_clmn_o.Ensure(con_alloc, "alloc d_clmn_o");
  }

  void EnsurePressureBuffers(int ns_h, int nZnT) {
    const int ns_h_alloc = std::max(ns_h, ReserveNs(ns_h + 1) - 1);
    bufs.d_presH.Ensure(ns_h_alloc, "alloc d_presH");
    bufs.d_massH.Ensure(ns_h_alloc, "alloc d_massH");
    bufs.d_totalPressure.Ensure(static_cast<std::size_t>(ns_h_alloc) * nZnT,
                                "alloc d_totalPressure");
    bufs.d_thermal_partial.Ensure(ns_h_alloc, "alloc d_thermal_partial");
    bufs.d_magnetic_partial.Ensure(ns_h_alloc, "alloc d_magnetic_partial");
  }

  void EnsureBContraBuffers(int ns_h, int nZnT, int ns_local) {
    const int ns_alloc = ReserveNs(std::max(ns_h + 1, ns_local));
    const std::size_t half_alloc = static_cast<std::size_t>(ns_alloc) * nZnT;
    bufs.d_bsupu.Ensure(half_alloc, "alloc d_bsupu");
    bufs.d_bsupv.Ensure(half_alloc, "alloc d_bsupv");
    bufs.d_chipH.Ensure(ns_alloc, "alloc d_chipH");
    bufs.d_iotaH.Ensure(ns_alloc, "alloc d_iotaH");
    bufs.d_iotaF.Ensure(ns_alloc, "alloc d_iotaF");
    bufs.d_phipH.Ensure(ns_alloc, "alloc d_phipH");
    bufs.d_currH.Ensure(ns_alloc, "alloc d_currH");
    bufs.d_iotaH_in.Ensure(ns_alloc, "alloc d_iotaH_in");
    bufs.d_jvPlasma.Ensure(ns_alloc, "alloc d_jvPlasma");
    bufs.d_avg_guu_gsqrt.Ensure(ns_alloc, "alloc d_avg_guu_gsqrt");
    bufs.d_phipF.Ensure(ns_alloc, "alloc d_phipF");
    bufs.d_chipF.Ensure(ns_alloc, "alloc d_chipF");
  }

  void EnsureRzCon0Buffers(int ns_con_local, int nZnT) {
    if (rzcon0_ns_con_cached == ns_con_local && rzcon0_nZnT_cached == nZnT &&
        bufs.d_rCon0) {
      return;
    }
    const std::size_t alloc_elems =
        static_cast<std::size_t>(ReserveNs(ns_con_local)) * nZnT;
    const std::size_t active_bytes =
        sizeof(double) * static_cast<std::size_t>(ns_con_local) * nZnT;
    bufs.d_rCon0.Ensure(alloc_elems, "alloc d_rCon0");
    bufs.d_zCon0.Ensure(alloc_elems, "alloc d_zCon0");
    CudaCheck(cudaMemsetAsync(bufs.d_rCon0.data(), 0, active_bytes, stream),
              "zero d_rCon0");
    CudaCheck(cudaMemsetAsync(bufs.d_zCon0.data(), 0, active_bytes, stream),
              "zero d_zCon0");
    rzcon0_ns_con_cached = ns_con_local;
    rzcon0_nZnT_cached = nZnT;
  }

  void EnsureRadialForceBalanceBuffers(int ns_h, int nsi, int ns_local) {
    const int ns_alloc = ReserveNs(std::max({ns_h + 1, nsi, ns_local}));
    bufs.d_bucoH.Ensure(ns_alloc, "alloc d_bucoH");
    bufs.d_bvcoH.Ensure(ns_alloc, "alloc d_bvcoH");
    bufs.d_presH.Ensure(ns_alloc, "alloc d_presH");
    bufs.d_jcurvF.Ensure(ns_alloc, "alloc d_jcurvF");
    bufs.d_jcuruF.Ensure(ns_alloc, "alloc d_jcuruF");
    bufs.d_presgradF.Ensure(ns_alloc, "alloc d_presgradF");
    bufs.d_dVdsF.Ensure(ns_alloc, "alloc d_dVdsF");
    bufs.d_equiF.Ensure(ns_alloc, "alloc d_equiF");
    bufs.d_chipF.Ensure(ns_alloc, "alloc d_chipF");
    bufs.d_phipF.Ensure(ns_alloc, "alloc d_phipF");
  }
};

CudaToroidalState& State();
void EnsurePTSBackupBuffers(CudaToroidalState& m_state);

// Kernel declarations (definitions in fft_toroidal_cuda_kernels.cu).
__global__ void k_fill_spectra(
    int ns_local, int mpol, int ntor, int nhalf, int nfp, int nsMinF1_offset,
    const double* __restrict__ rmncc, const double* __restrict__ rmnss,
    const double* __restrict__ zmnsc, const double* __restrict__ zmncs,
    const double* __restrict__ lmnsc, const double* __restrict__ lmncs,
    const double* __restrict__ nscale, cufftDoubleComplex* __restrict__ X);

__global__ __launch_bounds__(128, 5) void k_scatter_main_and_con(
    int ns_local, int mpol, int nZeta, int nThetaReduced, int nThetaEff,
    const double* __restrict__ Y, const double* __restrict__ cosmu,
    const double* __restrict__ sinmu, const double* __restrict__ cosmum,
    const double* __restrict__ sinmum, const double* __restrict__ xmpq,
    const double* __restrict__ sqrtSF, double* __restrict__ r1_e,
    double* __restrict__ r1_o, double* __restrict__ ru_e,
    double* __restrict__ ru_o, double* __restrict__ rv_e,
    double* __restrict__ rv_o, double* __restrict__ z1_e,
    double* __restrict__ z1_o, double* __restrict__ zu_e,
    double* __restrict__ zu_o, double* __restrict__ zv_e,
    double* __restrict__ zv_o, double* __restrict__ lu_e,
    double* __restrict__ lu_o, double* __restrict__ lv_e,
    double* __restrict__ lv_o, double* __restrict__ rCon,
    double* __restrict__ zCon);

__global__ void k_extrapolate_towards_axis(
    int ns_local, int mpol, int ntor, bool lthreed, double* __restrict__ rmncc,
    double* __restrict__ rmnss, double* __restrict__ zmnsc,
    double* __restrict__ zmncs, double* __restrict__ lmnsc,
    double* __restrict__ lmncs);

__global__ void k_perform_time_step(
    int ns_local, int ns_con_local, int mpol, int ntor, int nsMinF_to_nsMinF1,
    bool lthreed, double velocity_scale, double conjugation_parameter,
    double time_step, const double* __restrict__ f_rcc,
    const double* __restrict__ f_rss, const double* __restrict__ f_zsc,
    const double* __restrict__ f_zcs, const double* __restrict__ f_lsc,
    const double* __restrict__ f_lcs, double* __restrict__ v_rcc,
    double* __restrict__ v_rss, double* __restrict__ v_zsc,
    double* __restrict__ v_zcs, double* __restrict__ v_lsc,
    double* __restrict__ v_lcs, double* __restrict__ x_rcc,
    double* __restrict__ x_rss, double* __restrict__ x_zsc,
    double* __restrict__ x_zcs, double* __restrict__ x_lsc,
    double* __restrict__ x_lcs);

__global__ void k_extract_geom_scalars(const double* __restrict__ d_r1_e,
                                       const double* __restrict__ d_r1_o,
                                       const double* __restrict__ d_z1_e,
                                       int outer_idx, int inner_idx,
                                       double* __restrict__ d_out);

__global__ void k_jacobian_and_metric(
    int ns_local, int ns_h, int jF_in_offset, int nZnT, bool lthreed,
    const double* __restrict__ r1_e, const double* __restrict__ r1_o,
    const double* __restrict__ ru_e, const double* __restrict__ ru_o,
    const double* __restrict__ z1_e, const double* __restrict__ z1_o,
    const double* __restrict__ zu_e, const double* __restrict__ zu_o,
    const double* __restrict__ rv_e, const double* __restrict__ rv_o,
    const double* __restrict__ zv_e, const double* __restrict__ zv_o,
    const double* __restrict__ sqrtSF, const double* __restrict__ sqrtSH,
    double deltaS, double dSHalfDsInterp, double* __restrict__ r12,
    double* __restrict__ ru12, double* __restrict__ zu12,
    double* __restrict__ rs, double* __restrict__ zs, double* __restrict__ tau,
    double* __restrict__ gsqrt, double* __restrict__ guu,
    double* __restrict__ guv, double* __restrict__ gvv);

__global__ void k_update_dvdsh(int ns_h, int nZnT, int nThetaEff,
                               double signOfJacobian,
                               const double* __restrict__ gsqrt,
                               const double* __restrict__ wInt,
                               double* __restrict__ dVdsH);

__global__ void k_buco_bvco(int ns_h, int nZnT, int nThetaEff,
                            const double* __restrict__ bsubu,
                            const double* __restrict__ bsubv,
                            const double* __restrict__ wInt,
                            double* __restrict__ bucoH,
                            double* __restrict__ bvcoH);

__global__ void k_radial_interior(
    int ns_h, int ns_local, int nsi, int nsMinFi_to_nsMinH_offset,
    int nsMinFi_to_nsMinF1_offset, double signByDeltaS, double invDeltaS,
    const double* __restrict__ bucoH, const double* __restrict__ bvcoH,
    const double* __restrict__ presH, const double* __restrict__ dVdsH,
    const double* __restrict__ chipF, const double* __restrict__ phipF,
    double* __restrict__ jcurvF, double* __restrict__ jcuruF,
    double* __restrict__ presgradF, double* __restrict__ dVdsF,
    double* __restrict__ equiF);

__global__ void k_pm_half_reductions(
    int ns_local, int ns_h, int nZnT, int nThetaEff, double pFactor,
    double deltaS, int nsMinH, int nsMinF1, const double* __restrict__ r12,
    const double* __restrict__ totalPressure, const double* __restrict__ tau,
    const double* __restrict__ wInt, const double* __restrict__ xu12,
    const double* __restrict__ xu_e, const double* __restrict__ xu_o,
    const double* __restrict__ x1_o, const double* __restrict__ xs,
    const double* __restrict__ sqrtSH, const double* __restrict__ bsupv,
    const double* __restrict__ gsqrt, double* __restrict__ ax_scratch,
    double* __restrict__ bx_scratch, double* __restrict__ cx_scratch);

__global__ void k_pm_assemble_half(int ns_h, int kEven, int kOdd,
                                   const double* __restrict__ ax,
                                   const double* __restrict__ bx,
                                   const double* __restrict__ sm,
                                   const double* __restrict__ sp,
                                   double* __restrict__ m_axm,
                                   double* __restrict__ m_bxm);

__global__ void k_pm_assemble_full(
    int ns_h, int ns_force_local, int ns_total, int kEven, int kOdd, int nsMinF,
    int nsMinH, const double* __restrict__ ax, const double* __restrict__ bx,
    const double* __restrict__ cx, const double* __restrict__ sm,
    const double* __restrict__ sp, double* __restrict__ m_axd,
    double* __restrict__ m_bxd, double* __restrict__ m_cxd);

__global__ void k_ulp_half_reductions(
    int ns_h, int lambda_stride, int nZnT, int nThetaEff, bool lthreed,
    const double* __restrict__ guu, const double* __restrict__ guv,
    const double* __restrict__ gvv, const double* __restrict__ gsqrt,
    const double* __restrict__ wInt, double* __restrict__ bLambda,
    double* __restrict__ dLambda, double* __restrict__ cLambda);

__global__ void k_ulp_axis_extrap(int axis_present,
                                  double* __restrict__ bLambda,
                                  double* __restrict__ dLambda,
                                  double* __restrict__ cLambda);

__global__ void k_ulp_full_grid_average(int ns_con_local, int jMin,
                                        int nsMinH_offset,
                                        const double* __restrict__ bLambda_in,
                                        const double* __restrict__ dLambda_in,
                                        const double* __restrict__ cLambda_in,
                                        double* __restrict__ bLambda_out,
                                        double* __restrict__ dLambda_out,
                                        double* __restrict__ cLambda_out);

__global__ void k_ulp_assemble(
    int ns_con_local, int jMin, int mpol, int ntor, int nfp, double pFactor,
    const double* __restrict__ bLambda, const double* __restrict__ dLambda,
    const double* __restrict__ cLambda, const double* __restrict__ sqrtSF,
    int sqrtSF_off, double* __restrict__ lambdaPreconditioner);

__global__ __launch_bounds__(64, 12) void k_compute_mhd_forces(
    int ns_local, int ns_force_local, int nZnT, bool lthreed, int nsMinF,
    int nsMinF1, int nsMinH, int nsMaxH, int jMaxRZ, double deltaS,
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
    double* __restrict__ czmn_o);

__global__ void k_force_norm_partials(
    int ns_h, int nZnT, int nThetaEff, int nsMinH, int nsMaxH_minus_1,
    int ns_minus_2, const double* __restrict__ guu,
    const double* __restrict__ r12, const double* __restrict__ bsubu,
    const double* __restrict__ bsubv, const double* __restrict__ wInt,
    double* __restrict__ partial_RZ, double* __restrict__ partial_L);

__global__ void k_hybrid_lambda_force(
    int ns_local, int ns_h, int ns_con_local, int nZnT, bool lthreed,
    int nsMinF, int nsMinF1_off, int nsMinH_off, int nsMaxH_minus_nsMinH,
    double lamscale, const double* __restrict__ bsubu,
    const double* __restrict__ bsubv, const double* __restrict__ gvv,
    const double* __restrict__ gsqrt, const double* __restrict__ guv,
    const double* __restrict__ bsupu, const double* __restrict__ lu_e,
    const double* __restrict__ lu_o, const double* __restrict__ sqrtSF,
    const double* __restrict__ sqrtSH,
    const double* __restrict__ radialBlending, double* __restrict__ blmn_e,
    double* __restrict__ blmn_o, double* __restrict__ clmn_e,
    double* __restrict__ clmn_o);

__global__ void k_pres_compute_and_thermal(
    int ns_h, double gamma, int nsMinH, int nsMaxH_minus_1, int ns_minus_2,
    const double* __restrict__ massH, const double* __restrict__ dVdsH,
    double* __restrict__ presH, double* __restrict__ thermal_partial);

__global__ void k_pres_magnetic_partial_inline(
    int ns_h, int nZnT, int nThetaEff, int nsMinH, int nsMaxH_minus_1,
    int ns_minus_2, const double* __restrict__ gsqrt,
    const double* __restrict__ bsupu, const double* __restrict__ bsubu,
    const double* __restrict__ bsupv, const double* __restrict__ bsubv,
    const double* __restrict__ wInt, double* __restrict__ magnetic_partial);

__global__ void k_pres_totalpres_init_with_presH(
    int ns_h, int nZnT, const double* __restrict__ bsupu,
    const double* __restrict__ bsubu, const double* __restrict__ bsupv,
    const double* __restrict__ bsubv, const double* __restrict__ presH,
    double* __restrict__ totalPressure);

__global__ void k_volume_reduce(int ns_h, double multiplier, int nsMaxH_minus_1,
                                int ns_minus_2, int nsMinH,
                                const double* __restrict__ dVdsH,
                                double* __restrict__ out_scalar);

__global__ void k_bcontra_mutate_lambda(
    int jF_first, int jF_last_excl, int nZnT, int phipF_jOff, bool lthreed,
    double lamscale, double* __restrict__ lu_e, double* __restrict__ lu_o,
    double* __restrict__ lv_e, double* __restrict__ lv_o,
    const double* __restrict__ phipF);

__global__ void k_bcontra_bsupuv(
    int ns_h, int jF_in_offset, int nZnT, bool lthreed,
    const double* __restrict__ lu_e, const double* __restrict__ lu_o,
    const double* __restrict__ lv_e, const double* __restrict__ lv_o,
    const double* __restrict__ sqrtSH, const double* __restrict__ gsqrt,
    double* __restrict__ bsupu, double* __restrict__ bsupv);

__global__ void k_bcontra_jvplasma_reduce(
    int ns_h, int nZnT, int nThetaEff, bool lthreed,
    const double* __restrict__ guu, const double* __restrict__ guv,
    const double* __restrict__ bsupu, const double* __restrict__ bsupv,
    const double* __restrict__ gsqrt, const double* __restrict__ wInt,
    double* __restrict__ jvPlasma, double* __restrict__ avg_guu_gsqrt);

__global__ void k_bcontra_chipH_iotaH(int ns_h, int ncurr,
                                      const double* __restrict__ phipH,
                                      const double* __restrict__ currH,
                                      const double* __restrict__ iotaH_in,
                                      const double* __restrict__ jvPlasma,
                                      const double* __restrict__ avg_guu_gsqrt,
                                      double* __restrict__ chipH,
                                      double* __restrict__ iotaH);

__global__ void k_bcontra_chipF_iotaF(
    int ns_local, int nsMinFi_off, int nsMaxFi_off, int axis_present,
    int lcfs_present, int last_jF_local, int last_jH_local,
    const double* __restrict__ chipH, const double* __restrict__ iotaH,
    double* __restrict__ chipF, double* __restrict__ iotaF);

__global__ void k_bcontra_bsupu_add_chip(int ns_h, int nZnT,
                                         const double* __restrict__ chipH,
                                         const double* __restrict__ gsqrt,
                                         double* __restrict__ bsupu);

__global__ void k_rzcon_into_volume(
    int ns_con_local, int nZnT, int jMin_con, int lcfs_con_local,
    int nsMinF_minus_nsMinF1, const double* __restrict__ rCon,
    const double* __restrict__ zCon, const double* __restrict__ sqrtSF,
    double* __restrict__ rCon0, double* __restrict__ zCon0);

__global__ void k_inverse_fill(
    int ns_local, int mpol, int nZeta, int nThetaReduced, int nThetaEff,
    bool lthreed, int nsMinF_to_nsMinF1, int ns_force_local, int ns_con_local,
    const double* __restrict__ xmpq, const double* __restrict__ cosmui,
    const double* __restrict__ sinmui, const double* __restrict__ cosmumi,
    const double* __restrict__ sinmumi, const double* __restrict__ armn_e,
    const double* __restrict__ armn_o, const double* __restrict__ azmn_e,
    const double* __restrict__ azmn_o, const double* __restrict__ brmn_e,
    const double* __restrict__ brmn_o, const double* __restrict__ bzmn_e,
    const double* __restrict__ bzmn_o, const double* __restrict__ blmn_e,
    const double* __restrict__ blmn_o, const double* __restrict__ crmn_e,
    const double* __restrict__ crmn_o, const double* __restrict__ czmn_e,
    const double* __restrict__ czmn_o, const double* __restrict__ clmn_e,
    const double* __restrict__ clmn_o, const double* __restrict__ frcon_e,
    const double* __restrict__ frcon_o, const double* __restrict__ fzcon_e,
    const double* __restrict__ fzcon_o, double* __restrict__ Y);

__global__ void k_inverse_scatter(
    int ns_local, int mpol, int ntor, int nhalf, int nfp, bool lthreed,
    int nsMinF1_offset, int jMaxRZ_local, int jMinL_local,
    const cufftDoubleComplex* __restrict__ X, const double* __restrict__ nscale,
    double* __restrict__ frcc, double* __restrict__ frss,
    double* __restrict__ fzsc, double* __restrict__ fzcs,
    double* __restrict__ flsc, double* __restrict__ flcs);

__global__ void k_compute_ru_zu_full(
    int ns_con_local, int nZnT, int nsMinF_to_nsMinF1,
    const double* __restrict__ ru_e, const double* __restrict__ ru_o,
    const double* __restrict__ zu_e, const double* __restrict__ zu_o,
    const double* __restrict__ sqrtSF, double* __restrict__ ruFull,
    double* __restrict__ zuFull);

__global__ void k_constraint_force_multiplier(
    int ns_force_local, int nZnT, int nThetaEff, int jMin, int kEven,
    double tcon_factor, const double* __restrict__ ruFull,
    const double* __restrict__ zuFull, const double* __restrict__ ard,
    const double* __restrict__ azd, const double* __restrict__ wInt,
    double* __restrict__ tcon);

__global__ void k_halve_tcon_lcfs(int last_idx, double* __restrict__ tcon);

__global__ void k_effective_constraint_force(
    int ns_con_local, int nZnT, int jMin, const double* __restrict__ rCon,
    const double* __restrict__ rCon0, const double* __restrict__ zCon,
    const double* __restrict__ zCon0, const double* __restrict__ ruFull,
    const double* __restrict__ zuFull, double* __restrict__ gConEff);

__global__ void k_assemble_total_forces(
    int ns_force_local, int nZnT, int nsMinF_to_nsMinF1,
    const double* __restrict__ rCon, const double* __restrict__ rCon0,
    const double* __restrict__ zCon, const double* __restrict__ zCon0,
    const double* __restrict__ gCon, const double* __restrict__ ruFull,
    const double* __restrict__ zuFull, const double* __restrict__ sqrtSF,
    double* __restrict__ brmn_e, double* __restrict__ brmn_o,
    double* __restrict__ bzmn_e, double* __restrict__ bzmn_o,
    double* __restrict__ frcon_e, double* __restrict__ frcon_o,
    double* __restrict__ fzcon_e, double* __restrict__ fzcon_o);

__global__ void k_compute_bco(
    int ns_h, int nZnT, bool lthreed, const double* __restrict__ guu,
    const double* __restrict__ guv, const double* __restrict__ gvv,
    const double* __restrict__ bsupu, const double* __restrict__ bsupv,
    double* __restrict__ bsubu, double* __restrict__ bsubv);

__global__ void k_apply_m1_preconditioner(
    int ns_force_local, int mpol, int ntor, const double* __restrict__ ard,
    const double* __restrict__ brd, const double* __restrict__ azd,
    const double* __restrict__ bzd, double* __restrict__ frss,
    double* __restrict__ fzcs);

__global__ void k_apply_lambda_preconditioner(
    int ns_con_local, int mpol, int ntor, bool lthreed,
    const double* __restrict__ lambdaPreconditioner, double* __restrict__ flsc,
    double* __restrict__ flcs);

__global__ void k_rz_transpose_in(int ns_force_local, int mpol, int ntor,
                                  int ns_total, int num_basis, int nsMinF,
                                  bool lthreed, const double* __restrict__ frcc,
                                  const double* __restrict__ frss,
                                  const double* __restrict__ fzsc,
                                  const double* __restrict__ fzcs,
                                  double* __restrict__ cR,
                                  double* __restrict__ cZ);

__global__ void k_rz_transpose_out(int ns_force_local, int mpol, int ntor,
                                   int ns_total, int num_basis, int nsMinF,
                                   bool lthreed, const double* __restrict__ cR,
                                   const double* __restrict__ cZ,
                                   double* __restrict__ frcc,
                                   double* __restrict__ frss,
                                   double* __restrict__ fzsc,
                                   double* __restrict__ fzcs);

__global__ void k_dealias_fwd(
    int ns_force_local, int mpol, int ntor, int nZeta, int nThetaReduced,
    int nThetaEff, int nnyq2_plus_1, const double* __restrict__ gConEff,
    const double* __restrict__ tcon, const double* __restrict__ sinmui,
    const double* __restrict__ cosmui, const double* __restrict__ cosnv,
    const double* __restrict__ sinnv, double* __restrict__ gsc,
    double* __restrict__ gcs);

__global__ void k_dealias_inv(
    int ns_force_local, int mpol, int ntor, int nZeta, int nThetaReduced,
    int nThetaEff, int nnyq2_plus_1, const double* __restrict__ gsc,
    const double* __restrict__ gcs, const double* __restrict__ sinmu,
    const double* __restrict__ cosmu, const double* __restrict__ cosnv,
    const double* __restrict__ sinnv, const double* __restrict__ faccon,
    double* __restrict__ m_gCon);

__global__ void k_decompose_into(
    int ns_dec_local, int mpol, int ntor, int nsMin_to_nsMinF1, bool lthreed,
    const double* __restrict__ scalxc, const double* __restrict__ phys_frcc,
    const double* __restrict__ phys_frss, const double* __restrict__ phys_fzsc,
    const double* __restrict__ phys_fzcs, const double* __restrict__ phys_flsc,
    const double* __restrict__ phys_flcs, double* __restrict__ dec_frcc,
    double* __restrict__ dec_frss, double* __restrict__ dec_fzsc,
    double* __restrict__ dec_fzcs, double* __restrict__ dec_flsc,
    double* __restrict__ dec_flcs);

__global__ void k_m1_constraint(int ns_force_local, int mpol, int ntor,
                                double scalingFactor, double sigma,
                                double* __restrict__ dec_frss,
                                double* __restrict__ dec_fzcs);

__global__ void k_m1_constraint_gated(int ns_force_local, int mpol, int ntor,
                                      double scalingFactor, double sigma,
                                      int zero_z, double* __restrict__ dec_frss,
                                      double* __restrict__ dec_fzcs);

__global__ void k_mask_geometry_above(int ns_count, int mpol, int ntor,
                                      int mpol_geometry, int ntor_geometry,
                                      int lthreed, double* __restrict__ rcc,
                                      double* __restrict__ rss,
                                      double* __restrict__ zsc,
                                      double* __restrict__ zcs);

__global__ void k_pres_final_reduce(int ns_h, double deltaS,
                                    double adiabaticIndex,
                                    const double* __restrict__ thermal_partial,
                                    const double* __restrict__ magnetic_partial,
                                    double* __restrict__ scalars_out);

__global__ void k_force_norm_final_reduce(int ns_h,
                                          const double* __restrict__ rz_partial,
                                          const double* __restrict__ l_partial,
                                          double* __restrict__ scalars_out);

__global__ void k_residuals_par_K(
    int jLocal_max_rz, int jLocal_max_boundary, int jLocal_lcfs, int mpol,
    int ntor, bool lthreed, int n_partitions, const double* __restrict__ frcc,
    const double* __restrict__ frss, const double* __restrict__ fzsc,
    const double* __restrict__ fzcs, const double* __restrict__ flsc,
    const double* __restrict__ flcs, double* __restrict__ partials_out);

__global__ void k_residuals_finalize_K(int n_partitions,
                                       const double* __restrict__ partials_in,
                                       double* __restrict__ scalars_out);

__global__ void k_tau_minmax(int total, const double* __restrict__ tau,
                             double* __restrict__ out2);

__global__ void k_apply_rz_pcr(int mnsize, int ns_total, int num_basis,
                               const int* __restrict__ jMin, int jMax,
                               const double* __restrict__ a_in,
                               const double* __restrict__ d_in,
                               const double* __restrict__ b_in,
                               double* __restrict__ c_inout);

__global__ void k_apply_rz_thomas_block(int mnsize, int ns_total, int num_basis,
                                        const int* __restrict__ jMin, int jMax,
                                        const double* __restrict__ a_in,
                                        const double* __restrict__ d_in,
                                        const double* __restrict__ b_in,
                                        double* __restrict__ c_inout);

__global__ void k_assemble_rz_preconditioner(
    int mpol, int ntor, int nfp, int ns_total, int ns_force_local, int nsMinF,
    int nsMinH, int nsMaxH, int jMax, int lcfs_owning, double edge_pedestal,
    double mult_fact_zc00, const double* __restrict__ d_arm,
    const double* __restrict__ d_brm, const double* __restrict__ d_azm,
    const double* __restrict__ d_bzm, const double* __restrict__ d_ard,
    const double* __restrict__ d_brd, const double* __restrict__ d_azd,
    const double* __restrict__ d_bzd, const double* __restrict__ d_cxd,
    double* __restrict__ d_aR, double* __restrict__ d_dR,
    double* __restrict__ d_bR, double* __restrict__ d_aZ,
    double* __restrict__ d_dZ, double* __restrict__ d_bZ,
    int* __restrict__ d_jMin);

}  // namespace vmecpp

#endif  // VMECPP_USE_CUDA

#endif  // VMECPP_VMEC_IDEAL_MHD_MODEL_FFT_TOROIDAL_CUDA_COMMON_CUH_
