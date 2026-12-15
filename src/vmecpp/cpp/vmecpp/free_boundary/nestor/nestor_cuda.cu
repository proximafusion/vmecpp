// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#include "vmecpp/free_boundary/nestor/nestor_cuda.h"

#ifdef VMECPP_USE_CUDA

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_format.h"
#include "vmecpp/common/fourier_basis_fast_toroidal/fourier_basis_fast_toroidal.h"
#include "vmecpp/common/sizes/sizes.h"
#include "vmecpp/free_boundary/mgrid_provider/mgrid_provider.h"

namespace vmecpp {

namespace {

constexpr int kOutScalars = 5;
constexpr int kMaxChebWorkers = 2048;

inline void CudaCheck(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::array<char, 256> msg{};
    std::snprintf(msg.data(), msg.size(),
                  "[nestor_cuda] CUDA error at %s: %s", what,
                  cudaGetErrorString(err));
    throw std::runtime_error(msg.data());
  }
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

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

 private:
  T* ptr_ = nullptr;
  std::size_t capacity_ = 0;
};

template <typename T>
class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;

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

 private:
  T* ptr_ = nullptr;
  std::size_t capacity_ = 0;
};

constexpr int kAxisymmetricToroidalImages = 64;
constexpr int kTaylorDegree = 4;
constexpr int kTaylorTerms = (kTaylorDegree + 1) * (kTaylorDegree + 2) / 2;
constexpr int kPowers = kTaylorDegree + 1;
constexpr int kHarmonics = 5;
constexpr double kMinBoundaryLogDecay = 17.0 * std::numbers::ln10;
constexpr int kMinTail = 8;
constexpr int kMaxTail = 4096;

__host__ __device__ constexpr int TaylorIndex(int i, int j) {
  return (i + j) * (i + j + 1) / 2 + j;
}

double EvaluateCmnPolynomialHost(int m, int n, double t) {
  const int k = std::abs(m - n);
  const int mu = std::min(m, n);
  const double x = 1.0 - 2.0 * t * t;
  double p_previous = 0.0;
  double p = 1.0;
  if (mu >= 1) {
    p_previous = 1.0;
    p = 0.5 * ((k + 2) * x + k);
    for (int j = 1; j < mu; ++j) {
      const double two_j_k = 2.0 * j + k;
      const double c_next = 2.0 * (j + 1) * (j + k + 1) * two_j_k;
      const double c_this =
          (two_j_k + 1.0) * ((two_j_k + 2.0) * two_j_k * x + k * k);
      const double c_previous = 2.0 * (j + k) * j * (two_j_k + 2.0);
      const double p_next = (c_this * p - c_previous * p_previous) / c_next;
      p_previous = p;
      p = p_next;
    }
  }
  const double sign = (std::max(0, n - m) % 2 == 0) ? 1.0 : -1.0;
  return sign * std::pow(t, k) * p;
}

struct Complex2 {
  double re;
  double im;
};

__device__ Complex2 CAdd(Complex2 a, Complex2 b) {
  return {a.re + b.re, a.im + b.im};
}

__device__ Complex2 CMul(Complex2 a, Complex2 b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

__device__ Complex2 CScale(Complex2 a, double s) {
  return {a.re * s, a.im * s};
}

__device__ double Vec2Dot(double a0, double a1, double b0, double b1) {
  return a0 * b0 + a1 * b1;
}

__device__ void ReduceBasisDevice(double& f1_0, double& f1_1, double& f2_0,
                                  double& f2_1) {
  for (int iteration = 0; iteration < 100; ++iteration) {
    if (Vec2Dot(f1_0, f1_1, f1_0, f1_1) > Vec2Dot(f2_0, f2_1, f2_0, f2_1)) {
      const double t0 = f1_0;
      const double t1 = f1_1;
      f1_0 = f2_0;
      f1_1 = f2_1;
      f2_0 = t0;
      f2_1 = t1;
      continue;
    }
    const double mu =
        nearbyint(Vec2Dot(f1_0, f1_1, f2_0, f2_1) / Vec2Dot(f1_0, f1_1, f1_0, f1_1));
    if (mu == 0.0) {
      break;
    }
    f2_0 -= mu * f1_0;
    f2_1 -= mu * f1_1;
  }
}

__device__ double DefectSpanDevice(double guu, double guv, double gvv,
                                   double auu, double auv, double avv,
                                   double normal_length, double poloidal_step,
                                   double toroidal_step) {
  const double ca = sqrt(guu);
  const double cb = 0.5 * guv / ca;
  const double cc = sqrt(gvv - cb * cb);
  double s0 = ca * poloidal_step;
  double s1 = 0.0;
  double l0 = cb * toroidal_step;
  double l1 = cc * toroidal_step;
  ReduceBasisDevice(s0, s1, l0, l1);
  const double b11 = auu / (ca * ca);
  const double b12 = (0.5 * auv - auu * cb / ca) / (ca * cc);
  const double b22 =
      (avv - auv * cb / ca + auu * cb * cb / (ca * ca)) / (cc * cc);
  const double curvature =
      (fabs(b11 + b22) + sqrt((b11 - b22) * (b11 - b22) + 4.0 * b12 * b12)) /
      normal_length;
  return sqrt(Vec2Dot(l0, l1, l0, l1)) * curvature;
}

__device__ double DefectFadeDevice(double span) {
  constexpr double kSpanFull = 0.5;
  constexpr double kSpanNone = 2.0;
  double x = (kSpanNone - span) / (kSpanNone - kSpanFull);
  x = fmin(1.0, fmax(0.0, x));
  return x * x * (3.0 - 2.0 * x);
}

struct TaylorPolyDevice {
  double c[kPowers][kPowers];
};

__device__ TaylorPolyDevice PolyMultiply(const TaylorPolyDevice& a,
                                         const TaylorPolyDevice& b) {
  TaylorPolyDevice out{};
  for (int i = 0; i < kPowers; ++i) {
    for (int j = 0; j < kPowers; ++j) {
      out.c[i][j] = 0.0;
    }
  }
  for (int i = 0; i < kPowers; ++i) {
    for (int j = 0; i + j < kPowers; ++j) {
      const double aij = a.c[i][j];
      if (aij == 0.0) {
        continue;
      }
      for (int k = 0; i + j + k < kPowers; ++k) {
        for (int l = 0; i + j + k + l < kPowers; ++l) {
          out.c[i + k][j + l] += aij * b.c[k][l];
        }
      }
    }
  }
  return out;
}

__device__ double PolyHomogeneous(const TaylorPolyDevice& a, int degree,
                                  const double* s_pow, const double* t_pow) {
  double sum = 0.0;
  for (int i = 0; i <= degree; ++i) {
    sum += a.c[i][degree - i] * s_pow[i] * t_pow[degree - i];
  }
  return sum;
}

__device__ void HarmonicLatticeSumsDevice(double e1_0, double e1_1, double e2_0,
                                          double e2_1,
                                          Complex2 out_sums[kHarmonics]) {
  constexpr double kReach2 = 7.0;
  constexpr double kPi = 3.14159265358979323846;
  const double scale = sqrt(fabs(e1_0 * e2_1 - e1_1 * e2_0));
  double f1_0 = e1_0 / scale;
  double f1_1 = e1_1 / scale;
  double f2_0 = e2_0 / scale;
  double f2_1 = e2_1 / scale;
  ReduceBasisDevice(f1_0, f1_1, f2_0, f2_1);
  const double det = f1_0 * f2_1 - f1_1 * f2_0;
  const double dual0_0 = f2_1 / det;
  const double dual0_1 = -f2_0 / det;
  const double dual1_0 = -f1_1 / det;
  const double dual1_1 = f1_0 / det;
  const double area = fabs(det);

  Complex2 direct[kHarmonics];
  Complex2 reciprocal[kHarmonics];
  for (int q = 0; q < kHarmonics; ++q) {
    direct[q] = {0.0, 0.0};
    reciprocal[q] = {0.0, 0.0};
  }

  for (int side = 0; side < 2; ++side) {
    const double b1_0 = (side == 0) ? f1_0 : dual0_0;
    const double b1_1 = (side == 0) ? f1_1 : dual0_1;
    const double b2_0 = (side == 0) ? f2_0 : dual1_0;
    const double b2_1 = (side == 0) ? f2_1 : dual1_1;
    const double g11 = Vec2Dot(b1_0, b1_1, b1_0, b1_1);
    const double g22 = Vec2Dot(b2_0, b2_1, b2_0, b2_1);
    const double g12 = Vec2Dot(b1_0, b1_1, b2_0, b2_1);
    const double gram = g11 * g22 - g12 * g12;
    const int ni = static_cast<int>(ceil(sqrt(kReach2 * g22 / gram)));
    const int nj = static_cast<int>(ceil(sqrt(kReach2 * g11 / gram)));
    for (int i = 0; i <= ni; ++i) {
      for (int j = -nj; j <= nj; ++j) {
        if (i == 0 && j <= 0) {
          continue;
        }
        const double wx = i * b1_0 + j * b2_0;
        const double wy = i * b1_1 + j * b2_1;
        const double r2 = wx * wx + wy * wy;
        if (r2 > kReach2) {
          continue;
        }
        const double x = kPi * r2;
        const double x_inv = 1.0 / x;
        double gamma[kHarmonics + 2];
        const double ex = exp(-x);
        const double sx = sqrt(x);
        gamma[1] = sqrt(kPi) * erfc(sx);
        gamma[0] = 2.0 * (ex / sx - gamma[1]);
        double order = 0.5;
        double x_power = sx;
        for (int m = 2; m < kHarmonics + 2; ++m) {
          gamma[m] = order * gamma[m - 1] + x_power * ex;
          order += 1.0;
          x_power *= x;
        }
        const Complex2 w = {wx, wy};
        const Complex2 w2 = CMul(w, w);
        Complex2 w_power = {1.0, 0.0};
        if (side == 0) {
          double factor = sx;
          for (int q = 0; q < kHarmonics; ++q) {
            direct[q] = CAdd(direct[q], CScale(w_power, factor * gamma[q]));
            w_power = CMul(w_power, w2);
            factor *= x_inv;
          }
        } else {
          double factor = sx * x_inv * x_inv;
          for (int q = 0; q < kHarmonics; ++q) {
            reciprocal[q] =
                CAdd(reciprocal[q], CScale(w_power, factor * gamma[q + 2]));
            w_power = CMul(w_power, w2);
            factor *= x_inv;
          }
        }
      }
    }
  }

  double pi_over_gamma = -0.5 / kPi;
  const double scale3 = scale * scale * scale;
  for (int q = 0; q < kHarmonics; ++q) {
    const double sign = (q % 2 == 0) ? 1.0 : -1.0;
    Complex2 total =
        CScale(CAdd(direct[q], CScale(reciprocal[q], sign / area)), 2.0);
    if (q == 0) {
      total.re += 2.0 - 2.0 / (3.0 * area);
    }
    out_sums[q] = CScale(total, area * pi_over_gamma * scale3);
    pi_over_gamma *= kPi / (q - 0.5);
  }
}

__global__ void k_nestor_surface_geometry(
    int n_cfg, int plasma_mpol, int plasma_ntor, int vac_mpol, int vac_ntor,
    int vac_nfp, int vac_mnyq2_plus_1, int nThetaEven, int nThetaReduced,
    int nZeta, int sign_of_jacobian,
    const std::uint8_t* __restrict__ vac_active,
    const std::uint8_t* __restrict__ vac_full,
    const double* __restrict__ d_lcfs_rcc,
    const double* __restrict__ d_lcfs_rss,
    const double* __restrict__ d_lcfs_zsc,
    const double* __restrict__ d_lcfs_zcs,
    const double* __restrict__ d_cosmu, const double* __restrict__ d_sinmu,
    const double* __restrict__ d_cosmum, const double* __restrict__ d_sinmum,
    const double* __restrict__ d_cosnv, const double* __restrict__ d_sinnv,
    const double* __restrict__ d_cosnvn, const double* __restrict__ d_sinnvn,
    const double* __restrict__ d_cos_phi, const double* __restrict__ d_sin_phi,
    double* __restrict__ d_r1b, double* __restrict__ d_z1b,
    double* __restrict__ d_rzb2, double* __restrict__ d_rcosuv,
    double* __restrict__ d_rsinuv, double* __restrict__ d_rub,
    double* __restrict__ d_rvb, double* __restrict__ d_zub,
    double* __restrict__ d_zvb, double* __restrict__ d_ruu,
    double* __restrict__ d_ruv, double* __restrict__ d_rvv,
    double* __restrict__ d_zuu, double* __restrict__ d_zuv,
    double* __restrict__ d_zvv, double* __restrict__ d_snr,
    double* __restrict__ d_snv, double* __restrict__ d_snz,
    double* __restrict__ d_guu, double* __restrict__ d_guv,
    double* __restrict__ d_gvv, double* __restrict__ d_auu,
    double* __restrict__ d_auv, double* __restrict__ d_avv,
    double* __restrict__ d_drv) {
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || vac_active[cfg] == 0) {
    return;
  }
  const int num_zt = nThetaReduced * nZeta;
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (kl >= num_zt) {
    return;
  }

  const bool full = (vac_full[cfg] != 0);
  const int l = kl / nZeta;
  const int k = kl % nZeta;
  const int vac_mnsize = vac_mpol * (vac_ntor + 1);
  const std::size_t lcfs_base = static_cast<std::size_t>(cfg) * vac_mnsize;

  double r1b = 0.0;
  double z1b = 0.0;
  double rub = 0.0;
  double rvb = 0.0;
  double zub = 0.0;
  double zvb = 0.0;
  double ruu = 0.0;
  double ruv = 0.0;
  double rvv = 0.0;
  double zuu = 0.0;
  double zuv = 0.0;
  double zvv = 0.0;

  const int n_limit = (plasma_ntor < vac_ntor) ? plasma_ntor : vac_ntor;
  const int m_limit = (plasma_mpol < vac_mpol) ? plasma_mpol : vac_mpol;

  for (int n = 0; n <= n_limit; ++n) {
    const double n_sq = static_cast<double>(n * vac_nfp) * (n * vac_nfp);
    double rmkcc = 0.0;
    double rmkss = 0.0;
    double zmksc = 0.0;
    double zmkcs = 0.0;
    double rmkcc_m = 0.0;
    double rmkss_m = 0.0;
    double zmksc_m = 0.0;
    double zmkcs_m = 0.0;
    double rmkcc_mm = 0.0;
    double rmkss_mm = 0.0;
    double zmksc_mm = 0.0;
    double zmkcs_mm = 0.0;

    for (int m = 0; m < m_limit; ++m) {
      const std::size_t idx_mn = lcfs_base + static_cast<std::size_t>(n * vac_mpol + m);
      const int idx_lm = l * vac_mnyq2_plus_1 + m;
      const double cosmu = d_cosmu[idx_lm];
      const double sinmu = d_sinmu[idx_lm];
      const double cosmum = d_cosmum[idx_lm];
      const double sinmum = d_sinmum[idx_lm];

      const double rcc = d_lcfs_rcc[idx_mn];
      const double rss = d_lcfs_rss[idx_mn];
      const double zsc = d_lcfs_zsc[idx_mn];
      const double zcs = d_lcfs_zcs[idx_mn];

      rmkcc += rcc * cosmu;
      rmkss += rss * sinmu;
      zmksc += zsc * sinmu;
      zmkcs += zcs * cosmu;

      rmkcc_m += rcc * sinmum;
      rmkss_m += rss * cosmum;
      zmksc_m += zsc * cosmum;
      zmkcs_m += zcs * sinmum;

      if (full) {
        const double m_sq = static_cast<double>(m * m);
        rmkcc_mm += rcc * (-m_sq * cosmu);
        rmkss_mm += rss * (-m_sq * sinmu);
        zmksc_mm += zsc * (-m_sq * sinmu);
        zmkcs_mm += zcs * (-m_sq * cosmu);
      }
    }

    const int idx_nk = n * nZeta + k;
    const double cosnv = d_cosnv[idx_nk];
    const double sinnv = d_sinnv[idx_nk];
    const double cosnvn = d_cosnvn[idx_nk];
    const double sinnvn = d_sinnvn[idx_nk];

    r1b += rmkcc * cosnv + rmkss * sinnv;
    z1b += zmksc * cosnv + zmkcs * sinnv;
    rub += rmkcc_m * cosnv + rmkss_m * sinnv;
    rvb += rmkcc * sinnvn + rmkss * cosnvn;
    zub += zmksc_m * cosnv + zmkcs_m * sinnv;
    zvb += zmksc * sinnvn + zmkcs * cosnvn;

    if (full) {
      const double cosnvnn = -n_sq * cosnv;
      const double sinnvnn = -n_sq * sinnv;
      ruu += rmkcc_mm * cosnv + rmkss_mm * sinnv;
      ruv += rmkcc_m * sinnvn + rmkss_m * cosnvn;
      rvv += rmkcc * cosnvnn + rmkss * sinnvnn;
      zuu += zmksc_mm * cosnv + zmkcs_mm * sinnv;
      zuv += zmksc_m * sinnvn + zmkcs_m * cosnvn;
      zvv += zmksc * cosnvnn + zmkcs * sinnvnn;
    }
  }

  const int nuv_full = nThetaEven * nZeta;
  const std::size_t full_off = static_cast<std::size_t>(cfg) * nuv_full;
  const std::size_t red_off = static_cast<std::size_t>(cfg) * num_zt;

  d_r1b[full_off + kl] = r1b;
  d_z1b[full_off + kl] = z1b;
  d_rub[red_off + kl] = rub;
  d_rvb[red_off + kl] = rvb;
  d_zub[red_off + kl] = zub;
  d_zvb[red_off + kl] = zvb;

  const double sgn = static_cast<double>(sign_of_jacobian);
  const double snr = sgn * r1b * zub;
  const double snv = sgn * (rub * zvb - zub * rvb);
  const double snz = -sgn * r1b * rub;
  const double guu = rub * rub + zub * zub;
  const double guv = 2.0 * (rub * rvb + zub * zvb) / vac_nfp;
  const double gvv = (rvb * rvb + r1b * r1b + zvb * zvb) /
                     (static_cast<double>(vac_nfp) * vac_nfp);

  d_snr[red_off + kl] = snr;
  d_snv[red_off + kl] = snv;
  d_snz[red_off + kl] = snz;
  d_guu[red_off + kl] = guu;
  d_guv[red_off + kl] = guv;
  d_gvv[red_off + kl] = gvv;

  if (full) {
    d_ruu[red_off + kl] = ruu;
    d_ruv[red_off + kl] = ruv;
    d_rvv[red_off + kl] = rvv;
    d_zuu[red_off + kl] = zuu;
    d_zuv[red_off + kl] = zuv;
    d_zvv[red_off + kl] = zvv;

    d_auu[red_off + kl] = 0.5 * (ruu * snr + zuu * snz);
    d_auv[red_off + kl] = (ruv * snr + rub * snv + zuv * snz) / vac_nfp;
    d_avv[red_off + kl] =
        (rvb * snv + 0.5 * ((rvv - r1b) * snr + zvv * snz)) /
        (static_cast<double>(vac_nfp) * vac_nfp);
    d_drv[red_off + kl] = -(r1b * snr + z1b * snz);

    const double rzb2 = r1b * r1b + z1b * z1b;
    d_rzb2[full_off + kl] = rzb2;
    d_rcosuv[full_off + kl] = r1b * d_cos_phi[k];
    d_rsinuv[full_off + kl] = r1b * d_sin_phi[k];

    if (l >= 1 && l < nThetaReduced - 1) {
      const int l_rev = (nThetaEven - l) % nThetaEven;
      const int k_rev = (nZeta - k) % nZeta;
      const int kl_rev = l_rev * nZeta + k_rev;
      d_r1b[full_off + kl_rev] = r1b;
      d_z1b[full_off + kl_rev] = -z1b;
      d_rzb2[full_off + kl_rev] = rzb2;
      d_rcosuv[full_off + kl_rev] = r1b * d_cos_phi[k_rev];
      d_rsinuv[full_off + kl_rev] = r1b * d_sin_phi[k_rev];
    }
  }
}

__global__ void k_nestor_taylor(
    int n_cfg, int plasma_mpol, int plasma_ntor, int vac_mpol, int vac_ntor,
    int vac_mnyq2_plus_1, int nThetaReduced, int nZeta,
    const std::uint8_t* __restrict__ vac_active,
    const std::uint8_t* __restrict__ vac_full,
    const double* __restrict__ d_lcfs_rcc,
    const double* __restrict__ d_lcfs_rss,
    const double* __restrict__ d_lcfs_zsc,
    const double* __restrict__ d_lcfs_zcs,
    const double* __restrict__ d_cosmu, const double* __restrict__ d_sinmu,
    const double* __restrict__ d_cosnv, const double* __restrict__ d_sinnv,
    double* __restrict__ d_rtay, double* __restrict__ d_ztay) {
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || vac_active[cfg] == 0 || vac_full[cfg] == 0) {
    return;
  }
  const int num_zt = nThetaReduced * nZeta;
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (kl >= num_zt) {
    return;
  }

  constexpr double kFactorial[kTaylorDegree + 1] = {1.0, 1.0, 2.0, 6.0, 24.0};
  const int l = kl / nZeta;
  const int k = kl % nZeta;
  const int vac_mnsize = vac_mpol * (vac_ntor + 1);
  const std::size_t lcfs_base = static_cast<std::size_t>(cfg) * vac_mnsize;

  double rtay[kTaylorTerms];
  double ztay[kTaylorTerms];
  for (int t = 0; t < kTaylorTerms; ++t) {
    rtay[t] = 0.0;
    ztay[t] = 0.0;
  }

  const int n_limit = (plasma_ntor < vac_ntor) ? plasma_ntor : vac_ntor;
  const int m_limit = (plasma_mpol < vac_mpol) ? plasma_mpol : vac_mpol;

  for (int n = 0; n <= n_limit; ++n) {
    double pol0[kTaylorDegree + 1] = {};
    double pol1[kTaylorDegree + 1] = {};
    double pol2[kTaylorDegree + 1] = {};
    double pol3[kTaylorDegree + 1] = {};
    for (int m = 0; m < m_limit; ++m) {
      const std::size_t idx_mn = lcfs_base + static_cast<std::size_t>(n * vac_mpol + m);
      const double cos_mu = d_cosmu[l * vac_mnyq2_plus_1 + m];
      const double sin_mu = d_sinmu[l * vac_mnyq2_plus_1 + m];
      const double d_cos[4] = {cos_mu, -sin_mu, -cos_mu, sin_mu};
      const double d_sin[4] = {sin_mu, cos_mu, -sin_mu, -cos_mu};
      const double rcc = d_lcfs_rcc[idx_mn];
      const double rss = d_lcfs_rss[idx_mn];
      const double zsc = d_lcfs_zsc[idx_mn];
      const double zcs = d_lcfs_zcs[idx_mn];
      double m_power = 1.0;
      for (int i = 0; i <= kTaylorDegree; ++i) {
        const double c = m_power * d_cos[i & 3];
        const double s = m_power * d_sin[i & 3];
        pol0[i] += rcc * c;
        pol1[i] += rss * s;
        pol2[i] += zsc * s;
        pol3[i] += zcs * c;
        m_power *= static_cast<double>(m);
      }
    }

    const double cos_nv = d_cosnv[n * nZeta + k];
    const double sin_nv = d_sinnv[n * nZeta + k];
    const double d_cos[4] = {cos_nv, -sin_nv, -cos_nv, sin_nv};
    const double d_sin[4] = {sin_nv, cos_nv, -sin_nv, -cos_nv};
    double n_power = 1.0;
    for (int j = 0; j <= kTaylorDegree; ++j) {
      const double c = n_power * d_cos[j & 3];
      const double s = n_power * d_sin[j & 3];
      for (int i = 0; i + j <= kTaylorDegree; ++i) {
        const double r = pol0[i] * c + pol1[i] * s;
        const double z = pol2[i] * c + pol3[i] * s;
        const double norm = 1.0 / (kFactorial[i] * kFactorial[j]);
        const int idx = TaylorIndex(i, j);
        rtay[idx] += norm * r;
        ztay[idx] += norm * z;
      }
      n_power *= static_cast<double>(n);
    }
  }

  const std::size_t out_base =
      (static_cast<std::size_t>(cfg) * num_zt + kl) * kTaylorTerms;
  for (int t = 0; t < kTaylorTerms; ++t) {
    d_rtay[out_base + t] = rtay[t];
    d_ztay[out_base + t] = ztay[t];
  }
}

__global__ void k_nestor_build_axis_xyz(
    int n_cfg, int nZeta, int nvper_ext,
    const std::uint8_t* __restrict__ vac_active,
    const double* __restrict__ d_raxis, const double* __restrict__ d_zaxis,
    const double* __restrict__ d_cos_phi, const double* __restrict__ d_sin_phi,
    double* __restrict__ d_axis_xyz) {
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || vac_active[cfg] == 0) {
    return;
  }
  const int n_segs = nZeta * nvper_ext;
  const int seg = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (seg >= n_segs) {
    return;
  }

  constexpr double kTwoPi = 2.0 * 3.14159265358979323846;
  const std::size_t ax_in = static_cast<std::size_t>(cfg) * nZeta;
  const std::size_t ax_out = static_cast<std::size_t>(cfg) * 7 * n_segs;

  auto point_xyz = [&](int idx, double& x, double& y, double& z) {
    if (idx == n_segs) {
      x = d_raxis[ax_in] * d_cos_phi[0];
      y = d_raxis[ax_in] * d_sin_phi[0];
      z = d_zaxis[ax_in];
      return;
    }
    const int p = idx / nZeta;
    const int k = idx % nZeta;
    const double x0 = d_raxis[ax_in + k] * d_cos_phi[k];
    const double y0 = d_raxis[ax_in + k] * d_sin_phi[k];
    z = d_zaxis[ax_in + k];
    if (p == 0) {
      x = x0;
      y = y0;
    } else {
      const double angle = (kTwoPi / nvper_ext) * p;
      const double cp = cos(angle);
      const double sp = sin(angle);
      x = cp * x0 - sp * y0;
      y = sp * x0 + cp * y0;
    }
  };

  double x0 = 0.0;
  double y0 = 0.0;
  double z0 = 0.0;
  double x1 = 0.0;
  double y1 = 0.0;
  double z1 = 0.0;
  point_xyz(seg, x0, y0, z0);
  point_xyz(seg + 1, x1, y1, z1);
  const double dx = x1 - x0;
  const double dy = y1 - y0;
  const double dz = z1 - z0;

  double* dst = d_axis_xyz + ax_out + static_cast<std::size_t>(seg) * 7;
  dst[0] = x0;
  dst[1] = y0;
  dst[2] = z0;
  dst[3] = dx;
  dst[4] = dy;
  dst[5] = dz;
  dst[6] = dx * dx + dy * dy + dz * dz;
}

__device__ void InterpWeights4(double u, int nodes, double w[4]) {
  if (nodes == 4) {
    w[0] = -(u - 1.0) * (u - 2.0) * (u - 3.0) / 6.0;
    w[1] = u * (u - 2.0) * (u - 3.0) / 2.0;
    w[2] = -u * (u - 1.0) * (u - 3.0) / 2.0;
    w[3] = u * (u - 1.0) * (u - 2.0) / 6.0;
    return;
  }
  for (int i = 0; i < 4; ++i) {
    w[i] = 0.0;
  }
  for (int i = 0; i < nodes; ++i) {
    double prod = 1.0;
    for (int j = 0; j < nodes; ++j) {
      if (i != j) {
        prod *= (u - j) / static_cast<double>(i - j);
      }
    }
    w[i] = prod;
  }
}

__global__ void k_nestor_external_field(
    int n_cfg, int nThetaEven, int nThetaReduced, int nZeta, int nvper_ext,
    bool use_smem_axis, int numR, double minR, double maxR, double deltaR,
    int numZ, double minZ, double maxZ, double deltaZ,
    const std::uint8_t* __restrict__ vac_active,
    const int* __restrict__ d_phi_grid_idx,
    const double* __restrict__ d_mgrid_bR,
    const double* __restrict__ d_mgrid_bP,
    const double* __restrict__ d_mgrid_bZ,
    const double* __restrict__ d_cos_phi, const double* __restrict__ d_sin_phi,
    double net_toroidal_current,
    const double* __restrict__ d_axis_xyz, const double* __restrict__ d_r1b,
    const double* __restrict__ d_z1b, const double* __restrict__ d_rub,
    const double* __restrict__ d_rvb, const double* __restrict__ d_zub,
    const double* __restrict__ d_zvb, const double* __restrict__ d_snr,
    const double* __restrict__ d_snv, const double* __restrict__ d_snz,
    double* __restrict__ d_ef_bsubu, double* __restrict__ d_ef_bsubv,
    double* __restrict__ d_ef_bdotn, int* __restrict__ d_exceed_flags) {
  extern __shared__ double s_axis_seg[];
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || vac_active[cfg] == 0) {
    return;
  }
  const int n_segs = nZeta * nvper_ext;
  const double* g_ax =
      d_axis_xyz + static_cast<std::size_t>(cfg) * 7 * n_segs;
  if (use_smem_axis) {
    const int total_ax = 7 * n_segs;
    for (int i = static_cast<int>(threadIdx.x); i < total_ax;
         i += static_cast<int>(blockDim.x)) {
      s_axis_seg[i] = g_ax[i];
    }
    __syncthreads();
  }
  const double* ax = use_smem_axis ? s_axis_seg : g_ax;

  const int num_zt = nThetaReduced * nZeta;
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (kl >= num_zt) {
    return;
  }

  const int nuv_full = nThetaEven * nZeta;
  const std::size_t full_off = static_cast<std::size_t>(cfg) * nuv_full;
  const std::size_t red_off = static_cast<std::size_t>(cfg) * num_zt;

  const int k_zeta = kl % nZeta;
  const int k_phi = d_phi_grid_idx[k_zeta];
  const double r_raw = d_r1b[full_off + kl];
  const double z_raw = d_z1b[full_off + kl];

  if (r_raw < minR || r_raw > maxR) {
    d_exceed_flags[cfg * 2 + 0] = 1;
  }
  if (z_raw < minZ || z_raw > maxZ) {
    d_exceed_flags[cfg * 2 + 1] = 1;
  }

  const double r = fmax(minR, fmin(r_raw, maxR));
  const double z = fmax(minZ, fmin(z_raw, maxZ));
  const int r_nodes = (numR < 4) ? numR : 4;
  const int z_nodes = (numZ < 4) ? numZ : 4;
  const double r_index = (r - minR) / deltaR;
  const double z_index = (z - minZ) / deltaZ;
  int r_start = static_cast<int>(floor(r_index)) - 1;
  int z_start = static_cast<int>(floor(z_index)) - 1;
  r_start = max(0, min(r_start, numR - r_nodes));
  z_start = max(0, min(z_start, numZ - z_nodes));

  double rw[4];
  double zw[4];
  InterpWeights4(r_index - r_start, r_nodes, rw);
  InterpWeights4(z_index - z_start, z_nodes, zw);

  double interp_br = 0.0;
  double interp_bp = 0.0;
  double interp_bz = 0.0;
  for (int j = 0; j < z_nodes; ++j) {
    for (int i = 0; i < r_nodes; ++i) {
      const int idx = (k_phi * numZ + z_start + j) * numR + r_start + i;
      const double w = rw[i] * zw[j];
      interp_br += w * d_mgrid_bR[idx];
      interp_bp += w * d_mgrid_bP[idx];
      interp_bz += w * d_mgrid_bZ[idx];
    }
  }

  // net_toroidal_current is passed directly from Nestor::update.
  const double magnetic_field_scale = 1.0e-7 * net_toroidal_current * 2.0;

  const double cphi = d_cos_phi[k_zeta];
  const double sphi = d_sin_phi[k_zeta];
  const double sx = r_raw * cphi;
  const double sy = r_raw * sphi;
  const double sz = z_raw;

  double bx = 0.0;
  double by = 0.0;
  double bz = 0.0;
  for (int seg = 0; seg < n_segs; ++seg) {
    const double* s_ptr = ax + seg * 7;
    const double x0 = s_ptr[0];
    const double y0 = s_ptr[1];
    const double z0 = s_ptr[2];
    const double dx = s_ptr[3];
    const double dy = s_ptr[4];
    const double dz = s_ptr[5];
    const double seg_len2 = s_ptr[6];

    const double rix = sx - x0;
    const double riy = sy - y0;
    const double riz = sz - z0;
    const double ri = sqrt(rix * rix + riy * riy + riz * riz);

    const double rfx = rix - dx;
    const double rfy = riy - dy;
    const double rfz = riz - dz;
    const double rf = sqrt(rfx * rfx + rfy * rfy + rfz * rfz);

    const double sum_r = ri + rf;
    const double mag =
        magnetic_field_scale * sum_r / (ri * rf * (sum_r * sum_r - seg_len2));
    bx += mag * (dy * riz - dz * riy);
    by += mag * (dz * rix - dx * riz);
    bz += mag * (dx * riy - dy * rix);
  }

  const double curtor_br = cphi * bx + sphi * by;
  const double curtor_bp = cphi * by - sphi * bx;
  const double curtor_bz = bz;

  const double full_br = interp_br + curtor_br;
  const double full_bp = interp_bp + curtor_bp;
  const double full_bz = interp_bz + curtor_bz;

  d_ef_bsubu[red_off + kl] =
      full_br * d_rub[red_off + kl] + full_bz * d_zub[red_off + kl];
  d_ef_bsubv[red_off + kl] = full_br * d_rvb[red_off + kl] +
                             full_bz * d_zvb[red_off + kl] + full_bp * r_raw;
  d_ef_bdotn[red_off + kl] =
      -(full_br * d_snr[red_off + kl] + full_bp * d_snv[red_off + kl] +
        full_bz * d_snz[red_off + kl]);
}

__device__ double ComputeT0Device(double a, double b2, double c) {
  const double big_a = a + b2 + c;
  const double root = 2.0 * sqrt(a * c);
  const double determinant = (root - b2) * (root + b2);
  const double hi = 2.0 * c + b2;
  const double lo = 2.0 * a + b2;
  const double sqrt_ca = 2.0 * sqrt(c * big_a);
  const double sqrt_aa = 2.0 * sqrt(a * big_a);
  const double numerator =
      (hi >= 0.0) ? (sqrt_ca + hi) : (determinant / (sqrt_ca - hi));
  const double denominator =
      (lo >= 0.0) ? (determinant / (sqrt_aa + lo)) : (sqrt_aa - lo);
  return log(numerator / denominator) / sqrt(big_a);
}

__global__ void k_nestor_singular_moments(
    int n_cfg, int num_zt, int kL, int k_stride,
    const std::uint8_t* __restrict__ vac_active,
    const std::uint8_t* __restrict__ vac_full,
    const double* __restrict__ d_guu, const double* __restrict__ d_guv,
    const double* __restrict__ d_gvv, const double* __restrict__ d_auu,
    const double* __restrict__ d_auv, const double* __restrict__ d_avv,
    const double* __restrict__ d_factors, double* __restrict__ d_scratch,
    double* __restrict__ d_M_p, double* __restrict__ d_M_m,
    double* __restrict__ d_S_p, double* __restrict__ d_S_m) {
  const int worker_id = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int num_workers = static_cast<int>(gridDim.x * blockDim.x);
  const int num_batches8 = (num_zt + 7) / 8;
  const int total_groups = n_cfg * 2 * num_batches8;
  const int worker_group = worker_id / 8;
  const int num_worker_groups = num_workers / 8;
  const int point = worker_id & 7;

  const double* f_sub2 = d_factors + 0 * k_stride;
  const double* f_sub1 = d_factors + 1 * k_stride;
  const double* f_diag = d_factors + 2 * k_stride;
  const double* f_sup1 = d_factors + 3 * k_stride;
  const double* f_sup2 = d_factors + 4 * k_stride;
  const double* f_rhs = d_factors + 5 * k_stride;

  double* s_u1 = d_scratch + static_cast<std::size_t>(0) * k_stride * num_workers;
  double* s_u2 = d_scratch + static_cast<std::size_t>(1) * k_stride * num_workers;
  double* s_mo = d_scratch + static_cast<std::size_t>(2) * k_stride * num_workers;

  for (int grp = worker_group; grp < total_groups; grp += num_worker_groups) {
    const int cfg = grp / (2 * num_batches8);
    if (vac_active[cfg] == 0) {
      continue;
    }
    const int rem = grp % (2 * num_batches8);
    const int sign_idx = rem / num_batches8;
    const int batch8 = rem % num_batches8;
    const int first = batch8 * 8;
    const int kl = min(first + point, num_zt - 1);
    const double b2_sign = (sign_idx == 0) ? 1.0 : -1.0;

    const std::size_t red_idx = static_cast<std::size_t>(cfg) * num_zt + kl;
    const double a = d_guu[red_idx];
    const double b2_kl = b2_sign * d_guv[red_idx];
    const double c = d_gvv[red_idx];

    const double big_a = a + b2_kl + c;
    const double d_val = c - a;
    const double half_a_plus_b = 0.5 * big_a + (a - b2_kl + c);
    const double sqrt_q_plus = 2.0 * sqrt(c);
    const double sqrt_q_minus = 2.0 * sqrt(a);
    const double m0 = ComputeT0Device(a, b2_kl, c);
    const double m1 = (sqrt_q_plus - sqrt_q_minus - d_val * m0) / big_a;

    const double semi_major =
        0.5 * (sqrt_q_plus + sqrt_q_minus) / sqrt(big_a);
    const double semi_minor =
        sqrt(fmax(2.0 * sqrt(a * c) - b2_kl, 0.0) / big_a);
    const double log_rho = log(semi_major + semi_minor);
    int tail = kMaxTail;
    if (log_rho > 0.0) {
      tail = static_cast<int>(
          fmin(static_cast<double>(kMaxTail), ceil(kMinBoundaryLogDecay / log_rho)));
    }
    tail = max(kMinTail, tail);
    tail = max(tail, __shfl_xor_sync(0xffffffffU, tail, 1));
    tail = max(tail, __shfl_xor_sync(0xffffffffU, tail, 2));
    tail = max(tail, __shfl_xor_sync(0xffffffffU, tail, 4));

    auto at = [&](double* base, int k) -> double& {
      return base[static_cast<std::size_t>(k) * num_workers + worker_id];
    };

    at(s_u1, 0) = 0.0;
    at(s_u1, 1) = 0.0;
    at(s_u2, 0) = 0.0;
    at(s_u2, 1) = 0.0;
    at(s_mo, 0) = m0;
    at(s_mo, 1) = m1;

    const int k_top = kL + tail;
    double u1_km2 = 0.0;
    double u1_km1 = 0.0;
    double u2_km2 = 0.0;
    double u2_km1 = 0.0;
    double mo_km2 = m0;
    double mo_km1 = m1;

    for (int k = 2; k <= k_top; ++k) {
      const double sign = ((k & 1) == 0) ? 1.0 : -1.0;
      const double sub2 = big_a * f_sub2[k];
      const double sub1 = d_val * f_sub1[k] - u1_km2 * sub2;
      const double inv_piv =
          1.0 / (half_a_plus_b - big_a * f_diag[k] - u2_km2 * sub2 -
                 u1_km1 * sub1);
      const double u1_k = (d_val * f_sup1[k] - u2_km1 * sub1) * inv_piv;
      const double u2_k = big_a * f_sup2[k] * inv_piv;
      const double mo_k =
          (-(sqrt_q_plus + sign * sqrt_q_minus) * f_rhs[k] - mo_km2 * sub2 -
           mo_km1 * sub1) *
          inv_piv;

      at(s_u1, k) = u1_k;
      at(s_u2, k) = u2_k;
      at(s_mo, k) = mo_k;

      u1_km2 = u1_km1;
      u1_km1 = u1_k;
      u2_km2 = u2_km1;
      u2_km1 = u2_k;
      mo_km2 = mo_km1;
      mo_km1 = mo_k;
    }

    double mo_kp2 = 0.0;
    double mo_kp1 = 0.0;
    {
      const int k1 = k_top + 1;
      const double s1 = ((k1 & 1) == 0) ? 1.0 : -1.0;
      mo_kp1 = -(1.0 / sqrt_q_plus + s1 / sqrt_q_minus) * f_rhs[k1];
      const int k2 = k_top + 2;
      const double s2 = ((k2 & 1) == 0) ? 1.0 : -1.0;
      mo_kp2 = -(1.0 / sqrt_q_plus + s2 / sqrt_q_minus) * f_rhs[k2];
    }

    for (int k = k_top; k >= 2; --k) {
      const double val =
          at(s_mo, k) - (at(s_u1, k) * mo_kp1 + at(s_u2, k) * mo_kp2);
      if (k <= kL) {
        at(s_mo, k) = val;
      }
      mo_kp2 = mo_kp1;
      mo_kp1 = val;
    }

    if (first + point < num_zt) {
      double* dst_M = (sign_idx == 0) ? d_M_p : d_M_m;
      const std::size_t m_base =
          static_cast<std::size_t>(cfg) * (kL + 1) * num_zt;
      for (int k = 0; k <= kL; ++k) {
        dst_M[m_base + static_cast<std::size_t>(k) * num_zt + kl] = at(s_mo, k);
      }

      if (vac_full[cfg] != 0) {
        const double A_curv = d_auu[red_idx];
        const double B2_curv = b2_sign * d_auv[red_idx];
        const double C_curv = d_avv[red_idx];
        const double am_opp = a - b2_kl + c;
        const double delta4 = big_a * am_opp - d_val * d_val;
        const double Ap_c = A_curv + B2_curv + C_curv;
        const double Am_opp = A_curv - B2_curv + C_curv;
        const double D_c = C_curv - A_curv;

        const double R1 = (Ap_c * (delta4 - d_val * d_val) / big_a -
                           Am_opp * big_a + 2.0 * D_c * d_val) /
                          delta4;
        const double R0 = (-Ap_c * am_opp * d_val / big_a - Am_opp * d_val +
                           2.0 * D_c * am_opp) /
                          delta4;
        const double Ra1 = Ap_c / big_a;
        const double at_plus = -(R0 + R1) / sqrt_q_plus;
        const double at_minus = (R0 - R1) / sqrt_q_minus;

        double* dst_S = (sign_idx == 0) ? d_S_p : d_S_m;
        double n_km2 = 0.0;
        double n_km1 = 0.0;
        for (int k = 0; k <= kL; ++k) {
          const double mk = at(s_mo, k);
          const double n_k = (k == 0 ? 1.0 : 2.0) * mk + n_km2;
          dst_S[m_base + static_cast<std::size_t>(k) * num_zt + kl] =
              R1 * k * 0.5 * (n_k + n_km2) + Ra1 * mk + R0 * k * n_km1 +
              at_plus + (((k & 1) == 0) ? at_minus : -at_minus);
          n_km2 = n_km1;
          n_km1 = n_k;
        }
      }
    }
  }
}

__global__ void k_nestor_singular_bvec(
    int n_cfg, int mf, int nf, int vac_mnyq2_plus_1, int nThetaReduced,
    int nZeta, const std::uint8_t* __restrict__ vac_active,
    const double* __restrict__ d_cosmu, const double* __restrict__ d_sinmu,
    const double* __restrict__ d_cosnv, const double* __restrict__ d_sinnv,
    const double* __restrict__ d_wInt, const double* __restrict__ d_bdotn,
    const double* __restrict__ d_gamma_scaled, const double* __restrict__ d_M_p,
    const double* __restrict__ d_M_m, double* __restrict__ d_si_bvec_sin) {
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || vac_active[cfg] == 0) {
    return;
  }
  const int mode_idx = static_cast<int>(blockIdx.x);
  const int total_modes = (mf + 1) * (nf + 1);
  if (mode_idx >= total_modes) {
    return;
  }
  const int n = mode_idx / (mf + 1);
  const int m = mode_idx % (mf + 1);
  const int kL = mf + nf;
  const int mnpd = (mf + 1) * (2 * nf + 1);
  const int num_zt = nThetaReduced * nZeta;
  const int tid = static_cast<int>(threadIdx.x);

  if (tid == 0 && m == 0 && n > 0) {
    d_si_bvec_sin[static_cast<std::size_t>(cfg) * mnpd + (nf - n) * (mf + 1)] =
        0.0;
  }

  const std::size_t m_base =
      static_cast<std::size_t>(cfg) * (kL + 1) * num_zt;
  const std::size_t red_off = static_cast<std::size_t>(cfg) * num_zt;

  double acc_pos = 0.0;
  double acc_neg = 0.0;

  for (int kl = tid; kl < num_zt; kl += static_cast<int>(blockDim.x)) {
    const int l = kl / nZeta;
    const int k = kl % nZeta;
    const int idx_lm = l * vac_mnyq2_plus_1 + m;
    const int idx_nk = n * nZeta + k;
    const double s_cos = d_sinmu[idx_lm] * d_cosnv[idx_nk];
    const double c_sin = d_cosmu[idx_lm] * d_sinnv[idx_nk];
    const double sinp_u = s_cos - c_sin;
    const double sinm_u = s_cos + c_sin;
    const double bw = d_bdotn[red_off + kl] * d_wInt[l];

    if (n == 0 || m == 0) {
      double sum_order = 0.0;
      for (int order = 0; order <= m + n; ++order) {
        const double g =
            d_gamma_scaled[(order * (nf + 1) + n) * (mf + 1) + m];
        const double mp = d_M_p[m_base + static_cast<std::size_t>(order) * num_zt + kl];
        const double mm = d_M_m[m_base + static_cast<std::size_t>(order) * num_zt + kl];
        sum_order += (mp + mm) * g;
      }
      acc_pos += sum_order * bw * sinp_u;
    } else {
      double sum_m = 0.0;
      double sum_p = 0.0;
      for (int order = 0; order <= m + n; ++order) {
        const double g =
            d_gamma_scaled[(order * (nf + 1) + n) * (mf + 1) + m];
        sum_m += d_M_m[m_base + static_cast<std::size_t>(order) * num_zt + kl] * g;
        sum_p += d_M_p[m_base + static_cast<std::size_t>(order) * num_zt + kl] * g;
      }
      acc_pos += sum_m * bw * sinp_u;
      acc_neg += sum_p * bw * sinm_u;
    }
  }

  __shared__ double s_pos[128];
  __shared__ double s_neg[128];
  s_pos[tid] = acc_pos;
  s_neg[tid] = acc_neg;
  __syncthreads();
  for (int stride = 64; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_pos[tid] += s_pos[tid + stride];
      s_neg[tid] += s_neg[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const int idx_pos = (nf + n) * (mf + 1) + m;
    d_si_bvec_sin[static_cast<std::size_t>(cfg) * mnpd + idx_pos] = s_pos[0];
    if (n > 0 && m > 0) {
      const int idx_neg = (nf - n) * (mf + 1) + m;
      d_si_bvec_sin[static_cast<std::size_t>(cfg) * mnpd + idx_neg] = s_neg[0];
    }
  }
}

__global__ void k_nestor_defect_fade(
    int n_cfg, int nThetaEven, int nThetaReduced, int nZeta,
    const std::uint8_t* __restrict__ vac_active,
    const std::uint8_t* __restrict__ vac_full,
    const double* __restrict__ d_snr, const double* __restrict__ d_snv,
    const double* __restrict__ d_snz, const double* __restrict__ d_guu,
    const double* __restrict__ d_guv, const double* __restrict__ d_gvv,
    const double* __restrict__ d_auu, const double* __restrict__ d_auv,
    const double* __restrict__ d_avv, double* __restrict__ d_defect_fade) {
  const int cfg = static_cast<int>(blockIdx.x);
  if (cfg >= n_cfg || vac_active[cfg] == 0 || vac_full[cfg] == 0) {
    return;
  }
  constexpr double kTwoPi = 2.0 * 3.14159265358979323846;
  const int num_zt = nThetaReduced * nZeta;
  const double poloidal_step = kTwoPi / nThetaEven;
  const double toroidal_step =
      (nZeta == 1) ? (kTwoPi / kAxisymmetricToroidalImages) : (kTwoPi / nZeta);
  const std::size_t red_off = static_cast<std::size_t>(cfg) * num_zt;
  const int tid = static_cast<int>(threadIdx.x);

  double local_max = 0.0;
  for (int kl = tid; kl < num_zt; kl += static_cast<int>(blockDim.x)) {
    const double snr = d_snr[red_off + kl];
    const double snv = d_snv[red_off + kl];
    const double snz = d_snz[red_off + kl];
    const double nlen = sqrt(snr * snr + snv * snv + snz * snz);
    const double sp = DefectSpanDevice(
        d_guu[red_off + kl], d_guv[red_off + kl], d_gvv[red_off + kl],
        d_auu[red_off + kl], d_auv[red_off + kl], d_avv[red_off + kl], nlen,
        poloidal_step, toroidal_step);
    local_max = fmax(local_max, sp);
  }

  __shared__ double s_max[128];
  s_max[tid] = local_max;
  __syncthreads();
  for (int stride = 64; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_max[tid] = fmax(s_max[tid], s_max[tid + stride]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    d_defect_fade[cfg] = DefectFadeDevice(s_max[0]);
  }
}

__global__ void k_nestor_singular_defects(
    int n_cfg, int vac_nfp, int nThetaEven, int nThetaReduced, int nZeta,
    const std::uint8_t* __restrict__ vac_active,
    const std::uint8_t* __restrict__ vac_full,
    const double* __restrict__ d_defect_fade,
    const double* __restrict__ d_cos_phi, const double* __restrict__ d_sin_phi,
    const double* __restrict__ d_r1b, const double* __restrict__ d_z1b,
    const double* __restrict__ d_rcosuv, const double* __restrict__ d_rsinuv,
    const double* __restrict__ d_snr, const double* __restrict__ d_snv,
    const double* __restrict__ d_snz, const double* __restrict__ d_guu,
    const double* __restrict__ d_guv, const double* __restrict__ d_gvv,
    const double* __restrict__ d_auu, const double* __restrict__ d_auv,
    const double* __restrict__ d_avv, const double* __restrict__ d_rtay,
    const double* __restrict__ d_ztay, double* __restrict__ d_reg_stencils) {
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || vac_active[cfg] == 0 || vac_full[cfg] == 0) {
    return;
  }
  const int num_zt = nThetaReduced * nZeta;
  const int klp = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (klp >= num_zt) {
    return;
  }

  double* out_st =
      d_reg_stencils + (static_cast<std::size_t>(cfg) * num_zt + klp) * 10;
  const double fade = d_defect_fade[cfg];
  if (fade == 0.0) {
    for (int q = 0; q < 10; ++q) {
      out_st[q] = 0.0;
    }
    return;
  }

  constexpr double kPi = 3.14159265358979323846;
  constexpr double kFactorial[kPowers] = {1.0, 1.0, 2.0, 6.0, 24.0};
  constexpr int kAngles = 10;

  const int nuv_full = nThetaEven * nZeta;
  const std::size_t full_off = static_cast<std::size_t>(cfg) * nuv_full;
  const std::size_t red_off = static_cast<std::size_t>(cfg) * num_zt;

  const int kp = klp % nZeta;
  const double xp = d_rcosuv[full_off + klp];
  const double yp = d_rsinuv[full_off + klp];
  const double zp = d_z1b[full_off + klp];
  const double r1b_p = d_r1b[full_off + klp];
  const double snr_p = d_snr[red_off + klp];
  const double snv_p = d_snv[red_off + klp];
  const double snz_p = d_snz[red_off + klp];

  const double nx = (snr_p * xp - snv_p * yp) / r1b_p;
  const double ny = (snr_p * yp + snv_p * xp) / r1b_p;
  const double nz = snz_p;

  const double src_cphi = (nZeta == 1) ? 1.0 : d_cos_phi[kp];
  const double src_sphi = (nZeta == 1) ? 0.0 : d_sin_phi[kp];
  const double phi_rate = (nZeta == 1) ? 1.0 : (1.0 / vac_nfp);
  const double poloidal_step = (2.0 * kPi) / nThetaEven;
  const double toroidal_step =
      (nZeta == 1) ? ((2.0 * kPi) / kAxisymmetricToroidalImages)
                   : ((2.0 * kPi) / nZeta);

  const double guu_p = d_guu[red_off + klp];
  const double guv_p = d_guv[red_off + klp];
  const double gvv_p = d_gvv[red_off + klp];
  const double auu_p = d_auu[red_off + klp];
  const double auv_p = d_auv[red_off + klp];
  const double avv_p = d_avv[red_off + klp];

  TaylorPolyDevice r_poly{};
  TaylorPolyDevice z_poly{};
  for (int i = 0; i < kPowers; ++i) {
    for (int j = 0; j < kPowers; ++j) {
      r_poly.c[i][j] = 0.0;
      z_poly.c[i][j] = 0.0;
    }
  }
  const std::size_t tay_base =
      (static_cast<std::size_t>(cfg) * num_zt + klp) * kTaylorTerms;
  for (int i = 0; i <= kTaylorDegree; ++i) {
    for (int j = 0; i + j <= kTaylorDegree; ++j) {
      const int idx = TaylorIndex(i, j);
      r_poly.c[i][j] = d_rtay[tay_base + idx];
      z_poly.c[i][j] = d_ztay[tay_base + idx];
    }
  }

  const double phase[4] = {src_cphi, -src_sphi, -src_cphi, src_sphi};
  TaylorPolyDevice cos_poly{};
  TaylorPolyDevice sin_poly{};
  for (int i = 0; i < kPowers; ++i) {
    for (int j = 0; j < kPowers; ++j) {
      cos_poly.c[i][j] = 0.0;
      sin_poly.c[i][j] = 0.0;
    }
  }
  double rate = 1.0;
  for (int j = 0; j < kPowers; ++j) {
    cos_poly.c[0][j] = (rate / kFactorial[j]) * phase[j & 3];
    sin_poly.c[0][j] = (rate / kFactorial[j]) * phase[(j + 3) & 3];
    rate *= phi_rate;
  }

  TaylorPolyDevice dx = PolyMultiply(r_poly, cos_poly);
  TaylorPolyDevice dy = PolyMultiply(r_poly, sin_poly);
  TaylorPolyDevice dz = z_poly;
  dx.c[0][0] -= xp;
  dy.c[0][0] -= yp;
  dz.c[0][0] -= zp;
  const TaylorPolyDevice dx2 = PolyMultiply(dx, dx);
  const TaylorPolyDevice dy2 = PolyMultiply(dy, dy);
  const TaylorPolyDevice dz2 = PolyMultiply(dz, dz);

  TaylorPolyDevice dist2{};
  TaylorPolyDevice norm_dist{};
  for (int i = 0; i < kPowers; ++i) {
    for (int j = 0; j < kPowers; ++j) {
      dist2.c[i][j] = 0.0;
      norm_dist.c[i][j] = 0.0;
    }
  }
  for (int i = 0; i < kPowers; ++i) {
    for (int j = 0; i + j < kPowers; ++j) {
      dist2.c[i][j] = dx2.c[i][j] + dy2.c[i][j] + dz2.c[i][j];
      norm_dist.c[i][j] = nx * dx.c[i][j] + ny * dy.c[i][j] + nz * dz.c[i][j];
    }
  }

  const double ca = sqrt(guu_p);
  const double cb = 0.5 * guv_p / ca;
  const double cc = sqrt(gvv_p - cb * cb);

  Complex2 harmonics[6][kHarmonics];
  for (int q = 0; q < 6; ++q) {
    for (int k = 0; k < kHarmonics; ++k) {
      harmonics[q][k] = {0.0, 0.0};
    }
  }

  for (int n = 0; n < kAngles; ++n) {
    const double angle = kPi * n / kAngles;
    const double t = sin(angle) / cc;
    const double s = (cos(angle) - cb * t) / ca;
    const double s_pow[kPowers] = {1.0, s, s * s, s * s * s, s * s * s * s};
    const double t_pow[kPowers] = {1.0, t, t * t, t * t * t, t * t * t * t};
    const double i2 = PolyHomogeneous(dist2, 2, s_pow, t_pow);
    const double c3 = PolyHomogeneous(dist2, 3, s_pow, t_pow);
    const double d4 = PolyHomogeneous(dist2, 4, s_pow, t_pow);
    const double a2 = PolyHomogeneous(norm_dist, 2, s_pow, t_pow);
    const double a3 = PolyHomogeneous(norm_dist, 3, s_pow, t_pow);
    const double a4 = PolyHomogeneous(norm_dist, 4, s_pow, t_pow);
    const double cross = s_pow[3] * t + s * t_pow[3];
    const double t4 =
        (guu_p * s_pow[4] + gvv_p * t_pow[4]) / 6.0 + guv_p * cross / 12.0;
    const double s4 =
        (auu_p * s_pow[4] + avv_p * t_pow[4]) / 6.0 + auv_p * cross / 12.0;
    const double i32 = 1.0 / (i2 * sqrt(i2));
    const double i52 = i32 / i2;
    const double i72 = i52 / i2;
    const double f0g = -0.5 * c3 * i32;
    const double f1g = -0.5 * (d4 - t4) * i32 + 0.375 * c3 * c3 * i52;
    const double f0k = a3 * i32 - 1.5 * a2 * c3 * i52;
    const double f1k = (a4 - s4) * i32 -
                       1.5 * (a3 * c3 + a2 * (d4 - t4)) * i52 +
                       1.875 * a2 * c3 * c3 * i72;
    const double vals[6] = {f1g, f0g * s, f0g * t, f1k, f0k * s, f0k * t};
    const Complex2 step = {cos(-2.0 * angle), sin(-2.0 * angle)};
    Complex2 weight = {1.0 / kAngles, 0.0};
    for (int k = 0; k < kHarmonics; ++k) {
      for (int q = 0; q < 6; ++q) {
        harmonics[q][k] = CAdd(harmonics[q][k], CScale(weight, vals[q]));
      }
      weight = CMul(weight, step);
    }
  }

  Complex2 sums[kHarmonics];
  HarmonicLatticeSumsDevice(ca * poloidal_step, 0.0, cb * toroidal_step,
                            cc * toroidal_step, sums);
  double def_single[3];
  double def_double[3];
  for (int q = 0; q < 6; ++q) {
    double sum = CMul(harmonics[q][0], sums[0]).re;
    for (int k = 1; k < kHarmonics; ++k) {
      sum += 2.0 * CMul(harmonics[q][k], sums[k]).re;
    }
    const double defect = -fade * sum / (ca * cc);
    if (q < 3) {
      def_single[q] = defect;
    } else {
      def_double[q - 3] = defect;
    }
  }

  const double area = poloidal_step * toroidal_step;
  const double s_dtheta = def_single[1] / (2.0 * poloidal_step * area);
  const double s_dzeta = def_single[2] / (2.0 * toroidal_step * area);
  out_st[0] = def_single[0] / area;
  out_st[1] = s_dtheta;
  out_st[2] = -s_dtheta;
  out_st[3] = s_dzeta;
  out_st[4] = -s_dzeta;

  const double d_dtheta = def_double[1] / (2.0 * poloidal_step * area);
  const double d_dzeta = def_double[2] / (2.0 * toroidal_step * area);
  out_st[5] = def_double[0] / area;
  out_st[6] = d_dtheta;
  out_st[7] = -d_dtheta;
  out_st[8] = d_dzeta;
  out_st[9] = -d_dzeta;
}

__global__ void k_nestor_reg_greenp_and_fourp(
    int n_cfg, int vac_nfp, int mf, int nf, int nThetaEven, int nThetaReduced,
    int nZeta, bool use_smem_greenp,
    const std::uint8_t* __restrict__ vac_active,
    const std::uint8_t* __restrict__ vac_full,
    const double* __restrict__ d_cos_per, const double* __restrict__ d_sin_per,
    const double* __restrict__ d_tanu, const double* __restrict__ d_tanv,
    const double* __restrict__ d_tanv_per, const double* __restrict__ d_r1b,
    const double* __restrict__ d_z1b, const double* __restrict__ d_rzb2,
    const double* __restrict__ d_rcosuv, const double* __restrict__ d_rsinuv,
    const double* __restrict__ d_snr, const double* __restrict__ d_snv,
    const double* __restrict__ d_snz, const double* __restrict__ d_guu,
    const double* __restrict__ d_guv, const double* __restrict__ d_gvv,
    const double* __restrict__ d_auu, const double* __restrict__ d_auv,
    const double* __restrict__ d_avv, const double* __restrict__ d_drv,
    const double* __restrict__ d_reg_stencils,
    const double* __restrict__ d_cosnv_scaled,
    const double* __restrict__ d_sinnv_scaled,
    const double* __restrict__ d_cosmui_scaled,
    const double* __restrict__ d_sinmui_scaled,
    double* __restrict__ d_greenp_fallback, double* __restrict__ d_grpmn_sin) {
  extern __shared__ double smem[];
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || vac_active[cfg] == 0 || vac_full[cfg] == 0) {
    return;
  }
  const int num_zt = nThetaReduced * nZeta;
  const int klp = static_cast<int>(blockIdx.x);
  if (klp >= num_zt) {
    return;
  }

  constexpr double kTwoPi = 2.0 * 3.14159265358979323846;
  const int nuv_full = nThetaEven * nZeta;
  const int tid = static_cast<int>(threadIdx.x);

  double* greenp_row =
      use_smem_greenp
          ? smem
          : (d_greenp_fallback +
             (static_cast<std::size_t>(cfg) * num_zt + klp) * nuv_full);
  double* s_g1 = use_smem_greenp ? (smem + nuv_full) : smem;
  double* s_g2 = s_g1 + nThetaReduced * (nf + 1);

  const std::size_t full_off = static_cast<std::size_t>(cfg) * nuv_full;
  const std::size_t red_off = static_cast<std::size_t>(cfg) * num_zt;

  const int lp = klp / nZeta;
  const int kp = klp % nZeta;
  const double xp = d_rcosuv[full_off + klp];
  const double yp = d_rsinuv[full_off + klp];
  const double z1b_p = d_z1b[full_off + klp];
  const double rzb2_p = d_rzb2[full_off + klp];
  const double r1b_p = d_r1b[full_off + klp];
  const double snr_p = d_snr[red_off + klp];
  const double snv_p = d_snv[red_off + klp];
  const double snz_p = d_snz[red_off + klp];
  const double drv_p = d_drv[red_off + klp];
  const double guu_p = d_guu[red_off + klp];
  const double guv_p = d_guv[red_off + klp];
  const double gvv_p = d_gvv[red_off + klp];
  const double auu_p = d_auu[red_off + klp];
  const double auv_p = d_auv[red_off + klp];
  const double avv_p = d_avv[red_off + klp];

  if (nZeta > 1) {
    const double twopidivnfp = kTwoPi / vac_nfp;
    for (int kl = tid; kl < nuv_full; kl += static_cast<int>(blockDim.x)) {
      const double rcos_t = d_rcosuv[full_off + kl];
      const double rsin_t = d_rsinuv[full_off + kl];
      const double z1b_t = d_z1b[full_off + kl];
      const double gsave_kl = rzb2_p + d_rzb2[full_off + kl] - 2.0 * z1b_t * z1b_p;
      const double dsave_kl = drv_p + z1b_t * snz_p;

      double acc = 0.0;
      if (kl != klp) {
        const int l = kl / nZeta;
        const int k = kl % nZeta;
        const int delta_l = (l - lp + nThetaEven) % nThetaEven;
        const int delta_k = (k - kp + nZeta) % nZeta;
        const double tu = d_tanu[delta_l];
        const double tv = d_tanv[delta_k];
        const double ga1_raw = guu_p * tu * tu + guv_p * tu * tv + gvv_p * tv * tv;
        const double ga2 =
            (auu_p * tu * tu + auv_p * tu * tv + avv_p * tv * tv) / ga1_raw;
        const double ga1 = 1.0 / sqrt(ga1_raw);

        const double xper = xp * d_cos_per[0] - yp * d_sin_per[0];
        const double yper = xp * d_sin_per[0] + yp * d_cos_per[0];
        const double sxsave = (snr_p * xper - snv_p * yper) / r1b_p;
        const double sysave = (snr_p * yper + snv_p * xper) / r1b_p;
        const double ftemp =
            1.0 / (gsave_kl - 2.0 * (xper * rcos_t + yper * rsin_t));
        const double htemp = sqrt(ftemp);
        acc += twopidivnfp *
               (htemp * ftemp * (rcos_t * sxsave + rsin_t * sysave + dsave_kl) -
                ga1 * ga2);
      }

      for (int p = 1; p < vac_nfp; ++p) {
        const double xper = xp * d_cos_per[p] - yp * d_sin_per[p];
        const double yper = xp * d_sin_per[p] + yp * d_cos_per[p];
        const double sxsave = (snr_p * xper - snv_p * yper) / r1b_p;
        const double sysave = (snr_p * yper + snv_p * xper) / r1b_p;
        const double ftemp =
            1.0 / (gsave_kl - 2.0 * (xper * rcos_t + yper * rsin_t));
        const double htemp = sqrt(ftemp);
        acc += twopidivnfp * htemp * ftemp *
               (rcos_t * sxsave + rsin_t * sysave + dsave_kl);
      }
      greenp_row[kl] = acc;
    }
  } else {
    const double toroidal_measure = kTwoPi / kAxisymmetricToroidalImages;
    for (int kl = tid; kl < nThetaEven; kl += static_cast<int>(blockDim.x)) {
      const double rcos_t = d_rcosuv[full_off + kl];
      const double rsin_t = d_rsinuv[full_off + kl];
      const double z1b_t = d_z1b[full_off + kl];
      const double gsave_kl = rzb2_p + d_rzb2[full_off + kl] - 2.0 * z1b_t * z1b_p;
      const double dsave_kl = drv_p + z1b_t * snz_p;
      const int delta_l = (kl - lp + nThetaEven) % nThetaEven;
      const double tu = d_tanu[delta_l];

      double acc = 0.0;
      for (int p = 0; p < kAxisymmetricToroidalImages; ++p) {
        if (p == 0 && kl == klp) {
          continue;
        }
        const double angle = toroidal_measure * p;
        const double cp = cos(angle);
        const double sp = sin(angle);
        const double xper = xp * cp - yp * sp;
        const double yper = xp * sp + yp * cp;
        const double sxsave = (snr_p * xper - snv_p * yper) / r1b_p;
        const double sysave = (snr_p * yper + snv_p * xper) / r1b_p;
        const double tv = d_tanv_per[p];
        const double ga1_raw = guu_p * tu * tu + guv_p * tu * tv + gvv_p * tv * tv;
        const double ga2 =
            (auu_p * tu * tu + auv_p * tu * tv + avv_p * tv * tv) / ga1_raw;
        const double ga1 = 1.0 / sqrt(ga1_raw);
        const double ftemp =
            1.0 / (gsave_kl - 2.0 * (xper * rcos_t + yper * rsin_t));
        const double htemp = sqrt(ftemp);
        acc += toroidal_measure *
               (htemp * ftemp * (rcos_t * sxsave + rsin_t * sysave + dsave_kl) -
                ga1 * ga2);
      }
      greenp_row[kl] = acc;
    }
  }
  __syncthreads();

  if (tid == 0) {
    const double poloidal_step = kTwoPi / nThetaEven;
    const double* double_layer =
        d_reg_stencils + (static_cast<std::size_t>(cfg) * num_zt + klp) * 10 + 5;
    if (nZeta > 1) {
      const double twopidivnfp = kTwoPi / vac_nfp;
      const double toroidal_step = kTwoPi / nZeta;
      const double kink_u = twopidivnfp * poloidal_step / (24.0 * sqrt(guu_p));
      const double kink_du = kink_u * auu_p / guu_p;
      const double kink_v = twopidivnfp * toroidal_step / (24.0 * sqrt(gvv_p));
      const double kink_dv = kink_v * avv_p / gvv_p;
      const int l_kink = (lp + nThetaEven / 2) % nThetaEven;
      for (int k = 0; k < nZeta; ++k) {
        greenp_row[l_kink * nZeta + k] -= kink_du;
      }
      if ((nZeta & 1) == 0) {
        const int k_kink = (kp + nZeta / 2) % nZeta;
        greenp_row[l_kink * nZeta + k_kink] += kink_du;
        for (int l = 0; l < nThetaEven; ++l) {
          greenp_row[l * nZeta + k_kink] -= kink_dv;
        }
      } else {
        const int dks[2] = {(nZeta - 1) / 2, (nZeta + 1) / 2};
        for (int idx_dk = 0; idx_dk < 2; ++idx_dk) {
          const int k_mid = (kp + dks[idx_dk]) % nZeta;
          for (int l = 0; l < nThetaEven; ++l) {
            if (l != l_kink) {
              greenp_row[l * nZeta + k_mid] += 0.25 * kink_dv;
            }
          }
        }
      }
      const int l_next = (lp + 1) % nThetaEven;
      const int l_prev = (lp + nThetaEven - 1) % nThetaEven;
      const int k_next = (kp + 1) % nZeta;
      const int k_prev = (kp + nZeta - 1) % nZeta;
      const int nodes[5] = {lp * nZeta + kp, l_next * nZeta + kp,
                            l_prev * nZeta + kp, lp * nZeta + k_next,
                            lp * nZeta + k_prev};
      for (int q = 0; q < 5; ++q) {
        greenp_row[nodes[q]] += twopidivnfp * double_layer[q];
      }
    } else {
      const double toroidal_measure = kTwoPi / kAxisymmetricToroidalImages;
      const double kink_u =
          toroidal_measure * poloidal_step / (24.0 * sqrt(guu_p));
      const double kink_du = kink_u * auu_p / guu_p;
      const double kink_v =
          toroidal_measure * toroidal_measure / (24.0 * sqrt(gvv_p));
      const double kink_dv = kink_v * avv_p / gvv_p;
      const int l_kink = (lp + nThetaEven / 2) % nThetaEven;
      greenp_row[l_kink] -= (kAxisymmetricToroidalImages - 1) * kink_du;
      for (int kl = 0; kl < nThetaEven; ++kl) {
        greenp_row[kl] -= kink_dv;
      }
      const int nodes[3] = {lp, (lp + 1) % nThetaEven,
                            (lp + nThetaEven - 1) % nThetaEven};
      for (int q = 0; q < 3; ++q) {
        greenp_row[nodes[q]] += toroidal_measure * double_layer[q];
      }
    }
  }
  __syncthreads();

  const int ln_total = nThetaReduced * (nf + 1);
  for (int idx = tid; idx < ln_total; idx += static_cast<int>(blockDim.x)) {
    const int l = idx / (nf + 1);
    const int n = idx % (nf + 1);
    const int l_rev = (nThetaEven - l) % nThetaEven;
    double g1 = 0.0;
    double g2 = 0.0;
    for (int k = 0; k < nZeta; ++k) {
      const int k_rev = (nZeta - k) % nZeta;
      const double k_odd =
          0.5 * (greenp_row[l * nZeta + k] - greenp_row[l_rev * nZeta + k_rev]);
      g1 += d_cosnv_scaled[n * nZeta + k] * k_odd;
      g2 += d_sinnv_scaled[n * nZeta + k] * k_odd;
    }
    s_g1[idx] = g1;
    s_g2[idx] = g2;
  }
  __syncthreads();

  const int mnpd = (mf + 1) * (2 * nf + 1);
  const std::size_t grpmn_base =
      static_cast<std::size_t>(cfg) * mnpd * num_zt;
  const int mn_pairs = (mf + 1) * (nf + 1);
  for (int idx = tid; idx < mn_pairs; idx += static_cast<int>(blockDim.x)) {
    const int n = idx / (mf + 1);
    const int m = idx % (mf + 1);
    double acc_pos = 0.0;
    double acc_neg = 0.0;
    for (int l = 0; l < nThetaReduced; ++l) {
      const double cosmui = d_cosmui_scaled[l * (mf + 1) + m];
      const double sinmui = d_sinmui_scaled[l * (mf + 1) + m];
      const double g1 = s_g1[l * (nf + 1) + n];
      const double g2 = s_g2[l * (nf + 1) + n];
      const double gcos = g1 * sinmui;
      const double gsin = g2 * cosmui;
      acc_pos += gcos - gsin;
      acc_neg += gcos + gsin;
    }
    const int idx_pos = (nf + n) * (mf + 1) + m;
    d_grpmn_sin[grpmn_base + static_cast<std::size_t>(idx_pos) * num_zt + klp] =
        acc_pos;
    if (n > 0) {
      const int idx_neg = (nf - n) * (mf + 1) + m;
      d_grpmn_sin[grpmn_base + static_cast<std::size_t>(idx_neg) * num_zt + klp] =
          acc_neg;
    }
  }
}

__global__ void k_nestor_singular_add_grpmn(
    int n_cfg, int vac_nfp, int mf, int nf, int vac_mnyq2_plus_1,
    int nThetaReduced, int nZeta,
    const std::uint8_t* __restrict__ vac_active,
    const std::uint8_t* __restrict__ vac_full,
    const double* __restrict__ d_cosmu, const double* __restrict__ d_sinmu,
    const double* __restrict__ d_cosnv, const double* __restrict__ d_sinnv,
    const double* __restrict__ d_gamma_scaled, const double* __restrict__ d_S_p,
    const double* __restrict__ d_S_m, double* __restrict__ d_grpmn_sin) {
  const int cfg = static_cast<int>(blockIdx.z);
  if (cfg >= n_cfg || vac_active[cfg] == 0 || vac_full[cfg] == 0) {
    return;
  }
  const int num_zt = nThetaReduced * nZeta;
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int mode_idx = static_cast<int>(blockIdx.y);
  if (kl >= num_zt || mode_idx >= (mf + 1) * (nf + 1)) {
    return;
  }

  const int n = mode_idx / (mf + 1);
  const int m = mode_idx % (mf + 1);
  const int kL = mf + nf;
  const int mnpd = (mf + 1) * (2 * nf + 1);
  const double inv_nfp = 1.0 / vac_nfp;

  const int l = kl / nZeta;
  const int k = kl % nZeta;
  const int idx_lm = l * vac_mnyq2_plus_1 + m;
  const int idx_nk = n * nZeta + k;
  const double s_cos = d_sinmu[idx_lm] * d_cosnv[idx_nk];
  const double c_sin = d_cosmu[idx_lm] * d_sinnv[idx_nk];
  const double sinp_u = s_cos - c_sin;
  const double sinm_u = s_cos + c_sin;

  const std::size_t s_base =
      static_cast<std::size_t>(cfg) * (kL + 1) * num_zt;
  const std::size_t grpmn_base =
      static_cast<std::size_t>(cfg) * mnpd * num_zt;
  const int idx_pos = (nf + n) * (mf + 1) + m;

  if (n == 0 || m == 0) {
    double sum_s = 0.0;
    for (int order = 0; order <= m + n; ++order) {
      const double g = d_gamma_scaled[(order * (nf + 1) + n) * (mf + 1) + m];
      sum_s += (d_S_p[s_base + static_cast<std::size_t>(order) * num_zt + kl] +
                d_S_m[s_base + static_cast<std::size_t>(order) * num_zt + kl]) *
               g;
    }
    d_grpmn_sin[grpmn_base + static_cast<std::size_t>(idx_pos) * num_zt + kl] +=
        (sum_s * sinp_u) * inv_nfp;
  } else {
    double sum_sm = 0.0;
    double sum_sp = 0.0;
    for (int order = 0; order <= m + n; ++order) {
      const double g = d_gamma_scaled[(order * (nf + 1) + n) * (mf + 1) + m];
      sum_sm += d_S_m[s_base + static_cast<std::size_t>(order) * num_zt + kl] * g;
      sum_sp += d_S_p[s_base + static_cast<std::size_t>(order) * num_zt + kl] * g;
    }
    const int idx_neg = (nf - n) * (mf + 1) + m;
    d_grpmn_sin[grpmn_base + static_cast<std::size_t>(idx_pos) * num_zt + kl] +=
        (sum_sm * sinp_u) * inv_nfp;
    d_grpmn_sin[grpmn_base + static_cast<std::size_t>(idx_neg) * num_zt + kl] +=
        (sum_sp * sinm_u) * inv_nfp;
  }
}

__global__ void k_nestor_reg_gstore(
    int n_cfg, int vac_nfp, int nThetaEven, int nThetaReduced, int nZeta,
    const std::uint8_t* __restrict__ vac_active,
    const std::uint8_t* __restrict__ vac_full,
    const double* __restrict__ d_cos_per, const double* __restrict__ d_sin_per,
    const double* __restrict__ d_tanu, const double* __restrict__ d_tanv,
    const double* __restrict__ d_tanv_per, const double* __restrict__ d_wInt,
    const double* __restrict__ d_bdotn, const double* __restrict__ d_z1b,
    const double* __restrict__ d_rzb2, const double* __restrict__ d_rcosuv,
    const double* __restrict__ d_rsinuv, const double* __restrict__ d_guu,
    const double* __restrict__ d_guv, const double* __restrict__ d_gvv,
    const double* __restrict__ d_reg_stencils, double* __restrict__ d_gstore) {
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || vac_active[cfg] == 0 || vac_full[cfg] == 0) {
    return;
  }
  const int nuv_full = nThetaEven * nZeta;
  const int kl = static_cast<int>(blockIdx.x);
  if (kl >= nuv_full) {
    return;
  }

  constexpr double kTwoPi = 2.0 * 3.14159265358979323846;
  const int num_zt = nThetaReduced * nZeta;
  const std::size_t full_off = static_cast<std::size_t>(cfg) * nuv_full;
  const std::size_t red_off = static_cast<std::size_t>(cfg) * num_zt;
  const int tid = static_cast<int>(threadIdx.x);

  const int l = kl / nZeta;
  const int k = kl % nZeta;
  const double rcos_t = d_rcosuv[full_off + kl];
  const double rsin_t = d_rsinuv[full_off + kl];
  const double z1b_t = d_z1b[full_off + kl];
  const double rzb2_t = d_rzb2[full_off + kl];
  const double poloidal_step = kTwoPi / nThetaEven;

  double acc = 0.0;

  if (nZeta > 1) {
    const double twopidivnfp = kTwoPi / vac_nfp;
    const double toroidal_step = kTwoPi / nZeta;
    for (int klp = tid; klp < num_zt; klp += static_cast<int>(blockDim.x)) {
      const int lp = klp / nZeta;
      const int kp = klp % nZeta;
      const double bexni = d_bdotn[red_off + klp] * d_wInt[lp];
      const double xp = d_rcosuv[full_off + klp];
      const double yp = d_rsinuv[full_off + klp];
      const double gsave_kl =
          d_rzb2[full_off + klp] + rzb2_t - 2.0 * z1b_t * d_z1b[full_off + klp];
      const double guu_p = d_guu[red_off + klp];
      const double guv_p = d_guv[red_off + klp];
      const double gvv_p = d_gvv[red_off + klp];

      if (kl != klp) {
        const int delta_l = (l - lp + nThetaEven) % nThetaEven;
        const int delta_k = (k - kp + nZeta) % nZeta;
        const double tu = d_tanu[delta_l];
        const double tv = d_tanv[delta_k];
        const double ga1 =
            1.0 / sqrt(guu_p * tu * tu + guv_p * tu * tv + gvv_p * tv * tv);
        const double xper = xp * d_cos_per[0] - yp * d_sin_per[0];
        const double yper = xp * d_sin_per[0] + yp * d_cos_per[0];
        const double htemp =
            1.0 / sqrt(gsave_kl - 2.0 * (xper * rcos_t + yper * rsin_t));
        acc += bexni * (twopidivnfp * (htemp - ga1));
      }

      const int l_kink = (lp + nThetaEven / 2) % nThetaEven;
      const double kink_u = twopidivnfp * poloidal_step / (24.0 * sqrt(guu_p));
      const double kink_v = twopidivnfp * toroidal_step / (24.0 * sqrt(gvv_p));
      if (l == l_kink) {
        acc -= bexni * kink_u;
      }
      if ((nZeta & 1) == 0) {
        const int k_kink = (kp + nZeta / 2) % nZeta;
        if (l == l_kink && k == k_kink) {
          acc += bexni * kink_u;
        }
        if (k == k_kink) {
          acc -= bexni * kink_v;
        }
      } else {
        const int k_mid0 = (kp + (nZeta - 1) / 2) % nZeta;
        const int k_mid1 = (kp + (nZeta + 1) / 2) % nZeta;
        if (l != l_kink) {
          if (k == k_mid0) {
            acc += bexni * 0.25 * kink_v;
          }
          if (k == k_mid1) {
            acc += bexni * 0.25 * kink_v;
          }
        }
      }

      const double* single_layer =
          d_reg_stencils + (static_cast<std::size_t>(cfg) * num_zt + klp) * 10;
      const int nodes[5] = {
          lp * nZeta + kp, ((lp + 1) % nThetaEven) * nZeta + kp,
          ((lp + nThetaEven - 1) % nThetaEven) * nZeta + kp,
          lp * nZeta + ((kp + 1) % nZeta),
          lp * nZeta + ((kp + nZeta - 1) % nZeta)};
      for (int q = 0; q < 5; ++q) {
        if (kl == nodes[q]) {
          acc += bexni * twopidivnfp * single_layer[q];
        }
      }

      for (int p = 1; p < vac_nfp; ++p) {
        const double xper = xp * d_cos_per[p] - yp * d_sin_per[p];
        const double yper = xp * d_sin_per[p] + yp * d_cos_per[p];
        const double htemp =
            1.0 / sqrt(gsave_kl - 2.0 * (xper * rcos_t + yper * rsin_t));
        acc += bexni * (twopidivnfp * htemp);
      }
    }
  } else {
    const double toroidal_measure = kTwoPi / kAxisymmetricToroidalImages;
    for (int klp = tid; klp < num_zt; klp += static_cast<int>(blockDim.x)) {
      const int lp = klp;
      const double bexni = d_bdotn[red_off + klp] * d_wInt[lp];
      const double xp = d_rcosuv[full_off + klp];
      const double yp = d_rsinuv[full_off + klp];
      const double gsave_kl =
          d_rzb2[full_off + klp] + rzb2_t - 2.0 * z1b_t * d_z1b[full_off + klp];
      const double guu_p = d_guu[red_off + klp];
      const double guv_p = d_guv[red_off + klp];
      const double gvv_p = d_gvv[red_off + klp];
      const double tu = d_tanu[(kl - lp + nThetaEven) % nThetaEven];

      for (int p = 0; p < kAxisymmetricToroidalImages; ++p) {
        if (p == 0 && kl == klp) {
          continue;
        }
        const double angle = toroidal_measure * p;
        const double cp = cos(angle);
        const double sp = sin(angle);
        const double xper = xp * cp - yp * sp;
        const double yper = xp * sp + yp * cp;
        const double tv = d_tanv_per[p];
        const double ga1 =
            1.0 / sqrt(guu_p * tu * tu + guv_p * tu * tv + gvv_p * tv * tv);
        const double htemp =
            1.0 / sqrt(gsave_kl - 2.0 * (xper * rcos_t + yper * rsin_t));
        acc += bexni * toroidal_measure * (htemp - ga1);
      }

      const double kink_u =
          toroidal_measure * poloidal_step / (24.0 * sqrt(guu_p));
      const double kink_v =
          toroidal_measure * toroidal_measure / (24.0 * sqrt(gvv_p));
      const int l_kink = (lp + nThetaEven / 2) % nThetaEven;
      if (kl == l_kink) {
        acc -= bexni * (kAxisymmetricToroidalImages - 1) * kink_u;
      }
      acc -= bexni * kink_v;

      const double* single_layer =
          d_reg_stencils + (static_cast<std::size_t>(cfg) * num_zt + klp) * 10;
      const int nodes[3] = {lp, (lp + 1) % nThetaEven,
                            (lp + nThetaEven - 1) % nThetaEven};
      for (int q = 0; q < 3; ++q) {
        if (kl == nodes[q]) {
          acc += bexni * toroidal_measure * single_layer[q];
        }
      }
    }
  }

  __shared__ double s_sum[128];
  s_sum[tid] = acc;
  __syncthreads();
  for (int stride = 64; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    d_gstore[full_off + kl] = s_sum[0];
  }
}

__global__ void k_nestor_source_bvec(
    int n_cfg, int mf, int nf, int nThetaEven, int nThetaReduced, int nZeta,
    const std::uint8_t* __restrict__ vac_active,
    const std::uint8_t* __restrict__ vac_full,
    const double* __restrict__ d_gstore,
    const double* __restrict__ d_cosnv_scaled,
    const double* __restrict__ d_sinnv_scaled,
    const double* __restrict__ d_cosmui_scaled,
    const double* __restrict__ d_sinmui_scaled,
    double* __restrict__ d_ls_bvec_sin) {
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || vac_active[cfg] == 0 || vac_full[cfg] == 0) {
    return;
  }
  const int mnpd = (mf + 1) * (2 * nf + 1);
  const int mn = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (mn >= mnpd) {
    return;
  }

  const int all_n = mn / (mf + 1);
  const int m = mn % (mf + 1);
  const int n = abs(all_n - nf);
  const double sgn_n = (all_n >= nf) ? 1.0 : -1.0;

  const int nuv_full = nThetaEven * nZeta;
  const double* gs = d_gstore + static_cast<std::size_t>(cfg) * nuv_full;

  double result_sin = 0.0;
  for (int l = 0; l < nThetaReduced; ++l) {
    const int l_rev = (nThetaEven - l) % nThetaEven;
    double bcos_nl = 0.0;
    double bsin_nl = 0.0;
    for (int k = 0; k < nZeta; ++k) {
      const int k_rev = (nZeta - k) % nZeta;
      const double symm = 0.5 * (gs[l * nZeta + k] - gs[l_rev * nZeta + k_rev]);
      bcos_nl += d_cosnv_scaled[n * nZeta + k] * symm;
      bsin_nl += d_sinnv_scaled[n * nZeta + k] * symm;
    }
    bsin_nl *= sgn_n;
    result_sin += d_sinmui_scaled[l * (mf + 1) + m] * bcos_nl -
                  d_cosmui_scaled[l * (mf + 1) + m] * bsin_nl;
  }
  d_ls_bvec_sin[static_cast<std::size_t>(cfg) * mnpd + mn] = result_sin;
}

__global__ void k_nestor_kv_dft(
    int n_cfg, int mf, int nf, int nThetaReduced, int nZeta,
    const std::uint8_t* __restrict__ vac_active,
    const std::uint8_t* __restrict__ vac_full,
    const double* __restrict__ d_grpmn_sin,
    const double* __restrict__ d_cosnv_scaled,
    const double* __restrict__ d_sinnv_scaled, double* __restrict__ d_actemp,
    double* __restrict__ d_astemp) {
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || vac_active[cfg] == 0 || vac_full[cfg] == 0) {
    return;
  }
  const int mnpd = (mf + 1) * (2 * nf + 1);
  const int total = mnpd * (nf + 1) * nThetaReduced;
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total) {
    return;
  }

  const int l = idx % nThetaReduced;
  const int tmp = idx / nThetaReduced;
  const int n = tmp % (nf + 1);
  const int mn = tmp / (nf + 1);

  const int num_zt = nThetaReduced * nZeta;
  const double* grp_row = d_grpmn_sin +
                          (static_cast<std::size_t>(cfg) * mnpd + mn) * num_zt +
                          static_cast<std::size_t>(l) * nZeta;
  double ac = 0.0;
  double as = 0.0;
  for (int k = 0; k < nZeta; ++k) {
    const double v = grp_row[k];
    ac += d_cosnv_scaled[n * nZeta + k] * v;
    as += d_sinnv_scaled[n * nZeta + k] * v;
  }

  const std::size_t a_stride =
      static_cast<std::size_t>(mnpd) * (2 * nf + 1) * nThetaReduced;
  const std::size_t cfg_off = static_cast<std::size_t>(cfg) * a_stride;
  const std::size_t pos_idx =
      cfg_off +
      static_cast<std::size_t>(mn * (2 * nf + 1) + (nf + n)) * nThetaReduced + l;
  d_actemp[pos_idx] = ac;
  d_astemp[pos_idx] = as;
  if (n > 0) {
    const std::size_t neg_idx =
        cfg_off +
        static_cast<std::size_t>(mn * (2 * nf + 1) + (nf - n)) * nThetaReduced +
        l;
    d_actemp[neg_idx] = ac;
    d_astemp[neg_idx] = -as;
  }
}

__global__ void k_nestor_ku_dft_and_build_matrix(
    int n_cfg, int mf, int nf, int nThetaReduced,
    const std::uint8_t* __restrict__ vac_active,
    const std::uint8_t* __restrict__ vac_full,
    const double* __restrict__ d_actemp, const double* __restrict__ d_astemp,
    const double* __restrict__ d_cosmui_scaled,
    const double* __restrict__ d_sinmui_scaled, double* __restrict__ d_matrix) {
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || vac_active[cfg] == 0 || vac_full[cfg] == 0) {
    return;
  }
  const int mnpd = (mf + 1) * (2 * nf + 1);
  const int flat_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (flat_idx >= mnpd * mnpd) {
    return;
  }

  // flat_idx = col_idx * mnpd + row_idx in column-major Eigen::MatrixXd layout,
  // where col_idx = all_n * (mf + 1) + m and row_idx = mn (primed mode).
  const int row_idx = flat_idx % mnpd;
  const int col_idx = flat_idx / mnpd;
  const int all_n = col_idx / (mf + 1);
  const int m = col_idx % (mf + 1);

  double val = 0.0;
  const int row_m = row_idx % (mf + 1);
  const int row_all_n = row_idx / (mf + 1);
  if (!(row_m == 0 && row_all_n < nf)) {
    const std::size_t a_stride =
        static_cast<std::size_t>(mnpd) * (2 * nf + 1) * nThetaReduced;
    const std::size_t base_idx =
        static_cast<std::size_t>(cfg) * a_stride +
        static_cast<std::size_t>(row_idx * (2 * nf + 1) + all_n) *
            nThetaReduced;
    for (int l = 0; l < nThetaReduced; ++l) {
      val += d_sinmui_scaled[l * (mf + 1) + m] * d_actemp[base_idx + l] -
             d_cosmui_scaled[l * (mf + 1) + m] * d_astemp[base_idx + l];
    }
  }
  if (row_idx == col_idx) {
    val += 0.5;
  }

  d_matrix[static_cast<std::size_t>(cfg) * mnpd * mnpd + flat_idx] = val;
}

__global__ void k_nestor_lu_decompose(
    int n_cfg, int mnpd, const std::uint8_t* __restrict__ vac_active,
    const std::uint8_t* __restrict__ vac_full, double* d_matrix, int* d_lu_piv,
    int* d_lu_singular) {
  const int cfg = static_cast<int>(blockIdx.x);
  if (cfg >= n_cfg || vac_active[cfg] == 0 || vac_full[cfg] == 0) {
    return;
  }

  double* mat = d_matrix + static_cast<std::size_t>(cfg) * mnpd * mnpd;
  int* piv = d_lu_piv + static_cast<std::size_t>(cfg) * mnpd;
  const int tid = static_cast<int>(threadIdx.x);

  __shared__ double s_val[256];
  __shared__ int s_idx[256];
  __shared__ int s_piv;
  __shared__ int s_singular;
  __shared__ double s_inv_diag;

  if (tid == 0) {
    s_singular = 0;
  }
  __syncthreads();

  for (int k = 0; k < mnpd; ++k) {
    double best_val = -1.0;
    int best_idx = k;
    for (int i = k + tid; i < mnpd; i += static_cast<int>(blockDim.x)) {
      const double v = fabs(mat[i + k * mnpd]);
      if (v > best_val || (v == best_val && i < best_idx)) {
        best_val = v;
        best_idx = i;
      }
    }
    s_val[tid] = best_val;
    s_idx[tid] = best_idx;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) {
        const double vr = s_val[tid + stride];
        const int ir = s_idx[tid + stride];
        if (vr > s_val[tid] || (vr == s_val[tid] && ir < s_idx[tid])) {
          s_val[tid] = vr;
          s_idx[tid] = ir;
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      const int p = (s_val[0] >= 0.0) ? s_idx[0] : k;
      s_piv = p;
      piv[k] = p;
      if (mat[p + k * mnpd] == 0.0) {
        s_singular = 1;
        d_lu_singular[cfg] = 1;
      }
    }
    __syncthreads();

    if (s_singular != 0) {
      return;
    }

    const int p = s_piv;
    if (p != k) {
      for (int j = tid; j < mnpd; j += static_cast<int>(blockDim.x)) {
        const double tmp = mat[k + j * mnpd];
        mat[k + j * mnpd] = mat[p + j * mnpd];
        mat[p + j * mnpd] = tmp;
      }
      __threadfence_block();
      __syncthreads();
    }

    if (tid == 0) {
      s_inv_diag = 1.0 / mat[k + k * mnpd];
    }
    __syncthreads();
    const double inv_diag = s_inv_diag;
    for (int i = k + 1 + tid; i < mnpd; i += static_cast<int>(blockDim.x)) {
      mat[i + k * mnpd] *= inv_diag;
    }
    __threadfence_block();
    __syncthreads();

    const int rem = mnpd - (k + 1);
    const int total_trail = rem * rem;
    for (int idx = tid; idx < total_trail; idx += static_cast<int>(blockDim.x)) {
      const int i = (k + 1) + (idx % rem);
      const int j = (k + 1) + (idx / rem);
      mat[i + j * mnpd] -= mat[i + k * mnpd] * mat[k + j * mnpd];
    }
    __threadfence_block();
    __syncthreads();
  }
}

__global__ void k_nestor_lu_solve(
    int n_cfg, int vac_nfp, int mf, int nf, bool use_smem_x,
    const std::uint8_t* __restrict__ vac_active,
    const double* __restrict__ d_matrix, const int* __restrict__ d_lu_piv,
    const int* __restrict__ d_lu_singular,
    const double* __restrict__ d_ls_bvec_sin,
    const double* __restrict__ d_si_bvec_sin, double* d_bvec_vac) {
  extern __shared__ double s_x_buf[];
  __shared__ double s_xk;
  const int cfg = static_cast<int>(blockIdx.x);
  const int mnpd = (mf + 1) * (2 * nf + 1);
  if (cfg >= n_cfg || vac_active[cfg] == 0 || d_lu_singular[cfg] != 0) {
    return;
  }

  const double* mat = d_matrix + static_cast<std::size_t>(cfg) * mnpd * mnpd;
  const int* piv = d_lu_piv + static_cast<std::size_t>(cfg) * mnpd;
  const double* ls_b = d_ls_bvec_sin + static_cast<std::size_t>(cfg) * mnpd;
  const double* si_b = d_si_bvec_sin + static_cast<std::size_t>(cfg) * mnpd;
  double* d_x = d_bvec_vac + static_cast<std::size_t>(cfg) * mnpd;
  double* x = use_smem_x ? s_x_buf : d_x;
  const int tid = static_cast<int>(threadIdx.x);
  const double inv_nfp = 1.0 / vac_nfp;

  for (int i = tid; i < mnpd; i += static_cast<int>(blockDim.x)) {
    const int m = i % (mf + 1);
    const int all_n = i / (mf + 1);
    x[i] = (m == 0 && all_n < nf) ? 0.0 : (ls_b[i] + si_b[i] * inv_nfp);
  }
  if (!use_smem_x) {
    __threadfence_block();
  }
  __syncthreads();

  if (tid == 0) {
    for (int k = 0; k < mnpd; ++k) {
      const int p = piv[k];
      if (p != k) {
        const double tmp = x[k];
        x[k] = x[p];
        x[p] = tmp;
      }
    }
  }
  if (!use_smem_x) {
    __threadfence_block();
  }
  __syncthreads();

  for (int k = 0; k < mnpd; ++k) {
    if (tid == 0) {
      s_xk = x[k];
    }
    __syncthreads();
    const double xk = s_xk;
    for (int i = k + 1 + tid; i < mnpd; i += static_cast<int>(blockDim.x)) {
      x[i] -= mat[i + k * mnpd] * xk;
    }
    if (!use_smem_x) {
      __threadfence_block();
    }
    __syncthreads();
  }

  for (int k = mnpd - 1; k >= 0; --k) {
    if (tid == 0) {
      const double val = x[k] / mat[k + k * mnpd];
      x[k] = val;
      s_xk = val;
    }
    __syncthreads();
    const double xk = s_xk;
    for (int i = tid; i < k; i += static_cast<int>(blockDim.x)) {
      x[i] -= mat[i + k * mnpd] * xk;
    }
    if (!use_smem_x) {
      __threadfence_block();
    }
    __syncthreads();
  }

  if (use_smem_x) {
    for (int i = tid; i < mnpd; i += static_cast<int>(blockDim.x)) {
      d_x[i] = x[i];
    }
  }
}

__global__ void k_nestor_potential_and_bsqvac(
    int n_cfg, int vac_nfp, int mf, int nf, int vac_mnyq2_plus_1,
    int nThetaEven, int nThetaReduced, int nZeta, bool use_smem_bvec,
    const std::uint8_t* __restrict__ vac_active,
    const double* __restrict__ d_bvec_vac, const double* __restrict__ d_cosmu,
    const double* __restrict__ d_sinmu, const double* __restrict__ d_cosnv,
    const double* __restrict__ d_sinnv, const double* __restrict__ d_mscale,
    const double* __restrict__ d_nscale, const double* __restrict__ d_ef_bsubu,
    const double* __restrict__ d_ef_bsubv, const double* __restrict__ d_r1b,
    const double* __restrict__ d_rub, const double* __restrict__ d_rvb,
    const double* __restrict__ d_zub, const double* __restrict__ d_zvb,
    const double* __restrict__ d_guu, const double* __restrict__ d_guv,
    const double* __restrict__ d_gvv, double* __restrict__ d_vac_bsubu,
    double* __restrict__ d_vac_bsubv, double* __restrict__ d_bsqvac,
    double* __restrict__ d_vac_br, double* __restrict__ d_vac_bp,
    double* __restrict__ d_vac_bz) {
  extern __shared__ double s_bvec_scaled[];
  const int cfg = static_cast<int>(blockIdx.y);
  if (cfg >= n_cfg || vac_active[cfg] == 0) {
    return;
  }
  const int mnpd = (mf + 1) * (2 * nf + 1);
  const double* bvec = d_bvec_vac + static_cast<std::size_t>(cfg) * mnpd;
  if (use_smem_bvec) {
    for (int mn = static_cast<int>(threadIdx.x); mn < mnpd;
         mn += static_cast<int>(blockDim.x)) {
      const int n = mn / (mf + 1) - nf;
      const int m = mn % (mf + 1);
      s_bvec_scaled[mn] = bvec[mn] / (d_mscale[m] * d_nscale[abs(n)]);
    }
    __syncthreads();
  }

  const int num_zt = nThetaReduced * nZeta;
  const int kl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (kl >= num_zt) {
    return;
  }

  const int l = kl / nZeta;
  const int k = kl % nZeta;

  double pot_u = 0.0;
  double pot_v = 0.0;
  for (int mn = 0; mn < mnpd; ++mn) {
    const int n = mn / (mf + 1) - nf;
    const int m = mn % (mf + 1);
    const int abs_n = abs(n);
    const double sign_n = (n > 0) ? 1.0 : ((n < 0) ? -1.0 : 0.0);

    const int idx_lm = l * vac_mnyq2_plus_1 + m;
    const int idx_nk = abs_n * nZeta + k;
    const double cos_mu_nv =
        d_cosmu[idx_lm] * d_cosnv[idx_nk] +
        sign_n * d_sinmu[idx_lm] * d_sinnv[idx_nk];
    const double bv =
        use_smem_bvec ? s_bvec_scaled[mn]
                      : (bvec[mn] / (d_mscale[m] * d_nscale[abs_n]));
    pot_u += bv * m * cos_mu_nv;
    pot_v += bv * (-n * vac_nfp) * cos_mu_nv;
  }

  const int nuv_full = nThetaEven * nZeta;
  const std::size_t full_off = static_cast<std::size_t>(cfg) * nuv_full;
  const std::size_t red_off = static_cast<std::size_t>(cfg) * num_zt;

  const double bsubu = pot_u + d_ef_bsubu[red_off + kl];
  const double bsubv = pot_v + d_ef_bsubv[red_off + kl];
  d_vac_bsubu[red_off + kl] = bsubu;
  d_vac_bsubv[red_off + kl] = bsubv;

  const double guu = d_guu[red_off + kl];
  const double guv = d_guv[red_off + kl] * vac_nfp * 0.5;
  const double gvv = d_gvv[red_off + kl] * vac_nfp * vac_nfp;
  const double det = guu * gvv - guv * guv;
  const double bsupu = (gvv * bsubu - guv * bsubv) / det;
  const double bsupv = (-guv * bsubu + guu * bsubv) / det;

  d_bsqvac[red_off + kl] = 0.5 * (bsubu * bsupu + bsubv * bsupv);
  d_vac_br[red_off + kl] =
      d_rub[red_off + kl] * bsupu + d_rvb[red_off + kl] * bsupv;
  d_vac_bp[red_off + kl] = d_r1b[full_off + kl] * bsupv;
  d_vac_bz[red_off + kl] =
      d_zub[red_off + kl] * bsupu + d_zvb[red_off + kl] * bsupv;
}

__global__ void k_nestor_reduce_scalars(
    int nThetaReduced, int nZeta, int sign_of_jacobian,
    const double* __restrict__ d_wInt,
    const double* __restrict__ d_vac_bsubu,
    const double* __restrict__ d_vac_bsubv,
    const int* __restrict__ d_exceed_flags,
    const int* __restrict__ d_lu_singular,
    double* __restrict__ d_out_scalars) {
  const int tid = static_cast<int>(threadIdx.x);
  constexpr double kTwoPi = 2.0 * 3.14159265358979323846;
  const int num_zt = nThetaReduced * nZeta;

  double bsubu_vac = 0.0;
  double bsubv_vac = 0.0;
  for (int kl = tid; kl < num_zt; kl += static_cast<int>(blockDim.x)) {
    const double w = d_wInt[kl / nZeta];
    bsubu_vac += d_vac_bsubu[kl] * w;
    bsubv_vac += d_vac_bsubv[kl] * w;
  }

  __shared__ double s_bu[128];
  __shared__ double s_bv[128];
  s_bu[tid] = bsubu_vac;
  s_bv[tid] = bsubv_vac;
  __syncthreads();
  for (int stride = 64; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_bu[tid] += s_bu[tid + stride];
      s_bv[tid] += s_bv[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    d_out_scalars[0] =
        s_bu[0] * static_cast<double>(sign_of_jacobian) * kTwoPi;
    d_out_scalars[1] = s_bv[0];
    d_out_scalars[2] = static_cast<double>(d_exceed_flags[0]);
    d_out_scalars[3] = static_cast<double>(d_exceed_flags[1]);
    d_out_scalars[4] = static_cast<double>(d_lu_singular[0]);
  }
}

}  // namespace

struct NestorCudaState::Impl {
  bool initialized = false;
  int active_device = -1;
  int max_optin_smem = -1;
  int greenp_smem_attr_cached = 0;
  cudaStream_t stream = nullptr;

  absl::Status last_status = absl::OkStatus();
  bool lu_valid = false;

  // MGrid cache
  bool mgrid_staged = false;
  const MGridProvider* mgrid_ptr = nullptr;
  const double* mgrid_bR_ptr = nullptr;
  int mgrid_nfp = -1;
  int mgrid_numR = -1;
  int mgrid_numZ = -1;
  int mgrid_numPhi = -1;
  int mgrid_vac_nfp = -1;
  int mgrid_vac_nZeta = -1;

  // Static basis cache
  bool basis_staged = false;
  int vac_nfp_cached = -1;
  int vac_mpol_cached = -1;
  int vac_ntor_cached = -1;
  int vac_nThetaEven_cached = -1;
  int vac_nZeta_cached = -1;

  // Static device tables
  DeviceBuffer<double> d_mgrid_bR;
  DeviceBuffer<double> d_mgrid_bP;
  DeviceBuffer<double> d_mgrid_bZ;
  DeviceBuffer<int> d_phi_grid_idx;

  DeviceBuffer<double> d_vac_cosmu;
  DeviceBuffer<double> d_vac_sinmu;
  DeviceBuffer<double> d_vac_cosmum;
  DeviceBuffer<double> d_vac_sinmum;
  DeviceBuffer<double> d_vac_cosnv;
  DeviceBuffer<double> d_vac_sinnv;
  DeviceBuffer<double> d_vac_cosnvn;
  DeviceBuffer<double> d_vac_sinnvn;
  DeviceBuffer<double> d_vac_mscale;
  DeviceBuffer<double> d_vac_nscale;
  DeviceBuffer<double> d_vac_wInt;

  DeviceBuffer<double> d_cosnv_scaled;
  DeviceBuffer<double> d_sinnv_scaled;
  DeviceBuffer<double> d_cosmui_scaled;
  DeviceBuffer<double> d_sinmui_scaled;
  DeviceBuffer<double> d_cos_per;
  DeviceBuffer<double> d_sin_per;
  DeviceBuffer<double> d_cos_phi;
  DeviceBuffer<double> d_sin_phi;
  DeviceBuffer<double> d_tanu;
  DeviceBuffer<double> d_tanv;
  DeviceBuffer<double> d_tanv_per;
  DeviceBuffer<double> d_cheb_gamma_scaled;
  DeviceBuffer<double> d_cheb_factors;
  DeviceBuffer<double> d_cheb_scratch;

  // Flags and per-call inputs
  DeviceBuffer<std::uint8_t> d_vac_flags;  // [0]=active(1), [1]=full(0|1)
  PinnedBuffer<double> h_in_pack;
  DeviceBuffer<double> d_in_pack;
  DeviceBuffer<double> d_axis_xyz;

  // Surface geometry buffers
  DeviceBuffer<double> d_sg_r1b;
  DeviceBuffer<double> d_sg_z1b;
  DeviceBuffer<double> d_sg_rzb2;
  DeviceBuffer<double> d_sg_rcosuv;
  DeviceBuffer<double> d_sg_rsinuv;
  DeviceBuffer<double> d_sg_rub;
  DeviceBuffer<double> d_sg_rvb;
  DeviceBuffer<double> d_sg_zub;
  DeviceBuffer<double> d_sg_zvb;
  DeviceBuffer<double> d_sg_ruu;
  DeviceBuffer<double> d_sg_ruv;
  DeviceBuffer<double> d_sg_rvv;
  DeviceBuffer<double> d_sg_zuu;
  DeviceBuffer<double> d_sg_zuv;
  DeviceBuffer<double> d_sg_zvv;
  DeviceBuffer<double> d_sg_snr;
  DeviceBuffer<double> d_sg_snv;
  DeviceBuffer<double> d_sg_snz;
  DeviceBuffer<double> d_sg_guu;
  DeviceBuffer<double> d_sg_guv;
  DeviceBuffer<double> d_sg_gvv;
  DeviceBuffer<double> d_sg_auu;
  DeviceBuffer<double> d_sg_auv;
  DeviceBuffer<double> d_sg_avv;
  DeviceBuffer<double> d_sg_drv;
  DeviceBuffer<double> d_sg_rtay;
  DeviceBuffer<double> d_sg_ztay;

  // External field & integral buffers
  DeviceBuffer<double> d_ef_bsubu;
  DeviceBuffer<double> d_ef_bsubv;
  DeviceBuffer<double> d_ef_bdotn;
  DeviceBuffer<int> d_exceed_flags;

  DeviceBuffer<double> d_cheb_M_p;
  DeviceBuffer<double> d_cheb_M_m;
  DeviceBuffer<double> d_cheb_S_p;
  DeviceBuffer<double> d_cheb_S_m;
  DeviceBuffer<double> d_si_bvec_sin;

  DeviceBuffer<double> d_defect_fade;
  DeviceBuffer<double> d_reg_stencils;
  DeviceBuffer<double> d_greenp_fallback;
  DeviceBuffer<double> d_gstore;
  DeviceBuffer<double> d_grpmn_sin;
  DeviceBuffer<double> d_actemp;
  DeviceBuffer<double> d_astemp;
  DeviceBuffer<double> d_ls_bvec_sin;
  DeviceBuffer<double> d_matrix;
  DeviceBuffer<int> d_lu_piv;
  DeviceBuffer<int> d_lu_singular;
  DeviceBuffer<double> d_bvec_vac;

  // Output buffers (d_out_fields packs [bsqvac, vac_br, vac_bp, vac_bz])
  DeviceBuffer<double> d_vac_bsubu;
  DeviceBuffer<double> d_vac_bsubv;
  DeviceBuffer<double> d_out_fields;
  PinnedBuffer<double> h_out_fields;
  PinnedBuffer<double> h_bvec_vac;
  DeviceBuffer<double> d_out_scalars;
  PinnedBuffer<double> h_out_scalars;

  ~Impl() {
    if (stream != nullptr) {
      const cudaError_t probe = cudaStreamQuery(stream);
      if (probe != cudaErrorCudartUnloading) {
        if (active_device >= 0) {
          cudaSetDevice(active_device);
        }
        cudaStreamDestroy(stream);
      }
      stream = nullptr;
    }
  }

  void EnsureInitialized() {
    if (!initialized) {
      int device_count = 0;
      CudaCheck(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
      if (device_count <= 0) {
        throw std::runtime_error("[nestor_cuda] no CUDA device available");
      }
      int current_device = 0;
      CudaCheck(cudaGetDevice(&current_device), "cudaGetDevice");
      active_device = current_device;
      max_optin_smem = -1;
      CudaCheck(cudaStreamCreate(&stream), "cudaStreamCreate");
      initialized = true;
    } else {
      int current_device = -1;
      if (cudaGetDevice(&current_device) != cudaSuccess ||
          current_device != active_device) {
        CudaCheck(cudaSetDevice(active_device), "cudaSetDevice");
      }
    }
  }

  int MaxOptinSharedMemory() {
    if (max_optin_smem < 0) {
      if (cudaDeviceGetAttribute(&max_optin_smem,
                                 cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                 active_device) != cudaSuccess) {
        max_optin_smem = 48 * 1024;
      }
    }
    return max_optin_smem;
  }

  absl::Status EnsureMgridStaged(const Sizes& vac_s,
                                 const MGridProvider& mgrid) {
    const bool same_mgrid =
        mgrid_staged && mgrid_ptr == &mgrid &&
        mgrid_bR_ptr == mgrid.bR.data() && mgrid_nfp == mgrid.nfp &&
        mgrid_numR == mgrid.numR && mgrid_numZ == mgrid.numZ &&
        mgrid_numPhi == mgrid.numPhi;
    if (same_mgrid && mgrid_vac_nfp == vac_s.nfp &&
        mgrid_vac_nZeta == vac_s.nZeta &&
        d_phi_grid_idx.capacity() >= static_cast<std::size_t>(vac_s.nZeta)) {
      return absl::OkStatus();
    }

    const double phi_to_index =
        static_cast<double>(mgrid.nfp) * mgrid.numPhi /
        (2.0 * std::numbers::pi);
    std::vector<int> phi_idx(static_cast<std::size_t>(vac_s.nZeta), 0);
    for (int k = 0; k < vac_s.nZeta; ++k) {
      const double surface_phi =
          2.0 * std::numbers::pi * k /
          (static_cast<double>(vac_s.nfp) * vac_s.nZeta);
      const double phi_index = surface_phi * phi_to_index;
      const double phi_rounded = std::round(phi_index);
      if (std::abs(phi_index - phi_rounded) > 1.0e-8) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "MGridProvider::interpolate: phi = %.15g is not on the toroidal "
            "grid of %d points per field period.",
            surface_phi, mgrid.numPhi));
      }
      phi_idx[static_cast<std::size_t>(k)] =
          ((static_cast<int>(phi_rounded) % mgrid.numPhi) + mgrid.numPhi) %
          mgrid.numPhi;
    }

    if (same_mgrid) {
      d_phi_grid_idx.Ensure(phi_idx.size(), "alloc d_phi_grid_idx");
      CudaCheck(cudaMemcpyAsync(d_phi_grid_idx.data(), phi_idx.data(),
                                sizeof(int) * phi_idx.size(),
                                cudaMemcpyHostToDevice, stream),
                "h2d phi_grid_idx");
      mgrid_vac_nfp = vac_s.nfp;
      mgrid_vac_nZeta = vac_s.nZeta;
      return absl::OkStatus();
    }

    const std::size_t n_grid =
        static_cast<std::size_t>(mgrid.numPhi) * mgrid.numZ * mgrid.numR;
    d_mgrid_bR.Ensure(n_grid, "alloc d_mgrid_bR");
    d_mgrid_bP.Ensure(n_grid, "alloc d_mgrid_bP");
    d_mgrid_bZ.Ensure(n_grid, "alloc d_mgrid_bZ");
    d_phi_grid_idx.Ensure(phi_idx.size(), "alloc d_phi_grid_idx");

    CudaCheck(cudaMemcpyAsync(d_mgrid_bR.data(), mgrid.bR.data(),
                              sizeof(double) * n_grid, cudaMemcpyHostToDevice,
                              stream),
              "h2d mgrid bR");
    CudaCheck(cudaMemcpyAsync(d_mgrid_bP.data(), mgrid.bP.data(),
                              sizeof(double) * n_grid, cudaMemcpyHostToDevice,
                              stream),
              "h2d mgrid bP");
    CudaCheck(cudaMemcpyAsync(d_mgrid_bZ.data(), mgrid.bZ.data(),
                              sizeof(double) * n_grid, cudaMemcpyHostToDevice,
                              stream),
              "h2d mgrid bZ");
    CudaCheck(cudaMemcpyAsync(d_phi_grid_idx.data(), phi_idx.data(),
                              sizeof(int) * phi_idx.size(),
                              cudaMemcpyHostToDevice, stream),
              "h2d phi_grid_idx");

    mgrid_staged = true;
    mgrid_ptr = &mgrid;
    mgrid_bR_ptr = mgrid.bR.data();
    mgrid_nfp = mgrid.nfp;
    mgrid_numR = mgrid.numR;
    mgrid_numZ = mgrid.numZ;
    mgrid_numPhi = mgrid.numPhi;
    mgrid_vac_nfp = vac_s.nfp;
    mgrid_vac_nZeta = vac_s.nZeta;
    return absl::OkStatus();
  }

  void EnsureStaticTables(const Sizes& vac_s) {
    if (basis_staged && vac_nfp_cached == vac_s.nfp &&
        vac_mpol_cached == vac_s.mpol && vac_ntor_cached == vac_s.ntor &&
        vac_nThetaEven_cached == vac_s.nThetaEven &&
        vac_nZeta_cached == vac_s.nZeta) {
      return;
    }

    const FourierBasisFastToroidal vac_fb(&vac_s);
    const int nf = vac_s.ntor;
    const int mf = vac_s.mpol + 1;
    const int kL = mf + nf;

    auto stage_vec = [&](DeviceBuffer<double>& dst, const double* src,
                         std::size_t count, const char* what) {
      dst.Ensure(count, what);
      CudaCheck(cudaMemcpyAsync(dst.data(), src, sizeof(double) * count,
                                cudaMemcpyHostToDevice, stream),
                what);
    };

    stage_vec(d_vac_cosmu, vac_fb.cosmu.data(),
              static_cast<std::size_t>(vac_fb.cosmu.size()), "stage vac_cosmu");
    stage_vec(d_vac_sinmu, vac_fb.sinmu.data(),
              static_cast<std::size_t>(vac_fb.sinmu.size()), "stage vac_sinmu");
    stage_vec(d_vac_cosmum, vac_fb.cosmum.data(),
              static_cast<std::size_t>(vac_fb.cosmum.size()),
              "stage vac_cosmum");
    stage_vec(d_vac_sinmum, vac_fb.sinmum.data(),
              static_cast<std::size_t>(vac_fb.sinmum.size()),
              "stage vac_sinmum");
    stage_vec(d_vac_cosnv, vac_fb.cosnv.data(),
              static_cast<std::size_t>(vac_fb.cosnv.size()), "stage vac_cosnv");
    stage_vec(d_vac_sinnv, vac_fb.sinnv.data(),
              static_cast<std::size_t>(vac_fb.sinnv.size()), "stage vac_sinnv");
    stage_vec(d_vac_cosnvn, vac_fb.cosnvn.data(),
              static_cast<std::size_t>(vac_fb.cosnvn.size()),
              "stage vac_cosnvn");
    stage_vec(d_vac_sinnvn, vac_fb.sinnvn.data(),
              static_cast<std::size_t>(vac_fb.sinnvn.size()),
              "stage vac_sinnvn");
    stage_vec(d_vac_mscale, vac_fb.mscale.data(),
              static_cast<std::size_t>(vac_fb.mscale.size()),
              "stage vac_mscale");
    stage_vec(d_vac_nscale, vac_fb.nscale.data(),
              static_cast<std::size_t>(vac_fb.nscale.size()),
              "stage vac_nscale");
    stage_vec(d_vac_wInt, vac_s.wInt.data(),
              static_cast<std::size_t>(vac_s.wInt.size()), "stage vac_wInt");

    std::vector<double> cosnv_sc(
        static_cast<std::size_t>(nf + 1) * vac_s.nZeta);
    std::vector<double> sinnv_sc(
        static_cast<std::size_t>(nf + 1) * vac_s.nZeta);
    for (int n = 0; n <= nf; ++n) {
      const double sc = 1.0 / vac_fb.nscale[n];
      for (int k = 0; k < vac_s.nZeta; ++k) {
        const int idx = n * vac_s.nZeta + k;
        cosnv_sc[static_cast<std::size_t>(idx)] = vac_fb.cosnv[idx] * sc;
        sinnv_sc[static_cast<std::size_t>(idx)] = vac_fb.sinnv[idx] * sc;
      }
    }
    stage_vec(d_cosnv_scaled, cosnv_sc.data(), cosnv_sc.size(),
              "stage cosnv_scaled");
    stage_vec(d_sinnv_scaled, sinnv_sc.data(), sinnv_sc.size(),
              "stage sinnv_scaled");

    std::vector<double> cosmui_sc(
        static_cast<std::size_t>(vac_s.nThetaReduced) * (mf + 1));
    std::vector<double> sinmui_sc(
        static_cast<std::size_t>(vac_s.nThetaReduced) * (mf + 1));
    for (int l = 0; l < vac_s.nThetaReduced; ++l) {
      for (int m = 0; m <= mf; ++m) {
        const int idx_lm = l * (vac_s.mnyq2 + 1) + m;
        const double sc = 1.0 / vac_fb.mscale[m];
        cosmui_sc[static_cast<std::size_t>(l * (mf + 1) + m)] =
            vac_fb.cosmui[idx_lm] * sc;
        sinmui_sc[static_cast<std::size_t>(l * (mf + 1) + m)] =
            vac_fb.sinmui[idx_lm] * sc;
      }
    }
    stage_vec(d_cosmui_scaled, cosmui_sc.data(), cosmui_sc.size(),
              "stage cosmui_scaled");
    stage_vec(d_sinmui_scaled, sinmui_sc.data(), sinmui_sc.size(),
              "stage sinmui_scaled");

    std::vector<double> cos_per(static_cast<std::size_t>(vac_s.nfp));
    std::vector<double> sin_per(static_cast<std::size_t>(vac_s.nfp));
    const double omega_per = 2.0 * std::numbers::pi / vac_s.nfp;
    for (int p = 0; p < vac_s.nfp; ++p) {
      cos_per[static_cast<std::size_t>(p)] = std::cos(omega_per * p);
      sin_per[static_cast<std::size_t>(p)] = std::sin(omega_per * p);
    }
    stage_vec(d_cos_per, cos_per.data(), cos_per.size(), "stage cos_per");
    stage_vec(d_sin_per, sin_per.data(), sin_per.size(), "stage sin_per");

    std::vector<double> cos_phi(static_cast<std::size_t>(vac_s.nZeta));
    std::vector<double> sin_phi(static_cast<std::size_t>(vac_s.nZeta));
    const double omega_phi =
        2.0 * std::numbers::pi /
        (static_cast<double>(vac_s.nfp) * vac_s.nZeta);
    for (int k = 0; k < vac_s.nZeta; ++k) {
      cos_phi[static_cast<std::size_t>(k)] = std::cos(omega_phi * k);
      sin_phi[static_cast<std::size_t>(k)] = std::sin(omega_phi * k);
    }
    stage_vec(d_cos_phi, cos_phi.data(), cos_phi.size(), "stage cos_phi");
    stage_vec(d_sin_phi, sin_phi.data(), sin_phi.size(), "stage sin_phi");

    constexpr double kEpsTan = 1.0e-15;
    constexpr double kBigNo = 1.0e50;
    std::vector<double> tanu(static_cast<std::size_t>(vac_s.nThetaEven));
    for (int l = 0; l < vac_s.nThetaEven; ++l) {
      const double argu = std::numbers::pi / vac_s.nThetaEven * l;
      tanu[static_cast<std::size_t>(l)] =
          (std::abs(argu - 0.5 * std::numbers::pi) < kEpsTan)
              ? kBigNo
              : (2.0 * std::tan(argu));
    }
    stage_vec(d_tanu, tanu.data(), tanu.size(), "stage tanu");

    std::vector<double> tanv(static_cast<std::size_t>(vac_s.nZeta));
    for (int k = 0; k < vac_s.nZeta; ++k) {
      const double argv = std::numbers::pi / vac_s.nZeta * k;
      tanv[static_cast<std::size_t>(k)] =
          (std::abs(argv - 0.5 * std::numbers::pi) < kEpsTan)
              ? kBigNo
              : (2.0 * std::tan(argv));
    }
    stage_vec(d_tanv, tanv.data(), tanv.size(), "stage tanv");

    if (vac_s.nZeta == 1) {
      std::vector<double> tanv_per(kAxisymmetricToroidalImages);
      for (int p = 0; p < kAxisymmetricToroidalImages; ++p) {
        const double argv = std::numbers::pi * p / kAxisymmetricToroidalImages;
        tanv_per[static_cast<std::size_t>(p)] =
            (std::abs(argv - 0.5 * std::numbers::pi) < kEpsTan)
                ? kBigNo
                : (2.0 * std::tan(argv));
      }
      stage_vec(d_tanv_per, tanv_per.data(), tanv_per.size(), "stage tanv_per");
    }

    const int num_nodes = kL + 1;
    std::vector<double> theta(static_cast<std::size_t>(num_nodes));
    for (int i = 0; i < num_nodes; ++i) {
      theta[static_cast<std::size_t>(i)] =
          (i + 0.5) * std::numbers::pi / num_nodes;
    }
    std::vector<double> cmn_values(
        static_cast<std::size_t>(nf + 1) * (mf + 1) * num_nodes);
    for (int n = 0; n <= nf; ++n) {
      for (int m = 0; m <= mf; ++m) {
        for (int i = 0; i < num_nodes; ++i) {
          cmn_values[static_cast<std::size_t>((n * (mf + 1) + m) * num_nodes +
                                              i)] =
              EvaluateCmnPolynomialHost(
                  m, n, std::cos(theta[static_cast<std::size_t>(i)]));
        }
      }
    }
    std::vector<double> gamma_scaled(
        static_cast<std::size_t>(1 + nf + mf) * (nf + 1) * (mf + 1), 0.0);
    std::vector<double> p_nodes(static_cast<std::size_t>(num_nodes));
    for (int n = 0; n <= nf; ++n) {
      for (int m = 0; m <= mf; ++m) {
        const int n_m_ = (n * (mf + 1) + m) * num_nodes;
        const int n1m_ = ((n - 1) * (mf + 1) + m) * num_nodes;
        const int n_m1 = (n * (mf + 1) + (m - 1)) * num_nodes;
        const int n1m1 = ((n - 1) * (mf + 1) + (m - 1)) * num_nodes;
        for (int i = 0; i < num_nodes; ++i) {
          if (m == 0 && n == 0) {
            p_nodes[static_cast<std::size_t>(i)] = cmn_values[n_m_ + i];
          } else if (m == 0 && n > 0) {
            p_nodes[static_cast<std::size_t>(i)] =
                0.5 * (cmn_values[n_m_ + i] + cmn_values[n1m_ + i]);
          } else if (m > 0 && n == 0) {
            p_nodes[static_cast<std::size_t>(i)] =
                0.5 * (cmn_values[n_m_ + i] + cmn_values[n_m1 + i]);
          } else {
            p_nodes[static_cast<std::size_t>(i)] =
                0.5 * (cmn_values[n_m_ + i] + cmn_values[n1m_ + i] +
                       cmn_values[n_m1 + i] + cmn_values[n1m1 + i]);
          }
        }
        const double inv_mn_scale =
            1.0 / (vac_fb.mscale[m] * vac_fb.nscale[n]);
        for (int k = 0; k <= m + n; ++k) {
          double sum = 0.0;
          for (int i = 0; i < num_nodes; ++i) {
            sum += p_nodes[static_cast<std::size_t>(i)] *
                   std::cos(k * theta[static_cast<std::size_t>(i)]);
          }
          const double coeff = ((k == 0) ? 1.0 : 2.0) * sum / num_nodes;
          gamma_scaled[static_cast<std::size_t>(
              (k * (nf + 1) + n) * (mf + 1) + m)] = coeff * inv_mn_scale;
        }
      }
    }
    stage_vec(d_cheb_gamma_scaled, gamma_scaled.data(), gamma_scaled.size(),
              "stage cheb_gamma_scaled");

    const int k_stride = kL + kMaxTail + 3;
    std::vector<double> factors(static_cast<std::size_t>(6) * k_stride, 0.0);
    for (int k = 2; k < k_stride; ++k) {
      const double kd = static_cast<double>(k);
      factors[0 * k_stride + k] = (kd - 2.0) / (4.0 * (kd - 1.0));
      factors[1 * k_stride + k] = (2.0 * kd - 3.0) / (2.0 * (kd - 1.0));
      factors[2 * k_stride + k] = 1.0 / (2.0 * (kd * kd - 1.0));
      factors[3 * k_stride + k] = (2.0 * kd + 3.0) / (2.0 * (kd + 1.0));
      factors[4 * k_stride + k] = (kd + 2.0) / (4.0 * (kd + 1.0));
      factors[5 * k_stride + k] = 1.0 / (kd * kd - 1.0);
    }
    stage_vec(d_cheb_factors, factors.data(), factors.size(),
              "stage cheb_factors");

    basis_staged = true;
    vac_nfp_cached = vac_s.nfp;
    vac_mpol_cached = vac_s.mpol;
    vac_ntor_cached = vac_s.ntor;
    vac_nThetaEven_cached = vac_s.nThetaEven;
    vac_nZeta_cached = vac_s.nZeta;
    lu_valid = false;
  }

  int EnsureBuffers(const Sizes& vac_s) {
    const int nf = vac_s.ntor;
    const int mf = vac_s.mpol + 1;
    const int mnpd = (mf + 1) * (2 * nf + 1);
    const int kL = mf + nf;
    const int k_stride = kL + kMaxTail + 3;
    const int num_zt = vac_s.nThetaReduced * vac_s.nZeta;
    const int nuv_full = vac_s.nThetaEven * vac_s.nZeta;
    const int vac_mnsize = vac_s.mpol * (vac_s.ntor + 1);
    const int nvper_ext =
        (vac_s.nZeta == 1) ? kAxisymmetricToroidalImages : vac_s.nfp;

    const int cheb_workers = std::min(
        kMaxChebWorkers, std::max(32, ((2 * num_zt + 31) / 32) * 32));
    d_cheb_scratch.Ensure(
        static_cast<std::size_t>(3) * k_stride * cheb_workers,
        "alloc d_cheb_scratch");

    d_vac_flags.Ensure(2, "alloc d_vac_flags");
    const std::size_t in_pack_elems =
        static_cast<std::size_t>(4) * vac_mnsize +
        static_cast<std::size_t>(2) * vac_s.nZeta;
    h_in_pack.Ensure(in_pack_elems, "alloc h_in_pack");
    d_in_pack.Ensure(in_pack_elems, "alloc d_in_pack");
    d_axis_xyz.Ensure(
        static_cast<std::size_t>(7) * (vac_s.nZeta * nvper_ext + 1),
        "alloc d_axis_xyz");

    d_sg_r1b.Ensure(nuv_full, "alloc d_sg_r1b");
    d_sg_z1b.Ensure(nuv_full, "alloc d_sg_z1b");
    d_sg_rzb2.Ensure(nuv_full, "alloc d_sg_rzb2");
    d_sg_rcosuv.Ensure(nuv_full, "alloc d_sg_rcosuv");
    d_sg_rsinuv.Ensure(nuv_full, "alloc d_sg_rsinuv");

    d_sg_rub.Ensure(num_zt, "alloc d_sg_rub");
    d_sg_rvb.Ensure(num_zt, "alloc d_sg_rvb");
    d_sg_zub.Ensure(num_zt, "alloc d_sg_zub");
    d_sg_zvb.Ensure(num_zt, "alloc d_sg_zvb");
    d_sg_ruu.Ensure(num_zt, "alloc d_sg_ruu");
    d_sg_ruv.Ensure(num_zt, "alloc d_sg_ruv");
    d_sg_rvv.Ensure(num_zt, "alloc d_sg_rvv");
    d_sg_zuu.Ensure(num_zt, "alloc d_sg_zuu");
    d_sg_zuv.Ensure(num_zt, "alloc d_sg_zuv");
    d_sg_zvv.Ensure(num_zt, "alloc d_sg_zvv");
    d_sg_snr.Ensure(num_zt, "alloc d_sg_snr");
    d_sg_snv.Ensure(num_zt, "alloc d_sg_snv");
    d_sg_snz.Ensure(num_zt, "alloc d_sg_snz");
    d_sg_guu.Ensure(num_zt, "alloc d_sg_guu");
    d_sg_guv.Ensure(num_zt, "alloc d_sg_guv");
    d_sg_gvv.Ensure(num_zt, "alloc d_sg_gvv");
    d_sg_auu.Ensure(num_zt, "alloc d_sg_auu");
    d_sg_auv.Ensure(num_zt, "alloc d_sg_auv");
    d_sg_avv.Ensure(num_zt, "alloc d_sg_avv");
    d_sg_drv.Ensure(num_zt, "alloc d_sg_drv");
    d_sg_rtay.Ensure(static_cast<std::size_t>(num_zt) * kTaylorTerms,
                     "alloc d_sg_rtay");
    d_sg_ztay.Ensure(static_cast<std::size_t>(num_zt) * kTaylorTerms,
                     "alloc d_sg_ztay");

    d_ef_bsubu.Ensure(num_zt, "alloc d_ef_bsubu");
    d_ef_bsubv.Ensure(num_zt, "alloc d_ef_bsubv");
    d_ef_bdotn.Ensure(num_zt, "alloc d_ef_bdotn");
    d_exceed_flags.Ensure(2, "alloc d_exceed_flags");

    const std::size_t cheb_m_alloc =
        static_cast<std::size_t>(kL + 1) * num_zt;
    d_cheb_M_p.Ensure(cheb_m_alloc, "alloc d_cheb_M_p");
    d_cheb_M_m.Ensure(cheb_m_alloc, "alloc d_cheb_M_m");
    d_cheb_S_p.Ensure(cheb_m_alloc, "alloc d_cheb_S_p");
    d_cheb_S_m.Ensure(cheb_m_alloc, "alloc d_cheb_S_m");
    d_si_bvec_sin.Ensure(mnpd, "alloc d_si_bvec_sin");

    d_defect_fade.Ensure(1, "alloc d_defect_fade");
    d_reg_stencils.Ensure(static_cast<std::size_t>(num_zt) * 10,
                          "alloc d_reg_stencils");
    d_gstore.Ensure(nuv_full, "alloc d_gstore");
    d_grpmn_sin.Ensure(static_cast<std::size_t>(mnpd) * num_zt,
                       "alloc d_grpmn_sin");
    const std::size_t a_temp_alloc =
        static_cast<std::size_t>(mnpd) * (2 * nf + 1) * vac_s.nThetaReduced;
    d_actemp.Ensure(a_temp_alloc, "alloc d_actemp");
    d_astemp.Ensure(a_temp_alloc, "alloc d_astemp");
    d_ls_bvec_sin.Ensure(mnpd, "alloc d_ls_bvec_sin");
    d_matrix.Ensure(static_cast<std::size_t>(mnpd) * mnpd, "alloc d_matrix");
    d_lu_piv.Ensure(mnpd, "alloc d_lu_piv");
    d_lu_singular.Ensure(1, "alloc d_lu_singular");
    d_bvec_vac.Ensure(mnpd, "alloc d_bvec_vac");

    d_vac_bsubu.Ensure(num_zt, "alloc d_vac_bsubu");
    d_vac_bsubv.Ensure(num_zt, "alloc d_vac_bsubv");
    d_out_fields.Ensure(static_cast<std::size_t>(4) * num_zt,
                        "alloc d_out_fields");
    h_out_fields.Ensure(static_cast<std::size_t>(4) * num_zt,
                        "alloc h_out_fields");
    h_bvec_vac.Ensure(mnpd, "alloc h_bvec_vac");
    d_out_scalars.Ensure(kOutScalars, "alloc d_out_scalars");
    h_out_scalars.Ensure(kOutScalars, "alloc h_out_scalars");
    return cheb_workers;
  }
};

bool NestorCudaAvailable() {
  if (const char* disable = std::getenv("VMECPP_DISABLE_CUDA_NESTOR")) {
    if (disable[0] != '\0' && std::strcmp(disable, "0") != 0) {
      return false;
    }
  }
  int device_count = 0;
  const cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err != cudaSuccess || device_count <= 0) {
    cudaGetLastError();
    return false;
  }
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) !=
      cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

NestorCudaState::NestorCudaState() : impl_(std::make_unique<Impl>()) {}
NestorCudaState::~NestorCudaState() = default;

const absl::Status& NestorCudaState::LastStatus() const {
  return impl_->last_status;
}

void NestorCudaState::RunUpdate(
    const Sizes& vac_s, const MGridProvider& mgrid, std::span<const double> rCC,
    std::span<const double> rSS, std::span<const double> zSC,
    std::span<const double> zCS, int sign_of_jacobian,
    std::span<const double> rAxis, std::span<const double> zAxis,
    double* bSubUVac, double* bSubVVac, double net_toroidal_current,
    int ivacskip, std::span<double> bvec_share, std::span<double> bsqvac_share,
    std::span<double> vac_br_share, std::span<double> vac_bp_share,
    std::span<double> vac_bz_share) {
  auto& N = *impl_;
  try {
    N.EnsureInitialized();
    cudaStream_t st = N.stream;

    absl::Status mgrid_status = N.EnsureMgridStaged(vac_s, mgrid);
    if (!mgrid_status.ok()) {
      (void)(N.last_status = mgrid_status);
      return;
    }
    N.EnsureStaticTables(vac_s);
    const int cheb_workers = N.EnsureBuffers(vac_s);

    const int nf = vac_s.ntor;
    const int mf = vac_s.mpol + 1;
    const int mnpd = (mf + 1) * (2 * nf + 1);
    const int kL = mf + nf;
    const int k_stride = kL + kMaxTail + 3;
    const int num_zt = vac_s.nThetaReduced * vac_s.nZeta;
    const int nuv_full = vac_s.nThetaEven * vac_s.nZeta;
    const int vac_mnsize = vac_s.mpol * (vac_s.ntor + 1);
    const int nvper_ext =
        (vac_s.nZeta == 1) ? kAxisymmetricToroidalImages : vac_s.nfp;

    const bool full = (ivacskip == 0 || !N.lu_valid);
    const std::array<std::uint8_t, 2> h_flags = {
        1, static_cast<std::uint8_t>(full ? 1 : 0)};
    CudaCheck(cudaMemcpyAsync(N.d_vac_flags.data(), h_flags.data(),
                              sizeof(h_flags), cudaMemcpyHostToDevice, st),
              "h2d d_vac_flags");

    const std::uint8_t* d_active = N.d_vac_flags.data();
    const std::uint8_t* d_full = N.d_vac_flags.data() + 1;

    auto copy_or_zero = [](double* dst, std::span<const double> src,
                           int count) {
      if (static_cast<int>(src.size()) >= count) {
        std::memcpy(dst, src.data(),
                    static_cast<std::size_t>(count) * sizeof(double));
      } else {
        std::memset(dst, 0, static_cast<std::size_t>(count) * sizeof(double));
      }
    };

    double* h_in = N.h_in_pack.data();
    copy_or_zero(h_in + static_cast<std::size_t>(0) * vac_mnsize, rCC,
                 vac_mnsize);
    copy_or_zero(h_in + static_cast<std::size_t>(1) * vac_mnsize, rSS,
                 vac_mnsize);
    copy_or_zero(h_in + static_cast<std::size_t>(2) * vac_mnsize, zSC,
                 vac_mnsize);
    copy_or_zero(h_in + static_cast<std::size_t>(3) * vac_mnsize, zCS,
                 vac_mnsize);
    copy_or_zero(h_in + static_cast<std::size_t>(4) * vac_mnsize, rAxis,
                 vac_s.nZeta);
    copy_or_zero(h_in + static_cast<std::size_t>(4) * vac_mnsize + vac_s.nZeta,
                 zAxis, vac_s.nZeta);

    const std::size_t in_pack_elems =
        static_cast<std::size_t>(4) * vac_mnsize +
        static_cast<std::size_t>(2) * vac_s.nZeta;
    CudaCheck(cudaMemcpyAsync(N.d_in_pack.data(), N.h_in_pack.data(),
                              sizeof(double) * in_pack_elems,
                              cudaMemcpyHostToDevice, st),
              "h2d d_in_pack");
    CudaCheck(cudaMemsetAsync(N.d_exceed_flags.data(), 0, sizeof(int) * 2, st),
              "zero d_exceed_flags");
    if (full) {
      CudaCheck(cudaMemsetAsync(N.d_lu_singular.data(), 0, sizeof(int), st),
                "zero d_lu_singular");
    }

    const double* d_lcfs_rcc = N.d_in_pack.data();
    const double* d_lcfs_rss =
        N.d_in_pack.data() + static_cast<std::size_t>(1) * vac_mnsize;
    const double* d_lcfs_zsc =
        N.d_in_pack.data() + static_cast<std::size_t>(2) * vac_mnsize;
    const double* d_lcfs_zcs =
        N.d_in_pack.data() + static_cast<std::size_t>(3) * vac_mnsize;
    const double* d_raxis =
        N.d_in_pack.data() + static_cast<std::size_t>(4) * vac_mnsize;
    const double* d_zaxis = d_raxis + vac_s.nZeta;

    {
      constexpr int kTpb = 128;
      const dim3 grid((num_zt + kTpb - 1) / kTpb, 1, 1);
      k_nestor_surface_geometry<<<grid, kTpb, 0, st>>>(
          1, vac_s.mpol, vac_s.ntor, vac_s.mpol, vac_s.ntor, vac_s.nfp,
          vac_s.mnyq2 + 1, vac_s.nThetaEven, vac_s.nThetaReduced, vac_s.nZeta,
          sign_of_jacobian, d_active, d_full, d_lcfs_rcc, d_lcfs_rss,
          d_lcfs_zsc, d_lcfs_zcs, N.d_vac_cosmu.data(), N.d_vac_sinmu.data(),
          N.d_vac_cosmum.data(), N.d_vac_sinmum.data(), N.d_vac_cosnv.data(),
          N.d_vac_sinnv.data(), N.d_vac_cosnvn.data(), N.d_vac_sinnvn.data(),
          N.d_cos_phi.data(), N.d_sin_phi.data(), N.d_sg_r1b.data(),
          N.d_sg_z1b.data(), N.d_sg_rzb2.data(), N.d_sg_rcosuv.data(),
          N.d_sg_rsinuv.data(), N.d_sg_rub.data(), N.d_sg_rvb.data(),
          N.d_sg_zub.data(), N.d_sg_zvb.data(), N.d_sg_ruu.data(),
          N.d_sg_ruv.data(), N.d_sg_rvv.data(), N.d_sg_zuu.data(),
          N.d_sg_zuv.data(), N.d_sg_zvv.data(), N.d_sg_snr.data(),
          N.d_sg_snv.data(), N.d_sg_snz.data(), N.d_sg_guu.data(),
          N.d_sg_guv.data(), N.d_sg_gvv.data(), N.d_sg_auu.data(),
          N.d_sg_auv.data(), N.d_sg_avv.data(), N.d_sg_drv.data());
      CudaCheck(cudaGetLastError(), "k_nestor_surface_geometry launch");
    }

    if (full) {
      constexpr int kTpb = 128;
      const dim3 grid((num_zt + kTpb - 1) / kTpb, 1, 1);
      k_nestor_taylor<<<grid, kTpb, 0, st>>>(
          1, vac_s.mpol, vac_s.ntor, vac_s.mpol, vac_s.ntor, vac_s.mnyq2 + 1,
          vac_s.nThetaReduced, vac_s.nZeta, d_active, d_full, d_lcfs_rcc,
          d_lcfs_rss, d_lcfs_zsc, d_lcfs_zcs, N.d_vac_cosmu.data(),
          N.d_vac_sinmu.data(), N.d_vac_cosnv.data(), N.d_vac_sinnv.data(),
          N.d_sg_rtay.data(), N.d_sg_ztay.data());
      CudaCheck(cudaGetLastError(), "k_nestor_taylor launch");
    }

    {
      constexpr int kTpb = 64;
      const int n_segs = vac_s.nZeta * nvper_ext;
      const dim3 grid_ax((n_segs + kTpb - 1) / kTpb, 1, 1);
      k_nestor_build_axis_xyz<<<grid_ax, kTpb, 0, st>>>(
          1, vac_s.nZeta, nvper_ext, d_active, d_raxis, d_zaxis,
          N.d_cos_phi.data(), N.d_sin_phi.data(), N.d_axis_xyz.data());
      CudaCheck(cudaGetLastError(), "k_nestor_build_axis_xyz launch");

      constexpr int kTpbEf = 32;
      const std::size_t ax_smem =
          static_cast<std::size_t>(7) * n_segs * sizeof(double);
      const bool use_smem_ax = (ax_smem <= static_cast<std::size_t>(32 * 1024));
      const dim3 grid_ef((num_zt + kTpbEf - 1) / kTpbEf, 1, 1);
      k_nestor_external_field<<<grid_ef, kTpbEf, use_smem_ax ? ax_smem : 0,
                                st>>>(
          1, vac_s.nThetaEven, vac_s.nThetaReduced, vac_s.nZeta, nvper_ext,
          use_smem_ax, mgrid.numR, mgrid.minR, mgrid.maxR, mgrid.deltaR,
          mgrid.numZ, mgrid.minZ, mgrid.maxZ, mgrid.deltaZ, d_active,
          N.d_phi_grid_idx.data(), N.d_mgrid_bR.data(), N.d_mgrid_bP.data(),
          N.d_mgrid_bZ.data(), N.d_cos_phi.data(), N.d_sin_phi.data(),
          net_toroidal_current, N.d_axis_xyz.data(), N.d_sg_r1b.data(),
          N.d_sg_z1b.data(), N.d_sg_rub.data(), N.d_sg_rvb.data(),
          N.d_sg_zub.data(), N.d_sg_zvb.data(), N.d_sg_snr.data(),
          N.d_sg_snv.data(), N.d_sg_snz.data(), N.d_ef_bsubu.data(),
          N.d_ef_bsubv.data(), N.d_ef_bdotn.data(), N.d_exceed_flags.data());
      CudaCheck(cudaGetLastError(), "k_nestor_external_field launch");
    }

    {
      constexpr int kTpb = 32;
      const int cheb_blocks = cheb_workers / kTpb;
      k_nestor_singular_moments<<<cheb_blocks, kTpb, 0, st>>>(
          1, num_zt, kL, k_stride, d_active, d_full, N.d_sg_guu.data(),
          N.d_sg_guv.data(), N.d_sg_gvv.data(), N.d_sg_auu.data(),
          N.d_sg_auv.data(), N.d_sg_avv.data(), N.d_cheb_factors.data(),
          N.d_cheb_scratch.data(), N.d_cheb_M_p.data(), N.d_cheb_M_m.data(),
          N.d_cheb_S_p.data(), N.d_cheb_S_m.data());
      CudaCheck(cudaGetLastError(), "k_nestor_singular_moments launch");

      const dim3 grid_bvec((mf + 1) * (nf + 1), 1, 1);
      k_nestor_singular_bvec<<<grid_bvec, 128, 0, st>>>(
          1, mf, nf, vac_s.mnyq2 + 1, vac_s.nThetaReduced, vac_s.nZeta,
          d_active, N.d_vac_cosmu.data(), N.d_vac_sinmu.data(),
          N.d_vac_cosnv.data(), N.d_vac_sinnv.data(), N.d_vac_wInt.data(),
          N.d_ef_bdotn.data(), N.d_cheb_gamma_scaled.data(),
          N.d_cheb_M_p.data(), N.d_cheb_M_m.data(), N.d_si_bvec_sin.data());
      CudaCheck(cudaGetLastError(), "k_nestor_singular_bvec launch");
    }

    if (full) {
      k_nestor_defect_fade<<<1, 128, 0, st>>>(
          1, vac_s.nThetaEven, vac_s.nThetaReduced, vac_s.nZeta, d_active,
          d_full, N.d_sg_snr.data(), N.d_sg_snv.data(), N.d_sg_snz.data(),
          N.d_sg_guu.data(), N.d_sg_guv.data(), N.d_sg_gvv.data(),
          N.d_sg_auu.data(), N.d_sg_auv.data(), N.d_sg_avv.data(),
          N.d_defect_fade.data());
      CudaCheck(cudaGetLastError(), "k_nestor_defect_fade launch");

      {
        constexpr int kTpb = 64;
        const dim3 grid((num_zt + kTpb - 1) / kTpb, 1, 1);
        k_nestor_singular_defects<<<grid, kTpb, 0, st>>>(
            1, vac_s.nfp, vac_s.nThetaEven, vac_s.nThetaReduced, vac_s.nZeta,
            d_active, d_full, N.d_defect_fade.data(), N.d_cos_phi.data(),
            N.d_sin_phi.data(), N.d_sg_r1b.data(), N.d_sg_z1b.data(),
            N.d_sg_rcosuv.data(), N.d_sg_rsinuv.data(), N.d_sg_snr.data(),
            N.d_sg_snv.data(), N.d_sg_snz.data(), N.d_sg_guu.data(),
            N.d_sg_guv.data(), N.d_sg_gvv.data(), N.d_sg_auu.data(),
            N.d_sg_auv.data(), N.d_sg_avv.data(), N.d_sg_rtay.data(),
            N.d_sg_ztay.data(), N.d_reg_stencils.data());
        CudaCheck(cudaGetLastError(), "k_nestor_singular_defects launch");
      }

      {
        const std::size_t g12_bytes =
            static_cast<std::size_t>(2) * vac_s.nThetaReduced * (nf + 1) *
            sizeof(double);
        const std::size_t full_smem =
            static_cast<std::size_t>(nuv_full) * sizeof(double) + g12_bytes;
        const int max_smem = N.MaxOptinSharedMemory();
        const bool use_smem = (static_cast<int>(full_smem) <= max_smem);
        const std::size_t launch_smem = use_smem ? full_smem : g12_bytes;
        if (!use_smem) {
          N.d_greenp_fallback.Ensure(
              static_cast<std::size_t>(num_zt) * nuv_full,
              "alloc d_greenp_fallback");
        }
        if (launch_smem > static_cast<std::size_t>(48 * 1024) &&
            static_cast<int>(launch_smem) > N.greenp_smem_attr_cached) {
          CudaCheck(
              cudaFuncSetAttribute(k_nestor_reg_greenp_and_fourp,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(launch_smem)),
              "cudaFuncSetAttribute k_nestor_reg_greenp_and_fourp");
          N.greenp_smem_attr_cached = static_cast<int>(launch_smem);
        }

        const dim3 grid(num_zt, 1, 1);
        k_nestor_reg_greenp_and_fourp<<<grid, 128, launch_smem, st>>>(
            1, vac_s.nfp, mf, nf, vac_s.nThetaEven, vac_s.nThetaReduced,
            vac_s.nZeta, use_smem, d_active, d_full, N.d_cos_per.data(),
            N.d_sin_per.data(), N.d_tanu.data(), N.d_tanv.data(),
            N.d_tanv_per.data(), N.d_sg_r1b.data(), N.d_sg_z1b.data(),
            N.d_sg_rzb2.data(), N.d_sg_rcosuv.data(), N.d_sg_rsinuv.data(),
            N.d_sg_snr.data(), N.d_sg_snv.data(), N.d_sg_snz.data(),
            N.d_sg_guu.data(), N.d_sg_guv.data(), N.d_sg_gvv.data(),
            N.d_sg_auu.data(), N.d_sg_auv.data(), N.d_sg_avv.data(),
            N.d_sg_drv.data(), N.d_reg_stencils.data(),
            N.d_cosnv_scaled.data(), N.d_sinnv_scaled.data(),
            N.d_cosmui_scaled.data(), N.d_sinmui_scaled.data(),
            N.d_greenp_fallback.data(), N.d_grpmn_sin.data());
        CudaCheck(cudaGetLastError(), "k_nestor_reg_greenp_and_fourp launch");
      }

      {
        constexpr int kTpb = 128;
        const dim3 grid((num_zt + kTpb - 1) / kTpb, (mf + 1) * (nf + 1), 1);
        k_nestor_singular_add_grpmn<<<grid, kTpb, 0, st>>>(
            1, vac_s.nfp, mf, nf, vac_s.mnyq2 + 1, vac_s.nThetaReduced,
            vac_s.nZeta, d_active, d_full, N.d_vac_cosmu.data(),
            N.d_vac_sinmu.data(), N.d_vac_cosnv.data(), N.d_vac_sinnv.data(),
            N.d_cheb_gamma_scaled.data(), N.d_cheb_S_p.data(),
            N.d_cheb_S_m.data(), N.d_grpmn_sin.data());
        CudaCheck(cudaGetLastError(), "k_nestor_singular_add_grpmn launch");
      }

      {
        const dim3 grid(nuv_full, 1, 1);
        k_nestor_reg_gstore<<<grid, 128, 0, st>>>(
            1, vac_s.nfp, vac_s.nThetaEven, vac_s.nThetaReduced, vac_s.nZeta,
            d_active, d_full, N.d_cos_per.data(), N.d_sin_per.data(),
            N.d_tanu.data(), N.d_tanv.data(), N.d_tanv_per.data(),
            N.d_vac_wInt.data(), N.d_ef_bdotn.data(), N.d_sg_z1b.data(),
            N.d_sg_rzb2.data(), N.d_sg_rcosuv.data(), N.d_sg_rsinuv.data(),
            N.d_sg_guu.data(), N.d_sg_guv.data(), N.d_sg_gvv.data(),
            N.d_reg_stencils.data(), N.d_gstore.data());
        CudaCheck(cudaGetLastError(), "k_nestor_reg_gstore launch");
      }

      {
        constexpr int kTpb = 64;
        const dim3 grid((mnpd + kTpb - 1) / kTpb, 1, 1);
        k_nestor_source_bvec<<<grid, kTpb, 0, st>>>(
            1, mf, nf, vac_s.nThetaEven, vac_s.nThetaReduced, vac_s.nZeta,
            d_active, d_full, N.d_gstore.data(), N.d_cosnv_scaled.data(),
            N.d_sinnv_scaled.data(), N.d_cosmui_scaled.data(),
            N.d_sinmui_scaled.data(), N.d_ls_bvec_sin.data());
        CudaCheck(cudaGetLastError(), "k_nestor_source_bvec launch");
      }

      {
        constexpr int kTpb = 128;
        const int total_kv = mnpd * (nf + 1) * vac_s.nThetaReduced;
        const dim3 grid_kv((total_kv + kTpb - 1) / kTpb, 1, 1);
        k_nestor_kv_dft<<<grid_kv, kTpb, 0, st>>>(
            1, mf, nf, vac_s.nThetaReduced, vac_s.nZeta, d_active, d_full,
            N.d_grpmn_sin.data(), N.d_cosnv_scaled.data(),
            N.d_sinnv_scaled.data(), N.d_actemp.data(), N.d_astemp.data());
        CudaCheck(cudaGetLastError(), "k_nestor_kv_dft launch");

        const int mat_elems = mnpd * mnpd;
        const dim3 grid_ku((mat_elems + kTpb - 1) / kTpb, 1, 1);
        k_nestor_ku_dft_and_build_matrix<<<grid_ku, kTpb, 0, st>>>(
            1, mf, nf, vac_s.nThetaReduced, d_active, d_full, N.d_actemp.data(),
            N.d_astemp.data(), N.d_cosmui_scaled.data(),
            N.d_sinmui_scaled.data(), N.d_matrix.data());
        CudaCheck(cudaGetLastError(),
                  "k_nestor_ku_dft_and_build_matrix launch");

        k_nestor_lu_decompose<<<1, 256, 0, st>>>(
            1, mnpd, d_active, d_full, N.d_matrix.data(), N.d_lu_piv.data(),
            N.d_lu_singular.data());
        CudaCheck(cudaGetLastError(), "k_nestor_lu_decompose launch");
      }
    }

    {
      const std::size_t x_smem =
          static_cast<std::size_t>(mnpd) * sizeof(double);
      const bool use_smem_x = (x_smem <= static_cast<std::size_t>(40 * 1024));
      k_nestor_lu_solve<<<1, 64, use_smem_x ? x_smem : 0, st>>>(
          1, vac_s.nfp, mf, nf, use_smem_x, d_active, N.d_matrix.data(),
          N.d_lu_piv.data(), N.d_lu_singular.data(), N.d_ls_bvec_sin.data(),
          N.d_si_bvec_sin.data(), N.d_bvec_vac.data());
      CudaCheck(cudaGetLastError(), "k_nestor_lu_solve launch");
    }

    double* d_bsqvac = N.d_out_fields.data();
    double* d_vac_br = d_bsqvac + num_zt;
    double* d_vac_bp = d_vac_br + num_zt;
    double* d_vac_bz = d_vac_bp + num_zt;

    {
      constexpr int kTpbPot = 32;
      const std::size_t bvec_smem =
          static_cast<std::size_t>(mnpd) * sizeof(double);
      const bool use_smem_bv =
          (bvec_smem <= static_cast<std::size_t>(32 * 1024));
      const dim3 grid_pot((num_zt + kTpbPot - 1) / kTpbPot, 1, 1);
      k_nestor_potential_and_bsqvac<<<grid_pot, kTpbPot,
                                      use_smem_bv ? bvec_smem : 0, st>>>(
          1, vac_s.nfp, mf, nf, vac_s.mnyq2 + 1, vac_s.nThetaEven,
          vac_s.nThetaReduced, vac_s.nZeta, use_smem_bv, d_active,
          N.d_bvec_vac.data(), N.d_vac_cosmu.data(), N.d_vac_sinmu.data(),
          N.d_vac_cosnv.data(), N.d_vac_sinnv.data(), N.d_vac_mscale.data(),
          N.d_vac_nscale.data(), N.d_ef_bsubu.data(), N.d_ef_bsubv.data(),
          N.d_sg_r1b.data(), N.d_sg_rub.data(), N.d_sg_rvb.data(),
          N.d_sg_zub.data(), N.d_sg_zvb.data(), N.d_sg_guu.data(),
          N.d_sg_guv.data(), N.d_sg_gvv.data(), N.d_vac_bsubu.data(),
          N.d_vac_bsubv.data(), d_bsqvac, d_vac_br, d_vac_bp, d_vac_bz);
      CudaCheck(cudaGetLastError(), "k_nestor_potential_and_bsqvac launch");
    }

    k_nestor_reduce_scalars<<<1, 128, 0, st>>>(
        vac_s.nThetaReduced, vac_s.nZeta, sign_of_jacobian,
        N.d_vac_wInt.data(), N.d_vac_bsubu.data(), N.d_vac_bsubv.data(),
        N.d_exceed_flags.data(), N.d_lu_singular.data(),
        N.d_out_scalars.data());
    CudaCheck(cudaGetLastError(), "k_nestor_reduce_scalars launch");

    CudaCheck(cudaMemcpyAsync(N.h_out_fields.data(), N.d_out_fields.data(),
                              sizeof(double) * 4 * num_zt,
                              cudaMemcpyDeviceToHost, st),
              "d2h nestor out_fields");
    CudaCheck(cudaMemcpyAsync(N.h_bvec_vac.data(), N.d_bvec_vac.data(),
                              sizeof(double) * mnpd, cudaMemcpyDeviceToHost,
                              st),
              "d2h nestor bvec_vac");
    CudaCheck(cudaMemcpyAsync(N.h_out_scalars.data(), N.d_out_scalars.data(),
                              sizeof(double) * kOutScalars,
                              cudaMemcpyDeviceToHost, st),
              "d2h nestor out_scalars");
    CudaCheck(cudaStreamSynchronize(st), "nestor stream sync");

    const double* sc = N.h_out_scalars.data();
    const bool exceed_r = (sc[2] != 0.0);
    const bool exceed_z = (sc[3] != 0.0);
    const bool lu_singular = (sc[4] != 0.0);

    if (lu_singular) {
      N.lu_valid = false;
      (void)(N.last_status = absl::InternalError(
                 "singular matrix in LaplaceSolver::DecomposeMatrix"));
      return;
    }
    if (full) {
      N.lu_valid = true;
    }

    *bSubUVac = sc[0];
    *bSubVVac = sc[1];
    std::memcpy(bvec_share.data(), N.h_bvec_vac.data(),
                static_cast<std::size_t>(mnpd) * sizeof(double));
    const double* h_fields = N.h_out_fields.data();
    const std::size_t zt_bytes =
        static_cast<std::size_t>(num_zt) * sizeof(double);
    std::memcpy(bsqvac_share.data(), h_fields + 0 * num_zt, zt_bytes);
    std::memcpy(vac_br_share.data(), h_fields + 1 * num_zt, zt_bytes);
    std::memcpy(vac_bp_share.data(), h_fields + 2 * num_zt, zt_bytes);
    std::memcpy(vac_bz_share.data(), h_fields + 3 * num_zt, zt_bytes);

    if (exceed_r || exceed_z) {
      std::vector<double> r_host(static_cast<std::size_t>(num_zt));
      std::vector<double> z_host(static_cast<std::size_t>(num_zt));
      CudaCheck(cudaMemcpyAsync(r_host.data(), N.d_sg_r1b.data(), zt_bytes,
                                cudaMemcpyDeviceToHost, st),
                "d2h exceed r1b");
      CudaCheck(cudaMemcpyAsync(z_host.data(), N.d_sg_z1b.data(), zt_bytes,
                                cudaMemcpyDeviceToHost, st),
                "d2h exceed z1b");
      CudaCheck(cudaStreamSynchronize(st), "exceed r1b/z1b sync");
      const auto [min_r_it, max_r_it] =
          std::minmax_element(r_host.begin(), r_host.end());
      const auto [min_z_it, max_z_it] =
          std::minmax_element(z_host.begin(), z_host.end());
      std::string exceeded_extents;
      if (exceed_r) {
        exceeded_extents += absl::StrFormat(
            " R: boundary [% .6e, % .6e] against grid [% .6e, % .6e].",
            *min_r_it, *max_r_it, mgrid.minR, mgrid.maxR);
      }
      if (exceed_z) {
        exceeded_extents += absl::StrFormat(
            " Z: boundary [% .6e, % .6e] against grid [% .6e, % .6e].",
            *min_z_it, *max_z_it, mgrid.minZ, mgrid.maxZ);
      }
      (void)(N.last_status = absl::FailedPreconditionError(absl::StrFormat(
                 "MGridProvider::interpolate: the plasma boundary exceeded "
                 "the vacuum field grid, so the interpolated field was "
                 "clamped to the grid edge and is not physically "
                 "meaningful.%s Enlarge the mgrid domain so that it contains "
                 "the plasma boundary at every iteration.",
                 exceeded_extents)));
      return;
    }

    (void)(N.last_status = absl::OkStatus());
  } catch (const std::exception& e) {
    (void)(N.last_status = absl::InternalError(e.what()));
  }
}

}  // namespace vmecpp

#endif  // VMECPP_USE_CUDA
