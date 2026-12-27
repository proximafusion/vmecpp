// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#include "vmecpp/common/util/util.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <exception>
#include <iostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"

namespace vmecpp {

int VmecStatusCode(const VmecStatus vmec_status) {
  // from https://stackoverflow.com/a/11421471
  return static_cast<std::underlying_type<VmecStatus>::type>(vmec_status);
}  // VmecErrorCode

std::string VmecStatusAsString(const VmecStatus vmec_status) {
  switch (vmec_status) {
    case VmecStatus::NORMAL_TERMINATION:
      return "NORMAL_TERMINATION";
    case VmecStatus::MORE_ITERATIONS_NEEDED:
      return "MORE_ITERATIONS_NEEDED: the iteration callback stopped the run "
             "before convergence";
    case VmecStatus::BAD_JACOBIAN:
      return "BAD_JACOBIAN: the Jacobian of the flux-surface geometry "
             "changed sign, i.e. flux surfaces overlap. This can happen "
             "with a poor initial guess for the magnetic axis or an "
             "initial boundary shape that is too far from an equilibrium";
    case VmecStatus::JACOBIAN_75_TIMES_BAD:
      return "JACOBIAN_75_TIMES_BAD The jacobian factor of the geometry "
             "repeatedly "
             "became negative, indicating that flux surfaces become "
             "self-intersecting. This "
             "can mean that your prescribed boundary is too shaped for VMEC to "
             "resolve ";
    case VmecStatus::UNRECOVERABLE_ERROR:
      return "UNRECOVERABLE_ERROR: a physical inconsistency was detected "
             "in the MHD model (e.g. a degenerate flux-surface geometry or "
             "a free-boundary current mismatch) that the solver could not "
             "recover from";
    case VmecStatus::SUCCESSFUL_TERMINATION:
      return "SUCCESSFUL_TERMINATION";
  }

  // never reached
  return "UNKNOWN??" + std::to_string(static_cast<int>(vmec_status));
}

// -1 if x<0, 0 if x==0, +1 if x>0
int signum(int x) {
  // https://stackoverflow.com/a/1903975
  return (x > 0) - (x < 0);
}

void TridiagonalSolveSerial(std::span<double> m_a, std::span<double> m_d,
                            std::span<double> m_b, double* m_c_data,
                            int c_stride, int jMin, int jMax, int nRHS) {
  // Helper lambda to access c[k][j] in the flat layout
  auto c = [m_c_data, c_stride](int k, int j) -> double& {
    return m_c_data[k * c_stride + j];
  };

  // If jMin > 0, need to fill in the upper left corner of the matrix
  // with non-intrusive variables that do not change the solution of the system.
  // Thus, put the diagonal elements d to 1 (= implied identity matrix),
  // the off-diagonal matrix elements a and b to 0
  // and the right-hand-side c also to 0.
  for (int j = 0; j < jMin; ++j) {
    m_a[j] = 0.0;
    m_d[j] = 1.0;
    m_b[j] = 0.0;
    for (int k = 0; k < nRHS; ++k) {
      c(k, j) = 0.0;
    }  // k
  }  // j

  // Thomas algorithm from
  // https://en.wikipedia.org/wiki/Tridiagonal_matrix_algorithm
  // This works in-place and does not need extra arrays !

  // Division by zero may produce NaN, this is handled elsewhere.
  m_a[jMin] /= m_d[jMin];

  for (int j = jMin + 1; j < jMax - 1; ++j) {
    const double denominator = m_d[j] - m_a[j - 1] * m_b[j];
    // Division by zero may produce NaN, this is handled elsewhere.
    m_a[j] /= denominator;
  }  // j

  for (int k = 0; k < nRHS; ++k) {
    // d has not been modified here, so no need to re-check for division-by-zero
    c(k, jMin) /= m_d[jMin];

    for (int j = jMin + 1; j < jMax; ++j) {
      const double denominator = m_d[j] - m_a[j - 1] * m_b[j];
      // Division by zero may produce NaN, this is handled elsewhere.
      c(k, j) = (c(k, j) - c(k, j - 1) * m_b[j]) / denominator;
    }  // j

    for (int j = jMax - 2; j > jMin - 1; --j) {
      c(k, j) -= m_a[j] * c(k, j + 1);
    }  // j
  }  // k
}

void TridiagonalSolveOpenMP(
    std::vector<double>& m_ar, std::vector<double>& m_dr,
    std::vector<double>& m_br, std::vector<std::span<double>>& m_cr,
    std::vector<double>& m_az, std::vector<double>& m_dz,
    std::vector<double>& m_bz, std::vector<std::span<double>>& m_cz,
    const std::vector<int>& jMin, int jMax, int mnmax, int nRHS,
    std::vector<std::mutex>& m_mutices, int ncpu, int myid, int nsMinF,
    int nsMaxF, std::vector<double>& m_handover_ar,
    std::vector<std::vector<double>>& m_handover_cr,
    std::vector<double>& m_handover_az,
    std::vector<std::vector<double>>& m_handover_cz) {
#ifdef _OPENMP
#pragma omp barrier
#endif  // _OPENMP

  if (myid == 0) {
    // this is the rank that has jMin;
    // fill in dummy values into unused entries
    for (int j = 0; j < nsMaxF; ++j) {
      for (int mn = 0; mn < mnmax; ++mn) {
        if (j < jMin[mn]) {  // continue; }
          int idx_mn = (j - nsMinF) * mnmax + mn;
          m_ar[idx_mn] = 0.0;
          m_az[idx_mn] = 0.0;
          m_dr[idx_mn] = 1.0;
          m_dz[idx_mn] = 1.0;
          m_br[idx_mn] = 0.0;
          m_bz[idx_mn] = 0.0;
        }
      }  // mn
    }  // j
    for (int k = 0; k < nRHS; ++k) {
      for (int j = 0; j < nsMaxF; ++j) {
        for (int mn = 0; mn < mnmax; ++mn) {
          if (j < jMin[mn]) {  // continue; }
            int idx_mn = (j - nsMinF) * mnmax + mn;
            m_cr[k][idx_mn] = 0.0;
            m_cz[k][idx_mn] = 0.0;
          }
        }  // mn
      }  // j
    }  // k

    // check that d[jMin] != 0 and if so,
    // compute a[jMin] /= d[jMin] and c[*][jMin] /= d[jMin]
    for (int mn = 0; mn < mnmax; ++mn) {
      int idx_mn = (jMin[mn] - nsMinF) * mnmax + mn;
      // Division by zero may produce NaN, this is handled elsewhere.
      m_ar[idx_mn] /= m_dr[idx_mn];
      m_az[idx_mn] /= m_dz[idx_mn];
      for (int k = 0; k < nRHS; ++k) {
        m_cr[k][idx_mn] /= m_dr[idx_mn];
        m_cz[k][idx_mn] /= m_dz[idx_mn];
      }  // k
    }  // mn
  }  // myid == 0

  // have each thread take the lock that blocks the next thread
  if (myid + 1 < ncpu) {
    m_mutices[myid + 1].lock();
  }

#ifdef _OPENMP
#pragma omp barrier
#endif  // _OPENMP

  // blocks until previous thread is done with this step
  // thread 0 is free to go, since its mutex is unlocked
  m_mutices[myid].lock();

  for (int j = nsMinF; j < std::min(jMax, nsMaxF); ++j) {
    for (int mn = 0; mn < mnmax; ++mn) {
      // forward elimination reaches back one surface, so it can only start
      // one past jMin
      if (j < jMin[mn] + 1) {
        continue;
      }

      int idx_mn_0 = (j - nsMinF) * mnmax + mn;      //  0
      int idx_mn_m = (j - 1 - nsMinF) * mnmax + mn;  // -1

      double prev_m_ar;
      double prev_az;
      std::vector<std::span<double>> prev_cr(m_handover_cr.size());
      std::vector<std::span<double>> prev_cz(m_handover_cz.size());
      int prev_c_idx;
      if (j == nsMinF) {
        // j-1 is within rank myid-1
        prev_m_ar = m_handover_ar[mn];
        prev_az = m_handover_az[mn];  // all_a[myid-1][(myid-1)->nsMaxF-1][mn]
        for (std::size_t i = 0; i < m_handover_cr.size(); ++i) {
          prev_cr[i] = m_handover_cr[i];
          prev_cz[i] = m_handover_cz[i];
        }

        // // needs to point to (myid-1)->nsMaxF-1 in previous rank
        prev_c_idx = mn;
      } else {
        // j-1 is within current rank
        prev_m_ar = m_ar[idx_mn_m];
        prev_az = m_az[idx_mn_m];
        prev_c_idx = idx_mn_m;
        for (std::size_t i = 0; i < m_cr.size(); ++i) {
          prev_cr[i] = m_cr[i];
          prev_cz[i] = m_cz[i];
        }
      }

      double denom_r = m_dr[idx_mn_0] - prev_m_ar * m_br[idx_mn_0];
      double denom_z = m_dz[idx_mn_0] - prev_az * m_bz[idx_mn_0];

      // Division by zero may produce NaN, this is handled elsewhere.
      if (j < jMax - 1) {
        m_ar[idx_mn_0] /= denom_r;
        m_az[idx_mn_0] /= denom_z;
      }

      for (int k = 0; k < nRHS; ++k) {
        m_cr[k][idx_mn_0] =
            (m_cr[k][idx_mn_0] - prev_cr[k][prev_c_idx] * m_br[idx_mn_0]) /
            denom_r;
        m_cz[k][idx_mn_0] =
            (m_cz[k][idx_mn_0] - prev_cz[k][prev_c_idx] * m_bz[idx_mn_0]) /
            denom_z;
      }  // k

      if (j == nsMaxF - 1) {
        // need to leave handover data for rank myid+1
        m_handover_ar[mn] = m_ar[idx_mn_0];
        m_handover_az[mn] = m_az[idx_mn_0];
        for (int k = 0; k < nRHS; ++k) {
          m_handover_cr[k][mn] = m_cr[k][idx_mn_0];
          m_handover_cz[k][mn] = m_cz[k][idx_mn_0];
        }  // k
      }
    }  // mn
  }  // j

  // first unlock current mutex
  m_mutices[myid].unlock();

  if (myid + 1 < ncpu) {
    // ... now can unlock next one and next thread will immediately continue
    m_mutices[myid + 1].unlock();
  }

  // have each thread lock the mutex that blocks the _previous_ thread
  if (myid > 0) {
    m_mutices[myid - 1].lock();
  }

#ifdef _OPENMP
#pragma omp barrier
#endif  // _OPENMP

  m_mutices[myid].lock();

  for (int j = std::min(jMax - 2, nsMaxF - 1); j >= nsMinF; --j) {
    for (int mn = 0; mn < mnmax; ++mn) {
      // back substitution reaches forward instead, so it runs down to jMin
      // itself
      if (j < jMin[mn]) {
        continue;
      }

      int idx_mn_p = (j + 1 - nsMinF) * mnmax + mn;  // +1
      int idx_mn_0 = (j - nsMinF) * mnmax + mn;      //  0

      std::vector<std::span<double>> prev_cr(m_handover_cr.size());
      std::vector<std::span<double>> prev_cz(m_handover_cz.size());
      int prev_c_idx;
      if (j == nsMaxF - 1) {
        // j+1 is within rank myid+1
        for (std::size_t i = 0; i < m_handover_cr.size(); ++i) {
          prev_cr[i] = m_handover_cr[i];
          prev_cz[i] = m_handover_cz[i];
        }

        // needs to point to (myid+1)->nsMinF
        prev_c_idx = mn;
      } else {
        // j+1 is within current rank
        for (std::size_t i = 0; i < m_cr.size(); ++i) {
          prev_cr[i] = m_cr[i];
          prev_cz[i] = m_cz[i];
        }
        prev_c_idx = idx_mn_p;
      }

      for (int k = 0; k < nRHS; ++k) {
        m_cr[k][idx_mn_0] -= m_ar[idx_mn_0] * prev_cr[k][prev_c_idx];
        m_cz[k][idx_mn_0] -= m_az[idx_mn_0] * prev_cz[k][prev_c_idx];
      }  // k

      if (j == nsMinF) {
        // need to leave handover data for rank myid-1
        for (int k = 0; k < nRHS; ++k) {
          m_handover_cr[k][mn] = m_cr[k][idx_mn_0];
          m_handover_cz[k][mn] = m_cz[k][idx_mn_0];
        }  // k
      }
    }  // mn
  }  // j

  // first unlock current mutex
  m_mutices[myid].unlock();

  if (myid > 0) {
    // ... now can unlock next one and next thread will immediately continue
    m_mutices[myid - 1].unlock();
  }

#ifdef _OPENMP
#pragma omp barrier
#endif  // _OPENMP
}  // TriDiagonalSolveOpenMP

int vmec_adjust_num_threads(const int max_threads,
                            const int num_surfaces_to_distribute) {
  // Objective: Distribute num_surfaces_to_distribute among max_threads threads.
  // A minimum of 2 flux surfaces per thread is allowed
  // to have at least a single shared half-grid point in between them.
  // --> maximum number of usable threads for plasma == floor(ns / 2), as done
  // by integer divide
  int num_threads = std::min(max_threads, num_surfaces_to_distribute / 2);

#ifdef _OPENMP
  // The parallel regions request their team size with a num_threads clause;
  // without dynamic adjustment the runtime grants exactly that many threads.
  omp_set_dynamic(0);
#endif

  return num_threads;
}

int GrantedThreads(const int requested_threads) {
  int granted_threads = 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(requested_threads)
  {
#pragma omp single
    granted_threads = omp_get_num_threads();
  }
#else
  (void)requested_threads;
#endif  // _OPENMP
  return granted_threads;
}

void InitializeUserLogging() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverityAtLeast::kInfo);
  absl::EnableLogPrefix(false);
}

namespace {

template <typename Fn>
void RunBlockWorkers(int num_workers, int num_items, Fn&& fn) {
  if (num_items <= 0) {
    return;
  }
  if (num_workers <= 1 || num_items == 1) {
    for (int item = 0; item < num_items; ++item) {
      fn(0, item);
    }
    return;
  }
  const int threads_to_run = std::min(num_workers, num_items);
  std::atomic<int> next_item{0};
  std::mutex error_mutex;
  std::exception_ptr first_error = nullptr;
  auto worker_loop = [&](int worker_id) {
    while (true) {
      const int item = next_item.fetch_add(1, std::memory_order_relaxed);
      if (item >= num_items) {
        break;
      }
      try {
        fn(worker_id, item);
      } catch (...) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!first_error) {
          first_error = std::current_exception();
        }
        next_item.store(num_items, std::memory_order_relaxed);
        break;
      }
    }
  };
  std::vector<std::thread> pool;
  pool.reserve(threads_to_run - 1);
  for (int w = 1; w < threads_to_run; ++w) {
    pool.emplace_back(worker_loop, w);
  }
  worker_loop(0);
  for (std::thread& t : pool) {
    t.join();
  }
  if (first_error) {
    std::rethrow_exception(first_error);
  }
}

}  // namespace

TwistedBlockFactors::TwistedBlockFactors(
    int ns, std::vector<Eigen::VectorXi> members,
    std::vector<Eigen::PartialPivLU<Eigen::MatrixXd>> lu,
    std::vector<Eigen::MatrixXd> lower, std::vector<Eigen::MatrixXd> upper,
    std::vector<Eigen::MatrixXd> u_hat, std::vector<Eigen::MatrixXd> l_hat)
    : ns_(ns),
      mid_(ns / 2),
      members_(std::move(members)),
      lu_(std::move(lu)),
      lower_(std::move(lower)),
      upper_(std::move(upper)),
      u_hat_(std::move(u_hat)),
      l_hat_(std::move(l_hat)) {
  offsets_.resize(ns_ + 1, 0);
  for (int j = 0; j < ns_; ++j) {
    offsets_[j + 1] = offsets_[j] + static_cast<int>(members_[j].size());
  }
}

TwistedBlockFactors TwistedBlockFactors::Factor(
    const double* flat, int ns, int width, std::vector<Eigen::VectorXi> members,
    int num_workers) {
  const std::size_t band_stride = static_cast<std::size_t>(ns) * width * width;
  std::vector<Eigen::MatrixXd> lower(ns);
  std::vector<Eigen::MatrixXd> diag(ns);
  std::vector<Eigen::MatrixXd> upper(ns);

  auto extract = [&](int band, int j, int rows, int cols) {
    Eigen::MatrixXd mat(rows, cols);
    const double* base =
        flat + band * band_stride + static_cast<std::size_t>(j) * width * width;
    for (int r = 0; r < rows; ++r) {
      const double* row_ptr = base + static_cast<std::size_t>(r) * width;
      for (int c = 0; c < cols; ++c) {
        mat(r, c) = row_ptr[c];
      }
    }
    return mat;
  };

  const int workers = std::max(1, num_workers);
  RunBlockWorkers(workers, ns, [&](int /*w*/, int j) {
    const int mj = static_cast<int>(members[j].size());
    diag[j] = extract(1, j, mj, mj);
    if (j > 0) {
      lower[j] = extract(0, j, mj, static_cast<int>(members[j - 1].size()));
    }
    if (j + 1 < ns) {
      upper[j] = extract(2, j, mj, static_cast<int>(members[j + 1].size()));
    }
  });

  std::vector<Eigen::PartialPivLU<Eigen::MatrixXd>> lu(ns);
  std::vector<Eigen::MatrixXd> u_hat(ns);
  std::vector<Eigen::MatrixXd> l_hat(ns);
  const int mid = ns / 2;
  constexpr int kPanel = 16;

  if (workers <= 1 || ns <= 2) {
    for (int j = 0; j < mid; ++j) {
      const int mj = static_cast<int>(members[j].size());
      const int m_next = static_cast<int>(members[j + 1].size());
      if (mj == 0) continue;
      lu[j].compute(diag[j]);
      if (m_next > 0) {
        u_hat[j].resize(mj, m_next);
        const int panels = (m_next + kPanel - 1) / kPanel;
        for (int p = 0; p < panels; ++p) {
          const int c0 = p * kPanel;
          const int kc = std::min(kPanel, m_next - c0);
          u_hat[j].middleCols(c0, kc) =
              lu[j].solve(upper[j].middleCols(c0, kc));
          if (j + 1 < mid) {
            diag[j + 1].middleCols(c0, kc).noalias() -=
                lower[j + 1] * u_hat[j].middleCols(c0, kc);
          }
        }
      }
    }
    for (int j = ns - 1; j > mid; --j) {
      const int mj = static_cast<int>(members[j].size());
      const int m_prev = static_cast<int>(members[j - 1].size());
      if (mj == 0) continue;
      lu[j].compute(diag[j]);
      if (m_prev > 0) {
        l_hat[j].resize(mj, m_prev);
        const int panels = (m_prev + kPanel - 1) / kPanel;
        for (int p = 0; p < panels; ++p) {
          const int c0 = p * kPanel;
          const int kc = std::min(kPanel, m_prev - c0);
          l_hat[j].middleCols(c0, kc) =
              lu[j].solve(lower[j].middleCols(c0, kc));
          if (j - 1 > mid) {
            diag[j - 1].middleCols(c0, kc).noalias() -=
                upper[j - 1] * l_hat[j].middleCols(c0, kc);
          }
        }
      }
    }
    const int m_mid = ns > 0 ? static_cast<int>(members[mid].size()) : 0;
    if (m_mid > 0) {
      const int panels = (m_mid + kPanel - 1) / kPanel;
      for (int p = 0; p < panels; ++p) {
        const int c0 = p * kPanel;
        const int kc = std::min(kPanel, m_mid - c0);
        if (mid > 0 && members[mid - 1].size() > 0) {
          diag[mid].middleCols(c0, kc).noalias() -=
              lower[mid] * u_hat[mid - 1].middleCols(c0, kc);
        }
        if (mid + 1 < ns && members[mid + 1].size() > 0) {
          diag[mid].middleCols(c0, kc).noalias() -=
              upper[mid] * l_hat[mid + 1].middleCols(c0, kc);
        }
      }
      lu[mid].compute(diag[mid]);
    }
  } else {
    const int top_threads = std::max(1, workers / 2);
    const int bot_threads = std::max(1, workers - top_threads);
    const int total_threads = top_threads + bot_threads;
    std::barrier<> top_sync(top_threads);
    std::barrier<> bot_sync(bot_threads);
    std::barrier<> all_sync(total_threads);

    auto worker_fn = [&](int tid) {
      if (tid < top_threads) {
        const int local_id = tid;
        for (int j = 0; j < mid; ++j) {
          const int mj = static_cast<int>(members[j].size());
          const int m_next = static_cast<int>(members[j + 1].size());
          if (local_id == 0 && mj > 0) {
            lu[j].compute(diag[j]);
            if (m_next > 0) {
              u_hat[j].resize(mj, m_next);
            }
          }
          top_sync.arrive_and_wait();
          if (mj > 0 && m_next > 0) {
            const int panels = (m_next + kPanel - 1) / kPanel;
            for (int p = local_id; p < panels; p += top_threads) {
              const int c0 = p * kPanel;
              const int kc = std::min(kPanel, m_next - c0);
              u_hat[j].middleCols(c0, kc) =
                  lu[j].solve(upper[j].middleCols(c0, kc));
              if (j + 1 < mid) {
                diag[j + 1].middleCols(c0, kc).noalias() -=
                    lower[j + 1] * u_hat[j].middleCols(c0, kc);
              }
            }
          }
          top_sync.arrive_and_wait();
        }
      } else {
        const int local_id = tid - top_threads;
        for (int j = ns - 1; j > mid; --j) {
          const int mj = static_cast<int>(members[j].size());
          const int m_prev = static_cast<int>(members[j - 1].size());
          if (local_id == 0 && mj > 0) {
            lu[j].compute(diag[j]);
            if (m_prev > 0) {
              l_hat[j].resize(mj, m_prev);
            }
          }
          bot_sync.arrive_and_wait();
          if (mj > 0 && m_prev > 0) {
            const int panels = (m_prev + kPanel - 1) / kPanel;
            for (int p = local_id; p < panels; p += bot_threads) {
              const int c0 = p * kPanel;
              const int kc = std::min(kPanel, m_prev - c0);
              l_hat[j].middleCols(c0, kc) =
                  lu[j].solve(lower[j].middleCols(c0, kc));
              if (j - 1 > mid) {
                diag[j - 1].middleCols(c0, kc).noalias() -=
                    upper[j - 1] * l_hat[j].middleCols(c0, kc);
              }
            }
          }
          bot_sync.arrive_and_wait();
        }
      }

      all_sync.arrive_and_wait();
      const int m_mid = static_cast<int>(members[mid].size());
      if (m_mid > 0) {
        const int panels = (m_mid + kPanel - 1) / kPanel;
        for (int p = tid; p < panels; p += total_threads) {
          const int c0 = p * kPanel;
          const int kc = std::min(kPanel, m_mid - c0);
          if (mid > 0 && members[mid - 1].size() > 0) {
            diag[mid].middleCols(c0, kc).noalias() -=
                lower[mid] * u_hat[mid - 1].middleCols(c0, kc);
          }
          if (mid + 1 < ns && members[mid + 1].size() > 0) {
            diag[mid].middleCols(c0, kc).noalias() -=
                upper[mid] * l_hat[mid + 1].middleCols(c0, kc);
          }
        }
      }
      all_sync.arrive_and_wait();
      if (tid == 0 && m_mid > 0) {
        lu[mid].compute(diag[mid]);
      }
    };

    std::vector<std::thread> pool;
    pool.reserve(total_threads - 1);
    for (int t = 1; t < total_threads; ++t) {
      pool.emplace_back(worker_fn, t);
    }
    worker_fn(0);
    for (std::thread& th : pool) {
      th.join();
    }
  }

  return TwistedBlockFactors(ns, std::move(members), std::move(lu),
                             std::move(lower), std::move(upper),
                             std::move(u_hat), std::move(l_hat));
}

Eigen::VectorXd TwistedBlockFactors::SolveVector(
    const Eigen::Ref<const Eigen::VectorXd>& rhs) const {
  Eigen::VectorXd result = Eigen::VectorXd::Zero(rhs.size());
  if (ns_ == 0) {
    return result;
  }
  Eigen::VectorXd y_flat(offsets_[ns_]);
  auto y_seg = [&](int j) {
    return y_flat.segment(offsets_[j], offsets_[j + 1] - offsets_[j]);
  };
  for (int j = 0; j < mid_; ++j) {
    const Eigen::VectorXi& idx = members_[j];
    const Eigen::Index m = idx.size();
    if (m == 0) continue;
    auto yj = y_seg(j);
    for (Eigen::Index r = 0; r < m; ++r) {
      yj[r] = rhs[idx[r]];
    }
    if (j > 0 && members_[j - 1].size() > 0) {
      yj.noalias() -= lower_[j] * y_seg(j - 1);
    }
    yj = lu_[j].solve(yj).eval();
  }
  for (int j = ns_ - 1; j > mid_; --j) {
    const Eigen::VectorXi& idx = members_[j];
    const Eigen::Index m = idx.size();
    if (m == 0) continue;
    auto yj = y_seg(j);
    for (Eigen::Index r = 0; r < m; ++r) {
      yj[r] = rhs[idx[r]];
    }
    if (j + 1 < ns_ && members_[j + 1].size() > 0) {
      yj.noalias() -= upper_[j] * y_seg(j + 1);
    }
    yj = lu_[j].solve(yj).eval();
  }
  {
    const Eigen::VectorXi& idx = members_[mid_];
    const Eigen::Index m = idx.size();
    if (m > 0) {
      auto ym = y_seg(mid_);
      for (Eigen::Index r = 0; r < m; ++r) {
        ym[r] = rhs[idx[r]];
      }
      if (mid_ > 0 && members_[mid_ - 1].size() > 0) {
        ym.noalias() -= lower_[mid_] * y_seg(mid_ - 1);
      }
      if (mid_ + 1 < ns_ && members_[mid_ + 1].size() > 0) {
        ym.noalias() -= upper_[mid_] * y_seg(mid_ + 1);
      }
      ym = lu_[mid_].solve(ym).eval();
    }
  }
  for (int j = mid_ - 1; j >= 0; --j) {
    if (members_[j].size() > 0 && members_[j + 1].size() > 0) {
      y_seg(j).noalias() -= u_hat_[j] * y_seg(j + 1);
    }
  }
  for (int j = mid_ + 1; j < ns_; ++j) {
    if (members_[j].size() > 0 && members_[j - 1].size() > 0) {
      y_seg(j).noalias() -= l_hat_[j] * y_seg(j - 1);
    }
  }
  for (int j = 0; j < ns_; ++j) {
    const Eigen::VectorXi& idx = members_[j];
    const auto yj = y_seg(j);
    for (Eigen::Index r = 0; r < idx.size(); ++r) {
      result[idx[r]] = yj[r];
    }
  }
  return result;
}

Eigen::MatrixXd TwistedBlockFactors::SolveMatrix(
    const Eigen::Ref<const Eigen::MatrixXd>& rhs, int num_workers) const {
  const int cols = static_cast<int>(rhs.cols());
  Eigen::MatrixXd result = Eigen::MatrixXd::Zero(rhs.rows(), cols);
  if (ns_ == 0 || cols == 0) {
    return result;
  }
  constexpr int kSolvePanel = 16;
  const int num_panels = (cols + kSolvePanel - 1) / kSolvePanel;
  RunBlockWorkers(
      std::max(1, num_workers), num_panels, [&](int /*worker_id*/, int panel) {
        const int c0 = panel * kSolvePanel;
        const int kc = std::min(kSolvePanel, cols - c0);
        Eigen::MatrixXd y_flat(offsets_[ns_], kc);
        auto y_blk = [&](int j) {
          return y_flat.middleRows(offsets_[j], offsets_[j + 1] - offsets_[j]);
        };
        for (int j = 0; j < mid_; ++j) {
          const Eigen::VectorXi& idx = members_[j];
          const Eigen::Index m = idx.size();
          if (m == 0) continue;
          auto yj = y_blk(j);
          for (Eigen::Index r = 0; r < m; ++r) {
            yj.row(r) = rhs.row(idx[r]).segment(c0, kc);
          }
          if (j > 0 && members_[j - 1].size() > 0) {
            yj.noalias() -= lower_[j] * y_blk(j - 1);
          }
          yj = lu_[j].solve(yj).eval();
        }
        for (int j = ns_ - 1; j > mid_; --j) {
          const Eigen::VectorXi& idx = members_[j];
          const Eigen::Index m = idx.size();
          if (m == 0) continue;
          auto yj = y_blk(j);
          for (Eigen::Index r = 0; r < m; ++r) {
            yj.row(r) = rhs.row(idx[r]).segment(c0, kc);
          }
          if (j + 1 < ns_ && members_[j + 1].size() > 0) {
            yj.noalias() -= upper_[j] * y_blk(j + 1);
          }
          yj = lu_[j].solve(yj).eval();
        }
        {
          const Eigen::VectorXi& idx = members_[mid_];
          const Eigen::Index m = idx.size();
          if (m > 0) {
            auto ym = y_blk(mid_);
            for (Eigen::Index r = 0; r < m; ++r) {
              ym.row(r) = rhs.row(idx[r]).segment(c0, kc);
            }
            if (mid_ > 0 && members_[mid_ - 1].size() > 0) {
              ym.noalias() -= lower_[mid_] * y_blk(mid_ - 1);
            }
            if (mid_ + 1 < ns_ && members_[mid_ + 1].size() > 0) {
              ym.noalias() -= upper_[mid_] * y_blk(mid_ + 1);
            }
            ym = lu_[mid_].solve(ym).eval();
          }
        }
        for (int j = mid_ - 1; j >= 0; --j) {
          if (members_[j].size() > 0 && members_[j + 1].size() > 0) {
            y_blk(j).noalias() -= u_hat_[j] * y_blk(j + 1);
          }
        }
        for (int j = mid_ + 1; j < ns_; ++j) {
          if (members_[j].size() > 0 && members_[j - 1].size() > 0) {
            y_blk(j).noalias() -= l_hat_[j] * y_blk(j - 1);
          }
        }
        for (int j = 0; j < ns_; ++j) {
          const Eigen::VectorXi& idx = members_[j];
          const auto yj = y_blk(j);
          for (Eigen::Index r = 0; r < idx.size(); ++r) {
            result.row(idx[r]).segment(c0, kc) = yj.row(r);
          }
        }
      });
  return result;
}

}  // namespace vmecpp
