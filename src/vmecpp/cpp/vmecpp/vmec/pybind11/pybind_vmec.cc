// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#include <pybind11/eigen.h>     // to wrap Eigen matrices
#include <pybind11/iostream.h>  // py::add_ostream_redirect
#include <pybind11/native_enum.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // to wrap std::vector
#include <pybind11/stl/filesystem.h>

#include <Eigen/Dense>
#include <atomic>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>  // std::is_same_v
#include <utility>      // std::move
#include <vector>

#include "vmecpp/common/magnetic_configuration_lib/magnetic_configuration_lib.h"
#include "vmecpp/common/makegrid_lib/makegrid_lib.h"
#include "vmecpp/common/util/util.h"
#include "vmecpp/common/vmec_indata/vmec_indata.h"
#include "vmecpp/vmec/geometry/geometry.h"
#include "vmecpp/vmec/geometry/vmec_geometry.h"
#include "vmecpp/vmec/output_quantities/output_quantities.h"
#include "vmecpp/vmec/vmec/vmec.h"

namespace py = pybind11;
using Eigen::VectorXd;
using Eigen::VectorXi;
using pybind11::literals::operator""_a;
using vmecpp::VmecINDATA;

namespace {

// Add a property that gets/sets an Eigen data members to a Pybind11 wrapper.
// Simply using e.g. def_readwrite("mat", &WOutFileContents::mat) does
// not work because, under the hood, def_readwrite casts the data member to
// const before returning it from the getter (so the "write" part of
// "readwrite" refers to the data member itself, but not its contents). The
// getter function added here instead allows modification of the matrix or
// vector elements themselves.
//
// Use as: def_eigen_property(pywrapperclass, "rmnc", &WOutFileContents::rmnc);
template <typename PywrapperClass, typename EigenMatrix, typename Class>
void DefEigenProperty(PywrapperClass &pywrapper, const std::string &name,
                      EigenMatrix Class::*member_ptr) {
  static_assert(std::is_same_v<EigenMatrix, vmecpp::RowMatrixXd> ||
                std::is_same_v<EigenMatrix, Eigen::VectorXd> ||
                std::is_same_v<EigenMatrix, Eigen::VectorXi>);
  // similar to what pybind11's def_readwrite does, but returning a non-const
  // value from the getter
  auto getter = [member_ptr](Class &obj) -> EigenMatrix & {
    return obj.*member_ptr;
  };
  auto setter = [member_ptr](Class &obj, const EigenMatrix &val) {
    obj.*member_ptr = val;
  };
  pywrapper.def_property(name.c_str(), getter, setter);
}

// Raised for a mismatch between the hot restart state and the indata; a
// subclass of ValueError, which these errors used to be.
py::handle hot_restart_mismatch_error;

template <typename T>
T &GetValueOrThrow(absl::StatusOr<T> &s) {
  if (!s.ok()) {
    // Could handle more exceptions, but only some are translated to meaningful
    // python exception types.
    // https://pybind11.readthedocs.io/en/stable/advanced/exceptions.html
    if (s.status().GetPayload(vmecpp::kHotRestartMismatchPayload)) {
      PyErr_SetString(hot_restart_mismatch_error.ptr(),
                      std::string(s.status().message()).c_str());
      throw py::error_already_set();
    }
    if (absl::IsInvalidArgument(s.status())) {
      throw pybind11::value_error(std::string(s.status().message()));
    } else {
      throw std::runtime_error(std::string(s.status().message()));
    }
  }
  return s.value();
}

// Adapts a Python iteration callback to vmecpp::IterationCallback: the hook
// acquires the GIL, hands the callback a copy of the state that Python owns,
// takes curr_h back from that copy, treats a None return as "keep going", and
// stops the run on an exception, which Rethrow raises once the run has
// returned. A return value that does not convert to a bool stops the run with
// a TypeError.
struct PythonIterationCallback {
  py::object callable;
  std::optional<py::error_already_set> error;

  vmecpp::IterationCallback Hook() {
    if (callable.is_none()) {
      return nullptr;
    }
    return [this](vmecpp::SolverState &m_state) -> bool {
      py::gil_scoped_acquire acquire;
      try {
        py::object state = py::cast(m_state, py::return_value_policy::copy);
        py::object keep_going = callable(state);
        m_state.curr_h = state.cast<const vmecpp::SolverState &>().curr_h;
        if (keep_going.is_none()) {
          return true;
        }
        try {
          return py::cast<bool>(keep_going);
        } catch (const py::cast_error &) {
          PyErr_Format(PyExc_TypeError,
                       "iteration_callback must return None or a bool, but "
                       "returned an object of type %s",
                       Py_TYPE(keep_going.ptr())->tp_name);
          throw py::error_already_set();
        }
      } catch (py::error_already_set &e) {
        error.emplace(std::move(e));
        return false;
      }
    };
  }

  void Rethrow() {
    if (error.has_value()) {
      throw *error;
    }
  }
};

// Adapts a Python callable f(r, phi, z) -> (b_r, b_phi, b_z) to
// vmecpp::MagneticFieldFunction: each call acquires the GIL; an exception, or
// a result that is not three arrays of the length of r, fails the vacuum
// solve, and Rethrow raises it once the run has returned.
struct PythonMagneticField {
  py::object callable;
  std::optional<py::error_already_set> error;

  vmecpp::MagneticFieldFunction Function() {
    return [this](const Eigen::VectorXd &r, const Eigen::VectorXd &phi,
                  const Eigen::VectorXd &z, Eigen::VectorXd &m_b_r,
                  Eigen::VectorXd &m_b_phi,
                  Eigen::VectorXd &m_b_z) -> absl::Status {
      py::gil_scoped_acquire acquire;
      if (error.has_value()) {
        return absl::CancelledError("magnetic_field raised an exception");
      }
      try {
        py::object b = callable(r, phi, z);
        std::tuple<Eigen::VectorXd, Eigen::VectorXd, Eigen::VectorXd> b_rpz;
        try {
          b_rpz = b.cast<decltype(b_rpz)>();
        } catch (const py::cast_error &) {
          PyErr_SetString(PyExc_TypeError,
                          "magnetic_field must return three 1D float arrays "
                          "(b_r, b_phi, b_z)");
          throw py::error_already_set();
        }
        auto &[b_r, b_phi, b_z] = b_rpz;
        if (b_r.size() != r.size() || b_phi.size() != r.size() ||
            b_z.size() != r.size()) {
          PyErr_Format(PyExc_ValueError,
                       "magnetic_field must return arrays of length %zd, the "
                       "number of points, but returned lengths %zd, %zd, %zd",
                       r.size(), b_r.size(), b_phi.size(), b_z.size());
          throw py::error_already_set();
        }
        m_b_r = b_r;
        m_b_phi = b_phi;
        m_b_z = b_z;
        return absl::OkStatus();
      } catch (py::error_already_set &e) {
        error.emplace(std::move(e));
        return absl::CancelledError("magnetic_field raised an exception");
      }
    };
  }

  void Rethrow() {
    if (error.has_value()) {
      throw *error;
    }
  }
};

vmecpp::HotRestartState MakeHotRestartState(vmecpp::WOutFileContents wout,
                                            const vmecpp::VmecINDATA &indata) {
  return vmecpp::HotRestartState(std::move(wout), indata);
}

// The active R/Z/lambda Fourier-component spans of a FourierGeometry, in a
// fixed canonical order set by (lthreed, lasym). Used to (un)flatten the VMEC++
// decision vector for Python. FourierForces shares the same underlying
// FourierCoeffs storage layout, so the same ordering applies.
std::vector<std::span<double>> ActiveSpans(vmecpp::FourierGeometry &x,
                                           const vmecpp::Sizes &s) {
  std::vector<std::span<double>> out = {x.rmncc};
  if (s.lthreed) out.push_back(x.rmnss);
  if (s.lasym) out.push_back(x.rmnsc);
  if (s.lasym && s.lthreed) out.push_back(x.rmncs);
  out.push_back(x.zmnsc);
  if (s.lthreed) out.push_back(x.zmncs);
  if (s.lasym) out.push_back(x.zmncc);
  if (s.lasym && s.lthreed) out.push_back(x.zmnss);
  out.push_back(x.lmnsc);
  if (s.lthreed) out.push_back(x.lmncs);
  if (s.lasym) out.push_back(x.lmncc);
  if (s.lasym && s.lthreed) out.push_back(x.lmnss);
  return out;
}

std::vector<std::span<double>> ActiveSpans(vmecpp::FourierForces &x,
                                           const vmecpp::Sizes &s) {
  std::vector<std::span<double>> out = {x.frcc};
  if (s.lthreed) out.push_back(x.frss);
  if (s.lasym) out.push_back(x.frsc);
  if (s.lasym && s.lthreed) out.push_back(x.frcs);
  out.push_back(x.fzsc);
  if (s.lthreed) out.push_back(x.fzcs);
  if (s.lasym) out.push_back(x.fzcc);
  if (s.lasym && s.lthreed) out.push_back(x.fzss);
  out.push_back(x.flsc);
  if (s.lthreed) out.push_back(x.flcs);
  if (s.lasym) out.push_back(x.flcc);
  if (s.lasym && s.lthreed) out.push_back(x.flss);
  return out;
}

template <typename FourierObject>
Eigen::VectorXd FlattenActive(FourierObject &x, const vmecpp::Sizes &s) {
  const std::vector<std::span<double>> spans = ActiveSpans(x, s);
  Eigen::Index total = 0;
  for (const auto &sp : spans) total += static_cast<Eigen::Index>(sp.size());
  Eigen::VectorXd out(total);
  Eigen::Index offset = 0;
  for (const auto &sp : spans) {
    const Eigen::Index n = static_cast<Eigen::Index>(sp.size());
    out.segment(offset, n) = Eigen::Map<const Eigen::VectorXd>(sp.data(), n);
    offset += n;
  }
  return out;
}

template <typename FourierObject>
void UnflattenActive(FourierObject &m_x, const vmecpp::Sizes &s,
                     const Eigen::VectorXd &flat) {
  const std::vector<std::span<double>> spans = ActiveSpans(m_x, s);
  Eigen::Index total = 0;
  for (const auto &sp : spans) total += static_cast<Eigen::Index>(sp.size());
  if (flat.size() != total) {
    throw std::runtime_error(
        "VmecModel.set_state: state vector has wrong length (got " +
        std::to_string(flat.size()) + ", expected " + std::to_string(total) +
        ")");
  }
  Eigen::Index offset = 0;
  for (auto &sp : spans) {
    const Eigen::Index n = static_cast<Eigen::Index>(sp.size());
    Eigen::Map<Eigen::VectorXd>(sp.data(), n) = flat.segment(offset, n);
    offset += n;
  }
}

// Single-resolution, single-threaded VMEC++ iteration model.
//
// Exposes the VMEC++ forward model (flux-surface geometry -> MHD forces) and
// the low-level time-step / restart primitives, so the equilibrium iteration
// ("time stepping" toward force balance) can be driven from Python. The
// expensive forward model and the per-step Fourier-coefficient arithmetic stay
// in C++; the iteration *logic* (damping, time-step control, restart decisions,
// convergence test) is owned by the Python caller. See vmecpp._iteration.
class VmecModel {
 public:
  explicit VmecModel(
      std::unique_ptr<vmecpp::Vmec> vmec,
      std::shared_ptr<PythonMagneticField> python_magnetic_field = nullptr)
      : vmec_(std::move(vmec)),
        python_magnetic_field_(std::move(python_magnetic_field)) {}

  // Build a single-threaded Vmec, initialized at a single radial resolution
  // (the inner solve VMEC++ performs at one multi-grid step). The Python loop
  // owns the multi-grid sequencing.
  static std::unique_ptr<VmecModel> InitializeModel(
      std::unique_ptr<vmecpp::Vmec> vmec, int ns,
      const std::optional<vmecpp::HotRestartState> &initial_state,
      std::shared_ptr<PythonMagneticField> python_magnetic_field = nullptr) {
    auto model = std::make_unique<VmecModel>(std::move(vmec),
                                             std::move(python_magnetic_field));
    vmecpp::Vmec &v = *model->vmec_;

    if (v.indata_.lfreeb && v.mgrid_.IsLoaded() &&
        v.mgrid_.numPhi != v.s_.nZeta) {
      throw std::invalid_argument(
          "MGridProvider numPhi does not match Vmec nZeta");
    }

    // Mirror the per-multi-grid-step setup that Vmec::run performs before
    // SolveEquilibrium (vmec.cc), for a single ns value.
    v.fc_.ns_old = 0;
    v.fc_.delt0r = v.indata_.delt;
    v.fc_.ns_min = 3;
    v.fc_.nsval = ns;

    // ftol/niter for this resolution: use the ns_array entry matching ns, else
    // the last entry of the arrays.
    const Eigen::VectorXi &ns_array = v.indata_.ns_array;
    int idx = static_cast<int>(ns_array.size()) - 1;
    for (int i = 0; i < ns_array.size(); ++i) {
      if (ns_array[i] == ns) {
        idx = i;
        break;
      }
    }
    if (idx >= 0 && idx < v.indata_.ftol_array.size()) {
      v.fc_.ftolv = v.indata_.ftol_array[idx];
    }
    if (idx >= 0 && idx < v.indata_.niter_array.size()) {
      v.fc_.niterv = v.indata_.niter_array[idx];
    }

    double delt0 = v.indata_.delt;
    auto init_status =
        v.InitializeRadial(vmecpp::VmecCheckpoint::NONE, INT_MAX, ns,
                           /*ns_old=*/0, delt0, initial_state);
    if (!init_status.ok()) {
      throw std::runtime_error(std::string(init_status.status().message()));
    }
    return model;
  }

  static std::unique_ptr<VmecModel> Create(
      const VmecINDATA &indata, int ns,
      const std::optional<vmecpp::HotRestartState> &initial_state) {
    auto vmec_or = vmecpp::Vmec::FromIndata(
        indata, /*magnetic_response_table=*/nullptr, /*max_threads=*/1,
        vmecpp::OutputMode::kSilent);
    if (!vmec_or.ok()) {
      throw std::runtime_error(std::string(vmec_or.status().message()));
    }
    return InitializeModel(std::move(vmec_or.value()), ns, initial_state);
  }

  static std::unique_ptr<VmecModel> CreateWithResponseTable(
      const VmecINDATA &indata, int ns,
      const makegrid::MagneticFieldResponseTable &magnetic_response_table,
      const std::optional<vmecpp::HotRestartState> &initial_state) {
    auto vmec_or = vmecpp::Vmec::FromIndata(indata, &magnetic_response_table,
                                            /*max_threads=*/1,
                                            vmecpp::OutputMode::kSilent);
    if (!vmec_or.ok()) {
      throw std::runtime_error(std::string(vmec_or.status().message()));
    }
    return InitializeModel(std::move(vmec_or.value()), ns, initial_state);
  }

  static std::unique_ptr<VmecModel> CreateWithMagneticField(
      const VmecINDATA &indata, int ns, const py::function &magnetic_field,
      const std::optional<vmecpp::HotRestartState> &initial_state) {
    auto field = std::make_shared<PythonMagneticField>(
        PythonMagneticField{magnetic_field, std::nullopt});
    auto vmec_fn = [field](const Eigen::VectorXd &r, const Eigen::VectorXd &phi,
                           const Eigen::VectorXd &z, Eigen::VectorXd &m_b_r,
                           Eigen::VectorXd &m_b_phi,
                           Eigen::VectorXd &m_b_z) -> absl::Status {
      return field->Function()(r, phi, z, m_b_r, m_b_phi, m_b_z);
    };
    absl::StatusOr<std::unique_ptr<vmecpp::Vmec>> vmec_or;
    {
      py::gil_scoped_release release;
      vmec_or = vmecpp::Vmec::FromIndata(indata, std::move(vmec_fn),
                                         /*max_threads=*/1,
                                         vmecpp::OutputMode::kSilent);
    }
    if (!vmec_or.ok()) {
      throw std::runtime_error(std::string(vmec_or.status().message()));
    }
    std::unique_ptr<VmecModel> model;
    {
      py::gil_scoped_release release;
      model = InitializeModel(std::move(vmec_or.value()), ns, initial_state,
                              std::move(field));
    }
    return model;
  }

  void ClearMagneticFieldError() const {
    if (python_magnetic_field_) {
      python_magnetic_field_->error.reset();
    }
  }

  void RethrowMagneticFieldError() const {
    if (python_magnetic_field_) {
      python_magnetic_field_->Rethrow();
    }
  }

  // Place a free-boundary model in the converged vacuum regime (vacuum
  // pressure settled, spectral condensation references rCon0/zCon0 zeroed) so
  // Evaluate() and exact force-Jacobian products act on the discrete
  // free-boundary force equations VMEC++ converges to.
  void ActivateFreeBoundary() {
    if (!vmec_->indata_.lfreeb) {
      throw std::runtime_error(
          "VmecModel.activate_free_boundary requires lfreeb=True");
    }
    vmec_->set_vacuum_pressure_state(vmecpp::VacuumPressureState::kSettled);
    vmec_->m_[0]->rCon0.setZero();
    vmec_->m_[0]->zCon0.setZero();
    exact_primal_valid_ = false;
  }

  // Update the coil-current superposition in place on a response-table
  // free-boundary model without rebuilding the Vmec or NESTOR state.
  void SetMagneticFieldResponse(
      const makegrid::MagneticFieldResponseTable &magnetic_response_table,
      const Eigen::VectorXd &extcur) {
    if (!vmec_->indata_.lfreeb) {
      throw std::runtime_error(
          "VmecModel.set_magnetic_field_response requires lfreeb=True");
    }
    const absl::Status status =
        vmec_->mgrid_.LoadFields(magnetic_response_table, extcur);
    if (!status.ok()) {
      throw std::runtime_error(std::string(status.message()));
    }
    vmec_->indata_.extcur = extcur;
    vmec_->magnetic_field_ =
        std::bind_front(&vmecpp::MGridProvider::interpolate, &vmec_->mgrid_);
    python_magnetic_field_.reset();
  }

  // Update the external magnetic-field callable in place on a free-boundary
  // model without rebuilding the Vmec or NESTOR state.
  void SetMagneticField(const py::function &magnetic_field) {
    if (!vmec_->indata_.lfreeb) {
      throw std::runtime_error(
          "VmecModel.set_magnetic_field requires lfreeb=True");
    }
    auto field = std::make_shared<PythonMagneticField>(
        PythonMagneticField{magnetic_field, std::nullopt});
    vmec_->magnetic_field_ =
        [field](const Eigen::VectorXd &r, const Eigen::VectorXd &phi,
                const Eigen::VectorXd &z, Eigen::VectorXd &m_b_r,
                Eigen::VectorXd &m_b_phi,
                Eigen::VectorXd &m_b_z) -> absl::Status {
      return field->Function()(r, phi, z, m_b_r, m_b_phi, m_b_z);
    };
    python_magnetic_field_ = std::move(field);
  }

  // Decomposed vacuum boundary force vector from NESTOR alone at the current
  // state.
  Eigen::VectorXd EvaluateVacuumForce(bool always_fix_m1_gauge = true) {
    std::string error_message;
#ifdef _OPENMP
#pragma omp parallel num_threads(1)
#endif
    {
      const absl::Status s = vmec_->m_[0]->evaluateVacuumForce(
          *vmec_->decomposed_x_[0], *vmec_->physical_x_[0],
          *vmec_->physical_f_[0], *vmec_->decomposed_f_[0],
          always_fix_m1_gauge);
      if (!s.ok()) {
        error_message = std::string(s.message());
      }
    }
    if (!error_message.empty()) {
      throw std::runtime_error(error_message);
    }
    return FlattenActive(*vmec_->decomposed_f_[0], vmec_->s_);
  }

  // Forward model: evaluate the MHD forces for the current geometry at the
  // given iteration counters. The preconditioner-update schedule keys on
  // (iter2 - iter1) (IdealMhdModel::shouldUpdateRadialPreconditioner), so the
  // Python loop must pass its own counters here, exactly as the C++
  // Vmec::SolveEquilibriumLoop advances iter1_/iter2_. After this call the
  // residual members (fsqr/fsqz/fsql, fsqr1/fsqz1/fsql1) reflect the current
  // decision vector. This is the body of Vmec::UpdateForwardModel with
  // caller-supplied counters; for free-boundary runs the caller should react to
  // `need_restart` (a vacuum-activation restart).
  // When precondition is true (default) this runs the full forward model and
  // leaves decomposed_f holding the preconditioned search direction, exactly as
  // the native solver uses it. When false, the forward model returns at the
  // INVARIANT_RESIDUALS checkpoint (vmec.cc line ~836), so decomposed_f holds
  // the raw, unpreconditioned force: the gradient of VMEC's augmented
  // Lagrangian with respect to the (decomposed) state, including the
  // lambda-constraint components. That raw gradient is what gradient-based
  // optimizers minimizing the MHD energy functional need; mhd_energy is already
  // set earlier in update(), so it is valid at the checkpoint too.
  // always_fix_m1_gauge selects the force system: with true the m=1 gauge
  // force is zeroed (the system solve() iterates when the model's
  // always_fix_m1_gauge property is set), with false the gauge force is
  // kept until fsqz < 1e-6 as in the native iteration, so F(x) then also
  // depends on the previously evaluated residual. The exact Hessian-vector
  // products take the same flag and differentiate the same system.
  void Evaluate(int iter1, int iter2, bool precondition = true,
                bool always_fix_m1_gauge = true) {
    bool need_restart = false;
    std::string error_message;
    const vmecpp::VmecCheckpoint checkpoint =
        precondition ? vmecpp::VmecCheckpoint::NONE
                     : vmecpp::VmecCheckpoint::INVARIANT_RESIDUALS;
    const int checkpoint_after = precondition ? INT_MAX : 0;
    // Clear the restart reason before evaluating the forward model, exactly as
    // Vmec::Evolve does at its start (vmec.cc): the forward model only *sets* a
    // reason (BAD_JACOBIAN when the Jacobian flips, HUGE_INITIAL_FORCES at
    // iter2 == 1), it never clears one, so without this reset a single bad
    // iteration's reason would stick to every later evaluation and poison the
    // caller's time-step / restart control.
    vmec_->fc_.restart_reason = vmecpp::RestartReason::NO_RESTART;
    // Run inside a single-thread OpenMP parallel region so the omp single /
    // barrier directives inside IdealMhdModel::update have the team context
    // they get in Vmec::SolveEquilibrium. Orphaned directives (outside any
    // parallel region) are not well-defined and give inconsistent results for
    // some configurations (e.g. ncurr=1).
#ifdef _OPENMP
#pragma omp parallel num_threads(1)
#endif
    {
      auto s = vmec_->m_[0]->update(
          *vmec_->decomposed_x_[0], *vmec_->physical_x_[0],
          *vmec_->decomposed_f_[0], *vmec_->physical_f_[0], need_restart,
          last_preconditioner_update_, last_full_update_nestor_, vmec_->fc_,
          iter1, iter2, checkpoint, checkpoint_after,
          /*verbose=*/false, always_fix_m1_gauge);
      if (!s.ok()) {
        error_message = std::string(s.status().message());
      }
    }
    if (!error_message.empty()) {
      throw std::runtime_error(error_message);
    }
    last_need_restart_ = need_restart;
  }
  bool need_restart() const { return last_need_restart_; }

  // Total forward-model (force) evaluations since construction or the last
  // reset. Counts every Evaluate, including those inside hessian_vector_product
  // and preconditioner assembly, for a fair cross-optimizer cost comparison.
  std::int64_t force_eval_count() const {
    return vmec_->m_[0]->forceEvaluationCount();
  }
  void reset_force_eval_count() const {
    vmec_->m_[0]->resetForceEvaluationCount();
  }
  // The Garabedian-style time step (PerformTimeStep): for each Fourier
  // coefficient, v = velocity_scale*(conjugation*v + dt*force); x += dt*v.
  void PerformTimeStep(double velocity_scale, double conjugation_parameter,
                       double time_step) const {
    vmec_->PerformTimeStep(velocity_scale, conjugation_parameter, time_step,
                           /*thread_id=*/0);
  }

  // Restart primitives (decomposed RestartIteration).
  void SaveBackup() const {
    *vmec_->physical_x_backup_[0] = *vmec_->decomposed_x_[0];
  }
  // Back up the last state with a valid force evaluation.
  void SaveEvaluatedBackup() const {
    *vmec_->physical_x_backup_[0] = *vmec_->last_evaluated_x_[0];
  }
  void RestoreBackup() const {
    vmec_->decomposed_v_[0]->setZero();
    *vmec_->decomposed_x_[0] = *vmec_->physical_x_backup_[0];
  }
  void ZeroVelocity() const { vmec_->decomposed_v_[0]->setZero(); }

  // Reset to the (possibly re-guessed) initial profile; used on bad Jacobian.
  void ResetToInitialGuess() const {
    vmec_->decomposed_x_[0]->setZero();
    vmec_->decomposed_x_[0]->interpFromBoundaryAndAxis(vmec_->t_, vmec_->b_,
                                                       *vmec_->p_[0]);
  }
  void RecomputeAxis() const {
    vmec_->b_.RecomputeMagneticAxisToFixJacobianSign(vmec_->fc_.nsval,
                                                     vmec_->indata_.signgs);
  }

  // Recompute the magnetic axis to fix the Jacobian sign, then re-initialize
  // the radial state from the new axis. This is the C++ axis reguess in
  // Vmec::SolveEquilibriumLoop, but it re-runs InitializeRadial so the forward
  // model (preconditioner + scratch) starts clean; the in-place reset alone
  // leaves stale forward-model state from the failed evaluation, which the C++
  // single continuous parallel region tolerates but a step-by-step driver does
  // not.
  void Reinitialize() {
    vmec_->b_.RecomputeMagneticAxisToFixJacobianSign(vmec_->fc_.nsval,
                                                     vmec_->indata_.signgs);
    double delt0 = vmec_->indata_.delt;
    // Vmec::run resets the accumulated constants before every
    // InitializeRadial (the rmsPhiP -> lamscale accumulation in
    // evalRadialProfiles is additive); without this reset a second
    // InitializeRadial doubles rmsPhiP and rescales the entire lambda
    // sector by sqrt(2).
    vmec_->constants_.reset();
    vmec_->InitializeRadial(vmecpp::VmecCheckpoint::NONE, INT_MAX,
                            vmec_->fc_.nsval, /*ns_old=*/0, delt0,
                            std::nullopt);
    last_preconditioner_update_ = 0;
    last_full_update_nestor_ = 0;
  }

  // Advance to the next (finer) multi-grid resolution, interpolating the
  // currently-converged geometry onto the new ns grid as the initial guess.
  //
  // This is the per-multi-grid-step setup Vmec::run performs between inner
  // solves (vmec.cc lines 680-681 then InitializeRadial with ns_old != 0):
  // record the current ns as ns_old so InitializeRadial's `linterp` path runs
  // the C++ radial interpolation (InterpolateToNextMultigridStep -- linear in
  // s, odd-m extrapolated to the axis) on the converged decomposed_x_, and pick
  // up the ftol/niter for the new resolution. The Python loop owns the
  // multi-grid sequencing; call this between solve_equilibrium calls to drive
  // the coarse->fine ramp from Python. `new_ns` must be finer than the current
  // ns (multi-grid only refines).
  void RefineTo(int new_ns, std::optional<vmecpp::MultigridInterpolationScheme>
                                interpolation = std::nullopt) {
    vmecpp::Vmec &v = *vmec_;
    if (new_ns <= v.fc_.ns) {
      throw std::runtime_error("VmecModel.refine_to: new_ns (" +
                               std::to_string(new_ns) +
                               ") must be finer than the current ns (" +
                               std::to_string(v.fc_.ns) + ")");
    }

    // Mark the current (converged) resolution as the coarse grid to interpolate
    // from -- this is what run() does at the bottom of each multi-grid step.
    const int ns_old = v.fc_.ns;
    v.fc_.ns_old = ns_old;
    v.fc_.neqs_old = v.fc_.neqs;

    // ftol/niter for the new resolution: the ns_array entry matching new_ns,
    // else the last entry (mirrors Create()).
    const Eigen::VectorXi &ns_array = v.indata_.ns_array;
    int idx = static_cast<int>(ns_array.size()) - 1;
    for (int i = 0; i < ns_array.size(); ++i) {
      if (ns_array[i] == new_ns) {
        idx = i;
        break;
      }
    }
    if (idx >= 0 && idx < v.indata_.ftol_array.size()) {
      v.fc_.ftolv = v.indata_.ftol_array[idx];
    }
    if (idx >= 0 && idx < v.indata_.niter_array.size()) {
      v.fc_.niterv = v.indata_.niter_array[idx];
    }
    v.fc_.nsval = new_ns;

    // Same per-multi-grid-step constants reset Vmec::run performs before
    // InitializeRadial (rmsPhiP accumulates in evalRadialProfiles).
    v.constants_.reset();
    // InitializeRadial resets fc_.delt0r, the time step of Solve(), to
    // indata.delt, as in run().
    v.InitializeRadial(vmecpp::VmecCheckpoint::NONE, INT_MAX, new_ns, ns_old,
                       v.fc_.delt0r, std::nullopt, interpolation);
    last_preconditioner_update_ = 0;
    last_full_update_nestor_ = 0;
  }

  bool always_fix_m1_gauge() const { return vmec_->always_fix_m1_gauge_; }

  // Reference C++ inner iteration (the loop being ported), for verification.
  // Each call converges the *current* resolution ftol_array entry.
  // Exhausting the iteration budget does not raise here.
  void Solve() const {
    auto s = vmec_->SolveEquilibrium(vmecpp::VmecCheckpoint::NONE, INT_MAX);
    if (!s.ok()) {
      throw std::runtime_error(std::string(s.status().message()));
    }
  }

  // Flat decision vector (decomposed, i.e. preconditioner-scaled coefficients).
  Eigen::VectorXd GetState() const {
    return FlattenActive(*vmec_->decomposed_x_[0], vmec_->s_);
  }
  void SetState(const Eigen::VectorXd &flat) const {
    UnflattenActive(*vmec_->decomposed_x_[0], vmec_->s_, flat);
    exact_primal_valid_ = false;  // primal geometry cache is stale
  }
  // Flat force vector (decomposed/preconditioned), valid after Evaluate().
  Eigen::VectorXd GetForces() const {
    return FlattenActive(*vmec_->decomposed_f_[0], vmec_->s_);
  }

  // Return the output-independent geometry representation of the current
  // in-memory state. This gathers only the geometry-layer data; it does not
  // read or write a wout file.
  vmecpp::Geometry GetGeometry() const {
    if (vmec_->r_.empty()) {
      throw std::runtime_error(
          "VmecModel.get_geometry: model is not initialized");
    }
    const vmecpp::VmecInternalResults internal = vmecpp::GatherDataFromThreads(
        vmec_->indata_.signgs, vmec_->s_, vmec_->fc_, vmec_->constants_,
        vmec_->r_, vmec_->decomposed_x_, vmec_->m_, vmec_->p_);
    return vmecpp::MakeGeometry(vmec_->indata_, internal);
  }

  // Transpose of the linear state-to-geometry coefficient map used by
  // MakeGeometry. coefficient_bar contains twelve dense coefficient blocks in
  // the same order as GeometryCoefficients (r_cc, r_ss, r_sc, r_cs, z_sc,
  // z_cs, z_cc, z_ss, lambda_sc, lambda_cs, lambda_cc, lambda_ss), each with
  // surface-major (j, m, n) storage.
  //
  // poloidal_flux_bar is the separate cotangent of MakeGeometry's poloidal_flux
  // output (one entry per full surface); pass an empty vector where it is
  // zero. With ncurr=0 both flux profiles are prescribed input profiles and
  // have zero state derivative, so the toroidal_flux cotangent never enters
  // this map. With ncurr=1 the toroidal flux is still prescribed, but the
  // poloidal flux is chi_j = sum_{k<j} c_k iota_k with c_k the (state-
  // independent) half-grid flux step, and iota_k = chi'_k / phipH_k depends on
  // the state through the prescribed-current chi' (see
  // local_force_composition.h); that dependence is added to the state
  // cotangent here via chip_state_vjp.
  Eigen::VectorXd GeometryStateVjp(const Eigen::VectorXd &coefficient_bar,
                                   const Eigen::VectorXd &poloidal_flux_bar) {
    if (vmec_->indata_.lasym) {
      throw std::runtime_error(
          "VmecModel.geometry_state_vjp currently supports stellarator-"
          "symmetric models only");
    }
    if (poloidal_flux_bar.size() != 0 &&
        poloidal_flux_bar.size() != vmec_->fc_.ns) {
      throw std::runtime_error(
          "VmecModel.geometry_state_vjp: poloidal_flux_bar has wrong length");
    }
    const int modes_per_surface = vmec_->s_.mpol * (vmec_->s_.ntor + 1);
    const int coefficient_size = vmec_->fc_.ns * modes_per_surface;
    if (coefficient_bar.size() != 12 * coefficient_size) {
      throw std::runtime_error(
          "VmecModel.geometry_state_vjp: coefficient cotangent has wrong "
          "length");
    }

    vmecpp::FourierGeometry state_bar(&vmec_->s_, vmec_->r_[0].get(),
                                      vmec_->fc_.ns);
    state_bar.setZero();
    const double lambda_scale = vmec_->constants_.lamscale;
    const Eigen::VectorXd &phip_f = vmec_->p_[0]->phipF;

    auto coefficient_scale = [&](int j, int m, int n, bool lambda) -> double {
      double scale = (m == 0 ? 1.0 : std::numbers::sqrt2) *
                     (n == 0 ? 1.0 : std::numbers::sqrt2);
      if (lambda) {
        if (j >= phip_f.size() || phip_f[j] == 0.0) {
          throw std::runtime_error(
              "VmecModel.geometry_state_vjp: invalid lambda scale");
        }
        scale *= lambda_scale / phip_f[j];
      }
      return scale;
    };

    auto add_block = [&](std::span<double> destination, int bar_block,
                         bool lambda, int skipped_mode = -1) {
      const int block_offset = bar_block * coefficient_size;
      for (int j = 0; j < vmec_->fc_.ns; ++j) {
        for (int m = 0; m < vmec_->s_.mpol; ++m) {
          if (m == skipped_mode) continue;
          for (int n = 0; n <= vmec_->s_.ntor; ++n) {
            const int index =
                (j * vmec_->s_.mpol + m) * (vmec_->s_.ntor + 1) + n;
            destination[index] += coefficient_scale(j, m, n, lambda) *
                                  coefficient_bar[block_offset + index];
          }
        }
      }
    };

    const double sigma = -vmec_->indata_.signgs;
    auto add_m1_pair = [&](std::span<double> first, std::span<double> second,
                           int first_bar_block, int second_bar_block) {
      const int first_offset = first_bar_block * coefficient_size;
      const int second_offset = second_bar_block * coefficient_size;
      for (int j = 0; j < vmec_->fc_.ns; ++j) {
        for (int n = 0; n <= vmec_->s_.ntor; ++n) {
          const int index = (j * vmec_->s_.mpol + 1) * (vmec_->s_.ntor + 1) + n;
          const double scale = coefficient_scale(j, 1, n, false);
          first[index] +=
              scale * (coefficient_bar[first_offset + index] +
                       sigma * coefficient_bar[second_offset + index]);
          second[index] +=
              scale * (sigma * coefficient_bar[first_offset + index] -
                       coefficient_bar[second_offset + index]);
        }
      }
    };

    add_block(state_bar.rmncc, 0, false);
    if (vmec_->s_.lthreed) {
      if (vmec_->s_.mpol > 1) {
        add_block(state_bar.rmnss, 1, false, 1);
        add_block(state_bar.zmncs, 5, false, 1);
        add_m1_pair(state_bar.rmnss, state_bar.zmncs, 1,
                    5);  // r_ss, z_cs
      } else {
        add_block(state_bar.rmnss, 1, false);
      }
    }
    add_block(state_bar.zmnsc, 4, false);
    if (vmec_->s_.lthreed) {
      if (vmec_->s_.mpol == 1) add_block(state_bar.zmncs, 5, false);
    }

    add_block(state_bar.lmnsc, 8, true);
    if (vmec_->s_.lthreed) add_block(state_bar.lmncs, 9, true);
    Eigen::VectorXd result = FlattenActive(state_bar, vmec_->s_);

    if (vmec_->indata_.ncurr != 0 && poloidal_flux_bar.size() != 0 &&
        poloidal_flux_bar.cwiseAbs().maxCoeff() != 0.0) {
#ifdef VMECPP_ENABLE_ENZYME
      // For ncurr==1 chipH_k is the state-dependent prescribed-current chi'
      // differentiated in local_force_composition.h.
      result += ChipStateVjp(ChipBarFromPoloidalFluxBar(poloidal_flux_bar));
#else
      throw std::runtime_error(
          "VmecModel.geometry_state_vjp: a nonzero poloidal_flux_bar with "
          "ncurr=1 requires an Enzyme-enabled build for chi'_state_vjp");
#endif  // VMECPP_ENABLE_ENZYME
    }
    return result;
  }

  // The linear state-to-geometry map of MakeGeometry, whose transpose is
  // GeometryStateVjp: the tangents of the twelve coefficient blocks and of the
  // poloidal flux from a state tangent. The poloidal flux tangent is zero with
  // ncurr=0; with ncurr=1 it comes from chip_state_jvp.
  std::tuple<Eigen::VectorXd, Eigen::VectorXd> GeometryStateJvp(
      const Eigen::VectorXd &state_dot) {
    if (vmec_->indata_.lasym) {
      throw std::runtime_error(
          "VmecModel.geometry_state_jvp currently supports stellarator-"
          "symmetric models only");
    }
    vmecpp::FourierGeometry x(&vmec_->s_, vmec_->r_[0].get(), vmec_->fc_.ns);
    x.setZero();
    UnflattenActive(x, vmec_->s_, state_dot);
    const int ntor = vmec_->s_.ntor;
    const int mpol = vmec_->s_.mpol;
    const int coefficient_size = vmec_->fc_.ns * mpol * (ntor + 1);
    Eigen::VectorXd coefficient_dot =
        Eigen::VectorXd::Zero(12 * coefficient_size);
    const double lambda_scale = vmec_->constants_.lamscale;
    const Eigen::VectorXd &phip_f = vmec_->p_[0]->phipF;
    const double sigma = -vmec_->indata_.signgs;
    for (int j = 0; j < vmec_->fc_.ns; ++j) {
      for (int m = 0; m < mpol; ++m) {
        for (int n = 0; n <= ntor; ++n) {
          const int index = (j * mpol + m) * (ntor + 1) + n;
          const double scale = (m == 0 ? 1.0 : std::numbers::sqrt2) *
                               (n == 0 ? 1.0 : std::numbers::sqrt2);
          coefficient_dot[index] = scale * x.rmncc[index];
          coefficient_dot[4 * coefficient_size + index] =
              scale * x.zmnsc[index];
          if (phip_f[j] == 0.0) {
            throw std::runtime_error(
                "VmecModel.geometry_state_jvp: invalid lambda scale");
          }
          const double lambda = scale * lambda_scale / phip_f[j];
          coefficient_dot[8 * coefficient_size + index] =
              lambda * x.lmnsc[index];
          if (!vmec_->s_.lthreed) continue;
          double r_ss = x.rmnss[index];
          double z_cs = x.zmncs[index];
          if (m == 1) {
            // the m=1 pair of MakeGeometry, a symmetric 2x2 map
            r_ss = x.rmnss[index] + sigma * x.zmncs[index];
            z_cs = sigma * x.rmnss[index] - x.zmncs[index];
          }
          coefficient_dot[coefficient_size + index] = scale * r_ss;
          coefficient_dot[5 * coefficient_size + index] = scale * z_cs;
          coefficient_dot[9 * coefficient_size + index] =
              lambda * x.lmncs[index];
        }
      }
    }
    Eigen::VectorXd poloidal_flux_dot = Eigen::VectorXd::Zero(vmec_->fc_.ns);
    if (vmec_->indata_.ncurr != 0) {
#ifdef VMECPP_ENABLE_ENZYME
      poloidal_flux_dot = PoloidalFluxFromChip(ChipStateJvp(state_dot));
#else
      throw std::runtime_error(
          "VmecModel.geometry_state_jvp with ncurr=1 requires an "
          "Enzyme-enabled build for chip_state_jvp");
#endif  // VMECPP_ENABLE_ENZYME
    }
    return {coefficient_dot, poloidal_flux_dot};
  }

  // MakeGeometry's poloidal_flux from a half-grid chi', the transpose of
  // ChipBarFromPoloidalFluxBar.
  Eigen::VectorXd PoloidalFluxFromChip(const Eigen::VectorXd &chip) const {
    const double c = static_cast<double>(vmec_->indata_.signgs) * 2.0 *
                     std::numbers::pi * vmec_->fc_.deltaS;
    Eigen::VectorXd poloidal_flux = Eigen::VectorXd::Zero(vmec_->fc_.ns);
    for (int j = 1; j < vmec_->fc_.ns; ++j) {
      poloidal_flux[j] =
          poloidal_flux[j - 1] +
          (vmec_->p_[0]->phipH[j - 1] != 0.0 ? c * chip[j - 1] : 0.0);
    }
    return poloidal_flux;
  }

  // Cotangent of the half-grid chi' from one of MakeGeometry's poloidal_flux:
  // chi_j = sum_{k<j} signOfJacobian * 2 pi deltaS phipH_k iotaH_k, with
  // phipH_k iotaH_k = chipH_k where phipH_k != 0.
  Eigen::VectorXd ChipBarFromPoloidalFluxBar(
      const Eigen::VectorXd &poloidal_flux_bar) const {
    Eigen::VectorXd chip_bar = Eigen::VectorXd::Zero(vmec_->fc_.ns - 1);
    if (poloidal_flux_bar.size() == 0) {
      return chip_bar;
    }
    if (poloidal_flux_bar.size() != vmec_->fc_.ns) {
      throw std::runtime_error("VmecModel: poloidal_flux_bar has wrong length");
    }
    const double c = static_cast<double>(vmec_->indata_.signgs) * 2.0 *
                     std::numbers::pi * vmec_->fc_.deltaS;
    double tail = 0.0;
    for (int j = vmec_->fc_.ns - 1; j >= 1; --j) {
      tail += poloidal_flux_bar[j];
      chip_bar[j - 1] = vmec_->p_[0]->phipH[j - 1] != 0.0 ? c * tail : 0.0;
    }
    return chip_bar;
  }

  // Hessian-vector product of VMEC's augmented functional, computed inside
  // VMEC++ by a central directional derivative of the analytic force (which is
  // the gradient): H v = (F(x + eps v) - F(x - eps v)) / (2 eps), in the
  // decomposed internal basis. This is the matrix-free Hessian information an
  // internal or external Newton-Krylov solver needs; F itself is exact, so only
  // the directional step is finite-differenced. The current state is restored.
  Eigen::VectorXd HessianVectorProduct(const Eigen::VectorXd &v,
                                       double eps_rel = 1e-7) {
    const Eigen::VectorXd x =
        FlattenActive(*vmec_->decomposed_x_[0], vmec_->s_);
    const double vnorm = v.norm();
    if (vnorm == 0.0) {
      return Eigen::VectorXd::Zero(x.size());
    }
    const double eps = eps_rel * (1.0 + x.norm()) / vnorm;
    UnflattenActive(*vmec_->decomposed_x_[0], vmec_->s_, x + eps * v);
    Evaluate(2, 2, /*precondition=*/false);
    const Eigen::VectorXd fp =
        FlattenActive(*vmec_->decomposed_f_[0], vmec_->s_);
    UnflattenActive(*vmec_->decomposed_x_[0], vmec_->s_, x - eps * v);
    Evaluate(2, 2, /*precondition=*/false);
    const Eigen::VectorXd fm =
        FlattenActive(*vmec_->decomposed_f_[0], vmec_->s_);
    UnflattenActive(*vmec_->decomposed_x_[0], vmec_->s_, x);
    return (fp - fm) / (2.0 * eps);
  }

#ifdef VMECPP_ENABLE_ENZYME
  void RequireLforbalDisabledForExactDerivatives() const {
    if (vmec_->m_[0]->lforbal) {
      throw std::runtime_error(
          "Exact derivative operators do not support lforbal=true because "
          "the LFORBAL force replacement has no JVP/VJP; use "
          "lforbal=false or a finite-difference derivative.");
    }
  }

  // Exact Hessian-vector product H v = T^T J_g T v of the augmented
  // functional, computed with one Enzyme forward pass through the local
  // force-density composition (J_g) wrapped by the linear spectral transforms.
  // J_g covers the MHD force, the hybrid lambda force, and the spectral-
  // condensation constraint force (effective force, Fourier bandpass and
  // assembly). The geometry tangent T v is obtained exactly from the linearity
  // of geometryFromFourier: T v = geom(x+v) - geom(x), so no finite-difference
  // step enters. The constraint multiplier tcon is recomputed from the geometry
  // inside the composition, as the raw force recomputes it from the state. The
  // model state is restored to x on return. always_fix_m1_gauge has the
  // meaning it has in Evaluate: H is the Jacobian of the force that
  // Evaluate returns for the same flag.
  Eigen::VectorXd ExactHessianVectorProduct(const Eigen::VectorXd &v,
                                            bool always_fix_m1_gauge = true) {
    RequireLforbalDisabledForExactDerivatives();
    vmecpp::IdealMhdModel &model = *vmec_->m_[0];
    const int gS = static_cast<int>(model.r1_e.size());
    if (exact_dgeom_.size() != static_cast<Eigen::Index>(20 * gS)) {
      exact_dgeom_.setZero(20 * gS);
      exact_dgeom_surfaces_.clear();
    }
    // The primal geometry depends only on the current state, not on v, so cache
    // it: a Krylov solve calls this many times at the same state. SetState
    // invalidates the cache. The geometry tangent is the same linear pre-chain
    // applied to v directly (exact, no finite difference, no full update); the
    // single nonlinear step is the Enzyme JVP inside applyExactForceJacobian.
    if (!exact_primal_valid_ ||
        exact_primal_.size() != static_cast<Eigen::Index>(20 * gS)) {
      exact_primal_.setZero(20 * gS);
      model.packGeometry(*vmec_->decomposed_x_[0], *vmec_->physical_x_[0],
                         exact_primal_.data(), gS, /*primal=*/true);
      exact_primal_valid_ = true;
    }
    vmec_->physical_x_backup_[0]->setZero();
    UnflattenActive(*vmec_->physical_x_backup_[0], vmec_->s_, v);
    model.packGeometryTangent(*vmec_->physical_x_backup_[0],
                              *vmec_->physical_x_[0], exact_dgeom_.data(), gS,
                              exact_dgeom_surfaces_);
    model.applyExactForceJacobian(
        exact_primal_.data(), exact_dgeom_.data(), gS, *vmec_->physical_f_[0],
        *vmec_->decomposed_f_[0], always_fix_m1_gauge);
    return FlattenActive(*vmec_->decomposed_f_[0], vmec_->s_);
  }

  // Transpose of the exact Hessian-vector product: H^T w, in the decomposed
  // internal basis. The force Jacobian is non-symmetric (VMEC's force is a
  // scaled gradient), so the adjoint boundary gradient needs H^T, not H. Uses
  // the same cached primal geometry as ExactHessianVectorProduct.
  Eigen::VectorXd ExactHessianVectorProductTranspose(
      const Eigen::VectorXd &w, bool always_fix_m1_gauge = true) {
    RequireLforbalDisabledForExactDerivatives();
    vmecpp::IdealMhdModel &model = *vmec_->m_[0];
    const int gS = static_cast<int>(model.r1_e.size());
    if (!exact_primal_valid_ ||
        exact_primal_.size() != static_cast<Eigen::Index>(20 * gS)) {
      exact_primal_.setZero(20 * gS);
      model.packGeometry(*vmec_->decomposed_x_[0], *vmec_->physical_x_[0],
                         exact_primal_.data(), gS, /*primal=*/true);
      exact_primal_valid_ = true;
    }
    vmec_->decomposed_f_[0]->setZero();
    UnflattenActive(*vmec_->decomposed_f_[0], vmec_->s_, w);
    vmec_->physical_x_backup_[0]->setZero();
    model.applyExactForceJacobianTranspose(
        exact_primal_.data(), gS, *vmec_->decomposed_f_[0],
        *vmec_->physical_f_[0], *vmec_->physical_x_[0],
        *vmec_->physical_x_backup_[0], always_fix_m1_gauge);
    return FlattenActive(*vmec_->physical_x_backup_[0], vmec_->s_);
  }

  // (dchi'/dx)^T chip_bar for ncurr==1, in the decomposed internal basis:
  // the state cotangent from a chi' cotangent alone (one entry per half
  // surface), with no force-member cotangent. Uses the same cached primal
  // geometry as ExactHessianVectorProduct(Transpose). GeometryStateVjp uses
  // this to convert the poloidal-flux cotangent into a state cotangent when
  // ncurr==1.
  Eigen::VectorXd ChipStateVjp(const Eigen::VectorXd &chip_bar) {
    RequireLforbalDisabledForExactDerivatives();
    vmecpp::IdealMhdModel &model = *vmec_->m_[0];
    const int gS = static_cast<int>(model.r1_e.size());
    if (!exact_primal_valid_ ||
        exact_primal_.size() != static_cast<Eigen::Index>(20 * gS)) {
      exact_primal_.setZero(20 * gS);
      model.packGeometry(*vmec_->decomposed_x_[0], *vmec_->physical_x_[0],
                         exact_primal_.data(), gS, /*primal=*/true);
      exact_primal_valid_ = true;
    }
    vmec_->physical_x_backup_[0]->setZero();
    model.chipStateVjp(exact_primal_.data(), gS, chip_bar.data(),
                       *vmec_->physical_x_[0], *vmec_->physical_x_backup_[0]);
    return FlattenActive(*vmec_->physical_x_backup_[0], vmec_->s_);
  }

  // (dchi'/dx) v for ncurr==1, one entry per half surface: the transpose of
  // ChipStateVjp, from the chi' block of one Enzyme forward pass.
  Eigen::VectorXd ChipStateJvp(const Eigen::VectorXd &v) {
    RequireLforbalDisabledForExactDerivatives();
    vmecpp::IdealMhdModel &model = *vmec_->m_[0];
    const int gS = static_cast<int>(model.r1_e.size());
    if (!exact_primal_valid_ ||
        exact_primal_.size() != static_cast<Eigen::Index>(20 * gS)) {
      exact_primal_.setZero(20 * gS);
      model.packGeometry(*vmec_->decomposed_x_[0], *vmec_->physical_x_[0],
                         exact_primal_.data(), gS, /*primal=*/true);
      exact_primal_valid_ = true;
    }
    if (exact_dgeom_.size() != static_cast<Eigen::Index>(20 * gS)) {
      exact_dgeom_.setZero(20 * gS);
      exact_dgeom_surfaces_.clear();
    }
    vmec_->physical_x_backup_[0]->setZero();
    UnflattenActive(*vmec_->physical_x_backup_[0], vmec_->s_, v);
    model.packGeometryTangent(*vmec_->physical_x_backup_[0],
                              *vmec_->physical_x_[0], exact_dgeom_.data(), gS,
                              exact_dgeom_surfaces_);
    const int nForce =
        (vmec_->r_[0]->nsMaxFIncludingLcfs - vmec_->r_[0]->nsMinF) *
        vmec_->s_.nZnT;
    std::vector<double> dforce(vmecpp::kLocalForceBlocks * nForce, 0.0);
    model.exactForceDensityTangent(exact_primal_.data(), exact_dgeom_.data(),
                                   gS, dforce.data());
    const int nH = vmec_->r_[0]->nsMaxH - vmec_->r_[0]->nsMinH;
    return Eigen::Map<const Eigen::VectorXd>(dforce.data() + 20 * nForce, nH);
  }

  // Cotangents of the half-grid presH, iotaH and currH from a decomposed-force
  // cotangent force_bar and a cotangent poloidal_flux_bar of MakeGeometry's
  // poloidal_flux. presH is frozen in the force composition, so gamma == 0.
  std::tuple<Eigen::VectorXd, Eigen::VectorXd, Eigen::VectorXd> ProfileVjp(
      const Eigen::VectorXd &force_bar,
      const Eigen::VectorXd &poloidal_flux_bar) {
    RequireLforbalDisabledForExactDerivatives();
    if (vmec_->indata_.gamma != 0.0 || vmec_->indata_.lasym) {
      throw std::runtime_error(
          "VmecModel.profile_vjp requires gamma == 0 and lasym == false");
    }
    vmecpp::IdealMhdModel &model = *vmec_->m_[0];
    const int gS = static_cast<int>(model.r1_e.size());
    if (!exact_primal_valid_ ||
        exact_primal_.size() != static_cast<Eigen::Index>(20 * gS)) {
      exact_primal_.setZero(20 * gS);
      model.packGeometry(*vmec_->decomposed_x_[0], *vmec_->physical_x_[0],
                         exact_primal_.data(), gS, /*primal=*/true);
      exact_primal_valid_ = true;
    }
    const Eigen::VectorXd chip_bar =
        ChipBarFromPoloidalFluxBar(poloidal_flux_bar);
    const int nHalf = vmec_->fc_.ns - 1;
    Eigen::VectorXd pres_bar = Eigen::VectorXd::Zero(nHalf);
    Eigen::VectorXd chip_profile_bar = Eigen::VectorXd::Zero(nHalf);
    Eigen::VectorXd curr_bar = Eigen::VectorXd::Zero(nHalf);
    vmec_->decomposed_f_[0]->setZero();
    UnflattenActive(*vmec_->decomposed_f_[0], vmec_->s_, force_bar);
    model.profileVjp(exact_primal_.data(), gS, *vmec_->decomposed_f_[0],
                     *vmec_->physical_f_[0], chip_bar.data(), pres_bar.data(),
                     chip_profile_bar.data(), curr_bar.data());
    // chipH = iotaH * phipH for a prescribed iota
    return {pres_bar, chip_profile_bar.cwiseProduct(vmec_->p_[0]->phipH),
            curr_bar};
  }

  // The transpose of ProfileVjp: the decomposed-force tangent and the tangent
  // of MakeGeometry's poloidal_flux along the tangents of the half-grid presH,
  // iotaH and currH at fixed state.
  std::tuple<Eigen::VectorXd, Eigen::VectorXd> ProfileJvp(
      const Eigen::VectorXd &pres_dot, const Eigen::VectorXd &iota_dot,
      const Eigen::VectorXd &curr_dot) {
    RequireLforbalDisabledForExactDerivatives();
    if (vmec_->indata_.gamma != 0.0 || vmec_->indata_.lasym) {
      throw std::runtime_error(
          "VmecModel.profile_jvp requires gamma == 0 and lasym == false");
    }
    const int nHalf = vmec_->fc_.ns - 1;
    if (pres_dot.size() != nHalf || iota_dot.size() != nHalf ||
        curr_dot.size() != nHalf) {
      throw std::runtime_error(
          "VmecModel.profile_jvp: profile tangents need ns - 1 entries");
    }
    vmecpp::IdealMhdModel &model = *vmec_->m_[0];
    const int gS = static_cast<int>(model.r1_e.size());
    if (!exact_primal_valid_ ||
        exact_primal_.size() != static_cast<Eigen::Index>(20 * gS)) {
      exact_primal_.setZero(20 * gS);
      model.packGeometry(*vmec_->decomposed_x_[0], *vmec_->physical_x_[0],
                         exact_primal_.data(), gS, /*primal=*/true);
      exact_primal_valid_ = true;
    }
    // chipH = iotaH * phipH for a prescribed iota
    const Eigen::VectorXd chip_dot = iota_dot.cwiseProduct(vmec_->p_[0]->phipH);
    Eigen::VectorXd chip_out = Eigen::VectorXd::Zero(nHalf);
    vmec_->decomposed_f_[0]->setZero();
    model.profileJvp(exact_primal_.data(), gS, pres_dot.data(), chip_dot.data(),
                     curr_dot.data(), *vmec_->physical_f_[0],
                     *vmec_->decomposed_f_[0], chip_out.data());
    return {FlattenActive(*vmec_->decomposed_f_[0], vmec_->s_),
            PoloidalFluxFromChip(chip_out)};
  }
#endif  // VMECPP_ENABLE_ENZYME

  // Apply VMEC's preconditioner M^-1 to a vector in the decomposed internal
  // basis, mirroring the native apply sequence (m=1, radial, lambda). This is
  // VMEC's hand-built approximate inverse Hessian; gradient-based solvers use
  // it as the metric (preconditioned Krylov / quasi-Newton, and as the
  // preconditioner for the Hessian solve in adjoint sensitivities).
  //
  // Requires a prior evaluate(precondition=true) at the current state: the
  // radial preconditioner is assembled inside that forward-model call.
  Eigen::VectorXd ApplyPreconditioner(const Eigen::VectorXd &v) const {
    vmecpp::FourierForces tmp(&vmec_->s_, vmec_->r_[0].get(), vmec_->fc_.ns);
    tmp.setZero();
    UnflattenActive(tmp, vmec_->s_, v);
    vmecpp::IdealMhdModel &model = *vmec_->m_[0];
    model.applyM1Preconditioner(tmp);
    const absl::Status status = model.applyRZPreconditioner(tmp);
    if (!status.ok()) {
      throw std::runtime_error(std::string(status.message()));
    }
    model.applyLambdaPreconditioner(tmp);
    return FlattenActive(tmp, vmec_->s_);
  }

  // Residuals (set by Evaluate()): invariant {fsqr,fsqz,fsql} and
  // preconditioned {fsqr1,fsqz1,fsql1}.
  double fsqr() const { return vmec_->fc_.fsqr; }
  double fsqz() const { return vmec_->fc_.fsqz; }
  double fsql() const { return vmec_->fc_.fsql; }
  double fsqr1() const { return vmec_->fc_.fsqr1; }
  double fsqz1() const { return vmec_->fc_.fsqz1; }
  double fsql1() const { return vmec_->fc_.fsql1; }
  double mhd_energy() const { return vmec_->h_.mhdEnergy; }

  int restart_reason() const {
    return static_cast<int>(vmec_->fc_.restart_reason);
  }
  void set_restart_reason(int reason) const {
    vmec_->fc_.restart_reason = vmecpp::RestartReasonFromInt(reason);
  }
  int status() const { return static_cast<int>(vmec_->get_status()); }

  double ftolv() const { return vmec_->fc_.ftolv; }
  int niterv() const { return vmec_->fc_.niterv; }
  double delt() const { return vmec_->indata_.delt; }
  // Iteration style ("vmec_8_52" or "parvmec"); selects the time-step control
  // variant in vmecpp._iteration.
  std::string iteration_style() const {
    return vmecpp::ToString(vmec_->indata_.iteration_style);
  }
  int ns() const { return vmec_->fc_.ns; }
  int mpol() const { return vmec_->s_.mpol; }
  int ntor() const { return vmec_->s_.ntor; }
  int mpol_geometry() const { return vmec_->s_.mpolGeometry; }
  int ntor_geometry() const { return vmec_->s_.ntorGeometry; }
  bool lthreed() const { return vmec_->s_.lthreed; }
  bool lasym() const { return vmec_->s_.lasym; }
  bool have_to_flip_theta() const { return vmec_->fc_.haveToFlipTheta; }
  bool has_exact_force_jacobian() const {
#ifdef VMECPP_ENABLE_ENZYME
    return !vmec_->m_[0]->lforbal;
#else
    return false;
#endif
  }

  // Invariant force-residual traces recorded during the C++ Solve().
  std::vector<double> force_residual_r() const {
    return vmec_->fc_.force_residual_r;
  }
  std::vector<double> force_residual_z() const {
    return vmec_->fc_.force_residual_z;
  }
  std::vector<double> force_residual_lambda() const {
    return vmec_->fc_.force_residual_lambda;
  }
  // Per-iteration restart-reason trace recorded alongside the residual traces
  // (one entry per recorded force iteration); NO_RESTART=1, BAD_JACOBIAN=2,
  // BAD_PROGRESS=3, HUGE_INITIAL_FORCES=4.
  std::vector<int> restart_reasons() const {
    std::vector<int> out;
    out.reserve(vmec_->fc_.restart_reasons.size());
    for (const auto &r : vmec_->fc_.restart_reasons) {
      out.push_back(static_cast<int>(r));
    }
    return out;
  }

  int ijacob() const { return vmec_->fc_.ijacob; }
  Eigen::VectorXd raxis_c() const { return vmec_->b_.raxis_c; }
  // Half-grid chi' (chipH), valid after evaluate(): iota*phip when ncurr=0,
  // the current-constrained profile computeBContra solves for when ncurr=1.
  // Exposed to let callers (and tests) check chip_state_vjp and
  // geometry_state_vjp's ncurr=1 flux route against a finite difference.
  Eigen::VectorXd chip_h() const { return vmec_->p_[0]->chipH; }
  static bool openmp_enabled() {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
  }

  Eigen::VectorXd ForceProduct(const Eigen::VectorXd &v, bool exact,
                               double eps_rel) {
#ifdef VMECPP_ENABLE_ENZYME
    if (exact) {
      return ExactHessianVectorProduct(v, /*always_fix_m1_gauge=*/true);
    }
#else
    if (exact) {
      throw std::runtime_error(
          "exact_hessian_vector_product requires an Enzyme-enabled build");
    }
#endif
    return HessianVectorProduct(v, eps_rel);
  }

  std::unique_ptr<vmecpp::Vmec> vmec_;
  std::shared_ptr<PythonMagneticField> python_magnetic_field_;

  // Cached primal geometry for the exact force-Jacobian transpose: it depends
  // only on the state, so it is reused across Krylov matvecs and invalidated by
  // SetState. Mutable so SetState (const) can clear it.
  mutable Eigen::VectorXd exact_primal_;
  mutable bool exact_primal_valid_ = false;

  // The geometry tangent of the exact product is zeroed once. Each call zeroes
  // the surfaces of the last one in exact_dgeom_surfaces_ before writing.
  Eigen::VectorXd exact_dgeom_;
  std::vector<int> exact_dgeom_surfaces_;

  // Preconditioner / Nestor update bookkeeping, mirroring the like-named Vmec
  // members; the Python loop drives the iteration counters via Evaluate, so the
  // wrapper keeps these running values across calls.
  int last_preconditioner_update_ = 0;
  int last_full_update_nestor_ = 0;
  bool last_need_restart_ = false;
};

template <typename Fn>
void RunOnWorkers(int num_workers, int num_items, Fn &&fn) {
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
  for (std::thread &t : pool) {
    t.join();
  }
  if (first_error) {
    std::rethrow_exception(first_error);
  }
}

void AssembleBlockTridiagonalOnModels(
    const std::vector<VmecModel *> &models, int state_size,
    const Eigen::Ref<const Eigen::VectorXi> &group_offsets,
    const Eigen::Ref<const Eigen::VectorXi> &group_indices,
    const Eigen::Ref<const Eigen::VectorXi> &row_offsets,
    const Eigen::Ref<const Eigen::VectorXi> &row_gather,
    const Eigen::Ref<const Eigen::VectorXi> &row_targets,
    py::array_t<double, py::array::c_style> m_blocks_flat, bool exact,
    double eps_rel) {
  if (models.empty()) {
    throw std::runtime_error("assemble_block_tridiagonal requires a model");
  }
  double *flat = m_blocks_flat.mutable_data();
  const int num_groups = static_cast<int>(group_offsets.size()) - 1;
  const int num_workers = static_cast<int>(models.size());
  py::gil_scoped_release release;
  std::vector<Eigen::VectorXd> probes(
      std::min(num_workers, std::max(1, num_groups)),
      Eigen::VectorXd::Zero(state_size));
  RunOnWorkers(num_workers, num_groups, [&](int worker_id, int g) {
    Eigen::VectorXd &probe = probes[worker_id];
    const int p_begin = group_offsets[g];
    const int p_end = group_offsets[g + 1];
    for (int p = p_begin; p < p_end; ++p) {
      probe[group_indices[p]] = 1.0;
    }
    const Eigen::VectorXd product =
        models[worker_id]->ForceProduct(probe, exact, eps_rel);
    for (int p = p_begin; p < p_end; ++p) {
      probe[group_indices[p]] = 0.0;
    }
    const int r_begin = row_offsets[g];
    const int r_end = row_offsets[g + 1];
    for (int r = r_begin; r < r_end; ++r) {
      const double value = product[row_gather[r]];
      if (value != 0.0) {
        flat[row_targets[r]] = value;
      }
    }
  });
}

Eigen::MatrixXd ForceProductsOnModels(
    const std::vector<VmecModel *> &models,
    const Eigen::Ref<const Eigen::MatrixXd> &vectors, bool exact,
    double eps_rel) {
  if (models.empty()) {
    throw std::runtime_error("force_products_on_models requires a model");
  }
  const int num_cols = static_cast<int>(vectors.cols());
  Eigen::MatrixXd products(vectors.rows(), vectors.cols());
  RunOnWorkers(
      static_cast<int>(models.size()), num_cols, [&](int worker_id, int col) {
        products.col(col) =
            models[worker_id]->ForceProduct(vectors.col(col), exact, eps_rel);
      });
  return products;
}

void EvaluateOnModels(const std::vector<VmecModel *> &models,
                      const Eigen::VectorXd &state, bool precondition) {
  const int num_models = static_cast<int>(models.size());
  RunOnWorkers(num_models, num_models, [&](int /*worker_id*/, int index) {
    models[index]->SetState(state);
    models[index]->Evaluate(/*iter1=*/2, /*iter2=*/2, precondition);
  });
}

Eigen::MatrixXd VacuumForcesOnModels(
    const std::vector<VmecModel *> &models,
    const Eigen::Ref<const Eigen::MatrixXd> &states, bool always_fix_m1_gauge) {
  if (models.empty()) {
    throw std::runtime_error("vacuum_forces_on_models requires a model");
  }
  for (VmecModel *model : models) {
    model->ClearMagneticFieldError();
  }
  const int num_cols = static_cast<int>(states.cols());
  Eigen::MatrixXd forces(states.rows(), states.cols());
  std::exception_ptr worker_error = nullptr;
  {
    py::gil_scoped_release release;
    try {
      RunOnWorkers(static_cast<int>(models.size()), num_cols,
                   [&](int worker_id, int col) {
                     models[worker_id]->SetState(states.col(col));
                     forces.col(col) = models[worker_id]->EvaluateVacuumForce(
                         always_fix_m1_gauge);
                   });
    } catch (...) {
      worker_error = std::current_exception();
    }
  }
  for (VmecModel *model : models) {
    model->RethrowMagneticFieldError();
  }
  if (worker_error) {
    std::rethrow_exception(worker_error);
  }
  return forces;
}

Eigen::MatrixXd VacuumForcesForModels(
    const std::vector<VmecModel *> &models,
    const Eigen::Ref<const Eigen::VectorXd> &state, bool always_fix_m1_gauge) {
  if (models.empty()) {
    throw std::runtime_error("vacuum_forces_for_models requires a model");
  }
  for (VmecModel *model : models) {
    model->ClearMagneticFieldError();
  }
  const int num_models = static_cast<int>(models.size());
  Eigen::MatrixXd forces(state.size(), num_models);
  std::exception_ptr worker_error = nullptr;
  {
    py::gil_scoped_release release;
    try {
      RunOnWorkers(num_models, num_models, [&](int /*worker_id*/, int index) {
        models[index]->SetState(state);
        forces.col(index) =
            models[index]->EvaluateVacuumForce(always_fix_m1_gauge);
      });
    } catch (...) {
      worker_error = std::current_exception();
    }
  }
  for (VmecModel *model : models) {
    model->RethrowMagneticFieldError();
  }
  if (worker_error) {
    std::rethrow_exception(worker_error);
  }
  return forces;
}

class BlockTridiagonalFactors {
 public:
  BlockTridiagonalFactors(std::vector<Eigen::MatrixXd> lu,
                          std::vector<Eigen::VectorXi> piv,
                          std::vector<Eigen::MatrixXd> lower,
                          std::vector<Eigen::MatrixXd> upper,
                          std::vector<Eigen::VectorXi> members)
      : ns_(static_cast<int>(members.size())),
        lu_(std::move(lu)),
        piv_(std::move(piv)),
        lower_(std::move(lower)),
        upper_(std::move(upper)),
        members_(std::move(members)) {}

  Eigen::VectorXd SolveVector(
      const Eigen::Ref<const Eigen::VectorXd> &rhs) const {
    std::vector<Eigen::VectorXd> solved(ns_);
    for (int j = 0; j < ns_; ++j) {
      const Eigen::VectorXi &idx = members_[j];
      Eigen::VectorXd forward(idx.size());
      for (Eigen::Index r = 0; r < idx.size(); ++r) {
        forward[r] = rhs[idx[r]];
      }
      if (j > 0) {
        forward.noalias() -= lower_[j] * solved[j - 1];
      }
      const Eigen::VectorXi &piv = piv_[j];
      for (Eigen::Index i = 0; i < piv.size(); ++i) {
        if (piv[i] != i) {
          std::swap(forward[i], forward[piv[i]]);
        }
      }
      lu_[j].triangularView<Eigen::UnitLower>().solveInPlace(forward);
      lu_[j].triangularView<Eigen::Upper>().solveInPlace(forward);
      solved[j] = std::move(forward);
    }
    Eigen::VectorXd result = Eigen::VectorXd::Zero(rhs.size());
    for (int j = ns_ - 1; j >= 0; --j) {
      const Eigen::VectorXi &idx = members_[j];
      Eigen::VectorXd &x_j = solved[j];
      if (j + 1 < ns_) {
        x_j.noalias() -= upper_[j] * solved[j + 1];
      }
      for (Eigen::Index r = 0; r < idx.size(); ++r) {
        result[idx[r]] = x_j[r];
      }
    }
    return result;
  }

 private:
  int ns_;
  std::vector<Eigen::MatrixXd> lu_;
  std::vector<Eigen::VectorXi> piv_;
  std::vector<Eigen::MatrixXd> lower_;
  std::vector<Eigen::MatrixXd> upper_;
  std::vector<Eigen::VectorXi> members_;
};

}  // anonymous namespace

// IMPORTANT: The first argument must be the name of the module, else
// compilation will succeed but import will fail with:
//     ImportError: dynamic module does not define module export function
//     (PyInit_example)
PYBIND11_MODULE(_vmecpp, m) {
  m.doc() = "pybind11 VMEC++ plugin";

  vmecpp::InitializeUserLogging();

  static py::exception<std::invalid_argument> hot_restart_mismatch(
      m, "HotRestartMismatchError", PyExc_ValueError);
  hot_restart_mismatch_error = hot_restart_mismatch;

  // Compile-time build feature: whether this wheel was built with the Enzyme
  // plugin (CMake option VMECPP_ENABLE_ENZYME). This is a static property of
  // the build, cheap to query, and does not require creating a VmecModel;
  // vmecpp.has_exact_force_jacobian() reads it to fail fast, before running
  // any solve. It does not by itself guarantee
  // VmecModel.has_exact_force_jacobian is true for a given model: that also
  // depends on the model's run-time force-balance formulation (see
  // VmecModel::has_exact_force_jacobian).
#ifdef VMECPP_ENABLE_ENZYME
  m.attr("VMECPP_ENABLE_ENZYME") = true;
#else
  m.attr("VMECPP_ENABLE_ENZYME") = false;
#endif

  // C++ stdout and stderr cannot easily be captured or redirected from Python.
  // This adds a Python context manager that can be used to redirect them like
  // this:
  //
  // with _vmecpp.ostream_redirect(stdout=True, stderr=True):
  //   _vmecpp.run(indata, max_thread=1) # or some other noisy function
  //
  // WARNING: Pybind11's C++ iostream redirection is thread-unsafe and does not
  // play well with OpenMP: only use it with max_thread=1 or OMP_NUM_THREADS=1!
  py::add_ostream_redirect(m, "ostream_redirect");

  auto pyindata =
      py::class_<VmecINDATA>(m, "VmecINDATA")
          .def(py::init<>())
          .def("_set_mpol_ntor", &VmecINDATA::SetMpolNtor, py::arg("new_mpol"),
               py::arg("new_ntor"))
          .def("from_file", &VmecINDATA::FromFile)
          .def_static(
              "from_json",
              [](const std::string &indata_json) {
                auto maybe_indata = VmecINDATA::FromJson(indata_json);
                return GetValueOrThrow(maybe_indata);
              },
              py::arg("indata_json"))
          .def("to_json", &VmecINDATA::ToJsonOrException)
          .def("copy", &VmecINDATA::Copy)

          // numerical resolution, symmetry assumption
          .def_readwrite("lasym", &VmecINDATA::lasym)
          .def_readwrite("nfp", &VmecINDATA::nfp)
          .def_readonly("mpol", &VmecINDATA::mpol)  // readonly!
          .def_readonly("ntor", &VmecINDATA::ntor)  // readonly!
          .def_readwrite("ntheta", &VmecINDATA::ntheta)
          .def_readwrite("nzeta", &VmecINDATA::nzeta)
          .def_readwrite("mpol_geometry", &VmecINDATA::mpol_geometry)
          .def_readwrite("ntor_geometry", &VmecINDATA::ntor_geometry)
          .def_readwrite("vacuum_mpol", &VmecINDATA::vacuum_mpol)
          .def_readwrite("vacuum_ntor", &VmecINDATA::vacuum_ntor);

  // multi-grid steps
  DefEigenProperty(pyindata, "ns_array", &VmecINDATA::ns_array);
  DefEigenProperty(pyindata, "ftol_array", &VmecINDATA::ftol_array);
  DefEigenProperty(pyindata, "niter_array", &VmecINDATA::niter_array);

  // global physics parameters
  pyindata.def_readwrite("phiedge", &VmecINDATA::phiedge)
      .def_readwrite("ncurr", &VmecINDATA::ncurr)

      // mass / pressure profile
      .def_readwrite("pmass_type", &VmecINDATA::pmass_type);
  // fully read-write
  DefEigenProperty(pyindata, "am", &VmecINDATA::am);
  DefEigenProperty(pyindata, "am_aux_s", &VmecINDATA::am_aux_s);
  DefEigenProperty(pyindata, "am_aux_f", &VmecINDATA::am_aux_f);
  pyindata.def_readwrite("pres_scale", &VmecINDATA::pres_scale)
      .def_readwrite("gamma", &VmecINDATA::gamma)
      .def_readwrite("spres_ped", &VmecINDATA::spres_ped)

      // (initial guess for) iota profile
      .def_readwrite("piota_type", &VmecINDATA::piota_type);
  DefEigenProperty(pyindata, "ai", &VmecINDATA::ai);
  DefEigenProperty(pyindata, "ai_aux_s", &VmecINDATA::ai_aux_s);
  DefEigenProperty(pyindata, "ai_aux_f", &VmecINDATA::ai_aux_f);

  // enclosed toroidal current profile
  pyindata.def_readwrite("pcurr_type", &VmecINDATA::pcurr_type);
  DefEigenProperty(pyindata, "ac", &VmecINDATA::ac);
  DefEigenProperty(pyindata, "ac_aux_s", &VmecINDATA::ac_aux_s);
  DefEigenProperty(pyindata, "ac_aux_f", &VmecINDATA::ac_aux_f);
  pyindata.def_readwrite("curtor", &VmecINDATA::curtor)
      .def_readwrite("bloat", &VmecINDATA::bloat)

      // free-boundary parameters
      .def_readwrite("lfreeb", &VmecINDATA::lfreeb)
      .def_readwrite("mgrid_file", &VmecINDATA::mgrid_file);
  DefEigenProperty(pyindata, "extcur", &VmecINDATA::extcur);
  pyindata.def_readwrite("nvacskip", &VmecINDATA::nvacskip)
      .def_readwrite("signgs", &VmecINDATA::signgs)
      .def_readwrite("free_boundary_method", &VmecINDATA::free_boundary_method)

      // tweaking parameters
      .def_readwrite("nstep", &VmecINDATA::nstep);
  DefEigenProperty(pyindata, "aphi", &VmecINDATA::aphi);
  pyindata.def_readwrite("delt", &VmecINDATA::delt)
      .def_readwrite("tcon0", &VmecINDATA::tcon0)
      .def_readwrite("lgiveup", &VmecINDATA::lgiveup)
      .def_readwrite("fgiveup", &VmecINDATA::fgiveup)
      .def_readwrite("lforbal", &VmecINDATA::lforbal)
      .def_readwrite("lambda_preconditioner_scale",
                     &VmecINDATA::lambda_preconditioner_scale)
      .def_readwrite("lambda_precondition_checkerboard_terms",
                     &VmecINDATA::lambda_precondition_checkerboard_terms)
      .def_readwrite("lbsubs", &VmecINDATA::lbsubs)
      .def_readwrite("lrfp", &VmecINDATA::lrfp)
      .def_readwrite("backup_evaluated_state",
                     &VmecINDATA::backup_evaluated_state)
      .def_readwrite("always_fix_m1_gauge", &VmecINDATA::always_fix_m1_gauge)
      .def_readwrite("iteration_style", &VmecINDATA::iteration_style)
      .def_readwrite("return_outputs_even_if_not_converged",
                     &VmecINDATA::return_outputs_even_if_not_converged)

      // initial guess for magnetic axis
      // disallow re-assignment of the whole vector (to preserve sizes
      // consistent with mpol/ntor) but allow changing the individual elements
      .def_property_readonly(
          "raxis_c", [](VmecINDATA &w) -> VectorXd & { return w.raxis_c; })
      .def_property_readonly(
          "zaxis_s", [](VmecINDATA &w) -> VectorXd & { return w.zaxis_s; })
      .def_property_readonly(
          "raxis_s",
          [](VmecINDATA &w) -> std::optional<VectorXd> & { return w.raxis_s; })
      .def_property_readonly(
          "zaxis_c",
          [](VmecINDATA &w) -> std::optional<VectorXd> & { return w.zaxis_c; })

      // (initial guess for) boundary shape
      // disallow re-assignment of the whole matrix (to preserve shapes
      // consistent with mpol/ntor) but allow changing the individual elements
      .def_property_readonly(
          "rbc", [](VmecINDATA &w) -> vmecpp::RowMatrixXd & { return w.rbc; })
      .def_property_readonly(
          "zbs", [](VmecINDATA &w) -> vmecpp::RowMatrixXd & { return w.zbs; })
      .def_property_readonly(
          "rbs",
          [](VmecINDATA &w) -> std::optional<vmecpp::RowMatrixXd> & {
            return w.rbs;
          })
      .def_property_readonly(
          "zbc", [](VmecINDATA &w) -> std::optional<vmecpp::RowMatrixXd> & {
            return w.zbc;
          });

  py::native_enum<vmecpp::FreeBoundaryMethod>(m, "FreeBoundaryMethod",
                                              "enum.Enum")
      .value("NESTOR", vmecpp::FreeBoundaryMethod::NESTOR)
      .value("ONLY_COILS", vmecpp::FreeBoundaryMethod::ONLY_COILS)
      .value("BIEST", vmecpp::FreeBoundaryMethod::BIEST)
      .export_values()
      .finalize();

  py::native_enum<vmecpp::OutputMode>(m, "OutputMode", "enum.IntEnum")
      .value("SILENT", vmecpp::OutputMode::kSilent)
      .value("LEGACY", vmecpp::OutputMode::kLegacy)
      .value("PROGRESS", vmecpp::OutputMode::kProgress)
      .value("PROGRESS_NON_TTY", vmecpp::OutputMode::kProgressNonTTY)
      .export_values()
      .finalize();

  py::native_enum<vmecpp::IterationStyle>(m, "IterationStyle", "enum.Enum")
      .value("VMEC_8_52", vmecpp::IterationStyle::VMEC_8_52)
      .value("PARVMEC", vmecpp::IterationStyle::PARVMEC)
      .export_values()
      .finalize();

  py::native_enum<vmecpp::MultigridInterpolationScheme>(
      m, "MultigridInterpolationScheme", "enum.Enum")
      .value("LINEAR", vmecpp::MultigridInterpolationScheme::kLinear)
      .value("CUBIC", vmecpp::MultigridInterpolationScheme::kCubic)
      .value("CUBIC_RHO", vmecpp::MultigridInterpolationScheme::kCubicRho)
      .export_values()
      .finalize();

  py::class_<vmecpp::VmecCheckpoint>(m, "VmecCheckpoint");

  py::class_<vmecpp::JxBOutFileContents>(m, "JxBOutFileContents")
      .def_readonly("itheta", &vmecpp::JxBOutFileContents::itheta)
      .def_readonly("izeta", &vmecpp::JxBOutFileContents::izeta)
      .def_readonly("bdotk", &vmecpp::JxBOutFileContents::bdotk)
      //
      .def_readonly("amaxfor", &vmecpp::JxBOutFileContents::amaxfor)
      .def_readonly("aminfor", &vmecpp::JxBOutFileContents::aminfor)
      .def_readonly("avforce", &vmecpp::JxBOutFileContents::avforce)
      .def_readonly("pprim", &vmecpp::JxBOutFileContents::pprim)
      .def_readonly("jdotb", &vmecpp::JxBOutFileContents::jdotb)
      .def_readonly("bdotb", &vmecpp::JxBOutFileContents::bdotb)
      .def_readonly("bdotgradv", &vmecpp::JxBOutFileContents::bdotgradv)
      .def_readonly("jpar2", &vmecpp::JxBOutFileContents::jpar2)
      .def_readonly("jperp2", &vmecpp::JxBOutFileContents::jperp2)
      .def_readonly("phin", &vmecpp::JxBOutFileContents::phin)
      //
      .def_readonly("jsupu3", &vmecpp::JxBOutFileContents::jsupu3)
      .def_readonly("jsupv3", &vmecpp::JxBOutFileContents::jsupv3)
      .def_readonly("jsups3", &vmecpp::JxBOutFileContents::jsups3)
      .def_readonly("bsupu3", &vmecpp::JxBOutFileContents::bsupu3)
      .def_readonly("bsupv3", &vmecpp::JxBOutFileContents::bsupv3)
      .def_readonly("jcrossb", &vmecpp::JxBOutFileContents::jcrossb)
      .def_readonly("jxb_gradp", &vmecpp::JxBOutFileContents::jxb_gradp)
      .def_readonly("jdotb_sqrtg", &vmecpp::JxBOutFileContents::jdotb_sqrtg)
      .def_readonly("sqrtg3", &vmecpp::JxBOutFileContents::sqrtg3)
      .def_readonly("bsubu3", &vmecpp::JxBOutFileContents::bsubu3)
      .def_readonly("bsubv3", &vmecpp::JxBOutFileContents::bsubv3)
      .def_readonly("bsubs3", &vmecpp::JxBOutFileContents::bsubs3);

  py::class_<vmecpp::MercierFileContents>(m, "MercierFileContents")
      .def_readonly("s", &vmecpp::MercierFileContents::s)
      //
      .def_readonly("toroidal_flux",
                    &vmecpp::MercierFileContents::toroidal_flux)
      .def_readonly("iota", &vmecpp::MercierFileContents::iota)
      .def_readonly("shear", &vmecpp::MercierFileContents::shear)
      .def_readonly("d_volume_d_phi",
                    &vmecpp::MercierFileContents::d_volume_d_phi)
      .def_readonly("well", &vmecpp::MercierFileContents::well)
      .def_readonly("toroidal_current",
                    &vmecpp::MercierFileContents::toroidal_current)
      .def_readonly("d_toroidal_current_d_volume",
                    &vmecpp::MercierFileContents::d_toroidal_current_d_volume)
      .def_readonly("pressure", &vmecpp::MercierFileContents::pressure)
      .def_readonly("d_pressure_d_volume",
                    &vmecpp::MercierFileContents::d_pressure_d_volume)
      //
      .def_readonly("DMerc", &vmecpp::MercierFileContents::DMerc)
      .def_readonly("Dshear", &vmecpp::MercierFileContents::Dshear)
      .def_readonly("Dwell", &vmecpp::MercierFileContents::Dwell)
      .def_readonly("Dcurr", &vmecpp::MercierFileContents::Dcurr)
      .def_readonly("Dgeod", &vmecpp::MercierFileContents::Dgeod);

  py::class_<vmecpp::Threed1FirstTable>(m, "Threed1FirstTable")
      .def_readonly("s", &vmecpp::Threed1FirstTable::s)
      .def_readonly("radial_force", &vmecpp::Threed1FirstTable::radial_force)
      .def_readonly("toroidal_flux", &vmecpp::Threed1FirstTable::toroidal_flux)
      .def_readonly("iota", &vmecpp::Threed1FirstTable::iota)
      .def_readonly("avg_jsupu", &vmecpp::Threed1FirstTable::avg_jsupu)
      .def_readonly("avg_jsupv", &vmecpp::Threed1FirstTable::avg_jsupv)
      .def_readonly("d_volume_d_phi",
                    &vmecpp::Threed1FirstTable::d_volume_d_phi)
      .def_readonly("d_pressure_d_phi",
                    &vmecpp::Threed1FirstTable::d_pressure_d_phi)
      .def_readonly("spectral_width",
                    &vmecpp::Threed1FirstTable::spectral_width)
      .def_readonly("pressure", &vmecpp::Threed1FirstTable::pressure)
      .def_readonly("buco_full", &vmecpp::Threed1FirstTable::buco_full)
      .def_readonly("bvco_full", &vmecpp::Threed1FirstTable::bvco_full)
      .def_readonly("j_dot_b", &vmecpp::Threed1FirstTable::j_dot_b)
      .def_readonly("b_dot_b", &vmecpp::Threed1FirstTable::b_dot_b);

  py::class_<vmecpp::Threed1GeometricAndMagneticQuantities>(
      m, "Threed1GeometricAndMagneticQuantities")
      .def_readonly(
          "toroidal_flux",
          &vmecpp::Threed1GeometricAndMagneticQuantities::toroidal_flux)
      //
      .def_readonly("circum_p",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::circum_p)
      .def_readonly("surf_area_p",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::surf_area_p)
      //
      .def_readonly(
          "cross_area_p",
          &vmecpp::Threed1GeometricAndMagneticQuantities::cross_area_p)
      .def_readonly("volume_p",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::volume_p)
      //
      .def_readonly("Rmajor_p",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::Rmajor_p)
      .def_readonly("Aminor_p",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::Aminor_p)
      .def_readonly("aspect",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::aspect)
      //
      .def_readonly("kappa_p",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::kappa_p)
      .def_readonly("rcen",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::rcen)
      //
      .def_readonly("aminr1",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::aminr1)
      //
      .def_readonly("pavg",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::pavg)
      .def_readonly("factor",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::factor)
      //
      .def_readonly("b0", &vmecpp::Threed1GeometricAndMagneticQuantities::b0)
      //
      .def_readonly("rmax_surf",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::rmax_surf)
      .def_readonly("rmin_surf",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::rmin_surf)
      .def_readonly("zmax_surf",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::zmax_surf)
      //
      .def_readonly("bmin",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::bmin)
      .def_readonly("bmax",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::bmax)
      //
      .def_readonly("waist",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::waist)
      .def_readonly("height",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::height)
      //
      .def_readonly("betapol",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::betapol)
      .def_readonly("betatot",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::betatot)
      .def_readonly("betator",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::betator)
      .def_readonly("VolAvgB",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::VolAvgB)
      .def_readonly("IonLarmor",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::IonLarmor)
      //
      .def_readonly("jpar_perp",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::jpar_perp)
      .def_readonly("jparPS_perp",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::jparPS_perp)
      //
      .def_readonly(
          "toroidal_current",
          &vmecpp::Threed1GeometricAndMagneticQuantities::toroidal_current)
      //
      .def_readonly("rbtor",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::rbtor)
      .def_readonly("rbtor0",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::rbtor0)
      //
      .def_readonly("psi", &vmecpp::Threed1GeometricAndMagneticQuantities::psi)
      .def_readonly("ygeo",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::ygeo)
      .def_readonly("yinden",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::yinden)
      .def_readonly("yellip",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::yellip)
      .def_readonly("ytrian",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::ytrian)
      .def_readonly("yshift",
                    &vmecpp::Threed1GeometricAndMagneticQuantities::yshift)
      //
      .def_readonly(
          "loc_jpar_perp",
          &vmecpp::Threed1GeometricAndMagneticQuantities::loc_jpar_perp)
      .def_readonly(
          "loc_jparPS_perp",
          &vmecpp::Threed1GeometricAndMagneticQuantities::loc_jparPS_perp);

  py::class_<vmecpp::Threed1Volumetrics>(m, "Threed1Volumetrics")
      .def_readonly("int_p", &vmecpp::Threed1Volumetrics::int_p)
      .def_readonly("avg_p", &vmecpp::Threed1Volumetrics::avg_p)
      //
      .def_readonly("int_bpol", &vmecpp::Threed1Volumetrics::int_bpol)
      .def_readonly("avg_bpol", &vmecpp::Threed1Volumetrics::avg_bpol)
      //
      .def_readonly("int_btor", &vmecpp::Threed1Volumetrics::int_btor)
      .def_readonly("avg_btor", &vmecpp::Threed1Volumetrics::avg_btor)
      //
      .def_readonly("int_modb", &vmecpp::Threed1Volumetrics::int_modb)
      .def_readonly("avg_modb", &vmecpp::Threed1Volumetrics::avg_modb)
      //
      .def_readonly("int_ekin", &vmecpp::Threed1Volumetrics::int_ekin)
      .def_readonly("avg_ekin", &vmecpp::Threed1Volumetrics::avg_ekin);

  py::class_<vmecpp::Threed1AxisGeometry>(m, "Threed1AxisGeometry")
      .def_readonly("raxis_symm", &vmecpp::Threed1AxisGeometry::raxis_symm)
      .def_readonly("zaxis_symm", &vmecpp::Threed1AxisGeometry::zaxis_symm)
      .def_readonly("raxis_asym", &vmecpp::Threed1AxisGeometry::raxis_asym)
      .def_readonly("zaxis_asym", &vmecpp::Threed1AxisGeometry::zaxis_asym);

  py::class_<vmecpp::Threed1Betas>(m, "Threed1Betas")
      .def_readonly("betatot", &vmecpp::Threed1Betas::betatot)
      .def_readonly("betapol", &vmecpp::Threed1Betas::betapol)
      .def_readonly("betator", &vmecpp::Threed1Betas::betator)
      .def_readonly("rbtor", &vmecpp::Threed1Betas::rbtor)
      .def_readonly("betaxis", &vmecpp::Threed1Betas::betaxis)
      .def_readonly("betstr", &vmecpp::Threed1Betas::betstr);

  py::class_<vmecpp::Threed1ShafranovIntegrals>(m, "Threed1ShafranovIntegrals")
      .def_readonly("scaling_ratio",
                    &vmecpp::Threed1ShafranovIntegrals::scaling_ratio)
      //
      .def_readonly("r_lao", &vmecpp::Threed1ShafranovIntegrals::r_lao)
      .def_readonly("f_lao", &vmecpp::Threed1ShafranovIntegrals::f_lao)
      .def_readonly("f_geo", &vmecpp::Threed1ShafranovIntegrals::f_geo)
      //
      .def_readonly("smaleli", &vmecpp::Threed1ShafranovIntegrals::smaleli)
      .def_readonly("betai", &vmecpp::Threed1ShafranovIntegrals::betai)
      .def_readonly("musubi", &vmecpp::Threed1ShafranovIntegrals::musubi)
      .def_readonly("lambda", &vmecpp::Threed1ShafranovIntegrals::lambda)
      //
      .def_readonly("s11", &vmecpp::Threed1ShafranovIntegrals::s11)
      .def_readonly("s12", &vmecpp::Threed1ShafranovIntegrals::s12)
      .def_readonly("s13", &vmecpp::Threed1ShafranovIntegrals::s13)
      .def_readonly("s2", &vmecpp::Threed1ShafranovIntegrals::s2)
      .def_readonly("s3", &vmecpp::Threed1ShafranovIntegrals::s3)
      //
      .def_readonly("delta1", &vmecpp::Threed1ShafranovIntegrals::delta1)
      .def_readonly("delta2", &vmecpp::Threed1ShafranovIntegrals::delta2)
      .def_readonly("delta3", &vmecpp::Threed1ShafranovIntegrals::delta3);

  py::class_<vmecpp::WOutFileContents>(m, "WOutFileContents")
      .def(py::init<const vmecpp::WOutFileContents &>(), py::arg("wout"))
      .def(py::init())
      .def_readwrite("version_", &vmecpp::WOutFileContents::version_)
      .def_readwrite("input_extension",
                     &vmecpp::WOutFileContents::input_extension)
      //
      .def_readwrite("signgs", &vmecpp::WOutFileContents::signgs)
      //
      .def_readwrite("gamma", &vmecpp::WOutFileContents::gamma)
      //
      .def_readwrite("pcurr_type", &vmecpp::WOutFileContents::pcurr_type)
      .def_readwrite("pmass_type", &vmecpp::WOutFileContents::pmass_type)
      .def_readwrite("piota_type", &vmecpp::WOutFileContents::piota_type)
      //
      .def_readwrite("am", &vmecpp::WOutFileContents::am)
      .def_readwrite("ac", &vmecpp::WOutFileContents::ac)
      .def_readwrite("ai", &vmecpp::WOutFileContents::ai)
      //
      .def_readwrite("am_aux_s", &vmecpp::WOutFileContents::am_aux_s)
      .def_readwrite("am_aux_f", &vmecpp::WOutFileContents::am_aux_f)
      //
      .def_readwrite("ac_aux_s", &vmecpp::WOutFileContents::ac_aux_s)
      .def_readwrite("ac_aux_f", &vmecpp::WOutFileContents::ac_aux_f)
      //
      .def_readwrite("ai_aux_s", &vmecpp::WOutFileContents::ai_aux_s)
      .def_readwrite("ai_aux_f", &vmecpp::WOutFileContents::ai_aux_f)
      //
      .def_readwrite("nfp", &vmecpp::WOutFileContents::nfp)
      .def_readwrite("mpol", &vmecpp::WOutFileContents::mpol)
      .def_readwrite("ntor", &vmecpp::WOutFileContents::ntor)
      .def_readwrite("lasym", &vmecpp::WOutFileContents::lasym)
      .def_readwrite("lrfp", &vmecpp::WOutFileContents::lrfp)
      //
      .def_readwrite("ns", &vmecpp::WOutFileContents::ns)
      .def_readwrite("ftolv", &vmecpp::WOutFileContents::ftolv)
      .def_readwrite("niter", &vmecpp::WOutFileContents::niter)
      //
      .def_readwrite("lfreeb", &vmecpp::WOutFileContents::lfreeb)
      .def_readwrite("mgrid_file", &vmecpp::WOutFileContents::mgrid_file)
      .def_readwrite("nextcur", &vmecpp::WOutFileContents::nextcur)
      .def_readwrite("extcur", &vmecpp::WOutFileContents::extcur)
      .def_readwrite("mgrid_mode", &vmecpp::WOutFileContents::mgrid_mode)
      //
      .def_readwrite("wb", &vmecpp::WOutFileContents::wb)
      .def_readwrite("wp", &vmecpp::WOutFileContents::wp)
      //
      .def_readwrite("rmax_surf", &vmecpp::WOutFileContents::rmax_surf)
      .def_readwrite("rmin_surf", &vmecpp::WOutFileContents::rmin_surf)
      .def_readwrite("zmax_surf", &vmecpp::WOutFileContents::zmax_surf)
      //
      .def_readwrite("mnmax", &vmecpp::WOutFileContents::mnmax)
      .def_readwrite("mnmax_nyq", &vmecpp::WOutFileContents::mnmax_nyq)
      //
      .def_readwrite("ier_flag", &vmecpp::WOutFileContents::ier_flag)
      //
      .def_readwrite("aspect", &vmecpp::WOutFileContents::aspect)
      //
      .def_readwrite("betatotal", &vmecpp::WOutFileContents::betatotal)
      .def_readwrite("betapol", &vmecpp::WOutFileContents::betapol)
      .def_readwrite("betator", &vmecpp::WOutFileContents::betator)
      .def_readwrite("betaxis", &vmecpp::WOutFileContents::betaxis)
      //
      .def_readwrite("b0", &vmecpp::WOutFileContents::b0)
      //
      .def_readwrite("rbtor0", &vmecpp::WOutFileContents::rbtor0)
      .def_readwrite("rbtor", &vmecpp::WOutFileContents::rbtor)
      //
      .def_readwrite("IonLarmor", &vmecpp::WOutFileContents::IonLarmor)
      .def_readwrite("volavgB", &vmecpp::WOutFileContents::volavgB)
      //
      .def_readwrite("ctor", &vmecpp::WOutFileContents::ctor)
      //
      .def_readwrite("Aminor_p", &vmecpp::WOutFileContents::Aminor_p)
      .def_readwrite("Rmajor_p", &vmecpp::WOutFileContents::Rmajor_p)
      .def_readwrite("volume", &vmecpp::WOutFileContents::volume)
      //
      .def_readwrite("fsqr", &vmecpp::WOutFileContents::fsqr)
      .def_readwrite("fsqz", &vmecpp::WOutFileContents::fsqz)
      .def_readwrite("fsql", &vmecpp::WOutFileContents::fsql)
      .def_readwrite("itfsq", &vmecpp::WOutFileContents::itfsq)
      //
      .def_readwrite("iotaf", &vmecpp::WOutFileContents::iotaf)
      .def_readwrite("q_factor", &vmecpp::WOutFileContents::q_factor)
      .def_readwrite("presf", &vmecpp::WOutFileContents::presf)
      .def_readwrite("phi", &vmecpp::WOutFileContents::phi)
      .def_readwrite("phipf", &vmecpp::WOutFileContents::phipf)
      .def_readwrite("chi", &vmecpp::WOutFileContents::chi)
      .def_readwrite("chipf", &vmecpp::WOutFileContents::chipf)
      .def_readwrite("jcuru", &vmecpp::WOutFileContents::jcuru)
      .def_readwrite("jcurv", &vmecpp::WOutFileContents::jcurv)
      //
      .def_readwrite("force_residual_r",
                     &vmecpp::WOutFileContents::force_residual_r)
      .def_readwrite("force_residual_z",
                     &vmecpp::WOutFileContents::force_residual_z)
      .def_readwrite("force_residual_lambda",
                     &vmecpp::WOutFileContents::force_residual_lambda)
      .def_readwrite("fsqt", &vmecpp::WOutFileContents::fsqt)
      .def_readwrite("delbsq", &vmecpp::WOutFileContents::delbsq)
      .def_readwrite("lcfs_force", &vmecpp::WOutFileContents::lcfs_force)
      .def_readwrite("wdot", &vmecpp::WOutFileContents::wdot)
      .def_readwrite("restart_reason_timetrace",
                     &vmecpp::WOutFileContents::restart_reason_timetrace)
      //
      .def_readwrite("iotas", &vmecpp::WOutFileContents::iotas)
      .def_readwrite("mass", &vmecpp::WOutFileContents::mass)
      .def_readwrite("pres", &vmecpp::WOutFileContents::pres)
      .def_readwrite("beta_vol", &vmecpp::WOutFileContents::beta_vol)
      .def_readwrite("buco", &vmecpp::WOutFileContents::buco)
      .def_readwrite("bvco", &vmecpp::WOutFileContents::bvco)
      .def_readwrite("vp", &vmecpp::WOutFileContents::vp)
      .def_readwrite("specw", &vmecpp::WOutFileContents::specw)
      .def_readwrite("phips", &vmecpp::WOutFileContents::phips)
      .def_readwrite("over_r", &vmecpp::WOutFileContents::over_r)
      //
      .def_readwrite("jdotb", &vmecpp::WOutFileContents::jdotb)
      .def_readwrite("bdotb", &vmecpp::WOutFileContents::bdotb)
      .def_readwrite("bdotgradv", &vmecpp::WOutFileContents::bdotgradv)
      //
      .def_readwrite("DMerc", &vmecpp::WOutFileContents::DMerc)
      .def_readwrite("DShear", &vmecpp::WOutFileContents::DShear)
      .def_readwrite("DWell", &vmecpp::WOutFileContents::DWell)
      .def_readwrite("DCurr", &vmecpp::WOutFileContents::DCurr)
      .def_readwrite("DGeod", &vmecpp::WOutFileContents::DGeod)
      //
      .def_readwrite("equif", &vmecpp::WOutFileContents::equif)
      //
      .def_readwrite("curlabel", &vmecpp::WOutFileContents::curlabel)
      //
      .def_readwrite("potvac", &vmecpp::WOutFileContents::potvac)
      .def_readwrite("xmpot", &vmecpp::WOutFileContents::xmpot)
      .def_readwrite("xnpot", &vmecpp::WOutFileContents::xnpot)
      //
      .def_readwrite("xm", &vmecpp::WOutFileContents::xm)
      .def_readwrite("xn", &vmecpp::WOutFileContents::xn)
      .def_readwrite("xm_nyq", &vmecpp::WOutFileContents::xm_nyq)
      .def_readwrite("xn_nyq", &vmecpp::WOutFileContents::xn_nyq)
      //
      .def_readwrite("raxis_cc", &vmecpp::WOutFileContents::raxis_cc)
      .def_readwrite("zaxis_cs", &vmecpp::WOutFileContents::zaxis_cs)
      //
      .def_readwrite("rmnc", &vmecpp::WOutFileContents::rmnc)
      .def_readwrite("zmns", &vmecpp::WOutFileContents::zmns)
      .def_readwrite("lmns_full", &vmecpp::WOutFileContents::lmns_full)
      .def_readwrite("lmns", &vmecpp::WOutFileContents::lmns)
      .def_readwrite("gmnc", &vmecpp::WOutFileContents::gmnc)
      .def_readwrite("bmnc", &vmecpp::WOutFileContents::bmnc)
      .def_readwrite("bsubumnc", &vmecpp::WOutFileContents::bsubumnc)
      .def_readwrite("bsubvmnc", &vmecpp::WOutFileContents::bsubvmnc)
      .def_readwrite("bsubsmns", &vmecpp::WOutFileContents::bsubsmns)
      .def_readwrite("bsupumnc", &vmecpp::WOutFileContents::bsupumnc)
      .def_readwrite("bsupvmnc", &vmecpp::WOutFileContents::bsupvmnc)
      //
      .def_readwrite("currumnc", &vmecpp::WOutFileContents::currumnc)
      .def_readwrite("currvmnc", &vmecpp::WOutFileContents::currvmnc)
      //
      .def_readwrite("raxis_cs", &vmecpp::WOutFileContents::raxis_cs)
      .def_readwrite("zaxis_cc", &vmecpp::WOutFileContents::zaxis_cc)
      // non-stellarator symmetric
      .def_readwrite("rmns", &vmecpp::WOutFileContents::rmns)
      .def_readwrite("zmnc", &vmecpp::WOutFileContents::zmnc)
      .def_readwrite("lmnc_full", &vmecpp::WOutFileContents::lmnc_full)
      .def_readwrite("lmnc", &vmecpp::WOutFileContents::lmnc)
      .def_readwrite("gmns", &vmecpp::WOutFileContents::gmns)
      .def_readwrite("bmns", &vmecpp::WOutFileContents::bmns)
      .def_readwrite("bsubumns", &vmecpp::WOutFileContents::bsubumns)
      .def_readwrite("bsubvmns", &vmecpp::WOutFileContents::bsubvmns)
      .def_readwrite("bsubsmnc", &vmecpp::WOutFileContents::bsubsmnc)
      .def_readwrite("bsupumns", &vmecpp::WOutFileContents::bsupumns)
      .def_readwrite("bsupvmns", &vmecpp::WOutFileContents::bsupvmns)
      //
      .def_readwrite("currumns", &vmecpp::WOutFileContents::currumns)
      .def_readwrite("currvmns", &vmecpp::WOutFileContents::currvmns);

  py::class_<vmecpp::OutputQuantities>(m, "OutputQuantities")
      .def_readonly("jxbout", &vmecpp::OutputQuantities::jxbout)
      .def_readonly("mercier", &vmecpp::OutputQuantities::mercier)
      .def_readonly("threed1_first_table",
                    &vmecpp::OutputQuantities::threed1_first_table)
      .def_readonly("threed1_geometric_magnetic",
                    &vmecpp::OutputQuantities::threed1_geometric_magnetic)
      .def_readonly("threed1_volumetrics",
                    &vmecpp::OutputQuantities::threed1_volumetrics)
      .def_readonly("threed1_axis", &vmecpp::OutputQuantities::threed1_axis)
      .def_readonly("threed1_betas", &vmecpp::OutputQuantities::threed1_betas)
      .def_readonly("threed1_shafranov_integrals",
                    &vmecpp::OutputQuantities::threed1_shafranov_integrals)
      .def_readonly("wout", &vmecpp::OutputQuantities::wout)
      .def_readonly("indata", &vmecpp::OutputQuantities::indata)
      .def(
          "save",
          [](const vmecpp::OutputQuantities &oq,
             const std::filesystem::path &path) {
            absl::Status s = oq.Save(path);

            if (!s.ok()) {
              const std::string msg =
                  "There was an error saving OutputQuantities to file '" +
                  path.string() + "':\n" + std::string(s.message());
              throw std::runtime_error(msg);
            }
          },
          py::arg("path"))
      .def_static("load", [](const std::filesystem::path &path) {
        auto maybe_oq = vmecpp::OutputQuantities::Load(path);
        if (!maybe_oq.ok()) {
          const std::string msg =
              "There was an error loading OutputQuantities from file '" +
              path.string() + "':\n" + std::string(maybe_oq.status().message());
          throw std::runtime_error(msg);
        }
        return maybe_oq.value();
      });

  // The output-independent geometry contract. These bindings expose the
  // product-basis representation and the C++ evaluator; the differentiable
  // evaluator lives in Python (vmecpp.geometry) and uses the C++ one as an
  // independent oracle in its tests.
  py::class_<vmecpp::GeometryDimensions>(m, "GeometryDimensions")
      .def_readonly("ns", &vmecpp::GeometryDimensions::ns)
      .def_readonly("mpol", &vmecpp::GeometryDimensions::mpol)
      .def_readonly("ntor", &vmecpp::GeometryDimensions::ntor)
      .def_readonly("nfp", &vmecpp::GeometryDimensions::nfp);
  py::class_<vmecpp::GeometryCoefficients>(m, "GeometryCoefficients")
      .def_readonly("r_cc", &vmecpp::GeometryCoefficients::r_cc)
      .def_readonly("r_ss", &vmecpp::GeometryCoefficients::r_ss)
      .def_readonly("r_sc", &vmecpp::GeometryCoefficients::r_sc)
      .def_readonly("r_cs", &vmecpp::GeometryCoefficients::r_cs)
      .def_readonly("z_sc", &vmecpp::GeometryCoefficients::z_sc)
      .def_readonly("z_cs", &vmecpp::GeometryCoefficients::z_cs)
      .def_readonly("z_cc", &vmecpp::GeometryCoefficients::z_cc)
      .def_readonly("z_ss", &vmecpp::GeometryCoefficients::z_ss)
      .def_readonly("lambda_sc", &vmecpp::GeometryCoefficients::lambda_sc)
      .def_readonly("lambda_cs", &vmecpp::GeometryCoefficients::lambda_cs)
      .def_readonly("lambda_cc", &vmecpp::GeometryCoefficients::lambda_cc)
      .def_readonly("lambda_ss", &vmecpp::GeometryCoefficients::lambda_ss);
  py::class_<vmecpp::GeometryPoint>(m, "GeometryPoint")
      .def_readonly("r", &vmecpp::GeometryPoint::r)
      .def_readonly("z", &vmecpp::GeometryPoint::z)
      .def_readonly("lambda_", &vmecpp::GeometryPoint::lambda)
      .def_readonly("toroidal_flux", &vmecpp::GeometryPoint::toroidal_flux)
      .def_readonly("poloidal_flux", &vmecpp::GeometryPoint::poloidal_flux);
  py::class_<vmecpp::Geometry>(m, "Geometry")
      .def_readonly("dimensions", &vmecpp::Geometry::dimensions)
      .def_readonly("toroidal_flux", &vmecpp::Geometry::toroidal_flux)
      .def_readonly("poloidal_flux", &vmecpp::Geometry::poloidal_flux)
      .def_readonly("coefficients", &vmecpp::Geometry::coefficients)
      .def("evaluate", &vmecpp::EvaluateGeometry, py::arg("s"),
           py::arg("theta"), py::arg("zeta"));
  py::class_<vmecpp::HalfGridFields>(m, "HalfGridFields")
      .def_readonly("gsqrt", &vmecpp::HalfGridFields::gsqrt)
      .def_readonly("bsupu", &vmecpp::HalfGridFields::bsupu)
      .def_readonly("bsupv", &vmecpp::HalfGridFields::bsupv)
      .def_readonly("bsubu", &vmecpp::HalfGridFields::bsubu)
      .def_readonly("bsubv", &vmecpp::HalfGridFields::bsubv)
      .def_readonly("weight", &vmecpp::HalfGridFields::weight)
      .def_readonly("buco", &vmecpp::HalfGridFields::buco)
      .def_readonly("bvco", &vmecpp::HalfGridFields::bvco)
      .def_readonly("iota", &vmecpp::HalfGridFields::iota)
      .def_readonly("phip", &vmecpp::HalfGridFields::phip)
      .def_readonly("vp", &vmecpp::HalfGridFields::vp)
      .def_readonly("ntheta_even", &vmecpp::HalfGridFields::ntheta_even)
      .def_readonly("ntheta_eff", &vmecpp::HalfGridFields::ntheta_eff)
      .def_readonly("nzeta", &vmecpp::HalfGridFields::nzeta)
      .def_readonly("nfp", &vmecpp::HalfGridFields::nfp)
      .def_readonly("signgs", &vmecpp::HalfGridFields::signgs);
  py::class_<vmecpp::SolverState>(m, "SolverState")
      .def_readonly("iteration", &vmecpp::SolverState::iteration)
      .def_readonly("multigrid_step", &vmecpp::SolverState::multigrid_step)
      .def_readonly("ns", &vmecpp::SolverState::ns)
      .def_readonly("fsqr", &vmecpp::SolverState::fsqr)
      .def_readonly("fsqz", &vmecpp::SolverState::fsqz)
      .def_readonly("fsql", &vmecpp::SolverState::fsql)
      .def_readonly("ftol", &vmecpp::SolverState::ftol)
      .def_readonly("delt", &vmecpp::SolverState::delt)
      .def_property_readonly("restart_reason",
                             [](const vmecpp::SolverState &state) {
                               return static_cast<int>(state.restart_reason);
                             })
      .def_readonly("jacobian_resets", &vmecpp::SolverState::jacobian_resets)
      .def_readonly("vacuum_pressure_active",
                    &vmecpp::SolverState::vacuum_pressure_active)
      .def_readonly("mhd_energy", &vmecpp::SolverState::mhd_energy)
      .def_readonly("geometry", &vmecpp::SolverState::geometry)
      .def_readonly("half_grid", &vmecpp::SolverState::half_grid)
      .def_readwrite("curr_h", &vmecpp::SolverState::curr_h);
  m.def("make_geometry", [](const vmecpp::OutputQuantities &output) {
    return vmecpp::MakeGeometry(output.indata, output.vmec_internal_results,
                                vmecpp::GeometryCoefficientState::kPhysical);
  });

  py::class_<vmecpp::HotRestartState>(m, "HotRestartState")
      .def(py::init(&MakeHotRestartState), "wout"_a, "indata"_a)
      .def_readwrite("wout", &vmecpp::HotRestartState::wout)
      .def_readwrite("indata", &vmecpp::HotRestartState::indata);

  m.def(
      "run",
      [](const VmecINDATA &indata,
         std::optional<vmecpp::HotRestartState> initial_state,
         std::optional<int> max_threads, vmecpp::OutputMode verbose,
         py::object iteration_callback) -> vmecpp::OutputQuantities {
        bool was_interrupted = false;
        auto interrupt_check = [&was_interrupted]() -> bool {
          if (was_interrupted) {
            return true;
          }
          py::gil_scoped_acquire acquire;
          if (PyErr_CheckSignals() != 0) {
            was_interrupted = true;
            return true;
          }
          return false;
        };
        PythonIterationCallback iteration_hook{iteration_callback,
                                               std::nullopt};
        absl::StatusOr<vmecpp::OutputQuantities> ret;
        {
          py::gil_scoped_release release;
          ret = vmecpp::run(indata, std::move(initial_state), max_threads,
                            verbose, interrupt_check, iteration_hook.Hook());
        }
        iteration_hook.Rethrow();
        if (was_interrupted) {
          throw py::error_already_set();
        }
        return GetValueOrThrow(ret);
      },
      py::arg("indata"), py::arg("initial_state") = std::nullopt,
      py::arg("max_threads") = std::nullopt,
      py::arg("verbose") = vmecpp::OutputMode::kProgress,
      py::arg("iteration_callback") = py::none());

  py::class_<makegrid::MakegridParameters>(m, "MakegridParameters")
      .def(py::init<bool, bool, int, double, double, int, double, double, int,
                    int>(),
           "normalize_by_currents"_a, "assume_stellarator_symmetry"_a,
           "number_of_field_periods"_a, "r_grid_minimum"_a, "r_grid_maximum"_a,
           "number_of_r_grid_points"_a, "z_grid_minimum"_a, "z_grid_maximum"_a,
           "number_of_z_grid_points"_a, "number_of_phi_grid_points"_a)
      .def_static(
          "from_file",
          [](const std::filesystem::path &file) {
            auto maybe_params =
                makegrid::ImportMakegridParametersFromFile(file);
            return GetValueOrThrow(maybe_params);
          },
          py::arg("file"))
      .def_readonly("normalize_by_currents",
                    &makegrid::MakegridParameters::normalize_by_currents)
      .def_readonly("assume_stellarator_symmetry",
                    &makegrid::MakegridParameters::assume_stellarator_symmetry)
      .def_readonly("number_of_field_periods",
                    &makegrid::MakegridParameters::number_of_field_periods)
      .def_readonly("r_grid_minimum",
                    &makegrid::MakegridParameters::r_grid_minimum)
      .def_readonly("r_grid_maximum",
                    &makegrid::MakegridParameters::r_grid_maximum)
      .def_readonly("number_of_r_grid_points",
                    &makegrid::MakegridParameters::number_of_r_grid_points)
      .def_readonly("z_grid_minimum",
                    &makegrid::MakegridParameters::z_grid_minimum)
      .def_readonly("z_grid_maximum",
                    &makegrid::MakegridParameters::z_grid_maximum)
      .def_readonly("number_of_z_grid_points",
                    &makegrid::MakegridParameters::number_of_z_grid_points)
      .def_readonly("number_of_phi_grid_points",
                    &makegrid::MakegridParameters::number_of_phi_grid_points);

  py::class_<magnetics::MagneticConfiguration>(m, "MagneticConfiguration")
      .def_static(
          "from_file",
          [](const std::filesystem::path &file) {
            auto maybe_config =
                magnetics::ImportMagneticConfigurationFromCoilsFile(file);
            return GetValueOrThrow(maybe_config);
          },
          py::arg("file"));
  auto response_table =
      py::class_<makegrid::MagneticFieldResponseTable>(
          m, "MagneticFieldResponseTable")
          .def(py::init<const makegrid::MakegridParameters &,
                        const makegrid::RowMatrixXd &,
                        const makegrid::RowMatrixXd &,
                        const makegrid::RowMatrixXd &>(),
               py::arg("parameters"), py::arg("b_r"), py::arg("b_p"),
               py::arg("b_z"))
          .def_readonly("parameters",
                        &makegrid::MagneticFieldResponseTable::parameters);
  DefEigenProperty(response_table, "b_r",
                   &makegrid::MagneticFieldResponseTable::b_r);
  DefEigenProperty(response_table, "b_p",
                   &makegrid::MagneticFieldResponseTable::b_p);
  DefEigenProperty(response_table, "b_z",
                   &makegrid::MagneticFieldResponseTable::b_z);

  m.def(
      "compute_magnetic_field_response_table",
      [](const makegrid::MakegridParameters &mgrid_params,
         const magnetics::MagneticConfiguration &magnetic_configuration) {
        auto ret = makegrid::ComputeMagneticFieldResponseTable(
            mgrid_params, magnetic_configuration);
        return GetValueOrThrow(ret);
      },
      py::arg("makegrid_parameters"), py::arg("magnetic_configuration"));

  m.def(
      "write_makegrid_netcdf_file",
      [](const std::string &out_file,
         const makegrid::MakegridParameters &mgrid_params,
         const magnetics::MagneticConfiguration &magnetic_configuration,
         py::object progress) {
        // progress(stage, circuits_done, number_of_circuits) with stage "B"
        // (magnetic field) or "A" (vector potential).
        auto callback = [&progress](const char *stage) {
          return makegrid::ProgressCallback(
              [&progress, stage](int done, int total) {
                if (!progress.is_none()) progress(stage, done, total);
              });
        };
        auto maybe_currents =
            magnetics::GetCircuitCurrents(magnetic_configuration);
        Eigen::VectorXd currents = GetValueOrThrow(maybe_currents);
        auto maybe_table = makegrid::ComputeMagneticFieldResponseTable(
            mgrid_params, magnetic_configuration, callback("B"));
        auto table = GetValueOrThrow(maybe_table);
        auto maybe_vector_potential = makegrid::ComputeVectorPotentialCache(
            mgrid_params, magnetic_configuration, callback("A"));
        auto vector_potential = GetValueOrThrow(maybe_vector_potential);
        absl::Status status = makegrid::WriteMakegridNetCDFFile(
            out_file, mgrid_params, currents, table, vector_potential);
        if (!status.ok()) {
          throw std::runtime_error(std::string(status.message()));
        }
      },
      py::arg("out_file"), py::arg("makegrid_parameters"),
      py::arg("magnetic_configuration"), py::arg("progress") = py::none());

  m.def(
      "run",
      [](const VmecINDATA &indata,
         const makegrid::MagneticFieldResponseTable &magnetic_response_table,
         std::optional<vmecpp::HotRestartState> initial_state,
         std::optional<int> max_threads, vmecpp::OutputMode verbose,
         py::object iteration_callback) {
        bool was_interrupted = false;
        auto interrupt_check = [&was_interrupted]() -> bool {
          if (was_interrupted) return true;
          py::gil_scoped_acquire acquire;
          if (PyErr_CheckSignals() != 0) {
            was_interrupted = true;
            return true;
          }
          return false;
        };
        PythonIterationCallback iteration_hook{iteration_callback,
                                               std::nullopt};
        absl::StatusOr<vmecpp::OutputQuantities> ret;
        {
          py::gil_scoped_release release;
          ret = vmecpp::run(indata, magnetic_response_table,
                            std::move(initial_state), max_threads, verbose,
                            interrupt_check, iteration_hook.Hook());
        }
        iteration_hook.Rethrow();
        if (was_interrupted) {
          throw py::error_already_set();
        }
        return GetValueOrThrow(ret);
      },
      py::arg("indata"), py::arg("magnetic_response_table"),
      py::arg("initial_state") = std::nullopt,
      py::arg("max_threads") = std::nullopt,
      py::arg("verbose") = vmecpp::OutputMode::kProgress,
      py::arg("iteration_callback") = py::none());

  m.def(
      "run",
      [](const VmecINDATA &indata, py::function magnetic_field,
         std::optional<vmecpp::HotRestartState> initial_state,
         std::optional<int> max_threads, vmecpp::OutputMode verbose,
         py::object iteration_callback) {
        bool was_interrupted = false;
        auto interrupt_check = [&was_interrupted]() -> bool {
          if (was_interrupted) return true;
          py::gil_scoped_acquire acquire;
          if (PyErr_CheckSignals() != 0) {
            was_interrupted = true;
            return true;
          }
          return false;
        };
        PythonIterationCallback iteration_hook{iteration_callback,
                                               std::nullopt};
        PythonMagneticField field{magnetic_field, std::nullopt};
        absl::StatusOr<vmecpp::OutputQuantities> ret;
        {
          py::gil_scoped_release release;
          ret = vmecpp::run(indata, field.Function(), std::move(initial_state),
                            max_threads, verbose, interrupt_check,
                            iteration_hook.Hook());
        }
        field.Rethrow();
        iteration_hook.Rethrow();
        if (was_interrupted) {
          throw py::error_already_set();
        }
        return GetValueOrThrow(ret);
      },
      py::arg("indata"), py::arg("magnetic_field"),
      py::arg("initial_state") = std::nullopt,
      py::arg("max_threads") = std::nullopt,
      py::arg("verbose") = vmecpp::OutputMode::kProgress,
      py::arg("iteration_callback") = py::none());

  // Single-resolution iteration model: exposes the forward model and the
  // time-step / restart primitives so the equilibrium iteration can be driven
  // from Python (see vmecpp._iteration).
  // The calls that do the work release the GIL. Models on separate Python
  // threads then run them concurrently.
  py::class_<VmecModel>(m, "VmecModel")
      .def_static("create", &VmecModel::Create, py::arg("indata"),
                  py::arg("ns"), py::arg("initial_state") = std::nullopt,
                  py::call_guard<py::gil_scoped_release>())
      .def_static("create", &VmecModel::CreateWithResponseTable,
                  py::arg("indata"), py::arg("ns"),
                  py::arg("magnetic_response_table"),
                  py::arg("initial_state") = std::nullopt,
                  py::call_guard<py::gil_scoped_release>())
      .def_static("create", &VmecModel::CreateWithMagneticField,
                  py::arg("indata"), py::arg("ns"), py::arg("magnetic_field"),
                  py::arg("initial_state") = std::nullopt)
      .def("activate_free_boundary", &VmecModel::ActivateFreeBoundary)
      .def("set_magnetic_field_response", &VmecModel::SetMagneticFieldResponse,
           py::arg("magnetic_response_table"), py::arg("extcur"),
           py::call_guard<py::gil_scoped_release>())
      .def("set_magnetic_field", &VmecModel::SetMagneticField,
           py::arg("magnetic_field"))
      .def(
          "evaluate",
          [](VmecModel &self, int iter1, int iter2, bool precondition,
             bool always_fix_m1_gauge) {
            self.ClearMagneticFieldError();
            std::exception_ptr error = nullptr;
            {
              py::gil_scoped_release release;
              try {
                self.Evaluate(iter1, iter2, precondition, always_fix_m1_gauge);
              } catch (...) {
                error = std::current_exception();
              }
            }
            self.RethrowMagneticFieldError();
            if (error) {
              std::rethrow_exception(error);
            }
          },
          py::arg("iter1"), py::arg("iter2"), py::arg("precondition") = true,
          py::arg("always_fix_m1_gauge") = true)
      .def(
          "evaluate_vacuum_force",
          [](VmecModel &self, bool always_fix_m1_gauge) {
            self.ClearMagneticFieldError();
            Eigen::VectorXd out;
            std::exception_ptr error = nullptr;
            {
              py::gil_scoped_release release;
              try {
                out = self.EvaluateVacuumForce(always_fix_m1_gauge);
              } catch (...) {
                error = std::current_exception();
              }
            }
            self.RethrowMagneticFieldError();
            if (error) {
              std::rethrow_exception(error);
            }
            return out;
          },
          py::arg("always_fix_m1_gauge") = true)
      .def_property_readonly("need_restart", &VmecModel::need_restart)
      .def_property_readonly("have_to_flip_theta",
                             &VmecModel::have_to_flip_theta)
      .def("perform_time_step", &VmecModel::PerformTimeStep,
           py::arg("velocity_scale"), py::arg("conjugation_parameter"),
           py::arg("time_step"))
      .def("save_backup", &VmecModel::SaveBackup)
      .def("save_evaluated_backup", &VmecModel::SaveEvaluatedBackup)
      .def("restore_backup", &VmecModel::RestoreBackup)
      .def("zero_velocity", &VmecModel::ZeroVelocity)
      .def("reset_to_initial_guess", &VmecModel::ResetToInitialGuess)
      .def("recompute_axis", &VmecModel::RecomputeAxis)
      .def("reinitialize", &VmecModel::Reinitialize)
      .def("refine_to", &VmecModel::RefineTo, py::arg("new_ns"),
           py::arg("interpolation") = py::none())
      .def("solve",
           [](VmecModel &self) {
             self.ClearMagneticFieldError();
             std::exception_ptr error = nullptr;
             {
               py::gil_scoped_release release;
               try {
                 self.Solve();
               } catch (...) {
                 error = std::current_exception();
               }
             }
             self.RethrowMagneticFieldError();
             if (error) {
               std::rethrow_exception(error);
             }
           })
      .def_property_readonly(
          "always_fix_m1_gauge", &VmecModel::always_fix_m1_gauge,
          "indata.always_fix_m1_gauge: zero the m=1 gauge force from the first "
          "iteration of solve() and set the gauge from the boundary in "
          "create() and refine_to(). The converged gauge then equals the "
          "boundary gauge scaled by sqrt(s), independent of the iteration and "
          "multigrid history, and the exact Hessian-vector products with "
          "always_fix_m1_gauge=True are the Jacobian of the iterated system.")
      .def("get_state", &VmecModel::GetState)
      .def("set_state", &VmecModel::SetState, py::arg("state"))
      .def("get_forces", &VmecModel::GetForces)
      .def("get_geometry", &VmecModel::GetGeometry,
           py::call_guard<py::gil_scoped_release>())
      .def("geometry_state_vjp", &VmecModel::GeometryStateVjp,
           py::arg("coefficient_bar"),
           py::arg("poloidal_flux_bar") = Eigen::VectorXd())
      .def("geometry_state_jvp", &VmecModel::GeometryStateJvp,
           py::arg("state_dot"))
      .def("apply_preconditioner", &VmecModel::ApplyPreconditioner,
           py::arg("v"))
      .def("hessian_vector_product", &VmecModel::HessianVectorProduct,
           py::arg("v"), py::arg("eps_rel") = 1e-7,
           py::call_guard<py::gil_scoped_release>())
#ifdef VMECPP_ENABLE_ENZYME
      // Both directions are required: the reverse adjoint needs H^T, and
      // deflating the augmented Hessian's structural null space needs both a
      // row and a column probe.
      .def("exact_hessian_vector_product",
           &VmecModel::ExactHessianVectorProduct, py::arg("v"),
           py::arg("always_fix_m1_gauge") = true,
           py::call_guard<py::gil_scoped_release>())
      .def("exact_hessian_vector_product_transpose",
           &VmecModel::ExactHessianVectorProductTranspose, py::arg("w"),
           py::arg("always_fix_m1_gauge") = true)
      .def("chip_state_vjp", &VmecModel::ChipStateVjp, py::arg("chip_bar"),
           py::call_guard<py::gil_scoped_release>())
      .def("chip_state_jvp", &VmecModel::ChipStateJvp, py::arg("v"),
           py::call_guard<py::gil_scoped_release>())
      .def("profile_vjp", &VmecModel::ProfileVjp, py::arg("force_bar"),
           py::arg("poloidal_flux_bar"))
      .def("profile_jvp", &VmecModel::ProfileJvp, py::arg("pres_dot"),
           py::arg("iota_dot"), py::arg("curr_dot"))
#endif  // VMECPP_ENABLE_ENZYME
      .def_property_readonly("force_eval_count", &VmecModel::force_eval_count)
      .def("reset_force_eval_count", &VmecModel::reset_force_eval_count)
      .def_property_readonly("fsqr", &VmecModel::fsqr)
      .def_property_readonly("fsqz", &VmecModel::fsqz)
      .def_property_readonly("fsql", &VmecModel::fsql)
      .def_property_readonly("fsqr1", &VmecModel::fsqr1)
      .def_property_readonly("fsqz1", &VmecModel::fsqz1)
      .def_property_readonly("fsql1", &VmecModel::fsql1)
      .def_property_readonly("mhd_energy", &VmecModel::mhd_energy)
      .def_property("restart_reason", &VmecModel::restart_reason,
                    &VmecModel::set_restart_reason)
      .def_property_readonly("status", &VmecModel::status)
      .def_property_readonly("ftolv", &VmecModel::ftolv)
      .def_property_readonly("niterv", &VmecModel::niterv)
      .def_property_readonly("delt", &VmecModel::delt)
      .def_property_readonly("iteration_style", &VmecModel::iteration_style)
      .def_property_readonly("ns", &VmecModel::ns)
      .def_property_readonly("mpol", &VmecModel::mpol)
      .def_property_readonly("ntor", &VmecModel::ntor)
      .def_property_readonly("mpol_geometry", &VmecModel::mpol_geometry)
      .def_property_readonly("ntor_geometry", &VmecModel::ntor_geometry)
      .def_property_readonly("lthreed", &VmecModel::lthreed)
      .def_property_readonly("lasym", &VmecModel::lasym)
      .def_property_readonly("has_exact_force_jacobian",
                             &VmecModel::has_exact_force_jacobian)
      .def_property_readonly("force_residual_r", &VmecModel::force_residual_r)
      .def_property_readonly("force_residual_z", &VmecModel::force_residual_z)
      .def_property_readonly("force_residual_lambda",
                             &VmecModel::force_residual_lambda)
      .def_property_readonly("restart_reasons", &VmecModel::restart_reasons)
      .def_property_readonly("ijacob", &VmecModel::ijacob)
      .def_property_readonly("raxis_c", &VmecModel::raxis_c)
      .def_property_readonly("chip_h", &VmecModel::chip_h)
      .def_static("openmp_enabled", &VmecModel::openmp_enabled);

  py::class_<BlockTridiagonalFactors>(m, "BlockTridiagonalFactors")
      .def(py::init<std::vector<Eigen::MatrixXd>, std::vector<Eigen::VectorXi>,
                    std::vector<Eigen::MatrixXd>, std::vector<Eigen::MatrixXd>,
                    std::vector<Eigen::VectorXi>>(),
           py::arg("lu"), py::arg("piv"), py::arg("lower"), py::arg("upper"),
           py::arg("members"))
      .def("solve_vector", &BlockTridiagonalFactors::SolveVector,
           py::arg("rhs"), py::call_guard<py::gil_scoped_release>());

  m.def("assemble_block_tridiagonal", &AssembleBlockTridiagonalOnModels,
        py::arg("models"), py::arg("state_size"), py::arg("group_offsets"),
        py::arg("group_indices"), py::arg("row_offsets"), py::arg("row_gather"),
        py::arg("row_targets"), py::arg("blocks_flat"), py::arg("exact"),
        py::arg("eps_rel"));

  m.def("force_products_on_models", &ForceProductsOnModels, py::arg("models"),
        py::arg("vectors"), py::arg("exact"), py::arg("eps_rel"),
        py::call_guard<py::gil_scoped_release>());

  m.def("evaluate_on_models", &EvaluateOnModels, py::arg("models"),
        py::arg("state"), py::arg("precondition"),
        py::call_guard<py::gil_scoped_release>());

  m.def("vacuum_forces_on_models", &VacuumForcesOnModels, py::arg("models"),
        py::arg("states"), py::arg("always_fix_m1_gauge") = true);

  m.def("vacuum_forces_for_models", &VacuumForcesForModels, py::arg("models"),
        py::arg("state"), py::arg("always_fix_m1_gauge") = true);
}  // NOLINT(readability/fn_size)
