// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#ifndef VMECPP_VMEC_VMEC_VMEC_H_
#define VMECPP_VMEC_VMEC_VMEC_H_

#include <atomic>
#include <climits>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "vmecpp/common/makegrid_lib/makegrid_lib.h"
#include "vmecpp/common/sizes/sizes.h"
#include "vmecpp/common/util/util.h"
#include "vmecpp/common/vmec_indata/vmec_indata.h"
#include "vmecpp/free_boundary/external_magnetic_field/external_magnetic_field.h"
#include "vmecpp/free_boundary/free_boundary_base/free_boundary_base.h"
#include "vmecpp/free_boundary/mgrid_provider/mgrid_provider.h"
#include "vmecpp/free_boundary/nestor/nestor.h"
#include "vmecpp/free_boundary/tangential_partitioning/tangential_partitioning.h"
#include "vmecpp/vmec/boundaries/boundaries.h"
#include "vmecpp/vmec/fourier_forces/fourier_forces.h"
#include "vmecpp/vmec/fourier_geometry/fourier_geometry.h"
#include "vmecpp/vmec/fourier_velocity/fourier_velocity.h"
#include "vmecpp/vmec/geometry/geometry.h"
#include "vmecpp/vmec/handover_storage/handover_storage.h"
#include "vmecpp/vmec/ideal_mhd_model/ideal_mhd_model.h"
#include "vmecpp/vmec/iteration_logger/iteration_logger.h"
#include "vmecpp/vmec/output_quantities/output_quantities.h"
#include "vmecpp/vmec/radial_partitioning/radial_partitioning.h"
#include "vmecpp/vmec/radial_profiles/radial_profiles.h"
#include "vmecpp/vmec/vmec_constants/vmec_constants.h"

namespace vmecpp {

// Payload type URL attached to the InvalidArgument status returned when the
// hot restart state does not match the indata.
inline constexpr char kHotRestartMismatchPayload[] =
    "vmecpp/hot_restart_mismatch";

enum class MultigridInterpolationScheme : std::uint8_t {
  // 2-point linear interpolation in s (VMEC 8.52 behavior)
  kLinear,
  // 4-point Lagrange interpolation in s
  kCubic,
  // 4-point Lagrange interpolation in rho = sqrt(s), the natural radial
  // variable near the magnetic axis
  kCubicRho,
};

// The state we need to hot-restart a VMEC++ run.
struct HotRestartState {
  WOutFileContents wout;
  VmecINDATA indata;

  HotRestartState(WOutFileContents wout, VmecINDATA indata)
      : wout(std::move(wout)), indata(std::move(indata)) {}

  explicit HotRestartState(const OutputQuantities& output_quantities)
      : wout(output_quantities.wout), indata(output_quantities.indata) {}

  explicit HotRestartState(OutputQuantities&& output_quantities)
      : wout(std::move(output_quantities.wout)),
        indata(std::move(output_quantities.indata)) {}
};

// Callback that returns true if execution should be interrupted (e.g., Ctrl+C).
// Called periodically from the iteration loop.
using InterruptCallback = std::function<bool()>;

// The fields of a force evaluation on the half grid, at the angles
// theta_l = 2 pi l / ntheta_even, l < ntheta_eff, and
// zeta_k = 2 pi k / (nfp nzeta), k < nzeta. Without lasym the poloidal points
// cover [0, pi], and a field on the rest of a surface follows from
// f(theta, zeta) = f(-theta, -zeta).
struct HalfGridFields {
  // [ns - 1, nzeta * ntheta_eff], each row zeta-major: the Jacobian sqrt(g),
  // whose sign is signgs, and the contravariant and covariant components of B
  RowMatrixXd gsqrt;
  RowMatrixXd bsupu;
  RowMatrixXd bsupv;
  RowMatrixXd bsubu;
  RowMatrixXd bsubv;
  // [ntheta_eff] weight of each point in an angle average,
  // <f> = sum_{k,l} weight_l f_kl
  Eigen::VectorXd weight;
  // [ns - 1] the half-grid profiles of the wout file: buco = <B_theta>,
  // bvco = <B_zeta>, iotas, phips and vp = signgs <sqrt(g)>
  Eigen::VectorXd buco;
  Eigen::VectorXd bvco;
  Eigen::VectorXd iota;
  Eigen::VectorXd phip;
  Eigen::VectorXd vp;
  int ntheta_even = 0;
  int ntheta_eff = 0;
  int nzeta = 0;
  int nfp = 0;
  int signgs = 0;
};

struct SolverState;

namespace detail {

// The lazily materialized payload of a SolverState. The generators read the
// live Vmec buffers and are valid only on the thread that runs
// NotifyIterationCallback; finalizing the payload before that callback returns
// is what makes a stashed SolverState safe to read after the run.
struct LazySolverState {
  using GeometryGenerator = std::function<Geometry()>;
  using HalfGridGenerator = std::function<HalfGridFields()>;

  LazySolverState(GeometryGenerator geometry_generator,
                  HalfGridGenerator half_grid_generator)
      : geometry_generator(std::move(geometry_generator)),
        half_grid_generator(std::move(half_grid_generator)) {}

  const Geometry& MaterializeGeometry() {
    if (!geometry) {
      if (!geometry_generator) {
        throw std::runtime_error(
            "SolverState.geometry is no longer available: the solver has moved "
            "on. Stash the state during the iteration callback to keep it.");
      }
      geometry = geometry_generator();
      geometry_generator = nullptr;
    }
    return *geometry;
  }

  const HalfGridFields& MaterializeHalfGrid() {
    if (!half_grid) {
      if (!half_grid_generator) {
        throw std::runtime_error(
            "SolverState.half_grid is no longer available: the solver has "
            "moved on. Stash the state during the iteration callback to keep "
            "it.");
      }
      half_grid = half_grid_generator();
      half_grid_generator = nullptr;
    }
    return *half_grid;
  }

  bool has_geometry() const { return geometry.has_value(); }
  bool has_half_grid() const { return half_grid.has_value(); }

  // Materialize everything that has not been requested yet, then release the
  // generators. This is what keeps a state stored by the callback valid after
  // Vmec::run has moved its live buffers on.
  void Freeze() {
    if (!geometry && geometry_generator) {
      geometry = geometry_generator();
    }
    if (!half_grid && half_grid_generator) {
      half_grid = half_grid_generator();
    }
    geometry_generator = nullptr;
    half_grid_generator = nullptr;
  }

  // Release the generators without computing the payload. A later request for
  // an unmaterialized field throws instead of reading moved solver buffers.
  void Detach() noexcept {
    geometry_generator = nullptr;
    half_grid_generator = nullptr;
  }

  GeometryGenerator geometry_generator;
  HalfGridGenerator half_grid_generator;
  std::optional<Geometry> geometry;
  std::optional<HalfGridFields> half_grid;
  // Set by the Python hook once it has applied its refcount-based Freeze/Detach
  // decision. NotifyIterationCallback's exit guard freezes any payload that is
  // still unhandled.
  bool exit_handled = false;
  // The shared_ptr that owns this state, so the Python hook can cast the exact
  // C++ instance without copying it.
  std::weak_ptr<SolverState> owner;
};

}  // namespace detail

// The state of the solver after the force iteration that just completed,
// handed to an IterationCallback by the master thread while the other threads
// wait.
struct SolverState {
  // User-declared constructors make SolverState a non-aggregate; assign its
  // fields instead of using aggregate initialization.
  SolverState() = default;

  // A copy is an eager value snapshot: materialize a lazy payload and leave the
  // copy without generators, so it does not retain the live Vmec buffers.
  SolverState(const SolverState& other) { *this = other; }
  SolverState(SolverState&&) = default;

  SolverState& operator=(const SolverState& other) {
    if (this == &other) {
      return *this;
    }
    iteration = other.iteration;
    multigrid_step = other.multigrid_step;
    ns = other.ns;
    fsqr = other.fsqr;
    fsqz = other.fsqz;
    fsql = other.fsql;
    ftol = other.ftol;
    delt = other.delt;
    restart_reason = other.restart_reason;
    jacobian_resets = other.jacobian_resets;
    vacuum_pressure_active = other.vacuum_pressure_active;
    mhd_energy = other.mhd_energy;
    geometry = other.MaterializedGeometry();
    half_grid = other.MaterializedHalfGrid();
    curr_h = other.curr_h;
    lazy_ = nullptr;
    return *this;
  }

  SolverState& operator=(SolverState&&) = default;

  // iteration counter of the current multigrid stage, as printed
  int iteration;
  // index into ns_array of the current stage; -1 for the inserted ns = 3 stage
  int multigrid_step;
  int ns;
  // invariant force residuals of R, Z and lambda, the ones tested against ftol
  double fsqr;
  double fsqz;
  double fsql;
  double ftol;
  // current time step
  double delt;
  // RestartReason of this iteration; NO_RESTART unless the state was reverted
  // to the last backup
  RestartReason restart_reason;
  // Jacobian resets so far in this stage
  int jacobian_resets;
  // whether the vacuum pressure is part of the force balance yet
  bool vacuum_pressure_active;
  // MHD energy of the state
  double mhd_energy;
  // R, Z and lambda coefficients of the state, as MakeGeometry lays them out.
  // For a lazily materialized state this field is only synchronized when the
  // state is copied; use MaterializedGeometry() to read the cached payload.
  Geometry geometry;
  // the fields of the force evaluation of this iteration, which the time step
  // that followed it has moved geometry away from, except on the iteration
  // that converges. Like geometry, read it through MaterializedHalfGrid().
  HalfGridFields half_grid;
  // [ns - 1] with ncurr = 1, the enclosed toroidal current that the force
  // evaluations prescribe, in the units of buco: each evaluation solves for
  // chi' so that buco equals it. Empty with ncurr = 0.
  Eigen::VectorXd curr_h;

  void SetLazyState(std::shared_ptr<detail::LazySolverState> lazy) {
    lazy_ = std::move(lazy);
  }

  // The lazy payload, or nullptr for an eager state. The solver and the Python
  // hook hold their own shared_ptr across the callback, so finalization does
  // not depend on this SolverState still owning the payload.
  const std::shared_ptr<detail::LazySolverState>& LazyState() const {
    return lazy_;
  }

  std::shared_ptr<SolverState> SharedOwner() const {
    return lazy_ ? lazy_->owner.lock() : nullptr;
  }

  const Geometry& MaterializedGeometry() const {
    return lazy_ ? lazy_->MaterializeGeometry() : geometry;
  }

  const HalfGridFields& MaterializedHalfGrid() const {
    return lazy_ ? lazy_->MaterializeHalfGrid() : half_grid;
  }

  bool has_geometry() const { return lazy_ ? lazy_->has_geometry() : true; }
  bool has_half_grid() const { return lazy_ ? lazy_->has_half_grid() : true; }

 private:
  // Created and finalized on the iteration-callback thread; no other thread
  // touches it.
  std::shared_ptr<detail::LazySolverState> lazy_;
};

// Called once per force iteration; return false to stop the run, which then
// returns the output quantities of the state reached. The callback may change
// the values of state.curr_h, and the force evaluations prescribe the changed
// current from the next iteration to the end of the multigrid step.
using IterationCallback = std::function<bool(SolverState&)>;

// This is the preferred way to run VMEC++.
absl::StatusOr<OutputQuantities> run(
    const VmecINDATA& indata,
    std::optional<HotRestartState> initial_state = std::nullopt,
    std::optional<int> max_threads = std::nullopt,
    OutputMode verbose = OutputMode::kLegacy,
    InterruptCallback interrupt_callback = nullptr,
    IterationCallback iteration_callback = nullptr,
    bool lazy_iteration_state = false);

// This overload enables free-boundary runs with an in-memory mgrid file.
// The mgrid_file entry in `indata` will be ignored.
// This is useful e.g. to perform free-boundary hot-restarted runs where
// the coil geometry can be modified in-memory.
absl::StatusOr<OutputQuantities> run(
    const VmecINDATA& indata,
    const makegrid::MagneticFieldResponseTable& magnetic_response_table,
    std::optional<HotRestartState> initial_state = std::nullopt,
    std::optional<int> max_threads = std::nullopt,
    OutputMode verbose = OutputMode::kLegacy,
    InterruptCallback interrupt_callback = nullptr,
    IterationCallback iteration_callback = nullptr,
    bool lazy_iteration_state = false);

// This overload enables free-boundary runs with an external magnetic field
// given as a function of position; mgrid_file and extcur in `indata` are
// ignored.
absl::StatusOr<OutputQuantities> run(
    const VmecINDATA& indata, MagneticFieldFunction magnetic_field,
    std::optional<HotRestartState> initial_state = std::nullopt,
    std::optional<int> max_threads = std::nullopt,
    OutputMode verbose = OutputMode::kLegacy,
    InterruptCallback interrupt_callback = nullptr,
    IterationCallback iteration_callback = nullptr,
    bool lazy_iteration_state = false);

class Vmec {
 public:
  // Prefer using the FromIndata factory method, which handles both fixed-
  // and free-boundary initialization with proper error handling.
  // This constructor is public for use in external test code.
  explicit Vmec(const VmecINDATA& indata,
                std::optional<int> max_threads = std::nullopt,
                OutputMode verbose = OutputMode::kLegacy,
                InterruptCallback interrupt_callback = nullptr,
                IterationCallback iteration_callback = nullptr,
                bool lazy_iteration_state = false);

  // Vmec must not be moved or copied because members (t_, b_, h_) store
  // raw pointers to sibling members (s_, t_). Moving would leave those
  // pointers dangling.
  Vmec(const Vmec&) = delete;
  Vmec& operator=(const Vmec&) = delete;
  Vmec(Vmec&&) = delete;
  Vmec& operator=(Vmec&&) = delete;

  // sign of Jacobian between cylindrical and flux coordinates
  // This is called `signgs` in Fortran VMEC.
  static constexpr int kSignOfJacobian = -1;

  // scaling factor for blending between two different ways to compute B^zeta
  static constexpr double kPDamp = 0.05;

  // Factory method for creating a Vmec instance.
  // Handles mgrid loading for free-boundary runs with proper error handling.
  // Returns a unique_ptr because Vmec is non-movable.
  static absl::StatusOr<std::unique_ptr<Vmec>> FromIndata(
      const VmecINDATA& indata,
      const makegrid::MagneticFieldResponseTable* magnetic_response_table =
          nullptr,
      std::optional<int> max_threads = std::nullopt,
      OutputMode verbose = OutputMode::kLegacy,
      InterruptCallback interrupt_callback = nullptr,
      IterationCallback iteration_callback = nullptr,
      bool lazy_iteration_state = false);

  // Factory method for a free-boundary run whose external magnetic field is
  // `magnetic_field` instead of an mgrid.
  static absl::StatusOr<std::unique_ptr<Vmec>> FromIndata(
      const VmecINDATA& indata, MagneticFieldFunction magnetic_field,
      std::optional<int> max_threads = std::nullopt,
      OutputMode verbose = OutputMode::kLegacy,
      InterruptCallback interrupt_callback = nullptr,
      IterationCallback iteration_callback = nullptr,
      bool lazy_iteration_state = false);

  // checkpoint_multi_grid_step selects which entry of ns_array the checkpoints
  // taken in InitializeRadial fire on, counting from 1. Without it those
  // checkpoints always stop the run in the first multi-grid step, which leaves
  // the setup of every later step unreachable.
  absl::StatusOr<bool> run(
      const VmecCheckpoint& checkpoint = VmecCheckpoint::NONE,
      int iterations_before_checkpointing = INT_MAX,
      int maximum_multi_grid_step = 500,
      std::optional<HotRestartState> initial_state = std::nullopt,
      int checkpoint_multi_grid_step = 1);

  // -------------------

  // Size the free-boundary vacuum team (vac_num_threads_) to the threads the
  // runtime grants next to the radial team of num_threads_ threads, and build
  // the vacuum solvers (fb_vac_/tp_vac_) when that size changes. Call only
  // when lfreeb is set, after num_threads_ is set for the multigrid step and
  // magnetic_field_ has been set. The solvers are ns-independent and persist
  // across multigrid steps.
  void SetupVacuumSolvers();

  // is_checkpoint_step says whether the multi-grid step being initialized is
  // the one the caller asked to checkpoint in.
  absl::StatusOr<bool> InitializeRadial(
      VmecCheckpoint checkpoint, int maximum_iterations, int nsval, int ns_old,
      double& m_delt0,
      const std::optional<HotRestartState>& initial_state = std::nullopt,
      std::optional<MultigridInterpolationScheme> interpolation_scheme =
          std::nullopt,
      bool is_checkpoint_step = true);
  absl::StatusOr<bool> SolveEquilibrium(VmecCheckpoint checkpoint,
                                        int maximum_iterations);
  // backup_evaluated_state: on a store, back up last_evaluated_x_ instead of
  // decomposed_x_ (already advanced by PerformTimeStep).
  void RestartIteration(double& m_delt0r, int thread_id,
                        bool backup_evaluated_state = false);
  absl::StatusOr<bool> Evolve(VmecCheckpoint checkpoint, int maximum_iterations,
                              double time_step, int thread_id,
                              bool& m_liter_flag);
  void Printout(double delt0r, int thread_id, int iter2);
  absl::StatusOr<bool> UpdateForwardModel(VmecCheckpoint checkpoint,
                                          int maximum_iterations,
                                          int thread_id);
  // Evaluate the model at the current state as the next iteration would,
  // without advancing the state.
  absl::Status EvaluateFinalState();
  void PerformTimeStep(double fac, double b1, double time_step, int thread_id);
  void InterpolateToNextMultigridStep(
      int ns_new, int ns_old,
      const std::vector<std::unique_ptr<RadialProfiles>>& p,
      const std::vector<std::unique_ptr<RadialPartitioning>>& r_new,
      const std::vector<std::unique_ptr<RadialPartitioning>>& r_old,
      std::vector<std::unique_ptr<FourierGeometry>>& m_x_new,
      std::vector<std::unique_ptr<FourierGeometry>>& m_x_old,
      std::optional<MultigridInterpolationScheme> interpolation_scheme =
          std::nullopt);
  // -------------------

  bool updateFwdModel(IdealMhdModel& m_m, FourierGeometry& m_decomposed_x,
                      FourierGeometry& m_physical_x, HandoverStorage& m_h,
                      FourierForces& m_decomposed_f,
                      FourierForces& m_physical_f, const RadialPartitioning& r,
                      FlowControl& m_fc, int thread_id,
                      const VmecCheckpoint& checkpoint = VmecCheckpoint::NONE,
                      int maximum_iterations = INT_MAX);

  void evolve(const RadialPartitioning& r, FourierGeometry& m_decomposed_x,
              FourierVelocity& m_decomposed_v,
              const FourierForces& decomposed_f, const FlowControl& fc);

  void performTimeStep(const Sizes& s, const FlowControl& fc,
                       const RadialPartitioning& r, double velocityScale,
                       double conjugationParameter, double time_step,
                       FourierGeometry& m_decomposed_x,
                       FourierVelocity& m_decomposed_v,
                       const FourierForces& decomposed_f,
                       HandoverStorage& m_h_) const;

  int get_ivac() const { return static_cast<int>(vacuum_pressure_state_); }
  int get_num_eqsolve_retries() const { return num_eqsolve_retries_; }
  VmecStatus get_status() const { return status_; }
  int get_iter1() const { return iter1_; }
  int get_iter2() const { return iter2_; }
  int get_last_preconditioner_update() const {
    return last_preconditioner_update_;
  }
  int get_last_full_update_nestor() const { return last_full_update_nestor_; }
  int get_jacob_off() { return jacob_off_; }
  // -------------------

  VmecINDATA indata_;
  Sizes s_;
  // Fourier cutoffs and field periods of the vacuum potential on the plasma's
  // tangential grid
  Sizes vacuum_s_;
  FourierBasisFastPoloidal t_;
  Boundaries b_;
  VmecConstants constants_;
  HandoverStorage h_;
  FlowControl fc_;
  // Zero the m=1 gauge force (FourierForces::zeroZForceForM1) from the first
  // iteration instead of only once fsqz < 1e-6, and set the gauge from the
  // boundary in InitializeRadial. The converged gauge then equals the
  // boundary gauge scaled by sqrt(s) on every surface, independent of the
  // iteration and multigrid history, and the fixed-gauge force Jacobian is
  // the linearization of the iterated system.
  bool always_fix_m1_gauge_ = false;
  MGridProvider mgrid_;
  // external magnetic field of a free-boundary run; mgrid_ interpolation
  // unless given to FromIndata
  MagneticFieldFunction magnetic_field_;
  OutputQuantities output_quantities_;

  int num_threads_;
  // Size of the free-boundary vacuum solver team; equals num_threads_ once the
  // vacuum solvers are set up.
  int vac_num_threads_ = 0;
  std::vector<std::unique_ptr<RadialPartitioning>> r_;
  std::vector<std::unique_ptr<ThreadLocalStorage>> ls_;
  std::vector<std::unique_ptr<RadialProfiles>> p_;
  std::vector<std::unique_ptr<FreeBoundaryBase>> fb_vac_;
  std::vector<std::unique_ptr<TangentialPartitioning>> tp_vac_;
  std::vector<std::unique_ptr<IdealMhdModel>> m_;
  std::vector<std::unique_ptr<FourierGeometry>> decomposed_x_;
  std::vector<std::unique_ptr<FourierGeometry>> physical_x_backup_;
  // decomposed_x_ as of the last valid force evaluation.
  std::vector<std::unique_ptr<FourierGeometry>> last_evaluated_x_;
  std::vector<std::unique_ptr<FourierGeometry>> physical_x_;
  std::vector<std::unique_ptr<FourierForces>> decomposed_f_;
  std::vector<std::unique_ptr<FourierForces>> physical_f_;
  std::vector<std::unique_ptr<FourierVelocity>> decomposed_v_;

  std::vector<std::unique_ptr<FourierGeometry>> old_xc_scaled_;
  std::vector<std::unique_ptr<RadialPartitioning>> old_r_;

  Eigen::VectorXd matrixShare;
  // LU decomposition of matrixShare, shared across all vac_num_threads_
  // Nestor/LaplaceSolver instances (mirroring how matrixShare/bvecShare are
  // spans into shared backing storage). See LaplaceSolver's constructor for
  // why this must be a single object rather than a per-thread member.
  Eigen::PartialPivLU<Eigen::MatrixXd> lu_decomposition;
  Eigen::VectorXd bvecShare;
  // One row per vacuum thread for SumOverThreads, wide enough for the widest
  // sum of the vacuum team, which is the response matrix.
  Eigen::VectorXd vacuum_reduce_slots_;

 private:
  enum class SolveEqLoopStatus : std::uint8_t {
    NORMAL_TERMINATION,
    CHECKPOINT_REACHED,
    MUST_RETRY
  };

  // Inner multi-thread loop logic for SolveEquilibrium
  absl::StatusOr<SolveEqLoopStatus> SolveEquilibriumLoop(
      int thread_id, int maximum_iterations, VmecCheckpoint checkpoint,
      bool& m_lreset_internal, bool& m_liter_flag);

  // Returns the errors the threads reported, or sets status_ to
  // UNRECOVERABLE_ERROR and returns ok when every error is a physical
  // inconsistency and outputs were requested even if not converged.
  absl::Status RecoverFromThreadErrors(
      const absl::Status& status_of_all_threads,
      bool all_errors_are_recoverable);

  // Hand the iteration that just completed to iteration_callback_. Runs on
  // the master thread while the other threads wait on callback_running_.
  void NotifyIterationCallback(int iter2, RestartReason restart_reason,
                               bool& m_liter_flag);

  // The R, Z and lambda coefficients of the current equilibrium state as a
  // Geometry.
  Geometry EquilibriumState() const;

  // The fields of the last force evaluation on the half grid, gathered from
  // the threads.
  HalfGridFields HalfGridState() const;

  // The enclosed current each thread prescribes, on the whole half grid.
  Eigen::VectorXd EnclosedCurrent() const;

  // flag to enable or disable ALL screen output from VMEC++
  bool verbose_;

  // handles all formatted iteration output (progress bars or legacy table)
  IterationLogger logger_;

  // optional callback to check for interrupt signals (e.g., Ctrl+C)
  InterruptCallback interrupt_callback_;

  // set to true when the interrupt callback signals an interrupt
  bool interrupted_ = false;

  // set when SolveEquilibriumLoop hands a bad Jacobian that the axis guess did
  // not fix back to run(), which then retries from a three-surface mesh
  bool retry_from_three_surfaces_ = false;

  // optional callback that receives every force iteration
  IterationCallback iteration_callback_;

  // When set, NotifyIterationCallback hands out a SolverState whose geometry
  // and half_grid are materialized on first access (Python's lazy state).
  // C++ callers keep the eager value semantics.
  bool lazy_iteration_state_ = false;

  // set to true when the iteration callback asks to stop the run
  bool stopped_by_callback_ = false;

  // the error of an iteration callback that left state.curr_h at another
  // length, which stops the run
  absl::Status callback_status_;

  // true while the master thread runs the iteration callback; the other
  // threads wait on it until it is false again
  std::atomic<bool> callback_running_{false};

  // index into ns_array of the multigrid stage being solved
  int multigrid_step_ = 0;

  // initialization state counter for Nestor. Called ivac in Fortran VMEC.
  VacuumPressureState vacuum_pressure_state_;

  // 0 if in regular multi-grid sequence;
  // 1 if have tried from scratch with intermediate ns=3, ftolv=1.0e-4
  // multi-grid step
  int jacob_off_ = 0;

  int num_eqsolve_retries_;

  // corresponds to PARVMEC's ier_flag
  VmecStatus status_;

  // the actual function evaluation count (the one that's printed on screen).
  // always increases.
  int iter2_;

  // value of iter2_ at which the state vector was restored the last time.
  // represents how many steps we are into the current optimization "branch".
  int iter1_;

  // history size for averaging of 1/tau
  static constexpr int kNDamp = 10;

  Eigen::VectorXd invTau_;

  // iter2 at last update of preconditioner update
  int last_preconditioner_update_;

  // iter2 at last full update (ivacskip = 0) of Nestor
  int last_full_update_nestor_;
};

}  // namespace vmecpp

#endif  // VMECPP_VMEC_VMEC_VMEC_H_
