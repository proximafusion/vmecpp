// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#ifndef VMECPP_VMEC_IDEAL_MHD_MODEL_FFT_TOROIDAL_CUDA_H_
#define VMECPP_VMEC_IDEAL_MHD_MODEL_FFT_TOROIDAL_CUDA_H_

#ifdef VMECPP_USE_CUDA

#include <Eigen/Dense>
#include <cstdint>
#include <vector>

#include "vmecpp/common/flow_control/flow_control.h"
#include "vmecpp/common/fourier_basis_fast_poloidal/fourier_basis_fast_poloidal.h"
#include "vmecpp/common/sizes/sizes.h"
#include "vmecpp/common/util/util.h"
#include "vmecpp/vmec/fourier_geometry/fourier_geometry.h"
#include "vmecpp/vmec/radial_partitioning/radial_partitioning.h"
#include "vmecpp/vmec/radial_profiles/radial_profiles.h"

namespace vmecpp {

// Evaluates real-space geometry on the device from Fourier coefficients.
void FourierToReal3DSymmFastPoloidalCuda(const FourierGeometry& physical_x,
                                         const Eigen::VectorXd& xmpq,
                                         const RadialPartitioning& r,
                                         const Sizes& s,
                                         const RadialProfiles& rp,
                                         const FourierBasisFastPoloidal& fb);

// Transforms real-space MHD and constraint forces to Fourier space on the
// device.
void ForcesToFourier3DSymmFastPoloidalCuda(
    const RadialPartitioning& rp, const FlowControl& fc, const Sizes& s,
    VacuumPressureState vacuum_pressure_state);

// Computes the half-grid Jacobian and metric elements on the device and sets
// m_bad_jacobian when configuration zero's tau changes sign or is non-finite.
void ComputeJacobianAndMetricCuda(const RadialPartitioning& r, const Sizes& s,
                                  const Eigen::VectorXd& sqrtSH, double deltaS,
                                  double dSHalfDsInterp, bool& m_bad_jacobian);

// Computes the half-grid differential volume profile dV/ds on the device.
void UpdateDifferentialVolumeCuda(const RadialPartitioning& r, const Sizes& s,
                                  double signOfJacobian,
                                  const Eigen::VectorXd& wInt);

// Computes covariant magnetic field components on the device.
void ComputeBCoCuda(const RadialPartitioning& r, const Sizes& s);

// Computes enclosed currents and radial force-balance profiles on the device.
void RadialForceBalanceCuda(const RadialPartitioning& r, const Sizes& s,
                            double signOfJacobian, double deltaS,
                            const Eigen::VectorXd& wInt);

// Extrapolates LCFS spectral constraint terms into the plasma volume on the
// device.
void RzConIntoVolumeCuda(const RadialPartitioning& r, const Sizes& s,
                         const FlowControl& fc);

// Computes contravariant magnetic field components and rotational-transform
// profiles on the device.
void ComputeBContraCuda(const RadialPartitioning& r, const Sizes& s,
                        const FlowControl& fc, int ncurr, double lamscale,
                        const Eigen::VectorXd& phipF,
                        const Eigen::VectorXd& phipH,
                        const Eigen::VectorXd& currH,
                        const Eigen::VectorXd& iotaH_in);

// Reduces the initial plasma volume on the device.
void ComputeInitialVolumeCuda(const RadialPartitioning& r,
                              const FlowControl& fc, double deltaS,
                              double& m_voli_out);

// Reduces the current plasma volume on the device.
void UpdateVolumeCuda(const RadialPartitioning& r, const FlowControl& fc,
                      double deltaS, double& m_plasmaVolume_out);

// Evaluates kinetic pressure, total pressure, and thermal/magnetic/MHD
// energies on the device.
void PressureAndEnergiesCuda(const RadialPartitioning& r, const Sizes& s,
                             const FlowControl& fc, double deltaS,
                             double adiabaticIndex,
                             const Eigen::VectorXd& massH,
                             double& m_thermalEnergy_out,
                             double& m_magneticEnergy_out,
                             double& m_mhdEnergy_out);

// Computes the blended real-space lambda force coefficients on the device.
void HybridLambdaForceCuda(const RadialPartitioning& r, const Sizes& s,
                           double lamscale,
                           const Eigen::VectorXd& radialBlending);

// Reduces the force-normalization integrals on the device and populates the
// host normalization scalars and per-configuration caches.
void ComputeForceNormsCuda(const RadialPartitioning& r, const Sizes& s,
                           const FlowControl& fc, double magneticEnergy,
                           double thermalEnergy, double plasmaVolume,
                           double lamscale, double forceNorm1_host,
                           double& m_fNormRZ_out, double& m_fNormL_out,
                           double& m_fNorm1_out);

// Evaluates real-space MHD force components on the device.
void ComputeMHDForcesCuda(const RadialPartitioning& r, const Sizes& s,
                          const FlowControl& fc, bool lfreeb, double deltaS);

// Updates the spectral lambda preconditioner and m = 0 tridiagonal profile on
// the device.
void UpdateLambdaPreconditionerCuda(const RadialPartitioning& r, const Sizes& s,
                                    double lambdaPreconditionerScale,
                                    double lamscale, double checkerboard_terms);

// Computes one side (0 for R, 1 for Z) of the radial preconditioning matrix on
// the device and copies configuration zero's 1D radial profiles to the host.
void ComputePreconditioningMatrixCuda(
    const RadialPartitioning& r, const Sizes& s, const FlowControl& fc,
    double deltaS, int kEvenParity, int kOddParity, const Eigen::VectorXd& sm,
    const Eigen::VectorXd& sp, Eigen::VectorXd& m_axm, Eigen::VectorXd& m_axd,
    Eigen::VectorXd& m_bxm, Eigen::VectorXd& m_bxd, Eigen::VectorXd& m_cxd,
    int side);

// Assembles the tridiagonal RZ preconditioner coefficients on the device.
void AssembleRZPreconditionerCuda(const RadialPartitioning& r, const Sizes& s,
                                  const FlowControl& fc, int jMax);

// Combines even-m and odd-m poloidal derivatives into ruFull and zuFull on the
// device.
void ComputeRuZuFullCuda(const RadialPartitioning& r, const Sizes& s);

// Computes the radial spectral-constraint multiplier profile tcon on the
// device.
void ConstraintForceMultiplierCuda(const RadialPartitioning& r, const Sizes& s,
                                   const FlowControl& fc, double tcon0,
                                   Eigen::VectorXd& m_tcon_out);

// Evaluates the effective spectral constraint force gConEff on the device.
void EffectiveConstraintForceCuda(const RadialPartitioning& r, const Sizes& s);

// Adds the de-aliased constraint force and optional free-boundary edge pressure
// into the real-space force buffers on the device.
void AssembleTotalForcesCuda(const RadialPartitioning& r, const Sizes& s,
                             bool vacuum_edge);

// Scales the device rCon0 and zCon0 profiles by factor for active
// configurations during free-boundary iterations.
void ScaleRZCon0Cuda(double factor);

// Flushes the axis, LCFS, outer pressure, and enclosed-current rows of
// configuration cfg needed by the host NESTOR vacuum solver.
void FlushVacuumHostDataCuda(int cfg, const RadialPartitioning& r,
                             const Sizes& s, Eigen::VectorXd& m_r1_e,
                             Eigen::VectorXd& m_r1_o, Eigen::VectorXd& m_z1_e,
                             Eigen::VectorXd& m_totalPressure,
                             Eigen::VectorXd& m_presH, Eigen::VectorXd& m_bucoH,
                             Eigen::VectorXd& m_bvcoH);

// Stages configuration cfg's host-computed free-boundary edge pressure profile
// rBSq to the device.
void StageRbsqCuda(int cfg, const Eigen::VectorXd& rBSq);

// Scales physical Fourier forces into decomposed coordinates and applies the
// m = 1 constraint and Z-force zeroing gate on the device.
void DecomposeAndConstrainCuda(const RadialPartitioning& r, const Sizes& s,
                               const FlowControl& fc, int iter2,
                               bool always_fix_m1_gauge, double m1ScalingFactor,
                               int sign_of_jacobian,
                               const Eigen::VectorXd& scalxc);

// Applies the m = 1 R/Z diagonal preconditioner on the device.
void ApplyM1PreconditionerCuda(const RadialPartitioning& r, const Sizes& s);

// Applies the lambda preconditioner and optional m = 0 tridiagonal solve on the
// device.
void ApplyLambdaPreconditionerCuda(const RadialPartitioning& r, const Sizes& s,
                                   double checkerboard_terms,
                                   double lambda_preconditioner_scale,
                                   double lamscale);

// Solves the radial tridiagonal RZ preconditioner systems on the device.
void ApplyRZPreconditionerCuda(const RadialPartitioning& r, const Sizes& s,
                               const FlowControl& fc, int jMaxRZ);

// Bandpass-filters the effective constraint force in Fourier space on the
// device.
void DeAliasConstraintForceCuda(const RadialPartitioning& r, const Sizes& s,
                                const Eigen::VectorXd& faccon);

// Reduces the R, Z, lambda, and LCFS R/Z force residuals on the device in a
// fixed deterministic partition order.
void ResidualsCuda(const RadialPartitioning& r, const Sizes& s,
                   const FlowControl& fc, bool includeEdgeRZForces,
                   double& m_fResR_out, double& m_fResZ_out,
                   double& m_fResL_out, bool is_precd = false,
                   double* m_fResLcfs_out = nullptr,
                   const std::vector<std::uint8_t>* edge_per_cfg = nullptr);

// Returns the configuration slot count of the current run on the calling
// thread.
int GetNConfigMaxCuda();

// Returns the maximum radial resolution supported by the active CUDA device.
int CudaMaxRadialResolution();

// Checks whether the active CUDA device has enough free memory for n_cfg
// configurations at the target resolution.
bool CudaVramBudgetCuda(long long n_cfg, long long ns, long long mpol,
                        long long ntor, long long nZeta, long long nThetaEff,
                        long long* m_needed_bytes, long long* m_free_bytes);

// Stages initial physical spectra and decomposed positions [6][n_cfg][spec] for
// a distinct batched run on the calling thread.
void SetBatchStagingCuda(const double* inputs, const double* dec_x, int n_cfg,
                         int ns, int mpol, int ntor);
void ClearBatchStagingCuda();

// Stages per-configuration radial profiles and lamscale for a distinct batch at
// the current multigrid level.
void SetBatchProfilesCuda(int n_cfg, int ns_h, int ns_f, const double* phipF,
                          const double* phipH, const double* currH,
                          const double* iotaH, const double* massH,
                          const double* lamscale);
void ClearBatchProfilesCuda();

// Copies out the converged per-configuration decomposed spectra
// [6][n_cfg][spec] of the last multi-configuration run on the calling thread.
bool GetBatchOutputSpectraCuda(std::vector<double>* m_out, int* m_n_cfg,
                               int* m_ns, int* m_mpol, int* m_ntor);

// Stages the host active-configuration byte mask to the device when it changes.
void StagePhaseDActiveCuda(const std::vector<std::uint8_t>& active_per_cfg);

// Thread-local per-configuration host caches populated during device-to-host
// scalar transfers.
const std::vector<double>& GetResidualsPerCfgCacheInvar();
const std::vector<double>& GetResidualsPerCfgCachePrecd();
const std::vector<double>& GetFnormScalarsPerCfgCache();
const std::vector<double>& GetJacMinmaxPerCfgCache();
std::vector<std::uint8_t> BadJacobianPerCfgCuda(int n_cfg);
const std::vector<double>& GetPressureScalarsPerCfgCache();
const std::vector<double>& GetPlasmaVolumePerCfgCache();
const std::vector<double>& GetFnorm1PerCfgCache();
const std::vector<double>& GetLamscalePerCfgCuda();

// Advances the device velocity and position state by one Garabedian time step.
void PerformTimeStepCuda(const RadialPartitioning& r, const Sizes& s,
                         const FlowControl& fc, double velocity_scale,
                         double conjugation_parameter, double time_step,
                         double fnorm1, int iter_phase, const double* dec_x_rcc,
                         const double* dec_x_rss, const double* dec_x_zsc,
                         const double* dec_x_zcs, const double* dec_x_lsc,
                         const double* dec_x_lcs);

// Prepares device buffers, scalxc staging, and (on multigrid stage transitions)
// per-configuration radial interpolation before iteration 1 of a stage.
void PrepareStagePtsXCuda(const RadialPartitioning& r, const Sizes& s,
                          const FourierBasisFastPoloidal& fb,
                          const FlowControl& fc, const Eigen::VectorXd& scalxc,
                          double* m_dec_x_rcc, double* m_dec_x_rss,
                          double* m_dec_x_zsc, double* m_dec_x_zcs,
                          double* m_dec_x_lsc, double* m_dec_x_lcs);

// Recomposes the device decomposed position state into physical Fourier
// coefficients with m = 1 constraint and axis extrapolation.
void RecomposeToPhysicalCuda(const RadialPartitioning& r, const Sizes& s,
                             int sign_of_jacobian,
                             const Eigen::VectorXd& scalxc,
                             const double* dec_x_rcc, const double* dec_x_rss,
                             const double* dec_x_zsc, const double* dec_x_zcs,
                             const double* dec_x_lsc, const double* dec_x_lcs);

// Resets run-scoped flags on the calling thread's CUDA workspace before a new
// Vmec::run, setting ns_max, configuration count, and distinct-batch mode.
void ResetCudaStateForNewVmecRun(int ns_max, int n_config = 1,
                                 bool distinct = false);

// Clears the device-position authoritative flag at the end of Vmec::run.
void ClearPtsXInitializedCuda();

// Frees all device buffers, cuFFT plans, CUDA stream, and pinned host memory
// owned by the calling thread.
void ReleaseCudaWorkspace();

// Commits the six deferred geometry extent and offset scalars to host memory
// after a stream synchronization.
void FlushFwdGeomScalarsToHost(double* m_r1_e, double* m_r1_o, double* m_z1_e);

// Commits the pinned thermal, magnetic, and total MHD energy scalars of
// configuration zero to host memory (optionally synchronizing the stream).
void FlushPressureScalarsToHost(double& m_thermal_out, double& m_magnetic_out,
                                double& m_mhd_out, bool sync_stream = false);

// CUDA Graph capture/replay boundaries for segments 2, 3, and 4 of
// IdealMhdModel::update. Each Begin call replays an already-captured graph and
// returns true, or returns false (after beginning stream capture once warmup
// iterations have populated lazy device allocations) so the caller executes the
// segment's kernel wrappers.
bool BeginUpdateSegment2GraphOrReplay(bool bypass_graph);
void EndUpdateSegment2GraphOrLaunch();

bool BeginUpdateSegment3GraphOrReplay(bool bypass_graph, bool vacuum_active);
void EndUpdateSegment3GraphOrLaunch();

bool BeginUpdateSegment4GraphOrReplay(bool bypass_graph, int jMax);
void EndUpdateSegment4GraphOrLaunch();

// Snapshots the current device position state before a time step advances it.
void SnapshotEvaluatedPtsXCuda();
void SnapshotEvaluatedPtsXPerCfgCuda(const std::vector<std::uint8_t>& mask);

// Copies the current or last-evaluated device position state into the restart
// backup buffer.
void BackupPtsXCuda(bool from_evaluated);
void BackupPtsXPerCfgCuda(const std::vector<std::uint8_t>& mask,
                          bool from_evaluated);

// Restores the device position state from the restart backup and zeroes the
// device velocity buffer.
void RestorePtsXFromBackupCuda();
void RestorePtsXFromBackupPerCfgCuda(const std::vector<std::uint8_t>& mask);

// Invalidates the device position, velocity, and backup buffers for axis
// recomputation retries.
void InvalidatePtsXCuda();

// Copies configuration cfg's device decomposed position state to host arrays.
void FlushDecomposedXToHostCuda(int cfg, int ns_local, int mpol, int ntor,
                                bool lthreed, double* m_dec_x_rcc,
                                double* m_dec_x_rss, double* m_dec_x_zsc,
                                double* m_dec_x_zcs, double* m_dec_x_lsc,
                                double* m_dec_x_lcs);

// Copies configuration cfg's device restart backup position state to host
// arrays.
void FlushBackupXToHostCuda(int cfg, int ns_local, int mpol, int ntor,
                            bool lthreed, double* m_rcc, double* m_rss,
                            double* m_zsc, double* m_zcs, double* m_lsc,
                            double* m_lcs);

// Marks the staged currH profile stale after an iteration callback modifies it.
void InvalidateStagedCurrHCuda();

// Zeroes R and Z modes above mpolGeometry or ntorGeometry on the device.
void MaskGeometryAboveCuda(const RadialPartitioning& r, const Sizes& s,
                           const FlowControl& fc, bool forces);

// Copies configuration cfg's half-grid dVdsH profile to the host.
void FlushDVdsHToHostCuda(int cfg, int ns_h, double* m_dVdsH_host);

// Reports whether device position buffers have been populated in this stage.
bool PtsXInitializedCuda();

// Reports whether device position buffers match the given stage dimensions.
bool PtsXMatchesCuda(int ns_local, int mpol, int ntor);

// Copies configuration cfg's device fields consumed by ComputeOutputQuantities
// to host memory (and records all configurations' converged spectra when
// cfg == 0 and n_config_max > 1).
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
    double* m_iotaH_host, double* m_chipF_host, double* m_iotaF_host);

// Convenience overload flushing configuration 0.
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
    double* m_iotaH_host, double* m_chipF_host, double* m_iotaF_host);

}  // namespace vmecpp

#endif  // VMECPP_USE_CUDA

#endif  // VMECPP_VMEC_IDEAL_MHD_MODEL_FFT_TOROIDAL_CUDA_H_
