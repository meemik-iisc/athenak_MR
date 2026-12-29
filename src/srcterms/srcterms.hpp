#ifndef SRCTERMS_SRCTERMS_HPP_
#define SRCTERMS_SRCTERMS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file srcterms.hpp
//! \brief Data, functions, and classes to implement various source terms in the hydro
//! and/or MHD equations of motion.  Currently implemented:
//!  (1) constant (gravitational) acceleration - for RTI
//!  (2) shearing box in 2D (x-z), for both hydro and MHD
//!  (3) random forcing to drive turbulence - implemented in TurbulenceDriver class
//!  (4) optically thin ISM cooling, either explicit inside the RK stages (default) or
//!      operator-split and sub-cycled after the hydro step (cooling_subcycle = true)

#include <map>
#include <string>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "srcterms/ismcooling.hpp"

//----------------------------------------------------------------------------------------
//! \class SourceTerms
//! \brief data and functions for physical source terms

class SourceTerms {
 public:
  SourceTerms(std::string block, MeshBlockPack *pp, ParameterInput *pin);
  ~SourceTerms();

  // data
  // flags for various source terms
  bool const_accel;
  bool ism_cooling;
  bool rel_cooling;
  bool rad_beam;
  bool self_gravity;

  // new timestep
  Real dtnew;

  // data for constant accel
  Real const_accel_val;   // magnitude of accn
  int const_accel_dir;    // direction of accn

  // data for ISM cooling
  Real hrate;
  // optional density-matched heating (set by a pgen; off when heat_ref_rho <= 0):
  // heating per volume rho*heat_ref_rho*Lambda(T)/cooling_unit for T < heat_tmax [K],
  // so net cooling = rho*(rho - heat_ref_rho)*Lambda(T): zero at rho = heat_ref_rho for
  // any T (a uniform ambient medium cannot run away thermally), compressed gas cools,
  // and gas hotter than heat_tmax cools at the full rate. Below heat_tmax, gas with
  // rho <= heat_rho_min has no net cooling or heating (see HeatBalanceRho()).
  Real heat_ref_rho;
  Real heat_rho_min;
  Real heat_tmax;

  // data for sub-cycled ISM cooling (operator split, applied by Driver after RK stages)
  bool ism_cooling_subcycle;  // if true: cooling removed from RK stages, done by Driver
  int  cool_nsub_max;         // maximum number of cooling sub-steps per hydro step
  Real cool_cfl;              // each sub-step satisfies dt_sub <= cool_cfl * t_cool_min
  int  last_nsub;             // number of sub-steps used in the most recent cycle
  Real cool_de_max;           // per-cell cap on |de|/e within one piece of a sub-step
  int  cool_nsplit_max;       // max pieces per sub-step and cell (runaway cells only)
  // tabulated cooling function (float, uniform in log10 T) used by the sub-cycled solver
  bool cool_table;            // if true: table lookup instead of ISMCoolFn() (default)
  DvceArray1D<float> cool_tab;
  float cool_tab_logt0;       // log10(T) of first entry
  float cool_tab_dinv;        // 1/dlog10(T)
  int   cool_tab_n;           // number of entries
  // post-cooling t_cool,min computed inside the cooling kernel (reused by NewTimeStep)
  Real tcool_min_post;
  bool have_tcool_min_post;
  // optional cooling mask on a passive scalar: cells whose scalar (mass fraction) is
  // below cool_mask_threshold are not cooled and do not limit nsub or dt
  bool cool_mask;
  int  cool_mask_index;       // index of the masking scalar in w0 (IEN + 1 + n)
  Real cool_mask_threshold;
  // optional background heating per volume, q(m,i) (code units, x1-dependent, incl. ghosts),
  // allocated and updated by the pgen. Applied as (1 - s)*q, s = passive scalar 0 (wind
  // fraction), so gas on the background profile is in balance and pure wind is not heated.
  bool cool_bg_heat;
  DvceArray2D<Real> bg_heat;
  // density normalisation of the ism model (cool_density_norm): true = n_H^2 Lambda with
  // n_H = cool_xh rho/m_H (default; Lambda tables are per n_H^2), false = legacy n^2 Lambda
  // with n = rho/(mu m_u). Heating hrate is per H atom (n_H) or per particle (n) to match.
  bool cool_norm_nh;
  Real cool_xh;
  // cooling model: "ism" (Lambda(T) of ISMCoolFn, default) or "uvb_table" (2D table of
  // cooling and UVB photoheating vs (n_H, T/mu), metallicity from a passive scalar)
  bool cool_uvb;
  UVBCoolTable uvb_tab;
  Real uvb_xh;                // hydrogen mass fraction used by the table (n_H = X rho/m_H)
  int  cool_metal_index;      // index in w0 of the wind-fraction scalar, -1 = none
  Real cool_z_cgm, cool_z_wind;  // Z/Zsun at wind fraction 0 and 1 (linear in between)

  // data for relativistic cooling
  Real crate_rel;
  Real cpower_rel;

  // data for radiation beam source
  Real dii_dt;            // injection rate
  Real pos1, pos2, pos3;  // position of source
  Real dir1, dir2, dir3;  // direction of source
  Real width, spread;     // spatial width of source region, spread in angles

  // functions
  void ApplySrcTerms(const DvceArray5D<Real> &w0, const EOS_Data &eos,
                     const Real bdt, DvceArray5D<Real> &u0);
  void ApplySrcTerms(DvceArray5D<Real> &i0, const Real bdt);
  void ConstantAccel(const DvceArray5D<Real> &w0, const EOS_Data &eos,
                     const Real bdt, DvceArray5D<Real> &u0);
  void ISMCooling(const DvceArray5D<Real> &w0, const EOS_Data &eos,
                  const Real bdt, DvceArray5D<Real> &u0);
  void RelCooling(const DvceArray5D<Real> &w0, const EOS_Data &eos,
                  const Real bdt, DvceArray5D<Real> &u0);
  void SelfGravity(const DvceArray5D<Real> &w0, const EOS_Data &eos,
                   const Real bdt, DvceArray5D<Real> &u0);
  void BeamSource(DvceArray5D<Real> &i0, const Real bdt);
  void NewTimeStep(const DvceArray5D<Real> &w0, const EOS_Data &eos);
  Real MinCoolingTime(const DvceArray5D<Real> &w0, const EOS_Data &eos);
  void SubcycleISMCooling(DvceArray5D<Real> &w0, DvceArray5D<Real> &u0,
                          const EOS_Data &eos, const Real dt);
  CoolRateFn MakeCoolRate() const;   // net-rate functor for the kernels (both models)
  // ism model: rho_code^2*Lambda_cgs/ISMCoolingUnit() is the code-unit loss rate per volume
  // (n_H^2 Lambda or n^2 Lambda, see cool_norm_nh); rho_code*hrate/ISMHeatingUnit() heating.
  // Pgens that add Lambda-matched heating must use these so both stay consistent.
  Real ISMCoolingUnit() const;
  Real ISMHeatingUnit() const;

 private:
  MeshBlockPack *pmy_pack;
  void LoadUVBTable(const std::string &block, ParameterInput *pin);
};

#endif  // SRCTERMS_SRCTERMS_HPP_