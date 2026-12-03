//========================================================================================
// AthenaK astrophysical MHD code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cooling_zone.cpp
//! \brief Single-zone test of the ISM cooling source term: a uniform, static, periodic
//! box, so the hydro update is trivial and every cell follows de/dt = -net(rho, e, f).
//! The history output (mass, tot-E) then gives the thermal evolution directly:
//!     (P/rho) = (gamma-1) tot-E / mass,   T/mu = (P/rho) * temperature_cgs/mu_unit.
//!
//! <problem> inputs:
//!   n_h   hydrogen number density [cm^-3]; rho = n_H m_H/X_H with X_H = problem/x_h
//!         (default 0.76, the value used by the uvb_table cooling tables)
//!   tmu0  initial T/mu [K]
//!   f     value of passive scalar 0 (wind fraction, sets Z for cool_model = uvb_table)
//!   vx    optional uniform velocity (code units) to fix the hydro dt; then use
//!         internal energy = tot-E - 1-KE from the history file

#include <iostream>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "pgen/pgen.hpp"
#include "units/units.hpp"

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  if (restart) return;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr || pmbp->punit == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "cooling_zone needs <hydro> and <units>" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const units::Units *pu = pmbp->punit;
  const double n_h  = pin->GetReal("problem", "n_h");
  const double tmu0 = pin->GetReal("problem", "tmu0");
  const double xh   = pin->GetOrAddReal("problem", "x_h", 0.76);
  const Real   f    = pin->GetOrAddReal("problem", "f", 0.0);
  // uniform bulk velocity along x1: keeps the box uniform (periodic) but holds the hydro
  // dt ~ cfl dx/|vx| fixed, e.g. at a production-like value, as the gas cools
  const Real   vx   = pin->GetOrAddReal("problem", "vx", 0.0);
  const double m_h  = 1.67262171e-24;

  const Real rho = static_cast<Real>(n_h*m_h/xh/pu->density_cgs());
  // P/rho in code units from T/mu: T_code = (P/rho) * temperature_cgs/mu_unit * mu
  const Real por = static_cast<Real>(tmu0*pu->mu()/pu->temperature_cgs());
  const Real gm1 = pmbp->phydro->peos->eos_data.gamma - 1.0;
  const Real eint = rho*por/gm1;

  if (global_variable::my_rank == 0) {
    std::cout << "cooling_zone: n_H = " << n_h << " cm^-3 (rho = " << rho << "), T/mu = "
              << tmu0 << " K (P/rho = " << por << "), f = " << f << std::endl;
  }

  auto &u0 = pmbp->phydro->u0;
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nhyd = pmbp->phydro->nhydro, nscal = pmbp->phydro->nscalars;
  par_for("cooling_zone", DevExeSpace(), 0, pmbp->nmb_thispack-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    u0(m,IDN,k,j,i) = rho;
    u0(m,IM1,k,j,i) = rho*vx;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    u0(m,IEN,k,j,i) = eint + 0.5*rho*vx*vx;
    for (int n = nhyd; n < nhyd+nscal; ++n) u0(m,n,k,j,i) = (n == nhyd) ? rho*f : 0.0;
  });
}
