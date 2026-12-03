//========================================================================================
// AthenaK astrophysical MHD code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ucgm.cpp
//! \brief Runaway BH moving through a uniform CGM (3D Cartesian), no turbulence.
//!
//! Copy of turb_tcgm.cpp with the turbulence removed and a time-independent CGM.
//! BH frame: the BH sits at the origin and the CGM flows in through the outer-x1 face
//! at -v_bh x_hat.
//!
//!  - CGM:   uniform density n_cgm0 at fixed T_cgm, imposed in the outer-x1 ghosts.
//!  - Wind:  mass, momentum and energy injected uniformly in r < r_inj, radial speed
//!           v_inj = v_w/sqrt(2), with constant Mdot0 and v_w = vw0.
//!           Passive scalar 0 is the wind mass fraction (1 in the wind, 0 in the CGM);
//!           the injected mass is added to it, so CGM crossing r < r_inj stays untagged.
//!  - BH:    softened point-mass gravity, G M_bh / (r^2 + eps^2)^{3/2}.
//!  - Cooling: <hydro_srcterms> ism_cooling with cooling_subcycle = true, masked by
//!           passive scalar 0 (no cooling in pure CGM).
//!
//! Input units: M_bh [Msun], Mdot0 [Msun/yr], n_cgm0 [cm^-3], T_cgm [K];
//! lengths, times and v_bh, vw0 in code units (kpc, kpc/(1000 km/s), 1000 km/s).
//! turb_tcgm parameters (dt_ncgm, dt_mdot, sigv, turb_*) are ignored if present.

#include <cmath>
#include <iostream>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "coordinates/cell_locations.hpp"
#include "units/units.hpp"
#include "pgen.hpp"

namespace {

struct UCGM {
  Real gm_bh, eps;           // G*M_bh and softening length (code units)
  Real v_bh;                 // BH speed; CGM flows in at -v_bh x_hat
  Real rho_cgm;              // uniform CGM density (code units)
  Real t_cgm_code;           // T_cgm / T_unit, so P = rho * t_cgm_code
  Real mdot0;                // constant Mdot (code units)
  Real vw0;                  // wind speed (code units)
  Real r_inj, vol_inj;       // injection radius and analytic sphere volume
  Real gamma;
};
UCGM uc;

void AddUserSrcs(Mesh *pm, const Real bdt);
void InflowX1BC(Mesh *pm);

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "ucgm requires a <hydro> block" << std::endl;
    exit(EXIT_FAILURE);
  }
  if (pmbp->phydro->nscalars < 1) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "ucgm needs <hydro>/nscalars >= 1 (scalar 0 = wind tracer)" << std::endl;
    exit(EXIT_FAILURE);
  }

  user_srcs_func = AddUserSrcs;
  user_bcs_func  = InflowX1BC;

  // --- parameters -> code units ---
  auto *pu = pmbp->punit;
  Real m_bh   = pin->GetReal("problem", "M_bh");     // Msun
  Real mdot0  = pin->GetReal("problem", "Mdot0");    // Msun/yr
  Real t_cgm  = pin->GetReal("problem", "T_cgm");    // K
  Real n_cgm0 = pin->GetReal("problem", "n_cgm0");   // cm^-3

  uc.gamma      = pin->GetReal("hydro", "gamma");
  uc.gm_bh      = pu->grav_constant()*m_bh*pu->msun();
  uc.eps        = pin->GetReal("problem", "epsilon");
  uc.v_bh       = pin->GetReal("problem", "v_bh");
  uc.rho_cgm    = n_cgm0*pu->mu()*pu->atomic_mass_unit_cgs/pu->density_cgs();
  uc.t_cgm_code = t_cgm/pu->temperature_cgs();
  uc.mdot0      = mdot0*pu->msun()/pu->yr();
  uc.vw0        = pin->GetReal("problem", "vw0");
  uc.r_inj      = pin->GetReal("problem", "r_inj");
  uc.vol_inj    = 4.0*M_PI*uc.r_inj*uc.r_inj*uc.r_inj/3.0;

  if (global_variable::my_rank == 0) {
    std::cout << "ucgm: G*M_bh = " << uc.gm_bh << ", Mdot0 = " << uc.mdot0
              << ", rho_cgm = " << uc.rho_cgm
              << ", T_cgm[code] = " << uc.t_cgm_code << std::endl;
  }
  if (restart) return;

  // --- initial conditions: uniform CGM at -v_bh, wind in r < r_inj ---
  auto &indcs = pmy_mesh_->mb_indcs;
  int is = indcs.is, ie = indcs.ie, nx1 = indcs.nx1;
  int js = indcs.js, je = indcs.je, nx2 = indcs.nx2;
  int ks = indcs.ks, ke = indcs.ke, nx3 = indcs.nx3;
  auto &size = pmbp->pmb->mb_size;
  auto &u0 = pmbp->phydro->u0;
  const int nhyd = pmbp->phydro->nhydro;
  const int nscal = pmbp->phydro->nscalars;
  const Real gm1 = uc.gamma - 1.0;

  const Real rho_cgm = uc.rho_cgm;
  const Real p_cgm   = rho_cgm*uc.t_cgm_code;
  const Real v_bh    = uc.v_bh;
  const Real v_inj   = uc.vw0/std::sqrt(2.0);
  const Real rho_w   = uc.mdot0/(4.0*M_PI*SQR(uc.r_inj)*v_inj);
  const Real p_w     = rho_w*SQR(v_inj)/uc.gamma;
  const Real r_inj   = uc.r_inj;

  par_for("ucgm_ic", DevExeSpace(), 0, pmbp->nmb_thispack-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    Real y = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    Real z = CellCenterX(k-ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
    Real rad = sqrt(x*x + y*y + z*z);

    Real rho, vx, vy, vz, p, s;
    if (rad < r_inj) {
      Real rr = fmax(rad, 1.0e-20);
      rho = rho_w;  p = p_w;  s = 1.0;
      vx = v_inj*x/rr;  vy = v_inj*y/rr;  vz = v_inj*z/rr;
    } else {
      rho = rho_cgm;  p = p_cgm;  s = 0.0;
      vx = -v_bh;  vy = 0.0;  vz = 0.0;
    }
    u0(m,IDN,k,j,i) = rho;
    u0(m,IM1,k,j,i) = rho*vx;
    u0(m,IM2,k,j,i) = rho*vy;
    u0(m,IM3,k,j,i) = rho*vz;
    u0(m,IEN,k,j,i) = p/gm1 + 0.5*rho*(vx*vx + vy*vy + vz*vz);
    u0(m,nhyd,k,j,i) = rho*s;
    for (int n = nhyd+1; n < nhyd+nscal; ++n) u0(m,n,k,j,i) = 0.0;
  });
}

namespace {

//----------------------------------------------------------------------------------------
//! \fn void AddUserSrcs()
//! \brief BH gravity and wind injection. Source terms use primitives w0, update u0.

void AddUserSrcs(Mesh *pm, const Real bdt) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, ie = indcs.ie, nx1 = indcs.nx1;
  int js = indcs.js, je = indcs.je, nx2 = indcs.nx2;
  int ks = indcs.ks, ke = indcs.ke, nx3 = indcs.nx3;
  auto &size = pmbp->pmb->mb_size;
  const auto &w0 = pmbp->phydro->w0;
  auto &u0 = pmbp->phydro->u0;
  const int nhyd = pmbp->phydro->nhydro;

  const Real gm_bh = uc.gm_bh;
  const Real eps2  = uc.eps*uc.eps;
  const Real r_inj = uc.r_inj;
  const Real gm1   = uc.gamma - 1.0;
  const Real v_inj = uc.vw0/std::sqrt(2.0);
  const Real s_rho = uc.mdot0/uc.vol_inj;
  // kinetic + thermal energy of the injected gas, with c_s = v_inj
  const Real s_e   = s_rho*SQR(v_inj)*(0.5 + 1.0/(uc.gamma*gm1));

  par_for("ucgm_srcs", DevExeSpace(), 0, pmbp->nmb_thispack-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    Real y = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    Real z = CellCenterX(k-ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
    Real r2 = x*x + y*y + z*z;

    // softened point-mass gravity
    Real rho = w0(m,IDN,k,j,i);
    Real g_over_r = gm_bh/((r2 + eps2)*sqrt(r2 + eps2));
    Real vdotr = w0(m,IVX,k,j,i)*x + w0(m,IVY,k,j,i)*y + w0(m,IVZ,k,j,i)*z;
    u0(m,IM1,k,j,i) -= bdt*rho*g_over_r*x;
    u0(m,IM2,k,j,i) -= bdt*rho*g_over_r*y;
    u0(m,IM3,k,j,i) -= bdt*rho*g_over_r*z;
    u0(m,IEN,k,j,i) -= bdt*rho*g_over_r*vdotr;

    // wind injection; only the injected mass is tagged, so scalar 0 stays the true wind
    // mass fraction (CGM passing through r < r_inj is not relabelled as wind)
    Real rad = sqrt(r2);
    if (rad < r_inj) {
      Real rr = fmax(rad, 1.0e-20);
      u0(m,IDN,k,j,i) += bdt*s_rho;
      u0(m,IM1,k,j,i) += bdt*s_rho*v_inj*x/rr;
      u0(m,IM2,k,j,i) += bdt*s_rho*v_inj*y/rr;
      u0(m,IM3,k,j,i) += bdt*s_rho*v_inj*z/rr;
      u0(m,IEN,k,j,i) += bdt*s_e;
      u0(m,nhyd,k,j,i) += bdt*s_rho;
    }
  });
}

//----------------------------------------------------------------------------------------
//! \fn void InflowX1BC()
//! \brief Outer-x1 ghosts: uniform CGM at rho_cgm, T_cgm, velocity -v_bh x_hat,
//! tracer 0. Fills all j,k (incl. ghosts) of the outer-x1 ghost slab.
//! Sets w0 and u0 directly (ideal gas), only on blocks whose outer-x1 face is user.

void InflowX1BC(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int ng = indcs.ng;
  const int ie = indcs.ie;
  const int nx2 = indcs.nx2;
  const int nx3 = indcs.nx3;
  const int n2 = (nx2 > 1) ? (nx2 + 2*ng) : 1;
  const int n3 = (nx3 > 1) ? (nx3 + 2*ng) : 1;
  auto &mb_bcs = pmbp->pmb->mb_bcs;
  auto &u0 = pmbp->phydro->u0;
  auto &w0 = pmbp->phydro->w0;
  const int nhyd = pmbp->phydro->nhydro;
  const int nscal = pmbp->phydro->nscalars;

  const Real rho  = uc.rho_cgm;
  const Real eint = rho*uc.t_cgm_code/(uc.gamma - 1.0);
  const Real vx   = -uc.v_bh;

  par_for("ucgm_ox1", DevExeSpace(), 0, pmbp->nmb_thispack-1, 0, n3-1, 0, n2-1,
          0, ng-1,
  KOKKOS_LAMBDA(int m, int k, int j, int ii) {
    if (mb_bcs.d_view(m, BoundaryFace::outer_x1) != BoundaryFlag::user) return;
    const int i = ie + 1 + ii;
    w0(m,IDN,k,j,i) = rho;
    w0(m,IVX,k,j,i) = vx;
    w0(m,IVY,k,j,i) = 0.0;
    w0(m,IVZ,k,j,i) = 0.0;
    w0(m,IEN,k,j,i) = eint;
    u0(m,IDN,k,j,i) = rho;
    u0(m,IM1,k,j,i) = rho*vx;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    u0(m,IEN,k,j,i) = eint + 0.5*rho*vx*vx;
    for (int n = nhyd; n < nhyd+nscal; ++n) {
      w0(m,n,k,j,i) = 0.0;
      u0(m,n,k,j,i) = 0.0;
    }
  });
}

}  // namespace
