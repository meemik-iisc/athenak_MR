//========================================================================================
// AthenaK astrophysical MHD code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file turb_tcgm.cpp
//! \brief Runaway BH moving through a time-dependent, turbulent CGM (3D Cartesian).
//!
//! 3D Cartesian port of Idefix problems/turb_tcgm (2D cylindrical). BH frame: the BH sits
//! at the origin and the CGM flows in through the outer-x1 face at -v_bh x_hat.
//!
//!  - CGM:   n(t) = max(n_cgm0 exp(-t/dt_ncgm), n_cgm_floor) at fixed T_cgm, imposed in
//!           the outer-x1 ghosts. n_cgm_floor is optional (default 0: no floor).
//!           This is ncgm_profile = exponential, the default.
//!  - Iso:   ncgm_profile = isothermal_hse: closed-form isothermal (T_cgm) gas in hydrostatic
//!           balance in an NFW halo. All constants follow from the halo inputs halo_M200
//!           [Msun], halo_R200 [kpc], halo_c200, halo_ne200 [cm^-3, electrons], halo_mu_e:
//!             n(d) = n_200 exp{beta [ln(1 + y)/y - ln(1 + c)/c]},   y = |d|/r_s,
//!             beta = G M_200/(m(c) r_s c_iso^2),   m(c) = ln(1 + c) - c/(1 + c),
//!             a_x  = -sign(d) [G M_200/m(c)] [ln(1 + y) - y/(1 + y)]/d^2,
//!           with r_s = R_200/c, d = halo_d0 + v_bh t + x (halo_d0 in kpc), and total
//!           density n_200 = halo_ne200 mu_e/mu. Finite at d = 0, so there is no inner cap;
//!           gas on the far side of the host centre (d < 0) mirrors the near side.
//!           Planar: d is measured along the BH path only.
//!           a_x is applied to all gas as a momentum source rho a_x and an energy source
//!           rho v_x a_x. host_gravity = false (default true) switches it off, which breaks
//!           the balance. The exponential profile has no host gravity.
//!           halo_uniform_ic = true (default false): the whole box starts uniform at
//!           n(halo_d0), with no host gravity on that gas, and the profile enters with the
//!           inflow: d = halo_d0 + v_bh t + (x - x1max). The outer-x1 face gets
//!           n(halo_d0 + v_bh t); the BH meets the same history x1max/v_bh later.
//!           Uses mu from <units>; the RBH-1 halo README has mu = 0.62, mu_e = 1.18.
//!  - Wind:  mass, momentum and energy injected uniformly in r < r_inj, radial speed
//!           v_inj = v_w/sqrt(2), with Mdot(t) = Mdot0 exp(-t/dt_mdot) and v_w = vw0.
//!           Passive scalar 0 is the wind mass fraction (1 in the wind, 0 in the CGM);
//!           the injected mass is added to it, so CGM crossing r < r_inj stays untagged.
//!  - BH:    softened point-mass gravity, G M_bh / (r^2 + eps^2)^{3/2}.
//!  - Turb:  frozen, solenoidal velocity field made of random plane waves,
//!               v_t(x) = sum_n a_n e_n cos(k_n . x' + phi_n),   e_n . k_n = 0,
//!           evaluated at x' = (x + v_bh t, y, z), so the pattern is carried in with the
//!           CGM. It replaces the Bessel(R) x Fourier(z) modes of the cylindrical version.
//!           |k_n| is log-spaced in [2pi/lmax, 2pi/lmin], directions and polarisations are
//!           isotropic, and a_n ~ k_n^{-1/3} gives E(k) ~ k^{-5/3} on the log-spaced shells.
//!           Normalised so <|v_t|^2> = sum a_n^2 / 2 = sigv^2 (3D rms = sigv).
//!  - Balance: cgm_heat_balance = true (default false) replaces the cooling mask by a heating
//!           rate per volume equal to the net cooling of the imposed CGM,
//!             q+(x,t) = n_H^2 Lambda_net(n_H, T_cgm, Z_cgm)  at n_H = n_H,cgm(x,t),
//!           multiplied by (1 - f), f = wind fraction. Unperturbed CGM is in balance; gas
//!           denser or cooler than the profile cools. Lambda_net includes the UVB heating.
//!           Needs cooling_subcycle = true and no cool_mask_scalar.
//!  - Cooling: <hydro_srcterms> ism_cooling with cooling_subcycle = true, masked by
//!           passive scalar 0 (no cooling in pure CGM), as in the Idefix [Cooling] block.
//!
//! Input units: M_bh [Msun], Mdot0 [Msun/yr], n_cgm0 [cm^-3], T_cgm [K], sigv [km/s];
//! lengths, times and v_bh, vw0 in code units (kpc, kpc/(1000 km/s), 1000 km/s).

#include <cmath>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "coordinates/cell_locations.hpp"
#include "units/units.hpp"
#include "pgen.hpp"
#include "srcterms/srcterms.hpp"

namespace {

struct TurbTCGM {
  Real gm_bh, eps;           // G*M_bh and softening length (code units)
  Real v_bh;                 // BH speed; CGM flows in at -v_bh x_hat
  Real n_cgm0, dt_ncgm;      // n_cgm(t) = n_cgm0 exp(-t/dt_ncgm)   [cm^-3]
  Real n_cgm_floor;          // n_cgm(t) >= n_cgm_floor (0 = no floor)  [cm^-3]
  int ncgm_prof;             // 0 = exponential, 1 = isothermal_hse
  bool grav;                 // host gravity on/off (isothermal_hse only)
  Real iso_n200, iso_beta;        // isothermal_hse: total n at R_200 [cm^-3], beta
  Real iso_rs, iso_lnc;           // r_s (code), ln(1 + c)/c
  Real iso_d0, iso_GMm;           // d at x = 0, t = 0 (code); G M_200/m(c) (code)
  bool iso_uniform;               // uniform, force-free gas at d < iso_d0
  Real iso_x0;                    // x at which d = d0 at t = 0: x1max if iso_uniform, else 0
  Real rho_per_n;            // code density per cm^-3 (mu*amu/rho_unit)
  Real t_cgm_code;           // T_cgm / T_unit, so P = rho * t_cgm_code
  Real mdot0, dt_mdot;       // Mdot(t) = Mdot0 exp(-t/dt_mdot)    (code units)
  Real vw0;                  // wind speed (code units)
  Real r_inj, vol_inj;       // injection radius and analytic sphere volume
  Real gamma;
};
TurbTCGM tc;

// Plane-wave modes, one row per mode: kx, ky, kz, ax, ay, az, phase (a = a_n e_n).
// Held by pointer and freed in the finalize hook, before Kokkos::finalize().
constexpr int kNModeCols = 7;
struct TurbModes {
  int nmodes = 0;
  DvceArray2D<Real> modes;
};
TurbModes *turb = nullptr;

void AddUserSrcs(Mesh *pm, const Real bdt);
void InflowX1BC(Mesh *pm);
void SetBackgroundHeat(Mesh *pm, const Real time);
void FreeTurb(ParameterInput *pin, Mesh *pm);
void BuildTurb(Real sigv, Real lmin, Real lmax, int nmodes, int seed);

// Time (code) at which to evaluate HaloN for CGM at BH-frame position x, time t.
// exponential: uniform in x, so t itself. isothermal_hse: time at which that gas passes
// x = iso_x0 (d = d0 + v_bh t + x - iso_x0), clamped at d0 if iso_uniform.
KOKKOS_INLINE_FUNCTION
Real ArrivalT(const TurbTCGM &c, const Real t, const Real x) {
  if (c.ncgm_prof == 0) return t;
  const Real ta = t + (x - c.iso_x0)/c.v_bh;
  return c.iso_uniform ? fmax(ta, 0.0) : ta;
}

// NFW shape functions. The series avoid cancellation at small y (matters in single precision)
// ln(1 + y)/y
KOKKOS_INLINE_FUNCTION
Real NFWPot(const Real y) {
  return (y < 1.0e-3) ? 1.0 - y*(0.5 - y/3.0) : log1p(y)/y;
}
// [ln(1 + y) - y/(1 + y)]/y^2, -> 1/2 at y = 0
KOKKOS_INLINE_FUNCTION
Real NFWForce(const Real y) {
  if (y < 0.1) {
    return 1.0/2.0 - y*(2.0/3.0 - y*(3.0/4.0 - y*(4.0/5.0 - y*(5.0/6.0 - y*(6.0/7.0
           - y*(7.0/8.0))))));
  }
  return (log1p(y) - y/(1.0 + y))/(y*y);
}

// isothermal_hse: signed host acceleration a_x (code) at signed distance d (code)
KOKKOS_INLINE_FUNCTION
Real IsoAccel(const TurbTCGM &c, const Real d) {
  if (d == 0.0) return 0.0;
  const Real g = c.iso_GMm*NFWForce(fabs(d)/c.iso_rs)/(c.iso_rs*c.iso_rs);
  return (d > 0.0) ? -g : g;
}

// CGM density n_h [cm^-3] at arrival time ta (code), see ArrivalT
KOKKOS_INLINE_FUNCTION
Real HaloN(const TurbTCGM &c, const Real ta) {
  if (c.ncgm_prof == 0) return fmax(c.n_cgm0*exp(-ta/c.dt_ncgm), c.n_cgm_floor);
  const Real d = c.iso_d0 + c.v_bh*ta;
  return c.iso_n200*exp(c.iso_beta*(NFWPot(fabs(d)/c.iso_rs) - c.iso_lnc));
}

// isothermal_hse: host-gravity acceleration a_x (code) at BH-frame position x, time t
KOKKOS_INLINE_FUNCTION
Real HostAccel(const TurbTCGM &c, const Real t, const Real x) {
  const Real s = c.v_bh*t + x - c.iso_x0;
  if (c.iso_uniform && s <= 0.0) return 0.0;   // uniform gas: no force
  return IsoAccel(c, c.iso_d0 + s);
}

KOKKOS_INLINE_FUNCTION
Real MdotT(const Real t, const Real mdot0, const Real dt_mdot) {
  // return mdot0*exp(-t/dt_mdot);
  return mdot0;
}

// Turbulent velocity at pattern coordinates (xp, y, z)
KOKKOS_INLINE_FUNCTION
void TurbVel(const DvceArray2D<Real> &md, const int nm, const Real xp, const Real y,
             const Real z, Real &vx, Real &vy, Real &vz) {
  vx = 0.0; vy = 0.0; vz = 0.0;
  for (int n = 0; n < nm; ++n) {
    Real c = cos(md(n,0)*xp + md(n,1)*y + md(n,2)*z + md(n,6));
    vx += md(n,3)*c;
    vy += md(n,4)*c;
    vz += md(n,5)*c;
  }
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "turb_tcgm requires a <hydro> block" << std::endl;
    exit(EXIT_FAILURE);
  }
  if (pmbp->phydro->nscalars < 1) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "turb_tcgm needs <hydro>/nscalars >= 1 (scalar 0 = wind tracer)"
              << std::endl;
    exit(EXIT_FAILURE);
  }

  user_srcs_func = AddUserSrcs;
  user_bcs_func  = InflowX1BC;
  pgen_final_func = FreeTurb;

  // --- parameters -> code units ---
  auto *pu = pmbp->punit;
  Real m_bh  = pin->GetReal("problem", "M_bh");     // Msun
  Real mdot0 = pin->GetReal("problem", "Mdot0");    // Msun/yr
  Real sigv  = pin->GetReal("problem", "sigv");     // km/s
  Real t_cgm = pin->GetReal("problem", "T_cgm");    // K

  tc.gamma      = pin->GetReal("hydro", "gamma");
  tc.iso_uniform = false;
  tc.gm_bh      = pu->grav_constant()*m_bh*pu->msun();
  tc.eps        = pin->GetReal("problem", "epsilon");
  tc.v_bh       = pin->GetReal("problem", "v_bh");
  tc.rho_per_n  = pu->mu()*pu->atomic_mass_unit_cgs/pu->density_cgs();
  tc.t_cgm_code = t_cgm/pu->temperature_cgs();
  tc.n_cgm_floor = pin->GetOrAddReal("problem", "n_cgm_floor", 0.0);
  std::string prof = pin->GetOrAddString("problem", "ncgm_profile", "exponential");
  tc.grav = false;
  if (prof == "exponential") {
    tc.ncgm_prof = 0;
    tc.n_cgm0    = pin->GetReal("problem", "n_cgm0");
    tc.dt_ncgm   = pin->GetReal("problem", "dt_ncgm");
  } else if (prof == "isothermal_hse") {
    tc.ncgm_prof = 1;
    const Real m200 = pin->GetReal("problem", "halo_M200");    // Msun
    const Real r200 = pin->GetReal("problem", "halo_R200");    // kpc
    const Real c200 = pin->GetReal("problem", "halo_c200");
    const Real ne200 = pin->GetReal("problem", "halo_ne200");  // electrons, cm^-3
    const Real mu_e = pin->GetOrAddReal("problem", "halo_mu_e", 1.18);
    if (m200 <= 0.0 || r200 <= 0.0 || c200 <= 0.0 || ne200 <= 0.0 || mu_e <= 0.0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "turb_tcgm: isothermal_hse needs halo_M200, halo_R200, halo_c200, "
                << "halo_ne200, halo_mu_e > 0" << std::endl;
      exit(EXIT_FAILURE);
    }
    const Real mc = std::log(1.0 + c200) - c200/(1.0 + c200);
    tc.iso_rs   = r200/c200*pu->kpc();
    tc.iso_lnc  = std::log(1.0 + c200)/c200;
    tc.iso_GMm  = pu->grav_constant()*m200*pu->msun()/mc;
    tc.iso_beta = tc.iso_GMm/(tc.iso_rs*tc.t_cgm_code);   // t_cgm_code = c_iso^2
    tc.iso_n200 = ne200*mu_e/pu->mu();                    // rho = n_e mu_e m_u = n mu m_u
    tc.iso_d0   = pin->GetReal("problem", "halo_d0")*pu->kpc();
    tc.iso_uniform = pin->GetOrAddBoolean("problem", "halo_uniform_ic", false);
    tc.iso_x0 = tc.iso_uniform ? pmy_mesh_->mesh_size.x1max : 0.0;
    tc.grav = pin->GetOrAddBoolean("problem", "host_gravity", true);
    tc.n_cgm0  = HaloN(tc, 0.0);   // n met by the BH at t = 0 (for the log only)
    tc.dt_ncgm = 0.0;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "turb_tcgm: ncgm_profile must be 'exponential' or 'isothermal_hse', got '"
              << prof << "'" << std::endl;
    exit(EXIT_FAILURE);
  }
  tc.mdot0      = mdot0*pu->msun()/pu->yr();
  tc.dt_mdot    = pin->GetReal("problem", "dt_mdot");
  tc.vw0        = pin->GetReal("problem", "vw0");
  tc.r_inj      = pin->GetReal("problem", "r_inj");
  tc.vol_inj    = 4.0*M_PI*tc.r_inj*tc.r_inj*tc.r_inj/3.0;

  Real lmin   = pin->GetReal("problem", "turb_lmin");
  Real lmax   = pin->GetReal("problem", "turb_lmax");
  int nmodes  = pin->GetOrAddInteger("problem", "turb_nmodes", 1024);
  int seed    = pin->GetOrAddInteger("problem", "turb_seed", 1234);
  // Modes are needed by the inflow BC, so build them on restarts too.
  BuildTurb(sigv*pu->km_s(), lmin, lmax, nmodes, seed);

  if (global_variable::my_rank == 0) {
    std::cout << "turb_tcgm: G*M_bh = " << tc.gm_bh << ", Mdot0 = " << tc.mdot0
              << ", rho_cgm0 = " << tc.n_cgm0*tc.rho_per_n
              << ", dt_ncgm = " << tc.dt_ncgm
              << ", n_cgm_floor = " << tc.n_cgm_floor
              << ", ncgm_profile = " << prof
              << ", T_cgm[code] = " << tc.t_cgm_code
              << ", sigv[code] = " << sigv*pu->km_s() << std::endl;
  }
  if (global_variable::my_rank == 0) {
    std::cout << "turb_tcgm: host_gravity = "
              << (tc.grav ? "on" : "off")
              << ", c_iso^2[code] = " << tc.t_cgm_code
              << " (c_iso = " << std::sqrt(tc.t_cgm_code)/pu->km_s() << " km/s)" << std::endl;
  }
  if (global_variable::my_rank == 0 && tc.ncgm_prof == 1) {
    const Real mu_e = pin->GetReal("problem", "halo_mu_e");
    const Real ne_per_n = pu->mu()/mu_e;
    const Real n_c = tc.iso_n200*std::exp(tc.iso_beta*(1.0 - tc.iso_lnc));
    std::cout << "turb_tcgm: isothermal HSE halo: mu = " << pu->mu() << ", mu_e = " << mu_e
              << ", r_s = " << tc.iso_rs/pu->kpc() << " kpc, beta = " << tc.iso_beta
              << ", GM/m(c) = " << tc.iso_GMm << " (code), n_e(0) = " << n_c*ne_per_n
              << " cm^-3, d0 = " << tc.iso_d0/pu->kpc() << " kpc, t = 0 box: "
              << (tc.iso_uniform ? "uniform at n(d0), profile enters with the inflow" : "halo profile")
              << std::endl;
    if (!tc.grav) {
      std::cout << "### WARNING turb_tcgm: isothermal_hse with host_gravity = false is NOT "
                << "in hydrostatic balance" << std::endl;
    }
    // Balance check: a_x must equal c_iso^2 dln n/dd, here differenced from n(d) itself
    std::cout << "turb_tcgm: HSE check   d[kpc]   n_e[cm^-3]   n_tot[cm^-3]   P[erg/cm^3]"
              << "   a_x[code]   c_iso^2 dln n/dd[code]" << std::endl;
    const Real ds[] = {-20.0, 1.0, 5.0, 12.0, 20.0, 40.0, 63.0, 72.0, 96.19};
    for (Real dk : ds) {
      const Real d = dk*pu->kpc(), h = 0.02*std::fabs(d);
      const Real n0  = HaloN(tc, (d - tc.iso_d0)/tc.v_bh);
      const Real np  = HaloN(tc, (d + h - tc.iso_d0)/tc.v_bh);
      const Real nm1 = HaloN(tc, (d - h - tc.iso_d0)/tc.v_bh);
      std::cout << "turb_tcgm: HSE check " << dk << "  " << n0*ne_per_n << "  " << n0 << "  "
                << n0*tc.rho_per_n*tc.t_cgm_code*pu->pressure_cgs() << "  "
                << IsoAccel(tc, d) << "  "
                << tc.t_cgm_code*(std::log(np) - std::log(nm1))/(2.0*h) << std::endl;
    }
  }
  if (pin->GetOrAddBoolean("problem", "cgm_heat_balance", false)) {
    auto *psrc = pmbp->phydro->psrc;
    if (psrc == nullptr || !psrc->ism_cooling_subcycle || psrc->cool_mask) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "turb_tcgm: cgm_heat_balance needs ism_cooling with cooling_subcycle = "
                << "true and no cool_mask_scalar" << std::endl;
      exit(EXIT_FAILURE);
    }
    auto &ic = pmy_mesh_->mb_indcs;
    psrc->bg_heat = DvceArray2D<Real>("bg_heat", pmbp->nmb_thispack, ic.nx1 + 2*ic.ng);
    psrc->cool_bg_heat = true;
    SetBackgroundHeat(pmy_mesh_, pmy_mesh_->time);
    if (global_variable::my_rank == 0) {
      auto hq = Kokkos::create_mirror_view(psrc->bg_heat);
      Kokkos::deep_copy(hq, psrc->bg_heat);
      const Real e0 = tc.n_cgm0*tc.rho_per_n*tc.t_cgm_code/(tc.gamma - 1.0);
      std::cout << "turb_tcgm: cgm_heat_balance on: q+ (first cell) = " << hq(0,ic.is)
                << " (code), CGM e/q+ = " << e0/hq(0,ic.is)/pu->myr() << " Myr" << std::endl;
    }
  }
  if (restart) return;

  // --- initial conditions: CGM at -v_bh + turbulence, wind in r < r_inj ---
  auto &indcs = pmy_mesh_->mb_indcs;
  int is = indcs.is, ie = indcs.ie, nx1 = indcs.nx1;
  int js = indcs.js, je = indcs.je, nx2 = indcs.nx2;
  int ks = indcs.ks, ke = indcs.ke, nx3 = indcs.nx3;
  auto &size = pmbp->pmb->mb_size;
  auto &u0 = pmbp->phydro->u0;
  const int nhyd = pmbp->phydro->nhydro;
  const int nscal = pmbp->phydro->nscalars;
  const Real gm1 = tc.gamma - 1.0;

  const TurbTCGM c = tc;
  const Real rho_per_n = tc.rho_per_n;
  const Real t_cgm_code = tc.t_cgm_code;
  const Real v_bh    = tc.v_bh;
  const Real v_inj   = tc.vw0/std::sqrt(2.0);
  const Real rho_w   = MdotT(0.0, tc.mdot0, tc.dt_mdot)/(4.0*M_PI*SQR(tc.r_inj)*v_inj);
  const Real p_w     = rho_w*SQR(v_inj)/tc.gamma;
  const Real r_inj   = tc.r_inj;
  auto md = turb->modes;
  const int nm = turb->nmodes;

  par_for("turb_tcgm_ic", DevExeSpace(), 0, pmbp->nmb_thispack-1, ks, ke, js, je, is, ie,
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
      rho = HaloN(c, ArrivalT(c, 0.0, x))*rho_per_n;
      p = rho*t_cgm_code;  s = 0.0;
      TurbVel(md, nm, x, y, z, vx, vy, vz);
      vx -= v_bh;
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
//! \fn void BuildTurb()
//! \brief Draw the plane-wave modes on the host (same seed -> same modes on every rank)
//! and copy them to the device.

void BuildTurb(Real sigv, Real lmin, Real lmax, int nmodes, int seed) {
  if (nmodes < 1 || lmin <= 0.0 || lmax <= lmin) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "turb_tcgm needs turb_nmodes >= 1 and 0 < turb_lmin < turb_lmax"
              << std::endl;
    exit(EXIT_FAILURE);
  }
  const double kmin = 2.0*M_PI/lmax, kmax = 2.0*M_PI/lmin;
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> unif(0.0, 1.0);

  std::vector<double> h(static_cast<size_t>(nmodes)*kNModeCols);
  double sum_a2 = 0.0;
  for (int n = 0; n < nmodes; ++n) {
    double kmag = kmin*std::pow(kmax/kmin, (n + 0.5)/nmodes);
    // isotropic direction
    double mu  = 2.0*unif(gen) - 1.0;
    double phk = 2.0*M_PI*unif(gen);
    double st  = std::sqrt(1.0 - mu*mu);
    double kh[3] = {st*std::cos(phk), st*std::sin(phk), mu};
    // orthonormal basis (e1, e2) of the plane perpendicular to k
    double ref[3] = {0.0, 0.0, 1.0};
    if (std::fabs(kh[2]) > 0.9) { ref[0] = 1.0; ref[2] = 0.0; }
    double e1[3] = {kh[1]*ref[2] - kh[2]*ref[1],
                    kh[2]*ref[0] - kh[0]*ref[2],
                    kh[0]*ref[1] - kh[1]*ref[0]};
    double e1n = std::sqrt(e1[0]*e1[0] + e1[1]*e1[1] + e1[2]*e1[2]);
    for (double &c : e1) c /= e1n;
    double e2[3] = {kh[1]*e1[2] - kh[2]*e1[1],
                    kh[2]*e1[0] - kh[0]*e1[2],
                    kh[0]*e1[1] - kh[1]*e1[0]};
    double psi   = 2.0*M_PI*unif(gen);   // polarisation angle
    double phase = 2.0*M_PI*unif(gen);
    double a     = std::pow(kmag, -1.0/3.0);
    sum_a2 += a*a;

    double *row = &h[static_cast<size_t>(n)*kNModeCols];
    for (int d = 0; d < 3; ++d) {
      row[d]     = kmag*kh[d];
      row[3 + d] = a*(std::cos(psi)*e1[d] + std::sin(psi)*e2[d]);
    }
    row[6] = phase;
  }
  const double norm = sigv/std::sqrt(0.5*sum_a2);   // <|v|^2> = sum a^2/2 = sigv^2

  if (turb == nullptr) turb = new TurbModes;
  turb->nmodes = nmodes;
  turb->modes = DvceArray2D<Real>("turb_modes", nmodes, kNModeCols);
  auto hm = Kokkos::create_mirror_view(turb->modes);
  for (int n = 0; n < nmodes; ++n) {
    for (int c = 0; c < kNModeCols; ++c) {
      double v = h[static_cast<size_t>(n)*kNModeCols + c];
      if (c >= 3 && c < 6) v *= norm;
      hm(n,c) = static_cast<Real>(v);
    }
  }
  Kokkos::deep_copy(turb->modes, hm);

  if (global_variable::my_rank == 0) {
    std::cout << "turb_tcgm: " << nmodes << " plane-wave modes, k in [" << kmin << ", "
              << kmax << "], sigv[code] = " << sigv << std::endl;
  }
}

void FreeTurb(ParameterInput *pin, Mesh *pm) {
  delete turb;
  turb = nullptr;
}

//----------------------------------------------------------------------------------------
//! \fn void SetBackgroundHeat()
//! \brief q+(x1) = net cooling rate per volume of the imposed CGM at the given time, in all
//! cells incl. ghosts. Uses the cooling kernels' own rate, so the balance is exact.

void SetBackgroundHeat(Mesh *pm, const Real time) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, nx1 = indcs.nx1, n1 = nx1 + 2*indcs.ng;
  auto &size = pmbp->pmb->mb_size;
  auto qbg = pmbp->phydro->psrc->bg_heat;
  const CoolRateFn rate = pmbp->phydro->psrc->MakeCoolRate();
  const TurbTCGM c = tc;
  par_for("turb_tcgm_bgheat", DevExeSpace(), 0, pmbp->nmb_thispack-1, 0, n1-1,
  KOKKOS_LAMBDA(int m, int i) {
    const Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    const Real rho = HaloN(c, ArrivalT(c, time, x))*c.rho_per_n;
    qbg(m,i) = rate(rho, c.t_cgm_code, 0.0);
  });
}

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

  const Real gm_bh = tc.gm_bh;
  const Real eps2  = tc.eps*tc.eps;
  const Real r_inj = tc.r_inj;
  const Real gm1   = tc.gamma - 1.0;
  const Real time  = pm->time;
  const Real v_inj = tc.vw0/std::sqrt(2.0);
  // r_inj = 0 switches the wind off (no injection cells)
  const Real s_rho = (tc.vol_inj > 0.0) ? MdotT(time, tc.mdot0, tc.dt_mdot)/tc.vol_inj
                                        : 0.0;
  // kinetic + thermal energy of the injected gas, with c_s = v_inj
  const Real s_e   = s_rho*SQR(v_inj)*(0.5 + 1.0/(tc.gamma*gm1));

  par_for("turb_tcgm_srcs", DevExeSpace(), 0, pmbp->nmb_thispack-1, ks, ke, js, je, is, ie,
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

  // cooling is applied after the RK stages, i.e. on the state at time + dt
  if (pmbp->phydro->psrc != nullptr && pmbp->phydro->psrc->cool_bg_heat) {
    SetBackgroundHeat(pm, time + pm->dt);
  }

  // Host gravity: holds the frozen-in halo profile hydrostatic in the host frame. Its own
  // kernel, so runs without host_gravity execute exactly the code above.
  if (!tc.grav) return;
  const TurbTCGM c = tc;
  par_for("turb_tcgm_hostgrav", DevExeSpace(), 0, pmbp->nmb_thispack-1, ks, ke, js, je,
          is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    const Real ax  = HostAccel(c, time, x);
    const Real rho = w0(m,IDN,k,j,i);
    u0(m,IM1,k,j,i) += bdt*rho*ax;
    u0(m,IEN,k,j,i) += bdt*rho*w0(m,IVX,k,j,i)*ax;
  });
}

//----------------------------------------------------------------------------------------
//! \fn void InflowX1BC()
//! \brief Outer-x1 ghosts: CGM at n_cgm(t), T_cgm, velocity -v_bh + turbulence at
//! x' = x + v_bh t, tracer 0. Fills all j,k (incl. ghosts) of the outer-x1 ghost slab.
//! Sets w0 and u0 directly (ideal gas), only on blocks whose outer-x1 face is user.

void InflowX1BC(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int ng = indcs.ng;
  const int is = indcs.is, ie = indcs.ie, nx1 = indcs.nx1;
  const int js = indcs.js, nx2 = indcs.nx2;
  const int ks = indcs.ks, nx3 = indcs.nx3;
  const int n2 = (nx2 > 1) ? (nx2 + 2*ng) : 1;
  const int n3 = (nx3 > 1) ? (nx3 + 2*ng) : 1;
  auto &size = pmbp->pmb->mb_size;
  auto &mb_bcs = pmbp->pmb->mb_bcs;
  auto &u0 = pmbp->phydro->u0;
  auto &w0 = pmbp->phydro->w0;
  const int nhyd = pmbp->phydro->nhydro;
  const int nscal = pmbp->phydro->nscalars;

  const Real time  = pm->time;
  const TurbTCGM c = tc;
  const Real rho_per_n = tc.rho_per_n;
  const Real eint_per_rho = tc.t_cgm_code/(tc.gamma - 1.0);
  const Real v_bh  = tc.v_bh;
  const Real shift = tc.v_bh*time;   // gas moves at -v_bh: frozen pattern f(x + v_bh t)
  auto md = turb->modes;
  const int nm = turb->nmodes;

  par_for("turb_tcgm_ox1", DevExeSpace(), 0, pmbp->nmb_thispack-1, 0, n3-1, 0, n2-1,
          0, ng-1,
  KOKKOS_LAMBDA(int m, int k, int j, int ii) {
    if (mb_bcs.d_view(m, BoundaryFace::outer_x1) != BoundaryFlag::user) return;
    const int i = ie + 1 + ii;
    Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    Real y = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    Real z = CellCenterX(k-ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
    Real vx, vy, vz;
    TurbVel(md, nm, x + shift, y, z, vx, vy, vz);
    vx -= v_bh;
    const Real rho  = HaloN(c, ArrivalT(c, time, x))*rho_per_n;
    const Real eint = rho*eint_per_rho;   // P = n_h k T_cgm

    w0(m,IDN,k,j,i) = rho;
    w0(m,IVX,k,j,i) = vx;
    w0(m,IVY,k,j,i) = vy;
    w0(m,IVZ,k,j,i) = vz;
    w0(m,IEN,k,j,i) = eint;
    u0(m,IDN,k,j,i) = rho;
    u0(m,IM1,k,j,i) = rho*vx;
    u0(m,IM2,k,j,i) = rho*vy;
    u0(m,IM3,k,j,i) = rho*vz;
    u0(m,IEN,k,j,i) = eint + 0.5*rho*(vx*vx + vy*vy + vz*vz);
    for (int n = nhyd; n < nhyd+nscal; ++n) {
      w0(m,n,k,j,i) = 0.0;
      u0(m,n,k,j,i) = 0.0;
    }
  });
}

}  // namespace