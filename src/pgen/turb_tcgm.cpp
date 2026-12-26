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
//!           ncgm_profile = analytic instead uses the density history met by the BH,
//!             n_bh(t) = ncgm_exp_n exp(-t/ncgm_exp_t)
//!                     + ncgm_gauss_n exp[-(t - ncgm_gauss_t)^2 / (2 ncgm_gauss_s^2)]
//!                     + n_cgm_floor        (times in Myr, densities in cm^-3),
//!           frozen into the inflowing CGM: gas a distance x > 0 ahead of the BH at time t
//!           reaches it at t + x/v_bh, so n(x,t) = n_bh(t + max(x,0)/v_bh). This sets
//!           both the outer-x1 ghosts and the t = 0 upstream state (downstream: n_bh(0)).
//!           ncgm_frozen = true (exponential only; default false) freezes the exponential
//!           profile into the inflow the same way: n(x,t) = n_bh(t + max(x,0)/v_bh).
//!           ncgm_profile = analytic_patch is 'analytic' (Gaussian optional, default 0)
//!           plus a cool, pressure-confined patch added to the density only,
//!             n_p(t) = ncgm_patch_n 0.5 [tanh((t-ncgm_patch_t1)/ncgm_patch_w)
//!                                      - tanh((t-ncgm_patch_t2)/ncgm_patch_w)]  (Myr),
//!           n = n_h + n_p, P = n_h k T_cgm (so T = T_cgm n_h/(n_h + n_p) in the patch).
//!  - Host:  host_gravity = true adds the body force that holds the halo hydrostatic in
//!           the host frame, a_x = c_iso^2 d ln n_h/d d, at d = v_bh t + x (d < 0: a_x = 0,
//!           where the t = 0 gas behind the BH is uniform). c_iso^2 = k T_cgm/(mu m_u).
//!           Momentum source rho a_x, energy source rho v_x a_x, on all gas. Needs a
//!           frozen-in profile. host_gravity_force = halo (default) applies this field;
//!           = balanced divides by n_h + n_p instead of n_h (a_x = (1/rho) dP/dx of the
//!           imposed profile), which also holds the patch in place. Off by default.
//!  - NFW:   ncgm_profile = nfw_hydrostatic: isothermal (T_cgm) gas in hydrostatic balance
//!           in an NFW halo, at host-centric distance d = nfw_d0 + v_bh t + x (kpc), for
//!           the whole box (no clamp behind the BH):
//!             n(d) = nfw_nR exp{nfw_A [ln(1 + d/nfw_rs)/d - ln(1 + nfw_c)/nfw_R200]},
//!           with n(d < nfw_dcap) = n(nfw_dcap). With host_gravity = true the force is the
//!           NFW field a_x = -nfw_GMm [ln(1 + y) - y/(1 + y)]/d^2, y = d/nfw_rs, where
//!           nfw_GMm = G M_200/m(c) (code), and a_x = 0 for d < nfw_dcap. Balance needs
//!           nfw_A = nfw_GMm/c_iso^2 (the ratio is printed at start-up).
//!  - Iso:   ncgm_profile = isothermal_hse: closed-form isothermal (T_cgm) gas in hydrostatic
//!           balance in an NFW halo. All constants follow from the halo inputs halo_M200
//!           [Msun], halo_R200 [kpc], halo_c200, halo_ne200 [cm^-3, electrons], halo_mu_e:
//!             n(d) = n_200 exp{beta [ln(1 + y)/y - ln(1 + c)/c]},   y = |d|/r_s,
//!             beta = G M_200/(m(c) r_s c_iso^2),   m(c) = ln(1 + c) - c/(1 + c),
//!             a_x  = -sign(d) [G M_200/m(c)] [ln(1 + y) - y/(1 + y)]/d^2,
//!           with r_s = R_200/c, d = halo_d0 + v_bh t + x (halo_d0 in kpc), and total
//!           density n_200 = halo_ne200 mu_e/mu. Finite at d = 0, so there is no inner cap;
//!           gas on the far side of the host centre (d < 0) mirrors the near side.
//!           Planar, as for nfw_hydrostatic: d is measured along the BH path only.
//!           host_gravity defaults to true for this profile (false breaks the balance).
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

namespace {

struct TurbTCGM {
  Real gm_bh, eps;           // G*M_bh and softening length (code units)
  Real v_bh;                 // BH speed; CGM flows in at -v_bh x_hat
  Real n_cgm0, dt_ncgm;      // n_cgm(t) = n_cgm0 exp(-t/dt_ncgm)   [cm^-3]
  Real n_cgm_floor;          // n_cgm(t) >= n_cgm_floor (0 = no floor)  [cm^-3]
  int ncgm_prof;             // 0 = exponential, 1 = analytic, 2 = analytic_patch, 3 = nfw,
                             // 4 = isothermal_hse
  bool frozen;               // profile frozen into the inflow: n(x,t) = n_bh(t + x/v_bh)
  Real pa_ne, pa_te;         // analytic: exponential term [cm^-3], e-fold time (code)
  Real pa_ng, pa_tg, pa_sg;  // analytic: Gaussian peak [cm^-3], centre, sigma (code)
  Real pp_n, pp_t1, pp_t2, pp_w;  // patch: density [cm^-3], start, end, edge width (code)
  int grav;                  // host gravity: 0 off, 1 halo field, 2 balanced (incl. patch)
  Real nfw_nR, nfw_A, nfw_rs;     // NFW: n at R_200 [cm^-3], A = GM/(m(c) c_iso^2), r_s [kpc]
  Real nfw_lncR, nfw_d0;          // ln(1 + c)/R_200 [1/kpc]; d at x = 0, t = 0 [kpc]
  Real nfw_dcap, nfw_GMm;         // flat (no force) for d < dcap [kpc]; G M_200/m(c) [code]
  Real iso_n200, iso_beta;        // isothermal_hse: total n at R_200 [cm^-3], beta
  Real iso_rs, iso_lnc;           // r_s (code), ln(1 + c)/c
  Real iso_d0, iso_GMm;           // d at x = 0, t = 0 (code); G M_200/m(c) (code)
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
void FreeTurb(ParameterInput *pin, Mesh *pm);
void BuildTurb(Real sigv, Real lmin, Real lmax, int nmodes, int seed);

// Time (code) at which CGM at distance x ahead of the BH at time t reaches the BH.
// Gas behind the BH (x < 0) takes the value at t (at t = 0: n_bh(0), uniform).
KOKKOS_INLINE_FUNCTION
Real ArrivalT(const TurbTCGM &c, const Real t, const Real x) {
  if (c.ncgm_prof == 0 && !c.frozen) return t;
  if (c.ncgm_prof >= 3) return t + x/c.v_bh;   // NFW: d = d0 + v_bh t + x everywhere
  return t + fmax(x, 0.0)/c.v_bh;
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

// Halo density n_h [cm^-3] met by the BH at time ta (code), and dn_h/dta
KOKKOS_INLINE_FUNCTION
void HaloN(const TurbTCGM &c, const Real ta, Real &nh, Real &dnh) {
  if (c.ncgm_prof == 0) {
    const Real ne = c.n_cgm0*exp(-ta/c.dt_ncgm);
    if (ne >= c.n_cgm_floor) {
      nh = ne;  dnh = -ne/c.dt_ncgm;
    } else {
      nh = c.n_cgm_floor;  dnh = 0.0;
    }
    return;
  }
  if (c.ncgm_prof == 3) {   // NFW: d = d0 + v_bh ta, flat below dcap
    const Real d  = c.nfw_d0 + c.v_bh*ta;
    const Real de = fmax(d, c.nfw_dcap);
    const Real lg = log(1.0 + de/c.nfw_rs);
    nh  = c.nfw_nR*exp(c.nfw_A*(lg/de - c.nfw_lncR));
    dnh = (d < c.nfw_dcap) ? 0.0
          : c.v_bh*nh*c.nfw_A*(1.0/((c.nfw_rs + d)*d) - lg/(d*d));
    return;
  }
  if (c.ncgm_prof == 4) {   // isothermal_hse; dn/dd = n a_x/c_iso^2
    const Real d = c.iso_d0 + c.v_bh*ta;
    nh  = c.iso_n200*exp(c.iso_beta*(NFWPot(fabs(d)/c.iso_rs) - c.iso_lnc));
    dnh = c.v_bh*nh*IsoAccel(c, d)/c.t_cgm_code;
    return;
  }
  const Real ee = c.pa_ne*exp(-ta/c.pa_te);
  const Real dg = (ta - c.pa_tg)/c.pa_sg;
  const Real gg = c.pa_ng*exp(-0.5*dg*dg);
  nh  = ee + gg + c.n_cgm_floor;
  dnh = -ee/c.pa_te - gg*dg/c.pa_sg;
}

// Cool patch density n_p [cm^-3] met by the BH at time ta (code); 0 unless analytic_patch
KOKKOS_INLINE_FUNCTION
Real PatchN(const TurbTCGM &c, const Real ta) {
  if (c.ncgm_prof != 2) return 0.0;
  return c.pp_n*0.5*(tanh((ta - c.pp_t1)/c.pp_w) - tanh((ta - c.pp_t2)/c.pp_w));
}

// Host-gravity acceleration a_x (code) at BH-frame position x, time t. The halo profile
// n_h(d) is frozen in the host frame at d = v_bh t + x; a_x = c_iso^2 d ln n_h / d d.
KOKKOS_INLINE_FUNCTION
Real HostAccel(const TurbTCGM &c, const Real t, const Real x) {
  if (c.grav != 0 && c.ncgm_prof == 3) {   // NFW field, zero inside the cap
    const Real d = c.nfw_d0 + c.v_bh*t + x;
    if (d < c.nfw_dcap) return 0.0;
    const Real y = d/c.nfw_rs;
    return -c.nfw_GMm*(log(1.0 + y) - y/(1.0 + y))/(d*d);
  }
  if (c.grav != 0 && c.ncgm_prof == 4) return IsoAccel(c, c.iso_d0 + c.v_bh*t + x);
  const Real ta = t + x/c.v_bh;
  if (c.grav == 0 || ta <= 0.0) return 0.0;
  Real nh, dnh;
  HaloN(c, ta, nh, dnh);
  const Real nden = (c.grav == 2) ? nh + PatchN(c, ta) : nh;
  return c.t_cgm_code*dnh/(c.v_bh*nden);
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
  tc.gm_bh      = pu->grav_constant()*m_bh*pu->msun();
  tc.eps        = pin->GetReal("problem", "epsilon");
  tc.v_bh       = pin->GetReal("problem", "v_bh");
  tc.rho_per_n  = pu->mu()*pu->atomic_mass_unit_cgs/pu->density_cgs();
  tc.t_cgm_code = t_cgm/pu->temperature_cgs();
  tc.n_cgm_floor = pin->GetOrAddReal("problem", "n_cgm_floor", 0.0);
  std::string prof = pin->GetOrAddString("problem", "ncgm_profile", "exponential");
  tc.frozen = true;
  tc.pp_n = 0.0;  tc.pp_t1 = 0.0;  tc.pp_t2 = 0.0;  tc.pp_w = 1.0;
  if (prof == "exponential") {
    tc.ncgm_prof = 0;
    tc.frozen    = pin->GetOrAddBoolean("problem", "ncgm_frozen", false);
    tc.n_cgm0    = pin->GetReal("problem", "n_cgm0");
    tc.dt_ncgm   = pin->GetReal("problem", "dt_ncgm");
  } else if (prof == "analytic" || prof == "analytic_patch") {
    const Real myr = pu->myr();
    const bool patch = (prof == "analytic_patch");
    tc.ncgm_prof = patch ? 2 : 1;
    tc.pa_ne = pin->GetReal("problem", "ncgm_exp_n");
    tc.pa_te = pin->GetReal("problem", "ncgm_exp_t")*myr;
    if (patch) {   // Gaussian term optional here
      tc.pa_ng = pin->GetOrAddReal("problem", "ncgm_gauss_n", 0.0);
      tc.pa_tg = pin->GetOrAddReal("problem", "ncgm_gauss_t", 0.0)*myr;
      tc.pa_sg = pin->GetOrAddReal("problem", "ncgm_gauss_s", 1.0)*myr;
      tc.pp_n  = pin->GetReal("problem", "ncgm_patch_n");
      tc.pp_t1 = pin->GetReal("problem", "ncgm_patch_t1")*myr;
      tc.pp_t2 = pin->GetReal("problem", "ncgm_patch_t2")*myr;
      tc.pp_w  = pin->GetReal("problem", "ncgm_patch_w")*myr;
    } else {
      tc.pa_ng = pin->GetReal("problem", "ncgm_gauss_n");
      tc.pa_tg = pin->GetReal("problem", "ncgm_gauss_t")*myr;
      tc.pa_sg = pin->GetReal("problem", "ncgm_gauss_s")*myr;
    }
    tc.n_cgm0  = tc.pa_ne + tc.pa_ng*std::exp(-0.5*SQR(tc.pa_tg/tc.pa_sg))
                 + tc.n_cgm_floor;   // n met by the BH at t = 0 (for the log only)
    tc.dt_ncgm = tc.pa_te;
  } else if (prof == "nfw_hydrostatic") {
    tc.ncgm_prof = 3;
    tc.nfw_nR   = pin->GetReal("problem", "nfw_nR");
    tc.nfw_A    = pin->GetReal("problem", "nfw_A");
    tc.nfw_rs   = pin->GetReal("problem", "nfw_rs");
    tc.nfw_lncR = std::log(1.0 + pin->GetReal("problem", "nfw_c"))
                  /pin->GetReal("problem", "nfw_R200");
    tc.nfw_d0   = pin->GetReal("problem", "nfw_d0");
    tc.nfw_dcap = pin->GetReal("problem", "nfw_dcap");
    tc.nfw_GMm  = pin->GetReal("problem", "nfw_GMm");
    Real nh0, dnh0;
    HaloN(tc, 0.0, nh0, dnh0);
    tc.n_cgm0  = nh0;   // n met by the BH at t = 0 (for the log only)
    tc.dt_ncgm = 0.0;
  } else if (prof == "isothermal_hse") {
    tc.ncgm_prof = 4;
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
    Real nh0, dnh0;
    HaloN(tc, 0.0, nh0, dnh0);
    tc.n_cgm0  = nh0;   // n met by the BH at t = 0 (for the log only)
    tc.dt_ncgm = 0.0;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "turb_tcgm: ncgm_profile must be 'exponential', 'analytic', "
              << "'analytic_patch', 'nfw_hydrostatic' or 'isothermal_hse', got '"
              << prof << "'" << std::endl;
    exit(EXIT_FAILURE);
  }
  tc.grav = 0;
  if (pin->GetOrAddBoolean("problem", "host_gravity", tc.ncgm_prof == 4)) {
    std::string gf = pin->GetOrAddString("problem", "host_gravity_force", "halo");
    if (gf == "halo") {
      tc.grav = 1;
    } else if (gf == "balanced") {
      tc.grav = 2;
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "turb_tcgm: host_gravity_force must be 'halo' or 'balanced', got '"
                << gf << "'" << std::endl;
      exit(EXIT_FAILURE);
    }
    if (!tc.frozen) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "turb_tcgm: host_gravity needs a frozen-in profile; set "
                << "ncgm_frozen = true for ncgm_profile = exponential" << std::endl;
      exit(EXIT_FAILURE);
    }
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
  if (global_variable::my_rank == 0 && tc.ncgm_prof == 1) {
    std::cout << "turb_tcgm: analytic n_bh(t) = " << tc.pa_ne << " exp(-t/"
              << tc.pa_te/pu->myr() << " Myr) + " << tc.pa_ng << " exp(-(t-"
              << tc.pa_tg/pu->myr() << " Myr)^2/(2*" << tc.pa_sg/pu->myr()
              << " Myr^2)) + " << tc.n_cgm_floor << " cm^-3" << std::endl;
  }
  if (global_variable::my_rank == 0 && tc.ncgm_prof == 2) {
    std::cout << "turb_tcgm: patch n_p(t) = " << tc.pp_n << " * 0.5 [tanh((t-"
              << tc.pp_t1/pu->myr() << ")/" << tc.pp_w/pu->myr() << ") - tanh((t-"
              << tc.pp_t2/pu->myr() << ")/" << tc.pp_w/pu->myr()
              << ")] cm^-3 (t in Myr); P = n_h k T_cgm" << std::endl;
  }
  if (global_variable::my_rank == 0 && tc.ncgm_prof == 0) {
    std::cout << "turb_tcgm: ncgm_frozen = " << (tc.frozen ? "true" : "false") << std::endl;
  }
  if (global_variable::my_rank == 0) {
    std::cout << "turb_tcgm: host_gravity = "
              << (tc.grav == 0 ? "off" : (tc.grav == 1 ? "halo" : "balanced"))
              << ", c_iso^2[code] = " << tc.t_cgm_code
              << " (c_iso = " << std::sqrt(tc.t_cgm_code)/pu->km_s() << " km/s)" << std::endl;
  }
  if (global_variable::my_rank == 0 && tc.grav != 0 && tc.ncgm_prof != 4) {
    // Unit check: a_x at a few (x, t), from the same function the source term uses
    const Real to_kms_myr = pu->myr()/pu->km_s();   // code accel -> km/s per Myr
    const Real xs[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, -2.0, -30.0, -30.0};
    const Real ts_myr[] = {0.5, 3.0, 6.0, 10.0, 12.0, 15.0, 20.0, 40.0, 0.0, 10.0, 10.0,
                           40.0};
    std::cout << "turb_tcgm: host-gravity check   x[kpc]   t[Myr]   d/v_bh[Myr]"
              << "   n_h[cm^-3]   n_p[cm^-3]   a_x[code]   a_x[km/s/Myr]" << std::endl;
    for (int n = 0; n < 12; ++n) {
      const Real t = ts_myr[n]*pu->myr();
      const Real ta = t + xs[n]/tc.v_bh;
      Real nh = 0.0, dnh = 0.0, np = 0.0;
      if (ta > 0.0) { HaloN(tc, ta, nh, dnh);  np = PatchN(tc, ta); }
      const Real ax = HostAccel(tc, t, xs[n]);
      std::cout << "turb_tcgm: host-gravity check " << xs[n] << "  " << ts_myr[n] << "  "
                << ta/pu->myr() << "  " << nh << "  " << np << "  " << ax << "  "
                << ax*to_kms_myr << std::endl;
    }
  }
  if (global_variable::my_rank == 0 && tc.ncgm_prof == 3) {
    const Real to_kms_myr = pu->myr()/pu->km_s();
    std::cout << "turb_tcgm: NFW n(d) = " << tc.nfw_nR << " exp{" << tc.nfw_A
              << " [ln(1+d/" << tc.nfw_rs << ")/d - " << tc.nfw_lncR << "]}, d = "
              << tc.nfw_d0 << " + v_bh t + x, flat for d < " << tc.nfw_dcap
              << " kpc; GMm = " << tc.nfw_GMm << ", GMm/(A c_iso^2) = "
              << tc.nfw_GMm/(tc.nfw_A*tc.t_cgm_code) << std::endl;
    std::cout << "turb_tcgm: NFW check   d[kpc]   n[cm^-3]   a_x[code]   a_x[km/s/Myr]"
              << "   c_iso^2 dln n/dd[code]" << std::endl;
    const Real ds[] = {3.0, 5.0, 12.031, 22.0, 42.0, 72.031};
    for (Real d : ds) {
      const Real ta = (d - tc.nfw_d0)/tc.v_bh;   // x = 0, t = ta
      Real nh, dnh;
      HaloN(tc, ta, nh, dnh);
      const Real ax = HostAccel(tc, ta, 0.0);
      std::cout << "turb_tcgm: NFW check " << d << "  " << nh << "  " << ax << "  "
                << ax*to_kms_myr << "  " << tc.t_cgm_code*dnh/(tc.v_bh*nh) << std::endl;
    }
  }
  if (global_variable::my_rank == 0 && tc.ncgm_prof == 4) {
    const Real mu_e = pin->GetReal("problem", "halo_mu_e");
    const Real ne_per_n = pu->mu()/mu_e;
    const Real n_c = tc.iso_n200*std::exp(tc.iso_beta*(1.0 - tc.iso_lnc));
    std::cout << "turb_tcgm: isothermal HSE halo: mu = " << pu->mu() << ", mu_e = " << mu_e
              << ", r_s = " << tc.iso_rs/pu->kpc() << " kpc, beta = " << tc.iso_beta
              << ", GM/m(c) = " << tc.iso_GMm << " (code), n_e(0) = " << n_c*ne_per_n
              << " cm^-3, d0 = " << tc.iso_d0/pu->kpc() << " kpc" << std::endl;
    if (tc.grav == 0) {
      std::cout << "### WARNING turb_tcgm: isothermal_hse with host_gravity = false is NOT "
                << "in hydrostatic balance" << std::endl;
    }
    // Balance check: a_x must equal c_iso^2 dln n/dd, here differenced from n(d) itself
    std::cout << "turb_tcgm: HSE check   d[kpc]   n_e[cm^-3]   n_tot[cm^-3]   P[erg/cm^3]"
              << "   a_x[code]   c_iso^2 dln n/dd[code]" << std::endl;
    const Real ds[] = {-20.0, 1.0, 5.0, 12.0, 20.0, 40.0, 63.0, 72.0, 96.19};
    for (Real dk : ds) {
      const Real d = dk*pu->kpc(), h = 0.02*std::fabs(d);
      Real n0, np, nm1, dum;
      HaloN(tc, (d - tc.iso_d0)/tc.v_bh, n0, dum);
      HaloN(tc, (d + h - tc.iso_d0)/tc.v_bh, np, dum);
      HaloN(tc, (d - h - tc.iso_d0)/tc.v_bh, nm1, dum);
      std::cout << "turb_tcgm: HSE check " << dk << "  " << n0*ne_per_n << "  " << n0 << "  "
                << n0*tc.rho_per_n*tc.t_cgm_code*pu->pressure_cgs() << "  "
                << IsoAccel(tc, d) << "  "
                << tc.t_cgm_code*(std::log(np) - std::log(nm1))/(2.0*h) << std::endl;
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
      const Real ta = ArrivalT(c, 0.0, x);
      Real nh, dnh;
      HaloN(c, ta, nh, dnh);
      const Real rho_h = nh*rho_per_n;
      rho = rho_h + PatchN(c, ta)*rho_per_n;  p = rho_h*t_cgm_code;  s = 0.0;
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

  // Host gravity: holds the frozen-in halo profile hydrostatic in the host frame. Its own
  // kernel, so runs without host_gravity execute exactly the code above.
  if (tc.grav == 0) return;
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
    const Real ta = ArrivalT(c, time, x);
    Real nh, dnh;
    HaloN(c, ta, nh, dnh);
    const Real rho_h = nh*rho_per_n;
    const Real rho  = rho_h + PatchN(c, ta)*rho_per_n;
    const Real eint = rho_h*eint_per_rho;   // P = n_h k T_cgm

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