#ifndef SRCTERMS_ISMCOOLING_HPP_
#define SRCTERMS_ISMCOOLING_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ismcooling.hpp
//! \brief Functions to implement ISM cooling and its temperature derivative.

#include <cfloat>

#include "athena.hpp"

//----------------------------------------------------------------------------------------
//! \fn Real ISMCoolFn()
//! \brief SPEX cooling curve, taken from Table 2 of Schure et al, A&A 508, 751 (2009)

KOKKOS_INLINE_FUNCTION
Real ISMCoolFn(Real temp) {
  // original data from Shure et al. paper, covers 4.12 < logt < 8.16
  const float lhd[102] = {
      -22.5977, -21.9689, -21.5972, -21.4615, -21.4789, -21.5497, -21.6211, -21.6595,
      -21.6426, -21.5688, -21.4771, -21.3755, -21.2693, -21.1644, -21.0658, -20.9778,
      -20.8986, -20.8281, -20.7700, -20.7223, -20.6888, -20.6739, -20.6815, -20.7051,
      -20.7229, -20.7208, -20.7058, -20.6896, -20.6797, -20.6749, -20.6709, -20.6748,
      -20.7089, -20.8031, -20.9647, -21.1482, -21.2932, -21.3767, -21.4129, -21.4291,
      -21.4538, -21.5055, -21.5740, -21.6300, -21.6615, -21.6766, -21.6886, -21.7073,
      -21.7304, -21.7491, -21.7607, -21.7701, -21.7877, -21.8243, -21.8875, -21.9738,
      -22.0671, -22.1537, -22.2265, -22.2821, -22.3213, -22.3462, -22.3587, -22.3622,
      -22.3590, -22.3512, -22.3420, -22.3342, -22.3312, -22.3346, -22.3445, -22.3595,
      -22.3780, -22.4007, -22.4289, -22.4625, -22.4995, -22.5353, -22.5659, -22.5895,
      -22.6059, -22.6161, -22.6208, -22.6213, -22.6184, -22.6126, -22.6045, -22.5945,
      -22.5831, -22.5707, -22.5573, -22.5434, -22.5287, -22.5140, -22.4992, -22.4844,
      -22.4695, -22.4543, -22.4392, -22.4237, -22.4087, -22.3928};

  Real logt = log10(temp);

  // for temperatures less than 10^4.2 K, use Koyama & Inutsuka (2002)
  if (logt <= 4.2) {
    return (2.0e-19*exp(-1.184e5/(temp + 1.0e3)) + 2.8e-28*sqrt(temp)*exp(-92.0/temp));
  }

  // for temperatures above 10^8.15 use CGOLS fit
  if (logt > 8.15) {
    return pow(10.0, (0.45*logt - 26.065));
  }

  // in between values of 4.2 < log(T) < 8.15
  // linear interpolation of tabulated SPEX cooling rate
  int ipps  = static_cast<int>(25.0*logt) - 103;
  ipps = (ipps < 100)? ipps : 100;
  ipps = (ipps > 0 )? ipps : 0;
  Real x0 = 4.12 + 0.04*static_cast<Real>(ipps);
  Real dx = logt - x0;
  Real logcool = (lhd[ipps+1]*dx - lhd[ipps]*(dx - 0.04))*25.0;
  return pow(10.0,logcool);
}

//----------------------------------------------------------------------------------------
//! \fn Real ISMCoolFnDeriv()
//! \brief Temperature derivative dLambda/dT of the ISM cooling function, computed via
//! central finite difference. Works correctly across all three temperature regimes and
//! at their boundaries. Used by the implicit Newton-Raphson cooling solver.

KOKKOS_INLINE_FUNCTION
Real ISMCoolFnDeriv(Real temp) {
  Real dT      = fmax(temp * 1.0e-4, 1.0);
  Real temp_lo = fmax(temp - dT, 1.0);     // never pass negative T to ISMCoolFn
  Real temp_hi = temp + dT;
  return (ISMCoolFn(temp_hi) - ISMCoolFn(temp_lo)) / (temp_hi - temp_lo);
}

//----------------------------------------------------------------------------------------
//! \fn Real CoolLambda()
//! \brief Lambda(T) [erg cm^3/s] from the float table built in SourceTerms (uniform in
//! log10 T, linear interpolation, end values outside the range) or, if use_tab is false,
//! from the analytic ISMCoolFn().

KOKKOS_INLINE_FUNCTION
Real CoolLambda(const Real temp, const bool use_tab, const DvceArray1D<float> &tab,
                const float lt0, const float dinv, const int ntab) {
  if (!use_tab) return ISMCoolFn(temp);
  float x = (log10f(static_cast<float>(temp)) - lt0)*dinv;
  x = fminf(fmaxf(x, 0.0f), static_cast<float>(ntab - 1) - 1.0e-3f);
  int   i0 = static_cast<int>(x);
  float f  = x - static_cast<float>(i0);
  return static_cast<Real>(tab(i0) + f*(tab(i0+1) - tab(i0)));
}

//----------------------------------------------------------------------------------------
//! \fn Real HeatBalanceRho()
//! \brief Effective density rr in the net cooling rate rho*(rr*Lambda - hrate) for the
//! optional density-matched heating (SourceTerms::heat_ref_rho = href):
//!   href <= 0 or T >= htmax : rr = rho          (full cooling, no extra heating)
//!   rho > hrmin             : rr = rho - href   (density-matched net cooling)
//!   rho <= hrmin            : rr = 0            (no net cooling or heating)
//! hrmin >= href switches off the heating of rarefied gas and freezes weakly compressed
//! gas, which removes the grid-scale thermal instability of the n(n - n_cgm)Lambda law.

KOKKOS_INLINE_FUNCTION
Real HeatBalanceRho(const Real rho, const Real temp, const Real href, const Real hrmin,
                    const Real htmax) {
  if (href <= 0.0 || temp >= htmax) return rho;
  return (rho > hrmin) ? rho - href : 0.0;
}

//----------------------------------------------------------------------------------------
//! \struct UVBCoolTable
//! \brief 2D table of cooling and photoheating in a UV background (cool_model = uvb_table)
//! built by cooling_tables/scripts/make_uvb_table.py from a Grackle Cloudy table at fixed
//! redshift. Uniform grid in x = log10 n_H [cm^-3] and y = log10(T/mu) [K]; T/mu follows
//! from P/rho alone, so the code never needs mu(T). Per node 4 floats (q fastest):
//!   log10 L_prim, log10 G_prim, log10 L_metal, log10 G_metal   [Lambda/n_H^2, cgs]
//! each already offset by log10 of the factor that turns n_H^2*rate into code units
//! per rho_code^2 (see SourceTerms::MakeCoolRate), so values stay O(1) in float.

struct UVBCoolTable {
  DvceArray1D<float> d;
  int nx = 0, ny = 0;
  float x0 = 0.0f, dxinv = 1.0f, y0 = 0.0f, dyinv = 1.0f;
};

//----------------------------------------------------------------------------------------
//! \fn Real UVBNetRate()
//! \brief (L_prim - G_prim) + z*(L_metal - G_metal), z = Z/Zsun, bilinear in (x, y) on the
//! log rates. Outside the table the edge values are used (rates per n_H^2 held fixed).

KOKKOS_INLINE_FUNCTION
Real UVBNetRate(const UVBCoolTable &t, const float x, const float y, const Real z) {
  float fx = (x - t.x0)*t.dxinv;
  float fy = (y - t.y0)*t.dyinv;
  fx = fminf(fmaxf(fx, 0.0f), static_cast<float>(t.nx - 1) - 1.0e-3f);
  fy = fminf(fmaxf(fy, 0.0f), static_cast<float>(t.ny - 1) - 1.0e-3f);
  const int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
  const float ax = fx - static_cast<float>(ix), ay = fy - static_cast<float>(iy);
  const float w00 = (1.0f - ax)*(1.0f - ay), w01 = (1.0f - ax)*ay;
  const float w10 = ax*(1.0f - ay),          w11 = ax*ay;
  const int i00 = 4*(ix*t.ny + iy), i01 = i00 + 4;
  const int i10 = i00 + 4*t.ny,     i11 = i10 + 4;
  float r[4];
  for (int q = 0; q < 4; ++q) {
    const float l = w00*t.d(i00 + q) + w01*t.d(i01 + q) + w10*t.d(i10 + q)
                    + w11*t.d(i11 + q);
    r[q] = exp2f(3.32192809f*l);     // 10^l; LOGZERO entries underflow to 0
  }
  return static_cast<Real>(r[0] - r[1]) + z*static_cast<Real>(r[2] - r[3]);
}

//----------------------------------------------------------------------------------------
//! \struct CoolRateFn
//! \brief Device-copyable net cooling rate shared by all ISM-cooling kernels (RK-stage,
//! sub-cycled, dt estimates). operator() returns the net energy loss rate per volume in
//! code units (> 0 cooling, < 0 heating) for density rho, P/rho = por, and wind mass
//! fraction fw (ignored unless a metallicity scalar is set). Built by
//! SourceTerms::MakeCoolRate(). qvol is an optional heating rate per volume (code units).
//!  ism      : rho*(rr*Lambda_ISM(T)/cooling_unit - heat)      (original behaviour)
//!  uvb_table: rho^2*[(L-G)_prim + Z (L-G)_metal] - rho*heat,  Z = zc + (zw - zc)*fw

struct CoolRateFn {
  bool uvb = false;
  Real heat = 0.0;                 // hrate/heating_unit (constant per-particle heating)
  // ism model
  Real temp_unit = 1.0, cooling_unit = 1.0;
  bool use_tab = false;
  DvceArray1D<float> tab;
  float lt0 = 0.0f, dinv = 1.0f;
  int ntab = 0;
  Real href = 0.0, hrmin = 0.0, htmax = 0.0;
  // uvb_table model
  UVBCoolTable ut;
  float lognh_unit = 0.0f;         // log10 n_H = log10 rho_code + lognh_unit
  float logy_unit = 0.0f;          // log10(T/mu) = log10(P/rho)_code + logy_unit
  Real zc = 1.0, zw = 1.0;         // metallicity [Zsun] at fw = 0 and fw = 1

  KOKKOS_INLINE_FUNCTION
  Real operator()(const Real rho, const Real por, const Real fw,
                  const Real qvol = 0.0) const {
    if (uvb) {
      const float x = log10f(static_cast<float>(rho)) + lognh_unit;
      const float y = log10f(fmaxf(static_cast<float>(por), FLT_MIN)) + logy_unit;
      const Real f = fmin(fmax(fw, static_cast<Real>(0.0)), static_cast<Real>(1.0));
      return rho*rho*UVBNetRate(ut, x, y, zc + (zw - zc)*f) - rho*heat - qvol;
    }
    const Real temp = temp_unit*por;
    const Real lam  = CoolLambda(temp, use_tab, tab, lt0, dinv, ntab)/cooling_unit;
    const Real rr   = HeatBalanceRho(rho, temp, href, hrmin, htmax);
    return rho*(rr*lam - heat) - qvol;
  }
};

#endif  // SRCTERMS_ISMCOOLING_HPP_