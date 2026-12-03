#!/usr/bin/env python3
"""Build the 2D cooling/heating table read by AthenaK (<*_srcterms> cool_model = uvb_table).

Input : Grackle Cloudy table with a UV background (e.g. CloudyData_UVB=HM2012.h5, from
        https://github.com/grackle-project/grackle_data_files), primordial_chemistry = 0
        format: CoolingRates/{Primordial,Metals}/{Cooling,Heating}[n_H, z, T] and
        CoolingRates/Primordial/MMW, all rates as Lambda/n_H^2, Gamma/n_H^2 [erg cm^3 s^-1],
        metal rates for solar metallicity (scale linearly with Z/Zsun).
Output: ASCII table at fixed redshift on a uniform grid in
            x = log10 n_H [cm^-3]   and   y = log10(T/mu) [K]
        T/mu = (P/rho) m_u/k_B is what the code knows directly, so no mu(T) iteration is
        needed at run time. Columns (y fastest):
            log10 L_prim, log10 G_prim, log10 L_metal, log10 G_metal, mu, log10 T
        Zero rates are written as LOGZERO.

Usage: make_uvb_table.py CloudyData_UVB=HM2012.h5 out.tab [--z 0.96] [--dy 0.01]
"""
import argparse
import datetime

import h5py
import numpy as np

LOGZERO = -50.0
X_H = 0.76            # Grackle HydrogenFractionByMass default (n_H = X rho / m_H)

p = argparse.ArgumentParser()
p.add_argument("h5")
p.add_argument("out")
p.add_argument("--z", type=float, default=0.96)
p.add_argument("--dy", type=float, default=0.01, help="log10(T/mu) spacing")
args = p.parse_args()

with h5py.File(args.h5, "r") as f:
    a = f["CoolingRates/Metals/Cooling"].attrs
    lnh = np.asarray(a["Parameter1"], dtype=float)
    zz = np.asarray(a["Parameter2"], dtype=float)
    lT = np.log10(np.asarray(a["Temperature"], dtype=float))
    if not (zz[0] <= args.z <= zz[-1]):
        raise SystemExit(f"z={args.z} outside table range [{zz[0]}, {zz[-1]}]")
    k = min(np.searchsorted(zz, args.z, side="right") - 1, len(zz) - 2)
    w = (args.z - zz[k])/(zz[k+1] - zz[k])

    def at_z(name):
        A = f["CoolingRates/" + name][:]
        return A[:, k, :]*(1.0 - w) + A[:, k+1, :]*w      # linear in z, as Grackle

    Lp, Gp = at_z("Primordial/Cooling"), at_z("Primordial/Heating")
    Lm, Gm = at_z("Metals/Cooling"), at_z("Metals/Heating")
    mu = at_z("Primordial/MMW")

dx = np.diff(lnh)
assert np.allclose(dx, dx[0]), "density grid must be uniform in log"

# T/mu grid common to all densities
ly_all = lT[None, :] - np.log10(mu)
for row in ly_all:
    assert np.all(np.diff(row) > 0), "T/mu must increase with T"
y0 = np.ceil(ly_all[:, 0].max()/args.dy)*args.dy      # inside the table at every n_H
y1 = np.floor(ly_all[:, -1].min()/args.dy)*args.dy
ny = int(round((y1 - y0)/args.dy)) + 1
ly = y0 + args.dy*np.arange(ny)


def logq(A):
    return np.where(A > 0, np.log10(np.maximum(A, 1e-300)), LOGZERO)


out = np.empty((len(lnh), ny, 6))
for i in range(len(lnh)):
    yi = ly_all[i]
    for q, A in enumerate((Lp, Gp, Lm, Gm)):
        # interpolate log rates where positive; a zero endpoint gives a zero result
        la = logq(A[i])
        out[i, :, q] = np.interp(ly, yi, la)
        zero = np.interp(ly, yi, (A[i] <= 0).astype(float)) > 0
        out[i, zero, q] = LOGZERO
    out[i, :, 4] = np.interp(ly, yi, mu[i])
    out[i, :, 5] = np.interp(ly, yi, lT)

with open(args.out, "w") as fo:
    fo.write(f"# AthenaK 2D cooling table (cool_model = uvb_table)\n")
    fo.write(f"# source: {args.h5}, redshift z = {args.z} (bins {zz[k]:.4f}, {zz[k+1]:.4f})\n")
    fo.write(f"# built {datetime.date.today()} by cooling_tables/scripts/make_uvb_table.py\n")
    fo.write("# rates are Lambda/n_H^2, Gamma/n_H^2 [erg cm^3 s^-1]; metal rates for Zsun\n")
    fo.write("# header: nx ny x0 dx y0 dy X_H logzero ; x = log10 n_H, y = log10(T/mu)\n")
    fo.write("# columns (y fastest): logL_prim logG_prim logL_metal logG_metal mu logT\n")
    fo.write(f"{len(lnh)} {ny} {lnh[0]:.6f} {dx[0]:.6f} {y0:.6f} {args.dy:.6f} "
             f"{X_H:.4f} {LOGZERO:.1f}\n")
    for i in range(len(lnh)):
        for j in range(ny):
            fo.write(" ".join(f"{v:.6f}" for v in out[i, j]) + "\n")

print(f"wrote {args.out}: {len(lnh)} x {ny} (log n_H {lnh[0]}..{lnh[-1]}, "
      f"log T/mu {y0:.2f}..{y1:.2f}), z = {args.z}")
