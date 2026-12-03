#!/usr/bin/env python3
"""Compare Grackle CIE (no UVB) cooling with HM2012-UVB net cooling at fixed redshift.

Justifies ignoring the UV background (photoionisation + photoheating) for the
runaway-BH CGM/wind problems. Both tables come from grackle_data_files and store
Lambda/n_H^2 and Gamma/n_H^2 [erg cm^3 s^-1]; metal rates are for solar abundances
and scale linearly with Z.

Usage: plot_uvb_vs_cie.py CloudyData_noUVB.h5 CloudyData_UVB=HM2012.h5 out.png [--z 0.96]
"""
import argparse

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("cie")
p.add_argument("uvb")
p.add_argument("out")
p.add_argument("--z", type=float, default=0.96)
args = p.parse_args()

# ---- tables -------------------------------------------------------------------------
with h5py.File(args.cie, "r") as f:
    a = f["CoolingRates/Metals/Cooling"].attrs
    hd_c, lT = a["Parameter1"], np.log10(a["Temperature"])
    cie_p = f["CoolingRates/Primordial/Cooling"][:]
    cie_m = f["CoolingRates/Metals/Cooling"][:]

with h5py.File(args.uvb, "r") as f:
    a = f["CoolingRates/Metals/Cooling"].attrs
    hd_u, zz = a["Parameter1"], a["Parameter2"]
    assert np.allclose(np.log10(a["Temperature"]), lT)
    k = np.searchsorted(zz, args.z) - 1
    w = (args.z - zz[k])/(zz[k+1] - zz[k])
    U = {n: f["CoolingRates/" + n][:, k, :]*(1 - w) + f["CoolingRates/" + n][:, k+1, :]*w
         for n in ("Primordial/Cooling", "Primordial/Heating",
                   "Metals/Cooling", "Metals/Heating")}


def cie(lnh, Z):
    i = np.argmin(abs(hd_c - lnh))
    return cie_p[i] + Z*cie_m[i]


def uvb_net(lnh, Z):
    i = np.argmin(abs(hd_u - lnh))
    return (U["Primordial/Cooling"][i] - U["Primordial/Heating"][i]
            + Z*(U["Metals/Cooling"][i] - U["Metals/Heating"][i]))


# ---- style (validated reference palette: blue ordinal ramp, light mode) --------------
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
DENS = [(1, "#0e3d7e"), (0, "#1b64be"), (-1, "#338ced"), (-2, "#84b9f3")]
LOW = (-3, "#f47230")          # below the simulated range: orange, kept distinct
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
})

T = 10**lT
tsel = (lT >= 3.5) & (lT <= 8.0)
fig, axs = plt.subplots(2, 2, figsize=(9.0, 6.4), sharex=True,
                        gridspec_kw=dict(height_ratios=[1.5, 1], hspace=0.08, wspace=0.22))

for col, (Z, zlab) in enumerate([(0.2, r"$Z = 0.2\,Z_\odot$ (CGM)"),
                                 (1.0, r"$Z = Z_\odot$ (wind)")]):
    ax, axr = axs[0, col], axs[1, col]
    ref = cie(0, Z)

    for lnh, c in DENS + [LOW]:
        net = uvb_net(lnh, Z)
        pos = np.where(net > 0, net, np.nan)
        ls = "--" if (lnh, c) == LOW else "-"
        ax.plot(T[tsel], pos[tsel], color=c, lw=1.6, ls=ls,
                label=rf"UVB net, $\log n_{{\rm H}}={lnh:+d}$")
        # ratio only where both rates are cooling and T is above the T floor
        # (the net rate crosses zero at T_eq < 1e4 K, where a ratio is meaningless)
        rsel = tsel & (lT >= np.log10(1.2e4)) & (net > 0) & (ref > 0)
        axr.plot(T[rsel], (net/ref)[rsel], color=c, lw=1.6, ls=ls)

    ax.plot(T[tsel], ref[tsel], color=TEXT, lw=2.2, ls=(0, (1.2, 1.4)),
            label="CIE, no UVB (adopted)", zorder=4)

    for a_ in (ax, axr):
        a_.axvspan(T[tsel][0], 1e4, color="#f0f0f0", zorder=0, lw=0)
        a_.grid(True, which="major", color=GRID, lw=0.6)
        a_.set_xscale("log")
    ax.text(10**3.75, 4e-22, "below\nT floor", color=TEXT2, fontsize=7.5,
            ha="center", va="bottom")

    ax.set_yscale("log")
    ax.set_ylim(1e-24, 1e-21)
    ax.set_title(zlab, color=TEXT, fontsize=10, loc="left")
    axr.set_ylim(0.0, 1.12)
    axr.axhspan(0.95, 1.05, color="#cce3fd", alpha=0.6, lw=0, zorder=0)
    axr.axhline(1.0, color=TEXT2, lw=0.8)
    axr.set_xlabel(r"$T$ [K]")
    if col == 0:
        ax.set_ylabel(r"$\Lambda_{\rm net}/n_{\rm H}^2$ [erg cm$^3$ s$^{-1}$]")
        axr.set_ylabel(r"$\Lambda_{\rm net}^{\rm UVB}/\Lambda^{\rm CIE}$")
        axr.text(2.2e7, 1.075, r"$\pm5\%$", color=TEXT2, fontsize=8, va="center")

axs[0, 0].set_xlim(10**3.5, 1e8)
h, l = axs[0, 1].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, 1.005), labelcolor=TEXT)
fig.text(0.5, -0.015,
         rf"Grackle Cloudy tables, HM2012 UVB at $z={args.z}$. With the UVB the net rate reaches zero "
         r"(photoheating = cooling) at $T_{\rm eq}\approx 0.3$-$1.4\times10^4$ K for $n_{\rm H}=0.1$-$10$. "
         r"Blue: densities reached by cooling gas in the runs; "
         r"orange dashed: $n_{\rm H}=10^{-3}$, below that range.",
         ha="center", fontsize=7.5, color=TEXT2, wrap=True)
fig.savefig(args.out, dpi=200, bbox_inches="tight", facecolor="white")
print("wrote", args.out)
