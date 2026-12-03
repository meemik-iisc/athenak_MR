#!/usr/bin/env python3
"""Separate the two effects of the UV background on the net cooling rate.

With L = Lambda/n_H^2 and G = Gamma/n_H^2 (Grackle Cloudy tables, solar metals scaled by Z):

    net_UVB / L_CIE = 1 - S - H,
        S = (L_CIE - L_UVB)/L_CIE   cooling suppressed by photoionisation
        H = G_UVB / L_CIE           photoheating

Top row: L_CIE, L_UVB and G_UVB vs T for several n_H.
Bottom row: S and H (fractions of the no-UVB cooling rate).

Usage: plot_uvb_heating.py CloudyData_noUVB.h5 CloudyData_UVB=HM2012.h5 out.png [--z 0.96] [--Z 0.2]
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
p.add_argument("--Z", type=float, default=0.2, help="metallicity in Zsun")
args = p.parse_args()
Z = args.Z

with h5py.File(args.cie, "r") as f:
    a = f["CoolingRates/Metals/Cooling"].attrs
    hd_c, lT = a["Parameter1"], np.log10(a["Temperature"])
    Lcie = f["CoolingRates/Primordial/Cooling"][:] + Z*f["CoolingRates/Metals/Cooling"][:]

with h5py.File(args.uvb, "r") as f:
    a = f["CoolingRates/Metals/Cooling"].attrs
    hd_u, zz = a["Parameter1"], a["Parameter2"]
    k = np.searchsorted(zz, args.z) - 1
    w = (args.z - zz[k])/(zz[k+1] - zz[k])
    get = lambda n: f["CoolingRates/" + n][:, k, :]*(1 - w) + f["CoolingRates/" + n][:, k+1, :]*w
    Luvb = get("Primordial/Cooling") + Z*get("Metals/Cooling")
    Guvb = get("Primordial/Heating") + Z*get("Metals/Heating")

TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
C_COOL, C_HEAT = "#257de0", "#f47230"   # categorical slots 1, 2 (validated reference palette)
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
})

DENS = [1, 0, -1, -2]
T = 10**lT
tsel = (lT >= 3.5) & (lT <= 8.0)
fig = plt.figure(figsize=(11, 7.2))
gs = fig.add_gridspec(2, len(DENS), height_ratios=[1.0, 1.15], hspace=0.32, wspace=0.08)
axs = [fig.add_subplot(gs[0, c]) for c in range(len(DENS))]
axb = fig.add_subplot(gs[1, :])
DCOL = {1: "#0e3d7e", 0: "#1b64be", -1: "#338ced", -2: "#84b9f3"}   # blue ordinal ramp

for c, lnh in enumerate(DENS):
    ic, iu = np.argmin(abs(hd_c - lnh)), np.argmin(abs(hd_u - lnh))
    lc, lu, gu = Lcie[ic], Luvb[iu], Guvb[iu]
    ax = axs[c]

    ax.plot(T[tsel], lc[tsel], color=TEXT, lw=2.0, ls=(0, (1.2, 1.4)),
            label=r"cooling, no UVB (CIE)")
    ax.plot(T[tsel], lu[tsel], color=C_COOL, lw=1.8, label=r"cooling, with UVB")
    ax.plot(T[tsel], gu[tsel], color=C_HEAT, lw=1.8, label=r"photoheating, UVB")

    # equilibrium (net = 0) with the UVB
    net = lu - gu
    s = np.where((lT > 3.5) & (net > 0))[0]
    if len(s):
        teq = T[s[0]]
        ax.axvline(teq, color=TEXT2, lw=0.8, ls="--", zorder=1)
        axb.plot(teq, 2e-31, marker="|", ms=12, mew=1.6, color=DCOL[lnh], clip_on=False)
        ax.text(teq*1.15, 4e-22, rf"$T_{{\rm eq}}={teq/1e4:.2f}\times10^4$ K",
                color=TEXT2, fontsize=7.5, va="bottom")

    # volumetric net rate: n_H^2 Lambda - n_H Gamma_H, with Gamma_H = n_H*(Gamma/n_H^2)_table
    # the photoheating rate per H atom; > 0 net cooling (solid), < 0 net heating (dashed)
    nh = 10.0**lnh
    vol = nh*nh*(lu - gu)
    axb.plot(T[tsel], np.where(vol > 0, vol, np.nan)[tsel], color=DCOL[lnh], lw=1.8,
             label=rf"$n_{{\rm H}}=10^{{{lnh}}}$ cm$^{{-3}}$")
    axb.plot(T[tsel], np.where(vol < 0, -vol, np.nan)[tsel], color=DCOL[lnh], lw=1.8,
             ls=(0, (4, 2)))
    ax.set_xscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_xlim(10**3.5, 1e8)
    ax.set_xlabel(r"$T$ [K]")
    ax.set_yscale("log")
    ax.set_ylim(1e-26, 1e-21)
    if c > 0:
        ax.tick_params(labelleft=False)
    ax.set_title(rf"$n_{{\rm H}} = 10^{{{lnh}}}$ cm$^{{-3}}$", color=TEXT, fontsize=10)

axs[0].set_ylabel(r"rate$/n_{\rm H}^2$ [erg cm$^3$ s$^{-1}$]")
axb.set_xscale("log")
axb.set_yscale("log")
axb.set_xlim(10**3.5, 1e8)
axb.set_ylim(2e-31, 1e-19)
axb.grid(True, which="major", color=GRID, lw=0.6)
axb.set_xlabel(r"$T$ [K]")
axb.set_ylabel(r"$|n_{\rm H}^2\Lambda - n_{\rm H}\Gamma_{\rm H}|$ [erg cm$^{-3}$ s$^{-1}$]")
axb.set_title(r"Volumetric net rate with the UVB", color=TEXT, fontsize=10, loc="left")
from matplotlib.lines import Line2D
hb, lb = axb.get_legend_handles_labels()
hb += [Line2D([], [], color=TEXT2, lw=1.8), Line2D([], [], color=TEXT2, lw=1.8, ls=(0, (4, 2))),
       Line2D([], [], color=TEXT2, marker="|", ls="none", ms=10, mew=1.6)]
lb += ["net cooling", "net heating", r"$T_{\rm eq}$"]
axb.legend(hb, lb, ncol=4, frameon=False, fontsize=8.5, loc="lower right", labelcolor=TEXT)

h1, l1 = axs[0].get_legend_handles_labels()
fig.legend(h1, l1, loc="upper center", ncol=3, frameon=False, fontsize=8.5,
           bbox_to_anchor=(0.5, 0.97), labelcolor=TEXT)
fig.text(0.5, 0.03,
         rf"$Z={Z:g}\,Z_\odot$, HM2012 UVB at $z={args.z}$ (Grackle Cloudy tables). "
         r"Bottom: $\Gamma_{\rm H}=n_{\rm H}(\Gamma/n_{\rm H}^2)$ is the photoheating rate per H atom. "
         r"Dashed vertical (top): $T_{\rm eq}$ with the UVB.",
         ha="center", fontsize=8, color=TEXT2)
fig.savefig(args.out, dpi=200, bbox_inches="tight", facecolor="white")
print("wrote", args.out)
