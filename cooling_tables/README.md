# Metallicity-dependent cooling with a UV background (`cool_model = uvb_table`)

Branch: `feature/metallicity` (from `problem/runaway_bh` @ `8bcfd23d`). Work done 2026-12-02.
Applies to the runaway-BH problems (ucgm, tcgm, turb_tcgm).

## 1. What and why

| Item | Choice |
|---|---|
| CGM metallicity | 0.2 Z☉ (SMC-like) |
| Wind metallicity | Z☉ |
| Mixed gas | Z = [f·1 + (1−f)·0.2] Z☉, f = wind mass fraction (passive scalar 0) |
| Cooling + heating | Grackle Cloudy tables with the HM2012 UV background at z = 0.96, cooling **and** photoheating, as a 2D table in (n_H, T) |
| Temperature floor | none (numerical floor only, T = 10 K at μ = 0.6); photoheating sets T_eq |

**Why Z = 0.2 + 0.8f is exact (not just a proxy).** Scalar 0 is the conserved mass fraction of
injected wind material in `turb_tcgm.cpp`: the initial wind sphere has s = 1 and the CGM s = 0
(line 201), injection adds the injected mass to ρ·s (line 333, so CGM passing through the
injection region is not relabelled), and the inflow boundary sets s = 0 (line 390). Metal mass
per cell is then Z_w·fρ + Z_cgm·(1−f)ρ. Grackle scales metal rates linearly with Z, so the
blended metallicity gives exactly the blended rate.
Caveats: (i) SMC abundance ratios are not solar-scaled (e.g. N is low), so "0.2 Z☉ with solar
ratios" approximates SMC gas; (ii) X_H = 0.76 is held fixed for all Z (negligible);
(iii) metals mix numerically exactly like the scalar, so mixing layers are resolution-limited.

## 2. Physics findings that motivated the choices

Plots in `plots/` (scripts in `scripts/`):

- **`uvb_vs_cie_z0.96.png`**: net cooling with the UVB ÷ collisional equilibrium (no UVB).
  The UVB changes the net rate by < 5% for T > 5×10⁴ K at n_H ≥ 0.1, but between 1.5 and
  3×10⁴ K it cuts it to 0.3–0.4× even at n_H = 1, and much more at n_H ≤ 0.1. Gas that cools
  at late times (CGM pressure P/k ≈ 5×10⁴) is at n_H ≈ 1 near 2×10⁴ K, i.e. in that range.
- **`uvb_heating_Z0.2_z0.96.png`, `uvb_heating_Z1_z0.96.png`**: splits the UVB effect into lost
  cooling (photoionisation) and photoheating, and shows the volumetric net rate
  n_H²Λ − n_HΓ_H for several n_H. Above 1.5×10⁴ K almost all of the UVB effect is lost
  cooling (up to 68–92% at n_H = 0.1–0.01); photoheating is < 5% except within ~20% of T_eq.
  Cooling scales as n_H², heating as n_H, so T_eq falls with density.

Equilibrium temperatures (from the table, confirmed by the single-zone test, §5):

| n_H [cm⁻³] | T_eq, 0.2 Z☉ | T_eq, Z☉ |
|---|---|---|
| 10 | 7,480 K | 816 K |
| 1 | 8,995 K | 5,720 K |
| 0.1 | 10,590 K | 6,906 K |
| 0.01 | 13,820 K | 8,127 K |

Other findings:
- Grackle's collisional-equilibrium solar curve is ~4× below the Schure+09 curve used by the
  old `ism` model near the 10⁵ K peak (they agree within 10% at 10⁸ K).
- The old `ism` model computed n²Λ with n = ρ/(μ m_u) (total particle density), while the
  Schure column used is per n_H² (it matches bremsstrahlung per n_H² at 10⁸ K), so it overcooled
  by (1/(X_H μ))² ≈ 5.7 (X_H = 0.7, μ = 0.6). **Fixed** (§4): the `ism` model now uses
  n_H²Λ by default (`cool_density_norm = nH`, `cool_xh = 0.7`); `cool_density_norm = n`
  reproduces old runs exactly. The `uvb_table` model always used n_H = X ρ/m_H.

## 3. Files

| File | Purpose |
|---|---|
| `raw/CloudyData_noUVB.h5` | Grackle collisional-equilibrium table (from `grackle-project/grackle_data_files`), comparison only |
| `raw_uvb/CloudyData_UVB=HM2012.h5` | Grackle HM2012 UVB table (source of the run-time table) |
| `grackle_HM2012_z0.96.tab` | **run-time table** read by AthenaK (29 × 800, 1.4 MB text) |
| `scripts/make_uvb_table.py` | builds the run-time table from the Grackle HDF5 file at a given z |
| `scripts/plot_uvb_vs_cie.py` | UVB vs collisional-equilibrium comparison plot |
| `scripts/plot_uvb_heating.py` | cooling vs heating decomposition and volumetric net rate plot |
| `scripts/check_cooling_zone.py` | compares single-zone runs with an independent ODE integration |
| `../src/pgen/cooling_zone.cpp` | single-zone test problem (uniform periodic box) |
| `../inputs/hydro/cooling_zone/cooling_zone_uvb.athinput` | input for the single-zone test |
| `../inputs/hydro/turb_tcgm/turb_tcgm_uvb.athinput` | turb_tcgm input using the new model |

Regenerate the table (e.g. for another redshift):
```
python3 cooling_tables/scripts/make_uvb_table.py \
  "cooling_tables/raw_uvb/CloudyData_UVB=HM2012.h5" cooling_tables/grackle_HM2012_z0.96.tab --z 0.96
```

### Table format
Tabulated against x = log₁₀ n_H and y = log₁₀(T/μ), both uniformly spaced (Δx = 0.5,
Δy = 0.01). T/μ = (P/ρ)·m_u/k_B is known directly from the code variables, so no μ(T) iteration
is needed at run time. Per node: log Λ_prim, log Γ_prim, log Λ_metal, log Γ_metal
(all /n_H², metals for Z☉), μ, log T. The table matches the HDF5 source within 2.2% of the
cooling rate at 3,900 grid points (largest near 10⁴ K, where μ changes quickly).

## 4. Code changes (`src/srcterms/`)

- **`ismcooling.hpp`**: `UVBCoolTable` (device table), `UVBNetRate()` (bilinear interpolation
  of the log rates, returns (Λ−Γ)_prim + Z(Λ−Γ)_metal), and `CoolRateFn`, one device functor
  giving the net loss rate per volume in code units for **both** models. All cooling kernels now
  call it, so the `ism` and `uvb_table` paths cannot drift apart.
- **`srcterms.cpp/.hpp`**:
  - `cool_model` input (`ism` default = previous behaviour, `uvb_table` new); `LoadUVBTable()`
    reads the table and folds the unit conversion into the log rates; `MakeCoolRate()` builds
    the functor.
  - RK-stage cooling, `MinCoolingTime`, `SubcycleISMCooling` and the explicit dt estimate in
    `srcterms_newdt.cpp` use the functor (and the wind fraction when `cool_metal_scalar` is set).
  - Subcycle, equilibrium crossing: with heating the net rate changes sign at T_eq; a step that
    crosses it is cut back to the linearly interpolated root (no oscillation about T_eq).
  - Subcycle, per-cell splitting (`cool_de_max`, `cool_nsplit_max`): n_sub is global and fixed
    from t_cool,min at the start of the hydro step, but a cell can run away within the step
    (t_cool drops ~1000× through the 10⁵ K peak). Each global sub-step is now split per cell so
    no piece changes e by more than `cool_de_max`. Cells that are not changing fast take one piece
    as before. Without this, a dense solar cell skipped its slow sub-2,000 K cooling (§5).
  - `heat_ref_rho` (density-matched heating, set by `fast_wind`) is rejected with `uvb_table`.
  - `ism` model normalisation: `cool_density_norm = nH` (default) gives n_H²Λ with
    n_H = `cool_xh`·ρ/m_H (`cool_xh` default 0.7, the H mass fraction of the solar mix behind
    Schure+09), and heating `hrate` per H atom; `cool_density_norm = n` is the legacy n²Λ with
    n = ρ/(μ m_u). `ISMCoolingUnit()`/`ISMHeatingUnit()` expose the unit factors.
- **pgens** `ucgm_subcycle`, `wind_outflow_ucgm`, `wind_outflow_tcgm`: their CGM heating, which
  cancels the Schure cooling in pure-CGM cells, now takes its unit from
  `psrc->ISMCoolingUnit()`, so it stays matched to the cooling under either normalisation.
- **`vis/python/plot_slice2.py`**: `t_cool` and `E_dot_rad` use the same normalisation, read
  from the run's `cool_density_norm`/`cool_xh` (they still use the Schure Λ(T), so they do not
  describe `uvb_table` runs).

### Input parameters (`<hydro_srcterms>`)
```
ism_cooling       = true
cool_model        = uvb_table
cool_table_file   = /home/meemik/Meemik/athenak_MR/cooling_tables/grackle_HM2012_z0.96.tab
cool_metal_scalar = 0        # scalar holding the wind fraction f (-1: f = 0 everywhere)
cool_Z_cgm        = 0.2      # Z/Zsun at f = 0
cool_Z_wind       = 1.0      # Z/Zsun at f = 1
cooling_subcycle  = true
cool_cfl          = 0.1
cool_nsub_max     = 1000
cool_de_max       = 0.3      # default 0.3
cool_nsplit_max   = 200      # default 200
```
Requires a `<units>` block. `hrate` (constant per-particle heating) still works and adds to the
UVB heating. Set `<hydro> tfloor` to a numerical value only (the test inputs use 1.3857e-7,
i.e. T = 10 K at μ = 0.6).

## 5. Validation

**Build**: single precision, CUDA (Ada), test build in `build_metaltest_sp` (currently
configured with `PROBLEM=cooling_zone`); no warnings from the changed files.

**turb_tcgm_uvb smoke test** (full resolution, t = 0 → 0.5, 64 s): table and Z formula loaded,
all fields finite, `cool_nsub = 1`, dt ≈ 3.8×10⁻³ (hydro-limited), 7.6×10⁷ zone-cycles/s.
At t = 0.5 all gas is still at 0.9–3.8×10⁶ K, so this only shows stability and cost.

**Single-zone test** (`pgen cooling_zone`, 16 runs: n_H = 10, 1, 0.1, 0.01 × Z = 0.2, 1 Z☉ ×
start hot 10⁶ K / cold ~300 K), compared with an independent integration of the cooling ODE
from the original HDF5 file (own interpolation and own T(T/μ) inversion, no shared code):

1. *Large-dt batch* (each run only a few hydro steps of ≈1 Myr): final temperatures match the
   reference to < 0.01% in 15/16 cases, so the table, unit conversions, Z blending, heating
   balance and equilibrium crossing are correct. The 16th (n_H = 10, Z☉, hot start) ended at
   816 K vs 1,526 K: one hydro step spanned the whole collapse, n_sub (fixed at the start of
   the step) was too coarse once t_cool dropped ~1000×, and the cell skipped its slow
   low-temperature cooling. This led to the per-cell splitting fix.
2. *Production-dt batch after the fix* (bulk vx = 1 to hold dt ≈ 0.004 code like turb_tcgm;
   500–38,000 steps per run, ≤ 8 s each): the full T(t) curves match the reference, including
   the timing of the drop through the 10⁵ K peak, the low-temperature tail and heating from cold
   (`plots/cooling_zone_test.png`). The failing case now ends at 1,542 K vs 1,526 K (1%).
   Remaining 0.4–4% end-point offsets come from the measurement: with vx = 1, e_int = tot-E − KE
   is ~10⁻⁴ of KE and the history file keeps 6 digits, a 2–54% resolution at those
   temperatures. The first batch (no bulk velocity) matched equilibria to < 0.01%.

Re-run the comparison:
```
python3 cooling_tables/scripts/check_cooling_zone.py <run_dir> \
  "cooling_tables/raw_uvb/CloudyData_UVB=HM2012.h5" cooling_tables/plots/cooling_zone_test.png
```

## 6. Open items

1. **CGM mask.** `turb_tcgm_uvb.athinput` keeps `cool_mask_scalar = 0` (pure CGM, f < 10⁻³,
   neither cools nor heats), so 0.2 Z☉ enters only mixed gas. Without the mask the 10⁶ K,
   n_H ≈ 0.76 CGM cools in ≈ 0.55 Myr. To be decided.
2. **`ucgm_subcycle` pgen** adds its own heating for pure-CGM cells using the Schure `ISMCoolFn`
   (`src/pgen/ucgm_subcycle.cpp:324`), which is inconsistent with `uvb_table`. turb_tcgm and
   tcgm do not touch cooling.
3. **Old-model normalisation** fixed to n_H²Λ (default). Existing `ism` inputs now cool ~5.7×
   more slowly than before unless `cool_density_norm = n` is set; do not restart a run made
   with the old binary without deciding which one it should use. A cooling_zone run with
   `cool_model = ism` (nH vs n) to confirm the factor has not been done yet.
4. **Longer turb_tcgm_uvb run** (until cold gas forms) has not been done.
5. **Commit**: nothing committed yet. Raw `.h5` files (5 MB) should probably stay out of git;
   `build_metaltest_sp` is a test build (`PROBLEM=cooling_zone`), not a production binary.
