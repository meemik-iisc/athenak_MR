# ucgm / turb_ucgm: v200 UVB run set

Runaway BH moving through a **uniform-density** CGM, with and without turbulence. Six
variations on `inputs/hydro/ucgm/ucgm_v200_uvb.athinput` (the base), run one after another
on the single GPU by `scripts/run_ucgm_queue.sh`. Launched 2026-12-26.

## Runs (in queue order)

| Run | Input / output name | pgen | T_cgm [K] | Mdot0 [Msun/yr] | Turbulence |
|---|---|---|---|---|---|
| base (not in the queue) | `ucgm_v200_uvb` | `ucgm` | 1e6 | 0.01 | no |
| 1 | `ucgm_v200_uvb_T5e5` | `ucgm` | 5e5 | 0.01 | no |
| 2 | `turb_ucgm_v200_uvb` | `turb_ucgm` | 1e6 | 0.01 | yes |
| 3 | `turb_ucgm_v200_uvb_T5e5` | `turb_ucgm` | 5e5 | 0.01 | yes |
| 4 | `ucgm_v200_uvb_T5e5_Md01` | `ucgm` | 5e5 | 0.1 | no |
| 5 | `turb_ucgm_v200_uvb_T5e5_Md01` | `turb_ucgm` | 5e5 | 0.1 | yes |
| 6 | `ucgm_v200_uvb_Md01` | `ucgm` | 1e6 | 0.1 | no |

Names: `T5e5` = 5e5 K (no tag = 1e6 K); `Md01` = 0.1 Msun/yr (no tag = 0.01).

**Solver settings differ from the base:** all six runs use `rsolver = hllc` and
`epsilon = 1.0e-2` kpc, as in `tcgm_v200_turb_uvb`. The base file still has `hlle` and
`1.0e-5`, so change both before running it as a reference for this set.

Everything else equals the base: n_cgm0 = 1e-3 cm^-3, v_bh = 1000 km/s, vw0 = 200 km/s,
M_bh = 2e7 Msun, r_inj = 50 pc, tlim = 60 (58.7 Myr), dx = 31.25 pc with one SMR level
(15.6 pc) on [-1, 1]^3 kpc.

## Files

- `src/pgen/ucgm.cpp`: uniform CGM, no turbulence (unchanged).
- `src/pgen/turb_ucgm.cpp`: `ucgm.cpp` plus the turbulence of `turb_tcgm.cpp`.
- `inputs/hydro/ucgm/` (runs 1, 4, 6) and `inputs/hydro/turb_ucgm/` (runs 2, 3, 5).
- Binaries (single precision): `build_ucgm_sp/src/athena`, `build_turb_ucgm_sp/src/athena`.

## Turbulence

Same as `tcgm_v200_turb_uvb`: sigv = 30 km/s (3D rms), wavelengths 0.125-2 kpc, 1024
solenoidal plane waves, seed 1234. It fills the box at t = 0, then enters through the
outer-x1 boundary at -v_bh. It is not driven, so it decays inside the box.

Compared with `tcgm_v200_turb_uvb`, the turbulence, `rsolver` and `epsilon` are the same.
The main remaining differences are the CGM density (constant 1e-3 cm^-3 here,
1.0 exp(-t/10) there) and the T_cgm and Mdot0 values in the table above.

## Running

```bash
scripts/run_ucgm_queue.sh status   # progress of every run
scripts/run_ucgm_queue.sh stop     # stop the queue and the current run
scripts/run_ucgm_queue.sh start    # launch, or resume
```

- The queue is detached (setsid + nohup): it survives closing VS Code or logging out, but
  not a reboot. After a reboot, use `start`.
- `start` skips runs that have a `DONE` file and continues an unfinished run from its newest
  restart file (one every 10 time units). If that file was cut short by a crash, delete it
  so that the one before it is used.
- To redo a run from scratch, move its output folder away first.
- A failed run is logged as `FAIL` and the queue moves on to the next one.
- Do not start another GPU job meanwhile: a run uses about 19 of the 20 GB. Do not rebuild
  the two binaries or edit the script while the queue is running.

## Output

`/data/data_meemik/RunawayBH/sim_data/<pgen>/athenak_3d_runs/<name>/`

- `bin/`: `hydro_w` dumps every 1.0 (0.8 GB each); `rst/`: every 10 (1.6 GB each);
  `*.hst`: history every 1.0
- `run.out`, `run.err`: logs; a copy of the input file; `DONE`: written on reaching tlim

Queue log: `/data/data_meemik/RunawayBH/sim_data/ucgm_queue.log`

Estimates: about 60 GB per run (about 365 GB in total), and about 2 h per run (about 13 h in
total) from the first 10 minutes of the superseded run 1. Runs with Mdot0 = 0.1 sub-cycle the cooling more
and may take longer.

Reading dumps: `vis/python/bin_convert.py` (`read_binary`), with
`~/miniconda3/envs/athvis/bin/python`, which has numpy.
Units: kpc, 1000 km/s, 0.978 Myr; T[K] = 7.216e7 (gamma - 1) eint/dens. Scalar 0 is the wind
mass fraction.

## Rebuilding

```bash
CUDA_HOME=/usr/local/cuda-12.4 ./make_build_single.sh turb_ucgm   # deletes and recreates build_turb_ucgm_sp
export PATH=/usr/local/cuda-12.4/bin:$PATH NVCC_WRAPPER_DEFAULT_COMPILER=g++
cmake --build build_turb_ucgm_sp -j$(nproc)
```

## Checks before launch (2026-12-26)

- All six inputs ran 60 cycles at half resolution (t ~ 0.45) with finite output.
- That test was repeated after the switch to hllc and epsilon = 1e-2.
- At t = 0 (checked before that switch, which does not affect the initial state), CGM temperature and density match the inputs, and the turb_ucgm velocities equal
  those of turb_tcgm to 1.2e-7 (single-precision rounding).
- Queue start, stop and resume tested at full resolution.
