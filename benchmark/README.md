# The common test of the void finders

Every finder runs on the same simulated galaxies. The true matter is known, so each void can be checked.
The main table is `finder_scores.csv`.

This is the first test, from 24 and 25 December 2026. The second one, from 26 December, is in [`round2/`](round2/README.md). It asks
which finders suit DESI, and the current recommendation rests on it.

## Two measures

- **Found again**: a finder's 1,000 largest voids, matched within 15 Mpc/h to its 2,000 largest from a second galaxy
  sample of the same matter. Chance gives 3%.
- **Truly empty**: the matter within 20 Mpc/h of the centre is among the emptiest 10% of space.

## What is here

| Path | What it is |
|---|---|
| `*.py`, `*.c`, `runsims.sh` | The simulation, the finders and the measurements. The scripts import each other, so they stay in one folder |
| `res/` | The void lists, one file for each finder and galaxy sample |
| `output/` | What the scripts printed on 24 and 25 December 2026. `final.txt` is the main table |
| `finder_scores.csv` | The main table as data |

**Every universe draws its galaxies with the same random numbers,** because `gal.c` always starts from the same first seed. So different universes share a part of their noise: 62% of it at k = 0.03 h/Mpc and 12% at 0.25, and 5% of their large voids coincide where
chance gives 3%. The two samples of one universe have different seeds, so "found again" is right. The errors of the AP test in `round2/` don't change either: by −4% ± 5% for the large voids and 0.2% ± 0.9% for the small ones, measured on 31 December 2026.
For new universes, give each one a first seed of its own.

The two simulated universes take 8 GB and are not here. The lists in `res/` are enough to recompute "found again" on any
computer. "Truly empty" needs the matter, so the universes have to be made again first.

No printout was kept for `e1`, `e7`, `e8`, `e9`, `e12`, `m2`, `m3` and `m6`. No result of the paper rests on them.

## Rerun it

On Ubuntu 24.04 everything runs. On a Mac, `../setup/install-mac.sh` installs REVOLVER, exodus, pyVIDE, BitVF and VIDE 2.0. There
the universes, our own finder and those codes were run on 26 December 2026. `final.py` returned the same main table.

    ../setup/install-ubuntu.sh           # the finders
    ../setup/install-ubuntu.sh versus    # VERSUS too
    ./runsims.sh                         # universes S1 and S2: 8 GB of disk, 4 GB of memory, about 15 minutes on 2 cores
    ../env/bin/python runner.py          # every finder on every case. Skips the lists already in res/
    ../env/bin/python final.py           # the main table

Compare a rerun with `output/`. The last digit can differ. `runsims.sh` uses half the cores at most, and the Python scripts
use two.

The lists in `res/` come from the runs of 24 December 2026. On 25 December the setup, universe S1 and four finders
(`swater`, `exodus`, `voxel`, `versus`) were run again in an empty folder. They returned the same voids, so the main table
came out the same. Parallel rounding moves a few galaxies when a universe is made again (99.99% stayed the same), so new
lists need not match to the last digit.

The scripts below were started there too, and none failed. `e1`, `e2`, `e4` to `e7`, `e14` and `e16` were stopped after
40 seconds, the others finished. `m6.py` was not tried.

## Names in the scripts

| Name | Finder |
|---|---|
| `swater` | Our baseline: galaxies smoothed over one mean spacing, then a watershed |
| `voxel` | REVOLVER, grid route |
| `vide`, `videC` | VIDE through pyVIDE, with its own centre, and with the emptiest point as the centre |
| `exodus` | The spherical finder in sif |
| `versus`, `bitvf`, `voidfinder` | VERSUS, BitVF, VoidFinder in VAST |
| `dived` | The largest separate spheres from DIVE |
| `avism`, `avismv` | AVISM without velocities, and with the true ones |

`S1g1r` means universe S1, galaxy sample 1, real space. The last letter can also be `z` (redshift space), `a0` to `a2`
(stretched by 5% along one axis, for the AP test) or `s` (axes swapped). `P1` and `P2` are random points.

## Which script made which number

| Result | Script | Run first |
|---|---|---|
| Main table: found again, truly empty | `final.py` | |
| More about each finder: matter at the centres, noise voids, swapped axes | `m1.py` | |
| The two maps | `pic.py` | |
| What tells a real void from noise | `e6.py` | |
| The same with the wrong galaxy bias | `e8.py` | `runsims.sh bias` |
| Voting between finders | `e11.py` | |
| The 2 sigma ZOBOV cut | `m5.py S1 S2` | `zob.py S1 S2` |
| Stacking power | `m4.py`, `m6.py` | `e3.py`, `zob.py S1 S2` |
| Signal left after an AP stretch | `m2.py`, `m3.py` | |
| The same for other galaxy densities, and with two samples | `e5.py`, `e7.py` | |
| Prediction for the AP signal | `th.py` | |
| Smoothing scale | `e1.py` | |
| Smoothing scale and the AP signal | `e4.py` | |
| Best possible linear filter, and the noise limit | `e2.py`, `e3.py` | |
| Galaxy density | `e18.py`, `ladder.py` | `e3.py` |
| A trained map of the matter | `e16.py` | `e3.py` |
| Neighbours in the watershed, and one common radius | `e17.py` | `e3.py` |
| How empty the centres are | `e15.py` | `e3.py` |
| Grid moved by half a cell | `e10.py swater exodus versus voxel` | |
| Prototype on a survey-shaped mock | `e19.py` | |
| REVOLVER and VERSUS on the same mock | `e13.py` | `rsky.py a S1 g1 0 0` |
| Real SDSS galaxies split in halves | `e14.py dense`, `e14.py sparse` | |
| AbacusSummit split in halves | `abacus.py swater voxel exodus versus vide` | `../setup/install-ubuntu.sh versus` |

`e9.py` and `e12.py` are early versions of the edge tests. Use `e13.py` for REVOLVER and VERSUS, and `e19.py` for the
prototype.

## Shared code

| File | What it does |
|---|---|
| `root.py` | Finds the project folders. The other scripts import it |
| `fnd.py` | Runs each finder on a periodic box |
| `met.py` | Reads the void lists, matches them and measures the matter around them |
| `runner.py`, `check.py` | Run all finders on all cases, or on one small test box |
| `zob.py` | Runs the original ZOBOV code |
| `sky.py`, `rsky.py` | Make the survey-shaped mock, and run REVOLVER on it |
| `real.py` | Splits the real SDSS galaxies |
| `own.py` | The first version of the prototype |
| `e2lib.py` | The filters for `e2.py` and `e3.py` |
| `pk.py`, `bias.py`, `bq.py` | Check the power spectrum and the galaxy bias of the simulated samples |
| `pm.c`, `gal.c` | The simulation, and the step that places galaxies in it |
