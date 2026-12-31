# The third test, 27 December 2026: what each survey can give

It was made for the plan of the catalogs: how many voids each survey would give, how many of them away
from the edges, how real they are at the survey's galaxy density, and what the computing costs. What the scripts printed is in `output/`.

**No survey galaxies are used.** The galaxies come from our own simulation (`../pm.c`, `../gal.c`), and only the footprint and the density
follow the surveys. DESI's footprint is its public list of observed tiles. BOSS's is a simple outline without its small holes.

## Rerun it

    ../../setup/install-mac.sh                     # once: env/ and VIDE 2.0
    ./get.sh                                       # DESI's tiles and density tables, 0.9 MB
    ./make.sh 101 102 103 104                      # the universes: 3 minutes each on 4 cores, 1 GB in all. samples.py and cost.py need only 102
    export NT=4 NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4
    P="nice -n 10 ../../env/bin/python"
    $P footprint.py                                # first: the other scripts read its map
    $P samples.py                                  # about 8 minutes, 26 GB of memory

Everything goes to `data/round3/`, or to the folder in `VOIDS_ROUND3`.

## Which script made which number

| Result | Script | Output |
|---|---|---|
| Sky areas, and how much BOSS and DESI share | `footprint.py` | `footprint.txt` |
| Voids of each sample, and the share clear of the edges. The plan scales them to the real numbers of galaxies | `samples.py` | `samples.txt` |
| Truly empty and found again, against the galaxy density | `sparse.py 101 102 103 104` | `sparse.txt` |
| Are voids that two samples share more often real? | `shared.py 101 102 103 104` | `shared.txt` |
| What the gaps in DR1's sky do: the same galaxies in the same area without gaps, with them, and with DR1's uneven completeness | `patchy.py LRG2 101 102 103 104`, `patchy.py LRG1 102`, `patchy.py BGS 102`, `patchy.py LRG+ELG 102` | `patchy_*.txt` |
| Time and memory of our finder, its dependence on the grid, and the pair counts | `cost.py LRG2`, `cost.py LRG+ELG` | `cost_*.txt` |
| VIDE 2.0 on the same mocks | `cost_vide.py LRG2`, `cost_vide.py LRG+ELG`, after `cost.py` | `cost_vide_*.txt` |
| What another cosmology would change | `cosmology.py` | `cosmology.txt` |
| The fast finder against the prototype | `against_prototype.py` | `against_prototype.txt` |
| The map in the plan | `sky_map.py`, after `samples.py` | |

`fastvoid.py` is the finder of `../../prototype/voidlayer.py` on a box-shaped grid, in single precision, on several threads. It is the
start of the next version, not a finished tool. `mocks.py` cuts the surveys from the universes.

| Name | Sample | Redshift |
|---|---|---|
| `BGS` | DESI's bright galaxies above −21.5 | 0.1 to 0.4 |
| `LRG1`, `LRG2`, `LRG3` | DESI's red galaxies | 0.4 to 0.6, 0.6 to 0.8, 0.8 to 1.1 |
| `LRG+ELG` | DESI's red and emission-line galaxies together | 0.8 to 1.1 |
| `BOSS1`, `BOSS2` | BOSS | 0.2 to 0.5, 0.5 to 0.75 |

The outputs come from one run of all these scripts, from this folder, on 27 December 2026. `make.sh` was run again for universe 101 and gave the
same files. The other three universes were not made again.

## Limits

- `patchy.py` gives every spot the average completeness for its number of visits. Real fibres miss more galaxies in crowded spots.
- One simulated universe per survey sample, repeated to fill the volume, at z = 0.5 or 0.95. Nothing changes along the line of sight.
- The galaxies' motions shift them along one axis of the cube, not along the line of sight. That does not matter for counting voids, but don't use the shapes.
- "Volume clear of the edges" in `samples.txt` counts each place by the density of its galaxies.
- The simulated BOSS has 11% to 13% more galaxies than the real one, and the DESI samples are within 1% to 10% of theirs.
- The flag inside `fastvoid.py` guesses the survey's outline from the random points, and calls too many voids clear of the edges. Use
  `mocks.cover`, which takes the true outline.
