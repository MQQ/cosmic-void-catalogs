# The void finder, the catalogs and the cosmology

One low point of the smoothed galaxy density is one void. `voids.py` finds them, `catalog.py` turns one slice of a survey into a catalog. The finished catalogs, with every column and every test, are described in
[docs/catalog.md](../docs/catalog.md), what they say about the universe in the paper.

## The programs

Each explains itself in its first lines, and says how to run it.

**Finding the voids**

| File | What it does |
|---|---|
| `voids.py` | The finder. A grid suggests where to look, then every centre slides to the exact low point, summed over the galaxies themselves |
| `outline.py` | The part of space a survey has seen, and how much of a sphere around a void lies inside it |
| `surveys.py` | Reads SDSS main, BOSS DR12 and DESI DR1, makes the smooth map of the expected density, and cuts them into slices of redshift |
| `mocks.py` | Fetches the official mocks and writes them in the same form as the real surveys. Also makes surveys without structure (`noise`), the stand-ins for BOSS and SDSS, and mocks with one thing changed. `-early` gives our own mocks of BOSS the region that was observed first |
| `catalog.py` | Runs our finder or VIDE 2.0 on one slice, and measures every void in the same way |
| `stats.py` | Stacks the galaxies around the voids of one list, by size of the void, distance and angle |
| `job.py`, `pilot.py`, `turns.py` | All lists of one survey or mock, many mocks at once on a large machine, and programs that take turns for its memory |
| `matter.py`, `truth.py` | The matter of an AbacusSummit simulation on a grid, which mock voids are truly empty, and the chance that a void is |
| `release.py`, `catalog_numbers.py` | The files of a version of the catalogs with a check of them, and every number of the real lists that their documentation quotes |

**Statistics and comparisons**

| File | What it does |
|---|---|
| `compare.py` | Do the mocks look like the data? |
| `pairs.py` | Do two surveys see the same voids? |
| `pairs_chance.py` | Do they agree more often on voids with a higher chance of being truly empty? (30 December 2026, after the final reading) |
| `desivast.py` | Our voids against DESI's own catalog DESIVAST |
| `census.py` | The volume in which voids were looked for, their shapes, and their number once every survey has the same galaxy density |
| `fields.py` | How strongly the galaxies cluster in the maps that the finder sees, and how well red and emission-line galaxies agree |
| `cluster.py` | How the voids cluster with each other |
| `extremes.py` | The largest and emptiest voids, against those of the mocks |
| `results.py`, `figures.py` | All statistics, real surveys against mocks, and the figures of the catalogs |
| `inside.py` | Do other recipes for the galaxies explain why real voids hold more galaxies near their centres? |
| `catalog_2017.py` | Which voids of the 2017 BOSS catalog ([Mao et al.](https://arxiv.org/abs/1602.02771)) are truly empty, and which do the new lists find again? |

**Cosmology**

| File | What it does |
|---|---|
| `growth.py` | Growth and geometry from the galaxies around the voids: forecast, tests, real surveys |
| `ap_checks.py` | Two checks of the geometry: the same answer in two other maps, and no stretch across the sky. Also makes the stretched maps from which `growth.py` learns |
| `ap_why.py` | Why the first answers to a stretch were wrong, and where the two failed checks come from |
| `patterns.py` | False patterns on the sky in BOSS's and DESI's maps: do maps at different distances agree, does their clustering show it, does it explain the stretch across the sky, and does it follow the lines in which the SDSS camera scanned? |
| `stretch.py` | How much of a stretched map the voids of the real surveys still show, against the textbook |
| `universes.py` | Our own mocks from AbacusSummit's halos, version 1.0: the ruler of 28 December 2026 for BOSS and for DESI's galaxies above −20, and a first test in truly different universes |
| `recipes.py`, `recipes.json` | Our own mocks for all samples, with 15 recipes for the galaxies (`r00` to `r14`) and in other universes (`w001` and so on). All cluster like the real galaxies. `r00` is the ruler of the final method |
| `others.py` | What the final method says about other universes: known ones, which teach how large its misses are, and the hidden ones of the test set. `raise` turns the outcome of the test set into the last part of the errors |
| `sealed.py` | Draws the hidden universes, and opens the draw once at the end ([the rules](../docs/test-set.md)) |
| `nseries.py` | Part 4 of the test set: 84 mocks that others have made, read like a real survey |
| `cosmology.py` | Turns the measurements into the growth of structure, the matter density, and the test of gravity |
| `skymaps.py` | What the matter of the ten simulations does to the CMB: lensing and cooling |
| `cross.py`, `parts.py` | The lensing and the cooling of the CMB by our voids, against the simulations, and the lensing taken apart |
| `same_sky.py` | Do BOSS and DESI's red galaxies lens the CMB alike where both see the same sky? (31 December 2026, after the final reading) |
| `supervoids.py` | The cooling by low points of maps smoothed over 30 to 60 Mpc/h |
| `figures_cosmology.py` | The figures of the documents about cosmology |
| `figures_paper.py`, `paper_numbers.py` | The figures of the paper, and every number in it that comes from our results |
| `vectors.py` | What each fit of the growth and the geometry worked with: the numbers it fitted, what our own mocks led us to expect, their covariance, and the weights. With them the fits can be done again without the mocks |
| `chance_voids.py` | Every single void of the simulations that test the chance: the chance that it got, and how much matter there really is around it. Figure 2 of the paper is drawn from it |
| `calibration.py` | How often voids are truly empty along the whole scale of their chance. An earlier Figure 2 was drawn from it, nothing uses it now |
| `paper_table.py` | The paper's machine-readable table: all large voids of the real surveys that are clear of the edges, in the journal's format |

**Tests of the finder**

| File | What it asks |
|---|---|
| `test_grid.py` | Do the voids stay when only the grid moves? |
| `test_robust.py` | Do they stay when the assumed universe, the weights or the random points change, or when the map is flattened (`sets`)? |
| `test_truth.py` | Is the finder as good as the one of `benchmark/round3` at finding truly empty places? |
| `test_complete.py` | How many of the truly low places does it find? |
| `test_holes.py`, `test_edges.py` | How much of the surroundings of a void may be missing? |
| `test_vide.py` | Which holes and gaps may VIDE's map show? |
| `test_mocks.py` | Is the expected density good enough, and are the mocks read correctly? |
| `test_matter.py` | Does every slice of a matter file come from the right redshift? |
| `test_sky.py` | Do DESI's red and emission-line galaxies agree on the sky as they should? |
| `test_errors.py` | Do our own mocks scatter on the real maps of the CMB as much as the errors of the lensing and the cooling say? |
| `test_revolver.py` | How much do our voids differ from those of REVOLVER as published? |
| `selection.py` | Are the galaxies of our own mocks selected like the real ones: their number at each redshift, their clustering in the near, middle and far part of each sample, and the galaxies lost to fibres? (30 December 2026.) `twice`: what SDSS's weights did wrong until version 1.1 |
| `lost.py` | What do BOSS's lost galaxies change in the growth, the stretch and the chance? (30 December 2026, after the final reading) |
| `test_plain.py` | Does a second finder, written from the paper's description alone, see the same voids? And how many voids exist only because our Gaussian ends at four smoothing lengths? (this and the next seven: 31 December 2026, after the final reading) |
| `test_rules.py` | With REVOLVER's own rules, do our routines return REVOLVER's voids? |
| `test_shift.py` | As `test_grid.py`, for samples that it does not have |
| `early.py` | A fault in BOSS's flattened maps until version 1.1, and a region that our own mocks lacked: how large both are, and what they do to growth, stretch and the chance. `growth.py` corrects for the region now |
| `repeats.py` | How much of a survey's volume do the observers of our own mocks see more than once? |
| `front.py` | Do DESI's voids at z = 0.8 to 1.1 have more galaxies in front of them than other places? |
| `matter_grid.py` | How much of the expected lensing and cooling does the grid of the matter take away? `cross.py` puts it back now |
| `cleaned.py` | Our own mocks use the halos of AbacusSummit as its halo finder left them. What changes with the cleaned ones, which its team recommends? |
| `test_teachers.py` | Is the chance off in our own mocks because of the lost fibres, or because of the galaxies' places in their halos? |

`test_truth.py`, `test_holes.py`, `test_edges.py`, `test_vide.py` and the first runs of `test_grid.py` use the simulated surveys of [benchmark/round3](../benchmark/round3/README.md). Start these five with `round3.py`, for example `python round3.py test_grid.py LRG2`:
they need the module `mocks.py` of that folder, not the one with the same name here. The other tests use the real surveys and the
official mocks. What all programs printed is in `output/`, in `output/2026-12-29/` what they printed for version 1.1, with the final method but before the correction, and in `output/2026-12-28/` what the cosmology and the statistics printed on that day, before the final method. The catalogs were made on a machine with 192 cores.

**From nothing to the results,** on a machine with the data disk at `/data`:

    python surveys.py reduce /data             # the surveys: small files with positions, weights and expected density
    python job.py real 0 /dev/shm/w /data      # all lists of the real surveys, in /data/catalogs
    python job.py abacus 0 /dev/shm/w /data    # the same for a mock: abacus, ez, patchy, thin, cut, noise, or with one thing changed (abacus-slow)
    python matter.py 0 0.800 /data             # the matter of a simulation at one time
    python universes.py make 0 0 0.800 /data   # our own mocks in the assumed universe: phases 0 to 5, at each redshift. Then job.py c000 0 to 53, and truth.py own
    python truth.py mark 0-9 /data             # then learn and give: the chance, for all lists
    python results.py /data                    # all statistics (census.py, fields.py and cluster.py come first)
    python release.py real /data               # then mocks, changed, check, sums: version 1.0
    python ap_checks.py map tall abacus 0 LRG1 /ram /data      # a stretched map: tall, flat, wide, near, for every sample and simulated survey. growth.py learns from them
    python growth.py forecast /data            # then test and real. cosmology.py bias, results and choices
    python ap_checks.py small 0.27 /data       # the real surveys in another map. Then map 0.27 and 0.37 for all, sky, pole, and expect and real: the two checks
    python stretch.py stacks.npz growth_real.npz   # needs only these two files
    python universes.py make 1 0 0.800 /data   # galaxies in another universe. Then job.py c001 0, and universes.py show and recipe
    python skymaps.py 0-9 /data                # and slices, and observer for our own mocks. Then cross.py prepare, mocks, closed, real; parts.py; supervoids.py

**The final method** ([what it is and why](../docs/final-method.md)) reads growth and geometry in flat maps, whose lists lie in `/data/flat64`, and lensing and cooling in the usual ones, in `/data`. After `recipes.py tune`, `fetch` and `make`:

    FLAT=64 python job.py r00 12 /ram/w /data novide          # what observer 2 sees in phase 1, and the same for r01 to r14, r00-slow and the other changes, w001 and so on, ez, patchy, abacus and real
    FLAT=64 WHOLE=/ram/whole python job.py whole 3 /ram/w /data novide      # DESI's mocks as if its fibres could reach every galaxy (mocks.py whole makes them)
    FLAT=64 python job.py r00-early 12 /ram/w /data novide    # the same for BOSS with the region that was observed first
    FLAT=64 python ap_checks.py map tall r00 12 LRG1 /ram/w /data           # stretched maps, as before
    python truth.py mark 0-9 /data/flat64      # then own r00, learn, recipes and give: the chance, learned in flat maps
    python growth.py forecast /data/flat64     # then test. cosmology.py bias
    python others.py read w /data/flat64       # then truth w and miss w: the error for other universes
    python ap_checks.py expect /data/flat64    # the two checks of the geometry, from simulations alone
    python others.py judge w /data/flat64      # a rehearsal of the test day with the known universes. For the N-series: AS=patchy python nseries.py read, then judge
    python job.py r00 12 /ram/w /data          # the usual maps: r00, whole, and two observers of r01 to r14. Then truth.py own, learn and give in /data
    python cross.py prepare /data              # then mocks, closed, recipes and desi: the lensing. mocks and closed with isw: the cooling. supervoids.py make for r00
    python cosmology.py results /data/flat64   # takes the growth from there and the lensing from /data

**The catalogs, version 1.2,** come from both kinds of maps:

    AGAINST=r00 python results.py /data        # all statistics against our own mocks instead of DESI's mocks and the stand-ins, in /data/results_r00.npz
    python release.py real /data               # the main lists, then mocks, changed, check and sums
    FLAT=64 python release.py real /data       # the second set, from flat maps, in a folder flat/. The lists of the fast mocks have fewer columns
    python catalog_numbers.py /data/v1.2/real /data/v1.2/flat/real    # the numbers for the documentation
    python test_robust.py sets real 0 1 /data  # how many voids the two sets share

Only after the freeze: the test set (`others.py read u`, `truth u` and `judge`, `nseries.py read` and `judge`, `truth.py fresh`, `cross.py fresh`), `others.py raise`, because one of its rules failed, and then `real` everywhere, also in `inside.py`.
All of this happened once, on 29 December 2026: the scripts are in [cloud/final](../cloud/final/README.md). The test set is not to be read again. On 31 December three mistakes were repaired, and `real` ran once more everywhere, with the scripts in [cloud/v1.2](../cloud/v1.2/README.md). That was the last time. With the real surveys came the checks on other versions of the lensing maps (`LENS=act-curl python cross.py mocks kappa` and `real kappa` for each, then `versions`), which should show nothing. Their rule is in [final-method.md](../docs/final-method.md).

Eight settings in the environment bring back earlier versions, or change the map:

- `FLAT=64`: every patch of the sky of 0.9 degrees gets the number of galaxies that it should have. `job.py` and the others write to `/data/flat64`.
- `RULER=c000`: what the voids are compared with until 28 December 2026: DESI's mocks, but for BOSS and DESI's galaxies above −20 the surveys of `universes.py`. The default is now `r00`.
- `RULER=old`: `growth.py`, `cosmology.py`, `cross.py`, `parts.py`, `supervoids.py` and `truth.py` use the first rulers, before our own mocks: DESI's mocks for its galaxies above −20, and the stand-in `thin` for BOSS. The results they gave, together with `ANSWERS=moved`,
  are in `output/cosmology_first.txt`.
- `ANSWERS=moved`: `growth.py` learns what a stretched map does from mocks whose galaxies were moved, as until the evening of 28 December 2026. That was wrong, as an appendix of the paper explains. The results are in `output/cosmology_moved.txt`. `ANSWERS=maps`:
  stretched maps, but DESI's mocks and `thin` for all samples. The default is `own`: stretched maps, made from the same surveys that are the ruler.
- `LEVEL=fast`: `cross.py`, `parts.py` and `supervoids.py` subtract the mean of a CMB map at the voids of the fast mocks, as until 28 December 2026, and not at those of our own mocks.
- `EARLY=no`: `growth.py` leaves out the correction for the region of BOSS that was observed first, as until version 1.1.
- `GRID=no`: `cross.py` and `parts.py` leave the grid of the matter in the expected lensing and cooling, as until version 1.1.
- `OM=0.27`: `surveys.py` and `job.py` make the map with this matter density, and write to `/data/om0.27`.

## What the tests showed

- **The voids no longer depend on the grid.** At least 99.1% of the voids clear of the edges come back within 1 Mpc/h when it moves by a part of a cell, in all eight samples (`test_shift.txt` has the two dense ones), and at least 99.3% of the
  largest 300. The finder of round 3 brought back 70% to 88% within 5 Mpc/h when its grid moved by half a cell. Sizes measured on the grid (`r_core`, `r_zone`) change by 1% to 2%,
  and by 5% to 28% for the worst tenth.
- **Random points are too noisy, so we use a smooth map.** The finder compares the galaxies with the number expected at each place. Random points give that number with noise: with two draws
  of 25 per galaxy, only 79% of DESI's large voids at z = 0.6 to 0.8 are the same void (within 0.3 of a galaxy spacing). Now the random points only make a map of the sky, and the change with
  distance comes from a smooth curve. Two maps from independent random points give the same void in 95% of cases, and DESI's final map uses nine times as many points as each of these.
  With the smooth map, too, 99.7% of the voids stay within 1 Mpc/h when the grid moves.
- **It is as good as before.** On two simulated surveys like DESI's red galaxies at z = 0.6 to 0.8, 63.7% of the large voids clear of the edges are truly empty (before: 64.0%), and
  there are 13% more of them. For small voids it is 45.9% (48.0%), with 15% more.
- **Small holes hardly hurt, large gaps do.** What counts most is the share of a 30 Mpc/h sphere around the void that is missing. The table shows by how much less often a void is
  truly empty than the same place in a survey without holes or gaps.

  | Share missing | Round holes in a simulated BOSS | DESI DR1's tiles |
  |---|---|---|
  | up to 10% | 0.00 to 0.01 | 0.00 to 0.05 |
  | 10% to 20% | 0.02 to 0.04 | 0.02 to 0.13 |
  | 20% to 40% | 0.08 to 0.10 | 0.06 to 0.16 |
  | more | 0.19 to 0.27 | 0.16 to 0.22 |

  At the same share, one large hole hurts a little more than many small ones.
- **So a void is clear of the edges** when at least 90% of a sphere around it lies inside the survey. The sphere has a radius of two galaxy spacings: 30 to 38 Mpc/h, and 11 to 13 for the two dense samples.
  Holes count like edges.
- **VIDE's voids need VIDE's own flag,** `vide_edge`. The centre of a VIDE void is the average of its galaxies' positions, so it nearly always lies well inside the survey, also when the void
  itself runs into an edge.
- **Small holes must be hidden from VIDE.** Its flag marks every void that touches a border of the map, and a hole as wide as half a degree counts as one. In a simulated BOSS at z = 0.5 to 0.75 with 8% of its
  area in such holes, 12% of VIDE's voids stay clean, against 59% without holes, and those 12% are truly empty less often (0.23 against 0.30). If VIDE's map doesn't show the holes, 57% stay clean, and they are
  truly empty as often as without holes. The same goes for the gaps between DESI's tiles:

  | Hidden from VIDE's map: gaps narrower than | DESI red, z 0.6 to 0.8: clean | truly empty | DESI bright: clean | truly empty |
  |---|---|---|---|---|
  | nothing | 16% | 0.27 | 9% | 0.25 |
  | 1.5 galaxy spacings | 20% | 0.26 | 16% | 0.27 |
  | **2.5 galaxy spacings** | **28%** | **0.28** | **20%** | **0.28** |
  | 4 galaxy spacings | 33% | 0.28 | 23% | 0.28 |

  We hide those narrower than 2.5 spacings, and ask for our own rule as well. Together they give 25% and 17% of VIDE's voids, truly empty in 0.29 and 0.30 of cases.

## What the official mocks showed

25 AbacusSummit mocks and 100 EZmocks of DESI, 100 of BOSS, and ten surveys without structure went through `job.py` with all finders. The other fast mocks followed without VIDE, and then our own mocks. The printed results are in `output/`:
`truth_*.txt`, `compare.txt` and `noise.txt`.

- **Truly empty** (`truth.py show`): the matter within 20 Mpc/h of the centre is among the emptiest tenth of all places (10 Mpc/h for the two dense samples). Ten AbacusSummit mocks, but for SDSS, BOSS
  and DESI's galaxies above −20 our own 40 mocks, with the matter at the right time. Voids clear of the edges, and in brackets those near one:

  | Sample | Large | Small | VIDE |
  |---|---|---|---|
  | SDSS main (our own), z 0.02 to 0.106 | 70% (51%) | 43% | 25% |
  | DESI bright, above −20, 0.02 to 0.24 | 72% (59%) | 49% | 24% |
  | DESI bright, above −21.5, 0.1 to 0.4 | 75% (59%) | 57% | 29% |
  | DESI red, 0.4 to 0.6 | 72% (53%) | 53% | 33% |
  | DESI red, 0.6 to 0.8 | 70% (52%) | 52% | 33% |
  | DESI red and emission-line, 0.8 to 1.1 | 61% (43%) | 41% | 31% |
  | BOSS (our own), 0.2 to 0.5 | 73% (63%) | 54% | 34% |
  | BOSS (our own), 0.5 to 0.75 | 58% (48%) | 49% | 33% |

- **The chance** (`truth.py learn`) is a logistic regression on numbers that every void has: the galaxies within 10 to 44 Mpc/h against those expected, how many are expected, sizes in galaxy spacings, the
  depth, and how much of the surroundings was seen. There is one model per sample and finder. Learned in some simulations and tested in others, it is off by 8 points at most for large voids, 2 for small and 9 for VIDE's. In the five simulations of the [test set](../docs/test-set.md) it was 9 at most.
- **BOSS and SDSS have no mocks with known matter.** Their models, and that of DESI's galaxies above −20, come from our own mocks (`recipes.py`, set `r00`), whose galaxies cluster like the real ones. Learned from the other
  samples, the chance would be off by up to 11 points for BOSS's near half and 21 for its far one. Until version 1.0 SDSS's model came from a stand-in cut out of DESI's simulated galaxies, and was 9 points too high.
- **What if the real galaxies cluster more than the mocks'?** (`truth.py strain`, made with the first chances) With 10% more, the chance is too high by 1 to 6 points, and 10 for SDSS.
- **What if the galaxies sit in their halos in another way?** (`truth.py recipes`, `truth_recipes.txt`) In our surveys with 14 other recipes the total of the chance is off by up to 5 points, and single tenths of the scale by up to 14.
  An earlier test with fewer recipes (`truth_recipe.txt`) had shown that the first chances of BOSS and of DESI's galaxies above −20, learned in mocks that cluster 8% to 12% too little, were too high.
- **Two surveys see the same voids** (`pairs.py`, `pairs.txt`, `pairs_where.txt`): BOSS and DESI's red galaxies find 29% to 30% of each other's voids, the mocks predict 27%, and chance gives 2%. SDSS and DESI's faint
  galaxies find 57% and 63% (mocks 53% and 51%, chance under 1%). DESI's red and
  emission-line galaxies find 13% to 14% of each other's, less than the mocks' 14% to 16%.
- **Why less than the mocks?** (`fields.txt`, `test_sky.txt`) Mostly because the mocks' galaxies cluster too strongly at z = 0.8 to 1.1. The real red ones cluster 5% less, the emission-line ones 4%, and the
  product of the two real maps is 8% lower: 5% from the clustering, 3% an extra disagreement.
  `pairs.py` has three controls. `weak` moves 4% of the mocks' galaxies to random places: the voids found again fall from 15.8% and 14.3% to 14.4% and 13.1% (real: 13.6% and 12.5%). `flat` takes every pattern off the sky, in the
  real survey and the mocks: 14.5% and 13.0% against 16.0% and 14.4%. `imaged` gives the mocks DESI's weights against uneven imaging, fitted to the mocks themselves: no change. The cause of the extra 3% is only partly known.
- **The statistics** (`results.py`, `statistics.txt`): for large voids 8 of 134 tests give a probability below 1%, for small ones 26 of 124 and for VIDE's 7 of 107, not counting the emptiness itself. From z = 0.1 on, our voids have
  more galaxies near their centres than the mocks', the large ones by 2% to 13%, the small ones by 1% to 11%. VIDE's don't, except at z = 0.8 to 1.1.
- **The 2017 catalog** (`catalog_2017.py`, `catalog_2017.txt`): 46% of its 1,165 voids clear of the edges are truly empty.

## The columns

All columns are explained in [docs/catalog.md](../docs/catalog.md#the-columns). The lists that `job.py` writes hold fewer than the finished files: `release.py` adds the names, `primary`, `twin`, the `in_` columns, the axes
and the spacing.
