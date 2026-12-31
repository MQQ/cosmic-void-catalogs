# Cosmic voids from SDSS, BOSS and DESI DR1, version 1.2

Cosmic voids from the three large public galaxy surveys, and the same lists from simulated surveys (mocks). One code, one cosmology, and the same measurements for every void. They belong to the paper: Q. Mao, *Which Cosmic Voids Are Real? One Catalog from Three Galaxy Surveys, and Five Tests of the Standard Model* (in preparation). [The programs](../finder/README.md) that made them are public, too.

- **26,355 large voids, 109,163 small ones, and 22,177 found by VIDE 2.0,** clear of the survey edges, at z = 0.02 to 1.1. Where samples share space the same place counts twice in these numbers. Counted once, there are 23,599, 97,864 and 20,425.
- **Every void has a chance of being truly empty of matter,** learned from simulations. It adds up to about 17,200 of the large voids, 51,600 of the small ones and 6,900 of VIDE’s.
- **The mocks went through the same code:** 60 mocks of our own with known matter, 25 AbacusSummit mocks and 400 EZmocks of DESI, and 500 Patchy mocks of BOSS. See [The mocks](#the-mocks).

Which list to use:

| Your question | List |
|---|---|
| Where are the voids? What do they do to other maps? | `large` |
| What does the average void look like, to a high precision? | `small`, and `large` with it |
| Would another method have found the same? | `vide` |
| Which voids are the safest? | `confirmed`, or a high `p_empty` |

## The files

**Most people need only `real.tar.gz`.** Unpack all packages in the same folder.

| Package | Size | What it holds |
|---|---|---|
| `real.tar.gz` | 117 MB | The voids of the real surveys, with the galaxies around them |
| `flat-real.tar.gz` | 33 MB | The [second set](#two-sets-of-lists) of the real surveys, behind growth and geometry in the paper |
| `maps.tar.gz` | 19 MB | What each survey has seen |
| `results.tar.gz` | 27 MB | The numbers behind the figures and tables of the paper |
| `mocks-r00.tar.gz` | 2.3 GB | Our own mocks, the best guide to what voids look like |
| `mocks-abacus.tar.gz` | 0.7 GB | DESI’s AbacusSummit mocks |
| `mocks-ez.tar.gz` | 2.4 GB | DESI’s fast mocks, for error bars |
| `mocks-patchy.tar.gz` | 1.1 GB | BOSS’s fast mocks, for error bars |

`README.md` is this text, and `SHA256SUMS` has the checksums of all files inside. The lists (`.fits`) are FITS tables, with units and short comments. Astropy, TOPCAT and others read them. The `.npz` files are archives of NumPy arrays.

| File | What it holds |
|---|---|
| `real/large.fits`, `small.fits`, `vide.fits` | The voids of all samples, one row each |
| `real/confirmed.fits` | Voids that two surveys see independently |
| `real/profiles_large.fits`, `_small`, `_vide` | Two images, `GALAXIES` and `EXPECTED`: the galaxies around every void, and those expected, in 50 shells of 2 Mpc/h. Row i belongs to row i of the list |
| `real/stacks.npz` | The galaxies around all voids together. For example `LRG2_NGC_large_D`, and `_R` for those expected: an array of 9 classes of void size, 50 shells of 3 Mpc/h, and 20 steps in the cosine of the angle to the line of sight. `_voids`, `_size` and `_z` hold the number of voids in each class, and the sums of their sizes and redshifts. `sizes` has the limits of the classes, in units of the galaxy spacing. Voids without a size `r_half` are left out: 737 of VIDE’s that are clear of the edges, hardly any of ours |
| `flat/real/large.fits`, `small.fits`, `stacks.npz` | The second set |
| `maps/<sample>_<cap>.fits` | What each survey has seen: its outline, and the density of galaxies expected at each place and distance |
| `mocks/<set>/<number>_large.fits` and so on | The same lists from the mocks. `r00` and `abacus` also say what matter really lies around each void |
| `mocks/<set>/<number>_stacks.npz` | The same stacks from the mocks |

A mock without any void of a sample simply has no rows for it. That happens only for the large voids of SDSS’s small southern patch.

**The numbers behind the paper** are in `results/`. The names of the arrays say the sample and the quantity, such as `LRG2|main|fit`, and the program in the last column explains them.

| File in `results/` | What it holds | In the paper | Program |
|---|---|---|---|
| `cosmology/growth_fit.npz` | All that the fit of growth and geometry needs: the measured numbers of each sample, what our mocks expect, how that answers to a change, and the covariance | Table 5 | `vectors.py` |
| `cosmology/growth_real.npz` | The fits, in twelve versions | Table 5, Figure 5 | `growth.py` |
| `cosmology/cosmology_results.npz` | Growth, geometry, lensing, and gravity of each sample, and the averages | Table 5, Figures 6 to 8 | `cosmology.py` |
| `cosmology/cross_real_kappa.npz`, `cross_real_isw.npz` | Lensing and cooling of the CMB: each sample, the covariance, the averages | Section 8, Figures 7 and 8 | `cross.py` |
| `cosmology/cross_profile_kappa.npz` | The lensing around the voids by distance, in the surveys and in our mocks | Figure 7 | `cross.py` |
| `cosmology/cross_supervoids_together.npz` | The cooling by supervoids, for five smoothing lengths | Figure 8 | `supervoids.py` |
| `cosmology/cross_normal_*.npz`, `cross_parts_show.npz` | Tests of the lensing: the scale of the maps, and the voids against the galaxies | Section 8 | `cross.py`, `parts.py` |
| `cosmology/cross_same_sky_show.npz` | The lensing by BOSS and by DESI where both see the same sky | Section 9.2 | `same_sky.py` |
| `statistics/chance_voids.npz` | 1.6 million voids of simulations that `p_empty` had not seen: their chance, and the matter around them | Figure 2 | `chance_voids.py` |
| `statistics/results.npz`, `compare.npz` | Numbers, sizes, profiles, shapes, and clustering of the voids, in the surveys and the mocks | Figure 3 | `results.py`, `compare.py` |
| `statistics/pairs_chance.npz`, `pairs/middle_NGC.npz` | Voids that two surveys see | Figure 4 | `pairs_chance.py`, `pairs.py` |
| `statistics/slab.npz` | The galaxies near the plane of the celestial equator | Figures 1 and 4 | `figures.py` |

With the packages `real` and `results`, the programs draw every figure and write every number and table of the paper again. In the folder of the programs, with the packages unpacked in `data`:

    export RULER=r00 PAIRS=data/results/pairs
    python finder/figures_paper.py data/results/cosmology data/results/statistics data finder/output/truth_learn.txt figures
    python finder/paper_numbers.py data/real data/results/statistics data/results/cosmology finder/output numbers

## Two sets of lists

**The main set comes from the maps as they are,** with the weights that the surveys' teams give. Use it unless you have a reason not to.

**The second set, `flat/`, comes from flattened maps.** In every patch of 0.9 degrees the weights of the galaxies are scaled until the patch holds the number of galaxies that the survey should have there, over the whole range of redshift of the sample. No pattern on the sky survives that, neither a flaw of the images nor a real structure, as long as it is the same at all distances. The paper uses this set for growth and geometry, because BOSS's map has a false pattern along the lines in which the camera of SDSS scanned the sky. Its mocks were treated in the same way. Their lists are not here, but what they gave for the fit is in `results/cosmology/growth_fit.npz`. **Don't compare the second set with the mocks of the main set.**

The two sets share most voids: 58% to 83% of the large ones, depending on the sample, and 74% to 91% of the small ones have a counterpart in the other set within half a smoothing length. That is about what one galaxy in ten, left out at random, changes too. Of the voids with a chance above 0.8 it is 67% to 93%, and 91% to 97%.

The flat set has 26,969 large voids and 110,527 small ones clear of the edges.

## The samples

Voids clear of the edges, and in brackets the share that should be truly empty.

| `sample` | Galaxies | Redshift | Number | Spacing, Mpc/h | Large voids | Small voids | VIDE |
|---|---|---|---|---|---|---|---|
| `SDSS` | SDSS main (DR7), above −20 | 0.02 to 0.106 | 132,834 | 5.7 | 522 (69%) | 2,073 (44%) | 242 (23%) |
| `BGS20` | DESI bright, above −20 | 0.02 to 0.24 | 996,226 | 6.6 | 2,609 (73%) | 10,620 (51%) | 1,087 (24%) |
| `BGS` | DESI bright, above −21.5 | 0.1 to 0.4 | 300,043 | 15.6 | 840 (69%) | 3,521 (52%) | 409 (28%) |
| `LRG1` | DESI red | 0.4 to 0.6 | 506,911 | 16.0 | 1,861 (70%) | 7,751 (51%) | 1,554 (33%) |
| `LRG2` | DESI red | 0.6 to 0.8 | 771,894 | 16.1 | 3,325 (68%) | 14,022 (51%) | 2,866 (33%) |
| `LRG+ELG` | DESI red and emission-line | 0.8 to 1.1 | 1,876,187 | 15.2 | 9,524 (60%) | 40,551 (40%) | 9,590 (29%) |
| `BOSS1` | BOSS DR12 | 0.2 to 0.5 | 604,001 | 15.2 | 3,814 (73%) | 15,242 (55%) | 3,022 (35%) |
| `BOSS2` | BOSS DR12 | 0.5 to 0.75 | 594,003 | 18.9 | 3,860 (60%) | 15,383 (51%) | 3,407 (35%) |

- The **spacing** is the mean distance between neighbouring galaxies. It sets the smoothing, so a denser sample has smaller voids.
- **Samples share space.** SDSS and DESI’s two bright samples do, and so do BOSS and DESI. Rows with `primary` have no better sample of similar density over the same place. That counts each place nearly once: the two dense samples have an order of their own, so a void of `BGS20` and one of `BGS` can still mark the same place.
- The lists also hold the voids near an edge: 36,680 large ones, 144,569 small ones and 51,878 of VIDE’s in all.
- North and south of the Milky Way (`cap` NGC and SGC) are separate patches of sky.

## How a void is found

**Large and small voids: our own finder.** The galaxies are smoothed with a Gaussian and divided by the number expected at each place. Every low point of that ratio is a void, if it lies inside the survey, and more than half of the Gaussian does too. The smoothing length is one galaxy spacing for the large voids and 0.6 of it for the small ones. A grid only suggests where to look: each centre then slides to the exact low point, summed over the galaxies themselves. The search happens in redshift space, in a flat universe with matter density 0.3152. Distances are comoving, in Mpc/h.

**What the program does beyond that,** and what matters if you want to repeat it:

- **The Gaussian ends smoothly at four smoothing lengths,** because one that is cut would make false low points. Where it reaches no galaxy (less than 0.00001 of the expected density), it is drawn again out to six, and then to eight. In deep voids the last galaxies in reach decide where the lowest point is, so this matters: with a Gaussian out to seven smoothing lengths, 1.7% of the large voids and 4.3% of the small ones clear of the edges would have no low point of their own (12% in the small ones of `SDSS`, 8% in `BGS20`). The mocks have the same.
- **Where even eight smoothing lengths reach no galaxy, there is no void in the list.** That costs a few of the deepest: without this rule there would be 11 more small voids, all in `SDSS` and `BGS20`.
- **A few voids are listed twice.** In flat ground the slide from the grid to the low point can stop at two places. 54 pairs of large voids and 836 pairs of small ones lie closer than one smoothing length, 37 and 429 of them clear of the edges.

**VIDE 2.0,** unchanged, in its survey mode. It builds voids from the cells around the galaxies. Holes and gaps narrower than 2.5 galaxy spacings are hidden from it, because it would otherwise throw away nearly every void next to one.

**Truly empty** has one meaning everywhere here: the matter within 20 Mpc/h of the centre is among the emptiest tenth of all places in the universe. For the two dense samples, `SDSS` and `BGS20`, whose voids are half as large, it is the matter within 10 Mpc/h. (Strictly it is a little less than a tenth: 9.3% to 9.8% of random places pass, because the limit comes from the cells of a grid, and the matter at a void is interpolated between them.)

## The columns

| Column | Meaning |
|---|---|
| `name` | Sample, cap, finder and number, for example `LRG2-N-L00017` |
| `sample`, `cap`, `id` | The number counts from the largest void of its sample and cap |
| `ra`, `dec`, `z` | The centre on the sky, and its redshift |
| `x_mpch`, `y_mpch`, `z_mpch` | The same in comoving Mpc/h. We sit at the origin, z points north |
| `spacing`, `sigma` | The mean distance between galaxies of this sample, and the smoothing length |
| `depth` | The smoothed galaxy contrast at the centre: −1 means no galaxies |
| `r_half` | Radius of the largest sphere around the centre that holds half the expected number of galaxies. **The size to use:** it is defined the same way for every finder. For 16% of the large voids and 31% of VIDE’s, smaller spheres reach half as well. None for 6 large voids, 28 small ones and 3,909 of VIDE’s, nearly all because they hold more than half already within 10 Mpc/h |
| `r_core`, `r_zone` | Radius of a sphere with the volume of the valley: its part below the mean density, and all of it. **Rough numbers,** counted in cells of the grid: when the grid moves by a quarter of a cell, they change by more than a factor of two for 8% of the small voids. 26 large and 217 small voids have a `r_core` of 0 |
| `n20`, `w20`, `e20` | Galaxies within 20 Mpc/h, their summed weights, and the number expected. Also for 10, 16, 30 and 44. The galaxies are counted in shells of 2 Mpc/h, hence 16 and 44 |
| `cover`, `cover20`, `cover30` | Share of a sphere inside the survey: with a radius of two spacings, of 20 and of 30 Mpc/h. Measured with random points, so good to about 0.01 |
| `clear` | **Clear of the edges:** `cover` is at least 0.9. For VIDE’s voids: and `vide_edge` is 0 |
| `p_empty` | **The chance that the void is truly empty** |
| `primary` | No better sample of similar density covers this place |
| `twin` | Large voids of the real surveys only: does another survey see it too? 1 yes, 0 no, −1 not tested |
| `in_large`, `in_small`, `in_vide` | Row of the nearest void of the same sample in the other lists, if it lies within one galaxy spacing. −1 if there is none. Rows count from 0 |
| `long_x` to `long_z`, `short_x` to `short_z` | Direction of the long and of the short axis, as unit vectors without a sign |
| `curve1` to `curve3`, `mu1` to `mu3` | How fast the logarithm of the density rises along the long, the middle and the short axis, per sigma², and how close each axis lies to the line of sight (1 along it, 0 across). In places almost without galaxies the first three get very large: `curve3` is above 10 for 10,138 small voids. Use them as an order, not as a size |
| `r_vide`, `vide_edge`, `vide_galaxies`, `vide_contrast`, `vide_central`, `vide_ellipticity` | VIDE’s own radius, edge flag (0 is clean), number of galaxies, contrast between rim and lowest point, density in the middle, and elongation |
| `delta10`, `delta20`, `delta30` | Mocks with known matter: the true contrast of the matter within that distance |
| `rank10`, `rank20`, `rank30`, `empty` | The same mocks: the share of all places with less matter within that distance, and whether the void is truly empty |

**Which list has which columns.** `delta10` to `empty` exist only in `r00` and `abacus`, `primary`, `twin` and the axes `long_x` to `short_z` only in the lists of the real surveys. The [second set](#two-sets-of-lists) has no `twin` and, without VIDE’s voids, no `in_vide`. The fast mocks (`ez`, `patchy`) hold a short list: `sample`, `cap`, `id`, `ra`, `dec`, `z`, `depth` (for VIDE’s voids `r_vide`), `r_half`, `cover`, `clear` and `p_empty`.

`confirmed.fits` compares four pairs: `close` (DESI’s galaxies between −19 and −20 with SDSS), `near` (DESI bright with BOSS), `middle` (DESI red with BOSS) and `far` (DESI red with DESI emission-line). `apart` is the distance between the two centres. Numbers ending in 1 and 2 are counted with the galaxies of the first and of the second sample, which have no galaxy in common.

## How to use them

1. **Take the voids with `clear`.** Near an edge the finder can’t tell a void from the end of the survey.
2. **Weight by `p_empty`, don’t cut.** Where galaxies are sparse, many voids are noise, and the chance knows it.
3. **Use the voids of the mocks as your random points and your error bars.** They went through the same finder with the same edges. Random points spread over the survey don’t keep the distances from each other that voids have.
4. **Compare surveys at one galaxy density.** A sparser survey finds fewer and larger voids.
5. **The voids were found in redshift space.** There the galaxies’ motions change which places look empty, so a stack of these voids is squashed even in a perfect map. Send mocks through the same finder instead of using a formula for real-space voids.
6. **The small voids overlap the large ones.** Most large voids have a small one inside.

## The mocks

| Set | Number | What it is |
|---|---|---|
| `r00` | 60 | **The best guide to what voids look like.** Our own mocks with known matter: galaxies in the halos of AbacusSummit simulations, each seen by four observers, with the sky, the density and the completeness of the real surveys. All eight samples. Their galaxies cluster like the real ones: 0.99 to 1.01 times their power in seven samples, 0.88 ± 0.10 for `SDSS`. One thing they lack: they lose no galaxies to fibres that can’t be close to each other, as the real surveys do |
| `abacus` | 25 | DESI’s own mocks from the AbacusSummit simulations, with its fibre assignment replayed. `BGS20` and the stand-in for SDSS are cut from its simulated bright galaxies |
| `ez` | 400 | DESI’s fast mocks. For error bars only |
| `patchy` | 500 | BOSS’s fast mocks. For error bars, and for the numbers and sizes of BOSS’s voids |

- **The number of a survey in `r00`** is ten times the simulation plus the observer: 0 to 3, 10 to 13, and so on, up to 143. Observers in the same simulation see partly the same voids, so count simulations for error bars, not surveys.
- **The matter** was measured around the voids of all `r00` and of `abacus` 0 to 9.
- **VIDE** ran on `r00`, `abacus`, and the first 100 of `ez` and `patchy`.
- **The samples of a set** are those that its simulations can give. `abacus` has DESI’s and the stand-in for `SDSS`, `ez` DESI’s without `BGS20`, and `patchy` BOSS’s two.
- **The paper used more mocks than these,** 3,843 in all: the second set of lists from mocks, 14 other recipes for galaxies in halos, other universes, and surveys without any structure. They served to test the method and to find its errors. They are not here, because hardly anybody will need them. The programs make them again.

## What was tested

| Question | Answer |
|---|---|
| Do the voids depend on the grid? | No. At least 99% of the voids clear of the edges come back within 1 Mpc/h when it moves (99.1% to 99.9%, fewest among the small voids of `SDSS`), and a run from scratch gives the same list. With another number of processor cores `r_core` changes for six voids in ten thousand, and with it the order of a few rows |
| Does another program find the same voids? | Yes. A second finder, written from the description alone and sharing no routine with ours, was run on 11 of the 16 maps. Of its voids clear of the edges ours has 98.9% to 99.8% (large) and 95.6% to 99.4% (small, fewest in `SDSS` and `BGS20`). It misses 6% to 9% of our large voids and 8% to 20% of the small ones: low points that its coarser search skips, and those that exist only because our Gaussian ends ([above](#how-a-void-is-found)). With the rules of [REVOLVER](https://github.com/seshnadathur/Revolver), whose method we use, our routines give 99.8% of REVOLVER’s own voids at the same place |
| On the assumed universe? | Hardly. With a matter density of 0.29 or 0.34 instead of 0.3152, 97% to 99.8% come back within half a smoothing length. Their sizes change by 1.6% at most |
| On the weights of the galaxies? | Without the weights against uneven imaging, 95% to 100% of the large voids come back. Without any weights, which also repair missing redshifts, it is 61% to 80% in DESI, 89% to 94% in BOSS and 99% in SDSS |
| On single galaxies? | Yes. With one galaxy in ten left out, 69% to 81% of the large voids come back, and 66% to 76% of the small ones. That is the noise of sparse galaxies, and the reason for `p_empty` |
| Are they empty of matter? | In the simulations, 58% to 75% of the large voids clear of the edges are truly empty, 41% to 57% of the small ones, and 24% to 34% of VIDE’s. Any place: 10% |
| Is the chance right? | In simulations that it had not seen, voids with the same chance were off by 8 points at most for the large ones, 2 for the small ones and 9 for VIDE’s. In the test set, which was opened once after everything was frozen, it was 9 at most for our own voids. When the galaxies sit in their halos by another recipe, the total is off by up to 5 points, and voids with the same chance by up to 14 |
| Do we miss voids? | Of the deepest 1% of the low points in the matter, smoothed like our large voids, we find 59% to 85%. By chance it would be 1% to 3%. Of the shallower half we find 38% to 57% |
| Do two surveys see the same voids? | Two of four pairs do as often as the mocks predict. BOSS and DESI’s red galaxies: 29% and 30% (mocks 27%, chance 2%). SDSS and DESI’s fainter galaxies: 57% and 63% (mocks 53% and 51%, chance under 1%). The others agree less often. BOSS and DESI’s bright galaxies: 27% and 23% (mocks 32% and 34%, with fewer than 200 voids in each). DESI’s red and emission-line galaxies: 13.6% and 12.5% (mocks 15.8% and 14.3%). In both large pairs the agreement rises with `p_empty` as in the mocks, from 14% below 0.2 to 37% above 0.8 for BOSS and DESI’s red galaxies |
| Does an independent catalog agree? | Yes. 97% of our large `BGS20` voids lie inside a void of [DESIVAST](https://arxiv.org/abs/2411.00148)’s VoidFinder list (random places: 68%). Of its 74 largest spheres, 70 hold one of our centres (29% by chance) |
| Do they look like the mocks’ voids? | Mostly. Of 134 comparisons of the large voids’ numbers, sizes, profiles, shapes and clustering, 8 have a probability below 1%, three of them for `BGS20`. For the small ones it is 26 of 124, and 7 of 107 for VIDE’s |

## What to be careful with

- **Many voids are noise.** Of the large voids clear of the edges, one in three is not truly empty.
- **The official mocks of `BGS20` and `SDSS` are weaker.** The faint galaxies of DESI’s simulated sample cluster 12% less than the real ones, in power. So the real voids are 2% to 5% larger than those in `abacus`. Against `r00` the sizes agree: 20.2 and 20.3 Mpc/h for `BGS20`, 17.9 and 18.7 for `SDSS`, which is within the scatter of so few voids.
- **`p_empty` drifts a little inside `LRG+ELG`:** it is 3 points too high near z = 0.8 and 2 points too low near z = 1.1.
- **`p_empty` depends on how strongly the galaxies cluster.** For `SDSS`, `BGS20` and BOSS it was learned in `r00`, for the other samples in `abacus`, whose galaxies lose fibres as the real ones do. Learned in mocks whose galaxies cluster 8% to 12% too little, it would be 3 points higher for our voids and 3 to 5 for VIDE’s.
- **The chances of BOSS’s voids are 1 to 2 points too high,** because the mocks they were learned in lose no galaxies to fibres. BOSS lost 4%, and 1.3% to failed redshifts. This was measured when the catalogs were finished ([how](final-method.md#boss-and-its-lost-galaxies)), and is not corrected. The same must be expected for `BGS20`, whose chances were learned in the same mocks: in `BGS`, whose galaxies are the brighter ones of the same survey, lost fibres alone make such a chance 1 to 2 points too high. Beyond z = 0.67 BOSS’s galaxies also have 18% more variance than those of `r00`.
- **`LRG+ELG`:** beyond z = 0.9 the mocks’ galaxies cluster too strongly. These voids also have more matter in front of them than other places, probably because distant galaxies got fewer fibres where the sky is crowded. In the mocks this takes away almost a quarter of their lensing.
- **The real voids hold a few more galaxies near their centres** than those of the official mocks: the large ones 12% to 13% at z = 0.1 to 0.5, and 2% to 6% beyond. Against `r00`, and without the effect of the lost fibres, it is 6% for `BOSS1` and `LRG1`, 10% for `LRG2`, 3% fewer in `LRG+ELG`, and no difference in the other four. None of the fifteen recipes repairs all samples. The reason is not known.
- **The fast mocks (`ez`, `patchy`) have other profiles than the real voids.** Don’t learn shapes from them.
- **`r00` rests on one recipe** for placing galaxies in halos, tuned until they were as numerous and clustered as strongly as the real ones. With 14 other recipes the chances change by up to 5 points in total.
- **Our own mocks use the halos of AbacusSummit as its halo finder left them,** and not the cleaned version that its team recommends. Made again from the cleaned halos, they give the same chances within one point, and what we expect of growth and geometry changes by a tenth of the errors ([the numbers](final-method.md#the-halos-of-our-own-mocks)).
- **The SDSS stand-in** covers 62% of SDSS’s sky and has far more edges than SDSS itself: the volume in which its voids are clear of them is only 29% of SDSS’s. So take `r00` for SDSS, not `abacus`.
- **Some of our own mocks see a place twice.** A survey that is larger than the cube of its simulation sees some of it from two sides: 10% of the volume of `BOSS1`, 29% of `BOSS2`, 20% of `LRG1`, 34% of `LRG2` and 59% of `LRG+ELG`. So these mocks have fewer independent waves than their volume says.
- **The simulations that teach the chance share one cosmology.** In another universe it could be off.
- **There are no supervoids in the lists.** One smoothing length per sample means that a very large empty region shows up as several voids.

## Known faults

Small, and left as they are:

- **Our own mocks of BOSS don’t have the region that was observed first,** a tenth of the northern sky, with fewer galaxies below z = 0.43. So the chances there come from mocks with too many of them. It concerns 239 large voids and 1,006 small ones clear of the edges. In mocks with the region, the chance of the large ones is still right, and that of the small ones 4 points too low.
- **Some small things:** 751 of the 1.9 million galaxies of `LRG+ELG` are in it twice, once as red and once as emission-line galaxies. The magnitudes of `SDSS` have no correction for evolution, those of `BGS20` do; with one, `SDSS` would have 5.5% more galaxies. `BGS20` has no weights against uneven imaging, because DESI’s team gives none.

## Sources

- **SDSS:** the NYU value-added catalog of DR7, sample `bright0` with its own random points ([Blanton et al.](https://arxiv.org/abs/astro-ph/0410166)).
- **BOSS:** the large-scale structure catalogs of DR12 ([Reid et al.](https://arxiv.org/abs/1509.06529)), and the MultiDark-Patchy mocks ([Kitaura et al.](https://arxiv.org/abs/1509.06400)).
- **DESI:** the clustering catalogs of DR1 ([DESI Collaboration](https://arxiv.org/abs/2411.12020)), its AbacusSummit mocks and EZmocks, and magnitudes from the FastSpecFit catalog, version 2.1.
- **AbacusSummit:** halos and particles of its base boxes ([Maksimova et al.](https://arxiv.org/abs/2110.11398)).
- **VIDE:** [Sutter et al.](https://arxiv.org/abs/1406.1191), version 2.0.

## License and credits

The lists and the numbers are under the [MIT license](../LICENSE). The galaxies that they were made from belong to the surveys: SDSS and BOSS data are in the public domain, and DESI's Data Release 1 has the license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected its galaxies by brightness, kind and redshift, counted them on grids, and searched the result for voids. If you publish results from these voids, please cite the paper, and the surveys and simulations behind the samples that you use ([which ones, and what they ask you to say](acknowledgments.md)).
