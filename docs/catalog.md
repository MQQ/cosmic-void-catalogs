# Cosmic voids from SDSS, BOSS and DESI, version 1.2

> Frozen on 31 December 2026. The code that made it carries the tag `catalog-v1.2` in the folder `finder` of our repository.
>
> **New since version 1.1** (29 December 2026): three mistakes are repaired. They changed the voids of `SDSS` a little, those of BOSS's north in the flat set, and the names of six columns. All other lists are the same. See [What changed](#what-changed-since-version-11).

One set of void catalogs from the three large public galaxy surveys, and catalogs from their mocks made with the same code. One code, one cosmology, and the same measurements for every void.

> **Checked on 31 December 2026,** by reading every program anew and by rewriting the finder from its description. The finder holds, and is unchanged. [Known faults](#known-faults) lists what is left.

- **26,355 large voids, 109,163 small ones, and 22,177 found by VIDE 2.0,** clear of the survey edges, at z = 0.02 to 1.1. Where samples share space the same place counts twice in these numbers. Counted once, there are 23,599, 97,864 and 20,425.
- **Every void has a chance of being truly empty of matter,** learned from simulations. It adds up to about 17,200 of the large voids, 51,600 of the small ones and 6,900 of VIDE’s.
- **The mocks went through the same code:** 25 AbacusSummit mocks and 1,000 EZmocks for DESI, 2,048 Patchy mocks for BOSS, almost 600 mocks of our own, and surveys without any structure. See [The mocks](#the-mocks).

Which list to use:

| Your question | List |
|---|---|
| Where are the voids? What do they do to other maps? | `large` |
| What does the average void look like, to a high precision? | `small`, and `large` with it |
| Would another method have found the same? | `vide` |
| Which voids are the safest? | `confirmed`, or a high `p_empty` |

## The packages

The lists come in 24 packages, 34 GB in all and 50 GB when unpacked. **Most people need only the first one.**

| Package | Size | What it holds |
|---|---|---|
| `real` | 0.1 GB | The voids of the real surveys, main set |
| `maps` | 19 MB | What each survey has seen |
| `flat-real` | 33 MB | The voids of the real surveys, flat set |
| `mocks-r00`, `flat-r00` | 2.3 GB, 1.9 GB | Our own mocks, the best guide to what voids look like |
| `mocks-abacus`, `flat-abacus` | 0.7 GB, 0.6 GB | DESI’s AbacusSummit mocks |
| `mocks-ez-1-200`, `mocks-ez-201-400`, `flat-ez-1-500`, `flat-ez-501-1000` | 3.7 GB, 3.3 GB, 2.8 GB, 2.8 GB | DESI’s fast mocks |
| `mocks-patchy`, `flat-patchy-1-1024`, `flat-patchy-1025-2048` | 3.0 GB, 2.2 GB, 2.2 GB | BOSS’s fast mocks |
| `mocks-noise` | 0.4 GB | Surveys without any structure |
| `mocks-recipes`, `flat-recipes` | 1.5 GB, 3.1 GB | `r01` to `r14` |
| `mocks-whole`, `flat-whole` | 0.3 GB, 0.7 GB | DESI’s mocks without lost fibres |
| `mocks-changed`, `flat-changed` | 0.3 GB, 0.4 GB | Stacks of the changed surveys |
| `flat-draws`, `flat-universes`, `flat-ns` | 0.8 GB, 0.8 GB, 76 MB | `d01` to `d23`; the other universes `w` and `u`; the N-series mocks |

Unpack all of them in the same folder. `PACKAGES.sha256` has their checksums, `SHA256SUMS` those of the 15,862 files inside.

## The files

| File | What it holds |
|---|---|
| `real/large.fits`, `small.fits`, `vide.fits` | The voids of all samples, one row each |
| `real/confirmed.fits` | Voids that two surveys see independently |
| `real/profiles_large.fits`, `_small`, `_vide` | Galaxies, and galaxies expected, in shells of 2 Mpc/h out to 100 around every void. Row i belongs to row i of the list |
| `real/stacks.npz` | Galaxies around all voids together, by size of the void, distance and angle to the line of sight. Voids without a size `r_half` are left out: 737 of VIDE’s that are clear of the edges, hardly any of ours |
| `maps/<sample>_<cap>.fits` | What each survey has seen: its outline, and the density of galaxies expected at each place and distance |
| `mocks/<set>/<number>_large.fits` and so on | The same lists from the mocks. Those with a simulation behind them also say what matter really lies around each void |
| `mocks/<set>/<number>_stacks.npz` | The same stacks from the mocks |
| `mocks/changed/...` | Stacks from mocks with one thing changed: the galaxies’ motions, their clustering, or the shape of the map |
| `flat/real/...`, `flat/mocks/...` | **The second set:** the same finder on flattened maps, without VIDE’s voids. See [Two sets](#two-sets-of-lists) |
| `SHA256SUMS` | The checksums of all files |

A mock without any void of a sample simply has no rows for it. That happens only for the large voids of SDSS’s small southern patch.

## Two sets of lists

**The main set comes from the maps as they are,** with the weights that the surveys' teams give. Use it unless you have a reason not to.

**The second set, `flat/`, comes from flattened maps.** In every patch of 0.9 degrees the weights of the galaxies are scaled until the patch holds the number of galaxies that the survey should have there, over the whole range of redshift of the sample. No pattern on the sky survives that, neither a flaw of the images nor a real structure, as long as it is the same at all distances. We use this set for the cosmology in the paper, because BOSS's map has a false pattern along the lines in which the camera of SDSS scanned the sky. It has its own mocks, treated in the same way. Never compare a real list of one set with mocks of the other.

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
| `n20`, `w20`, `e20` | Galaxies within 20 Mpc/h, their summed weights, and the number expected. Also for 10, 16, 30 and 44. The galaxies are counted in shells of 2 Mpc/h, hence 16 and 44. Until version 1.1 these columns had 15 and 45 in their names |
| `cover`, `cover20`, `cover30` | Share of a sphere inside the survey: with a radius of two spacings, of 20 and of 30 Mpc/h. Measured with random points, so good to about 0.01 |
| `clear` | **Clear of the edges:** `cover` is at least 0.9. For VIDE’s voids: and `vide_edge` is 0 |
| `p_empty` | **The chance that the void is truly empty** |
| `primary` | No better sample of similar density covers this place |
| `twin` | Large voids of the real surveys only: does another survey see it too? 1 yes, 0 no, −1 not tested |
| `in_large`, `in_small`, `in_vide` | Row of the nearest void of the same sample in the other lists, if it lies within one galaxy spacing. −1 if there is none. Rows count from 0 |
| `long_x` to `long_z`, `short_x` to `short_z` | Direction of the long and of the short axis, as unit vectors without a sign |
| `curve1` to `curve3`, `mu1` to `mu3` | How fast the logarithm of the density rises along the long, the middle and the short axis, per sigma², and how close each axis lies to the line of sight (1 along it, 0 across). In places almost without galaxies the first three get very large: `curve3` is above 10 for 10,138 small voids. Use them as an order, not as a size |
| `r_vide`, `vide_edge`, `vide_galaxies`, `vide_contrast`, `vide_central`, `vide_ellipticity` | VIDE’s own radius, edge flag (0 is clean), number of galaxies, contrast between rim and lowest point, density in the middle, and elongation |
| `delta10`, `delta20`, `delta30` | Mocks with a simulation behind them: the true contrast of the matter within that distance |
| `rank10`, `rank20`, `rank30`, `empty` | The same mocks: the share of all places with less matter within that distance, and whether the void is truly empty |

**Which lists have which columns.** The real lists, and the mocks of `abacus`, `r00`, `ez`, `patchy` and `noise` in the main set, have all of them, except `primary`, `twin`, `long_x` to `short_z`, which only the real lists have. In the flat set that is true for `abacus` and `r00`. All other sets hold a short list: `sample`, `cap`, `id`, `ra`, `dec`, `z`, `depth`, `r_half`, `cover`, `clear` and `p_empty`. The recipes `r01` to `r14` add `empty`, and the N-series mocks (`ns`) have no `p_empty`.

`confirmed.fits` compares four pairs: `close` (DESI’s galaxies between −19 and −20 with SDSS), `near` (DESI bright with BOSS), `middle` (DESI red with BOSS) and `far` (DESI red with DESI emission-line). `apart` is the distance between the two centres. Numbers ending in 1 and 2 are counted with the galaxies of the first and of the second sample, which have no galaxy in common.

## How to use them

1. **Take the voids with `clear`.** Near an edge the finder can’t tell a void from the end of the survey.
2. **Weight by `p_empty`, don’t cut.** Where galaxies are sparse, many voids are noise, and the chance knows it.
3. **Use the voids of the mocks as your random points and your error bars.** They went through the same finder with the same edges. Random points spread over the survey don’t keep the distances from each other that voids have.
4. **Compare surveys at one galaxy density.** A sparser survey finds fewer and larger voids.
5. **The voids were found in redshift space.** There the galaxies’ motions change which places look empty, so a stack of these voids is squashed even in a perfect map. Send mocks through the same finder instead of using a formula for real-space voids.
6. **The small voids overlap the large ones.** Most large voids have a small one inside.

## The mocks

| Set | Main set | Flat set | What it is |
|---|---|---|---|
| `r00` | 60 | 60 | **The best guide to what voids look like.** Our own mocks with known matter: galaxies in the halos of AbacusSummit simulations, each seen by four observers, with the sky, the density and the completeness of the real surveys. All eight samples. Their galaxies cluster like the real ones: 0.99 to 1.01 times their power in seven samples, 0.88 ± 0.10 for `SDSS`. One thing they lack: they lose no galaxies to fibres that can’t be close to each other, as the real surveys do |
| `r01` to `r14` | 12 each | 24 each | The same surveys with the galaxies placed in the halos by another recipe. Density and clustering are the same. `finder/recipes.json` has the recipes |
| `abacus` | 25 | 25 | DESI’s own mocks from the AbacusSummit simulations, with its fibre assignment replayed. `BGS20` and the stand-in for SDSS are cut from its simulated bright galaxies |
| `whole` | 40 | 100 | DESI’s mocks as if its fibres could reach every galaxy: thinned at random, in up to four ways per mock. Against `abacus` they show what lost fibres do |
| `ez` | 400 | 1,000 | DESI’s fast mocks. For error bars only |
| `patchy` | 500 | 2,048 | BOSS’s fast mocks. For error bars, and for the numbers and sizes of BOSS’s voids |
| `noise` | 10 | | The surveys’ own sky and density, but no structure at all |
| `d01` to `d23` | | 4 each | The mean of these and `r00` 0 to 3 is a quiet version of one universe: the same waves and halos, with the galaxies drawn again |
| `w001`, `w002` and so on | | 4 each | Surveys of ten other universes, with the random waves of `r00` 0 to 3. The number is that of the [AbacusSummit cosmology](https://abacussummit.readthedocs.io/en/latest/cosmologies.html) |
| `u01` to `u12` | | 4 each | The twelve universes of the test set, which were drawn at random and opened only after the method was frozen. [The rules of the test set](test-set.md) say what came out |
| `ns` | | 84 | The N-series mocks of the BOSS team, made with another simulation code. One sample, `BOSSN`: the northern sky at z = 0.43 to 0.70. The matter density of their universe is 0.286. They come from only seven simulated cubes, each cut in twelve ways ([arXiv:2007.08994](https://arxiv.org/abs/2007.08994)), so they are not 84 independent surveys |

- **The number of a survey in `r00`** is ten times the simulation plus the observer: 0 to 3, 10 to 13, and so on. The method learned from 0 to 93, ten simulations. The numbers 100 to 143 are five more simulations, which belong to the test set. Observers in the same simulation see partly the same voids, so count simulations for error bars, not surveys.
- **The matter** was measured around the voids of `abacus` 0 to 9, of all `r00`, and of the recipes.
- **VIDE** ran in the main set only: on `abacus`, `r00`, `noise`, and the first 100 of `ez` and `patchy`.
- **The samples of a set** are those that its simulations can give: `r00`, the recipes and `noise` have all eight. `abacus` has DESI’s and the stand-in for `SDSS`, `whole` has DESI’s five, `ez` the same without `BGS20`, and `patchy` has BOSS’s two. The other universes and the repeated draws have all but `SDSS`.

**Changed universes.** The mocks of `abacus` (main set, 25) and 24 surveys of `r00` (flat set) were searched again after one thing had been changed. Only their stacks are kept, in `mocks/changed`. The differences between these stacks show what growth and geometry do to voids that are found in redshift space.

| Name | What was changed |
|---|---|
| `-slow`, `-fast` | The galaxies’ own motions, times 0.8 and 1.2 |
| `+flat`, `+tall` | The map, by −5% and +5% along the line of sight against across. (This `flat` has nothing to do with the flat set) |
| `+near`, `+wide` | The map, by −3% and +3% in all directions |
| `-weak` | One galaxy in ten gets another one’s redshift, so the clustering is 10% weaker |
| `-hot` | 200 km/s of extra random motion |
| `-early` | Only `r00`, BOSS, 40 surveys: with the part of the northern sky that was observed first, which has its own density with redshift |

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
- **The chances of BOSS’s voids are 1 to 2 points too high,** because the mocks they were learned in lose no galaxies to fibres. BOSS lost 4%, and 1.3% to failed redshifts. I measured this on 30 December ([how](final-method.md#boss-and-its-lost-galaxies)), and left the catalog as it is. The same must be expected for `BGS20`, whose chances were learned in the same mocks: in `BGS`, whose galaxies are the brighter ones of the same survey, lost fibres alone make such a chance 1 to 2 points too high. Beyond z = 0.67 BOSS’s galaxies also have 18% more variance than those of `r00`.
- **`LRG+ELG`:** beyond z = 0.9 the mocks’ galaxies cluster too strongly. These voids also have more matter in front of them than other places, probably because distant galaxies got fewer fibres where the sky is crowded. In the mocks this takes away almost a quarter of their lensing.
- **The real voids hold a few more galaxies near their centres** than those of the official mocks: the large ones 12% to 13% at z = 0.1 to 0.5, and 2% to 6% beyond. Against `r00`, and without the effect of the lost fibres, it is 6% for `BOSS1` and `LRG1`, 10% for `LRG2`, 3% fewer in `LRG+ELG`, and no difference in the other four. None of the fifteen recipes repairs all samples. The reason is not known.
- **The fast mocks (`ez`, `patchy`) have other profiles than the real voids.** Don’t learn shapes from them.
- **`r00` rests on one recipe** for placing galaxies in halos, tuned until they were as numerous and clustered as strongly as the real ones. `r01` to `r14` show what other recipes change.
- **Our own mocks use the halos of AbacusSummit as its halo finder left them,** and not the cleaned version that its team recommends. I noticed it on 31 December and made the mocks again from the cleaned halos: the chances stay right within one point, and what we expect of growth and geometry changes by a tenth of the errors ([the numbers](final-method.md#the-halos-of-our-own-mocks)).
- **The SDSS stand-in** covers 62% of SDSS’s sky and has far more edges than SDSS itself: the volume in which its voids are clear of them is only 29% of SDSS’s. So take `r00` for SDSS, not `abacus`.
- **Some of our own mocks see a place twice.** A survey that is larger than the cube of its simulation sees some of it from two sides: 10% of the volume of `BOSS1`, 29% of `BOSS2`, 20% of `LRG1`, 34% of `LRG2` and 59% of `LRG+ELG`. So these mocks have fewer independent waves than their volume says.
- **The simulations that teach the chance share one cosmology.** In another universe it could be off.
- **There are no supervoids in the lists.** One smoothing length per sample means that a very large empty region shows up as several voids.

## Known faults

Found on 31 December 2026, when every program was read again and tested against programs written anew. Three larger ones are repaired in this version ([What changed](#what-changed-since-version-11)). These are left:

- **Our own mocks of BOSS don’t have the region that was observed first,** a tenth of the northern sky, with fewer galaxies below z = 0.43. So the chances there come from mocks with too many of them. It concerns 239 large voids and 1,006 small ones clear of the edges. In mocks with the region, the chance of the large ones is still right, and that of the small ones 4 points too low.
- **Some small things:** 751 of the 1.9 million galaxies of `LRG+ELG` are in it twice, once as red and once as emission-line galaxies. The magnitudes of `SDSS` have no correction for evolution, those of `BGS20` do; with one, `SDSS` would have 5.5% more galaxies. `BGS20` has no weights against uneven imaging, because DESI’s team gives none.

## What changed since version 1.1

Version 1.1 is of 29 December 2026. Two days later every program was read again, and three mistakes came out that touch the lists. They are repaired, and nothing else is changed. The finder is the same.

- **`SDSS`: weights.** The catalog of the galaxies gives a galaxy without a fibre the redshift of its neighbour (8,200 galaxies, 6.2%). Our weight, one over the completeness of the sector, made up for these a second time. Now it doesn’t. The voids were searched again in both sets. In the main set there are as many as before, and 98% to 99% of those clear of the edges lie at the same place within 1 Mpc/h. **Their chances rose:** 69% of the large ones are truly empty instead of 65%, and 44% of the small ones instead of 41%. With the old weights the sample had looked denser than the mocks that teach the chance.
- **`BOSS1` and `BOSS2`, flat set, north.** A tenth of the northern sky was observed first and has fewer galaxies below z = 0.43. The step that flattens the maps didn’t know it, and put 18% too many galaxies there into `BOSS1` and 14% too few into `BOSS2`. The real survey and all 2,048 fast mocks were searched again. 91% of the real large voids of the north and 98% to 99% of the small ones are the same. The main set was right and has not changed.
- **The columns with 15 and 45 in their names** hold spheres of 16 and 44 Mpc/h, and are called so now: `n16`, `w16`, `e16`, `n44`, `w44`, `e44`.

New are the stacks of our mocks of BOSS with the region that was observed first (`r00-early`, in `flat/mocks/changed`). All other lists have the same rows and the same numbers as in version 1.1. If you used `BOSS`, `DESI` or the mocks of the main set, nothing changes for you but the names of these columns.

## What changed since version 1.0

- **The voids are the same.** The lists of the main set have the same rows and the same columns.
- **`p_empty` is new.** For `SDSS`, `BGS20` and BOSS it is learned from `r00`: 40 surveys in ten simulations instead of 24 in six, all tuned to the clustering of the real galaxies. `SDSS` had learned from mocks that cluster too little. On average the chance of the large voids fell by 9 points in `SDSS` and rose by 1 in `BOSS2`. In `BGS20` and `BOSS1` it changed by less than half a point. The other samples kept theirs.
- **The flat set is new,** and so are the surveys with other recipes, the other universes, the test set and most of the fast mocks.
- **`r00` takes the place of `halos`,** and `thin` is gone.

## Sources

- **SDSS:** the NYU value-added catalog of DR7, sample `bright0` with its own random points ([Blanton et al.](https://arxiv.org/abs/astro-ph/0410166)).
- **BOSS:** the large-scale structure catalogs of DR12 ([Reid et al.](https://arxiv.org/abs/1509.06529)), and the MultiDark-Patchy mocks ([Kitaura et al.](https://arxiv.org/abs/1509.06400)).
- **DESI:** the clustering catalogs of DR1 ([DESI Collaboration](https://arxiv.org/abs/2411.12020)), its AbacusSummit mocks and EZmocks, and magnitudes from the FastSpecFit catalog, version 2.1.
- **AbacusSummit:** the particles of the ten base boxes ([Maksimova et al.](https://arxiv.org/abs/2110.11398)).
- **VIDE:** [Sutter et al.](https://arxiv.org/abs/1406.1191), version 2.0.
