# The final method

Written on 29 December 2026, before the real surveys were read with it. It says how the numbers of the paper on growth, geometry, lensing and gravity will be made, and what changes compared with the results of 28 December, which an appendix of the paper describes. After the freeze (git tag `method-final`) nothing here changes any more, but for the repair of four mistakes on 31 December ([The correction](#the-correction-of-31-december-2026)). One comparison was added after it ([BOSS and DESI on the same sky](#boss-and-desi-on-the-same-sky)). The test of the method is in [test-set.md](test-set.md).

**What we knew when we wrote this:** the results of 28 December, the two failed checks of the geometry, and the first two answers about false patterns on the sky (`finder/patterns.py`). So this is not a blind analysis.
What we can promise: the changes were decided for reasons that don't depend on what they do to the results, no result from the real surveys was read with them before, and both sets of results will be in the paper.

## What changes

| | 28 December | Now | Why |
|---|---|---|---|
| The map, for growth and geometry | As the surveys give it | Flat: every patch of the sky of 0.9 degrees gets the number of galaxies that it should have. The same is done to all simulated surveys | BOSS has a false pattern on the sky (3.1 sigma), and the rule fixed beforehand asks for flat maps then |
| The map, for lensing and cooling | As the surveys give it | The same | A false pattern of the galaxies has nothing to do with the CMB, and flat maps would lose most of the cooling ([below](#what-the-tests-before-the-freeze-changed)) |
| The level of the CMB maps | The mean at the voids of the fast mocks | The mean at the voids of our own 40 mocks | The voids of the fast mocks are spread over the sky in another way than the real ones ([below](#what-the-tests-before-the-freeze-changed)) |
| What the voids are compared with | DESI's AbacusSummit mocks, for BOSS and `BGS20` 24 mocks of our own | 40 mocks of our own for all eight samples, in ten simulations, set `r00` | One way for all. The galaxies cluster like the real ones in each sample |
| Lost fibres | In DESI's mocks, not in ours | Measured with DESI's mocks, with and without lost fibres, and added: to the galaxies around the voids, and to the lensing. For BOSS nothing was corrected: its fast mocks lose galaxies, too, but we use them only for the scatter | Our own mocks don't lose any. What this means for BOSS was measured on 30 December, after the final reading ([below](#boss-and-its-lost-galaxies)) |
| How galaxies sit in halos | Not in the errors, about 0.1 on the growth | 14 other recipes, in pairs. Half the difference of each pair is a part of the error, the same recipe being wrong in all samples at once. The weights know it, too | It was the largest error left out |
| Other universes | Not in the errors | The typical miss in ten known universes is a part of the error | The simulations assume one universe |
| The scatter | 400 and 500 fast mocks | 1,000 and 2,048 | Steadier weights |
| The lensing maps | Taken as they are | How much of the lensing they show is measured with simulations made by the teams behind the maps: 1% too much for ACT, 1% to 2% too little for Planck | It is known |

## What stays

- The galaxies, the samples, the assumed universe, the finder, both kinds of voids, and the rule for the edges are those of version 1.0 of the catalogs.
- Growth and stretch are read as before (`finder/growth.py`): the galaxies around large and small voids out to 96 Mpc/h, their squash, and the shapes of the voids, 34 numbers for each sample. Five numbers are fitted: the motions, the stretch,
  the clustering, the scale, and the random speeds, which are kept near those of the simulations (a limit of 0.5).
- All eight samples stay in the average, also `BGS20`, which gave too much growth on 28 December. A sample is not left out because of its result.
- Lensing and cooling are read as before (`finder/cross.py`, `finder/supervoids.py`), but for the level of the maps. Gravity is, too (`finder/cosmology.py`): the motions come from the flat maps, the lensing and the galaxies around the voids from the usual ones.

## The errors

The error of each number is made of these parts. The first four differ from sample to sample, the last two hit all samples at once.

1. **Chance:** the scatter of the fast mocks. Samples that see the same space share a part of it
2. **The random speeds,** as far as the limit leaves them open
3. **The noise of the simulated surveys** that say what to expect, and of the correction for the fibres
4. **The clustering** of the real galaxies, for the growth
5. **The recipes** for the galaxies
6. **Other universes**

The paper gives the total and the part that is chance.

The error of the lensing has three parts: chance (the power of the real maps at the places of the voids), the noise of what we expect, with that of the correction for the fibres (the scatter between the ten simulations), and the recipes. Those of
gravity follow from both. For the cooling only chance counts, because it is so large.

## Checks of the lensing and the cooling

Added on 29 December 2026, before any of them was run. They come with the final reading of the real surveys. Each asks whether something else than matter makes the signal.

| Map, read at the same voids | What it would show |
|---|---|
| ACT's map of the curl | Faults of the lensing maps: matter makes no curl |
| ACT at 150 GHz less ACT at 90 GHz | Light from dust and hot gas in front of the CMB |
| ACT with the dust of distant galaxies taken out, less the usual map | The same, for dust |
| ACT from the polarization alone, and from the temperature alone, each less the usual map | The same: the polarization has hardly any light in front of it |
| Planck from the polarization alone, and from the temperature alone, each less the usual map | The same for Planck |

All seven should show nothing. **The rule:** for all samples together none lies more than 3 sigma from zero, and at most one more than 2 sigma. In units of the lensing that we expect, their errors also say how large such a fault could be.

Two more numbers are given without a rule: the lensing without the largest scales (from l = 50 instead of 40), and the cooling measured on another of Planck's maps (SMICA without the hot gas of clusters).
The commands are at the top of `finder/cross.py`. If the rule fails, the paper says so, and the result stays as it is.

## What the tests before the freeze changed

Written on 29 December 2026, 10:40 UTC. Both changes were decided with simulations, and with the places of the real voids on the sky. No lensing or cooling of a real void was read for them.

**The level of the CMB maps.** The CMB varies so much on large scales that its mean at the voids is not zero. So we subtract the mean at the voids of simulated surveys, which have nothing to do with the real sky. Until now these were the fast
mocks. The test with our own mocks (`cross.py closed isw`) showed that this goes wrong. With the real map added as noise, the cooling around their voids came back as −0.97 ± 0.42, and it should be 1.

The reason: the voids of the fast mocks are spread over the sky in another way. Between declination −10 and 5 degrees in the north, for example, the real `LRG+ELG` sample has 4.3% ± 0.5% more of its voids than the EZmocks, and our own mocks
have 4.2% more. So the mean of the map at the fast mocks' voids is another one, by 1.6 times the cooling that we look for. The real voids spread like ours: in 120 patches of the sky chi2 is 103 against our surveys and 137 against the fast mocks.
With the level from our own mocks (each simulation tested against the nine others) the test gives 0.62 ± 0.48 for the cooling and 1.02 ± 0.06 for the lensing. The lensing had passed before as well, with 1.04 ± 0.05.
In the usual maps, which we use for both, the test gives 0.81 ± 0.27 for the cooling and 1.000 ± 0.022 for the lensing.

**The maps for lensing and cooling.** Flat maps have lost everything larger than a degree, and most of the cooling comes from there. With them the cooling of all samples would have an error of 1.70, with the usual maps it is 0.66 (chance alone,
from the fast mocks). For the lensing it is 0.111 and 0.069. We make flat maps because BOSS's galaxies have a false pattern on the sky. But a map of the CMB can't know about it. So lensing, cooling and supervoids are read with the voids of the
usual maps, as on 28 December. The paper will also say what flat maps give for the lensing and the cooling.

**The error for other universes.** It is the typical miss in ten known universes, less the noise between each survey and its twin, which sees the same waves in the assumed universe. The first look at these misses (11:00 UTC) showed a shift that
nearly all universes share, +0.024 for the stretch of `BOSS2`. It is the noise of the twins, since all universes are compared with the same four. So a twin is now the mean of 24 draws of the galaxies in the same halos, for the known and for the hidden
universes ([test-set.md](test-set.md)), and the noise that is left comes from the scatter between the draws. With all 24 draws (13:00 UTC) the shift is gone: the averages over the samples miss by +0.003 ± 0.006 for the growth and by +0.0009 ± 0.0016
for the stretch in the ten known universes. With one draw it was +0.011 ± 0.006 and +0.0063 ± 0.0015. The error for other universes is 0.015 on the average growth and 0.002 on the average stretch. If the ten were the hidden ones, rules 1 to 3 of the test
set would be passed.

**The chance of being truly empty: nothing changed, but one part of the test may fail.** For `BGS`, `LRG1`, `LRG2` and `LRG+ELG` the chance is learned in DESI's own mocks, whose galaxies lose fibres as the real ones do. The test set uses
our own mocks, which lose none and place their galaxies in another way. So it asks more than the real surveys do. In our own mocks of the ten learning simulations (12:40 UTC, usual maps) the chance is too low by 1 to 4 points on average (allowed: 5),
and the tenth that is off by most by 7 points for the large voids of `BGS`, 10 for its small ones, and 3 to 6 for the other three samples (allowed: 10). In a rehearsal with two simulations `BGS` failed. About half of its misses go away
when the chance is learned in the same mocks without lost fibres. DESI's mocks stay the teachers, because the real galaxies do lose fibres, and the rule stays as it is.

**What we knew:** the results of 28 December, which used the usual maps and the old level. In the flat maps the new level raises the cooling by 1.6. In the usual maps we have not worked out what it does, but it will probably go the same way.

## Before the freeze

- [x] The recipes `r00` to `r14` meet the clustering of the real galaxies in all samples. In the boxes all 15 lie within 0.2% of what they were tuned to. In the 40 surveys of `r00`, the real galaxies have 0.88 ± 0.10 times the power of ours in `SDSS`, 0.989 ± 0.030 in `BGS20`, 0.998 ± 0.016 in `BGS`, 1.007 ± 0.010 in `BOSS1`, 0.995 ± 0.010 in `BOSS2`, 0.988 ± 0.010 in `LRG1`, 0.990 ± 0.008 in `LRG2`, and 1.006 ± 0.006 in `LRG+ELG` (its red ones alone 1.019 ± 0.008, its emission-line ones 0.984 ± 0.008) (`recipes.py compare`, 29 December 2026)
- [x] The tests with changed simulations come out right (`growth.py test`, 15:12 UTC, with all fast mocks). Motions 20% slower come back as 0.76 to 0.81 of the simulated ones, 20% faster as 1.16 to 1.21. Maps stretched by −5% and +5% come back as −5.2% to −6.1% and +3.9% to +4.8%. Maps for a matter density of 0.27 and 0.37 are right within 1.1%. The largest miss is 0.45 of its sample's error from chance (the stretch of `LRG+ELG` in the map for 0.27; allowed: 0.5)
- [x] DESI's own mocks, without the effect of the lost fibres, are read correctly with our surveys. They miss growth and stretch by −0.029 and −0.010 in `BGS20` (allowed: 0.078 and 0.012), −0.070 and +0.001 in `BGS` (0.123 and 0.034), +0.013 and −0.007 in `LRG1` (0.087 and 0.026), −0.035 and −0.007 in `LRG2` (0.064 and 0.020), −0.023 and +0.006 in `LRG+ELG` (0.067 and 0.019) (15:12 UTC)
- [x] The misses in the known universes are measured, and the error for them is written down here. Beyond the noise of the test the ten universes miss the growth by 0.017 in `BGS20`, 0 in `BGS`, 0.049 in `BOSS1`, 0.021 in `BOSS2`, 0.037 in `LRG1`, 0 in `LRG2` and 0.019 in `LRG+ELG` (rms), and the average by 0.015. The stretch: 0, 0.010, 0.006, 0.010, 0, 0.003 and 0.004, and the average by 0.002. These are the errors for other universes. The mean misses are zero within their errors, +0.002 ± 0.006 and +0.0006 ± 0.0017 (15:15 UTC)
- [x] The whole lensing measurement returns 1 on simulated surveys (`cross.py closed`), and on DESI's own mocks with their lost fibres (`cross.py desi`). Our own mocks with the noise of the real maps give 1.000 ± 0.022 for all samples together. The sample that is off by most is `BGS20`, with 0.36 ± 0.27, 2.4 times its error. DESI's own mocks give 1.56 ± 0.25 in `BGS20`, 1.16 ± 0.08 in `BGS`, 1.01 ± 0.03 in `LRG1`, 1.05 ± 0.02 in `LRG2` and 0.97 ± 0.02 in `LRG+ELG`, together 1.02 ± 0.01. Without the correction for the fibres `LRG+ELG` would give 0.74. The cooling gives 0.81 ± 0.27 (`cross.py closed isw`). All in the usual maps, 29 December 2026, 11:50 UTC
- [x] The hidden universes are drawn, made and searched, but not read. So are the 20 new surveys of rules 4 and 5 and the 84 N-series surveys. No list is missing

**What "right" means here,** written down on 29 December at 08:15 UTC. Until then only a first test had been run, with 8 of the 40 surveys. All this uses simulations of the learning pile only.

- **Changed simulations:** for each sample the growth and the stretch come back with a miss of less than half of that sample's error from chance, or of less than twice the noise of the test.
- **DESI's own mocks:** the misses are less than twice the errors that the paper would give for the recipes, the noise of what we expect, and the correction for the fibres. `SDSS` doesn't count here, because DESI has no mocks for it, only a stand-in that clusters too little.
- **Known universes:** no limit. They set the error.
- **The lensing:** all samples together give 1 within twice the error of the test, and no single sample is off by more than three times its own.

If one of them fails, we look for the reason before the freeze, and write here what was found and what was changed.

## Then, in this order

1. The freeze: commit, tag `method-final`. **Done** on 29 December 2026, 15:20 UTC. The checksums of all programs are in [cloud/final/frozen.sha](../cloud/final/frozen.sha), and the scripts of the next steps refuse to run with any other
2. The test set is read once, the readings are committed, and the truth is opened. **Done,** 15:34 UTC: five of six rules passed. The third failed, because the averages scatter 1.45 (growth) and 1.36 (stretch) times as much as our errors say ([test-set.md](test-set.md))
3. The real surveys are read with the final method, once. If the test has shown that the errors are too small, they are raised first. **It has.** So every sample gets one more error, the same in all samples: 0.030 for the growth, 0.0074 for the stretch. For this, `cosmology.py` and `others.py` were changed after the freeze (tag `method-final-raised`, [frozen-2.sha](../cloud/final/frozen-2.sha)). Without the new error both give the same numbers as the frozen ones. The programs that only print the paper's numbers and draw its figures are no longer on the list
   **Done,** 15:55 UTC. All samples together: growth 1.02 ± 0.06 times the standard model's, stretch +0.7% ± 1.5%, lensing 0.84 ± 0.08, cooling 0.5 ± 0.9, gravity 0.84 (0.75 to 0.94), supervoids 1.3 ± 0.8. The rule for the seven lensing maps that should show nothing is met
4. The two checks of the geometry (other maps, and across the sky) are repeated with the final method, by their old rules. **Done,** 16:00 UTC. The first passed: in maps for a matter density of 0.27 and 0.37 the average stretch moves by −0.2% ± 0.4% and +0.3% ± 0.3% (allowed: 0.65%). The second failed again: voids look 1.7% ± 0.7% longer from east to west than from north to south, 2.4 sigma. Between the two diagonals it is 0.2% ± 0.7%

## The correction of 31 December 2026

Written before the real surveys were read again. After the final reading every program was read once more, and four mistakes came out. Two of them are described in the sections that follow. I decided to repair them and to read the real surveys once more with the same method.
The method itself stays frozen: the finder, the samples, the voids that count, the 34 numbers, the weights and how they are made, the parts of the errors, the lensing maps, the checks and their rules. The test set stays closed. What it added to the errors (0.030 for the growth, 0.0074 for the stretch) stays as it was found.

| What was wrong | What is changed | What it touches |
|---|---|---|
| `surveys.flatten` forgot that a tenth of BOSS's northern sky has its own density with redshift | It uses that density. BOSS's northern flat maps are made and searched again, those of the real survey and of all 2,048 fast mocks | Growth and stretch of BOSS |
| Our own mocks of BOSS lack this region | Made a second time with it (set `r00-early`, 40 mocks). The difference is added to what we expect, in the same way as the one for DESI's lost fibres | Growth and stretch of BOSS |
| The matter of the simulated lensing maps lies on a grid of 5 Mpc/h, which weakens what we expect | The expected lensing and cooling are divided by the loss, worked out for the waves that each sample shows (`cross.grid`) | Lensing, cooling, gravity |
| SDSS's weights made up twice for galaxies lost to fibres | They do it once | The voids of SDSS, 1% of the weight in the growth |
| The columns named 15 and 45 hold spheres of 16 and 44 Mpc/h | They have their right names | Names only |

**What we knew when we decided this:** the results of the first final reading, and from simulations in which direction each repair moves them. BOSS's growth goes up by 1% to 2% and its stretch by 0.4 to 1.2 points, the lensing goes down by 1.5%. No number of the repairs comes from what they do to the real results, and none can be tuned: each has one right answer.
So this is a correction, not a new analysis. The paper gives both sets of values.

**What is not repaired, only described:** BOSS's lost galaxies (the frozen method says that nothing is corrected for them), SDSS's error bars, the halos of our own mocks. The [sections](#boss-and-its-lost-galaxies) on them say what they would change.

**The region in our mocks is not quite the real one.** A mock can only lose galaxies there, and its number at redshifts above 0.43 cannot rise as in the real survey (by 7% to 15%). So the region gets the right form of the curve, but 14% fewer galaxies in all. The flat maps give every patch its right number anyway, so only the noise there is a little larger.

**The order:** the programs are changed and tested on simulations. A rehearsal with one of our own mocks in the place of the real survey must give growth 1, stretch 0, and lensing 0 within the errors. Then they are frozen (tag `method-final-corrected`, [frozen-3.sha](../cloud/v1.2/frozen-3.sha)), and the real surveys are read once. The five samples and the supervoids that no repair touches must come out as before.

**Before the freeze** (31 December 2026, 10:17 UTC):

- The tests with changed simulations, with the ten known universes and with the simulated lensing give the same answers as in the first final run, within a fifth of their errors.
- The region that was observed first changes what we expect for the growth by +0.005 ± 0.004 and for the stretch by −0.5% ± 0.1% in BOSS1, and by −0.006 ± 0.004 and 0.0% ± 0.1% in BOSS2.
- The rehearsal passed. One of our own mocks in the place of the real survey gives a growth of 1.015 ± 0.055, a stretch of −0.3% ± 1.5%, a lensing of 0.08 ± 0.08, and a cooling of 0.4 ± 0.9 by all voids and by supervoids. The last three must be zero, because the mock has no part in the real CMB.

**The reading** (31 December 2026, 10:18 to 10:44 UTC). The real surveys were read once with the repaired programs:

| | 29 December | 31 December |
|---|---|---|
| Growth, all / DESI / BOSS | 1.018 / 0.996 / 1.079 (± 0.055 / 0.059 / 0.079) | 1.025 / 0.996 / 1.102 (± 0.055 / 0.059 / 0.078) |
| Stretch, all / DESI / BOSS | +0.65% / −0.73% / +3.37% (± 1.51% / 1.66% / 2.40%) | +0.80% / −0.73% / +4.12% (± 1.51% / 1.66% / 2.40%) |
| Lensing, all / DESI / BOSS | 0.839 / 0.920 / 0.732 (± 0.076 / 0.099 / 0.103) | 0.823 / 0.905 / 0.720 (± 0.075 / 0.098 / 0.101) |
| Gravity, all / DESI / BOSS | 0.84 / 0.94 / 0.70 | 0.81 / 0.93 / 0.67 |
| Cooling, all voids | 0.53 ± 0.85 | 0.51 ± 0.85 |
| Cooling, supervoids | 1.34 ± 0.78 | 1.34 ± 0.78 |

- **What no repair touches came out the same:** the growth and the stretch of all five samples of DESI, and the supervoids, to the last digit.
- **The rest moved as the simulations had said:** they had expected 1.10 and +4.3% for BOSS's growth and stretch, and 0.825 for the lensing of all voids.
- **The checks give the same verdicts.** The seven lensing maps that should show nothing show nothing (1.3 sigma at most). In maps for a matter density of 0.27 and 0.37 the average stretch moves by −0.2% ± 0.4% and +0.4% ± 0.3% (allowed: 0.65%). The check across the sky fails again: voids look 1.7% ± 0.7% longer from east to west than from north to south, 2.3 sigma. Between the two diagonals it is 0.2% ± 0.7%.

## BOSS and DESI on the same sky

Added on 31 December 2026, after the corrected final reading. BOSS's voids and galaxies lens the CMB too weakly. Is its catalog the reason? BOSS and DESI's red galaxies share a part of the sky between z = 0.4 and 0.75. There the matter is the same for both, and so is the noise of the CMB. So both must show the same lensing.
I allowed one more reading of the real surveys for this comparison alone. It changes no result.

**How** (`finder/same_sky.py`, [output](../finder/output/same_sky.txt)): both maps of galaxies get the same weights with distance, and the angular scales count as for the voids. What to expect comes from our own mocks, in which one observer sees both surveys in the same matter. DESI's lost fibres are in it.

**The rules,** written and committed before the reading:

- The method passes if the mocks return 1 for both surveys and no difference, within two errors. They returned 1.019 ± 0.013, 1.020 ± 0.012 and −0.001 ± 0.007.
- What counts is the difference at the galaxies between z = 0.4 and 0.75. BOSS's catalog is the reason if it is more than 2.5 errors below zero.
- It is not if the difference is within 1.5 errors of zero, and one of 0.2, about what BOSS's galaxies lack, would have been above 2.5 errors. Everything else stays open.
- The parts in redshift, the scales, the voids and the maps of the galaxies are looked at, but decide nothing.

| Lensing over the simulated one | BOSS | DESI | BOSS less DESI |
|---|---|---|---|
| Galaxies, z = 0.4 to 0.75 | 0.754 ± 0.083 | 0.809 ± 0.081 | −0.055 ± 0.047 |
| Galaxies, z = 0.4 to 0.6 | 0.708 ± 0.102 | 0.804 ± 0.105 | −0.096 ± 0.055 |
| Galaxies, z = 0.6 to 0.75 | 0.871 ± 0.139 | 0.831 ± 0.121 | +0.041 ± 0.087 |
| Voids, z = 0.4 to 0.75 | 0.593 ± 0.127 | 0.941 ± 0.152 | −0.348 ± 0.127 |

- **By the rules, BOSS's catalog is not the reason.** The difference is 1.2 errors, and one of 0.2 would have been 4.3. A small fault is still possible: at z = 0.4 to 0.6 BOSS is 1.7 errors lower, where [Maus and others](https://arxiv.org/abs/2505.20656) see a mild difference, too.
- **Both are low on large scales only:** 0.60 and 0.62 at multipoles of 40 to 70, 0.66 and 0.77 at 70 to 110, and 0.92 to 1.03 above.
- **Both maps show the same structures,** as strongly as in the mocks: 1.02 ± 0.07 and 1.01 ± 0.04 at the two largest scales, for BOSS's map times DESI's. DESI has a third of BOSS's galaxies there, too.
- **The voids differ by 2.7 errors.** One of our 40 mocks differs more. One number for the galaxies and the voids of both surveys, 0.80 ± 0.06, fits with a chance of 4%.

## BOSS and its lost galaxies

Added on 30 December 2026, after the final reading: our own mocks lose no galaxies to fibres. Two fibres of BOSS can't be closer than 62 arcseconds, so BOSS lost 4% of its galaxies in this way (2% below z = 0.45, 5% to 6% at 0.45 to 0.6) and 1.3% to failed redshifts. Its catalog gives their weight to a neighbour. For DESI we correct what the fibres do. For BOSS we did not.

`finder/lost.py` puts the same losses into our 40 mocks of BOSS, and measures everything again with the final method. With the losses less without ([output](../finder/output/lost.txt)):

| | Growth | Stretch | Chance of being truly empty |
|---|---|---|---|
| BOSS1 | −2.8% ± 0.6% (error of the sample: 11%) | −0.3% ± 0.2% (3.0%) | 1.0 point too high |
| BOSS2 | −1.1% ± 1.1% (10%) | +1.1% ± 0.3% (3.6%) | 1.7 points too high (small voids: 1.6) |

So the real growth from BOSS is probably 1% to 3% higher than what we give, and the stretch of BOSS2 1% lower. That is a third of the error at most, and a tenth of it in the averages of all samples. **We did not change the results,** because they had been read. The paper says so.

The same day we checked how the galaxies of our mocks are selected (`finder/selection.py`, [output](../finder/output/selection.txt)): their number is right within 1%, and in 23 of 24 thirds of the samples' redshift ranges they cluster like the real ones within 8% or within the error. The exception is BOSS beyond z = 0.67, where the real ones have 18% more variance. That is a tenth of BOSS2's galaxies, so I expect about 1% on its growth.

## BOSS and the part of the sky that was observed first

Added on 31 December 2026, after the final reading of 29 December, and repaired the same day ([The correction](#the-correction-of-31-december-2026)). This section describes the results of 29 December. A tenth of BOSS's northern sky was observed first, by other rules for the nearer galaxies, and has fewer of them below z = 0.43. `surveys.py` gives this region its own curve of the density with redshift. But the step that flattens the maps (`surveys.flatten`) leaves that curve out. So the flattened maps, from which growth and geometry come, have the wrong number of galaxies there:

| Galaxies over the expected number, in this region against the rest | BOSS1 | BOSS2 |
|---|---|---|
| Usual maps | 0.98 | 0.98 |
| Flattened maps | 1.18 | 0.86 |

All other samples have one curve for the whole sky. Our own mocks of BOSS don't have such a region at all, so neither they nor the test set could show the fault.

`finder/early.py` puts the region into our mocks of BOSS in ten simulations, and measures everything again with the final method ([output](../finder/output/early.txt)):

| | Growth | Stretch |
|---|---|---|
| BOSS1, maps flattened as published less those flattened correctly | −1.2% ± 0.1% | −0.6% ± 0.1% |
| BOSS1, as published less mocks without the region, our ruler | −0.9% ± 0.3% (error of the sample: 11%) | −1.2% ± 0.1% (3.0%) |
| BOSS2, maps flattened as published less those flattened correctly | −1.9% ± 0.2% | −0.5% ± 0.1% |
| BOSS2, as published less mocks without the region, our ruler | −2.2% ± 0.5% (10%) | −0.4% ± 0.2% (3.6%) |

The second line of each sample is what the results miss. In `BOSS1` half of the stretch is still missing when the flattening is right, because the ruler doesn't have the region.

So BOSS's growth was 1% to 2% too low on 29 December, and its stretch 0.4 to 1.2 points. We expected 1.10 instead of 1.08 and +4.3% instead of +3.4%, and the repaired programs give 1.10 and +4.1%. With the lost galaxies of the section above it would be about 1.12 and +3.9%. The averages of all samples changed by 0.007 in the growth and by 0.15 points in the stretch.

The repaired maps have 0.99 times the expected number of galaxies in this region, in both samples.

The chance of being truly empty comes from mocks without this region, too. In four mocks that have it, the chance of `BOSS1`'s large voids there is right (0.66, and 0.65 ± 0.02 are truly empty). That of the small ones is 4 points too low.

## The grid of the matter

Added on 31 December 2026, after the final reading of 29 December, and repaired the same day ([The correction](#the-correction-of-31-december-2026)). The matter of the simulations lies on a grid of 5 Mpc/h. That blurs the lensing maps that we make from it, so we expect too little: 1.0% in `LRG+ELG` to 3.1% in `BGS`, and more in the two dense samples, which hardly count (`finder/matter_grid.py`, [output](../finder/output/matter_grid.txt)). On 29 December this made the lensing too high: we estimated 0.825 instead of 0.839 for all voids, 0.905 instead of 0.920 for DESI and 0.719 instead of 0.732 for BOSS. The corrected reading gives 0.823, 0.905 and 0.720. The gravity is lower by the same part, and the cooling by 1%. That is a fifth of the error at most.

The edges of the real lensing maps, which the expected signal doesn't know, work the other way. In the maps of one simulation they take away 0.7% of the lensing around the voids of our own mocks, and nothing around those of DESI's. This is not corrected.

## The error bars of SDSS

Added on 31 December 2026, after the final reading. The error from chance is the scatter of the fast mocks. SDSS has none, so it got the scatter of a stand-in, cut out of DESI's mocks. That covers 62% of SDSS's sky, with only 29% of the volume in which voids are clear of the edges. Our own 40 mocks have the whole sky of SDSS. They scatter 0.70 ± 0.08 times as much in the growth, and 1.4 ± 0.2 times as much in the stretch. So the growth from SDSS is known better than we say (0.29 ± 0.12 instead of ± 0.16), and its stretch worse (± 5.7% instead of ± 4.2%).

SDSS has 1% of the weight in the average growth and 8% in the average stretch. With the scatter of our own mocks these averages would move by less than 0.005 and 0.1 points. **We did not change the results.** The paper says which mocks the error bars come from.

## The halos of our own mocks

Added on 31 December 2026, after the final reading. Our own mocks put galaxies into the halos of AbacusSummit as its halo finder left them. The team of these simulations [recommends](https://abacusutils.readthedocs.io/en/latest/compaso.html) a second version, which was cleaned afterwards: a halo that had been part of a larger one before is given back to it. DESI's own mocks use that one. We noticed it only now. It gives back 2% to 6% of the halos that are heavy enough for a galaxy, and 1% to 2% of those above 10^13 solar masses.

`finder/cleaned.py` makes our mocks again from the cleaned halos, tunes them until they cluster like the real galaxies, searches them, and reads them with the final method ([output](../finder/output/cleaned.txt)). What we would expect of the real surveys then changes by:

| | Growth | Stretch |
|---|---|---|
| All samples | −0.006 ± 0.004 (error of the result: 0.06) | +0.05% ± 0.12% (1.5%) |
| DESI | −0.014 ± 0.004 (0.06) | −0.03% ± 0.19% (1.7%) |
| BOSS | +0.011 ± 0.005 (0.08) | +0.30% ± 0.15% (2.4%) |
| The largest change in one sample, over its error | −0.38 (`LRG+ELG`) | +0.14 (`BOSS2`) |

These come from eight or nine of the ten simulations, because Amazon took a machine back before the last one was searched. The chance of being truly empty, learned in the published mocks, is right in the new ones, too, within one point for the large voids and the small ones of all four samples. The matter inside the voids is the same within 1% (`SDSS`: 2%, within the noise), so the lensing we expect stays as it is. **We did not change the results.** The paper says so.

The same test shows that the whole chain can be repeated: with the halos as we had used them, the mocks of the first simulation, made again from the public files and searched again, give the published numbers within 0.000001 in 31 of 32 cases. In the last there is one void more or less.

## All versions side by side

Added on 31 December 2026, from the printed results. The paper describes the changes in its last appendix, and gives the results of the first look, of the frozen method, and after the correction. The averages:

| Version | Growth, all | DESI | BOSS | Stretch, all | What was new |
|---|---|---|---|---|---|
| First look, 28 December, without `SDSS` and `BGS20` | 0.99 ± 0.04 | 1.02 ± 0.04 | 0.83 ± 0.08 | +0.8% ± 1.3% | |
| Own mocks for BOSS and `BGS20`, 28 December | 1.04 ± 0.04 | 1.06 ± 0.04 | 0.94 ± 0.07 | +0.3% ± 1.1% | The galaxies of the first mocks clustered 8% to 12% too little |
| Maps stretched, not galaxies moved, 28 December | 1.02 ± 0.04 | 1.02 ± 0.04 | 1.02 ± 0.06 | +0.1% ± 1.2% | Moving the galaxies also changes the density of a sample. A known stretch of 1.9% in `BOSS2` came out as 5.0% |
| The frozen method, 29 December | 1.018 ± 0.055 | 0.996 ± 0.059 | 1.079 ± 0.079 | +0.7% ± 1.5% | Everything under [What changes](#what-changes), and larger errors after the test set |
| The same without the mistakes, 31 December | 1.025 ± 0.055 | 0.996 ± 0.059 | 1.102 ± 0.078 | +0.8% ± 1.5% | [The correction](#the-correction-of-31-december-2026) |

The errors of the first three do not contain the recipes for the galaxies, other universes, and the test set.
