# The test set

Written on 29 December 2026, before any of the simulations below was opened for this purpose. We decided on 28 December that no other person has to run a blind test, as long as the test set is clearly kept apart.
This page says what is kept apart, how it will be read, and what counts as passed.

**A limit we can't remove:** the real surveys were read before this page existed, with the method as it was on 28 December. The test set can't undo that. It can show whether the final method gives the right answer where nobody
could have tuned it to do so.

## Two piles

**Learning pile.** Everything that was used so far, and what we will use to improve the method:

- The galaxies and mocks of the assumed universe (AbacusSummit `c000`): all 25 official DESI mocks, our own mocks, and the halos of all 25 phases
- Its matter in phases 0 to 9
- The universes `c001` to `c004` (read on 28 December), `c009` to `c020`, and `c100` to `c126`
- The fast mocks of DESI (EZmocks) and BOSS, surveys without structure, and the real surveys

**Test pile.** Nobody has looked at any of it for this project, and nothing will be learned from it:

| Part | What it is | What it tests |
|---|---|---|
| 1. Hidden universes | 12 of the 52 simulations `c130` to `c181`, drawn by a program. Their matter density, dark energy and clumpiness differ from ours | Growth and stretch |
| 2. Hidden galaxies | In each of them the galaxies are put into their halos by a recipe that is drawn at random, too | Whether the errors for the galaxies are large enough |
| 3. New matter | The matter of the assumed universe in phases 10 to 14 | The chance of being truly empty, and the lensing |
| 4. Galaxies made by others | The N-series mocks of the BOSS team: 84 surveys of the northern sky at redshifts 0.43 to 0.7, from another simulation code, another universe and another team's galaxies. We treat them like a real survey, and make our own mocks with their density, sky and clustering to say what to expect | Growth and stretch, from start to end |

## How the universes stay hidden

1. A program draws the 12 universes and all recipes with a random number that it does not print. It writes them into one file, the truth. Only the checksum of that file is committed.
2. The surveys made from them are called `u01` to `u12`. No output of any program names a universe or a recipe. The density of the galaxies and how strongly they cluster are printed, because we know both for a real survey, too.
3. The method is frozen: code, simulated surveys that say what to expect, weights and errors are committed with the tag `method-final`.
4. All 12 are read with the frozen method, and the readings are committed.
5. Only then is the truth opened. This happens once.

One thing is no secret, and we use it: all 52 simulations start from the same random waves as phase 0 of the assumed universe. So the chance part of the misses is partly the same in all 12. To take it out, each hidden survey is also compared with
its twin, the survey that the same observer sees in phase 0 with the galaxies of our own mocks. The twins belong to the learning pile.

## What counts as passed

Fixed now, and not changed later:

1. **Growth and stretch, each survey.** With the errors that the paper gives (chance and systematic together), the misses of all samples in all 12 universes together are not rarer than 1%.
2. **Growth and stretch, on average.** The mean miss over the 12 universes, all samples together and each survey less its twin, lies within twice its error of zero. The error comes from the scatter between the universes.
3. **Size of the errors.** The scatter of the misses is not more than 1.3 times what the errors say.
4. **Truly empty.** In each tenth of the chance with at least 200 voids, the share that is truly empty differs from the chance by at most 10 points. Over all voids of a sample it differs by at most 5.
5. **Lensing.** The amplitude found around the voids of phases 10 to 14, on their own lensing maps with the noise of the real maps, is 1 within twice its error.
6. **Galaxies made by others.** The mean of all surveys lies within twice the total error of the truth, for growth and for stretch.

### How exactly

Written on 29 December, before the draw. Nothing above was changed, this only says how each number is formed.

- **The surveys.** In each hidden universe four observers see all samples but SDSS, whose weight in the averages is 1%. That makes 12 x 4 x 7 surveys. Their maps are flat, as those of the final method ([final-method.md](final-method.md)).
- **The recipes.** For each universe a program draws seven numbers between -1 and 1, one for each way in which the recipes `r01` to `r14` differ from `r00`: -1 is `r01`, `r03`, and so on, 1 is `r02`, `r04`, and so on. All seven act at once, and on
  all kinds of galaxies. Then the number of satellites (for the emission-line galaxies the mass of their halos) is set so that the galaxies cluster as strongly in our map as the real ones do.
- **The truth.** Growth: growth rate times clustering of the matter, both from the simulation's own numbers, over those of the assumed universe, at the scales where the galaxies' clustering is matched. Stretch: D_M / D_H over that of the assumed
  universe, at the mean redshift of the voids.
- **Rule 1.** For growth and stretch of each survey: the miss over the total error of that sample. The squares of all 672 are added up. How large this sum may be by chance comes from 10,000 test sets drawn from the errors of the paper: the chance part
  is the same in all universes, as they share their random waves, and goes together for the four observers as it does in the ten simulations of `r00`. The part from the recipes and from other universes is drawn once for each universe.
- **Rule 2.** For each universe the average of the seven samples, with the weights of the paper, over the four observers, less the same for the twins. Then the mean of the 12 misses against their scatter over the square root of 12, for growth and for
  stretch.
- **Rule 3.** The rms of these 12 misses against what the errors say about them: the recipes, other universes, and the noise that is left between twins.
- **Rule 4.** Our own mocks `r00` in phases 10 to 14, both in the maps of the catalogs and in flat ones.
- **Rule 5.** The same surveys and the matter of the same phases, all samples and both lensing maps together.
- **Rule 6.** The mean over the 84 surveys. The total error is that of one survey for the parts that all of them share, and the scatter over the square root of 84 for chance.

The details of rules 4 and 5, added on 29 December before the surveys in phases 10 to 14 were made (`truth.py fresh`, `cross.py fresh`):

- **Rule 4** counts the voids clear of the edges, sample by sample, for our large and small voids and for VIDE's (these only in the maps of the catalogs). Voids near an edge are printed, but don't count. The chance is the frozen one, learned for each
  kind of map by itself: in `r00` for `SDSS`, `BGS20` and BOSS, in DESI's own mocks for the others. For these the test is stricter, because the galaxies of DESI's mocks sit in their halos in another way than ours.
- **Rule 5** uses four observers in each of the five simulations. Each survey gets the lensing map of its own matter, with the real map added as noise. Filters, weights and expected values are those that the ten other simulations have taught. The
  amplitudes of the eight samples are averaged with the inverse squares of their errors in the fast mocks. The error is the scatter of the 20 surveys over the square root of 20, together with the noise of what we expect. Our surveys lose no galaxies to
  fibres, so nothing is added for that.

The twins, added on 29 December at 11:00 UTC, before any survey of the test set was read:

- **A twin is the mean of 24 draws** of the galaxies in the same halos (`r00`, and `d01` to `d23` of `recipes.py`), and not one draw. Reason: the known universes seemed to miss the stretch of `BOSS2` by +0.024 on average, nearly all to the same side.
  But that average differs between the four observers by much more than chance would allow if the universes were its cause. It is the noise of the twins, which all universes share. The error in rule 2 comes from the scatter between the universes
  and does not contain it. With 24 draws it is small against that error, so the rule can stay as it is.
- **The noise that is left between twins** in rule 3 now comes from the scatter between the draws, and no longer from other recipes in the same halos. Those share most of their random numbers, so they show too little of it.

The details of rule 6, added on 29 December when only the number, the sky, the redshifts and the clustering of the N-series galaxies had been looked at, and neither their voids nor their growth or stretch
(`finder/nseries.py`, archive with SHA-256 `4b18c640d17ea552980104586c404e01db4e45305313be2ac06dfbe45bbee650`):

- The 84 surveys are one more sample, `BOSSN`: the northern sky at z = 0.43 to 0.70, in flat maps, with both kinds of voids and the same rule for the edges.
- What to expect comes from our own mocks with their sky and density, recipes `r00` to `r14` in phases 0 to 5, as for every other sample. The galaxies of the N-series cluster 1.051 ± 0.004 times as strongly (in power) as those that our
  recipe for BOSS gave. So the number of satellites was set again, as we do it for a real survey.
- The weights and the chance part of the error come from 400 of BOSS's own mocks, cut to the same sky and redshifts.
- The error for other universes is that of `BOSS2`.
- The truth, with the N-series universe (flat, matter density 0.286, sigma8 0.82, h 0.7, baryons 0.047, tilt 0.96) against the assumed one: growth 1.003 and stretch −0.0111 at z = 0.57. A method that always returned the assumed universe would
  miss the stretch by 0.011 and get the growth right. So this part tests the galaxies and the other simulation code more than it tests the universe.

**If a part fails,** the paper says so. Nothing is retuned and nothing is read a second time. If the misses are larger than our errors, the paper's errors are raised to what the test shows. They are never lowered.

## What came out

Five of the six rules passed. Rule 3 failed: the averages scatter more than our errors say.

| Rule | Found | Allowed | |
|---|---|---|---|
| 1. Growth and stretch, each survey | The 672 squares add up to 549. In sets drawn from our errors the middle is 663, and 86% have more | More than 1% have more | Passed |
| 2. On average | Growth +0.013 ± 0.012, stretch +0.0003 ± 0.0033 | Twice the error | Passed |
| 3. Size of the errors | Growth: scatter 0.042, our errors say 0.029, ratio 1.45. Stretch: 0.0109 against 0.0080, ratio 1.36 | Ratio 1.3 | **Failed, both** |
| 4. Truly empty | All 40 cases. Closest to a limit: 0.094 in the worst tenth of the small `BGS` voids (usual maps), −0.041 for all large voids of `LRG+ELG` | 0.10 in a tenth, 0.05 in all | Passed |
| 5. Lensing | 1.012 ± 0.017 | Twice the error | Passed |
| 6. Galaxies made by others | Growth 0.972, true 1.003, miss −0.0305 ± 0.0404. Stretch −0.0083, true −0.0112, miss +0.0030 ± 0.0185 | Twice the error | Passed |

**Why 1.3?** It was a round number that I wrote down without a reason, on 29 December, before the draw. If the errors were right, twelve universes would pass it by chance in 6% of all cases, so it is about as strict as the usual limit of two sigma. It only decided whether to act. The error that we added follows from the scatter alone, so any limit below 1.36 would have led to the same final errors.

**What went wrong.** If our errors were right, chance would give such ratios in 1.3% and 3.5% of all cases. The errors of single samples are fine (rule 1). But in a wrong universe the samples miss together, more than we had assumed: the misses
of two samples go together by 0.50 for the growth and 0.38 for the stretch, and our errors said 0.11 and 0.01. So the average of all samples gains less than we thought.

**Why?** We looked for the reason after the truth was open, only to explain it. The misses of the growth follow neither the recipes for the galaxies (correlation 0.09) nor the matter density, the dark energy or the true growth (0.25 at most). So we don't
know it. The misses of the stretch partly follow the recipes (0.72), as they should, and the matter density (−0.70).

**What follows.** Nothing is retuned. As the rule asks, the errors are raised to what the test shows, before the real surveys are read: every sample gets one more error, 0.030 for the growth and 0.0074 for the stretch, the same in all
samples (`others.py raise`). It leaves the results where they are. In the rehearsal the error of the average grows from 0.046 to 0.055 for the growth, and from 0.013 to 0.015 for the stretch. The check of the geometry with two other maps keeps the
narrower error as its limit, so it doesn't become easier.

**Noticed later** (29 December, while we checked the references): the 84 N-series surveys come from only seven simulated cubes, each cut in twelve ways ([arXiv:2007.08994](https://arxiv.org/abs/2007.08994), Section 2.2.2). We had counted them as 84
independent surveys, so the chance part of the error in rule 6 is too small. Counted as seven, the error is 0.049 instead of 0.040 for the growth and 0.021 instead of 0.019 for the stretch. The truth lies in between, and the rule is passed in both cases.

## What was already known about the test pile

- The names of the 52 simulations, and that their universes surround the one that Planck measured. The table of their numbers is public. Nobody has looked up for this test which is which, and nobody will see the draw before step 5.
- That the N-series mocks have a matter density of 0.286. They can't be hidden, so for them the rule is only that the method is frozen first.

## Log

| When | What |
|---|---|
| 29 December 2026 | This page |
| 29 December 2026, before the draw | "How exactly" added |
| 29 December 2026, 02:58 UTC | The draw. Checksum of the truth (SHA-256): `ddddd9cab8f3b64160d3cd42097c7a5c02712d4c88f0f15b0b483f79120430cb` |
| 29 December 2026, 04:25 UTC | The details of rule 6 added. Nothing of the test set has been read |
| 29 December 2026, 04:35 UTC | The details of rules 4 and 5 added, and their programs. The surveys for them don't exist yet |
| 29 December 2026, 10:40 UTC | Rule 5 uses the voids of the usual maps, because the lensing is read there now ([final-method.md](final-method.md)). Nothing of the test set has been read |
| 29 December 2026, 11:00 UTC | A twin is the mean of 24 draws of the galaxies, not one draw. Nothing of the test set has been read |
| 29 December 2026, 15:20 UTC | The method is frozen (tag `method-final`, checksums in `cloud/final/frozen.sha`). Nothing of the test set has been read |
| 29 December 2026, 15:32 UTC | The test set has been read once, and the readings are committed: hidden universes and N-series in `finder/output/testset_readings` (with checksums), rules 4 and 5 in `finder/output/testset_rule4.txt`, `testset_rule4_flat.txt` and `testset_rule5.txt`. The truth is still closed |
| 29 December 2026, 15:34 UTC | The truth is open, its checksum is right. Five of six rules passed, rule 3 failed ("What came out") |
| 29 December 2026, 15:39 UTC | The errors are raised as the rule asks (tag `method-final-raised`, checksums in `cloud/final/frozen-2.sha`). The real surveys have not been read yet |
| 29 December 2026, 15:40 to 16:22 UTC | The real surveys have been read once with the final method. The results are in the paper |
