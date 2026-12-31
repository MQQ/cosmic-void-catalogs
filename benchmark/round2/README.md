# The second test of the void finders, 26 and 27 December 2026

It settles which finders to use for DESI, and how to do the AP test with their voids. What the scripts printed is in `output/`.

The universes come from the same simulation as the first test (`../pm.c`, `../gal.c`). There are 24, seeds 101 to 124, each a cube
of 1,024 Mpc/h.

| Sample | Like | Galaxies per cubic Mpc/h | Bias | Universes |
|---|---|---|---|---|
| `g1`, `g2` | DESI's red galaxies below z = 0.8 | 3.6e-4 | 2.0 | 24 |
| `b1`, `b2` | DESI's bright galaxies | 3e-3 | 1.46 | 4 |

The two samples of a universe follow the same matter. Samples with the same name in different universes share a part of their noise ([why](../README.md#what-is-here), and why it does no harm).

For the AP test, seeds 101 to 108 also exist with another matter density than 0.3111. They keep the random waves and today's sigma8.

| Universes | Matter density | Hubble constant | What is kept |
|---|---|---|---|
| `H`, `L` | 0.36, 0.26 | 0.677 | The Hubble constant, so the clustering changes its shape |
| `P`, `M` | 0.36, 0.26 | 0.629, 0.740 | The physical densities, as the CMB fixes them |

Their `g1` has the usual galaxy density in the universe's own coordinates. `h1` (`P` and `M` only) has it in the map that assumes
0.3111.

## Rerun it

    ../../setup/install-mac.sh                     # once: env/, REVOLVER, VIDE 2.0
    ./make.sh 101 124                              # the universes: 32 minutes on 4 cores, 2.5 GB
    P=../../env/bin/python
    $P lists.py U101 g; $P lists_table.py g        # are the voids real?
    $P ap_runs.py U101 2; $P ap_table.py           # expansion and growth, line of sight 0, 1 or 2
    $P edge.py U101; $P edge_table.py              # a survey footprint like DR1's
    $P spaces.py U101 2; $P spaces_table.py        # real space against redshift space
    $P ap_undone.py U101 2; $P spaces_ap.py        # the same for expansion and growth, after ap_runs.py and spaces.py
    $P ap_circle.py                                # what each kind of AP analysis finds in a wrong map, after ap_undone.py
    ./make_cosmo.sh 101 108                        # the universes H, L, P and M: 40 minutes on 4 cores, 4 GB
    $P ap_cosmology.py H101 2                      # mocks with the wrong cosmology: H, L, P and M
    $P ap_cosmology.py P101 2 hidden               # hidden universes: P and M
    $P ap_cosmology.py                             # the tables of both, after ap_runs.py and spaces.py
    $P ap_template.py U101 2; $P ap_template.py    # the method of arXiv:2007.07895 on our cubes
    $P ap_picture.py U101 2; $P ap_picture.py      # a figure of stacked voids

Run each step for every universe before its table. Results go to `data/round2/`, or to the folder in `VOIDS_WORK`. Set
`OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1` and run a few at a time.

| Script | Time for one universe | Memory |
|---|---|---|
| `lists.py U101 g` | 2 to 3 minutes | 4.5 GB |
| `lists.py U101 b` | 10 minutes | 20 GB |
| `smoothing.py U101 g` | 2 minutes | 9 GB |
| `ap_runs.py U101 2` | 4 to 7 minutes | 4.5 GB |
| `ap_smoothing.py U101 2` | 3 to 4 minutes | 9 GB |
| `ap_common_radius.py U101 2` | 3 to 4 minutes | 4.5 GB |
| `edge.py U101` | 6 to 10 minutes | 5 GB |
| `spaces.py U101 2` | 2 minutes | 4 GB |
| `spaces.py U101 2 b` | 13 minutes | 22 GB |
| `ap_undone.py U101 2` | 3 to 5 minutes | 4.5 GB |
| `ap_cosmology.py H101 2`, also with `hidden` | 35 seconds | 3 GB |
| `ap_template.py U101 2` | 40 seconds | 3 GB |
| `ap_picture.py U101 2` | 5 seconds | 1.4 GB |

## Which script made which number

| Result | Scripts | Output |
|---|---|---|
| Found again, truly empty, stacking power | `lists.py`, `lists_table.py g` or `b` | `lists_red.txt`, `lists_bright.txt` |
| The same against the smoothing length, 8 universes | `smoothing.py`, `smoothing_table.py g` | `smoothing_red.txt` |
| Errors on the AP stretch and on growth, 72 runs | `ap_runs.py`, `ap_table.py` | `ap.txt` |
| The same without the inner 24 Mpc/h | `SMIN=24 ap_table.py short` | `ap_above_24.txt` |
| The same with galaxy pairs used down to 8 Mpc/h | `GMIN=8 ap_table.py short` | `ap_pairs_from_8.txt` |
| Other smoothing lengths, one common radius, density split with less smoothing | `ap_smoothing.py`, `ap_common_radius.py`, `ap_split.py`, then `ap_extra_table.py` | `ap_extra.txt`, `ap_extra_above_24.txt` |
| Voids kept near survey edges, 6 universes | `edge.py`, `edge_table.py` | `edge.txt` |
| The same with REVOLVER's dropped voids put back, and our finder estimating its own smoothing length. The doc quotes these for ours | `edge_why.py U101 ... U106`, after `edge.py` | `edge_why.txt` |
| Which edge flag works | `edge_flag.py U101 U102 U103` | `edge_flag.txt` |
| The same flag on VIDE's voids | `edge_vide.py U101 ... U106`, after `edge.py` | `edge_vide.txt` |
| Edges with the finer smoothing | `edge_fine.py U101` | `edge_fine.txt` |
| VIDE 2.0's weight convention | `vide_weights.py U101` | `vide_weights.txt` |
| The same voids in real and in redshift space, and the shape of the stacks, line of sight 2 | `spaces.py`, `spaces_table.py` or `spaces_table.py b` | `spaces_red.txt`, `spaces_bright.txt` |
| AP and growth with voids found in each space, and what the satellites do | `ap_undone.py`, then `GMIN=8 spaces_ap.py` | `spaces_ap.txt` |
| The same without the inner 24 Mpc/h | `GMIN=8 SMIN=24 spaces_ap.py` | `spaces_ap_above_24.txt` |
| What three AP analyses find in a map that is wrong by 5%, where the signal survives, and what a round stack would give | `ap_circle.py` | `ap_circle.txt` |
| Mocks with the wrong cosmology, what the mocks must contain, and the hidden universes | `ap_cosmology.py` | `ap_cosmology.txt` |
| The method of arXiv:2007.07895 on our cubes | `ap_template.py` | `ap_template.txt` |
| A figure of stacked voids in a wrong map | `ap_picture.py` | `ap_picture.txt` |
| Our code against REVOLVER, VIDE 2.0 and ZOBOV's 2σ cut | `same_voids.py` | `same_voids.txt` |

`lib.py` holds the finders, and `survey.py` the mock surveys. `edge_map.py` draws the two footprints. `bias.py` measures the
galaxy bias of a sample.

## Names in the output

| Name | Voids |
|---|---|
| `vide`, `videC` | VIDE, with its own centre, and with the emptiest point as the centre |
| `grid`, `gridB` | REVOLVER's grid route, with the emptiest cell or the barycentre as the centre |
| `own`, `own0.6`, ... | Our watershed, smoothed over 1, 0.6, ... galaxy spacings |
| `ownf` | `own` on REVOLVER's finer grid |
| `exodus` | Spheres, from exodus in sif |
| `boss` | VIDE's voids with the cuts of arXiv:1602.06306: 30 to 100 Mpc/h, core below half the mean density, 2σ |
| `slice` | 2D voids in 12 slices along the line of sight, smoothed over 10 Mpc/h |
| `split` | Density split: random points sorted by the smoothed galaxy density |

In `spaces.py` two letters say where the voids were found and where the galaxies are: `r` real space, `z` redshift space, `p` after the
distortions were undone, `s` redshift space with the random motions of satellites added. The spheres hold too few galaxies for a
shape within 0.7 of their radius, so read theirs in the tables for 20 Mpc/h.

VIDE and REVOLVER's grid route are our own fast versions in `lib.py`. They return the same voids as the originals: 99.95% of
VIDE 2.0's centres and 99.90% of REVOLVER's agree within 0.01 Mpc/h, and the 2016 cuts keep the same 379 voids as the original
ZOBOV (`same_voids.txt`). The edge test runs the original codes.
