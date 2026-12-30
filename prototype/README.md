# voidlayer, a prototype void finder for galaxy surveys

The first version of our finder, tested on simulations only. The finder behind the catalogs is `../finder/voids.py`.

## Try it

    pip install numpy scipy numba scikit-learn
    python demo.py

The demo makes six small mock universes, finds their voids, trains the chance of being truly empty on four,
and checks it on the other two. It takes about 10 seconds on a Mac and writes `demo_voids.csv` to the current folder.

    python weight_test.py

This checks that galaxy weights work. It removes 40% of the galaxies on one side of a mock survey. The mean contrast on that
side should be 0.044 before, 0.046 after with weights, and -0.212 without them.

The finder works with NumPy 1.26 and with NumPy 2.5.

## Use it on your own data

    from voidlayer import Survey, EmptyScore

    voids = Survey(gal, ran, w_gal, w_ran).find()          # positions in Mpc/h, shape (N, 3)
    score = EmptyScore().fit(mock_features, mock_truth)    # mocks where the matter is known
    voids['chance_empty'] = score(voids['features'])

`ran` is a random catalogue with the same mask, redshift distribution and completeness as the galaxies.
Weights multiply counts in the usual way: a galaxy that stands for two has weight 2.

| Column | Meaning |
|---|---|
| `pos` | Centre: the lowest point of the smoothed galaxy density |
| `delta_min` | Smoothed galaxy contrast at that point |
| `r_core` | Radius of a sphere with the volume of the void's underdense part |
| `r_half` | Radius inside which galaxies are at half their expected number. Empty when never reached |
| `coverage` | Share of a 20 Mpc/h sphere around the centre that lies inside the survey |
| `features` | Input to the score: galaxy counts in spheres of 15, 20, 30 and 45 Mpc/h |

## Four things to know

1. Train the score on mocks with your sample's galaxy bias. With the wrong bias the percentages are off,
   but the order of the voids stays right.
2. Within 20 Mpc/h of the survey edge most voids are lost, and those found are often wrong. `coverage` flags only the worst.
   Tests on 26 December showed that a sphere of 30 Mpc/h with more than 95% inside the survey is the cut to use.
3. It needs about 160 bytes of memory per grid cell. The grid is a cube around the whole survey, with cells of half the
   galaxy spacing, so a wide survey has to be cut into redshift slices. It uses half the cores at most.
4. Not done yet: a run with real completeness weights, DESI-like mocks, undoing redshift distortions first,
   and galaxies that evolve along the line of sight.
