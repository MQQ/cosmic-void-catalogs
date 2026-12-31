# Cosmic voids from SDSS, BOSS and DESI DR1

One set of void catalogs from the three large public galaxy redshift surveys, the same catalogs from their simulated surveys, and the code that made them. The paper: Q. Mao, *Which Cosmic Voids Are Real? One Catalog from Three Galaxy Surveys, and Five Tests of the Standard Model* (link to be added).

- **26,355 large voids, 109,163 small ones, and 22,177 found by VIDE 2.0,** clear of the survey edges, at redshifts 0.02 to 1.1.
- **Every void has a probability of being truly empty of matter,** `p_empty`, learned from simulations and tested on others.
- **The same lists from 985 simulated surveys,** for error bars and for what to expect.
- **Five tests of the standard model with these voids:** the growth of structure, the geometry of the universe, the lensing of the cosmic microwave background (CMB), gravity, and the cooling of the CMB.

![Galaxies (gray) and large voids (blue) of the three surveys in a slice through the plane of the celestial equator. The darker the void, the higher is the probability that it is truly empty](docs/figures/slice.png)

## Where to look

| You want to | Go to |
|---|---|
| use the voids | [docs/catalog.md](docs/catalog.md): the samples, every column, how to use them, and what to be careful with |
| get the files | All lists, and the numbers behind the figures and tables of the paper, are at Zenodo: [doi:10.5281/zenodo.25851125](https://doi.org/10.5281/zenodo.25851125). Those of the real surveys are also attached to the [release](../../releases) |
| find voids in your own galaxies | [example.py](example.py): it makes a small universe, finds its voids, and shows the two functions you need |
| check or repeat the paper | [finder/README.md](finder/README.md): every program in the order in which it ran, and what it printed |
| know what was fixed in advance | [docs/final-method.md](docs/final-method.md) and [docs/test-set.md](docs/test-set.md), both written before the final results, with later additions that carry their date. [cloud/final](cloud/final/README.md) has the scripts of the final run in their order, and [cloud/v1.2](cloud/v1.2/README.md) those of the correction two days later |
| know why we use this finder | [benchmark/README.md](benchmark/README.md): several public finders on the same simulated galaxies. [prototype/README.md](prototype/README.md) is the first version of ours |

## Using the voids

```python
from astropy.table import Table

t = Table.read('real/large.fits')
t = t[t['clear']]                                # clear of the survey edges
print(len(t), 'voids, of which about %.0f are truly empty' % t['p_empty'].sum())
best = t[t['p_empty'] > .9]                      # the safest ones
print(best['name', 'ra', 'dec', 'z', 'r_half', 'p_empty'][:5])
```

Weight the voids by `p_empty` instead of cutting them. Use the voids of the simulated surveys as random points. The voids were found in redshift space, so compare them with simulated surveys that went through the same finder, and not with a formula.

## What came out

| Test | Result | Standard model |
|---|---|---|
| Growth of structure, f sigma8 over that of the standard model | 1.025 ± 0.055 | 1 |
| Geometry, F_AP = D_M / D_H over that of the standard model | 1.008 ± 0.015 | 1 |
| Matter density from the geometry | 0.33 ± 0.04 | 0.315 |
| Lensing of the CMB by the voids, over that in the simulations | 0.82 ± 0.08 | 1 |
| Gravity: lensing over the motions of the galaxies | 0.81 (+0.10, −0.09) | 1 |
| Cooling of the CMB by all voids | 0.51 ± 0.85 | 1 |
| Cooling of the CMB by supervoids | 1.3 ± 0.8 | 1 |

## Running the programs

```
pip install -r requirements.txt
python example.py                                # 15 seconds, no data needed
```

With the packages `real` and `results` from Zenodo, two programs draw every figure and write every number of the paper again, in a minute ([how](docs/catalog.md#the-files)). The full chain needs the public catalogs of the surveys, their simulated surveys, and the halos and the matter of the AbacusSummit simulations. It kept a machine with 192 cores busy for about 33 hours, most of them for the simulated surveys. `setup/` installs the other public finders.

## License and credits

The code and the void lists are under the [MIT license](LICENSE). The galaxies that they were made from belong to the surveys: SDSS and BOSS data are in the public domain, and DESI's Data Release 1 has the license CC BY 4.0. If you publish results from these voids, please cite the paper, and the surveys and simulations behind the samples that you use. Their texts are in [docs/acknowledgments.md](docs/acknowledgments.md).

The finder, `finder/voids.py`, is our own program, written from scratch. Its method is the grid method of [REVOLVER](https://github.com/seshnadathur/Revolver) ([Nadathur et al. 2019](https://arxiv.org/abs/1904.01030)), with five changes that the paper explains. With REVOLVER's own rules it returns 99.8% of REVOLVER's voids (`finder/test_rules.py`).

`setup/revolver.patch` changes the program REVOLVER, which has its own license (GPL-3). It is needed only for the comparisons. REVOLVER, VIDE and the other finders are not part of this repository.

The code was written with the help of an AI tool, Claude Code (Anthropic), under the supervision of the author, Qingqing Mao.
