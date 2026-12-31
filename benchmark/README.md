# The test of public void finders

Before we chose the method, we ran several finders on the same simulated galaxies (Appendix A of the paper). The true matter is known there, so each void can be checked:

- **Truly empty:** the matter within 20 Mpc/h of the centre is among the emptiest 10% of space.
- **Found again:** the voids found in a second galaxy sample that follows the same matter.

## What is here

| Path | What it is |
|---|---|
| `pm.c`, `gal.c`, `runsims.sh` | The approximate simulation: the matter, and galaxies in it |
| `fnd.py`, `root.py` | How each finder is called, and where things lie |
| [round2/](round2/README.md) | The test behind Appendix A: 24 simulations with galaxies like DESI's. Are the voids real, and how well do they measure growth and geometry? |
| [round3/](round3/README.md) | Simulated surveys with the footprints of DESI and BOSS. The tests of our finder at edges, holes and gaps use them (`../finder/round3.py`) |

`../setup/` installs the finders. `round2` and `round3` have a README each that says which program made which number, and an `output/` with what the programs printed.

**Every universe draws its galaxies with the same random numbers,** because `gal.c` always starts from the same first seed. So different universes share a part of their noise: 62% of it at k = 0.03 h/Mpc and 12% at 0.25, and 5% of their large voids coincide where
chance gives 3%. The two samples of one universe have different seeds, so "found again" is right. The errors of the AP test in `round2/` don't change either: by −4% ± 5% for the large voids and 0.2% ± 0.9% for the small ones. For new universes, give each one a first seed of its own.
