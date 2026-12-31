# The scripts of the correction

They ran on two rented machines on 31 December 2026. Together they are the record of how version 1.2 was made, and in which order: first the maps and everything that needs only simulations, then a rehearsal, the freeze, and the real surveys once
([docs/final-method.md](../../docs/final-method.md), "The correction of 31 December 2026"). The scripts of the first final run are in [cloud/final](../final/README.md). What each program does is in [finder/README.md](../../finder/README.md).

| Script | What it does |
|---|---|
| `env.sh` | Paths and threads, and `step`: one step of a chain, with its printed results in a file. What is done once is not done again |
| `rename.py`, `rename_pairs.py` | Give the columns that hold spheres of 16 and 44 Mpc/h their right names, in all lists. Only the names change |
| `early40.sh`, `early_big.sh` | Our own mocks of BOSS with the region that was observed first (set `r00-early`), and the real SDSS and northern BOSS in maps for other matter densities |
| `north.sh` | The northern half of BOSS's 2,048 fast mocks again, in flat maps |
| `cmp12.py`, `same_p.py` | How many voids are the same as in version 1.1, and whether the chances still come out as they were |
| `before.sh` | Before the freeze: everything that needs only simulations |
| `shared12.py` | Takes over the error that the test set had added, so that the test set is not read again |
| `play.sh` | The rehearsal: one of our own mocks plays the real survey in every program |
| `reading.sh` | The real surveys, once. It refuses to run before the freeze and the rehearsal |
| `rest.sh` | The statistics of the real lists, and the finished files |
| `pack.sh`, `same_lists.py` | The 24 packages. The lists that did not change come from the packages of version 1.1, and the second script compares them |

**The proof of the order:** `frozen-3.sha` has the checksums of all programs before the real surveys were read again (git tag `method-final-corrected`), without the programs that only draw figures or fill in the paper.
The tags belong to our working repository. The programs in this one have the same content in an ordinary layout, so their checksums differ.
