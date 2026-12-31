# The scripts of the final run

They ran on our machine at Amazon on 29 December 2026, from `/data/work`. Together they are the record of the order in which things happened: first everything that needs only simulations, then the test set, then the real surveys
([docs/final-method.md](../../docs/final-method.md)). What each program does is in [finder/README.md](../../finder/README.md).

| Script | What it does |
|---|---|
| `env.sh` | Paths and threads. All others start with it |
| `pool.sh` | A queue of searches that stays open: so many at once, with so many threads each |
| `left.py`, `complete.py` | How many searches of a kind are left, and which lists are missing |
| `usual.sh` | The usual maps, before the freeze: the chance, and the tests of lensing and cooling |
| `final1.sh`, `final2.sh` | The flat maps, before the freeze: the chance, growth and stretch, the known universes, what the checks expect |
| `draws.sh`, `draws2.sh` | 23 more draws of the galaxies in the same halos: the twins |
| `final3.sh` | A rehearsal of the test set with simulations of the learning pile |
| `final4.sh` | The last tests again, with 24 draws of the twins and all fast mocks |
| `dress.sh`, `dress2.sh` | A rehearsal of the last day: one of our own surveys plays the real one. Its lensing and cooling must come out as zero |
| `testday.sh` | The test set, once. `read` after the freeze, `open` after the readings are committed. It checks both |
| `realday.sh` | The real surveys, once. It refuses to run before the freeze and the test set |
| `rel11.sh` | The simulated surveys' lists for version 1.1 of the catalogs |
| `after.sh` | After the real surveys: the statistics with the final chances, and the rest of version 1.1 |

Some of these scripts went on after a step that failed. On 31 December 2026 all their logs were searched: every step that had failed was repeated before anything used it, and no step of the test set or of the real surveys failed. The logs are in our storage, in `tar-r/results-final.tar.gz`.

**The proof of the order:** `frozen.sha` has the checksums of all programs at the moment of the freeze (git tag `method-final`), `frozen-2.sha` those after the errors were raised (tag `method-final-raised`, without the programs that only draw figures or fill in the paper).
The tags belong to our working repository. The programs in this one have the same content in an ordinary layout, so their checksums differ.
On 31 December twelve of these programs were changed to repair three mistakes, and the real surveys were read once more. [cloud/v1.2](../v1.2/README.md) has the scripts of that day and the new list.
