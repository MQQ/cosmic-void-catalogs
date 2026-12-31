"""Starts one of the five tests that use the simulated surveys of benchmark/round3 (they need data/round3):

    python round3.py test_grid.py LRG2                   and the same for test_truth.py, test_edges.py, test_holes.py and test_vide.py, with the arguments that each one names at its top

The five were written before finder/mocks.py existed. Started directly they load that module, and fail, because they need the one with the same name in benchmark/round3. They are on the list of the frozen programs
(cloud/final/frozen-2.sha), so they stay as they are. What they printed in December 2026 came from the right module.
"""

import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'benchmark', 'round3'))
import mocks  # from now on the name stands for the module of benchmark/round3

sys.path[0] = HERE
sys.argv = sys.argv[1:]
runpy.run_path(os.path.join(HERE, sys.argv[0]), run_name='__main__')
