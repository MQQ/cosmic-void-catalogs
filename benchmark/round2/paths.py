"""Where things are. Set VOIDS_WORK to put the universes and results somewhere else."""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
WORK = os.environ.get('VOIDS_WORK', os.path.join(ROOT, 'data', 'round2'))
FINDERS = os.environ.get('VOIDS_FINDERS', os.path.join(ROOT, 'finders'))
UNI, LISTS, AP, AP2, AP3, AP4, EDGE, SPACE, UNDO = (
    os.path.join(WORK, d) + '/' for d in ('u', 'cat', 'ap', 'ap2', 'ap3', 'ap4', 'sv', 'space', 'undo')
)
REVOLVER, VIDE = os.path.join(ROOT, 'build', 'Revolver'), os.path.join(FINDERS, 'vide_public')
BIN = os.path.join(ROOT, 'env', 'bin')
