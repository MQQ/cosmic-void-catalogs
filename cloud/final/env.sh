export PATH=/data/voids/env/bin:$PATH PYTHONWARNINGS=ignore GALAXIES=/ram/galaxies HALOS=/ram/halos
nt() { export NT=$1 NUMBA_NUM_THREADS=$1 OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1; }
cd /data/voids/finder
