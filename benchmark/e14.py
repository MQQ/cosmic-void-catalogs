from real import *
import itertools

mode = sys.argv[1]
if mode == 'sparse':
    nsub, want = 8, 5e-4
else:
    nsub, want = 2, None
perm = np.random.default_rng(2).permutation(len(X))
n0 = len(X) / V
k = int(want * V) if want else len(X) // 2
S = [perm[i * k : (i + 1) * k] for i in range(nsub)]
nd = k / V
mps = nd ** (-1 / 3)
print(mode, 'galaxies per sample', k, 'n=%.1e' % nd, 'mean separation %.1f' % mps, flush=True)
r = rand(int(min(40 * k, 1500000)))
C = {}
for i, s in enumerate(S):
    t = time.time()
    o = v2(s, f'{mode}{i}')
    for m in o:
        C.setdefault('V2-' + m, []).append(o[m])
    t1 = time.time()
    for f in ((0.5, 1.0, 1.25) if mode == 'sparse' else (1.0, 1.5, 2.0)):
        C.setdefault(f'smooth{f}', []).append(proto(X[s], r, f * mps))
    t2 = time.time()
    C.setdefault('versus', []).append(versus(X[s], r))
    if i == 0:
        print(
            'times: V2 %.0f s, prototype x3 %.0f s, VERSUS %.0f s' % (t1 - t, t2 - t1, time.time() - t2),
            {q: len(C[q][0]) for q in C},
            flush=True,
        )
np.save(f'w/real_{mode}.npy', C, allow_pickle=True)
EDGE = 20.0
d = max(10.0, 1.2 * mps) if mode == 'sparse' else 10.0
Vin = V * (edge(rand(200000)) > EDGE).mean()
print('volume further than 20 from the edge: %.2f of all' % (Vin / V), 'match distance', round(d, 1))
for f, L_ in C.items():
    for K in ((15, 30) if mode == 'sparse' else (50, 100)):
        U = []
        for a in L_:
            c = a[:, :3]
            g = edge(c) > EDGE
            b = a[g]
            key = b[:, 4] if f.startswith('smooth') else -b[:, 3]
            U.append(b[np.argsort(-b[:, 3])])
        res = []
        ch = []
        for i, j in itertools.permutations(range(len(U)), 2):
            A = U[i][:K]
            B = U[j][: 2 * K]
            q = T(B[:, :3]).query(A[:, :3])[0]
            res.append((q < d).mean())
            ch.append(1 - np.exp(-len(B) * 4 / 3 * np.pi * d**3 / Vin))
        res = np.array(res)
        m, c = res.mean(), np.mean(ch)
        print(
            f'{f:12s} interior voids {np.mean([len(u) for u in U]):6.0f} top{K} median R {np.median([np.median(u[:K,3]) for u in U]):5.1f}: found again {m:.2f} (chance {c:.2f}) corrected {(m-c)/(1-c):.2f}+-{res.std()/np.sqrt(len(U)):.2f}',
            flush=True,
        )
