from root import *
from met import *
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

N = 1000
r = np.memmap(H + 'S1_rho.f32', 'f4', 'r', shape=(512,) * 3)


def draw(z0, dz, x0, x1, y0, y1, out):
    k0, k1 = int(z0 / 2), int((z0 + dz) / 2)
    m = np.asarray(r[:, :, k0:k1]).mean(2)
    from scipy.ndimage import gaussian_filter as G

    m = G(m, 1.6, mode='wrap')
    m = np.log10(m / m.mean())
    i = slice(int(x0 / 2), int(x1 / 2))
    j = slice(int(y0 / 2), int(y1 / 2))
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 6.35), dpi=170)
    fig.patch.set_facecolor('white')
    for a, (f, ttl) in zip(ax, (('videC', 'VIDE'), ('swater', 'Smooth first, then watershed'))):
        A, B = cat(f, 'S1g1r', N), cat(f, 'S1g2r', 2 * N)
        B1 = cat(f, 'S1g2r', N)
        a.imshow(
            m[i, j].T,
            origin='lower',
            extent=(x0, x1, y0, y1),
            cmap='Greys',
            vmin=-0.55,
            vmax=1.0,
            interpolation='bilinear',
        )
        s = (
            lambda c: (c[:, 2] > z0)
            & (c[:, 2] < z0 + dz)
            & (c[:, 0] > x0 + 6)
            & (c[:, 0] < x1 - 6)
            & (c[:, 1] > y0 + 6)
            & (c[:, 1] < y1 - 6)
        )
        q, ix = T(B[:, :3] % L, boxsize=L).query(A[:, :3])
        ins = s(A)
        hit = ins & (q < 15)
        Bn = B1[s(B1)]
        a.scatter(A[ins, 0], A[ins, 1], s=62, c='#2a78d6', edgecolor='white', linewidth=1.2, zorder=5)
        ring = B[ix[hit]]
        lone = Bn[T(A[:, :3] % L, boxsize=L).query(Bn[:, :3])[0] >= 15]
        allb = np.concatenate([ring, lone])
        allb = np.unique(np.round(allb, 4), axis=0)
        a.scatter(
            allb[:, 0], allb[:, 1], s=150, facecolor='none', edgecolor='#d9480f', linewidth=2.0, zorder=6
        )
        a.set_title(f'{ttl}: {hit.sum()} of {ins.sum()} found again', fontsize=13.5, loc='left', color='#111')
        a.set_xlim(x0, x1)
        a.set_ylim(y0, y1)
        a.set_xticks([])
        a.set_yticks([])
        [v.set_color('#bbb') for v in a.spines.values()]
        print(f, ins.sum(), hit.sum(), len(allb))
    ax[0].plot([x0 + 24, x0 + 124], [y1 - 24, y1 - 24], color='#111', lw=3, zorder=8)
    ax[0].text(
        x0 + 74,
        y1 - 50,
        '100 Mpc/h',
        ha='center',
        fontsize=10.5,
        color='#111',
        zorder=8,
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.5),
    )
    h = [
        Line2D(
            [],
            [],
            marker='o',
            ls='',
            ms=8,
            mfc='#2a78d6',
            mec='white',
            label='void centre, first galaxy sample',
        ),
        Line2D(
            [],
            [],
            marker='o',
            ls='',
            ms=12,
            mfc='none',
            mec='#d9480f',
            mew=2,
            label='void centre, second galaxy sample',
        ),
        Line2D(
            [], [], marker='s', ls='', ms=10, mfc='#777', mec='none', label='true matter (darker is denser)'
        ),
    ]
    fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, fontsize=11.5, labelcolor='#111')
    fig.subplots_adjust(left=0.012, right=0.988, top=0.93, bottom=0.09, wspace=0.03)
    fig.savefig(out)
    plt.close(fig)


if __name__ == '__main__':
    # choose the slab whose two counts are closest to the box averages, not the prettiest one
    best = [(0, 912, 0)] if len(sys.argv) > 1 else []
    for z0 in (range(0, 960, 16) if len(sys.argv) < 2 else ()):
        o = []
        for f in ('videC', 'swater'):
            A, B = cat(f, 'S1g1r', N), cat(f, 'S1g2r', 2 * N)
            x0, x1, y0, y1 = 0, 700, 162, 862
            ins = (
                (A[:, 2] > z0)
                & (A[:, 2] < z0 + 60)
                & (A[:, 0] > 6)
                & (A[:, 0] < 694)
                & (A[:, 1] > 168)
                & (A[:, 1] < 856)
            )
            q = T(B[:, :3] % L, boxsize=L).query(A[:, :3])[0]
            o.append((ins.sum(), (ins & (q < 15)).sum()))
        d = abs(o[0][1] / max(o[0][0], 1) - 0.21) + abs(o[1][1] / max(o[1][0], 1) - 0.48)
        best.append((d, z0, o))
    best.sort()
    print(best[:4])
    draw(best[0][1], 60, 0, 700, 162, 862, 'w/pic.png')
