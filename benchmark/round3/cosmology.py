"""How much would another cosmology change the map? Distances and shapes against flat LCDM with Omega_m = 0.3152, the one DESI uses. In units of Mpc/h, so the Hubble constant drops out."""

import numpy as np
from scipy.integrate import quad

E = lambda z, m, w0=-1, wa=0: np.sqrt(
    m * (1 + z) ** 3 + (1 - m) * (1 + z) ** (3 * (1 + w0 + wa)) * np.exp(-3 * wa * z / (1 + z))
)
D = lambda z, *a: 2997.92458 * quad(lambda q: 1 / E(q, *a), 0, z)[0]
ref = (0.3152,)
for name, c in (
    ('Omega_m 0.3027: DESI DR2 with the CMB (arXiv:2503.14738, table 5)', (0.3027,)),
    ('Omega_m 0.2975: DESI DR2 alone', (0.2975,)),
    ('Omega_m 0.3169: CMB alone', (0.3169,)),
    ('Omega_m 0.3071: the BOSS mocks', (0.307115,)),
    (
        'evolving dark energy, Omega_m 0.3114, w0 -0.838, wa -0.62: DESI DR2, CMB and Pantheon+',
        (0.3114, -0.838, -0.62),
    ),
):
    print(name)
    for z in (0.15, 0.3, 0.5, 0.7, 0.95):
        dm = D(z, *c) / D(z, *ref)
        dh = E(z, *ref) / E(z, *c)
        print(
            '   z %.2f: across %+.2f%%, along %+.2f%%, stretch %+.2f%%, void sizes %+.2f%%'
            % (z, 100 * (dm - 1), 100 * (dh - 1), 100 * (dh / dm - 1), 100 * ((dm * dm * dh) ** (1 / 3) - 1))
        )
