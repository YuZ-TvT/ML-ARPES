"""Ni loss landscape of the ML fit (weighted Pearson loss, plane t1 - t2/t1 at u/t1 of the ML fit) with three points:
ML Fit, Lowest Loss (grid minimum) and the peak-position fit.  The peak-position fit has a different u/t1 (2.04 vs 1.95)
and is PROJECTED onto this plane (diamond).  Reads ../corrected_energy/losslandscape/landscape_Ni.npz."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.join(os.path.dirname(HERE), 'corrected_energy')
z = np.load(os.path.join(CE, 'losslandscape', 'landscape_Ni.npz'))
ds = z['Datasize']; loss = sum(d * l for d, l in zip(ds, z['loss_all'])) / ds.sum()
t1s, t2s, u_slice = z['t1s'], z['t2_rs'], float(z['u_r'])
df = pd.read_csv(os.path.join(CE, 'fit', 'fit_results.csv')).set_index('material')
P_ML = tuple(float(df.loc['Ni', k]) for k in ('t1', 't2_over_t1', 'u_over_t1'))
P_YONG = (0.36, 0.10, 1.85)
P_AN = tuple(np.load(os.path.join(HERE, 'analytical_fit_all_params.npy'))[0])
mi = np.unravel_index(np.argmin(loss), loss.shape)
mr = lambda v, a: (v - a.min()) / (a.max() - a.min()) * (len(a) - 1)      # value -> pixel index


def on_slice(p):                      # loss of the plane at the (t1, t2/t1) of p (bilinear interpolation)
    x, y = mr(p[0], t1s), mr(p[1], t2s); i, j = min(int(x), len(t1s) - 2), min(int(y), len(t2s) - 2); fx, fy = x - i, y - j
    return ((1 - fx) * (1 - fy) * loss[i, j] + fx * (1 - fy) * loss[i + 1, j] + (1 - fx) * fy * loss[i, j + 1] + fx * fy * loss[i + 1, j + 1])


print(f'plane: u/t1 = {u_slice:.4f}; grid minimum t1={t1s[mi[0]]:.3f} t2/t1={t2s[mi[1]]:.3f} loss={loss[mi]:.4f}')
for lab, p in (('ML Fit', P_ML), ('Peak Fit', P_AN)):
    print(f'{lab:15s} t1={p[0]:.4f} t2/t1={p[1]:.4f} u/t1={p[2]:.4f}   loss of the plane at this (t1, t2/t1): {on_slice(p):.4f}')

plt.figure(figsize=(8, 8), dpi=100)
plt.imshow(loss.T, cmap='plasma_r', origin='lower', vmin=0.0, vmax=0.4)
cbar = plt.colorbar(shrink=0.6); cbar.ax.tick_params(labelsize=20)
plt.contour(loss.T, levels=[0.08, 0.13], colors='gray', alpha=0.5)
kw = dict(s=100, edgecolor='black', zorder=4, clip_on=False)
plt.scatter([mr(P_ML[0], t1s)], [mr(P_ML[1], t2s)], marker='o', color='red', label='ML Fit', **kw)
plt.scatter([mi[0]], [mi[1]], marker='o', color='yellow', label='Lowest Loss', **kw)
plt.scatter([mr(P_AN[0], t1s)], [mr(P_AN[1], t2s)], marker='D', color='lightgreen', label='Peak Fit', **kw)
plt.xticks([mr(v, t1s) for v in [0, 0.4, 0.8, 1.2]], [0, 0.4, 0.8, 1.2], fontsize=20)
plt.yticks([mr(v, t2s) for v in [0, 0.05, 0.1, 0.15, 0.2]], [0, 0.05, 0.1, 0.15, 0.2], fontsize=20)
plt.xlim(-0.5, len(t1s) - 0.5); plt.ylim(-0.5, len(t2s) - 0.5)
plt.legend(fontsize=17, loc='upper right')
plt.xlabel('$t_1$ (eV)', fontsize=20); plt.ylabel(r'$t_2/t_1$', fontsize=20)
plt.savefig(os.path.join(HERE, 'Ni_losslandscape_peakfit.svg'), bbox_inches='tight')
plt.savefig(os.path.join(HERE, 'Ni_losslandscape_peakfit.pdf'), bbox_inches='tight')
import sys
if len(sys.argv) > 1:
    plt.savefig(sys.argv[1], dpi=60, bbox_inches='tight')
print('figure saved')
