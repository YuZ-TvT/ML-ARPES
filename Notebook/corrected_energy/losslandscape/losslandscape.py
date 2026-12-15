"""Loss landscapes (ML model, Pearson loss, weighted by data size) in the (t1, t2/t1) plane,
corrected (true eV) energy axis.  u/t1 is fixed at the fitted value; data are the same as in the fit.

usage: losslandscape.py m145   -> Mn, E-k momentum window -1.45..0.55 (paper configuration)
       losslandscape.py Ni     -> Ni
       losslandscape.py        -> Mn, E-k momentum window -0.45..0.55
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import common as C
from utils import correlation_loss, map_range

MODE = sys.argv[1] if len(sys.argv) > 1 else ''
FIT = os.path.join(os.path.dirname(HERE), 'fit')
if MODE == 'Ni':
    NAME = 'Ni'; mat = 'Ni'; csv = 'fit_results.csv'
    tx, ty, te = C.load_Ni()
    names = ['Ek150eV', 'Ek80eV', 'FS90eV', 'FS75eV', 'FS80eV', 'FS150eV', 'FS155eV']
    STYLE = dict(vmin=0.0, vmax=0.4, levels=[0.08, 0.13], label='ML Fit')        # as work_data/loss/NdNiO3/model_4L_new_u=1.9
else:
    WIDE = MODE == 'm145'
    NAME = 'Mn_m145' if WIDE else 'Mn'; mat = 'Mn'; csv = 'fit_results_Mn_m145.csv' if WIDE else 'fit_results.csv'
    tx, ty, te, sizes, names = C.load_Mn(momentum_low=-1.45 if WIDE else -0.45)
    STYLE = dict(vmin=0.35, vmax=0.5, levels=[0.4, 0.45], label='ML Fitting')    # as work_data/loss/Mn/model_4L_new_u=1.225_with_Ek_0.1_shift
df = pd.read_csv(os.path.join(FIT, csv)).set_index('material')
t1_fit, t2r_fit, u_r = [float(df.loc[mat, k]) for k in ('t1', 't2_over_t1', 'u_over_t1')]
print(NAME, 'ML fit:', t1_fit, t2r_fit, 'u/t1 fixed at', u_r)
grid = 101
t1s = np.linspace(0.001, 1.2, grid); t2_rs = np.linspace(0, 0.2, grid)
Datasize = [x.shape[0] for x in tx]
out = os.path.join(HERE, 'landscape_m145.npz' if NAME == 'Mn_m145' else f'landscape_{NAME}.npz')
if not os.path.exists(out):
    model = keras.models.load_model(C.MODEL, custom_objects={'sin': tf.math.sin})
    loss_all = np.zeros((len(tx), grid, grid))
    for j in range(grid):
        for k in range(grid):
            for d in range(len(tx)):
                ones = tf.ones(tx[d].shape[0])
                x_in = tf.concat((tx[d], tf.expand_dims(t1s[j] * ones, -1), tf.expand_dims(t2_rs[k] * ones, -1),
                                  tf.expand_dims(u_r * ones, -1) - te[d] / np.float32(t1s[j])), axis=1)
                loss_all[d, j, k] = float(correlation_loss(ty[d], model(x_in)))
        print('row', j, flush=True)
    np.savez(out, loss_all=loss_all, t1s=t1s, t2_rs=t2_rs, Datasize=Datasize, names=names, u_r=u_r)
z = np.load(out); loss_all = z['loss_all']
assert abs(float(z['u_r']) - u_r) < 1e-9 and loss_all.shape == (len(tx), grid, grid)
p1s, p2s = t1s, t2_rs


def plot(loss, tag, vmin=None, vmax=None, levels=None):
    """same style as Plot_Loss in plot_losslandscape.ipynb / run/LossLandscape.py"""
    mi = np.unravel_index(np.argmin(loss), loss.shape)
    print('%s: lowest loss on grid t1=%.3f t2/t1=%.4f loss=%.4f (range %.3f-%.3f)'
          % (tag, t1s[mi[0]], t2_rs[mi[1]], loss[mi], loss.min(), loss.max()))
    if vmin is None:                                   # per-data-set maps: automatic range
        vmin = np.floor(loss.min() / 0.05) * 0.05; vmax = vmin + 0.15; levels = [vmin + 0.1]
    plt.figure(figsize=(8, 8), dpi=100)
    plt.imshow(loss.T, cmap='plasma_r', origin='lower', vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(shrink=0.6); cbar.ax.tick_params(labelsize=20)
    plt.scatter([map_range(t1_fit, p1s.min(), p1s.max(), 0, len(p1s) - 1)],
                [map_range(t2r_fit, p2s.min(), p2s.max(), 0, len(p2s) - 1)],
                marker='o', color='red', s=100, edgecolor='black', label=STYLE['label'])
    plt.scatter([mi[0]], [mi[1]], marker='o', color='yellow', s=100, edgecolor='black', label='Lowest Loss')
    plt.contour(loss.T, levels=levels, colors='gray', alpha=0.5)
    plt.xticks([map_range(i, p1s.min(), p1s.max(), 0, len(p1s) - 1) for i in [0, 0.4, 0.8, 1.2]], [0, 0.4, 0.8, 1.2], fontsize=20)
    plt.yticks([map_range(i, p2s.min(), p2s.max(), 0, len(p2s) - 1) for i in [0, 0.05, 0.1, 0.15, 0.2]],
               [0, 0.05, 0.1, 0.15, 0.2], fontsize=20)
    plt.legend(fontsize=17)
    plt.xlabel('$t_1$ (eV)', fontsize=20); plt.ylabel(r'$t_2/t_1$', fontsize=20)
    plt.savefig(os.path.join(HERE, f'losslandscape_{NAME}_{tag}.svg'), bbox_inches='tight')
    plt.savefig(os.path.join(HERE, f'losslandscape_{NAME}_{tag}.pdf'), bbox_inches='tight')
    plt.close()


plot(sum(Datasize[i] * loss_all[i] for i in range(len(Datasize))) / sum(Datasize), 'weighted',
     STYLE['vmin'], STYLE['vmax'], STYLE['levels'])
for i, nm in enumerate(names):
    plot(loss_all[i], nm)
print('figures saved')
