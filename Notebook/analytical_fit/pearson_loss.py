"""Weighted Pearson-correlation loss (1 - r, weighted by data size) of the three NdNiO3 parameter sets on the
intensity data used for the ML fit (5 Fermi-surface quadrants + 2 E-k cuts, corrected energy axis).
Each parameter set is evaluated twice: with the ML surrogate model and with the TB spectral intensity."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.join(os.path.dirname(HERE), 'corrected_energy')
sys.path.insert(0, CE)
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow import keras
import common as C
from analytical_fit import intensity

df = pd.read_csv(os.path.join(CE, 'fit', 'fit_results.csv')).set_index('material')
SETS = {'ML fit': tuple(float(df.loc['Ni', k]) for k in ('t1', 't2_over_t1', 'u_over_t1')),
        "Yong's fit": (0.36, 0.10, 1.85),
        'Analytical fit (all MDC points)': tuple(np.load(os.path.join(HERE, 'analytical_fit_all_params.npy'))[0])}
names = ['Ek150eV', 'Ek80eV', 'FS90eV', 'FS75eV', 'FS80eV', 'FS150eV', 'FS155eV']
hvs = [150, 80, 90, 75, 80, 150, 155]
tx, ty, te = C.load_Ni()
n = np.array([x.shape[0] for x in tx])
model = keras.models.load_model(C.MODEL, custom_objects={'sin': tf.math.sin})


def pearson(a, b):
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    return 1.0 - np.corrcoef(a, b)[0, 1]


rows = []
for lab, (t1, t2r, ur) in SETS.items():
    lm, lt = [], []
    for x, y, e, hv in zip(tx, ty, te, hvs):
        e1 = np.asarray(e, float).ravel()
        xin = np.column_stack([x, np.full(len(x), t1), np.full(len(x), t2r), ur - e1 / t1]).astype(np.float32)
        lm.append(pearson(y, model.predict(xin, batch_size=8192, verbose=0)))
        lt.append(pearson(y, intensity(x[:, 0], x[:, 1], hv, e1, t1, t2r, ur)))   # kz = same formula as x[:, 2]
    lm, lt = np.array(lm), np.array(lt)
    rows.append(dict(fit=lab, t1=t1, t2_over_t1=t2r, u_over_t1=ur, loss_ML_model=(lm * n).sum() / n.sum(),
                     loss_TB=(lt * n).sum() / n.sum(), **{f'ML_{k}': v for k, v in zip(names, lm)},
                     **{f'TB_{k}': v for k, v in zip(names, lt)}))
    print(f'\n{lab}: t1={t1:.4f} t2/t1={t2r:.4f} u/t1={ur:.4f}')
    print(f'   weighted Pearson loss:  ML model {rows[-1]["loss_ML_model"]:.4f}   TB {rows[-1]["loss_TB"]:.4f}')
    for k, a, b, m in zip(names, lm, lt, n):
        print(f'   {k:8s} n={m:6d}   ML model {a:.4f}   TB {b:.4f}')
pd.DataFrame(rows).to_csv(os.path.join(HERE, 'pearson_loss_results.csv'), index=False)
print('\ndata sizes', dict(zip(names, n.tolist())), 'total', int(n.sum()))
