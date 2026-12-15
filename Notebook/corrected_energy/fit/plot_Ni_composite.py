"""Ni composite figure: ARPES (top) vs ML model at the corrected-energy fit (bottom).
Left: Fermi surfaces 75/80/90/150/155 eV.  Right: E-k cuts 80 eV (left) and 150 eV (right)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow import keras
import panel_format as P

df = pd.read_csv(os.path.join(HERE, 'fit_results.csv')).set_index('material')
t1, t2_r, u_r = [float(df.loc['Ni', k]) for k in ('t1', 't2_over_t1', 'u_over_t1')]
print('Ni parameters used:', t1, t2_r, u_r)
model = keras.models.load_model('/blue/cjia1/yuzhang1/ARPES/work_data/model/Ni_Mn/model_4L_new.h5',
                                custom_objects={'sin': tf.math.sin})


def ml(kx, ky, hv, en=0.0):
    n = kx.size
    x = np.column_stack([kx.ravel(), ky.ravel(), P.kz_of(kx, ky, hv).ravel(), np.full(n, t1), np.full(n, t2_r),
                         (u_r - np.broadcast_to(en, kx.shape) / t1).ravel()])
    return model.predict(x, batch_size=8192, verbose=0).reshape(kx.shape)


fig, fs, ek = P.layout(('ARPES', 'ML Fit'))
for c, hv in enumerate(P.FS_E):
    kx, ky, M = P.load_fs(hv)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    P.draw(fs[0][c], kx, ky, M, f'{hv}eV')
    P.draw(fs[1][c], kx, ky, ml(KX, KY, hv), f'{hv}eV')
for c, hv in enumerate(P.EK_E):
    k, e, M = P.load_ek(hv)
    K, EN = np.meshgrid(k, e, indexing='ij')
    P.draw(ek[0][c], k, e, M, f'{hv}eV')
    P.draw(ek[1][c], k, e, ml(K, np.ones_like(K), hv, EN), f'{hv}eV')
P.finish(fig, fs, ek)
fig.savefig(os.path.join(HERE, 'Ni_ARPES_ML.svg')); fig.savefig(os.path.join(HERE, 'Ni_ARPES_ML.pdf'))
print('figure saved')
