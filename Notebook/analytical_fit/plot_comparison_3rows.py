"""Three-row comparison for NdNiO3 (composite format): ARPES / ML fit / peak-position fit (no Yong row).
  ML Fit         : output of the ML model at the corrected-energy ML fit (corrected_energy/fit/fit_results.csv)
  Yong's Fit     : TB spectral intensity at the collaborator's analytical parameters (0.36, 0.10, 1.85)
  Analytical Fit : TB spectral intensity at the least-squares fit of band crossing points to all MDC points
                   (analytical_fit_all.py -> analytical_fit_all_params.npy)"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.join(os.path.dirname(HERE), 'corrected_energy')
sys.path.insert(0, CE)
import panel_format as P
from analytical_fit import intensity, read_xlsx, DATA, load, crossing_residuals, W, both_bands

df = pd.read_csv(os.path.join(CE, 'fit', 'fit_results.csv')).set_index('material')
P_ML = tuple(float(df.loc['Ni', k]) for k in ('t1', 't2_over_t1', 'u_over_t1'))
P_YONG = (0.36, 0.10, 1.85)
P_AN = tuple(np.load(os.path.join(HERE, 'analytical_fit_all_params.npy'))[0])
ORANGE = '#f39c12'                                # TB band crossings (single kz) on the model rows
RED = '#d6604d'                                   # MDC points used in the analytical fit
SETS = {s['name']: s for s in load()}


def mark(ax, name, p, x, y, sel=slice(None), mirror=False):
    """MDC points of data set `name` on a model row: red circle = the model (parameters p, single kz) has a band
    crossing on the MDC line of this point (within +-W); black cross = no crossing found"""
    miss = (crossing_residuals(np.array(p, float), SETS[name]) == W)[sel]
    x, y = np.asarray(x)[sel], np.asarray(y)[sel]
    for sgn in ((1, -1) if mirror else (1,)):
        ax.scatter(sgn * x[~miss], y[~miss], s=16, marker='o', color=RED, edgecolor='white', linewidth=0.4, zorder=4)
        ax.scatter(sgn * x[miss], y[miss], s=30, marker='X', color='black', edgecolor='white', linewidth=0.5, zorder=5)
    return int(miss.sum())
print('ML', np.round(P_ML, 4), '| Yong', P_YONG, '| analytical', np.round(P_AN, 4))

cache = os.path.join(HERE, 'Ni_ML_maps.npz')
if not os.path.exists(cache):                       # ML model output (needs TensorFlow), computed once
    import tensorflow as tf
    from tensorflow import keras
    model = keras.models.load_model('/blue/cjia1/yuzhang1/ARPES/work_data/model/Ni_Mn/model_4L_new.h5',
                                    custom_objects={'sin': tf.math.sin})

    def ml(kx, ky, hv, en=0.0):
        n = kx.size
        x = np.column_stack([kx.ravel(), ky.ravel(), P.kz_of(kx, ky, hv).ravel(), np.full(n, P_ML[0]),
                             np.full(n, P_ML[1]), (P_ML[2] - np.broadcast_to(en, kx.shape) / P_ML[0]).ravel()])
        return model.predict(x, batch_size=8192, verbose=0).reshape(kx.shape)
    d = {}
    for hv in P.FS_E:
        kx, ky, M = P.load_fs(hv); KX, KY = np.meshgrid(kx, ky, indexing='ij'); d[f'fs{hv}'] = ml(KX, KY, hv)
    for hv in P.EK_E:
        k, e, M = P.load_ek(hv); K, EN = np.meshgrid(k, e, indexing='ij'); d[f'ek{hv}'] = ml(K, np.ones_like(K), hv, EN)
    np.savez(cache, params=P_ML, **d)
ML = np.load(cache)
assert np.allclose(ML['params'], P_ML)

fig, fs, ek = P.layout(('ARPES', 'ML Fit', 'Peak Fit'))
for c, hv in enumerate(P.FS_E):
    kx, ky, M = P.load_fs(hv); KX, KY = np.meshgrid(kx, ky, indexing='ij')
    for r, Z in enumerate((M, ML[f'fs{hv}'], intensity(KX, KY, hv, 0.0, *P_AN))):
        P.draw(fs[r][c], kx, ky, Z, f'{hv}eV')
    for r, p in enumerate((P_ML, P_AN), 1):
        with np.errstate(invalid='ignore'):
            for b in both_bands(KX, KY, hv, *p):
                if np.nanmin(b) < 0 < np.nanmax(b):
                    fs[r][c].contour(kx, ky, b.T, levels=[0], colors=ORANGE, linewidths=1.0, zorder=3)
    pts = read_xlsx(os.path.join(DATA, f'kF_{hv}eV.xlsx'))                     # all kF points, on the ARPES row
    fs[0][c].scatter([x[0] for x in pts], [x[1] for x in pts], s=16, marker='o', color=RED, edgecolor='white',
                     linewidth=0.4, zorder=4)
for c, hv in enumerate(P.EK_E):
    k, e, M = P.load_ek(hv); K, EN = np.meshgrid(k, e, indexing='ij'); one = np.ones_like(K)
    for r, Z in enumerate((M, ML[f'ek{hv}'], intensity(K, one, hv, EN, *P_AN))):
        P.draw(ek[r][c], k, e, Z, f'{hv}eV')
    for r, p in enumerate((P_ML, P_AN), 1):
        with np.errstate(invalid='ignore'):
            for b in both_bands(K, one, hv, *p):
                if np.nanmin(b - EN) < 0 < np.nanmax(b - EN):
                    ek[r][c].contour(k, e, (b - EN).T, levels=[0], colors=ORANGE, linewidths=1.0, zorder=3)
    pts = read_xlsx(os.path.join(DATA, f'Ek_dispersion_{hv}eV.xlsx'))          # dispersion points (every 5th drawn)
    en = np.array([x[0] for x in pts])[::5]; kh = np.array([x[1] for x in pts])[::5]
    for sgn in (1, -1):
        ek[0][c].scatter(sgn * kh, en, s=16, marker='o', color=RED, edgecolor='white', linewidth=0.4, zorder=4)
P.finish(fig, fs, ek)
fig.savefig(os.path.join(HERE, 'Ni_comparison_3rows.svg')); fig.savefig(os.path.join(HERE, 'Ni_comparison_3rows.pdf'))
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], dpi=70)
print('figure saved')
