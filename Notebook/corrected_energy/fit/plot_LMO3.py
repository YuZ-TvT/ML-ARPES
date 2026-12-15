"""LMO3 composite figure drawn by script (same layout as NNO3 / the hand-assembled LMO3.svg):
  a  Fermi surfaces 82/88/120/150 eV, ARPES (top) vs model (bottom)
  b  E-k cut at 82 eV: ARPES (left) and ML model (right)
  c  weighted loss landscape in the (t1, t2/t1) plane
Parameters: corrected-energy fit with the paper configuration (fit_results_Mn_m145.csv).
Writes LMO3_script.{svg,pdf}  (row 2 of a = TB spectral intensity, as in LMO3.svg)
   and LMO3_script_ML.{svg,pdf} (row 2 of a = ML model output).  Does not touch LMO3.svg."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd
import panel_format as P
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec

RAW = '/blue/cjia1/yuzhang1/ARPES/work_data/data/Manganites'
A_MN = 3.905; V = 12
FS_E = [82, 88, 120, 150]
df = pd.read_csv(os.path.join(HERE, 'fit_results_Mn_m145.csv')).set_index('material')
t1, t2_r, u_r = [float(df.loc['Mn', k]) for k in ('t1', 't2_over_t1', 'u_over_t1')]


def load_fs(hv):
    """full (uncut) map as in plot_Mn.ipynb: kx from rowlabel, ky from columnlabel, M[kx, ky]"""
    d = f'{RAW}/{hv}eV'
    ky = np.loadtxt(f'{d}/columnlabel.txt') / (np.pi / A_MN); kx = np.loadtxt(f'{d}/rowlabel.txt') / (np.pi / A_MN)
    M = np.loadtxt(f'{d}/FSdata.txt')
    if M.shape[0] != ky.shape[0]:
        M = M.T
    if hv == 82:
        kx = kx + 0.1
    return kx, ky, M.T


def load_ek():
    d = f'{RAW}/Ek_82eV'
    e = np.loadtxt(f'{d}/energy.txt'); k = np.loadtxt(f'{d}/momentum.txt') / (np.pi / A_MN); M = np.loadtxt(f'{d}/FSdata.txt')
    if M.shape[0] != k.shape[0]:
        M = M.T
    ik = (k >= -1.45) & (k <= 0.55); ie = (e >= -0.1) & (e <= 0)
    return -k[ik] - 1.95, e[ie], M[np.ix_(ik, ie)]


def tb(kx, ky, kz0, t1, t2, u):
    M = 0
    for k in range(51):
        zk = kz0 + 0.004 * (k - 25)
        cx, cy, cz = np.cos(np.pi * kx), np.cos(np.pi * ky), np.cos(np.pi * zk)
        a = -t1 * (cx + cy + 4 * cz) / 2 - 2 * t2 * (cx * cy - 2 * cx * cz - 2 * cy * cz) + u
        d = -t1 * (3 * cx + 3 * cy) / 2 - 2 * t2 * (-3 * cx * cy) + u
        b = -t1 * np.sqrt(3) * (cy - cx) / 2 - 2 * t2 * np.sqrt(3) * (cx * cz - cy * cz)
        r = np.sqrt((a - d)**2 + 4 * b**2) / 2
        for p in ((a + d) / 2 - r, (a + d) / 2 + r):
            M = M + 1 / (p**2 + 0.1**2) / ((zk - kz0)**2 + 0.1**2)
    return M


cache = os.path.join(HERE, 'LMO3_ML_maps.npz')
if not os.path.exists(cache):                      # ML model output (needs TensorFlow), computed once
    import tensorflow as tf
    from tensorflow import keras
    model = keras.models.load_model('/blue/cjia1/yuzhang1/ARPES/work_data/model/Ni_Mn/model_4L_new.h5',
                                    custom_objects={'sin': tf.math.sin})

    def ml(kx, ky, hv, en=0.0):
        n = kx.size
        x = np.column_stack([kx.ravel(), ky.ravel(), P.kz_of(kx, ky, hv).ravel(), np.full(n, t1), np.full(n, t2_r),
                             (u_r - np.broadcast_to(en, kx.shape) / t1).ravel()])
        return model.predict(x, batch_size=8192, verbose=0).reshape(kx.shape)
    d = {}
    for hv in FS_E:
        kx, ky, M = load_fs(hv); KX, KY = np.meshgrid(kx, ky, indexing='ij'); d[f'fs{hv}'] = ml(KX, KY, hv)
    k, e, M = load_ek(); K, EN = np.meshgrid(k, e, indexing='ij')
    d['ek82'] = ml(K, np.ones_like(K), 82, EN)
    np.savez(cache, params=[t1, t2_r, u_r], **d)
ML = np.load(cache)
assert np.allclose(ML['params'], [t1, t2_r, u_r])

TICK = 11; LAB = 13; TXT = 11
plt.rcParams.update({'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
FIG_W, FIG_H = 345 / 25.4, 142 / 25.4


def panel(ax, a1, a2, M, text, tpos=(0.96, 0.86)):
    ax.imshow(M.T, cmap='Blues', vmin=np.nanmin(M), vmax=np.nanmax(M), origin='lower', aspect='auto',
              extent=[a1[0], a1[-1], a2[0], a2[-1]], interpolation='nearest')
    ax.text(tpos[0], tpos[1], text, color=P.NAVY, fontsize=TXT, ha='right', va='bottom', transform=ax.transAxes)


def make(model_row, fname):
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    maps = [load_fs(hv) for hv in FS_E]
    spans = [abs(m[0][-1] - m[0][0]) for m in maps]; kyspan = max(abs(m[1][-1] - m[1][0]) for m in maps)
    # a: panel widths proportional to the kx range, row height chosen so that kx and ky have the same scale
    left, right_max, top, hgap, gap_in = 0.050, 0.545, 0.935, 0.035, 0.22
    n = len(spans)
    scale_w = ((right_max - left) * FIG_W - gap_in * (n - 1)) / sum(spans)     # inch per (pi/a), width-limited
    scale_h = 0.255 * FIG_H / kyspan                                            # height-limited (row = 25.5 % of figure)
    scale = min(scale_w, scale_h)
    row_h = scale * kyspan / FIG_H
    right = right_max                                   # spread the panels over the full width (as in LMO3.svg)
    gap_in = max(gap_in, ((right - left) * FIG_W - scale * sum(spans)) / (n - 1))
    bottom = top - 2 * row_h - hgap
    ga = GridSpec(2, 4, left=left, right=right, bottom=bottom, top=top,
                  wspace=gap_in / (scale * np.mean(spans)), hspace=hgap / row_h, width_ratios=spans)
    fs_axes = []
    for c, (hv, (kx, ky, M)) in enumerate(zip(FS_E, maps)):
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        Z2 = ML[f'fs{hv}'] if model_row == 'ML' else tb(KX, KY, P.kz_of(KX, KY, hv), t1, t2_r * t1, u_r * t1)
        for r, Z in enumerate((M, Z2)):
            ax = fig.add_subplot(ga[r, c]); panel(ax, kx, ky, Z, f'{hv}eV'); fs_axes.append((r, c, ax))
            ax.set_xticks([t for t in (-3, -2, -1, 0) if min(kx[0], kx[-1]) <= t <= max(kx[0], kx[-1])] if r == 1 else [])
            ax.set_yticks([-1, 0, 1] if c == 0 else []); ax.tick_params(labelsize=TICK)
            if c == 0:
                ax.set_ylabel(r'$k_y(\pi/a)$', fontsize=LAB, labelpad=0)
            if r == 1:
                ax.set_xlabel(r'$k_x(\pi/a)$', fontsize=LAB, labelpad=1)
    # b: E-k cut, ARPES | ML
    b_top = bottom - 0.165; b_bot = 0.125
    assert b_top - b_bot > 0.05, (b_top, b_bot)
    gb = GridSpec(1, 2, left=left, right=right, bottom=b_bot, top=b_top, wspace=0.06)
    k, e, M = load_ek()
    for i, Z in enumerate((M, ML['ek82'])):
        ax = fig.add_subplot(gb[0, i]); panel(ax, k, e, Z, '82eV', tpos=(0.98, 0.62))
        ax.set_xticks([-1, -2]); ax.set_yticks([0, -0.1] if i == 0 else [])
        if i == 0:
            ax.set_yticklabels(['0', '-0.1']); ax.set_ylabel(r'$E-E_F$', fontsize=LAB, labelpad=0)
        ax.tick_params(labelsize=TICK); ax.set_xlabel(r'$k_y(\pi/a)$', fontsize=LAB, labelpad=1)
    # c: loss landscape
    z = np.load(os.path.join(os.path.dirname(HERE), 'losslandscape', 'landscape_m145.npz'))
    ds = z['Datasize']; loss = sum(d_ * l for d_, l in zip(ds, z['loss_all'])) / ds.sum()
    t1s, t2s = z['t1s'], z['t2_rs']
    mi = np.unravel_index(np.argmin(loss), loss.shape)
    ax = fig.add_axes([0.640, 0.125, 0.300, 0.81]); ax.set_box_aspect(1)
    im = ax.imshow(loss.T, cmap='plasma_r', origin='lower', vmin=0.35, vmax=0.5, aspect='auto')
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.045, ticks=[0.35, 0.40, 0.45, 0.50]); cb.ax.tick_params(labelsize=TICK + 3)
    mr = lambda v, a: (v - a.min()) / (a.max() - a.min()) * (len(a) - 1)
    ax.scatter([mr(t1, t1s)], [mr(t2_r, t2s)], marker='o', color='red', s=70, edgecolor='black', label='ML Fit', zorder=3)
    ax.scatter([mi[0]], [mi[1]], marker='o', color='yellow', s=70, edgecolor='black', label='Lowest Loss', zorder=3)
    ax.contour(loss.T, levels=[0.4, 0.45], colors='gray', alpha=0.5)
    ax.set_xticks([mr(v, t1s) for v in [0, 0.4, 0.8, 1.2]], [0, 0.4, 0.8, 1.2], fontsize=TICK + 3)
    ax.set_yticks([mr(v, t2s) for v in [0, 0.05, 0.1, 0.15, 0.2]], [0, 0.05, 0.1, 0.15, 0.2], fontsize=TICK + 3)
    ax.legend(fontsize=TICK + 2, loc='upper right')
    ax.set_xlabel('$t_1$ (eV)', fontsize=LAB + 3); ax.set_ylabel(r'$t_2/t_1$', fontsize=LAB + 3)
    fig.canvas.draw()
    for lab, x, y in (('a', 0.004, 0.945), ('b', 0.004, b_top + 0.015), ('c', 0.575, 0.945)):
        fig.text(x, y, lab, fontsize=17, fontweight='bold', va='bottom', ha='left')
    fig.savefig(os.path.join(HERE, fname + '.svg')); fig.savefig(os.path.join(HERE, fname + '.pdf')); plt.close(fig)
    print(fname, 'saved; ML fit', round(t1, 4), round(t2_r, 4), round(u_r, 4), '| lowest loss on grid',
          round(float(t1s[mi[0]]), 3), round(float(t2s[mi[1]]), 3), round(float(loss[mi]), 4))


make('TB', 'LMO3_script')
make('ML', 'LMO3_script_ML')
