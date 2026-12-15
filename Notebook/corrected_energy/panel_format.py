"""Composite figure format: left 2x5 Fermi surfaces, right 2x2 E-k cuts, top row ARPES, bottom row model.
(Blues maps, #000080 photon-energy labels.)  No TensorFlow dependency."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec

NAVY = '#000080'
RAW_NI = '/blue/cjia1/yuzhang1/ARPES/work_data/data/NdNiO3'
A_NI = 3.86
FS_E = [75, 80, 90, 150, 155]
EK_E = [80, 150]
V = 12
FS_TICK = 15; FS_LAB = 17


def kz_of(kx, ky, hv):
    return np.sqrt(0.4 * (hv - 4.4 + V) - kx**2 - ky**2)


def _load(d, f1, f2):
    a1 = np.loadtxt(f'{d}/{f1}'); a2 = np.loadtxt(f'{d}/{f2}'); M = np.loadtxt(f'{d}/FSdata.txt')
    if M.shape[0] != a1.shape[0]:
        M = M.T
    return a1, a2, M


def load_fs(hv):
    """kx, ky (pi/a) inside the first BZ and M[kx, ky]"""
    kx, ky, M = _load(f'{RAW_NI}/{hv}eV_1st', 'columnlabel.txt', 'rowlabel.txt')
    kx = kx / (np.pi / A_NI); ky = ky / (np.pi / A_NI)
    ix = (kx >= -1) & (kx <= 1); iy = (ky >= -1) & (ky <= 1)
    return kx[ix], ky[iy], M[np.ix_(ix, iy)]


def load_ek(hv, e_low=-0.2):
    """k (pi/a), E-E_F (true eV) and M[k, E]"""
    k, e, M = _load(f'{RAW_NI}/{hv}eV_XtoM', 'momentum.txt', 'energy.txt')
    k = k / (np.pi / A_NI)
    ik = (k >= -1) & (k <= 1); ie = (e >= e_low - 1e-9) & (e <= 1e-9)
    return k[ik], e[ie], M[np.ix_(ik, ie)]


def layout(row_labels=('ARPES', 'ML Fit')):
    n = len(row_labels)                                  # any number of rows (first row ARPES, then models)
    h = 0.705 + 1.8925 * n + 0.1325 * (n - 1)            # same panel size as the 2-row figure (4.7 in high)
    bottom, top = 0.705 / h, 1 - 0.2115 / h
    fig = plt.figure(figsize=(16.6, h))
    gl = GridSpec(n, 5, left=0.065, right=0.625, bottom=bottom, top=top, wspace=0.05, hspace=0.07)
    gr = GridSpec(n, 2, left=0.695, right=0.985, bottom=bottom, top=top, wspace=0.05, hspace=0.07)
    fs = [[fig.add_subplot(gl[r, c]) for c in range(5)] for r in range(n)]
    ek = [[fig.add_subplot(gr[r, c]) for c in range(2)] for r in range(n)]
    for r, lab in enumerate(row_labels):
        bb = fs[r][0].get_position()
        fig.text(0.012, (bb.y0 + bb.y1) / 2, lab, rotation=90, va='center', ha='center', fontsize=FS_LAB + 2)
    return fig, fs, ek


def draw(ax, a1, a2, M, text):
    im = ax.imshow(M.T, cmap='Blues', vmin=np.nanmin(M), vmax=np.nanmax(M), origin='lower', aspect='auto',
                   extent=[a1[0], a1[-1], a2[0], a2[-1]], interpolation='nearest')
    ax.set_xlim(a1[0], a1[-1]); ax.set_ylim(a2[0], a2[-1])
    ax.text(0.96, 0.84, text, color=NAVY, fontsize=FS_TICK - 1, ha='right', va='bottom', transform=ax.transAxes)
    return im


def finish(fig, fs, ek, ek_xlabel=r'$k_y(\pi/a)$', colorbar=True):
    n = len(fs); last = n - 1
    for r in range(n):
        for c in range(5):
            ax = fs[r][c]
            ax.set_xticks([-1, 0, 1] if r == last else []); ax.set_yticks([-1, 0, 1] if c == 0 else [])
            ax.tick_params(labelsize=FS_TICK, length=3)
            if r == last:
                ax.set_xlabel(r'$k_x(\pi/a)$', fontsize=FS_LAB, labelpad=1)
            if c == 0:
                ax.set_ylabel(r'$k_y(\pi/a)$', fontsize=FS_LAB, labelpad=0)
        for c in range(2):
            ax = ek[r][c]
            ax.set_xticks([-1, 0, 1] if r == last else [])
            ax.set_yticks([0, -0.05, -0.1, -0.15] if c == 0 else [])
            if c == 0:
                ax.set_yticklabels(['0', '-0.05', '-0.1', '-0.15'])
                ax.set_ylabel(r'$E-E_F$', fontsize=FS_LAB, labelpad=1)
            ax.tick_params(labelsize=FS_TICK, length=3)
            if r == last:
                ax.set_xlabel(ek_xlabel, fontsize=FS_LAB, labelpad=1)
    # avoid the "1-1" collisions of neighbouring panels
    fig.canvas.draw()
    for ax in fs[last] + ek[last]:
        lab = ax.get_xticklabels()
        lab[0].set_ha('left'); lab[-1].set_ha('right')
    for r in range(n):                      # FS rows: keep the +-1 labels inside their own panel
        lab = fs[r][0].get_yticklabels()
        lab[0].set_va('bottom'); lab[-1].set_va('top')
    if colorbar:
        ax = ek[last][1]
        cax = ax.inset_axes([0.75, 0.04, 0.07, 0.42])
        cax.imshow(np.linspace(0, 1, 64)[::-1, None], cmap='Blues', aspect='auto', extent=[0, 1, 0, 1])
        cax.set_xticks([]); cax.set_yticks([])
        ax.text(0.84, 0.46, 'Max', transform=ax.transAxes, fontsize=FS_TICK - 2, va='top', ha='left')
        ax.text(0.84, 0.04, '0', transform=ax.transAxes, fontsize=FS_TICK - 2, va='bottom', ha='left')
