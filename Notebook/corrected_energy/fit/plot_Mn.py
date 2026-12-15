"""Mn figures with the corrected-energy fit: Mn_Ek2 (exp vs ML) and Mn_FS_full (exp vs TB).
Layout / style copied from plot_Mn.ipynb (cells 8 and 4)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
import common as C
from utils import Get_Band, Get_FS, Reshape_M, map_range, Spectral_Intensity

# usage: plot_Mn.py [m145]   (default: E-k momentum window -0.45..0.55; m145: -1.45..0.55)
WIDE = len(sys.argv) > 1 and sys.argv[1] == 'm145'
MOM_LOW = -1.45 if WIDE else -0.45
TAG = '_m145' if WIDE else ''
df = pd.read_csv(os.path.join(HERE, 'fit_results_Mn_m145.csv' if WIDE else 'fit_results.csv')).set_index('material')
t1, t2_r, u_r = [float(df.loc['Mn', k]) for k in ('t1', 't2_over_t1', 'u_over_t1')]
print('Mn parameters used:', t1, t2_r, u_r)
V = 12; lattice = 3.905
Exp_data_dir = f'{C.ROOT}/data/Manganites'


def Plot_FS(ax, kx, ky, M, xlabel, ylabel, text):
    M_T = M.T
    ax.imshow(M_T, cmap='Blues', vmin=np.min(M_T), vmax=np.max(M_T), origin='lower')
    if xlabel != False:
        ax.set_xlabel(r"${k_x}(\pi/a)$", fontsize=26)
        ax.set_xticks([map_range(i, kx[0], kx[-1], 0, M.shape[0] - 1) for i in xlabel], xlabel, fontsize=24)
    else:
        ax.set_xticks([])
    if ylabel != False:
        ax.set_ylabel(r"${k_y}(\pi/a)$", fontsize=26)
        ax.set_yticks([map_range(i, ky[0], ky[-1], 0, M.shape[1] - 1) for i in ylabel], ylabel, fontsize=24)
    else:
        ax.set_yticks([])
    ax.text(0.95, 0.85, f'{text}', color="#000080", fontsize=26, ha="right", va="bottom", transform=ax.transAxes)


def Plot_Band(ax, momentum, energy, M, xlabel, ylabel, text):
    M_T = M.T
    ax.imshow(M_T, cmap='Blues', vmin=np.min(M_T), vmax=np.max(M_T), origin='lower')
    if xlabel != False:
        ax.set_xlabel(r"${k_y}(\pi/a)$", fontsize=24)
        ax.set_xticks([map_range(i, momentum[0], momentum[-1], 0, M.shape[0] - 1) for i in xlabel], xlabel, fontsize=22)
    else:
        ax.set_xticks([])
    if ylabel != False:
        ax.set_ylabel(r'$E-{E_F}$', fontsize=24)
        ax.set_yticks([map_range(i, energy[0], energy[-1], 0, M.shape[1] - 1) for i in ylabel], ylabel, fontsize=22)
    else:
        ax.set_yticks([])
    ax.set_aspect(0.9)
    ax.text(0.95, 0.65, f'{text}', color="#000080", fontsize=24, ha="right", va="bottom", transform=ax.transAxes)


# ---------------- Mn_Ek2: experiment vs ML model ----------------
E = 82
fig = plt.figure(figsize=(16 if WIDE else 10, 6))
gs = GridSpec(1, 2, width_ratios=[2, 2], wspace=0.1, left=0.08, right=0.95, bottom=0.15, top=0.9)
axes = [fig.add_subplot(gs[0, i]) for i in range(2)]
momentum, energy, M, _, _, _ = Get_Band(Exp_data_dir + '/Ek_82eV', E, V, lattice, Cut=True, energy_low=-0.1,
                                        energy_high=0, momentum_low=MOM_LOW, momentum_high=0.55)
momentum = -momentum - 1.95
x = []
for i in range(momentum.shape[0]):
    for j in range(energy.shape[0]):
        kx = 1.0; ky = momentum[i]
        z0 = np.sqrt(0.4 * (E - 4.4 + V) - kx**2 - ky**2)
        x.append([ky, kx, z0, t1, t2_r, u_r - energy[j] / t1])
model = keras.models.load_model(C.MODEL, custom_objects={'sin': tf.math.sin})
M_ML = Reshape_M(momentum, energy, model.predict(np.array(x)))
Plot_Band(axes[0], momentum, energy, M, [-2, -1] if WIDE else [-2], [0, -0.1], '82eV')
Plot_Band(axes[1], momentum, energy, M_ML, [-2, -1] if WIDE else [-2], False, '82eV')
plt.savefig(os.path.join(HERE, f'Mn_Ek2{TAG}.svg')); plt.savefig(os.path.join(HERE, f'Mn_Ek2{TAG}.pdf'))
plt.close()

# ---------------- Mn_FS_full: experiment vs TB ----------------
width_ratios = [2, 2.08, 2.2, 2.4]; total_width = sum(width_ratios)
fig = plt.figure(figsize=(15, 8)); axes = []
height = 0.4; bottom_positions = [0.5, 0.05]; left_margin = 0.05; right_margin = 0.08; gap = 0.03
total_plot_width = 1 - left_margin - right_margin - gap * (len(width_ratios) - 1)
for row in range(2):
    row_axes = []; left = left_margin
    for w in width_ratios:
        width = (w / total_width) * total_plot_width
        row_axes.append(fig.add_axes([left, bottom_positions[row], width, height])); left += width + gap
    axes.append(row_axes)
Es = [82, 88, 120, 150]; high = [-1, -1, -0.5, 0]
t2 = t2_r * t1; u = u_r * t1
for i in range(len(Es)):
    FS_dir = Exp_data_dir + f'/{Es[i]}eV'
    ky, kx, M, _, _ = Get_FS(FS_dir, Es[i], V, lattice, False, kx_low=-1, kx_high=1, ky_low=-3, ky_high=high[i])
    if Es[i] == 82:
        kx = kx + 0.1
    M = M.T
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    KZ = np.sqrt(0.4 * (Es[i] - 4.4 + V) - KX**2 - KY**2)
    M_TB = Spectral_Intensity(KX, KY, KZ, t1, t2, u)
    ylabel = [-1, 0, 1] if i == 0 else False
    Plot_FS(axes[0][i], kx, ky, M, False, ylabel, f'{Es[i]}eV')
    Plot_FS(axes[1][i], kx, ky, M_TB, [-3, -2, -1], ylabel, f'{Es[i]}eV')
plt.savefig(os.path.join(HERE, f'Mn_FS_full{TAG}.svg')); plt.savefig(os.path.join(HERE, f'Mn_FS_full{TAG}.pdf'))
print('figures saved')
