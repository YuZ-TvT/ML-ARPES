"""
collect_and_plot.py
Reads all per-step CSV files, merges them, and produces publication-quality plots.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
import os

# ── style ─────────────────────────────────────────────────────────────────────
mpl.rcParams.update({
    'font.family':        'serif',
    'font.serif':         ['DejaVu Serif'],
    'font.size':          12,
    'axes.labelsize':     13,
    'axes.titlesize':     13,
    'axes.linewidth':     1.2,
    'xtick.labelsize':    11,
    'ytick.labelsize':    11,
    'xtick.direction':    'in',
    'ytick.direction':    'in',
    'xtick.major.size':   4,
    'ytick.major.size':   4,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'xtick.minor.size':   2,
    'ytick.minor.size':   2,
    'xtick.top':          True,
    'ytick.right':        True,
    'legend.fontsize':    10,
    'legend.frameon':     True,
    'legend.framealpha':  0.8,
    'legend.edgecolor':   '0.8',
    'figure.dpi':         150,
    'savefig.dpi':        300,
    'savefig.bbox':       'tight',
})

# ── paths ─────────────────────────────────────────────────────────────────────
output_dir = './per_step'
plot_dir   = './'
# step_list  = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12,16]
step_list  = [1,2,3,4,5,6,7,8,9,10,11]

# ── load CSVs ─────────────────────────────────────────────────────────────────
dfs = []
for step in step_list:
    path = os.path.join(output_dir, f'step_{step:03d}.csv')
    if not os.path.exists(path):
        print(f"WARNING: missing {path}, skipping STEP={step}")
        continue
    dfs.append(pd.read_csv(path))

df = pd.concat(dfs, ignore_index=True)

merged_path = os.path.join(plot_dir, 'results_all.csv')
df.to_csv(merged_path, index=False)
print(f"Merged CSV saved: {merged_path}")

# ── statistics ────────────────────────────────────────────────────────────────
stats = (df.groupby('STEP')
           .agg(
               t1_mean =('t1',         'mean'),
               t1_min  =('t1',         'min'),
               t1_max  =('t1',         'max'),
               t2_mean =('t2_over_t1', 'mean'),
               t2_min  =('t2_over_t1', 'min'),
               t2_max  =('t2_over_t1', 'max'),
               u_mean  =('u_over_t1',  'mean'),
               u_min   =('u_over_t1',  'min'),
               u_max   =('u_over_t1',  'max'),
           )
           .reindex(step_list)
           .dropna())

x = stats.index.to_numpy()

def errorbars(mean, lo, hi):
    return np.vstack([mean - lo, hi - mean])

# ── color palette (colorblind-friendly) ───────────────────────────────────────
C = ['#2166ac', '#d6604d', '#1a9641']   # blue, red, green

import re

datasize_map = {}

for step in step_list:
    out_path = os.path.join('./logs', f'step_{step:d}.out')

    if not os.path.exists(out_path):
        print(f"WARNING: missing {out_path}")
        continue

    with open(out_path, 'r') as f:
        text = f.read()

    m = re.search(r'data_size=\[(.*?)\]', text)

    if m:
        nums = [int(x.strip()) for x in m.group(1).split(',')]
        datasize_map[step] = sum(nums)

    else:
        print(f"WARNING: no data_size found in {out_path}")
x = np.array([datasize_map[s] for s in stats.index])

print(x)

# ── figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

configs = [
    (axes[0], 't1_mean', 't1_min', 't1_max', r'$t_1$ (eV)',
     r'$t_1$',  C[0]),
    (axes[1], 't2_mean', 't2_min', 't2_max', r'$t_2 / t_1$',
     r'$t_2/t_1$', C[1]),
    (axes[2], 'u_mean',  'u_min',  'u_max',  r'$\mu / t_1$',
     r'$\mu/t_1$',   C[2]),
]

for ax, col_mean, col_min, col_max, ylabel, label, color in configs:
    mean = stats[col_mean].to_numpy()
    lo   = stats[col_min].to_numpy()
    hi   = stats[col_max].to_numpy()
    eb   = errorbars(mean, lo, hi)

    # shaded band between min and max
    ax.fill_between(x, lo, hi, alpha=0.15, color=color, linewidth=0)

    # error bar line
    ax.errorbar(x, mean, yerr=eb,
                fmt='o-',
                color=color,
                markerfacecolor='white',
                markeredgecolor=color,
                markeredgewidth=1.8,
                markersize=6,
                capsize=4,
                capthick=1.5,
                elinewidth=1.2,
                linewidth=1.5,
                label=label,
                zorder=3)
    ax.set_xlabel("Data size", fontsize=16)
    ax.set_xscale('log')
    ax.set_ylabel(ylabel, labelpad=6, fontsize=16)
    ax.xaxis.set_major_locator(mpl.ticker.LogLocator(base=10))
    ax.xaxis.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2,10)*0.1))
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.tick_params(axis='both', which='major', labelsize=14)

    # subtle horizontal reference line at the last (most-converged) value
    ax.axhline(mean[0], color=color, linewidth=0.8,
               linestyle='--', alpha=0.5, zorder=1)

    ax.legend(loc='best', handlelength=1.5, fontsize=14)

plt.tight_layout()
plot_path = os.path.join(plot_dir, 'fig.svg')
plt.savefig(plot_path)
plt.savefig(os.path.join(plot_dir, 'fig.pdf'))
plt.show()
print(f"Figure saved: {plot_path}")