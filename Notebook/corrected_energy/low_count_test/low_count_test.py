"""
run_single_step.py  --step N

For a given STEP=N, loops over OFFSET in [0, 1, ..., N-1],
collects TB parameters, and writes results to a per-step CSV file.

Usage:
    python run_single_step.py --step 8
"""

import datetime
import csv
import os
import argparse


import sys
sys.path.append('/blue/cjia1/yuzhang1/ARPES')
import os
import numpy as np
import argparse
import tensorflow as tf
import time
from tqdm import tqdm
from tensorflow import keras
from matplotlib import pyplot as plt
from utils import *
import datetime

def predict_TB_paras(E,BZ,test_x,test_y,test_energy,ML_model,graph_dir):
    if not os.path.exists(graph_dir):
        os.makedirs(graph_dir)
    model=keras.models.load_model(ML_model,custom_objects={'sin': tf.math.sin})
    max_iter=1800
    metrics=optimize_WeightedLoss(
        test_x,
        test_y,
        test_energy,
        model,
        learning_rate=0.01,
        max_iter=max_iter,
        fixed_start=True,
        set_seed=True,
    )
    min_loss, min_loss_t1, min_loss_t2, min_loss_u = metrics[np.argmin(metrics[:, 0])]
    min_loss, min_loss_t1, min_loss_t2, min_loss_u = metrics[-1]
    t1=min_loss_t1
    t2_r=min_loss_t2
    u_r=min_loss_u
    print(f'min_loss:{min_loss}', t1,t2_r,u_r)
    header=['inner potential','t1','t2','u','loss','exp_data']
    best_paras=[[E,t1,t2_r,u_r,min_loss,BZ]]
    #df=pd.DataFrame(best_paras,columns=header)
    #file_exists = os.path.isfile(graph_dir+'/'+'predict_TBparas.csv')
    #df.to_csv(graph_dir+'/'+'predict_TBparas.csv', mode='a', index=False, header=not file_exists, encoding='utf-8')
    # plt.figure()
    # plt.plot(np.arange(0, max_iter), metrics[:, 1], alpha=0.9)
    # plt.xlabel("Number of Iterations")
    # plt.ylabel(r"${t_1}$")
    # plt.savefig(graph_dir+f"/t1_{E}_{BZ}.jpg")
    return t1,t2_r,u_r,min_loss

def optimize_WeightedLoss(
    test_x_sum,
    test_y_sum,
    test_energy_sum,
    model,
    learning_rate=0.01,
    max_iter=3000,
    fixed_start=False,
    set_seed=False,
    ):
    
    '''
    1.use gradient-based optimization to solve the inverse problem of 
    determining the unknown parameters from experiment data
    2.average the loss for different measurments
    '''

    if set_seed:
        np.random.seed(47)
        tf.random.set_seed(47)

    metrics = []
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=learning_rate,
    decay_steps=1000,
    decay_rate=0.9,
    staircase=True
    )
    opt = tf.optimizers.Adam(lr_schedule)
    #opt = tf.keras.optimizers.SGD(learning_rate=0.001)

    
    if fixed_start:
        t1 = tf.Variable(0.5, constraint=lambda t: tf.clip_by_value(t, 0.0, 1.2 ))
        t2 = tf.Variable(0.03, constraint=lambda t: tf.clip_by_value(t, 0.0, 0.2))
        u = tf.Variable(1.8, constraint=lambda t: tf.clip_by_value(t, 0.5, 2.5))
    else:
        t1 = tf.Variable(
            tf.random.uniform(shape=[1], minval=0.0, maxval=1.2), constraint=lambda t: tf.clip_by_value(t, 0.0, 1.2)
        )
        t2 = tf.Variable(
            tf.random.uniform(shape=[1], minval=0.0, maxval=0.2), constraint=lambda t: tf.clip_by_value(t, 0.0, 0.2)
        )
        u = tf.Variable(
            tf.random.uniform(shape=[1], minval=3, maxval=4), constraint=lambda t: tf.clip_by_value(t, 1.8, 4.5)
        )

    for i in range(max_iter):
        with tf.GradientTape() as tape:
            tape.watch(t1)
            tape.watch(t2)
            tape.watch(u)
            loss=0
            total_size=0
            for j in range(len(test_x_sum)):
                ones_vector = tf.ones(test_x_sum[j].shape[0])
                #print(ones_vector.shape)
                t1_vector = tf.expand_dims(t1 * ones_vector,axis=-1) # increase dimension
                t2_vector = tf.expand_dims(t2 * ones_vector,axis=-1)
                #print(t1_vector.shape)
                u_vector = tf.expand_dims(u * ones_vector,axis=-1)  
                test_energy_r=test_energy_sum[j]/t1
                u_vector=u_vector-test_energy_r

                # forward model
                #print(u_vector.shape)
                x_in = tf.concat((test_x_sum[j], t1_vector, t2_vector, u_vector), axis=1)
                #print(x_in.shape)

                y_pred = model(x_in)

                y_test = test_y_sum[j]
                
                lossj=correlation_loss(y_test, y_pred)
                loss += lossj*test_x_sum[j].shape[0]
                total_size += test_x_sum[j].shape[0]
            loss=loss/total_size

        gradients = tape.gradient(loss, [t1, t2, u])
        opt.apply_gradients(zip(gradients, [t1,t2,u]))
        
        # opt_t1.apply_gradients([(gradients[0], t1)])
        # opt_t2.apply_gradients([(gradients[1], t2)])
        # opt_u.apply_gradients([(gradients[2], u)])


        metrics.append([float(loss), float(t1), float(t2), float(u)])

    metrics = np.array(metrics)
    return metrics

def Cut_Boundary(p1s, p1_low, p1_high, p2s,p2_low, p2_high, M):
    
    if M.shape[0]!=p1s.shape[0]:
        M=M.T
    indices_p1=np.where((p1s>=p1_low)&(p1s<=p1_high))[0]
    p1s=p1s[indices_p1]
    #print(m.shape)
    indices_p2=np.where((p2s>=p2_low)&(p2s<=p2_high))[0]
    p2s=p2s[indices_p2]
    #print(n.shape)
    M=M[indices_p1[:,np.newaxis],indices_p2]
    #print(M.shape)
    return p1s, p2s, M

def load_raw(dir, axis1_file, axis2_file):
    axis1 = np.loadtxt(f"{dir}/{axis1_file}")
    axis2 = np.loadtxt(f"{dir}/{axis2_file}")
    M     = np.loadtxt(f"{dir}/FSdata.txt")
    if M.shape[0] != axis1.shape[0]:
        M = M.T
    return axis1, axis2, M


def apply_cut_and_step(axis, lo, hi, step=1, offset=0):
    idx = np.where((axis >= lo) & (axis <= hi))[0]
    idx = idx[offset::step]
    return idx, axis[idx]


def compute_kz(kx, ky, E, V):
    arg = 0.4 * (E - 4.4 + V) - kx**2 - ky**2
    return np.sqrt(arg)


def load_fs(dir, E, V, lattice,
            kx_low=-1, kx_high=1,
            ky_low=-1, ky_high=1,
            step_kx=1, step_ky=1,
            offset_kx=0, offset_ky=0):
    pi_over_a = np.pi / lattice
    n, m, M = load_raw(dir, 'columnlabel.txt', 'rowlabel.txt')
    n /= pi_over_a   # kx
    m /= pi_over_a   # ky

    idx_n, n = apply_cut_and_step(n, kx_low, kx_high, step_kx, offset_kx)
    idx_m, m = apply_cut_and_step(m, ky_low, ky_high, step_ky, offset_ky)
    M = M[np.ix_(idx_n, idx_m)]

    Kx, Ky = np.meshgrid(n, m, indexing='ij')
    Kz = compute_kz(Kx, Ky, E, V)

    test_x = np.column_stack([Kx.ravel(), Ky.ravel(), Kz.ravel()])
    test_y = M.ravel()
    return n, m, M, test_x, test_y


def load_band(dir, E, V, lattice,
              energy_low=-0.2, energy_high=0,
              momentum_low=-1, momentum_high=1,
              step_momentum=1, step_energy=1,
              offset_momentum=0, offset_energy=0,
              ky_fixed=1.0):
    pi_over_a = np.pi / lattice
    mom, eng, M = load_raw(dir, 'momentum.txt', 'energy.txt')
    mom /= pi_over_a
    # energy.txt is already E-E_F in eV; do NOT rescale it by pi/a

    idx_m, mom = apply_cut_and_step(mom, momentum_low, momentum_high, step_momentum, offset_momentum)
    idx_e, eng = apply_cut_and_step(eng, energy_low,   energy_high,   step_energy, offset_energy)
    M = M[np.ix_(idx_m, idx_e)]

    Kx_grid, E_grid = np.meshgrid(mom, eng, indexing='ij')   # (Nmom, Neng)
    Kz_grid = compute_kz(Kx_grid, ky_fixed, E, V)

    N = Kx_grid.size
    test_x      = np.column_stack([Kx_grid.ravel(),
                                   np.full(N, ky_fixed),
                                   Kz_grid.ravel()])
    test_y      = M.ravel()
    test_energy = E_grid.ravel()
    return mom, eng, M, test_x, test_y, test_energy


def load_arpes_data(mode, dir, E, V, lattice,
                    cut_ranges=None,
                    step=(1, 1),
                    offset=(0, 0),
                    **kwargs):

    cut_ranges = cut_ranges or {}
    s1, s2 = step
    o1, o2 = offset

    if mode == 'FS':
        kx_range = cut_ranges.get('kx', (-np.inf, np.inf))
        ky_range = cut_ranges.get('ky', (-np.inf, np.inf))
        return load_fs(dir, E, V, lattice,
                       kx_low=kx_range[0], kx_high=kx_range[1],
                       ky_low=ky_range[0], ky_high=ky_range[1],
                       step_kx=s1, step_ky=s2,
                       offset_kx=o1, offset_ky=o2, **kwargs)

    elif mode == 'band':
        e_range = cut_ranges.get('energy',   (-np.inf, np.inf))
        m_range = cut_ranges.get('momentum', (-np.inf, np.inf))
        return load_band(dir, E, V, lattice,
                         energy_low=e_range[0],   energy_high=e_range[1],
                         momentum_low=m_range[0], momentum_high=m_range[1],
                         step_momentum=s1, step_energy=s2,
                         offset_momentum=o1, offset_energy=o2, **kwargs)


def load_Ni_ExpData2(V, Exp_data_dir, STEP, OFFSET_x, OFFSET_y):
    test_x = []
    test_y = []
    test_energy = []
    data_size = []

    lattice = 3.86
    
    ######## Load Band ########
    for E in [150, 80]:
        band_dir = f"{Exp_data_dir}/{E}eV_XtoM"
        mom, eng, M, tx, ty, te = load_arpes_data(
            mode='band',
            dir=band_dir,
            E=E, V=V, lattice=lattice,
            cut_ranges={'energy': (-0.10, 0), 'momentum': (0, 1)},
            step=(STEP, STEP),
            offset=(OFFSET_x, OFFSET_y)
        )

        te = te.astype(np.float32)

        test_x.append(tx)
        test_y.append(ty)
        test_energy.append(te.reshape(-1, 1))
        data_size.append(te.shape[0])

    ######## Load Fermi Surface (center) ########
    E = 90
    FS_dir = f"{Exp_data_dir}/{E}eV_1st"

    kx, ky, M, tx, ty = load_arpes_data(
        mode='FS',
        dir=FS_dir,
        E=E, V=V, lattice=lattice,
        cut_ranges={'kx': (0, 1), 'ky': (0, 1)},
        step=(STEP, STEP),
        offset=(OFFSET_x, OFFSET_y)
    )

    te = np.zeros((ty.shape[0],), dtype=np.float32)

    test_x.append(tx)
    test_y.append(ty)
    test_energy.append(te.reshape(-1, 1))
    data_size.append(te.shape[0])

    ######## Load Fermi Surface (left half BZ) ########
    for E in [75, 80, 150, 155]:
        FS_dir = f"{Exp_data_dir}/{E}eV_1st"

        kx, ky, M, tx, ty = load_arpes_data(
            mode='FS',
            dir=FS_dir,
            E=E, V=V, lattice=lattice,
            cut_ranges={'kx': (-1, 0), 'ky': (0, 1)},
            step=(STEP, STEP),
            offset=(OFFSET_x, OFFSET_y)
        )

        te = np.zeros((ty.shape[0],), dtype=np.float32)

        test_x.append(tx)
        test_y.append(ty)
        test_energy.append(te.reshape(-1, 1))
        data_size.append(te.shape[0])

    return test_x, test_y, test_energy, data_size


# ── paths ─────────────────────────────────────────────────────────────────────
Exp_data_dir  = '/blue/cjia1/yuzhang1/ARPES/work_data/data/NdNiO3'
trained_model = '/blue/cjia1/yuzhang1/ARPES/work_data/model/Ni_Mn/model_4L_new.h5'
graph_dir     = './graph'
output_dir    = './per_step'

V = 12

# ── argument ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--step', type=int, required=True, help='STEP value')
args = parser.parse_args()
STEP = args.step

offset_list = list(range(STEP))   # 0, 1, ..., STEP-1

print(f"STEP={STEP}  offsets={offset_list}")

# ── compute ───────────────────────────────────────────────────────────────────
rows = []
for OFFSET_x in offset_list:
    for OFFSET_y in offset_list:
        print(f"  OFFSET={OFFSET_x},{OFFSET_y}  loading data...")
        test_x, test_y, test_energy, data_size = load_Ni_ExpData2(
            V, Exp_data_dir, STEP, OFFSET_x, OFFSET_y
        )
        print(f"  data_size={data_size}")

        t1, t2_over_t1, u_over_t1, min_loss= predict_TB_paras(
            '2nd155',
            'Ek+FS',
            test_x,
            test_y,
            test_energy,
            ML_model=trained_model,
            graph_dir=graph_dir
        )
        print(f"  t1={t1:.4f}  t2/t1={t2_over_t1:.4f}  u/t1={u_over_t1:.4f}")

        rows.append({
            'STEP':        STEP,
            'OFFSET_x':      OFFSET_x,
            'OFFSET_y':      OFFSET_y,
            't1':          t1,
            't2_over_t1':  t2_over_t1,
            'u_over_t1':   u_over_t1,
            'min_loss':     min_loss,
        })

# ── write per-step CSV ────────────────────────────────────────────────────────
os.makedirs(output_dir, exist_ok=True)
csv_path = os.path.join(output_dir, f'step_{STEP:03d}.csv')

fieldnames = ['STEP', 'OFFSET_x', 'OFFSET_y', 't1', 't2_over_t1', 'u_over_t1','min_loss']
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved: {csv_path}")
print("Finished at:", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))