"""Shared loaders / optimiser for the corrected-energy recalculation.
Uses utils.Get_Band with the energy axis in true eV (no pi/a rescaling)."""
import sys, os
sys.path.append('/blue/cjia1/yuzhang1/ARPES')
import numpy as np
import tensorflow as tf
from utils import Get_Band, Get_FS, correlation_loss

ROOT = '/blue/cjia1/yuzhang1/ARPES/work_data'
MODEL = f'{ROOT}/model/Ni_Mn/model_4L_new.h5'
V = 12

# guard: make sure utils.Get_Band no longer rescales the energy axis
_m, _e, *_ = Get_Band(f'{ROOT}/data/NdNiO3/80eV_XtoM', 80, V, 3.86, True,
                      energy_low=-0.1, energy_high=0, momentum_low=0, momentum_high=0.05)
assert abs(_e.min() + 0.1) < 1e-6, f'utils.Get_Band still rescales energy (min={_e.min()})'


def load_Mn(V=V, Exp_data_dir=f'{ROOT}/data/Manganites', momentum_low=-0.45):
    """same as load_Mn_Exp_Data2 in predict_TBparas.ipynb; returns also grid shapes"""
    test_x, test_y, test_energy, sizes = [], [], [], []
    lattice = 3.905
    E = [82, 88, 120, 150]; ky_highs = [-1, -1, -0.5, 0]
    for l in range(len(E)):
        FS_dir = os.path.join(Exp_data_dir, f'{E[l]}eV')
        ky, kx, M, _, _ = Get_FS(FS_dir, E[l], V, lattice, True, kx_low=-1, kx_high=1, ky_low=-3, ky_high=ky_highs[l])
        if E[l] == 82:
            ky, kx, M, _, _ = Get_FS(FS_dir, E[l], V, lattice, True, kx_low=-1, kx_high=1,
                                     ky_low=-3 - 0.1, ky_high=ky_highs[l] - 0.1)
            kx += 0.1
        M = M.T
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        KZ = np.sqrt(0.4 * (E[l] - 4.4 + V) - KX**2 - KY**2)
        test_x.append(np.column_stack([KX.ravel(), KY.ravel(), KZ.ravel()]))
        test_y.append(M.ravel())
        test_energy.append(np.zeros((M.size, 1), dtype=np.float32))
        sizes.append([len(kx), len(ky)])
    E = 82
    momentum, energy, M, _, _, _ = Get_Band(Exp_data_dir + '/Ek_82eV', E, V, lattice, Cut=True, energy_low=-0.1,
                                            energy_high=0, momentum_low=momentum_low, momentum_high=0.55)
    KX, EN = np.meshgrid(-momentum - 1.95, energy, indexing='ij')
    KZ = np.sqrt(0.4 * (E - 4.4 + V) - KX**2 - 1.0)
    test_x.append(np.column_stack([KX.ravel(), np.ones(KX.size), KZ.ravel()]))
    test_y.append(M.ravel())
    test_energy.append(EN.ravel().astype(np.float32).reshape(-1, 1))
    sizes.append([len(momentum), len(energy)])
    names = ['FS82eV', 'FS88eV', 'FS120eV', 'FS150eV', 'Ek82eV']
    return test_x, test_y, test_energy, sizes, names


def load_Ni(V=V, Exp_data_dir=f'{ROOT}/data/NdNiO3'):
    """same as load_Ni_ExpData in predict_TBparas.ipynb"""
    test_x, test_y, test_energy = [], [], []
    lattice = 3.86
    for E in [150, 80]:
        _, _, _, x, y, en = Get_Band(f'{Exp_data_dir}/{E}eV_XtoM', E, V, lattice, True, energy_low=-0.10,
                                     energy_high=0, momentum_low=0, momentum_high=1)
        test_x.append(x); test_y.append(y)
        test_energy.append(np.array(en, dtype=np.float32).reshape(-1, 1))
    _, _, _, x, y = Get_FS(f'{Exp_data_dir}/90eV_1st', 90, V, lattice, True, kx_low=0, kx_high=1, ky_low=0, ky_high=1)
    test_x.append(x); test_y.append(y); test_energy.append(np.zeros((y.shape[0], 1)))
    for E in [75, 80, 150, 155]:
        _, _, _, x, y = Get_FS(f'{Exp_data_dir}/{E}eV_1st', E, V, lattice, True, kx_low=-1, kx_high=0, ky_low=0, ky_high=1)
        test_x.append(x); test_y.append(y); test_energy.append(np.zeros((y.shape[0], 1)))
    return test_x, test_y, test_energy


def weighted_loss(test_x, test_y, test_energy, model, t1, t2, u):
    loss = 0; total = 0
    for j in range(len(test_x)):
        ones = tf.ones(test_x[j].shape[0])
        t1v = tf.expand_dims(t1 * ones, -1)
        t2v = tf.expand_dims(t2 * ones, -1)
        uv = tf.expand_dims(u * ones, -1) - test_energy[j] / t1
        x_in = tf.concat((test_x[j], t1v, t2v, uv), axis=1)
        lossj = correlation_loss(test_y[j], model(x_in))
        loss += lossj * test_x[j].shape[0]; total += test_x[j].shape[0]
    return loss / total


def optimize(test_x, test_y, test_energy, model, learning_rate=0.01, max_iter=3000, start=(0.3, 0.05, 1.6)):
    """optimize_WeightedLoss of predict_TBparas.ipynb (fixed_start=True, set_seed=True)"""
    np.random.seed(47); tf.random.set_seed(47)
    lr = tf.keras.optimizers.schedules.ExponentialDecay(initial_learning_rate=learning_rate, decay_steps=1000,
                                                        decay_rate=0.9, staircase=True)
    opt = tf.optimizers.Adam(lr)
    t1 = tf.Variable(start[0], constraint=lambda t: tf.clip_by_value(t, 0.0, 1.2))
    t2 = tf.Variable(start[1], constraint=lambda t: tf.clip_by_value(t, 0.0, 0.2))
    u = tf.Variable(start[2], constraint=lambda t: tf.clip_by_value(t, 0.5, 2.5))
    metrics = []
    for i in range(max_iter):
        with tf.GradientTape() as tape:
            loss = weighted_loss(test_x, test_y, test_energy, model, t1, t2, u)
        g = tape.gradient(loss, [t1, t2, u])
        opt.apply_gradients(zip(g, [t1, t2, u]))
        metrics.append([float(loss), float(t1), float(t2), float(u)])
    return np.array(metrics)
