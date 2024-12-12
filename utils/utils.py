import tensorflow as tf
import logging
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from tqdm import tqdm
from matplotlib import pyplot as plt
import pandas as pd
import os
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D

def ExpDecay(epoch,lr):
    if epoch < 10:
        return lr
    else:
        return lr* tf.math.exp(-0.1)



def setup_logger(log_file):
    logger = logging.getLogger('training_logger')
    logger.setLevel(logging.INFO)

    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(message)s')
    fh.setFormatter(formatter)

    if not logger.handlers:
        logger.addHandler(fh)

    return logger

def map_range(value, from_low, from_high, to_low, to_high):
    from_range = from_high - from_low
    to_range = to_high - to_low
    scaled_value = float(value - from_low) / float(from_range)
    return to_low + (scaled_value * to_range)


def Plot_FS(kx,ky,M,title,save_path,colorbar):
    '''
    plot fermi surface
    '''
    M_T=M.T
    fig = plt.figure(figsize=(5,5))
    ax = fig.add_subplot(111)
    
    surf=ax.imshow(M_T ,cmap='Blues',origin='lower')

    if colorbar:
        fig.colorbar(surf,shrink=0.5,aspect=5)
    plt.xticks([map_range(i, kx[0], kx[-1], 0, M.shape[0]-1) for i in [-1.0,-0.5,0,0.5,1]], [-1.0,-0.5,0,0.5,1])
    plt.yticks([map_range(i, ky[0], ky[-1], 0, M.shape[1]-1) for i in [-1.0,-0.5,0,0.5,1]], [-1.0,-0.5,0,0.5,1])
    ax.set_xlabel(r"${k_x}(\pi/a)$")
    ax.set_ylabel(r"${k_y}(\pi/a)$")
    ax.set_aspect('equal')
    plt.savefig(save_path)
    #plt.savefig(save_path,bbox_inches='tight',pad_inches=0)
    
    '''
    kx,ky=np.meshgrid(kx,ky)
    M_T=M.T
    fig = plt.figure(figsize=(6,4))
    ax = fig.add_subplot(111, projection='3d')
    surf=ax.plot_surface(kx, ky, M_T, cmap='Blues',vmin=np.min(M_T),vmax=np.max(M_T))
    if colorbar:
        fig.colorbar(surf,shrink=0.5,aspect=5)
    ax.view_init(elev=90, azim=-90)
    ax.set_xlabel(r"${k_x}(\pi/a)$")
    ax.set_ylabel(r"${k_y}(\pi/a)$")
    #ax.set_ylim([-0.6,0])
    #ax.set_ylabel(r'${k_y}(\pi/a)$')
    ax.set_zticks([])
    ax.set_zlabel('')
    ax.zaxis.pane.fill = False
    ax.zaxis.line.set_color((1.0, 1.0, 1.0, 0.0)) 
    ax.grid(False)
    ax.text2D(0.5, -0.01,title, transform=ax.transAxes,
          ha='center', va='center', fontsize=10)
    plt.savefig(save_path,bbox_inches='tight',pad_inches=0)
    '''


def Plot_Band(momentum,energy,M,title,save_path,colorbar):
    '''
    plot fermi surface
    '''
    
    M_T=M.T
    fig = plt.figure(figsize=(5,5))
    ax = fig.add_subplot(111)
    
    surf=ax.imshow(M_T ,cmap='Blues',origin='lower')

    if colorbar:
        fig.colorbar(surf,shrink=0.5,aspect=5)
    plt.xticks([map_range(i, momentum[0], momentum[-1], 0, M.shape[0]-1) for i in [-1.0,-0.5,0,0.5,1]], [-1.0,-0.5,0,0.5,1])
    plt.yticks([map_range(i, energy[0], energy[-1], 0, M.shape[1]-1) for i in [-0.4,-0.3,-0.2,-0.1,0]], [-0.4,-0.3,-0.2,-0.1,0])
    ax.set_xlabel(r"${k_y}(\pi/a)$")
    ax.set_ylabel(r'$E-{E_F}$')
    ax.set_aspect('equal')
    plt.savefig(save_path)
    
    '''
    kx,ky=np.meshgrid(kx,ky)
    M_T=M.T
    fig = plt.figure(figsize=(6,4))
    ax = fig.add_subplot(111, projection='3d')
    surf=ax.plot_surface(kx, ky, M_T, cmap='Blues',vmin=np.min(M_T),vmax=np.max(M_T))
    if colorbar:
        fig.colorbar(surf,shrink=0.5,aspect=5)
    ax.view_init(elev=90, azim=-90)
    ax.set_xlabel(r"${k_y}(\pi/a)$")
    ax.set_ylabel(r'$E-{E_F}$')
    ax.set_ylim([-0.6,0])
    #ax.set_ylabel(r'${k_y}(\pi/a)$')
    ax.set_zticks([])
    ax.set_zlabel('')
    ax.zaxis.pane.fill = False
    ax.zaxis.line.set_color((1.0, 1.0, 1.0, 0.0)) 
    ax.grid(False)
    ax.text2D(0.5, -0.01,title, transform=ax.transAxes,
          ha='center', va='center', fontsize=10)
    plt.savefig(save_path,bbox_inches='tight',pad_inches=0)
    '''

def Spectral_Intensity(kx,ky,kz,t1,t2,u):
    # return M spectral intensity
    # TB parameters
    # t2=t2_r*t1
    # u=u_r*t1
    # Physical constants
    kB = 1.38e-23
    eV = 1.6e-19
    M1=0
    M2=0
    for k in range(51):
        zk = kz + 0.004 * (k - 26)
        a = -t1 * (np.cos(np.pi * kx) + np.cos(np.pi * ky) + 4 * np.cos(np.pi * zk)) \
                - 4 * t2 * (np.cos(np.pi * kx) * np.cos(np.pi * ky) 
                    - 2 * np.cos(np.pi * kx) * np.cos(np.pi * zk) 
                        - 2 * np.cos(np.pi * ky) * np.cos(np.pi * zk)) + u
        d = -t1 * (3 * np.cos(np.pi * kx) + 3 * np.cos(np.pi * ky)) \
            - 4 * t2 * (-3 * np.cos(np.pi * kx) * np.cos(np.pi * ky)) + u
        b = -t1 * (np.sqrt(3) * np.cos(np.pi * ky) - np.sqrt(3) * np.cos(np.pi * kx)) \
            - 4 * t2 * (np.sqrt(3) * np.cos(np.pi * kx) * np.cos(np.pi * zk) 
                            - np.sqrt(3) * np.cos(np.pi * ky) * np.cos(np.pi * zk))
        p1 = (a + d) / 2.0 - np.sqrt((a - d)**2 + 4 * b**2) / 2.0
        p2 = (a + d) / 2.0 + np.sqrt((a - d)**2 + 4 * b**2) / 2.0
        S1 = 1 / (p1**2 + 0.05**2)
        S2 = 1 / (p2**2 + 0.05**2)
        M1 += S1 / ((zk - kz)**2 + 0.1**2)
        M2 += S2 / ((zk - kz)**2 + 0.1**2)
    M=M1+M2
    return M


def Spectral_Intensity2(kx,ky,kz,t1,t2,u,SigmaG,SigmaM):
    ### consider momentum dependence of self energy
    
    # return M spectral intensity
    # TB parameters
    # t2=t2_r*t1
    # u=u_r*t1
    # Physical constants
    kB = 1.38e-23
    eV = 1.6e-19
    M1=0
    M2=0
    kr=np.sqrt(kx**2+ky**2)
    
    Sigma=(SigmaM-SigmaG)*kr/np.sqrt(2)+SigmaG
    
    #Sigma=0.05
    for k in range(51):
        zk = kz + 0.004 * (k - 26)
        a = -t1 * (np.cos(np.pi * kx) + np.cos(np.pi * ky) + 4 * np.cos(np.pi * zk)) \
                - 4 * t2 * (np.cos(np.pi * kx) * np.cos(np.pi * ky) 
                    - 2 * np.cos(np.pi * kx) * np.cos(np.pi * zk) 
                        - 2 * np.cos(np.pi * ky) * np.cos(np.pi * zk)) + u
        d = -t1 * (3 * np.cos(np.pi * kx) + 3 * np.cos(np.pi * ky)) \
            - 4 * t2 * (-3 * np.cos(np.pi * kx) * np.cos(np.pi * ky)) + u
        b = -t1 * (np.sqrt(3) * np.cos(np.pi * ky) - np.sqrt(3) * np.cos(np.pi * kx)) \
            - 4 * t2 * (np.sqrt(3) * np.cos(np.pi * kx) * np.cos(np.pi * zk) 
                            - np.sqrt(3) * np.cos(np.pi * ky) * np.cos(np.pi * zk))
        p1 = (a + d) / 2.0 - np.sqrt((a - d)**2 + 4 * b**2) / 2.0
        p2 = (a + d) / 2.0 + np.sqrt((a - d)**2 + 4 * b**2) / 2.0
        S1 = 1 / (p1**2 + Sigma**2)
        S2 = 1 / (p2**2 + Sigma**2)
        M1 += S1 / ((zk - kz)**2 + 0.1**2)
        M2 += S2 / ((zk - kz)**2 + 0.1**2)
    M=M1+M2
    return M


def Reshape_M(kx,ky,y):
    lenx=kx.shape[0]
    leny=ky.shape[0]
    M=np.zeros((lenx,leny))
    for i in range(lenx):
        for j in range(leny):
            M[i,j]=y[(leny*i+j)]
    return M


def Mirror(E,V,BZ,Cut,Norm):
    dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/data/ARPES/Experiment/raw/{E}ev_{BZ}'
    '''
    load experimental data
    E: photon energy
    dir: experimental data location
    Norm: normalization for spectral intensity
    Plot: plot fermi surface
    '''
    test_x=[]
    test_y=[]
    row_file=dir+'/'+'rowlabel.txt'
    column_file=dir+'/'+'columnlabel.txt'
    FSdata_file=dir+'/'+'FSdata.txt'
    m=np.loadtxt(row_file)    
    n=np.loadtxt(column_file)
    M=np.loadtxt(FSdata_file)

    m = m / (np.pi / 3.86) # renormalize ky
    n = n / (np.pi / 3.86) # renormalize kx
    if Cut:
        #print(m.shape)
        indices_m=np.where((m>=0)&(m<=1))[0]
        m=m[indices_m]
        #print(m.shape)
        indices_n=np.where((n>=0)&(n<=1))[0]
        n = -n[indices_n]
        #print(n)
        M=M[indices_n[:,np.newaxis],indices_m]
        #print(M.shape)

    for i in range (len(n)):
        for j in range (len(m)):
            #V = 12
            Kx = n[i]
            Ky = m[j]
            Kz = np.sqrt(0.4 * (E - 4.4 + V) - Kx**2 - Ky**2)
            test_x.append([Kx,Ky,Kz])
            test_y.append(M[i,j])
    #print('1')
    if Norm:
        test_y = (test_y-np.min(test_y)) /(np.max(test_y)-np.min(test_y))
    test_y=np.array(test_y)
    return n,m,M,np.array(test_x),np.array(test_y)




def correlation_loss(y_true, y_pred):
    '''
    Pearson Correlation Coefficient (r) between y_true and y_pred

    r=cov(y_t,y_p)/(sigma_y_t*sigma_y_p)
    '''
    y_true_flat = tf.keras.layers.Flatten()(y_true)
    y_pred_flat = tf.keras.layers.Flatten()(y_pred)
    cov = tfp.stats.covariance(y_true_flat, y_pred_flat, sample_axis=0, event_axis=None)  # summary for all yi
    std_y_trueR = tfp.stats.stddev(y_true_flat, sample_axis=0, keepdims=False)
    std_y_predR = tfp.stats.stddev(y_pred_flat, sample_axis=0, keepdims=False)
    corr = tf.math.divide(cov, tf.math.multiply(std_y_trueR, std_y_predR))
    loss = tf.math.subtract(1.0, corr[0])
    return loss


def optimize_WeightedLoss(
    test_x_sum,
    test_y_sum,
    test_energy_sum,
    model,
    learning_rate=0.01,
    max_iter=2000,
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

    # Adam optimizer
    opt = tf.optimizers.Adam(learning_rate)

    if fixed_start:
        t1 = tf.Variable(0.128, constraint=lambda t: tf.clip_by_value(t, 0, 0.25))
        t2 = tf.Variable(0.1, constraint=lambda t: tf.clip_by_value(t, 0, 0.2))
        u = tf.Variable(3.763, constraint=lambda t: tf.clip_by_value(t, 3, 4.5))
    else:
        t1 = tf.Variable(
            tf.random.uniform(shape=[1], minval=0.0, maxval=0.3), constraint=lambda t: tf.clip_by_value(t, 0.0, 0.3)
        )
        t2 = tf.Variable(
            tf.random.uniform(shape=[1], minval=0.0, maxval=0.2), constraint=lambda t: tf.clip_by_value(t, 0.0, 0.2)
        )
        u = tf.Variable(
            tf.random.uniform(shape=[1], minval=2, maxval=4), constraint=lambda t: tf.clip_by_value(t, 3, 4.5)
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
                print(u_vector.shape)
                x_in = tf.concat((test_x_sum[j], t1_vector, t2_vector, u_vector), axis=1)
                #print(x_in.shape)

                y_pred = model(x_in)

                y_test = test_y_sum[j]
                
                lossj=correlation_loss(y_test, y_pred)
                loss += lossj*test_x_sum[j].shape[0]
                total_size += test_x_sum[j].shape[0]
            loss=loss/total_size
        gradients = tape.gradient(loss, [t1, t2, u])
        opt.apply_gradients(zip(gradients, [t1, t2, u]))

        metrics.append([float(loss), float(t1), float(t2), float(u)])

    metrics = np.array(metrics)
    return metrics