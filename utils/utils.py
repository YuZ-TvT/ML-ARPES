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


def Plot_FS(kx,ky,M,xlabel,ylabel,save_path,colorbar,text):
    '''
    plot fermi surface
    '''
    M_T=M.T
    fig = plt.figure(figsize=(8,8))
    ax = fig.add_subplot(111)
    
    surf=ax.imshow(M_T ,cmap='Blues',origin='lower')

    if colorbar:
        cbar=fig.colorbar(surf,shrink=0.5,aspect=5)
        cbar.ax.tick_params(labelsize=45)
    
    plt.xticks([map_range(i, kx[0], kx[-1], 0, M.shape[0]-1) for i in xlabel],xlabel,fontsize=42)
    plt.yticks([map_range(i, ky[0], ky[-1], 0, M.shape[1]-1) for i in ylabel],ylabel,fontsize=42)
    ax.set_xlabel(r"${k_x}(\pi/a)$",fontsize=45)
    ax.set_ylabel(r"${k_y}(\pi/a)$",fontsize=45)
    ax.set_aspect('equal')
    ax.text(0.95,0.85,f'{text}',color="#000080", fontsize=45, 
                          ha="right", va="bottom", transform=ax.transAxes)
    #plt.axis('equal')
    plt.tight_layout() 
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


def Plot_Band(momentum,energy,M,xlabel,ylabel,save_path,colorbar,text):
    '''
    plot fermi surface
    '''
    
    M_T=M.T
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111)
    
    surf=ax.imshow(M_T ,cmap='Blues',origin='lower')

    if colorbar:
        fig.colorbar(surf,shrink=0.5,aspect=5)
    plt.xticks([map_range(i, momentum[0], momentum[-1], 0, M.shape[0]-1) for i in xlabel], xlabel,fontsize=30)
    plt.yticks([map_range(i, energy[0], energy[-1], 0, M.shape[1]-1) for i in ylabel], ylabel,fontsize=30)
    ax.set_xlabel(r"${k_x}(\pi/a)$",fontsize=32)
    ax.set_ylabel(r'$E-{E_F}$',fontsize=32)
    #ax.set_aspect('equal')
    ax.text(0.95,0.85,f'{text}',color="#000080", fontsize=32, 
                          ha="right", va="bottom", transform=ax.transAxes)
    ax.set_aspect('auto', adjustable='box')
    plt.tight_layout() 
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
        zk = kz + 0.004 * (k - 25)
        a = -t1 * (np.cos(np.pi * kx) + np.cos(np.pi * ky) + 4 * np.cos(np.pi * zk)) /2.0 \
                - 2 * t2 * (np.cos(np.pi * kx) * np.cos(np.pi * ky) 
                    - 2 * np.cos(np.pi * kx) * np.cos(np.pi * zk) 
                        - 2 * np.cos(np.pi * ky) * np.cos(np.pi * zk)) + u
        d = -t1 * (3 * np.cos(np.pi * kx) + 3 * np.cos(np.pi * ky)) /2 \
            - 2 * t2 * (-3 * np.cos(np.pi * kx) * np.cos(np.pi * ky)) + u
        b = -t1 * (np.sqrt(3) * np.cos(np.pi * ky) - np.sqrt(3) * np.cos(np.pi * kx)) /2.0\
            - 2 * t2 * (np.sqrt(3) * np.cos(np.pi * kx) * np.cos(np.pi * zk) 
                            - np.sqrt(3) * np.cos(np.pi * ky) * np.cos(np.pi * zk))
        p1 = (a + d) / 2.0 - np.sqrt((a - d)**2 + 4 * b**2) / 2.0
        p2 = (a + d) / 2.0 + np.sqrt((a - d)**2 + 4 * b**2) / 2.0
        S1 = 1 / (p1**2 + 0.1**2)
        S2 = 1 / (p2**2 + 0.1**2)
        M1 += S1 / ((zk - kz)**2 + 0.1**2)
        M2 += S2 / ((zk - kz)**2 + 0.1**2)
    M=M1+M2
    return M


def Spectral_Intensity2(kx,ky,kz,t1,t2,u,sigmapp):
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
    
    #Sigma=(SigmaM-SigmaG)*kr/np.sqrt(2)+SigmaG
    
    #Sigma=0.05
    for k in range(51):
        zk = kz + 0.004 * (k - 25)
        a = -t1 * (np.cos(np.pi * kx) + np.cos(np.pi * ky) + 4 * np.cos(np.pi * zk)) /2.0 \
                - 2 * t2 * (np.cos(np.pi * kx) * np.cos(np.pi * ky) 
                    - 2 * np.cos(np.pi * kx) * np.cos(np.pi * zk) 
                        - 2 * np.cos(np.pi * ky) * np.cos(np.pi * zk)) + u
        d = -t1 * (3 * np.cos(np.pi * kx) + 3 * np.cos(np.pi * ky)) /2.0 \
            - 2 * t2 * (-3 * np.cos(np.pi * kx) * np.cos(np.pi * ky)) + u
        b = -t1 * (np.sqrt(3) * np.cos(np.pi * ky) - np.sqrt(3) * np.cos(np.pi * kx)) /2.0 \
            - 2 * t2 * (np.sqrt(3) * np.cos(np.pi * kx) * np.cos(np.pi * zk) 
                            - np.sqrt(3) * np.cos(np.pi * ky) * np.cos(np.pi * zk))
        p1 = (a + d) / 2.0 - np.sqrt((a - d)**2 + 4 * b**2) / 2.0
        p2 = (a + d) / 2.0 + np.sqrt((a - d)**2 + 4 * b**2) / 2.0
        S1 = 1 / (p1**2 + sigmapp**2)
        S2 = 1 / (p2**2 + sigmapp**2)
        M1 += S1 / ((zk - kz)**2 + 0.1**2)
        M2 += S2 / ((zk - kz)**2 + 0.1**2)
    M=M1+M2
    return M



def Spectral_Intensity_LSCO1(kx,ky,t2_r,u_r):
    # return M spectral intensity
    # TB parameters
    # t2=t2_r*t1
    # u=u_r*t1
    # Physical constants
    t1=0.19 #eV
    t2=t2_r*t1
    u=u_r*t1
    t3=0.5*t2
    tz=0.03*t1
    kB = 1.38e-23
    eV = 1.6e-19
    M=0
    lattice_a=3.76
    Sigmapp=0.01
    kz_all=np.array([0,0.5,1,1.5,2])
    for i in range(len(kz_all)):
        kz=kz_all[i]
        for k in range(51):
            zk = kz + 0.004 * (k - 25)
            #zk=kz
            E = u-2*t1*(np.cos(np.pi*kx)+np.cos(np.pi*ky))\
                +4*t2*np.cos(np.pi*kx)*np.cos(np.pi*ky)\
                -2*t3*(np.cos(2*np.pi*kx)+np.cos(2*np.pi*ky))\
                -2*tz*np.cos(np.pi*kx/2.0)*np.cos(np.pi*ky/2.0)*np.cos(np.pi*zk/2)*(np.cos(np.pi*kx)-np.cos(np.pi*ky))*(np.cos(np.pi*kx)-np.cos(np.pi*ky))
            S1 = Sigmapp / (E**2 + Sigmapp**2)
            #M+=S1
            M += S1 / ((zk - kz)**2 + 0.1**2)
            
    M=M*np.abs(np.cos(kx)-np.cos(ky))
    return M


def Gamma_theta(theta_rad):
    #theta_rad = (theta_rad + np.pi) % (2 * np.pi) - np.pi
    base_angles = np.array([-np.pi, -3*np.pi/4, -np.pi/2, -np.pi/4, 
                             0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
    base_values = np.array([8, 2, 8, 2, 8, 2, 8, 2, 8])  
    return np.interp(theta_rad, base_angles, base_values)

def Spectral_Intensity_LSCO2(kx,ky,t2_r,u_r):
    # return M spectral intensity
    # TB parameters
    # t2=t2_r*t1
    # u=u_r*t1
    # Physical constants
    t1=0.19 #eV
    t2=t2_r*t1
    u=u_r*t1
    t3=0.5*t2
    tz=0.03*t1
    kB = 1.38e-23
    eV = 1.6e-19
    M=0
    lattice_a=3.76
    
    vx=2*t1*np.sin(np.pi*kx)-4*t2*np.sin(np.pi*kx)*np.cos(np.pi*ky)+4*t3*np.sin(2*np.pi*kx)
    vy=2*t1*np.sin(np.pi*ky)-4*t2*np.sin(np.pi*ky)*np.cos(np.pi*kx)+4*t3*np.sin(2*np.pi*ky)
    vg=np.sqrt(vx**2+vy**2)
    theta = np.arctan2(ky,kx)
    
    Gamma=Gamma_theta(theta)
    #print(kx,ky,theta/3.14*180,Gamma)
    Sigmapp=vg*Gamma*np.pi*0.01
    #print(f'vg:{vg},Self energy:{Sigmapp}')
    #Sigmapp=0.02
    kz_all=np.array([0,0.5,1,1.5,2])
    for i in range(len(kz_all)):
        kz=kz_all[i]
        #kz = (np.sqrt(0.376 * (70 - 4.0 + 9) - kx**2 - ky**2))*13.18/(3.76*4.0)
        for k in range(51):
            zk = kz + 0.004 * (k - 25)
            E = u-2*t1*(np.cos(np.pi*kx)+np.cos(np.pi*ky))\
                +4*t2*np.cos(np.pi*kx)*np.cos(np.pi*ky)\
                -2*t3*(np.cos(2*np.pi*kx)+np.cos(2*np.pi*ky))\
                -2*tz*np.cos(np.pi*kx/2.0)*np.cos(np.pi*ky/2.0)*np.cos(np.pi*zk/2)*(np.cos(np.pi*kx)-np.cos(np.pi*ky))*(np.cos(np.pi*kx)-np.cos(np.pi*ky))

            S1 = Sigmapp / (E**2 + Sigmapp**2)
            M += S1 / ((zk - kz)**2 + 0.1**2)
            
    M=M*np.abs(np.cos(kx)-np.cos(ky))
    return M


def Reshape_M(kx,ky,y):
    lenx=kx.shape[0]
    leny=ky.shape[0]
    M=np.zeros((lenx,leny))
    for i in range(lenx):
        for j in range(leny):
            M[i,j]=y[(leny*i+j)]
    return M


def Get_FS(dir,E,V,lattice, Cut,kx_low=-1, kx_high=1, ky_low=-1,ky_high=1):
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
    if M.shape[0]!=n.shape[0]:
        M=M.T
        #raise('Error for ARPES Data')
    # print(m.shape)
    # print(n.shape)
    # print(M.shape)
    ## lattice = 3.86 for Ni
    ## lattice = 3.905 for Mn
    m = m / (np.pi / lattice) # renormalize ky
    n = n / (np.pi / lattice) # renormalize kx
    if Cut:
        #print(m.shape)
        indices_m=np.where((m>=ky_low)&(m<=ky_high))[0]
        m=m[indices_m]
        #print(m.shape)
        indices_n=np.where((n>=kx_low)&(n<=kx_high))[0]
        n=n[indices_n]
        #print(n.shape)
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
    test_y=np.array(test_y)
    return n,m,M,np.array(test_x),np.array(test_y)
    

def Get_FS_LSCO(dir,lattice_a,Cut,kx_low=-1, kx_high=1, ky_low=-1,ky_high=1,Mirror=False):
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
    if M.shape[0]!=n.shape[0]:
        M=M.T
    m = m / (np.pi / lattice_a) # renormalize ky
    n = n / (np.pi / lattice_a) # renormalize kx
    if Cut:
        #print(m.shape)
        indices_m=np.where((m>=ky_low)&(m<=ky_high))[0]
        m=m[indices_m]
        #print(m.shape)
        indices_n=np.where((n>=kx_low)&(n<=kx_high))[0]
        if Mirror:
            n=-n[indices_n]
        else:
            n=n[indices_n]
        #print(n.shape)
        M=M[indices_n[:,np.newaxis],indices_m]
        #print(M.shape)

    for i in range (len(n)):
        for j in range (len(m)):
            Kx = n[i]
            Ky = m[j]
            # Kz = np.sqrt(0.376 * (E - 4.0 + V) - Kx**2 - Ky**2)*lattice_c/(lattice_a*4.0)
            test_x.append([Kx,Ky])
            test_y.append(M[i,j])
    test_y=np.array(test_y)
    return n,m,M,np.array(test_x),np.array(test_y)

    
def Get_Band(dir,E,V,lattice, Cut,energy_low=-0.20, energy_high=0, momentum_low=-1, momentum_high=1):
    
    test_x=[]
    test_y=[]
    test_energy=[]
    energy_file=dir+'/'+'energy.txt'
    momentum_file=dir+'/'+'momentum.txt'
    FSdata_file=dir+'/'+'FSdata.txt'
    energy=np.loadtxt(energy_file)    
    momentum=np.loadtxt(momentum_file)
    M=np.loadtxt(FSdata_file)
    if M.shape[0]!=momentum.shape[0]:
        M=M.T
        #raise('Error for ARPES Data')
    # print(energy.shape)
    # print(momentum.shape)
    # print(M.shape)

    #m=m.T
    #M=M.T
    #print(M.shape)
    # energy.txt is already E-E_F in eV; do NOT rescale it by pi/a
    # (the old line `energy = energy / (np.pi / lattice)` stretched the energy axis by a/pi ~ 1.23)
    momentum = momentum / (np.pi / lattice) # renormalize kx
    #max_M= np.max(M)

    if Cut:
        #print(energy)
        indices_energy=np.where((energy>=energy_low)&(energy<=energy_high))[0]
        #print(indices_energy.shape)
        energy=energy[indices_energy]
        indices_momentum=np.where((momentum>=momentum_low)&(momentum<=momentum_high))[0]
        #print(indices_momentum.shape)
        momentum=momentum[indices_momentum]
        M=M[indices_momentum[:, np.newaxis],indices_energy]
        #print(M.shape)
        

    for i in range (momentum.shape[0]):
        for j in range (energy.shape[0]):
            ky = 1.0
            kx = momentum[i]
            kz = np.sqrt(0.4 * (E - 4.4 + V) - kx**2 - ky**2)
            test_x.append([kx,ky,kz])
            test_y.append(M[i,j])
            test_energy.append(energy[j])
    return momentum,energy,M,np.array(test_x), np.array(test_y),np.array(test_energy)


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
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=learning_rate,
    decay_steps=200,
    decay_rate=0.1,
    staircase=True
    )
    #opt = tf.optimizers.Adam(lr_schedule)
    opt = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
    # Adam optimizer
    #  opt = tf.optimizers.Adam(learning_rate)

    if fixed_start:
        t1 = tf.Variable(0.5, constraint=lambda t: tf.clip_by_value(t, 0, 1.2))
        t2 = tf.Variable(0.13, constraint=lambda t: tf.clip_by_value(t, 0, 0.2))
        u = tf.Variable(3.3, constraint=lambda t: tf.clip_by_value(t, 2.5, 4.5))
    else:
        t1 = tf.Variable(
            tf.random.uniform(shape=[1], minval=0.0, maxval=1.2), constraint=lambda t: tf.clip_by_value(t, 0.0, 1.2)
        )
        t2 = tf.Variable(
            tf.random.uniform(shape=[1], minval=0.0, maxval=0.2), constraint=lambda t: tf.clip_by_value(t, 0.0, 0.2)
        )
        u = tf.Variable(
            tf.random.uniform(shape=[1], minval=3, maxval=4), constraint=lambda t: tf.clip_by_value(t, 2.5, 4.5)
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
        opt.apply_gradients(zip(gradients, [t1, t2, u]))

        metrics.append([float(loss), float(t1), float(t2), float(u)])

    metrics = np.array(metrics)
    return metrics





def optimize_LSCO(
    test_x,
    test_y,
    model,
    learning_rate,
    batch_size,
    max_iter,
    fixed_start,
    set_seed,
):
    
    '''
    use gradient-based optimization to solve the inverse problem of 
    determining the unknown parameters from experiment data
    
    '''

    if set_seed:
        np.random.seed(47)
        tf.random.set_seed(47)

    metrics = []

    # Adam optimizer
    #opt = tf.optimizers.Adam(learning_rate)
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=learning_rate,
    decay_steps=500,
    decay_rate=0.5,
    staircase=True
    )
    #opt = tf.optimizers.Adam(lr_schedule)
    opt = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

    if fixed_start:
        t2 = tf.Variable(0.116, constraint=lambda t: tf.clip_by_value(t, 0.08, 0.28))
        u = tf.Variable(0.92, constraint=lambda t: tf.clip_by_value(t, 0.6, 1.6))
    else:
        t2 = tf.Variable(
            tf.random.uniform(shape=[1], minval=0.06, maxval=0.16), constraint=lambda t: tf.clip_by_value(t, 0.06, 0.16)
        )
        u = tf.Variable(
            tf.random.uniform(shape=[1], minval=0.6, maxval=1.6), constraint=lambda t: tf.clip_by_value(t, 0.6, 1.6)
        )

    for i in range(max_iter):

        ones_vector = tf.ones(test_x.shape[0])

        with tf.GradientTape() as tape:

            tape.watch(t2)
            tape.watch(u)

            t2_vector = tf.expand_dims(t2 * ones_vector, axis=-1)
            u_vector = tf.expand_dims(u * ones_vector, axis=-1)

            # forward model
            x_in = tf.concat((test_x, t2_vector, u_vector), axis=1)
            # ridxs = tf.convert_to_tensor(np.random.choice(np.arange(0, len(x_in)), batch_size))
            # x_in_batch = tf.gather(x_in, ridxs)
            y_pred=model(x_in)
            loss=correlation_loss(test_y,y_pred)
            #y_pred_batch = tf.clip_by_value(model(x_in_batch), 0, 1)

            #y_test_batch = tf.expand_dims(tf.clip_by_value(tf.gather(test_y, ridxs), 0, 1), axis=-1)

            #loss = correlation_loss(y_test_batch, y_pred_batch)

        gradients = tape.gradient(loss, [t2, u])
        opt.apply_gradients(zip(gradients, [t2, u]))
        #print("Current learning rate:", opt.learning_rate.numpy())

        metrics.append([float(loss),float(t2), float(u)])

    metrics = np.array(metrics)
    return metrics