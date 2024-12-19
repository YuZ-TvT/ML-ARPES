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

def Get_FS(dir,E,V,BZ,Cut,kx_low=-1, kx_high=1, ky_low=-1,ky_high=1):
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
    

    
def Get_Band(dir, E,V,Cut,energy_low=-0.20, energy_high=0, momentum_low=-1, momentum_high=1):
    
    test_x=[]
    test_y=[]
    test_energy=[]
    energy_file=dir+'/'+'energy.txt'
    momentum_file=dir+'/'+'momentum.txt'
    FSdata_file=dir+'/'+'FSdata.txt'
    energy=np.loadtxt(energy_file)    
    momentum=np.loadtxt(momentum_file)
    M=np.loadtxt(FSdata_file)

    #print(energy.shape)
    #print(momentum.shape)
    #print(M.shape)

    #m=m.T
    #M=M.T
    #print(M.shape)
    energy = energy / (np.pi / 3.86) # renormalize ky
    momentum = momentum / (np.pi / 3.86) # renormalize kx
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
            kx = 1.0
            ky = momentum[i]
            kz = np.sqrt(0.4 * (E - 4.4 + V) - kx**2 - ky**2)
            test_x.append([kx,ky,kz])
            test_y.append(M[i,j])
            test_energy.append(energy[j])

    return momentum,energy,M,np.array(test_x), np.array(test_y),np.array(test_energy)



def Predict_FS(kx,ky,E,V,t1,t2_r,u_r,M,ML_model,graph_dir):
    if not os.path.exists(graph_dir):
        os.makedirs(graph_dir)
    t2=t2_r*t1
    u=u_r*t1
    x=[]
    M_TB=np.zeros((kx.shape[0],ky.shape[0]))
    for i in range(kx.shape[0]):
        for j in range(ky.shape[0]):
            kxi = kx[i]
            kyj = ky[j]
            kz = np.sqrt(0.4 * (E - 4.4 + V) - kxi**2 - kyj**2)
            M_TB[i,j]=Spectral_Intensity(kxi,kyj,kz,t1,t2,u)
            x.append([kxi,kyj,kz,t1,t2_r,u_r])

    Plot_FS(kx,ky,M,f'ARPES_{E}eV',graph_dir+'/ARPES/'+f'ARPES_{E}eV.png',False)
    Plot_FS(kx,ky,M_TB,f'TB_{E}eV_t2={t2_r}',graph_dir+'/TB/'+f'TB_{E}_{t2_r}.png',False)
    
    if ML_model is not False :
        model=keras.models.load_model(f'../work_data/model/ARPES/{ML_model}.h5',custom_objects={'sin': tf.math.sin})
        train_x=np.array(x)
        train_y=model.predict(train_x) ## 1 dim 
        M_ML=Reshape_M(kx,ky,train_y)
        dir=graph_dir+f'/ML/{ML_model}/'
        if not os.path.exists(dir):
             os.makedirs(dir)
        Plot_FS(kx,ky,M_ML,f'ML_{E}eV_t2={t2_r}',dir+f'ML_{E}_{t2_r}.png',True)



def Predict_Band(momentum,energy,E,V,t1,t2_r,u_r,M, ML_model,graph_dir):
    if not os.path.exists(graph_dir):
             os.makedirs(graph_dir)
    t2=t2_r*t1
    u=u_r*t1
    train_x=[]

    M_TB=np.zeros((momentum.shape[0],energy.shape[0]))
    for i in range(momentum.shape[0]):
        for j in range(energy.shape[0]):
            kx= 1.0
            ky=momentum[i]
            z0 = np.sqrt(0.4 * (E - 4.4 + V) - kx**2 - ky**2)
            train_x.append([kx,ky,z0,t1,t2_r,(u-energy[j])/t1])

            M_TB[i,j]=Spectral_Intensity(kx,ky,z0,t1,t2,u-energy[j])
            #M_TB[i,j]=Spectral_Intensity2(kx,ky,z0,t1,t2,u,SigmaG=0.05,SigmaM=0.05)
    if ML_model is not False:
        model=keras.models.load_model(f'../work_data/model/ARPES/{ML_model}.h5',custom_objects={'sin': tf.math.sin})
        train_y=model.predict(train_x)
        #print(train_y.shape)
        M_ML=Reshape_M(momentum,energy,train_y)
        dir=graph_dir+f'/{ML_model}/'
        if not os.path.exists(dir):
             os.makedirs(dir)
        Plot_Band(momentum,energy,M_ML,f'ML_Band_{E}eV_t2={t2_r}',dir+f'ML_Band_{E}_{t2_r}.png',False)

    #M_TB=(M_TB-np.min(M_TB))/(np.max(M_TB)-np.min(M_TB))
    Plot_Band(momentum,energy,M_TB,f'TB_Band_{E}eV_t2={t2_r}',graph_dir+f'TB_Band_{E}_{t2_r}.png',False)
    Plot_Band(momentum,energy,M,f'ARPES_Band_{E}eV',graph_dir+f'ARPES_Band_{E}.png',False)
    
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot Fermi Surface and Ek Dispersion.')
    parser.add_argument('--graph_dir',
                        type=str,
                        default='../work_data/Figures',
                        help='Directory to save figures')
    parser.add_argument('--Exp_data_dir',
                        type=str,
                        default='../work_data/data/Experiments',
                        help='Directory for experimental data')
    args = parser.parse_args()
    
    Cut=True
    V=12
    E=150
    
    band_dir=args.Exp_data_dir+f'/{E}ev_XtoM'
    momentum,energy,M,test_x1,test_y1,test_energy1= Get_Band(band_dir,E,V,Cut,energy_low=-0.20, energy_high=0, momentum_low=-1, momentum_high=1)
    test_energy1=np.array(test_energy1,dtype=np.float32)
    
    band_graph_dir=args.graph_dir+f'/Band/'
    Predict_Band(momentum,energy,E,V,t1=0.128,t2_r=0.059,u_r=3.763,M=M, ML_model='model1', graph_dir=band_graph_dir)
    Predict_Band(momentum,energy,E,V,t1=0.18,t2_r=0.1,u_r=3.7,M=M, ML_model='model1', graph_dir=band_graph_dir)

    E=80
    momentum,energy,M,test_xi,test_yi,test_energyi = Get_Band(band_dir,E,V,Cut,energy_low=-0.20, energy_high=0, momentum_low=-1, momentum_high=1)
    test_energyi=np.array(test_energyi,dtype=np.float32)
    Predict_Band(momentum,energy,E,V,t1=0.128,t2_r=0.059,u_r=3.763,M=M, ML_model='model1',  graph_dir=band_graph_dir)
    Predict_Band(momentum,energy,E,V,t1=0.18,t2_r=0.1,u_r=3.7,M=M, ML_model='model1',  graph_dir=band_graph_dir)



    E=[75,80,90,150,155]
    FS_graph_dir=args.graph_dir+f'/FS/'
    BZ='1st'
    for i in range(len(E)):
        FS_dir=args.Exp_data_dir+f'/{E[i]}ev_{BZ}'
        kx,ky,M,test_xi,test_yi=Get_FS(FS_dir,E[i],V,BZ,Cut,kx_low=-1, kx_high=1, ky_low=-1,ky_high=1)
        Predict_FS(kx,ky,E[i],V,t1=0.128,t2_r=0.059,u_r=3.763,M=M,ML_model='model1',graph_dir=FS_graph_dir)
        #Predict_FS(kx,ky,E[i],V,t1=0.18,t2_r=0.1,u_r=3.7,M=M,ML_model='model1',graph_dir=graph_dir)


