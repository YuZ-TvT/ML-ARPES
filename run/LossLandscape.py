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

def Get_FS(E,V,BZ,Cut,Norm):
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
        indices_n=np.where((n>=-1)&(n<=0))[0]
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
    #print('1')
    if Norm:
        test_y = (test_y-np.min(test_y)) /(np.max(test_y)-np.min(test_y))
    test_y=np.array(test_y)
    return n,m,M,np.array(test_x),np.array(test_y)
    

    
def Get_Band(E,V,Cut,Norm):
    dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/data/ARPES/Experiment/raw/{E}ev_XtoM'
    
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
        indices_energy=np.where((energy>=-0.10)&(energy<=0))[0]
        #print(indices_energy.shape)
        energy=energy[indices_energy]
        indices_momentum=np.where((momentum>=0)&(momentum<=1))[0]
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

    if Norm:
        test_y = (test_y-np.min(test_y)) /(np.max(test_y)-np.min(test_y))
    test_y=np.array(test_y)
    return momentum,energy,M,np.array(test_x), np.array(test_y),np.array(test_energy)




def Calculate_Loss(test_x,test_y,test_energy,t1,t2_r,u_r,ML_model):

    TB_y=np.zeros((test_y.shape))
    #print(test_x.shape)
    t2=t2_r*t1
    u=u_r*t1
    for i in range(test_x.shape[0]):
        kx=test_x[i,0]
        ky=test_x[i,1]
        kz=test_x[i,2]
        TB_y[i]=Spectral_Intensity(kx,ky,kz,t1,t2,u-test_energy[i])

    TB_loss=correlation_loss(test_y,TB_y)

    if ML_model is not False:
        #print(1)
        model=keras.models.load_model(f'/blue/cjia1/yuzhang1/ARPES/work_data/model/ARPES/{ML_model}.h5',custom_objects={'sin': tf.math.sin})
        one=np.ones(test_x.shape[0])
        t1_r_v=(t1*one).reshape(-1,1)
        t2_r_v=(t2_r*one).reshape(-1,1)
        u_r_v=(u_r*one-test_energy/t1).reshape(-1,1)
        x=np.hstack((test_x,t1_r_v,t2_r_v,u_r_v))
        ML_y=model(x)

        ML_loss=correlation_loss(test_y,ML_y)
        return TB_loss, ML_loss
    return TB_loss,0



def Calculate_ML_Loss(test_x,test_y,test_energy,t1,t2_r,u_r,ML_model):

    model=keras.models.load_model(f'/blue/cjia1/yuzhang1/ARPES/work_data/model/ARPES/{ML_model}.h5',custom_objects={'sin': tf.math.sin})
    one=np.ones(test_x.shape[0])
    t1_r_v=(t1*one).reshape(-1,1)
    t2_r_v=(t2_r*one).reshape(-1,1)
    u_r_v=(u_r*one-test_energy/t1).reshape(-1,1)
    x=np.hstack((test_x,t1_r_v,t2_r_v,u_r_v))
    ML_y=model(x)

    ML_loss=correlation_loss(test_y,ML_y)
    return ML_loss



def Calculate_LogLoss(test_x,test_y,test_energy,t1,t2_r,u_r,ML_model):
    TB_y=np.zeros((test_y.shape))
    t2=t2_r*t1
    u=u_r*t1
    for i in range(test_x.shape[0]):
        kx=test_x[i,0]
        ky=test_x[i,1]
        kz=test_x[i,2]
        TB_y[i]=Spectral_Intensity(kx,ky,kz,t1,t2,u-test_energy[i])
    
    test_y=np.log(1+test_y)
    TB_y=np.log(1+TB_y)
    TB_loss = correlation_loss(test_y, TB_y)
    if ML_model is not False:
        #print(1)
        model=keras.models.load_model(f'/blue/cjia1/yuzhang1/ARPES/work_data/model/ARPES/{ML_model}.h5',custom_objects={'sin': tf.math.sin})
        one=np.ones(test_x.shape[0])
        t1_r_v=(t1*one).reshape(-1,1)
        t2_r_v=(t2_r*one).reshape(-1,1)
        u_r_v=(u_r*one-test_energy/t1).reshape(-1,1)
        x=np.hstack((test_x,t1_r_v,t2_r_v,u_r_v))
        ML_y=model(x)
        ML_loss=correlation_loss(test_y,ML_y)
        return TB_loss, ML_loss
    return TB_loss,0


def Loss_Landscape(test_x,test_y,test_energy,ML_model,graph_dir):
    u_rs=[3.7]
    grid=15
    for i in range(len(u_rs)):
        ML_loss=np.zeros((grid,grid))
        t1s=np.linspace(0.001,0.3,grid)
        t2_rs=np.linspace(0,0.2,grid)
        for j in tqdm(range(grid)):
            for k in range(grid):
                #TB_loss[j,k], ML_loss[j,k]=Calculate_LogLoss(test_x,test_y,test_energy,t1s[j],t2_rs[k],u_rs[i],ML_model)
                ML_loss[j,k]=Calculate_ML_Loss(test_x,test_y,test_energy,t1s[j],t2_rs[k],u_rs[i],ML_model)
                
        np.save(graph_dir+'/'+f'{ML_model}_loss_u={u_rs[i]}.npy',ML_loss)
        # TB_loss=np.load(graph_dir+'/'+f'TB_loss_u={u_rs[i]}.npy')
        # T1,T2=np.meshgrid(t1s,t2_rs)
        # plt.figure(figsize=(8, 8), dpi=100)
        # plt.imshow(TB_loss, cmap='viridis_r', extent=[0.001,0.3,0,0.2],origin='lower', vmin=0.2, vmax=0.8)
        # plt.colorbar(shrink=0.6)

        # plt.contour(T1,T2,TB_loss, levels=10, colors='gray', alpha=0.5)
        
        # if u_rs[i]==3.7:
        #     plt.scatter([0.18], [0.1], marker = '*', s=200, edgecolor = 'black', color='lightgreen', label = 'Analytical Fitting')
        #     plt.legend(fontsize=17)
        # plt.xlabel('$t_1$ (eV)', fontsize=15)
        # plt.ylabel('$t_2/t_1$ (eV)', fontsize=15)
        # plt.savefig(graph_dir+f'/TB_loss_u={u_rs[i]}_Norm={Norm}.png')

        # if ML_model is not False:
        #     plt.figure(figsize=(8, 8), dpi=100)
        #     plt.imshow(ML_loss, cmap='viridis_r', extent=[t1s[0],t1s[-1], t2_rs[0],t2_rs[-1]],origin='lower', vmin=0.2, vmax=0.8)
        #     plt.colorbar(shrink=0.6)

        #     plt.contour(T1,T2,ML_loss, levels=10, colors='gray', alpha=0.5)
        
        #     if u_rs[i]==3.7:
        #         plt.scatter([0.18], [0.1], marker = '*', s=200, edgecolor = 'black', color='lightgreen', label = 'Analytical Fitting')
        #         plt.legend(fontsize=17)

        #     plt.xlabel('$t_1$ (eV)', fontsize=15)
        #     plt.ylabel('$t_2/t_1$ (eV)', fontsize=15)
        #     plt.savefig(graph_dir+f'/{ML_model}_loss_landscape_u={u_rs[i]}_Norm={Norm}.png')
        #     #plt.show()




def Avg_Loss_Landscape(test_x,test_y,test_energy,ML_model,Exp_Load,Norm,graph_dir):
    u_rs=[3.7]
    grid=15
    for i in range(len(u_rs)):
        TB_loss=np.zeros((grid,grid))
        ML_loss=np.zeros((grid,grid))
        t1s=np.linspace(0.001,0.3,grid)
        t2_rs=np.linspace(0,0.2,grid)
        for j in tqdm(range(grid)):
            for k in range(grid):
                for l in range(len(test_x)):
                    TB,ML=Calculate_Loss(test_x[l],test_y[l],test_energy[l],
                                                                 t1s[j],t2_rs[k],u_rs[i],ML_model,
                                                                 Exp_Load, Norm)
                    TB_loss[j,k]+=TB
                    ML_loss[j,k]+=ML
                ML_loss[j,k]=ML_loss[j,k]/len(test_x)
                TB_loss[j,k]=TB_loss[j,k]/len(test_y)
        T1,T2=np.meshgrid(t1s,t2_rs)
        plt.figure(figsize=(8, 8), dpi=100)
        plt.imshow(TB_loss, cmap='viridis_r', extent=[0.01,0.3,0,0.2],origin='lower', vmin=0.2, vmax=0.8)
        plt.colorbar(shrink=0.6)

        plt.contour(T1,T2,TB_loss, levels=10, colors='gray', alpha=0.5)
        
        if u_rs[i]==3.7:
            plt.scatter([0.18], [0.1], marker = '*', s=200, edgecolor = 'black', color='lightgreen', label = 'Analytical Fitting')
            plt.legend(fontsize=17)
        plt.xlabel('$t_1$ (eV)', fontsize=15)
        plt.ylabel('$t_2/t_1$ (eV)', fontsize=15)
        plt.savefig(graph_dir+f'/TB_loss_landscape_u={u_rs[i]}_Norm={Norm}.png')

        if ML_model is not False:
            plt.figure(figsize=(8, 8), dpi=100)
            plt.imshow(ML_loss, cmap='viridis_r', extent=[t1s[0],t1s[-1], t2_rs[0],t2_rs[-1]],origin='lower', vmin=0.2, vmax=0.8)
            plt.colorbar(shrink=0.6)

            plt.contour(T1,T2,ML_loss, levels=10, colors='gray', alpha=0.5)
        
            if u_rs[i]==3.7:
                plt.scatter([0.18], [0.1], marker = '*', s=200, edgecolor = 'black', color='lightgreen', label = 'Analytical Fitting')
                plt.legend(fontsize=17)

            plt.xlabel('$t_1$ (eV)', fontsize=15)
            plt.ylabel('$t_2/t_1$ (eV)', fontsize=15)
            plt.savefig(graph_dir+f'/{ML_model}_loss_landscape_u={u_rs[i]}_Norm={Norm}.png')
            #plt.show()


def Plot_Loss():
    ML_model='model1'
    u=3.7
    E=80
    graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_Band/{E}ev'
    TB_loss1=np.load(graph_dir+'/'+f'{ML_model}_loss_u={u}.npy')

    E=150
    graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_Band/{E}ev'
    TB_loss2=np.load(graph_dir+'/'+f'{ML_model}_loss_u={u}.npy')

    E=75
    graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_FS/{E}ev'
    TB_loss3=np.load(graph_dir+'/'+f'{ML_model}_loss_u={u}.npy')

    E=80
    graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_FS/{E}ev'
    TB_loss4=np.load(graph_dir+'/'+f'{ML_model}_loss_u={u}.npy')

    E=90
    graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_FS/{E}ev'
    TB_loss5=np.load(graph_dir+'/'+f'{ML_model}_loss_u={u}.npy')

    E=150
    graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_FS/{E}ev'
    TB_loss6=np.load(graph_dir+'/'+f'{ML_model}_loss_u={u}.npy')

    E=155
    graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_FS/{E}ev'
    TB_loss7=np.load(graph_dir+'/'+f'{ML_model}_loss_u={u}.npy')

    grid=15
    t1s=np.linspace(0.001,0.3,grid)
    t2_rs=np.linspace(0,0.2,grid)
    #TB_loss_all=np.stack([TB_loss1,TB_loss2,TB_loss3,TB_loss4,TB_loss5,TB_loss6,TB_loss7],axis=0)
    #print(TB_loss_all.shape)
    #TB_loss=np.max(TB_loss_all,axis=0)
    #TB_loss=(TB_loss1+TB_loss2+TB_loss3+TB_loss4+TB_loss5+TB_loss6+TB_loss7)/7.0
    TB_loss=(TB_loss1*23616+TB_loss2*16443+TB_loss3*1296+TB_loss4*1225+TB_loss5*1122+TB_loss6*625+TB_loss7*600)/(23616+16443+1296+1225+1122+625+600)
    
    
    
    T1,T2=np.meshgrid(t1s,t2_rs)
    
    min_index = np.unravel_index(np.argmin(TB_loss), TB_loss.shape)
    print(min_index)
    min_value = TB_loss[min_index]

    plt.figure(figsize=(8, 8), dpi=100)

    plt.imshow(TB_loss, cmap='viridis_r',extent=[-0.0056, 0.3066, -0.0066, 0.2066],origin='lower', vmin=0.0, vmax=0.8)
    plt.colorbar(shrink=0.6)
    
    plt.contour(T1,T2,TB_loss, levels=[0.1], colors='red', alpha=0.5)
    
    plt.scatter(0.128, 0.059, marker='o', color='yellow', s=100, edgecolor='black', label='Projected ML Fitting')
    
    plt.scatter([0.18], [0.1], marker = '*', s=200, edgecolor = 'black', color='lightgreen', label = 'Analytical Fitting')
    plt.legend(fontsize=17)
    plt.xlabel('$t_1$ (eV)', fontsize=15)
    plt.ylabel('$t_2/t_1$ (eV)', fontsize=15)
    graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_combine'
    plt.savefig(graph_dir+f'/{ML_model}_Weightedloss_u={u}.png')




#Plot_Loss()

current_time = datetime.datetime.now()
print("Current Time:", current_time.strftime("%Y-%m-%d %H:%M:%S"))
test_x=[]
test_y=[]
test_energy=[]
Norm=False
Cut=True
V=12

t1=0.128
t2_r=0.059
u_r=3.763

TB_loss_all=[]
Datasize=[]
E=150
momentum,energy,M,test_x1,test_y1,test_energy1=Get_Band(E,V,Cut,Norm)
test_energy1=np.array(test_energy1,dtype=np.float32)

TB_loss=Calculate_Loss(test_x1,test_y1,test_energy1,t1,t2_r,u_r,ML_model=False)
TB_loss_all.append(TB_loss[0])
Datasize.append(test_x1.shape[0])
# print(test_x1.shape)
# graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_Band/{E}ev'
# if not os.path.exists(graph_dir):
#     os.makedirs(graph_dir)
# Loss_Landscape(test_x1,test_y1,test_energy1,ML_model='model6',graph_dir=graph_dir)


E=80
momentum,energy,M,test_x1,test_y1,test_energy1=Get_Band(E,V,Cut,Norm)
test_energy1=np.array(test_energy1,dtype=np.float32)
TB_loss=Calculate_Loss(test_x1,test_y1,test_energy1,t1,t2_r,u_r,ML_model=False)
TB_loss_all.append(TB_loss[0])
Datasize.append(test_x1.shape[0])
# print(test_x1.shape)
# graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_Band/{E}ev'
# if not os.path.exists(graph_dir):
#     os.makedirs(graph_dir)
# Loss_Landscape(test_x1,test_y1,test_energy1,ML_model='model6',graph_dir=graph_dir)


E=90
BZ='1st'
kx,ky,M,test_x2,test_y2=Mirror(E,V,BZ,Cut,Norm)
test_energy2=np.zeros((test_y2.shape[0]))

TB_loss=Calculate_Loss(test_x2,test_y2,test_energy2,t1,t2_r,u_r,ML_model=False)
TB_loss_all.append(TB_loss[0])
Datasize.append(test_x2.shape[0])
# print(test_x2.shape)
# graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_FS/{E}ev'
# if not os.path.exists(graph_dir):
#     os.makedirs(graph_dir)
# Loss_Landscape(test_x2,test_y2,test_energy2,ML_model='model6',graph_dir=graph_dir)


E=[75,80,150,155]
BZ='1st'

for i in range(len(E)):
        kx,ky,M,test_x2,test_y2=Get_FS(E[i],V,BZ,Cut,Norm)
        test_energy2=np.zeros((test_y2.shape[0]))
        TB_loss=Calculate_Loss(test_x2,test_y2,test_energy2,t1,t2_r,u_r,ML_model=False)
        TB_loss_all.append(TB_loss[0])
        Datasize.append(test_x2.shape[0])
TB_loss_all=np.array(TB_loss_all)
Datasize=np.array(Datasize)
print(TB_loss_all.shape)

total_data=0
for i in range(len(TB_loss_all)):
    TB_loss+= TB_loss_all[i]*Datasize[i]
    total_data += Datasize[i]

print(f'Weighted Loss: {TB_loss/total_data}')