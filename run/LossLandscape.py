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




def Calculate_TB_Loss(test_x,test_y,test_energy,t1,t2_r,u_r):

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
    return TB_loss



def Calculate_ML_Loss(test_x,test_y,test_energy,t1,t2_r,u_r,ML_model):

    model=keras.models.load_model(f'/blue/cjia1/yuzhang1/ARPES/work_data/model/ARPES/{ML_model}.h5',custom_objects={'sin': tf.math.sin})
    ones_vector = tf.ones(test_x.shape[0])
    #print(ones_vector.shape)
    t1_vector = tf.expand_dims(t1 * ones_vector,axis=-1) # increase dimension
    t2_vector = tf.expand_dims(t2_r * ones_vector,axis=-1)
    #print(t1_vector.shape)
    u_vector = tf.expand_dims(u_r * ones_vector,axis=-1)
    test_energy_r = tf.expand_dims(test_energy/t1,axis=-1)
    #print(test_energy_r.shape)
    
    u_vector=u_vector-test_energy_r
    #print(u_vector.shape)
    x_in = tf.concat((test_x, t1_vector, t2_vector, u_vector), axis=1)
    
    # one=np.ones(test_x.shape[0])
    # t1_r_v=(t1*one).reshape(-1,1)
    # t2_r_v=(t2_r*one).reshape(-1,1)
    # u_r_v=(u_r*one-test_energy/t1).reshape(-1,1)
    # x=np.hstack((test_x,t1_r_v,t2_r_v,u_r_v))
    ML_y=model(x_in)

    ML_loss=correlation_loss(test_y,ML_y)
    return ML_loss



def Loss_Landscape(test_x,test_y,test_energy,ML_model,graph_dir):
    u_rs=[3.763]
    grid=15
    for i in range(len(u_rs)):
        ML_loss=np.zeros((grid,grid))
        TB_loss=np.zeros((grid,grid))
        t1s=np.linspace(0.001,0.3,grid)
        t2_rs=np.linspace(0,0.2,grid)
        for j in tqdm(range(grid)):
            for k in range(grid):
                TB_loss[j,k]=Calculate_TB_Loss(test_x,test_y,test_energy,t1s[j],t2_rs[k],u_rs[i])
                #ML_loss[j,k]=Calculate_ML_Loss(test_x,test_y,test_energy,t1s[j],t2_rs[k],u_rs[i],ML_model)
                
        np.save(graph_dir+'/'+f'{ML_model}_loss_u={u_rs[i]}.npy',ML_loss)



def map_range(value, from_low, from_high, to_low, to_high):
    from_range = from_high - from_low
    to_range = to_high - to_low
    scaled_value = float(value - from_low) / float(from_range)
    return to_low + (scaled_value * to_range)


def Plot_Loss(t1_low,t1_high, t2_low, t2_high, grid, loss_dir,Datasize,u,ML_model):
    loss_all=[]
    E=80
    graph_dir=loss_dir+f'/loss_Band/{E}ev'
    loss_all.append(np.load(graph_dir+'/'+f'{ML_model}_loss_u={u}.npy'))

    E=150
    graph_dir=loss_dir+f'/loss_Band/{E}ev'
    loss_all.append(np.load(graph_dir+'/'+f'{ML_model}_loss_u={u}.npy'))
    
    E_all=[75,80,90,150,155]
    for E in E_all:
        graph_dir=loss_dir+f'/loss_FS/{E}ev'
        loss_all.append(np.load(graph_dir+'/'+f'{ML_model}_loss_u={u}.npy'))

    loss_all=np.array(loss_all)
    
    t1s=np.linspace(t1_low,t1_high,grid)
    t2_rs=np.linspace(t2_low,t2_high,grid)
    
    loss=0
    total_size=0
    for i in range(loss_all.shape[0]):
        loss += Datasize[i]*loss_all[i]
        total_size += Datasize[i]
        
    loss = loss/total_size
    
    
    T1,T2=np.meshgrid(t1s,t2_rs)
    
    min_index = np.unravel_index(np.argmin(loss), loss.shape)
    # print(min_index)
    # min_value = loss[min_index]

    plt.figure(figsize=(8, 8), dpi=100)
    #extent=[0.001, 0.30, 0, 0.20]
    plt.imshow(loss.T ,cmap='plasma_r',origin='lower', vmin=0.0, vmax=0.8)
    plt.colorbar(shrink=0.6)
    plt.scatter([map_range(0.128, t1_low, t1_high, 0, grid-1)], [map_range(0.059, t2_low, t2_high, 0, grid-1)], marker='o', color='yellow', s=100, edgecolor='black', label='ML Fitting')
    plt.scatter([map_range(0.18, t1_low, t1_high, 0, grid-1)], [map_range(0.1, t2_low, t2_high, 0, grid-1)], marker='*', color='lightgreen', s=100, edgecolor='black', label='Projected Analytical Fitting')
    
    plt.contour(loss.T, levels=[0.08], colors='gray', alpha=0.5)
    plt.xticks([map_range(i, t1_low, t1_high, 0, grid-1) for i in [0,0.1,0.2,0.3]], [0,0.1,0.2,0.3])
    plt.yticks([map_range(i, t2_low, t2_high, 0, grid-1) for i in [0,0.05,0.1,0.15,0.2]], [0,0.05,0.1,0.15,0.2])
    plt.legend(fontsize=17)
    
    

    plt.xlabel('$t_1$ (eV)', fontsize=15)
    plt.ylabel('$t_2/t_1$ (eV)', fontsize=15)
    graph_dir=loss_dir+f'/loss_combine'
    plt.savefig(graph_dir+f'/{ML_model}_Weightedloss_u={u}.png')



Datasize=[23616,16443,1296,1225,1122,625,600]
loss_dir='/blue/cjia1/yuzhang1/ARPES/work_data/graph'
Plot_Loss(t1_low=0.001,t1_high=0.3, t2_low=0, t2_high=0.2, grid=15, loss_dir=loss_dir,Datasize=Datasize,u=3.763,ML_model='model1')




#### uncomment the following part to calculate loss for specifical t1 t2 u
'''
current_time = datetime.datetime.now()
print("Current Time:", current_time.strftime("%Y-%m-%d %H:%M:%S"))
test_x=[]
test_y=[]
test_energy=[]
Norm=False
Cut=True
V=12

t1=0.128
t2_r=0.1
u_r=3.763

ML_model='model1'

TB_loss_all=[]
Datasize=[]
E=150
momentum,energy,M,test_x1,test_y1,test_energy1=Get_Band(E,V,Cut,Norm)
test_energy1=np.array(test_energy1,dtype=np.float32)

# graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_Band/{E}ev'
# Loss_Landscape(test_x1,test_y1,test_energy1,ML_model,graph_dir)

TB_loss=Calculate_ML_Loss(test_x1,test_y1,test_energy1,t1,t2_r,u_r,ML_model)
TB_loss_all.append(TB_loss)
Datasize.append(test_x1.shape[0])



E=80
momentum,energy,M,test_x1,test_y1,test_energy1=Get_Band(E,V,Cut,Norm)
test_energy1=np.array(test_energy1,dtype=np.float32)
# graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_Band/{E}ev'
# Loss_Landscape(test_x1,test_y1,test_energy1,ML_model,graph_dir)

#TB_loss=Calculate_TB_Loss(test_x1,test_y1,test_energy1,t1,t2_r,u_r)
TB_loss=Calculate_ML_Loss(test_x1,test_y1,test_energy1,t1,t2_r,u_r,ML_model)
TB_loss_all.append(TB_loss)
Datasize.append(test_x1.shape[0])


E=90
BZ='1st'
kx,ky,M,test_x2,test_y2=Mirror(E,V,BZ,Cut,Norm)
test_energy2=np.zeros((test_y2.shape[0]),dtype=np.float32)
# graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_FS/{E}ev'
# Loss_Landscape(test_x2,test_y2,test_energy2,ML_model,graph_dir)
#TB_loss=Calculate_TB_Loss(test_x2,test_y2,test_energy2,t1,t2_r,u_r)
TB_loss=Calculate_ML_Loss(test_x2,test_y2,test_energy2,t1,t2_r,u_r,ML_model)

TB_loss_all.append(TB_loss)
Datasize.append(test_x2.shape[0])



E=[75,80,150,155]
BZ='1st'

for i in range(len(E)):
        kx,ky,M,test_x2,test_y2=Get_FS(E[i],V,BZ,Cut,Norm)
        test_energy2=np.zeros((test_y2.shape[0]),dtype=np.float32)
        # graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_FS/{E[i]}ev'
        # Loss_Landscape(test_x2,test_y2,test_energy2,ML_model,graph_dir)
        # TB_loss=Calculate_TB_Loss(test_x2,test_y2,test_energy2,t1,t2_r,u_r)
        TB_loss=Calculate_ML_Loss(test_x2,test_y2,test_energy2,t1,t2_r,u_r,ML_model)
        TB_loss_all.append(TB_loss)
        Datasize.append(test_x2.shape[0])
        
        
TB_loss_all=np.array(TB_loss_all)
Datasize=np.array(Datasize)
print(TB_loss_all.shape)

total_data=0
for i in range(len(TB_loss_all)):
    TB_loss+= TB_loss_all[i]*Datasize[i]
    total_data += Datasize[i]

print(f'Weighted Loss: {TB_loss/total_data}')
'''




#### uncomment the following part to calculate losslandscape

'''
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

ML_model='model1'

TB_loss_all=[]
Datasize=[]
E=150
momentum,energy,M,test_x1,test_y1,test_energy1=Get_Band(E,V,Cut,Norm)
test_energy1=np.array(test_energy1,dtype=np.float32)

graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_Band/{E}ev'
Loss_Landscape(test_x1,test_y1,test_energy1,ML_model,graph_dir)

# TB_loss=Calculate_TB_Loss(test_x1,test_y1,test_energy1,t1,t2_r,u_r)
# TB_loss_all.append(TB_loss[0])
# Datasize.append(test_x1.shape[0])



E=80
momentum,energy,M,test_x1,test_y1,test_energy1=Get_Band(E,V,Cut,Norm)
test_energy1=np.array(test_energy1,dtype=np.float32)
graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_Band/{E}ev'
Loss_Landscape(test_x1,test_y1,test_energy1,ML_model,graph_dir)

# TB_loss=Calculate_TB_Loss(test_x1,test_y1,test_energy1,t1,t2_r,u_r)
# TB_loss_all.append(TB_loss[0])
# Datasize.append(test_x1.shape[0])


E=90
BZ='1st'
kx,ky,M,test_x2,test_y2=Mirror(E,V,BZ,Cut,Norm)
test_energy2=np.zeros((test_y2.shape[0]),dtype=np.float32)
graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_FS/{E}ev'
Loss_Landscape(test_x2,test_y2,test_energy2,ML_model,graph_dir)
# TB_loss=Calculate_TB_Loss(test_x2,test_y2,test_energy2,t1,t2_r,u_r)
# TB_loss_all.append(TB_loss[0])
# Datasize.append(test_x2.shape[0])



E=[75,80,150,155]
BZ='1st'

for i in range(len(E)):
        kx,ky,M,test_x2,test_y2=Get_FS(E[i],V,BZ,Cut,Norm)
        test_energy2=np.zeros((test_y2.shape[0]),dtype=np.float32)
        graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_FS/{E[i]}ev'
        Loss_Landscape(test_x2,test_y2,test_energy2,ML_model,graph_dir)
        # TB_loss=Calculate_TB_Loss(test_x2,test_y2,test_energy2,t1,t2_r,u_r)
        # TB_loss_all.append(TB_loss[0])
        # Datasize.append(test_x2.shape[0])
        
        
# TB_loss_all=np.array(TB_loss_all)
# Datasize=np.array(Datasize)
# print(TB_loss_all.shape)

# total_data=0
# for i in range(len(TB_loss_all)):
#     TB_loss+= TB_loss_all[i]*Datasize[i]
#     total_data += Datasize[i]

# print(f'Weighted Loss: {TB_loss/total_data}')

'''
