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




def Calculate_Loss(test_x,test_y,test_energy,t1,t2_r,u_r,ML_model,Exp_Load,Norm):

    TB_y=np.zeros((test_y.shape))
    #print(test_x.shape)
    t2=t2_r*t1
    u=u_r*t1
    for i in range(test_x.shape[0]):
        kx=test_x[i,0]
        ky=test_x[i,1]
        kz=test_x[i,2]
        TB_y[i]=Spectral_Intensity(kx,ky,kz,t1,t2,u-test_energy[i])
    #TB_y=(TB_y-np.min(TB_y))/(np.max(TB_y)-np.min(TB_y))
    if Norm:
        TB_y=(TB_y-np.min(TB_y))/(np.max(TB_y)-np.min(TB_y))
    if Exp_Load:
        #test_y=np.exp(test_y)-1
        TB_y=np.exp(TB_y)-1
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
        # if Norm:
        #     if Exp_Load:
        #         ML_y=np.log(ML_y+1)
        #         ML_y=(ML_y-np.min(ML_y))/(np.max(ML_y)-np.min(ML_y))
        #         ML_y=np.exp(ML_y)-1
        #     else:
        #         ML_y=(ML_y-np.min(ML_y))/(np.max(ML_y)-np.min(ML_y))
        ML_loss=correlation_loss(test_y,ML_y)
        return TB_loss, ML_loss
    return TB_loss,0


    


def predict_TB_paras(E,BZ,test_x,test_y,test_energy,ML_model):
        graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/TB_Paras/'
        dir=graph_dir+f'{ML_model}/'
        if not os.path.exists(dir):
             os.makedirs(dir)

        model=keras.models.load_model(f'/blue/cjia1/yuzhang1/ARPES/work_data/model/ARPES/{ML_model}.h5',custom_objects={'sin': tf.math.sin})
        
        metrics=optimize_surrogate(
        test_x,
        test_y,
        model,
        learning_rate=0.001,
        batch_size=4902,
        max_iter=3000,
        fixed_start=True,
        set_seed=False,
        )
        min_loss, min_loss_t1, min_loss_t2, min_loss_u = metrics[np.argmin(metrics[:, 0])]
        #t1,t2,u=unnorm_TBparas(min_loss_T1,min_loss_T2,min_loss_U)
        # t2_r=t2/t1
        # u_r=u/t1
        t1=min_loss_t1
        t2_r=min_loss_t2
        u_r=min_loss_u
        print(min_loss, t1,t2_r,u_r)
        params={
        "E":E,
        "BZ":BZ,
        "min_loss":min_loss,
        "t1":t1,
        "t2_r":t2_r,
        "u_r":u_r  
        }
        with open(dir+'/'+f"paras.txt", "a") as f:
                for key, value in params.items():
                        f.write(f"{key}: {value}\n")
                f.write('\n')
        max_iter=3000
        plt.figure()
        plt.plot(np.arange(0, max_iter), 1 - metrics[:, 0], alpha=0.9)
        plt.xlabel("Number of Iterations")
        plt.ylabel("Correlation function")
        plt.savefig(dir+f"/Loss_{E}_{BZ}.jpg")

        plt.figure()
        plt.plot(np.arange(0, max_iter), metrics[:, 1], alpha=0.9)
        plt.xlabel("Number of Iterations")
        plt.ylabel(r"${t_1}$")
        plt.savefig(dir+f"/t1_{E}_{BZ}.jpg")

        plt.figure()
        plt.plot(np.arange(0, max_iter), metrics[:, 2], alpha=0.9)
        plt.xlabel("Number of Iterations")
        plt.ylabel(r"${t_2/t_1}$")
        plt.savefig(dir+f"/t2_{E}_{BZ}.jpg")

        plt.figure()
        plt.plot(np.arange(0, max_iter), metrics[:, 3], alpha=0.9)
        plt.xlabel("Number of Iterations")
        plt.ylabel(r"${u/t_1}$")
        plt.savefig(dir+f"/u_{E}_{BZ}.jpg")





def Loss_Landscape(test_x,test_y,test_energy,ML_model,Exp_Load,Norm,graph_dir):
    u_rs=[3.7,3.5,3.9]
    grid=15
    for i in range(len(u_rs)):
        TB_loss=np.zeros((grid,grid))
        ML_loss=np.zeros((grid,grid))
        t1s=np.linspace(0.01,0.3,grid)
        t2_rs=np.linspace(0,0.2,grid)
        for j in tqdm(range(grid)):
            for k in range(grid):
                TB_loss[j,k], ML_loss[j,k]=Calculate_Loss(test_x,test_y,test_energy,t1s[j],t2_rs[k],u_rs[i],ML_model,Exp_Load,Norm)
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

def Max_Loss_Landscape():
     pass



current_time = datetime.datetime.now()
print("Current Time:", current_time.strftime("%Y-%m-%d %H:%M:%S"))



Norm=True
Cut=True
V=12


'''
Load Ek dispersion
'''
E=150
momentum,energy,M,test_x1,test_y1,test_energy1=Get_Band(E,V,Cut,Norm)
test_energy1=np.array(test_energy1,dtype=np.float32)
graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_Band/{E}ev'
if not os.path.exists(graph_dir):
    os.makedirs(graph_dir)
Loss_Landscape(test_x1,test_y1,test_energy1,ML_model=False,Exp_Load=False,Norm=Norm,graph_dir=graph_dir)

E=80
momentum,energy,M,test_xi,test_yi,test_energyi=Get_Band(E,V,Cut,Norm)
test_energyi=np.array(test_energyi,dtype=np.float32)
graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_Band/{E}ev'
if not os.path.exists(graph_dir):
    os.makedirs(graph_dir)
Loss_Landscape(test_xi,test_yi,test_energyi,ML_model=False,Exp_Load=False,Norm=Norm,graph_dir=graph_dir)



Norm=False
Cut=True
V=12


'''
Load Ek dispersion
'''
E=150
momentum,energy,M,test_x1,test_y1,test_energy1=Get_Band(E,V,Cut,Norm)
test_energy1=np.array(test_energy1,dtype=np.float32)
graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_Band/{E}ev'
if not os.path.exists(graph_dir):
    os.makedirs(graph_dir)
Loss_Landscape(test_x1,test_y1,test_energy1,ML_model=False,Exp_Load=False,Norm=Norm,graph_dir=graph_dir)

E=80
momentum,energy,M,test_xi,test_yi,test_energyi=Get_Band(E,V,Cut,Norm)
test_energyi=np.array(test_energyi,dtype=np.float32)
graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_Band/{E}ev'
if not os.path.exists(graph_dir):
    os.makedirs(graph_dir)
Loss_Landscape(test_xi,test_yi,test_energyi,ML_model=False,Exp_Load=False,Norm=Norm,graph_dir=graph_dir)



test_x1=np.concatenate((test_x1,test_xi),axis=0)
test_y1=np.concatenate((test_y1,test_yi),axis=0)
test_energy1=np.concatenate((test_energy1,test_energyi))
print(test_energy1.shape)


'''
Load Fermi Surface
'''

# E=[75,80,90,150,155]
# BZ='1st'
# kx,ky,M,test_x2,test_y2=Get_FS(E[0],V,BZ,Cut,Norm)
# test_energy2=np.zeros((test_y2.shape[0]))
# graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_FS/{E[0]}ev'
# if not os.path.exists(graph_dir):
#     os.makedirs(graph_dir)
# Loss_Landscape(test_x2,test_y2,test_energy2,ML_model=False,Exp_Load=False,Norm=Norm,graph_dir=graph_dir)
# print(test_energy2.shape)
# for i in range(1,len(E)):
#         kx,ky,M,test_xi,test_yi=Get_FS(E[i],V,BZ,Cut,Norm)
#         test_energyi=np.zeros((test_yi.shape[0]))
#         graph_dir=f'/blue/cjia1/yuzhang1/ARPES/work_data/graph/loss_FS/{E[i]}ev'
#         if not os.path.exists(graph_dir):
#             os.makedirs(graph_dir)
#         Loss_Landscape(test_xi,test_yi,test_energyi,ML_model=False,Exp_Load=False,Norm=Norm,graph_dir=graph_dir)
#         print(test_energyi.shape)
#         test_x2=np.concatenate((test_x2,test_xi),axis=0)
#         test_y2=np.concatenate((test_y2,test_yi),axis=0)
#         test_energy2=np.concatenate((test_energy2,test_energyi))
# print(test_energy2.shape)





#predict_TB_paras('Without_70','FS',test_x2,test_y2,test_energy2.reshape(-1,1),ML_model='model1')

# t1s=[0.06,0.02]
# t2_rs=[0.0,0.03]
# u_rs=[3.91,3.9]
# for i in range(2):
#     TB_loss, ML_loss=Calculate_Loss(test_x2,test_y2,test_energy2,t1s[i],t2_rs[i],u_rs[i],ML_model='model1',Exp_Load=False,Norm=True,
#                                     graph_dir=graph_dir)
#     print(f't1={t1s[i]},t2_r={t2_rs[i]},u_r={u_rs[i]}')
#     print(TB_loss)
#     print(ML_loss)
# Loss_Landscape(test_x2,test_y2,test_energy2,ML_model='model1',Exp_Load=False)






# ######################################################################################
# # predict TB parameters

# # repeat=10
# # test_x2=np.tile(test_x2,(repeat,1))
# # #print(test_x2.shape)
# # test_y2=np.tile(test_y2,repeat)
# # test_energy2=np.tile(test_energy2,repeat)


# test_x=np.concatenate((test_x1,test_x2),axis=0)
# test_y=np.concatenate((test_y1,test_y2),axis=0)
# test_energy=np.concatenate((test_energy1,test_energy2))


# test_energy=test_energy.reshape(-1,1)

# # test_y1=np.exp(test_y1)-1
# test_y2=np.exp(test_y2)-1
# predict_TB_paras('80_150','Ek',test_x1,test_y1,test_energy1.reshape(-1,1),ML_model='model4')
# predict_TB_paras('Without_70','FS',test_x2,test_y2,test_energy2.reshape(-1,1),ML_model='model1')
# predict_TB_paras('Without_70','FS+Ek',test_x,test_y,test_energy,ML_model='model1')
current_time = datetime.datetime.now()


print("Current Time:", current_time.strftime("%Y-%m-%d %H:%M:%S"))

