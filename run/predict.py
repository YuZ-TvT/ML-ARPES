import sys
sys.path.append('/blue/cjia1/yuzhang1/Tensorflow')
import argparse
import tensorflow as tf
from config import ARPES
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from matplotlib import pyplot as plt
from utils import Load_ExpData
from utils import Plot_FS
from utils import Concat_Data
from utils import Reshape_M,FS_simulation


def Test_ARPES_model():
    '''
    shift kx,ky grid 
    Plot Exp & Predicted data
    ''' 
    #model = load_model('path_to_your_model.h5', custom_objects={'sin': tf.math.sin})
    model=keras.models.load_model('/blue/cjia1/yuzhang1/Tensorflow/work_data/model/ARPES/model.h5',custom_objects={'sin': tf.math.sin})
    print("Loaded Model")
    data = np.load('/blue/cjia1/yuzhang1/Tensorflow/work_data/data/ARPES/Test/Shift_80eV.npz')
    x=data["x"]
    y=data["y"]
    y_pre=model.predict(x)
    print(x.shape)
    print(y_pre.shape)
    grid=200
    M = np.zeros((grid, grid))
    M_pre = np.zeros((grid, grid))
    kx_va = np.linspace(-2.99, 0.99, grid)
    ky_va = np.linspace(-0.99, 2.99, grid)
    for i in range(grid):
        for j in range(grid):
            M[i,j]=np.log(1+y[(grid*i+j)])
            #M[i,j]=y[(grid*i+j)]
            M_pre[i,j]=y_pre[(grid*i+j)]

    # print(M[0:10,0])
    # print(M_pre[0:10,0])

    kx, ky = np.meshgrid(kx_va, ky_va)
    #cmap = LinearSegmentedColormap.from_list('custom_map', [[1 - 0.01 * i, 1 - 0.01 * i, 1 - 0.00 * i] for i in range(100)])
    M=M.T
    M_pre=M_pre.T

    fig=plt.figure()
    ax1=fig.add_subplot(121)
    surf1 = ax1.imshow(M, extent=[-3, 1, -1, 3], origin='lower', cmap='Blues',vmin=np.min(M),vmax=np.max(M),interpolation='bilinear')

    # Add colorbar
    cbar = plt.colorbar(surf1, ax=ax1)
    cbar.set_label('Intensity')

    ax2=fig.add_subplot(122)

    surf2 = ax2.imshow(M_pre, extent=[-3, 1, -1, 3], origin='lower', cmap='Blues',vmin=np.min(M),vmax=np.max(M), interpolation='bilinear')
    cbar = plt.colorbar(surf2, ax=ax2)
    cbar.set_label('Intensity')
    plt.savefig("/blue/cjia1/yuzhang1/Tensorflow/work_data/data/ARPES/Test/Prediction_80eV.jpg")


def Plot_TB(E,t1,t2,u):
    pass


def Predict(E,t1,t2,u,BZ):

    '''plot EXP data'''

    graph_dir='/blue/cjia1/yuzhang1/Tensorflow/work_data/graph/FS'
    dir=f'/blue/cjia1/yuzhang1/Tensorflow/work_data/data/ARPES/Experiment/raw/{E}ev_{BZ}'

    kx,ky,M,test_x,test_y=Load_ExpData(E,dir,True)
    #Plot_FS(kx,ky,M,f'ARPES_{E}eV_{BZ}',graph_dir+'/ARPES/'+f'ARPES_{E}_{BZ}.jpg',False)
    
    M_TB=FS_simulation(kx,ky,E,t1,t2,u)
    M_TB=(M_TB-np.min(M_TB))/(np.max(M_TB)-np.min(M_TB))
    print(np.max(M_TB))
    Plot_FS(kx,ky,M_TB,f'Set3_TB_{E}eV_{BZ}',graph_dir+'/TB/'+f'Set3_TB_{E}_{BZ}.jpg',False)

    # model=keras.models.load_model('/blue/cjia1/yuzhang1/Tensorflow/work_data/model/ARPES/model.h5',custom_objects={'sin': tf.math.sin})
    # train_x=Concat_Data(kx,ky,E,t1,t2,u)
    # train_y=model.predict(train_x) ## 1 dim 
    # M_ML_log=Reshape_M(kx,ky,train_y)
    # M_ML=np.exp(M_ML_log)-1
    # Plot_FS(kx,ky,M_ML,f'ML_{E}eV_t1={t1}_t2={t2}_u={u}',graph_dir+'/'+f'ML_{E}_{t1}_{t2}_{u}_2nd.jpg',True)

def Test_Model(E,t1,t2,u):
    graph_dir='/blue/cjia1/yuzhang1/Tensorflow/work_data/graph/FS'
    model=keras.models.load_model('/blue/cjia1/yuzhang1/Tensorflow/work_data/model/ARPES/model.h5',custom_objects={'sin': tf.math.sin})
    grid=200
    kx = np.linspace(-1.5, 1, grid)
    ky = np.linspace(-1.5, 1, grid)
    M=FS_simulation(kx,ky,E,t1,t2,u)
    M=(M-np.min(M))/(np.max(M)-np.min(M))
    train_x=Concat_Data(kx,ky,E,t1,t2,u)
    train_y=model.predict(train_x) ## 1 dim 
    M_ML_log=Reshape_M(kx,ky,train_y)
    M_ML=np.exp(M_ML_log)-1

    Plot_FS(kx,ky,M,f'TB_{E}eV_t1={t1}_t2={t2}_u={u}',graph_dir+'/ML/'+f'TB_{E}_{t1}_{t2}_{u}.jpg',False)
    Plot_FS(kx,ky,M_ML,f'ML_{E}eV_t1={t1}_t2={t2}_u={u}',graph_dir+'/ML/'+f'ML_{E}_{t1}_{t2}_{u}.jpg',True)
    
    

if __name__ == "__main__":
    
    #E=[70,75,80,90,150,155]
    E=[155]
    for i in range(len(E)):
          Predict(E[i],t1=0.10,t2=0.14,u=3.81,BZ='1st')
    #     Predict(E[i],t1=0.10,t2=0.20,u=3.06,BZ='1st')
    #     #Plot_TB(E[i],t1=0.18,t2=0.1,u=3.7)
            #Plot_TB(E[i],t1=0.10,t2=0.14,u=3.81)
    #     #Plot_TB(E[i],t1=0.10,t2=0.20,u=3.28)
    # E=[80,155]
    # for i in range(len(E)):
    #     #Predict(E[i],t1=0.18,t2=0.1,u=3.7,BZ='2nd')
    #     Predict(E[i],t1=0.10,t2=0.20,u=3.06,BZ='2nd')

    # #Predict(80,t1=0.18,t2=0.1,u=3.7,BZ='3rd')
    # Predict(80,t1=0.10,t2=0.2,u=3.06,BZ='3rd')
    #Predict(155,t1=0.29,t2=0.14,u=3.81,BZ='1st')
    #Test_Model(155,0.08,0.14,3.84)
    #Test_Model(155,0.1,0.01,0.37)
    #Test_Model(80,0.18,0.1,3.7)
    #Test_Model(155,0.1,0.17,3.51)