#export PYTHONPATH=/blue/cjia1/yuzhang1/Tensorflow
import argparse
import tensorflow as tf
#from model import siren_model
from config import ARPES
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from matplotlib import pyplot as plt
from utils import Load_ExpData
from utils import Plot_FS
from utils import Concat_Data
from utils import Reshape_M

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

def Predict():
    E=80
    t1=0.18
    t2=0.1
    u=3.7
    dir=f'/blue/cjia1/yuzhang1/Tensorflow/work_data/data/ARPES/Experiment/raw/{E}ev_1st'
    kx,ky,test_x,test_y=Load_ExpData(E,dir,True,True)

    graph_dir='/blue/cjia1/yuzhang1/Tensorflow/work_data/graph/FS'
    # #print(kx.shape)
    # M_TB=FS_simulation(kx,ky,E,t1,t2,u)
    # Plot_FS(kx,ky,M_TB,graph_dir+'/'+f'TB_{t1}_{t2}_{u}.jpg')

    model=keras.models.load_model('/blue/cjia1/yuzhang1/Tensorflow/work_data/model/ARPES/model.h5',custom_objects={'sin': tf.math.sin})
    train_x=Concat_Data(kx,ky,E,t1,t2,u)
    train_y=model.predict(train_x)
    M_ML=Reshape_M(kx,ky,train_y)
    Plot_FS(kx,ky,M_ML,graph_dir+'/'+f'ML_{t1}_{t2}_{u}.jpg')

if __name__ == "__main__":
    Test_ARPES_model()
