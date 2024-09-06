import sys
sys.path.append('/blue/cjia1/yuzhang1/Tensorflow')
import numpy as np
import argparse
import tensorflow as tf
import time
from tqdm import tqdm
from utils import optimize_surrogate
from utils import FS_simulation
from tensorflow import keras
from matplotlib import pyplot as plt
from utils import Load_ExpData
from utils import Plot_FS
from utils import Concat_Data
from utils import Reshape_M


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

max_iter=2000
metrics=optimize_surrogate(
        test_x,
        test_y,
        model,
        learning_rate=0.01,
        batch_size=2048,
        max_iter=2000,
        fixed_start=True,
        set_seed=False,
        )
min_loss, min_loss_t1, min_loss_t2, min_loss_u = metrics[np.argmin(metrics[:, 0])]
print(min_loss, min_loss_t1, min_loss_t2, min_loss_u)
plt.figure()
plt.plot(np.arange(0, max_iter), 1 - metrics[:, 0], alpha=0.9)
plt.xlabel("Number of Iterations")
plt.ylabel("Correlation function")
plt.savefig(f"/blue/cjia1/yuzhang1/Tensorflow/work_data/graph/TB_Paras/Loss_{E}.jpg")

plt.figure()
plt.plot(np.arange(0, max_iter), metrics[:, 1], alpha=0.9)
plt.xlabel("Number of Iterations")
plt.ylabel("t1")
plt.savefig(f"/blue/cjia1/yuzhang1/Tensorflow/work_data/graph/TB_Paras/t1_{E}.jpg")

plt.figure()
plt.plot(np.arange(0, max_iter), metrics[:, 2], alpha=0.9)
plt.xlabel("Number of Iterations")
plt.ylabel("t2")
plt.savefig(f"/blue/cjia1/yuzhang1/Tensorflow/work_data/graph/TB_Paras/t2_{E}.jpg")

plt.figure()
plt.plot(np.arange(0, max_iter), metrics[:, 3], alpha=0.9)
plt.xlabel("Number of Iterations")
plt.ylabel("u")
plt.savefig(f"/blue/cjia1/yuzhang1/Tensorflow/work_data/graph/TB_Paras/u_{E}.jpg")