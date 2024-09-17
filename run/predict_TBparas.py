import sys
sys.path.append('/blue/cjia1/yuzhang1/Tensorflow')
import os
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


def Data_Process(E,BZ):
        dir=f'/blue/cjia1/yuzhang1/Tensorflow/work_data/data/ARPES/Experiment/raw/{E}ev_{BZ}'
        graph_dir='/blue/cjia1/yuzhang1/Tensorflow/work_data/graph/FS'
        kx,ky,M,test_x,test_y=Load_ExpData(E,dir,True)
        return test_x,test_y

def predict_TB(E,BZ,test_x,test_y):
        graph_dir='/blue/cjia1/yuzhang1/Tensorflow/work_data/graph/TB_Paras'
        # #print(kx.shape)
        # M_TB=FS_simulation(kx,ky,E,t1,t2,u)
        # Plot_FS(kx,ky,M_TB,graph_dir+'/'+f'TB_{t1}_{t2}_{u}.jpg')

        model=keras.models.load_model('/blue/cjia1/yuzhang1/Tensorflow/work_data/model/ARPES/model.h5',custom_objects={'sin': tf.math.sin})

        metrics=optimize_surrogate(
        test_x,
        test_y,
        model,
        learning_rate=0.001,
        batch_size=2048,
        max_iter=3000,
        fixed_start=True,
        set_seed=False,
        )
        min_loss, min_loss_t1, min_loss_t2, min_loss_u = metrics[np.argmin(metrics[:, 0])]
        print(min_loss, min_loss_t1, min_loss_t2, min_loss_u)
        params={
        "E":E,
        "BZ":BZ,
        "min_loss":min_loss,
        "t1":min_loss_t1,
        "t2":min_loss_t2,
        "u":min_loss_u  
        }
        with open(graph_dir+'/'+f"paras.txt", "a") as f:
                for key, value in params.items():
                        f.write(f"{key}: {value}\n")
                f.write('\n')
        max_iter=3000
        plt.figure()
        plt.plot(np.arange(0, max_iter), 1 - metrics[:, 0], alpha=0.9)
        plt.xlabel("Number of Iterations")
        plt.ylabel("Correlation function")
        plt.savefig(f"/blue/cjia1/yuzhang1/Tensorflow/work_data/graph/TB_Paras/Loss_{E}_{BZ}.jpg")

        plt.figure()
        plt.plot(np.arange(0, max_iter), metrics[:, 1], alpha=0.9)
        plt.xlabel("Number of Iterations")
        plt.ylabel("t1")
        plt.savefig(f"/blue/cjia1/yuzhang1/Tensorflow/work_data/graph/TB_Paras/t1_{E}_{BZ}.jpg")

        plt.figure()
        plt.plot(np.arange(0, max_iter), metrics[:, 2], alpha=0.9)
        plt.xlabel("Number of Iterations")
        plt.ylabel("t2")
        plt.savefig(f"/blue/cjia1/yuzhang1/Tensorflow/work_data/graph/TB_Paras/t2_{E}_{BZ}.jpg")

        plt.figure()
        plt.plot(np.arange(0, max_iter), metrics[:, 3], alpha=0.9)
        plt.xlabel("Number of Iterations")
        plt.ylabel("u")
        plt.savefig(f"/blue/cjia1/yuzhang1/Tensorflow/work_data/graph/TB_Paras/u_{E}_{BZ}.jpg")
 



# E=80
# BZ='1st'
# test_x,test_y=Data_Process(E,BZ)
# #test_y=np.log(1+test_y)
# predict_TB(E,'1st',test_x,test_y)

# E=80
# BZ=['1st','2nd','3rd']
# test_x,test_y=Data_Process(E,BZ[0])
# for i in range(1,len(BZ)):
#         test_xi,test_yi=Data_Process(E,BZ[i])
#         test_x=np.concatenate((test_x,test_xi),axis=0)
#         test_y=np.concatenate((test_y,test_yi),axis=0)
# test_x=np.array(test_x)
# #print(test_x.shape)
# test_y=np.array(test_y)
# predict_TB(E,'Sum',test_x,test_y)


# E=[70,75,80,90,150,155]
# BZ='1st'
# test_x,test_y=Data_Process(E[0],BZ)
# for i in range(1,len(E)):
#         test_xi,test_yi=Data_Process(E[i],BZ)
#         test_x=np.concatenate((test_x,test_xi),axis=0)
#         test_y=np.concatenate((test_y,test_yi),axis=0)

# test_xi,test_yi=Data_Process(80,'2nd')
# test_x=np.concatenate((test_x,test_xi),axis=0)
# test_y=np.concatenate((test_y,test_yi),axis=0)
# test_xi,test_yi=Data_Process(80,'3rd')
# test_x=np.concatenate((test_x,test_xi),axis=0)
# test_y=np.concatenate((test_y,test_yi),axis=0)
# test_xi,test_yi=Data_Process(155,'2nd')
# test_x=np.concatenate((test_x,test_xi),axis=0)
# test_y=np.concatenate((test_y,test_yi),axis=0)

# predict_TB('Sum','Sum',test_x,test_y)


E=[75,80,150,155]
BZ='1st'
test_x,test_y=Data_Process(E[0],BZ)
for i in range(1,len(E)):
        test_xi,test_yi=Data_Process(E[i],BZ)
        test_x=np.concatenate((test_x,test_xi),axis=0)
        test_y=np.concatenate((test_y,test_yi),axis=0)

test_xi,test_yi=Data_Process(80,'2nd')
test_x=np.concatenate((test_x,test_xi),axis=0)
test_y=np.concatenate((test_y,test_yi),axis=0)
test_xi,test_yi=Data_Process(80,'3rd')
test_x=np.concatenate((test_x,test_xi),axis=0)
test_y=np.concatenate((test_y,test_yi),axis=0)
test_xi,test_yi=Data_Process(155,'2nd')
test_x=np.concatenate((test_x,test_xi),axis=0)
test_y=np.concatenate((test_y,test_yi),axis=0)
predict_TB('Without_70_90','Sum',test_x,test_y)