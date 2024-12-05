import numpy as np
import time
from numba import jit
from tqdm import tqdm
import json

@jit
def FS_simulation(kx,ky,E,t1,t2,u,grid):
    # TB parameters
    # Physical constants
    kB = 1.38e-23
    eV = 1.6e-19
    # Photon energy and inner potential
    V = 12
    # Initialize arrays
    #M = np.zeros((grid, grid))
    data=[]
    for i in range(grid):
        for j in range(grid):
            kxi = kx[i]
            kyj = ky[j]
            z0 = np.sqrt(0.4 * (E - 4.4 + V) - kxi**2 - kyj**2)
            M1=0
            M2=0
            for k in range(51):
                zk = z0 + 0.004 * (k - 26)
                a = -t1 * (np.cos(np.pi * kxi) + np.cos(np.pi * kyj) + 4 * np.cos(np.pi * zk)) \
                    - 4 * t2 * (np.cos(np.pi * kxi) * np.cos(np.pi * kyj) 
                            - 2 * np.cos(np.pi * kxi) * np.cos(np.pi * zk) 
                            - 2 * np.cos(np.pi * kyj) * np.cos(np.pi * zk)) + u
                d = -t1 * (3 * np.cos(np.pi * kxi) + 3 * np.cos(np.pi * kyj)) \
                    - 4 * t2 * (-3 * np.cos(np.pi * kxi) * np.cos(np.pi * kyj)) + u
                b = -t1 * (np.sqrt(3) * np.cos(np.pi * kyj) - np.sqrt(3) * np.cos(np.pi * kxi)) \
                    - 4 * t2 * (np.sqrt(3) * np.cos(np.pi * kxi) * np.cos(np.pi * zk) 
                            - np.sqrt(3) * np.cos(np.pi * kyj) * np.cos(np.pi * zk))
                p1 = (a + d) / 2.0 - np.sqrt((a - d)**2 + 4 * b**2) / 2.0
                p2 = (a + d) / 2.0 + np.sqrt((a - d)**2 + 4 * b**2) / 2.0
                S1 = 1 / (p1**2 + 0.05**2)
                S2 = 1 / (p2**2 + 0.05**2)
                M1 += S1 / ((zk - z0)**2 + 0.1**2)
                M2 += S2 / ((zk - z0)**2 + 0.1**2)
            data.append([kx[i],ky[j],z0,t1,t2,u,(M1+M2)])
    data=np.array(data)
    #print(data.shape)
    return data


@jit
def Normalization(data):
    #data=np.array(data)
    M_max=np.max(data[:,-1])
    M_min=np.min(data[:,-1])
    data[:,-1]=(data[:,-1]-M_min)/(M_max-M_min)
    return data

def Norm_TBparas(data):
    data[:,3]=(data[:,3])/0.3
    data[:,4]=(data[:,4]-0)/ 0.05
    data[:,5]=(data[:,5]-0.2)/ 0.8
    return data

def Run_all_config(kx,ky,E,t1,t2,u,grid,file):
    # spectral intensity normalized for each config
    with open(file,'a') as f:
            for i in tqdm(range(E.shape[0])):
                for j in range(t1.shape[0]):
                    for k in range(t2.shape[0]):
                        for l in range(u.shape[0]):
                            #start=time.time()
                            data=FS_simulation(kx,ky,E[i],t1[j],t2[k],u[l],grid)## without normalization
                            data=Normalization(data)
                            data=Norm_TBparas(data)
                            #end=time.time()
                            np.savetxt(f,data)


def Generate_Dataset():
    E=np.random.uniform(70,160,size=12)
    t1=np.random.uniform(0,0.3,size=12)
    t2=np.random.uniform(0,0.05,size=12)
    u=np.random.uniform(0.2,1.0,size=12)
    work_dir='/blue/cjia1/yuzhang1/Tensorflow/work_data/data/ARPES/Norm_TBparas'
    params={
        "Photon Energy Range":[70,160],
        "Photon Energy":E,
        "t1 Range":[0,0.3],
        "t1":t1,
        "t2 Range":[0,0.05],
        "t2":t2,
        "u Range":[0.2,1.0],
        "u":u

    }
    with open(work_dir+'/'+"params.txt", "a") as f:
        for key, value in params.items():
            f.write(f"{key}:{value}\n")

    para_size=len(E)*len(t1)*len(t2)*len(u)
    grid=201
    kx = np.linspace(-3, 1, grid)
    ky = np.linspace(-1, 3, grid)
    total_size=para_size*grid*grid
    print('Total size for dataset:'+str(total_size))
    print("--------Begin Generate Dataset---------")

    file=work_dir+'/'+'Kxyz_12Para_201Grid_Norm.txt'

    Run_all_config(kx,ky,E,t1,t2,u,grid,file)
    #print('Time for Each Calculation:'+ str(Time))
    #np.save('/blue/cjia1/yuzhang1/ARPES/Dataset/Dataset.npy',dataset)
    print('Saved successfully!')

    dataset=np.loadtxt(file)
    print('Loaded successfully!')
    print('dataset_size:'+str(dataset.shape))
    #print(dataset)
    
    print('---------Begin shuffle and split data---------')
    #np.random.seed(10)
    np.random.shuffle(dataset)

    train_ratio = 0.8
    val_ratio = 0.1
    #test_ratio = 0.1

    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    #test_size = total_size - train_size - val_size
    x_train_dataset=dataset[:train_size,:-1]
    x_val_dataset=dataset[train_size:(train_size+val_size),:-1]
    x_test_dataset=dataset[(train_size+val_size):,:-1]
    y_train_dataset=dataset[:train_size,-1]
    y_val_dataset=dataset[train_size:(train_size+val_size),-1]
    y_test_dataset=dataset[(train_size+val_size):,-1]
    np.savez(work_dir+'/'+'Kxyz_12Para_201Grid_Norm.npz',train_x=x_train_dataset,valid_x=x_val_dataset,test_x=x_test_dataset,\
            train_y=y_train_dataset, valid_y=y_val_dataset,test_y=y_test_dataset)
    #print(x_test_dataset)
    #print(y_test_dataset)
    print('Finished Generating Dataset')


if __name__ == "__main__":
    Generate_Dataset()

