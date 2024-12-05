import numpy as np
import time
from numba import jit
from tqdm import tqdm
import json


'''
Norm for different t1 t2 E V
'''

@jit
def FS_simulation(kx,ky,E,V,t1,t2_r,u_r,grid):
    # TB parameters
    # Physical
    t2=t2_r*t1
    u=u_r*t1
    kB = 1.38e-23
    eV = 1.6e-19
    # Photon energy and inner potential
    #V = 12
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
            data.append([kx[i],ky[j],z0,t1,t2_r,u_r,(M1+M2)])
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


def Run_Config_NormU(kx,ky,E,V,t1,t2_r,u_r,grid,file):
    # spectral intensity normalized for each config
    with open(file,'a') as f:
            for i in tqdm(range(E.shape[0])):
                for j in range(V.shape[0]):
                    for k in range(t1.shape[0]):
                        for l in range(t2_r.shape[0]):
                            data_all=[]
                            for m in range(u_r.shape[0]):
                                #start=time.time()
                                data=FS_simulation(kx,ky,E[i],V[j],t1[k],t2_r[l],u_r[m],grid)## without normalization
                                data_all.append(data)
                            data_all=np.concatenate(data_all,axis=0)
                            data_all=Normalization(data_all)
                            #end=time.time()
                            np.savetxt(f,data_all)

def Run_Config_NormEVU(kx,ky,E,V,t1,t2_r,u_r,grid,file):
    # spectral intensity normalized for each config
    with open(file,'a') as f:
            for i in tqdm(range(t1.shape[0])):
                for j in range(t2_r.shape[0]):
                    data_all=[]
                    for k in range(E.shape[0]):
                        for l in range(V.shape[0]):
                            for m in range(u_r.shape[0]):
                                #start=time.time()
                                data=FS_simulation(kx,ky,E[k],V[l],t1[i],t2_r[j],u_r[m],grid)## without normalization
                                data_all.append(data)
                    data_all=np.concatenate(data_all,axis=0)
                    data_all=Normalization(data_all)
                    #end=time.time()
                    np.savetxt(f,data_all)


def Generate_Dataset():
    E=np.array([75,80,90,150,155])
    #print(E.shape[0])
    V=np.random.uniform(7,15,size=16) #16
    t1=np.random.uniform(0,0.25,size=12) #12
    t2_r=np.random.uniform(0,0.2,size=16) #16
    u_r=np.random.uniform(2,4,size=16) #16
    
    work_dir='/blue/cjia1/yuzhang1/Tensorflow/work_data/data/ARPES/Norm'
    params={
        "Photon Energy":E,
        "Inner Potential Range":[7,15],
        "Inner Potential":V,
        "t1 Range":[0,0.25],
        "t1":t1,
        "t2_r Range":[0,0.2],
        "t2_r":t2_r,
        "u_r Range":[2,4],
        "u_r":u_r

    }
    with open(work_dir+'/'+"params_Norm_EVU.txt", "a") as f:
        for key, value in params.items():
            f.write(f"{key}:{value}\n")

    para_size=len(E)*len(V)*len(t1)*len(t2_r)*len(u_r)
    grid=51
    kx = np.linspace(-1, 0, grid)
    ky = np.linspace(0, 1, grid)
    total_size=para_size*grid*grid
    print('Total size for dataset:'+str(total_size))
    print("--------Begin Generate Dataset---------")

    file=work_dir+'/'+'Kxyz_Norm_Diff_EVU.txt'
    
    Run_Config_NormEVU(kx,ky,E,V,t1,t2_r,u_r,grid,file)
    
    print('Saved successfully!')

    dataset=np.loadtxt(file)
    #print(np.max(dataset[:,6]))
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
    np.savez(work_dir+'/'+'Kxyz_Norm_Diff_EVU.npz',train_x=x_train_dataset,valid_x=x_val_dataset,test_x=x_test_dataset,\
            train_y=y_train_dataset, valid_y=y_val_dataset,test_y=y_test_dataset)
    #print(x_test_dataset)
    #print(y_test_dataset)
    print('Finished Generating Dataset')


if __name__ == "__main__":
    Generate_Dataset()

