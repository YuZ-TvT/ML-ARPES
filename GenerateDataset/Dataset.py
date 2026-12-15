import numpy as np
import time
from numba import jit
from tqdm import tqdm
import json
import argparse
import os

@jit
def FS_simulation(kx,ky,E,t1,t2_r,u_r,grid):
    # TB parameters
    t2=t2_r*t1
    u=u_r*t1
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
                zk = z0 + 0.004 * (k - 25)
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
                S1 = 1 / (p1**2 + 0.1**2)
                S2 = 1 / (p2**2 + 0.1**2)
                M1 += S1 / ((zk - z0)**2 + 0.1**2)
                M2 += S2 / ((zk - z0)**2 + 0.1**2)
            data.append([kx[i],ky[j],z0,t1,t2_r,u_r,(M1+M2)/100000])
    data=np.array(data)
    #print(data.shape)
    return data


def Run_all_config(kx,ky,E,t1,t2,u,grid,file):
    ## spectral intensity normalized for each config
    with open(file,'a') as f:
            for i in tqdm(range(E.shape[0])):
                for j in range(t1.shape[0]):
                    for k in range(t2.shape[0]):
                        for l in range(u.shape[0]):
                            #start=time.time()
                            data=FS_simulation(kx,ky,E[i],t1[j],t2[k],u[l],grid)## without normalization
                            #end=time.time()
                            np.savetxt(f,data)
    #print(dataset.shape)
    #print('Time for Each Calculation:'+ str(end-start))
    #return (end-start)

@jit
def TB_Para(n_E,n_t1,n_t2,n_u):
    E=np.random.uniform(70,160,size=(n_E))
    t1=np.random.uniform(0.45,0.55,size=n_t1)
    t1=np.linspace(0.45, 0.55, n_t1) + np.random.normal(0.0, 0.01, n_t1)
    t2=np.random.uniform(0,0.2,size=n_t2)
    # t1=np.linspace(0.001,0.25,n_t1) #0.18
    # t2=np.linspace(0,0.2,n_t2) #0.1
    u=np.random.uniform(2.5,4.5,size=(n_u)) #3.7
    return E,t1,t2,u



def Generate_Dataset(work_dir='../work_data/data/TB/NiNdO3'):
    #E,t1,t2,u=TB_Para(1,1,1,1)
    n_paras=12
    E,t1,t2,u=TB_Para(n_paras,5,n_paras,n_paras)

    params={
        "Photon Energy":E,
        "t1":t1,
        "t2":t2,
        "u":u

    }
    with open(work_dir+'/'+"params.txt", "a") as f:
        for key, value in params.items():
            f.write(f"{key}: {value}\n")



    para_size=len(E)*len(t1)*len(t2)*len(u)
    grid=201
    # kx=np.random.uniform(-1,0,grid)
    # ky=np.random.uniform(0,1,grid)
    # kx = np.linspace(-1, 0, grid)
    # ky = np.linspace(0, 1, grid)
    kx = np.linspace(-3, 1, grid)
    ky = np.linspace(-1, 3, grid)
    total_size=para_size*grid*grid
    print('Total size for dataset:'+str(total_size))
    print("--------Begin Generate Dataset---------")

    file=work_dir+'/'+f'Kxyz_{n_paras}Para_{grid}Grid.txt'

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
    np.savez(work_dir+'/'+f'Kxyz_{n_paras}Para_{grid}Grid.npz',train_x=x_train_dataset,valid_x=x_val_dataset,test_x=x_test_dataset,\
            train_y=y_train_dataset, valid_y=y_val_dataset,test_y=y_test_dataset)
    #print(x_test_dataset)
    #print(y_test_dataset)
    print('Finished Generating Dataset')





if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate Dataset Using Tighting Binding Model.')
    parser.add_argument('--work_dir',
                        type=str,
                        default='../work_data/data/TB/Ni_Mn_added',
                        help='Directory Name to Store Dataset')
    args = parser.parse_args()
    if not os.path.exists(args.work_dir):
        os.makedirs(args.work_dir)
    Generate_Dataset(args.work_dir)

