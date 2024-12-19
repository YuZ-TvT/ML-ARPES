# Introduction
## Generate Dataset
`python Dataset.py --work_dir NAME`
Using the above command, we could generate the dataset calculated by Tight-Binding Model. You need to specify the storage location of the dataset via `work_dir`. The `.npz` is the shuffled dataset that we used to train ML model.

`TB_Para(n_E,n_t1,n_t2,n_u)`
Through this function, you could change the range of TB parameters and the numbers for each parameters.

## Train ML model
To start training, you could move to '../run' directory
`python train.py --config_file NAME`
Inside config file, you could select different model archetechture, dataloader, hyperparameters and folders where you want to save the log file and model. See ../config/ARPES.py for more details.
After training, you could use `python Plot_LR.py --TB_logs DIR_NAME ` to plot the learning curve. Here the `DIR_NAME` is the path to your tensorboard logs.


## Plot Fermi Surface and Ek Dispersion `Plot_FS_Band.py`
`python Plot_FS_Band.py --graph_dir DIR_NAME1 --Exp_data_dir DIR_NAME2`
Change `DIR_NAME1` to the directory to save all the figures. Change `DIR_NAME2` to the location of experimental data.
At first, using `Get_Band` and `Get_FS` to load experimental data. You could select whether to cut the boundary and change the boundary through `kx_low, kx_high` and so on.
These two function will return kx, ky (or momentum, energy) and spectral intensity. Input them into `Predict_FS` and `Predict_Band`, you could plot the figures. Especially, if you set `ML_model=False`, it will only plot the ARPES data and predictions using TB model.


## Plot Loss Landscape `LossLandscape.py`
Using `Get_FS` `Get_Band` and `Mirror` for E=90eV to load ARPES data.
Input data into `Loss_Landscape()` function to calculate the loss for different t1 t2 or u and save results.
Using `Plot_Loss` to load results plot loss landscape.

## Predict Tight Binding Parameters `Predict_TBparas.py`
Using `Get_FS` `Get_Band` and `Mirror` for E=90eV to load ARPES data.
Concatenate all the ARPES data and `predict_TB_paras(E,BZ,test_x,test_y,test_energy,ML_model)` to optimize TB parameters using trained ML model.

