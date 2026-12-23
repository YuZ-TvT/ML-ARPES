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


## Extract tight-binding parameters and plot the results
All scripts are in `Notebook/corrected_energy/` and use the trained model `work_data/model/Ni_Mn/model_4L_new.h5`.

- `common.py`: loaders for the experimental data and the gradient-based optimisation of the tight-binding parameters (weighted Pearson loss).
- `fit/fit_all.py`, `fit/fit_Mn_m145.py`: fits for Nd$_{1-x}$Sr$_x$NiO$_3$ and La$_{1-x}$Sr$_x$MnO$_3$. The results of the paper are in `fit/fit_results.csv` (Ni row) and `fit/fit_results_Mn_m145.csv` (Mn).
- `fit/plot_Ni_composite.py`, `fit/plot_Mn.py`, `fit/plot_LMO3.py`, `panel_format.py`: figures comparing the ARPES data with the model.
- `losslandscape/losslandscape.py`: loss landscapes in the $(t_1, t_2/t_1)$ plane.
- `low_count_test/low_count_test.py`, `low_count_test/plot.py`: dependence of the fitted parameters on the sampling density.

## Peak-position fit (Supplementary Material)
`Notebook/analytical_fit/analytical_fit.py` fits the same tight-binding model to MDC-derived peak positions
(sum of absolute momentum deviations, differential evolution followed by Nelder-Mead).
`pearson_loss.py`, `plot_comparison_3rows.py` and `plot_landscape_peakfit.py` produce the comparison with the ML fit.

## Experimental data
The ARPES data used for the parameter extraction are in `work_data/data/`; see `work_data/data/README.md` for the layout.

## Note on paths
Several scripts contain absolute paths of the cluster on which they were run; adjust them to your own location.
