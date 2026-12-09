# Tesi Magistrale (Hackaton ML for Climate)

## Running on a SLURM Cluster 🚀

For dask files: 
```
./andes/run.sh ./andes/schedule.sl src/misc/dask_test.py
```

For pytorch lightning files: 
```
./summit/run.sh ./summit/lightning.sl src/pretrain.py
```

For the finetuning, I'm using the following command:
```
./summit/run.sh ./summit/lightning.sl src/finetuning.py
```

#### Folders: 📁

- **datasets**: contains the dataset used for pretraining and finetuning. The main ones are Era5Dataset, IbtracsDataset and MixedDataset.
- **transformers**: contains the vision transformer model, and the building blocks used to create it. Two versions are available: one used for pretraining, and one used for finetuning.
- **utils**: contains the utility functions used to initialize the weights of the foundation model, and configure the training process.
- **misc**: contains some utility scripts, and the dask_test.py file.

## Images: 🌩️

The model is trained on 3D images, with 4 channels (temperature, humidity, u wind speed component, v wind speed component). The images are 32x32 pixels, and the 4 channels are stacked along the height dimension.

Here are some samples of the images used for training:

Temperature | Humidity | Wind Speed
:-------------------------:|:-------------------------:|:-------------------------:
![](benchmarks/display_t.png) | ![](benchmarks/display_h.png) | ![](benchmarks/display_v.png)


## Pre-training: 📈

The vision transformer has been trained on (a subset of) Era5, a dataset of weather forecasts. The dataset is composed of 4 variables: 
- **t**: temperature
- **q**: humidity
- **u**: u wind speed component
- **v**: v wind speed component
- **msl**: mean sea level pressure

Each variable is composed of 3D fields of 32x32 pixels, with 4 height channels. The model has been trained for 200 epochs, with a batch size of 16 (larger batch sizes don't fit into GPU), and a learning rate of 5e-4. 

Here are some samples: 

Loss |  Input       |  Output
:-------------------------:|:-------------------------:|:-------------------------:
![](benchmarks/pretrain_fitness.png) |![](benchmarks/pretraining_in.png)  |  ![](benchmarks/pretraining_out.png)

## Finetuning: 📉

To start the development of a finetuning phase, the model divided between the transformer blocks and the prediction head. All the former modules are frozen, to preserve the weights and the knowledge acquired during the pretraining phase. The prediction head is modified, to allow prediction of a single 32x32 map (which will eventually represent the probability of a tropical storm). 

In some cases, it is useful to also finetune the variable embedding modules (**patch_embedding3d**), to allow the model to adapt to the new dataset.

Here are some samples:

Loss | Input (Wind component) |  Ground Truth        |  Output 
:-------------------------:|:-------------------------:|:-------------------------:|:-------------------------:
![](benchmarks/finetuning_fitness.png) | ![](benchmarks/example_in.png) |![](benchmarks/example_target.png)  |  ![](benchmarks/example_guess.png)

## Results: 📊

After pretraining and finetuning on Era5 dataset, these are the results, in 4 different modalities: 

Variables | Modality | Lead Time | Pretrain | Finetune 
:-:|:-:|:-:|:-:|:-:
4 | standard | 1 hour | 0.0010 LWMSE | 0.0019 MSE 
4 | standard | 6 hours | 0.0121 LWMSE | 0.0030 MSE
5 | standard | 1 hour | 0.0036 LWMSE | ❓ 
5 | standard | 6 hours | 0.0158 LWMSE | ❓ 
3 | vorticity | 1 hour | 0.0041 LWMSE | ❓
3 | vorticity | 6 hours | 0.0153 LWMSE | ❓ 
3 | no humidity | 1 hour  | 0.0018 LWMSE | 0.0030 MSE 
3 | no humidity | 6 hour  | 0.0165 LWMSE | 0.0029 MSE 
4 | half res | 1 hour | 0.0021 LWMSE |  0.0017 MSE
4 | twice size | 1 hours | 0.0023 LWMSE | ❌ MSE 
4 | twice size | 6 hours | 0.068 LWMSE | 0.0168 MSE

## Pretrain Evaluation: 📊

The model has been tested on the forecasting of a single weather variable(temperature). The process consists in comparing the target and prediction images, and computing the mean squared error between them. The model has been tested with lead times of 1hr and 6hr.

Lead time | Resolution | Error (Norm)
:--:|:--:|:--:
1 hour | FULL | 0.0016 LWMSE
6 hours | FULL | 0.0047 LWMSE
1 hour | HALF | 0.0023 LWMSE

Note: the full resolution run was without early stopping, so it probably overfitted on the validation set.

## Iterative Forecasting: 🌧️

The model has been tested on the forecasting of weather variables (temperature, humidity, wind speed) over time. The process consists in feeding the model with the initial conditions of the weather, and then iteratively feeding with the output of the previous iteration. The model has been tested with lead times of 1hr and 6hr.

The loss for the 1 hour lead time experiments behaves as expected, increasing over time. 
It is shown below: 

Loss | Loss for Temperature | Loss for Humidity | Loss for Wind Speed
:-------------------------:|:-------------------------:|:-------------------------:|:-------------------------:
![](benchmarks/iterative_forecasting_avg.png) | ![](benchmarks/iterative_forecasting_t.png) | ![](benchmarks/iterative_forecasting_q.png) | ![](benchmarks/iterative_forecasting_w.png)

The loss for the 6 hour lead time experiments is more unstable, but it is also higher. This is probably due to the fact that the model is not able to capture the long term dependencies of the weather.

Loss | Loss for Temperature | Loss for Humidity | Loss for Wind Speed
:-------------------------:|:-------------------------:|:-------------------------:|:-------------------------:
![](benchmarks/iterative_forecasting_avg_6hr.png) | ![](benchmarks/iterative_forecasting_t_6hr.png) | ![](benchmarks/iterative_forecasting_q_6hr.png) | ![](benchmarks/iterative_forecasting_w_6hr.png)

Here are some samples of the iterative forecasting process:

Target | Guess
:-------------------------:|:-------------------------:
![](benchmarks/iterative_target_1.gif) | ![](benchmarks/iterative_guess_1.gif) |
![](benchmarks/iterative_target_6.gif) | ![](benchmarks/iterative_guess_6.gif) |
![](benchmarks/iterative_target_half.gif) | ![](benchmarks/iterative_guess_half.gif) |

The items on the second row correspond to the 6 hour lead time experiments.
It's clear that the model is able to capture the general trend of the weather, but it is not able to capture the small details, especially for the 6 hour lead time.

### Scalability of Training: 📈

The model has been tested on a summit with several combinations of nodes, each with 6 GPUs. 
Since the training has been brought forward with early stopping, the number of epochs is not the same for each experiment, as a result the analyis use epoch execution time instead of total execution time. 

The results are shown below:

![](benchmarks/parallel_train.png) 


### Accuracy of Prediction: ☔️

To have a numeric result of the accuracy of the model, the following metric has been used:
 - From the prediction image, noise is removed using a threshold; 
 - The distribution of values inside the image is then used to determine whether a tropical storm is present or not in the prediction;
    For this task the shapiro test is used. If the p-value is more than 0.05, the distribution is normal, and a tropical storm is present. 
 - The same procedure is applied to the target image, and false positives and false negatives are counted.

This allows to produce a confusion matrix, and compute the precision and recall of the model.
In addition, it is possible to estimate the center of the cyclone, and determine in case of a true positive, the average distance between the center of the cyclone in the target and the center of the cyclone in the prediction.

Below is shown the confusion matrix for the 1 hour lead time experiment:

![](benchmarks/confusion_matrix.png)


## Todo: 📝
 - [ ] make comparable with ClimaX
   - [ ] fix acc
   - [ ] check if normalized loss is comparable (LWMSE)
   - [ ] create LWRMSE e RMSE
 - [ ] incremental probability in cyclone dataset 
 - [ ] temporal-centered prediction, maybe with cyclone tracking
   - [ ] allow for more control over the temporal sequence passed by the dataset
   - [ ] test sequence transformers, it might be better for the temporal prediction
 - [ ] global prediction by stitching together the predictions of the patches
   - [ ] downsample the variables
   - [ ] add geo information to each patch to be able to reconstruct
   - [ ] pass each patch to the model (on the global scale)
   - [ ] stitch together the patches