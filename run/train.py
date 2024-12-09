import sys
sys.path.append('/blue/cjia1/yuzhang1/ARPES')
import re
import argparse
import pandas as pd
import tensorflow as tf
import model
import config
from dataset import *
from utils import *
import numpy as np


def get_loss_fn(config):
    if config.loss_fn == "MSELoss":
        return tf.keras.losses.MeanSquaredError()
    else:
        raise ValueError(f"Unsupported loss function: {config.loss_fn}")
        
def get_optimizer(config):
    learning_rate = config.lr
    type = config.optimizer['type']
    if type == 'Adam':
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)
    elif type == 'SGD':
        return tf.keras.optimizers.SGD(learning_rate=learning_rate)
    else:
        raise ValueError(f"Unsupported optimizer type: {type}")
        
def get_scheduler(config):
    sched_type = config.scheduler['type']
    if sched_type == 'ExpDecay':
        lr_scheduler = tf.keras.callbacks.LearningRateScheduler(ExpDecay)
        return lr_scheduler
    else:
        raise ValueError(f"Unsupported scheduler type: {sched_type}")
    
    
def get_data(config):
    if config.dataloader == "load_data_log" :
        return load_data_log(config)
    elif config.dataloader == "load_data" :
        return load_data(config)
    elif config.dataloader == "load_data_exp" :
        return load_data_exp(config)
    else:
        raise ValueError(f"Unsupported dataloder type: {config.dataloader}")


def get_model(config):
    Model=getattr(model,config.model)
    return Model(config)


def train_model(config):
    logger = setup_logger(config.log_file)
    if config.restore:
        path= config.model_path
        model = tf.keras.models.load_model(path,custom_objects={'sin': tf.math.sin})
    else:
        model = get_model(config)
    lr_scheduler=get_scheduler(config)
    optimizer = get_optimizer(config)
    loss_function = get_loss_fn(config)    
    train_data, val_data = get_data(config)
    
    
    
    model.compile(optimizer=optimizer,
                  loss=loss_function)
        
    tensorboard_callback=tf.keras.callbacks.TensorBoard(
        log_dir=config.TB_log_dir,
        histogram_freq=1,
        write_graph=True,
        write_images=True,
        update_freq='epoch'
        )
    
    # Start Training
    # Write Log
    logger.info('Training started with the following configuration:')
    logger.info(config.log_config())

    history = model.fit(
        train_data,
        epochs=config.epochs,
        validation_data=val_data,
        verbose=1,
        callbacks=[lr_scheduler,tensorboard_callback]
        )
    
    model.save(config.save_model_path)
    # np.save(config.save_loss_dir + "_training_loss", history.history["loss"])
    # np.save(config.save_loss_dir + "_validation_loss", history.history["val_loss"])
    
    logger.info('Training completed.')
    logger.info(f'Final Training Loss: {history.history["loss"][-1]:.8f}')
    logger.info(f'Final Validation Loss: {history.history["val_loss"][-1]:.8f}')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train a model with a specified configuration.')
    parser.add_argument('--config_file',
                        type=str,
                        default='ARPES',
                        help='Configuration file name')
    args = parser.parse_args()
    Config_File=getattr(config,args.config_file)
    Config=Config_File.config()
    #print(Config.save_model_path)
    ## config = get_config(args.config)
    train_model(Config)
