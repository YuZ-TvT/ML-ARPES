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
from tensorflow.keras.callbacks import EarlyStopping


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
    elif config.dataloader == "load_data_chunk" :
        return load_data_chunk(config)
    else:
        raise ValueError(f"Unsupported dataloder type: {config.dataloader}")


def get_model(config):
    Model=getattr(model,config.model)
    return Model(config)


class StepResetLRSchedule(tf.keras.callbacks.Callback):
    def __init__(self, optimizer, initial_lr, decay_rate, steps_per_epoch):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.decay_rate = decay_rate
        self.steps_per_epoch = steps_per_epoch
        self.step_in_epoch = 0

    def on_epoch_begin(self, epoch, logs=None):
        self.step_in_epoch = 0
        tf.keras.backend.set_value(self.optimizer.lr, self.initial_lr)

    def on_train_batch_begin(self, batch, logs=None):
        lr = self.initial_lr * (self.decay_rate ** (self.step_in_epoch / self.steps_per_epoch))
        tf.keras.backend.set_value(self.optimizer.lr, lr)
        self.step_in_epoch += 1



def train_model(config):
    logger = setup_logger(config.log_file)
    if config.restore:
        path= config.model_path
        model = tf.keras.models.load_model(path,custom_objects={'sin': tf.math.sin})
        match = re.search(r'ckpt-(\d+)-', config.model_path)
        if match:
            initial_epoch = int(match.group(1))
        else:
            initial_epoch = 0
    else:
        model = get_model(config)
        initial_epoch = 0
        
    initial_lr = config.lr
    # lr_scheduler = tf.keras.callbacks.LearningRateScheduler(ExpDecay)
    # optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    
    
    # optimizer = tf.keras.optimizers.Adam(learning_rate=initial_lr)
    # lr_callback = StepResetLRSchedule(optimizer, initial_lr, 0.9, steps_per_epoch=10227)
    # #lr_scheduler=get_scheduler(config)
    # optimizer = get_optimizer(config)
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=initial_lr,
        decay_steps=10000,
        decay_rate=0.9,
        staircase=False
        )
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

    loss_function = get_loss_fn(config) 
    
    # data = np.load(config.data_path, mmap_mode='r')
    # x_train = data['train_x']
    # y_train = data['train_y']
    # x_valid = data['valid_x']
    # y_valid = data['valid_y']
    
    # train_data, val_data=load_data(x_train, y_train, x_valid, y_valid, config.batch_size)
    # steps_per_epoch = len(x_train) // config.batch_size
    #train_dataset_fn, val_data = load_data_chunk(config)
    
    checkpoint_path = config.checkpoint_dir + '/ckpt-{epoch:02d}-{val_loss:.5f}.h5'
    
    model.compile(optimizer=optimizer,
                  loss=loss_function)
    
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        checkpoint_path,
        save_weights_only=False,
        monitor="val_loss",
        mode="min",
        save_best_only=False,
        period=10
        )
    
    best_model_path = config.best_model_path

    best_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath=best_model_path,
    monitor="val_loss",
    mode="min",
    save_best_only=True,
    save_weights_only=False
    )
        
    tensorboard_callback=tf.keras.callbacks.TensorBoard(
        log_dir=config.TB_log_dir,
        histogram_freq=1,
        write_graph=True,
        write_images=True,
        update_freq='epoch'
    )
    
    early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    min_delta=0,
    mode='min',
    restore_best_weights=True
    )
    
    # Start Training
    # Write Log
    logger.info('##############################################################################################')
    logger.info('Training started with the following configuration:')
    logger.info(config.log_config())
    # EPOCHS = config.epochs
    # num_folds=5
    # for epoch in range(initial_epoch, EPOCHS):
    #     logger.info(f"\n Epoch {epoch+1}/{EPOCHS} —— use {(epoch % num_folds)+1} chunk")
    #     train_data = train_dataset_fn()
    #     history = model.fit(
    #         train_data,
    #         epochs=epoch+1,
    #         validation_data=val_data,
    #         verbose=1,
    #         callbacks=[checkpoint_callback, best_checkpoint_callback, tensorboard_callback, early_stop],
    #         initial_epoch=epoch
    #     )
    train_dataset, val_dataset = load_data_chunk(config)

    history = model.fit(
        train_dataset,
        epochs=config.epochs,
        validation_data=val_dataset,
        steps_per_epoch=(config.datasize // config.num_folds) // config.batch_size,
        callbacks=[checkpoint_callback, best_checkpoint_callback, 
               tensorboard_callback, early_stop],
        verbose=1,
        initial_epoch=initial_epoch
    )
    #steps_per_epoch=(config.datasize // config.num_folds) // config.batch_size,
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
    print("GPU number:", len(tf.config.list_physical_devices('GPU')))
    #print(Config.save_model_path)
    ## config = get_config(args.config)
    train_model(Config)
