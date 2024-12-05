import numpy as np
import tensorflow as tf


def load_data_log(config):
    with np.load(config.data_path) as data:
        x_train = data["train_x"]
        x_valid = data["valid_x"]
        #y_train=data["train_y"]
        #y_valid = data["valid_y"]
        y_train = log_1px_transform(data["train_y"])
        y_valid = log_1px_transform(data["valid_y"])

        train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(config.batch_size)
        valid_dataset = tf.data.Dataset.from_tensor_slices((x_valid, y_valid)).batch(config.batch_size)

    return train_dataset,valid_dataset

def log_1px_transform(x):
    return np.log(1 + x)
    
def load_data(config):
    with np.load(config.data_path) as data:
        x_train = data["train_x"]
        x_valid = data["valid_x"]
        #y_train=data["train_y"]
        #y_valid = data["valid_y"]
        y_train =data["train_y"]
        y_valid =data["valid_y"]

        train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(config.batch_size)
        valid_dataset = tf.data.Dataset.from_tensor_slices((x_valid, y_valid)).batch(config.batch_size)

    return train_dataset,valid_dataset



def load_data_exp(config):
    with np.load(config.data_path) as data:
        x_train = data["train_x"]
        x_valid = data["valid_x"]
        y_train = np.exp(data["train_y"])-1
        y_valid = np.exp(data["valid_y"])-1
        train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(config.batch_size)
        valid_dataset = tf.data.Dataset.from_tensor_slices((x_valid, y_valid)).batch(config.batch_size)

    return train_dataset,valid_dataset