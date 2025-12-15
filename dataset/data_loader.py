import numpy as np
import tensorflow as tf
import h5py
import os


def log_1px_transform(x):
    return np.log(1 + x)


def load_data_chunk(config):
    data = np.load(config.data_path, mmap_mode='r')
    
    x_train = data["train_x"]
    x_valid = data["valid_x"]
    y_train = data["train_y"]
    y_valid = data["valid_y"]
    
    print(f"train set: {x_train.shape}")
    print(f"validation set: {x_valid.shape}")
    
    chunk_size = config.batch_size * 5000
    num_folds = config.num_folds

    current_epoch_idx = [0]

    def train_generator():
        while True:
            epoch_idx = current_epoch_idx[0] % num_folds
            
            current_epoch_idx[0] += 1
            
            num_samples = len(x_train)
            fold_size = num_samples // num_folds
            start_idx = epoch_idx * fold_size
            end_idx = start_idx + fold_size if epoch_idx < num_folds - 1 else num_samples
            
            #print(f"Training on fold {epoch_idx}/{num_folds}, samples {start_idx}-{end_idx}")
            
            indices = np.arange(start_idx, end_idx)
            np.random.shuffle(indices)
            for start in range(0, len(indices), chunk_size):
                chunk_end = min(start + chunk_size, len(indices))
                chunk_indices = indices[start:chunk_end]
                
                x_chunk = np.array(x_train[chunk_indices], dtype=np.float32)
                y_chunk = np.array(y_train[chunk_indices], dtype=np.float32)
                
                inner_indices = np.arange(len(x_chunk))
                np.random.shuffle(inner_indices)
                
                for i in range(0, len(x_chunk), config.batch_size):
                    batch_end = min(i + config.batch_size, len(x_chunk))
                    batch_indices = inner_indices[i:batch_end]
                    yield x_chunk[batch_indices], y_chunk[batch_indices]

    def valid_generator():
        num_samples = len(x_valid)
        
        for start in range(0, num_samples, chunk_size):
            chunk_end = min(start + chunk_size, num_samples)
            
            x_chunk = np.array(x_valid[start:chunk_end], dtype=np.float32)
            y_chunk = np.array(y_valid[start:chunk_end], dtype=np.float32)
            
            for i in range(0, len(x_chunk), config.batch_size):
                batch_end = min(i + config.batch_size, len(x_chunk))
                yield x_chunk[i:batch_end], y_chunk[i:batch_end]

    train_dataset = tf.data.Dataset.from_generator(
        train_generator,
        output_signature=(
            tf.TensorSpec(shape=(None,) + x_train.shape[1:], dtype=tf.float32),
            tf.TensorSpec(shape=(None,) + y_train.shape[1:], dtype=tf.float32)
        )
    ).prefetch(tf.data.AUTOTUNE)

    valid_dataset = tf.data.Dataset.from_generator(
        valid_generator,
        output_signature=(
            tf.TensorSpec(shape=(None,) + x_valid.shape[1:], dtype=tf.float32),
            tf.TensorSpec(shape=(None,) + y_valid.shape[1:], dtype=tf.float32)
        )
    ).prefetch(tf.data.AUTOTUNE)

    return train_dataset, valid_dataset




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