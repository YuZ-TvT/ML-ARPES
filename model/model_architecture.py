import tensorflow as tf

def siren_model(config):
    model = tf.keras.models.Sequential()
    model.add(tf.keras.layers.Dense(config.n_neurons, input_shape=config.input_shape, activation=tf.math.sin))
    for i in range(config.n_layers):
        model.add(tf.keras.layers.Dense(config.n_neurons, activation=tf.math.sin))
    model.add(tf.keras.layers.Dense(1, activation="linear"))
    return model

