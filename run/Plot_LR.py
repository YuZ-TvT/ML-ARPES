import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os

##### plot learning curve


def Tensorboard_loss(directory):
    steps = []
    train_losses = []
    val_losses = []

    log_dir=directory+"/"+'train'
    event_files = [os.path.join(log_dir, file) for file in os.listdir(log_dir) if 'events.out.tfevents' in file]
    print(event_files)
    for event_file in event_files:
        for event in tf.compat.v1.train.summary_iterator(event_file):
            step = event.step
            #print(step)
            for value in event.summary.value:
                #print(value.tag)
                if value.tag == 'epoch_loss':
                    steps.append(step)
                    #print(value)
                    tensor=tf.make_ndarray(value.tensor)
                    train_losses.append(tensor.item())

    log_dir=directory+"/"+'validation'
    event_files = [os.path.join(log_dir, file) for file in os.listdir(log_dir) if 'events.out.tfevents' in file]

    for event_file in event_files:
        for event in tf.compat.v1.train.summary_iterator(event_file):
            for value in event.summary.value:
                #print(value.tag)
                if value.tag == 'epoch_loss':
                    #steps.append(event.step)
                    tensor=tf.make_ndarray(value.tensor)
                    val_losses.append(tensor.item())

    plt.ylim(0, 5e-4) 
    plt.plot(steps, train_losses, label='Training Loss')
    plt.plot(steps, val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()


    # plt.figure(figsize=(12, 6))
    # plt.plot(steps_train, loss_train, label='Training Loss')
    # plt.plot(steps_val, loss_val, label='Validation Loss', linestyle='--')

    # plt.xlabel('Steps')
    # plt.ylabel('Loss')
    # plt.title('Training and Validation Loss')
    # plt.legend()
    # plt.grid(True)
    plt.savefig("/blue/cjia1/yuzhang1/ARPES/work_data/log/ARPES/Loss6.jpg")



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot Graphs')
    parser.add_argument('--TB_logs',
                        type=str,
                        default='/blue/cjia1/yuzhang1/ARPES/work_data/log/ARPES/TB_logs6',
                        help='Directory for TensorBoard Logs')
    args = parser.parse_args()
    Tensorboard_loss(args.TB_logs)