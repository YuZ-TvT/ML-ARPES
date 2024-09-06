import tensorflow as tf


class config:
    def __init__(self):
        # dataset
        self.data_path = "/blue/cjia1/yuzhang1/Tensorflow/work_data/data/ARPES/Mix/Kxyz_12Para_201Grid_Norm.npz"
        self.dataloader = 'load_data_log'
        self.batch_size = 2048

        # model
        self.input_shape = (6,)
        self.n_layers=4
        self.n_neurons=64

        # training
        self.epochs = 50
        self.loss_fn='MSELoss'
        self.lr=1e-3
        self.optimizer = {
            'type': 'Adam'
        }
        self.scheduler = {
            'type':'ExpDecay'
        }
        self.save_loss_dir = '/blue/cjia1/yuzhang1/Tensorflow/work_data/loss/ARPES'
        self.save_model_path = "/blue/cjia1/yuzhang1/Tensorflow/work_data/model/ARPES/model.h5"
        
        self.checkpoint_dir = "/blue/cjia1/yuzhang1/Tensorflow/work_data/model/ARPES/checkpoints"
        self.ckpt_restore= False
        #self.ckpt_path = "/blue/cjia1/yuzhang1/Tensorflow/work_data/model/ARPES/checkpoints/ckpt-..."
        
        self.log_file = '/blue/cjia1/yuzhang1/Tensorflow/work_data/log/ARPES/log.log'
        self.TB_log_dir='/blue/cjia1/yuzhang1/Tensorflow/work_data/log/ARPES/TB_logs'


    def log_config(self):
        config_info = (
            f'Data Path: {self.data_path}\n'
            f'Dataloader: {self.dataloader}\n'
            f'Batch Size: {self.batch_size}\n\n'
            f'Model Input Shape: {self.input_shape}\n'
            f'Number of Layers: {self.n_layers}\n'
            f'Number of Neurons per Layer: {self.n_neurons}\n\n'
            f'Training Epochs: {self.epochs}\n'
            f'Loss Function: {self.loss_fn}\n'
            f'Learning Rate: {self.lr}\n'
            f'Optimizer: {self.optimizer["type"]}\n'
            f'Scheduler: {self.scheduler["type"]}\n'
            f'Save Loss Directory: {self.save_loss_dir}\n'
            f'Save Model Path: {self.save_model_path}\n'
            f'TB_log_dir: {self.TB_log_dir}\n'
        )
        return config_info  




