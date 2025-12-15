import tensorflow as tf


class config:
    def __init__(self):
        # dataset
        self.dataloader = 'load_data_chunk'
        self.data_path = "/blue/cjia1/yuzhang1/ARPES/work_data/data/TB/Ni_Mn_new2/Kxyz_50t1_201Grid.npz"
        
        self.batch_size = 65536
        
        ### split dataset into 5 chunks, each epoch use 1/num_folds data
        self.num_folds = 5
        self.datasize = int(4840363008*0.8)
        #self.datasize = int(349064640*0.8)
        
        #self.datasize = 3351020544
        # model
        self.model='siren_model'
        self.input_shape = (6,)
        self.n_layers=4
        self.n_neurons=64

        # training
        self.epochs = 55
        self.loss_fn='MSELoss'
        self.lr=1e-3
        self.optimizer = {
            'type': 'Adam'
        }
        self.scheduler = {
            'type':'ExpDecay'
        }
        self.best_model_path = "/blue/cjia1/yuzhang1/ARPES/work_data/model/Ni_Mn/model_4L_new.h5"
        
        self.checkpoint_dir = "/blue/cjia1/yuzhang1/ARPES/work_data/model/Ni_Mn/ckpt4L_new"
        
        self.restore= False
        self.model_path = "/blue/cjia1/yuzhang1/ARPES/work_data/model/Ni_Mn/ckpt4L_L4_add/ckpt-50-0.00113.h5"
        
        self.log_file = '/blue/cjia1/yuzhang1/ARPES/work_data/log/Ni_Mn/log4L_new.log'
        self.TB_log_dir='/blue/cjia1/yuzhang1/ARPES/work_data/log/Ni_Mn/TB_logs4L_new'


    def log_config(self):
        config_info = (
            f'Data Path: {self.data_path}\n'
            f'Dataloader: {self.dataloader}\n'
            f'Batch Size: {self.batch_size}\n\n'
            f'Model: {self.model}\n\n'
            f'Model Input Shape: {self.input_shape}\n'
            f'Number of Layers: {self.n_layers}\n'
            f'Number of Neurons per Layer: {self.n_neurons}\n\n'
            f'Training Epochs: {self.epochs}\n'
            f'Loss Function: {self.loss_fn}\n'
            f'Learning Rate: {self.lr}\n'
            f'Optimizer: {self.optimizer["type"]}\n'
            f'Scheduler: {self.scheduler["type"]}\n'
            f'Checkpoints:{self.checkpoint_dir}\n'
            f'Save Model Path: {self.best_model_path}\n'
            f'TB_log_dir: {self.TB_log_dir}\n'
        )
        return config_info  





