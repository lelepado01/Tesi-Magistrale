
from common.datasets.utils.era5_utils import Era5DatasetType
from common.configs.run_mode import RunMode

class TrainingConfigs: 

    def __init__(self): 
        self.FILE_SYSTEM = "/gpfs/alpine/cli147/proj-shared/projects/team_ITUS/gabrielepadovani/"
        self.TRAIN = True
        self.MODE = RunMode.PRETRAINING

        self.vit_embedding_dim = 1024
        self.vit_depth = 8
        
        self.dataset_type = Era5DatasetType.HALF_RESOLUTION
        self.learning_rate = 0.00005
        self.batch_size = 8
        self.image_size = 32
        self.height = 4
        self.var_num = 4
        self.lead_time_in_hours = 1
        self.train_size = 8000
        self.val_size = 200
        self.test_size = 200
        self.epochs = 20
        
        # number of non-cyclone patches per cyclone patch
        self.cyclone_patch_ratio = 9 
        self.enable_early_stopping = False 
        self.use_lat_weighted_loss = True

        # parameters for iterative forecasting
        self.sequence_length = 1
        self.sequences_to_save = 0

        self.INPUT_VARIABLES = {
            "temperature": "t",
            "specific_humidity": "q",
            "u_component_of_wind": "u",
            "v_component_of_wind": "v",
            # "mean_sealevel_pressure": "msl",
        } 

    def pretrain_short():
        t = TrainingConfigs()
        t.epochs = 1
        t.train_size = 300000
        return t

    def pretrain_full():
        t = TrainingConfigs()
        t.learning_rate = 0.0001
        t.train_size = 300000
        t.val_size = 1000
        t.test_size = 3000
        t.epochs = 100
        return t

    def finetune_short():
        t = TrainingConfigs()
        t.MODE = RunMode.FINETUNING
        t.use_lat_weighted_loss = False
        t.epochs = 15
        t.learning_rate = 0.00005
        t.train_size = 1000
        return t

    def finetune_full(): 
        t = TrainingConfigs()
        t.MODE = RunMode.FINETUNING
        t.use_lat_weighted_loss = False
        t.learning_rate = 0.0001
        t.train_size = 1000
        t.cyclone_patch_ratio = 29 # this means train dataset is still 300000 samples (same as pretrain_full)
        t.val_size = 1000
        t.test_size = 3000
        t.epochs = 75
        return t

    def iterative_forecast(): 
        t = TrainingConfigs()
        t.TRAIN = False
        t.MODE = RunMode.ITERATIVE_FORECAST
        t.learning_rate = 0.0001
        t.train_size = 200
        t.val_size = 200
        t.test_size = 200
        t.epochs = 1

        t.sequence_length = 12
        t.sequences_to_save = 6

        return t

    def pretrain_test(): 
        t = TrainingConfigs()
        t.dataset_type = Era5DatasetType.HALF_RESOLUTION
        t.TRAIN = False
        t.MODE = RunMode.TEST_PRETRAINING
        t.test_size = 100
        t.epochs = 1
        t.test_size = 100
        return t

    def finetune_test(): 
        t = TrainingConfigs()
        t.dataset_type = Era5DatasetType.HALF_RESOLUTION
        t.TRAIN = False
        t.MODE = RunMode.TEST_FINETUNING
        t.test_size = 100
        t.epochs = 1
        t.test_size = 100
        return t
