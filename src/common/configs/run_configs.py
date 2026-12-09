
from common.configs.training_configs import TrainingConfigs
from common.datasets.utils.era5_utils import Era5DatasetType
from common.configs.run_mode import RunMode

class RunConfigs: 
    def __init__(self, train_config : TrainingConfigs): 

        if train_config.MODE == RunMode.PRETRAINING:
            self.out_model_name = "pretrained_model"
            self.pretrained_model_name = "pretrained_model"
        elif train_config.MODE == RunMode.ITERATIVE_FORECAST:
            self.out_model_name = "pretrained_model"
            self.pretrained_model_name = "pretrained_model"
        elif train_config.MODE == RunMode.FINETUNING:
            self.out_model_name = "finetuned_model"
            self.pretrained_model_name = "pretrained_model"
        elif train_config.MODE == RunMode.TEST_PRETRAINING:
            self.out_model_name = "pretrained_model"
            self.pretrained_model_name = "pretrained_model"
        elif train_config.MODE == RunMode.TEST_FINETUNING:
            self.out_model_name = "finetuned_model"
            self.pretrained_model_name = "pretrained_model"


        self.lead_time = "lt" + str(train_config.lead_time_in_hours)
        self.var_num = "v" + str(train_config.var_num)
        self.resolution = "half" if train_config.dataset_type == Era5DatasetType.HALF_RESOLUTION else "full"

        self.OUT_MODEL_NAME = train_config.FILE_SYSTEM + self.out_model_name + "_" + self.lead_time + "_" + self.var_num + "_" + self.resolution + ".ckpt"
        self.PRETRAINED_MODEL_NAME = train_config.FILE_SYSTEM + self.pretrained_model_name + "_" + self.lead_time + "_" + self.var_num + "_" + self.resolution + ".ckpt"


