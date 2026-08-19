import json

import numpy as np
import torch

from .general_model import Model
from .utils.postprocessing import distance_postprocessing
from .utils.unets import build_unet, get_weights
from .utils.utils import zero_pad_model_input


class DistanceBased(Model):

    def __init__(self, path, device='cpu'):
        super().__init__(path, device)
        self.device = device
        self.model = None
        self.__load_model(path)

    def __preprocess_image(self, image):
        image_min, image_max = np.min(image), np.max(image)
        image, paddings = zero_pad_model_input(image, pad_val=image_min)
        img_batch = 2 * (image.astype(np.float32) - image_min) / (image_max - image_min) - 1
        img_batch = torch.from_numpy(img_batch[None, None, :, :]).to(torch.float)
        img_batch = img_batch.to(self.device)
        return img_batch, paddings

    def forward(self, x):
        x, padding = self.__preprocess_image(x)
        with torch.no_grad():
            border, cell = self.model(x)
        mask = self.__postprocess_image(cell, border, padding)
        return mask, None

    def __load_model(self, origin):
        with open(origin.replace(".pth", ".json")) as f:
            model_settings = json.load(f)
        self.model = build_unet(unet_type=model_settings['architecture'][0],
                    act_fun=model_settings['architecture'][2],
                    pool_method=model_settings['architecture'][1],
                    normalization=model_settings['architecture'][3],
                    device=self.device,
                    num_gpus=1,  # Only batch size 1 is used at the time, so makes no sense to use more gpus
                    ch_in=1,
                    ch_out=1 if model_settings['label_type'] == 'distance' else 3,
                    filters=model_settings['architecture'][4])

        # Load weights
        self.model = get_weights(net=self.model,
                        weights=origin,
                        num_gpus=1,
                        device=self.device)
        self.model.eval()

    def __postprocess_image(self, prediction_cell_batch, prediction_border_batch, pads):
        prediction_cell_batch = prediction_cell_batch[0, 0, pads[0]:, pads[1]:, None].cpu().numpy()
        prediction_border_batch = prediction_border_batch[0, 0, pads[0]:, pads[1]:, None].cpu().numpy()
        prediction = distance_postprocessing(border_prediction=np.copy(prediction_border_batch),
                                                cell_prediction=np.copy(prediction_cell_batch),
                                                th_cell=0.10,
                                                th_seed=0.45)
        return prediction