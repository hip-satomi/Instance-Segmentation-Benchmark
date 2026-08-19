import numpy as np
from cellpose import io, models, transforms

from .general_model import Model


class CellPose(Model):

    def __init__(self, path, device='cpu'):
        super().__init__(path, device)
        io.logger_setup()
        self.__load_model(path)

    def __preprocess_image(self, image):
        image = image[:,:,None]
        image = transforms.normalize99(image)
        return np.clip(image, 0, 1)

    def forward(self, x):
        x_pre = self.__preprocess_image(x)
        # masks_pred, flows, styles, diams
        result = self.model.eval(x_pre,
                                 diameter=0,
                                 channels=[0, 0],
                                 )
        return self.__convert_result_to_mask(result=result, x=x)

    def __load_model(self, origin):
        model_type = 'cyto3'
        self.model = models.Cellpose(gpu= "cuda" in self.device or "mps" in self.device, model_type=model_type)

    def __convert_result_to_mask(self, result, x):
        return result[0], None