import cv2
import torch
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

from .general_model import Model
from .mask_utils import sam_masks_to_label_image


class SegmentAnything(Model):

    def __init__(self, path, device='cpu'):
        super().__init__(path, device)
        self.__load_model(path)

    def __preprocess_image(self, image):
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    def forward(self, x):
        x = self.__preprocess_image(x)
        with torch.no_grad():
            masks = self.model.generate(x)
        return self.__convert_result_to_mask(masks, x)

    def __load_model(self, origin):
        sam = sam_model_registry["vit_h"](checkpoint=origin)
        sam.to(self.device)
        self.model = SamAutomaticMaskGenerator(sam)
        self.model.output_mode = 'binary_mask'

    def __convert_result_to_mask(self, result, x):
        return sam_masks_to_label_image(result, x.shape[:2])
