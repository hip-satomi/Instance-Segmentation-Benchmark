import cv2
import torch
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2

from .general_model import Model
from .mask_utils import sam_masks_to_label_image


class SegmentAnything2(Model):

    def __init__(self, path, device='cpu'):
        super().__init__(path, device)
        self.__load_model(path)

    def __preprocess_image(self, image):
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    def forward(self, x):
        x = self.__preprocess_image(x)
        with torch.inference_mode():
            masks = self.model.generate(x)
        return self.__convert_result_to_mask(masks, x)

    def __load_model(self, origin):
        # The checkpoint filename selects the config: sam2.1_hiera_large.pt -> sam2.1 configs.
        sam2_version = "sam2.1" if "sam2.1" in origin else "sam2"
        model_cfg = f"configs/{sam2_version}/{sam2_version}_hiera_l.yaml"
        sam2 = build_sam2(model_cfg, origin, device=self.device, apply_postprocessing=False)
        sam2.to(self.device)
        self.model = SAM2AutomaticMaskGenerator(sam2)
        self.model.output_mode = 'binary_mask'

    def __convert_result_to_mask(self, result, x):
        return sam_masks_to_label_image(result, x.shape[:2])
