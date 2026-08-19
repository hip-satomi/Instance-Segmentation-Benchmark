import os
import sys
from pathlib import Path

import cv2
import numpy as np

from .general_model import Model
import huggingface_hub
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BIOMEDPARSE_REPO = REPO_ROOT / '.depen' / 'BiomedParse'

if BIOMEDPARSE_REPO.exists() and str(BIOMEDPARSE_REPO) not in sys.path:
    sys.path.insert(0, str(BIOMEDPARSE_REPO))

try:
    from inference_utils.inference import interactive_infer_image
    from modeling import build_model
    from modeling.BaseModel import BaseModel
    from utilities.arguments import load_opt_from_config_files
    from utilities.constants import BIOMED_CLASSES
    from utilities.distributed import init_distributed
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Could not import BiomedParse. Clone the upstream repository into '.depen/BiomedParse' "
        "and install its requirements (see the README section 'Model weights')."
    ) from exc

class BiomedParse(Model):

    def __init__(self, path, device='cpu'):
        super().__init__(path, device)
        self.__load_model(path)

    def __preprocess_image(self, image):
        image = Image.fromarray(image)
        image = image.convert("RGB")
        return image

    def forward(self, x):
        prompts = ['Segment the microbes']
        pre_img = self.__preprocess_image(x)
        pred_mask = interactive_infer_image(self.model, pre_img, prompts)
        return self.__convert_result_to_mask(pred_mask, x)

    def __load_model(self, origin):
        # Build model config
        hf_token = os.getenv('HUGGINGFACE_HUB_TOKEN')
        if hf_token:
            huggingface_hub.login(token=hf_token)

        config_path = BIOMEDPARSE_REPO / 'configs' / 'biomedparse_inference.yaml'
        if not config_path.exists():
            raise FileNotFoundError(
                f"BiomedParse configuration not found: {config_path}. "
                "Provide the upstream repository at .depen/BiomedParse (see the README)."
            )

        opt = load_opt_from_config_files([str(config_path)])
        opt = init_distributed(opt)

        # Load model from pretrained weights
        # pretrained_pth = 'pretrained/biomed_parse.pt'
        pretrained_pth = 'hf_hub:microsoft/BiomedParse'

        self.model = BaseModel(opt, build_model(opt)).from_pretrained(pretrained_pth).eval().to(self.device)
        with torch.no_grad():
            self.model.model.sem_seg_head.predictor.lang_encoder.get_text_embeddings(BIOMED_CLASSES + ["background"],
                                                                                is_eval=True)

    def __convert_result_to_mask(self, result, x):
        # BiomedParse is a text-prompted *semantic* segmenter: this returns one foreground blob
        # per image, not separated instances. See the README section "Metrics" for what that
        # means for the instance-level AP and PQ columns.
        mask_conf = result[0]
        mask_conf = cv2.resize(np.asarray(mask_conf), (x.shape[1], x.shape[0]), interpolation=cv2.INTER_NEAREST_EXACT)
        mask = mask_conf > 0.5
        # Average over the predicted region only: averaging over the whole frame would make
        # the score a function of object density rather than of confidence.
        conf = torch.tensor([float(mask_conf[mask].mean()) if mask.any() else 0.0])
        return mask, conf