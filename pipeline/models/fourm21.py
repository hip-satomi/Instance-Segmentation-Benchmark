from .general_model import Model
from PIL import Image
import numpy as np
import torch
from torchvision.transforms.v2.functional import center_crop
from tokenizers import Tokenizer
import cv2

from fourm.models.fm import FM
from fourm.vq.vqvae import VQVAE
from fourm.models.generate import (GenerationSampler, build_chained_generation_schedules,
                                   init_empty_target_modality, init_full_input_modality)
from fourm.data.modality_transforms import RGBTransform
from fourm.data.modality_info import MODALITY_INFO
from fourm.utils.plotting_utils import decode_dict


class Fourm21(Model):

    def __init__(self, path, device='cpu'):
        # The flag below controls whether to allow TF32 on matmul.
        # This flag defaults to False in PyTorch 1.12 and later.
        torch.backends.cuda.matmul.allow_tf32 = True
        # The flag below controls whether to allow TF32 on cuDNN. This flag defaults to True.
        torch.backends.cudnn.allow_tf32 = True
        super().__init__(path, device)
        self.__load_model(path)

    def __preprocess_image(self, image):
        # 4M-21 consumes a square 224x224 input, so the frame is centre-cropped to its shorter
        # side. The crop box is remembered so that the prediction can be pasted back into the
        # original frame instead of being stretched over it.
        height, width = image.shape[0], image.shape[1]
        side = min(height, width)
        self.__crop_box = (int(round((height - side) / 2.0)), int(round((width - side) / 2.0)), side)

        image = Image.fromarray(image)
        rgb_transform = RGBTransform(imagenet_default_mean_and_std=True)
        img_pil = rgb_transform.preprocess(image)
        img_pil = center_crop(img_pil, (side, side)).resize((224, 224))
        img = rgb_transform.postprocess(img_pil).unsqueeze(0).to(self.device)
        return img

    def forward(self, x):

        x_pre = self.__preprocess_image(x)

        # Initialize target modalities
        batched_sample = {
            'rgb@224': {
                'tensor': x_pre,  # Batched tensor
                'input_mask': torch.zeros(1, 196, dtype=torch.bool, device=self.device),
                # False = used as input, True = ignored
                'target_mask': torch.ones(1, 196, dtype=torch.bool, device=self.device),
                # False = predicted as target, True = ignored
            }
        }

        # Initialize target modalities
        for target_mod, ntoks in zip(self.target_domains, self.tokens_per_target):
            batched_sample = init_empty_target_modality(batched_sample, MODALITY_INFO, target_mod, 1, ntoks, self.device)

        # Initialize input modalities
        for cond_mod in self.cond_domains:
            batched_sample = init_full_input_modality(batched_sample, MODALITY_INFO, cond_mod, self.device,
                                                      eos_id=self.text_tok.token_to_id("[EOS]"))

        # In the method the only target_domain considered in the schedule is sam_instance
        out_dict = self.model.generate_sam_dense(
            batched_sample, self.schedule, text_tokenizer=self.text_tok,
            verbose=True, seed=0,
            top_p=self.top_p, top_k=self.top_k, batch_size=32,
        )
        dec_dict = decode_dict(
            out_dict, self.toks, self.text_tok,
            image_size=224, patch_size=16,
            decoding_steps=50
        )

        result = dec_dict
        return self.__convert_result_to_mask(result, x), None

    def __load_model(self, origin):
        fm = FM.from_pretrained('EPFL-VILAB/4M-21_XL').eval().to(self.device)
        sampler = GenerationSampler(fm).to(self.device)
        self.model = sampler


        # `origin` is the local 4M-21 text tokenizer; the transformer weights come from the hub.
        self.text_tok = Tokenizer.from_file(origin)

        self.toks = {
            'sam_instance': VQVAE.from_pretrained('EPFL-VILAB/4M_tokenizers_sam-instance_1k_64').eval().to(self.device),
        }

        self.cond_domains = ['rgb@224']
        self.target_domains = [
            'sam_instance'
        ]
        self.tokens_per_target = [256]
        autoregression_schemes = [
            'autoregressive'
        ]
        decoding_steps = [None]
        token_decoding_schedules = [
            None
        ]
        temps = [0.01]
        temp_schedules = ['constant'] * len(self.target_domains)
        cfg_scales = [1.0]
        cfg_schedules = ['constant'] * len(self.target_domains)
        cfg_grow_conditioning = True
        self.top_p, self.top_k = 0.8, 0.0

        self.schedule = build_chained_generation_schedules(
            cond_domains=self.cond_domains, target_domains=self.target_domains, tokens_per_target=self.tokens_per_target,
            autoregression_schemes=autoregression_schemes,
            decoding_steps=decoding_steps, token_decoding_schedules=token_decoding_schedules, temps=temps,
            temp_schedules=temp_schedules,
            cfg_scales=cfg_scales, cfg_schedules=cfg_schedules, cfg_grow_conditioning=cfg_grow_conditioning,
        )

    def __convert_result_to_mask(self, result, x):

        mask_rgb = result['sam_instance']
        mask_rgb_reshape = mask_rgb.reshape(-1, mask_rgb.shape[-1])
        unique_mask_ids = np.delete(np.unique(mask_rgb_reshape, axis=0), [0,0,0], axis=0)
        mask = np.zeros((mask_rgb.shape[0], mask_rgb.shape[1]))
        for unique_mask_id_idx, unique_mask_id in enumerate(unique_mask_ids):
            mask[(mask_rgb == unique_mask_id).all(axis=-1)] = unique_mask_id_idx + 1

        # Undo the centre crop: scale the prediction back to the crop, then paste it at the crop
        # position. Resizing straight to the frame size would shift every object.
        top, left, side = self.__crop_box
        mask_in_crop = cv2.resize(mask, (side, side), interpolation=cv2.INTER_NEAREST_EXACT)
        full_mask = np.zeros(x.shape[:2], dtype=mask_in_crop.dtype)
        full_mask[top:top + side, left:left + side] = mask_in_crop
        return full_mask
