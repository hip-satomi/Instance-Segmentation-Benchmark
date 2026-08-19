import cv2
import numpy as np
from PIL import ImageDraw

from .general_model import Model
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from PIL import Image


class Florence2(Model):

    def __init__(self, path, device='cpu'):
        super().__init__(path, device)
        self.__load_model(path)

    def __preprocess_image(self, image):
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        prompt = "<REFERRING_EXPRESSION_SEGMENTATION>Segment each microbe"
        inputs = self.processor(text=prompt, images=[image], return_tensors="pt").to(self.device, torch.float32)
        return inputs

    def forward(self, x):
        inputs = self.__preprocess_image(x)
        generated_ids = self.model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
            do_sample=False,
        )
        # Florence-2 emits polygons without per-instance confidences, so no score is returned.
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]

        parsed_answer = self.processor.post_process_generation(generated_text,
                                                               task="<REFERRING_EXPRESSION_SEGMENTATION>",
                                                               image_size=(x.shape[1], x.shape[0]))

        return self.__convert_result_to_mask(parsed_answer, x), None

    def __load_model(self, origin):
        self.processor = AutoProcessor.from_pretrained("microsoft/Florence-2-large",
                                                       trust_remote_code=True, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(pretrained_model_name_or_path="microsoft/Florence-2-large",
                                                          torch_dtype=torch.float32,
                                                          trust_remote_code=True).to(self.device)

    def __convert_result_to_mask(self, result, x):
        img = Image.new('L', (x.shape[1], x.shape[0]), 0)
        for idx, polygon in enumerate(result['<REFERRING_EXPRESSION_SEGMENTATION>']['polygons']):
            ImageDraw.Draw(img).polygon(polygon[0], outline=idx + 1, fill=idx + 1)
        mask = np.array(img)
        return mask
