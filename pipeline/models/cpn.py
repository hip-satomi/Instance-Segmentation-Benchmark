import cv2
import torch
import celldetection as cd
from .general_model import Model
from celldetection.util import asnumpy


class CPN(Model):

    def __init__(self, path, device='cpu'):
        super().__init__(path, device)
        self.__load_model(path)

    def forward(self, img):
        x = self.__preprocess_image(img)
        with torch.no_grad():
            y = self.model(x)
        scores = y['scores'][0]
        return self.__convert_result_to_mask(y, x), scores

    def __preprocess_image(self, img):

        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        with torch.no_grad():
            x = cd.to_tensor(img, transpose=True, device=self.device, dtype=torch.float32)
            x = x / 255  # ensure 0..1 range
            x = x[None]  # add batch dimension: Tensor[3, h, w] -> Tensor[1, 3, h, w]

            return x

    def __load_model(self, origin):
        model = cd.fetch_model('ginoro_CpnResNeXt101UNet-fbe875f1a3e5ce2c', check_hash=True).to(self.device)
        model.eval()
        self.model = model

    def __convert_result_to_mask(self, result, x):
        contours = result['contours']
        mask = cd.data.resolve_label_channels(cd.data.contours2labels(asnumpy(contours)[0].tolist(), x.shape[-2:]))
        return mask
