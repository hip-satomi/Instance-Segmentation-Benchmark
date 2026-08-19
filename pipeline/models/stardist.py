from .general_model import Model
from stardist.models import StarDist2D
import tensorflow as tf
from csbdeep.utils import normalize
import torch
class Stardist(Model):

    def __init__(self, path, device='cpu'):
        super().__init__(path, device)
        self.__load_model(path)

    def forward(self, img):
        x = self.__preprocess_image(img[:,:,None])
        with tf.device(self.__tf_device):
            labels, meta = self.model.predict_instances(x)
        return self.__convert_result_to_mask(labels, x), torch.Tensor(meta['prob'])

    def __preprocess_image(self, img):
        x = normalize(img, axis=(0,1))
        return x

    def __load_model(self, origin):
        # StarDist runs on TensorFlow, so the torch device string is mapped to a TF one.
        self.__tf_device = '/GPU:0' if 'cuda' in self.device else '/CPU:0'
        model = StarDist2D.from_pretrained('2D_versatile_fluo')
        self.model = model

    def __convert_result_to_mask(self, result, x):
        return result
