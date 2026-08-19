from .general_model import Model
from cellpose_omni import models
from cellpose_omni.core import use_gpu
import numpy as np
from cellpose_omni import transforms
from omnipose.utils import normalize99


class Omipose(Model):

    def __init__(self, path, device='cpu'):
        super().__init__(path, device)
        self.__load_model(path)

    def __preprocess_image(self, image):

        img = transforms.move_min_dim(image)  # move the channel dimension last
        if len(img.shape) > 2:
            # image = image[:,:,1] # could pick out a specific channel
            image = np.mean(img, axis=-1)  # or just turn into grayscale

            image = normalize99(image)
        return image

    def forward(self, x):

        x = self.__preprocess_image(x)

        # define parameters
        chans = [0, 0]  # this means segment based on first channel, no second channel

        params = {'channels': chans,  # always define this with the model
                  'rescale': None,  # upscale or downscale your images, None = no rescaling
                  'mask_threshold': -2,  # erode or dilate masks with higher or lower values between -5 and 5
                  'flow_threshold': 0,
                  # default is .4, but only needed if there are spurious masks to clean up; slows down output
                  'transparency': True,  # transparency in flow output
                  'omni': True,  # we can turn off Omnipose mask reconstruction, not advised
                  'cluster': True,  # use DBSCAN clustering
                  'resample': True,  # whether to run dynamics on rescaled grid or original grid
                  'verbose': False,  # turn on if you want to see more output
                  'tile': False,  # average the outputs from flipped (augmented) images; slower, usually not needed
                  'niter': None,
                  # default None lets Omnipose calculate # of Euler iterations (usually <20)
                  # but you can tune it for over/under segmentation
                  'augment': False,  # Can optionally rotate the image and average network outputs, usually not needed
                  'affinity_seg': False,  # new feature, stay tuned...
                  }

        masks, flows, styles = self.model.eval(x, **params)
        result = masks, flows, styles
        return self.__convert_result_to_mask(result, x), None

    def __load_model(self, origin):
        use_GPU = use_gpu()
        model_name = 'bact_phase_omni'
        model = models.CellposeModel(gpu=use_GPU, model_type=model_name)
        self.model = model

    def __convert_result_to_mask(self, result, x):
        mask = result[0]  # get masks

        return mask
