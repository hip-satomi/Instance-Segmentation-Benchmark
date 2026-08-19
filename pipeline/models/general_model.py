from abc import ABC, abstractmethod


class Model(ABC):
    """Interface every benchmarked segmentation model implements.

    Subclasses keep their own private ``__preprocess_image`` / ``__load_model`` /
    ``__convert_result_to_mask`` helpers; the only method the evaluation pipeline calls is
    :meth:`forward`.

    Contract for :meth:`forward` — the pipeline depends on both parts:

    1. The returned mask is a single-channel instance-label image with the same height and width
       as the input. Background is 0 and each instance carries a unique positive label in
       ``1..N``. Labels need not be contiguous: an instance that is completely overdrawn by
       another simply disappears from the image, so consumers must iterate over the labels
       actually present rather than assume ``1..N``.
    2. The returned scores are either ``None`` (the model has no per-instance confidence, and it
       is then excluded from the AP metric) or a tensor of length ``N`` indexed by label, so that
       ``scores[label - 1]`` is the confidence of instance ``label`` -- including for labels that
       no longer appear in the mask.
    """

    def __init__(self, path, device='cpu'):
        self.device = device
        self.model = None

    @abstractmethod
    def forward(self, x):
        """Segment one image.

        :param x: Grayscale image as a 2D numpy array.
        :return: (instance-label mask, per-instance scores or None)
        """
