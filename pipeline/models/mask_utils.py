"""Helpers shared by the models in this package."""

import numpy as np
import torch


def sam_masks_to_label_image(result, shape):
    """Fuse SAM-style binary masks into one instance-label image plus aligned confidences.

    `result` is the list of dicts returned by a SAM/SAM2 automatic mask generator; each entry has
    a boolean ``segmentation`` and a ``predicted_iou``.

    Instance ``i`` (1-based, in generator order) keeps index ``i - 1`` in the returned score
    tensor, which is the contract the evaluation pipeline relies on. Masks are painted in
    descending area order so that a small instance nested inside a larger one survives the
    overlap instead of being overwritten; painting in generator order would let the largest,
    lowest-ranked mask erase smaller ones.

    :param result: List of SAM mask records.
    :param shape: (height, width) of the source image, used when no mask was produced.
    :return: (int32 label image, float32 tensor of clipped predicted_iou values)
    """
    scores = torch.tensor([float(np.clip(record["predicted_iou"], 0.0, 1.0)) for record in result],
                          dtype=torch.float32)

    label_image = np.zeros(shape, dtype=np.int32)
    if not result:
        return label_image, scores

    painting_order = sorted(range(len(result)), key=lambda i: result[i]["segmentation"].sum(), reverse=True)
    for index in painting_order:
        label_image[result[index]["segmentation"]] = index + 1

    return label_image, scores
