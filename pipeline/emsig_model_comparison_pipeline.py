"""Evaluation pipeline comparing instance-segmentation models on the EMSIG benchmark.

Run a single model with::

    python -m pipeline.emsig_model_comparison_pipeline --device cuda:0 --model cellpose

Model modules are imported lazily, so a model whose dependencies are not installed in the
active environment does not prevent the other models from running (see README, "Environments").
"""

import argparse
import importlib
import random
import time
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from tifffile import tifffile
from torchmetrics.detection import MeanAveragePrecision, PanopticQuality, ModifiedPanopticQuality
from torchvision.transforms.v2.functional import grayscale_to_rgb
from torchvision.utils import draw_segmentation_masks
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / '.data'
OUT_DIR = REPO_ROOT / '.out'
CHECKPOINT_DIR = REPO_ROOT / 'model_checkpoints'

# Sequence ids of the CTC-format dataset; see README section "Data".
SEQUENCE_IDS = ['0', '1', '2', '3', '4']

# Longer image side after resizing. All metrics are computed at this resolution.
MAX_SIDE_LENGTH = 640

# (module, class, checkpoint path relative to model_checkpoints/ or None if loaded from a hub)
MODEL_REGISTRY = {
    'cpn': ('pipeline.models.cpn', 'CPN', None),
    'florence-2': ('pipeline.models.florence2', 'Florence2', None),
    'omnipose': ('pipeline.models.omipose', 'Omipose', None),
    'cellpose': ('pipeline.models.cellpose', 'CellPose', None),
    'stardist': ('pipeline.models.stardist', 'Stardist', None),
    'biomedparse': ('pipeline.models.biomedparse', 'BiomedParse', None),
    '4m21': ('pipeline.models.fourm21', 'Fourm21', 'fourm21/text_tokenizer_4m_wordpiece_30k.json'),
    'segment-anything': ('pipeline.models.segment_anything', 'SegmentAnything',
                         'sam/sam_vit_h_4b8939.pth'),
    'segment-anything2': ('pipeline.models.segment_anything2', 'SegmentAnything2',
                          'sam2/sam2_hiera_large.pt'),
    'segment-anything2.1': ('pipeline.models.segment_anything2', 'SegmentAnything2',
                            'sam2/sam2.1_hiera_large.pt'),
    'distance-based': ('pipeline.models.distance_based', 'DistanceBased',
                       'distance_based/distance_model_ranger.pth'),
}

plt.rcParams["figure.autolayout"] = True


def main():
    parser = argsparser()
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Check the dataset before loading a multi-gigabyte model.
    all_paths = {i: load_paths(i) for i in SEQUENCE_IDS}
    total_frames = sum(len(p) for p in all_paths.values())
    if total_frames == 0:
        raise FileNotFoundError(
            f"No image/mask pairs found under {DATA_DIR}. Expected sequences "
            f"{'/'.join(SEQUENCE_IDS)} as '<id padded to 2>/tXXXX.tif' plus "
            f"'<id padded to 2>_GT/SEG/man_segXXXX.tif'. See the README section 'Data'."
        )

    device_to_use = resolve_device(args.device)
    model = model_factory(args.model, device_to_use)

    # max_detection_thresholds is raised far above the COCO default of 100 because dense frames
    # of this dataset contain more than 1000 annotated objects. `map` is taken from the largest
    # threshold, i.e. the reported value is AP@[.5:.95] at maxDets=10000, not COCO's AP@100.
    ap = MeanAveragePrecision(iou_type="segm", backend="faster_coco_eval",
                              max_detection_thresholds=[100, 1000, 10000])
    # Background is packed as category 0 ("stuff"), cells as category 1 ("thing"). The aggregate
    # PQ therefore averages cells and background; return_per_class keeps the cell-only row, which
    # is the number to report. See README section "Metrics".
    po = PanopticQuality(things={1}, stuffs={0}, return_sq_and_rq=True, return_per_class=True)
    # ModifiedPanopticQuality has no return_per_class option, so MPQ stays category-averaged.
    mpo = ModifiedPanopticQuality(things={1}, stuffs={0})

    ap_updated = False
    inf_times = []

    for i in SEQUENCE_IDS:
        for path in tqdm(all_paths[i], desc=f"Test {i}"):
            img = load_image(path[0])
            gt_mask = torch.Tensor(load_image(path[1], interpolation=cv2.INTER_NEAREST_EXACT)).to(dtype=torch.int64)

            start = time.time_ns()
            pred_mask, pred_score = model.forward(img)
            synchronize(device_to_use)
            end = time.time_ns()
            inf_times.append(end - start)

            if args.save_preds:
                save_result_mask(f'{args.model}_folder{i}_mask{str(path[0])[-8:-4]}.png', pred_mask, img,
                                 OUT_DIR, show=args.show_preds)
            if args.inference_time_only:
                continue

            pred_mask = torch.Tensor(pred_mask).to(dtype=torch.int64)

            gt_ids = torch.unique(gt_mask).to(dtype=torch.int)
            gt_ids = gt_ids[gt_ids != 0]
            pred_ids = torch.unique(pred_mask).to(dtype=torch.int)
            pred_ids = pred_ids[pred_ids != 0]

            if pred_score is not None:
                gt_masks = gt_mask.unsqueeze(0) == gt_ids.unsqueeze(1).unsqueeze(2)
                pred_masks = pred_mask.unsqueeze(0) == pred_ids.unsqueeze(1).unsqueeze(2)

                pred_score = pred_score.to(device="cpu")
                # Contract (see pipeline.models.general_model.Model): a model that returns scores
                # labels its instances 1..N and returns scores in that order, so score[id - 1] is
                # the score of instance `id`.
                if pred_ids.numel() and int(pred_ids.max()) > pred_score.shape[0]:
                    raise ValueError(
                        f"{args.model}: instance label {int(pred_ids.max())} has no matching score "
                        f"(only {pred_score.shape[0]} scores returned)."
                    )
                pred_score = pred_score[pred_ids - 1]

                preds = [dict(
                    masks=pred_masks,
                    scores=pred_score,
                    labels=torch.Tensor([0] * pred_score.shape[0]).to(dtype=torch.int)
                )]
                target = [dict(
                    masks=gt_masks,
                    labels=torch.Tensor([0] * gt_ids.shape[0]).to(dtype=torch.int),
                )]
                ap.update(preds, target)
                ap_updated = True

            # Panoptic quality expects a (category, instance) pair per pixel.
            pred_panoptic = pred_mask[:, :, None]
            pred_panoptic = torch.cat(((pred_panoptic > 0).to(dtype=torch.int64), pred_panoptic), axis=-1)[None]
            gt_panoptic = gt_mask[:, :, None]
            gt_panoptic = torch.cat(((gt_panoptic > 0).to(dtype=torch.int64), gt_panoptic), axis=-1)[None]
            po.update(pred_panoptic, gt_panoptic)
            mpo.update(pred_panoptic, gt_panoptic)

    inf_time_avg = float(np.mean(inf_times))
    inf_time_median = float(np.median(inf_times))

    results = {
        "model": args.model,
        "device": device_to_use,
        "frames": total_frames,
        "eval_max_side_length": MAX_SIDE_LENGTH,
        "Inf_time_avg": inf_time_avg,
        "Inf_time_median": inf_time_median,
    }

    if args.inference_time_only:
        # Timing-only runs must not overwrite a full result file.
        out_path = OUT_DIR / f"{args.model}_timing.pt"
    else:
        out_path = OUT_DIR / f"{args.model}_results.pt"
        results["AP"] = ap.compute() if ap_updated else None
        if not ap_updated:
            results["AP_unavailable_reason"] = "model returns no per-instance confidence scores"
        results["PO"] = po.compute()
        results["MPO"] = mpo.compute()

        print("AP", results["AP"] if ap_updated else "n/a (no confidence scores)")
        print("PO", results["PO"])
        print("MPO", results["MPO"])

    print("Inference time (mean ns)", inf_time_avg)
    print("Inference time (median ns)", inf_time_median)

    torch.save(results, out_path)
    print("Saved", out_path)


def resolve_device(requested):
    """Return `requested` if that backend is usable, otherwise fall back to CPU with a notice."""
    if requested.startswith('cuda') and not torch.cuda.is_available():
        print(f"CUDA is not available, falling back to cpu (requested: {requested})")
        return 'cpu'
    if requested == 'mps' and not torch.backends.mps.is_available():
        print("MPS is not available, falling back to cpu")
        return 'cpu'
    return requested


def synchronize(device):
    """Block until queued GPU work finished, so timings measure execution and not kernel launches."""
    if device.startswith('cuda'):
        torch.cuda.synchronize(device)
    elif device == 'mps':
        torch.mps.synchronize()


def model_factory(model_type, device='cpu'):
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f'Invalid model type {model_type}. Choices: {sorted(MODEL_REGISTRY)}')

    module_name, class_name, relative_origin = MODEL_REGISTRY[model_type]

    origin = 'not needed'
    if relative_origin is not None:
        checkpoint = CHECKPOINT_DIR / relative_origin
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Checkpoint for '{model_type}' not found: {checkpoint}\n"
                f"Run ./setup.sh to download it (see the README section 'Model weights')."
            )
        origin = str(checkpoint)

    module = importlib.import_module(module_name)
    return getattr(module, class_name)(origin, device=device)


def argsparser():
    parser = argparse.ArgumentParser(description='EMSIG Model Comparison Pipeline')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda:0', 'cuda:1', 'mps'],
                        help='device to use for inference, default: cpu')
    parser.add_argument('--model', type=str, default='cpn', choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--inference_time_only", action="store_true", default=False,
                        help="measure inference time only; writes <model>_timing.pt instead of <model>_results.pt")
    parser.add_argument("--save_preds", action="store_true", default=False,
                        help="write one overlay PNG per frame to .out/")
    parser.add_argument("--show_preds", action="store_true", default=False,
                        help="additionally display each overlay (requires --save_preds and a display)")
    return parser


def load_paths(idx):
    """Return sorted (image, ground-truth mask) path pairs of one CTC sequence."""
    data_paths = []

    for mask_path in DATA_DIR.glob(f"*{idx}_GT/SEG/*.tif"):
        file_number = mask_path.stem[-4:]
        sequence_dir = mask_path.parent.parent.name.removesuffix('_GT')
        image_path = DATA_DIR / sequence_dir / f"t{file_number}.tif"
        data_paths.append((image_path.resolve(), mask_path.resolve()))

    return sorted(data_paths)


def load_image(path, interpolation=cv2.INTER_AREA):
    """Read a TIFF and resize it so that the longer side is MAX_SIDE_LENGTH pixels."""
    image = tifffile.imread(str(path))

    original_height, original_width = image.shape[0], image.shape[1]
    resize_factor = MAX_SIDE_LENGTH / max(original_height, original_width)

    return cv2.resize(image,
                      (round(resize_factor * original_width), round(resize_factor * original_height)),
                      interpolation=interpolation)


def save_result_mask(title, result, img, working_directory, show):
    img = grayscale_to_rgb(torch.Tensor(img).to(dtype=torch.uint8)[None])

    pred_mask = torch.Tensor(result).to(dtype=torch.int64)
    pred_ids = torch.unique(pred_mask).to(dtype=torch.int64)
    pred_ids = pred_ids[pred_ids != 0]
    pred_masks = pred_mask.unsqueeze(0) == pred_ids.unsqueeze(1).unsqueeze(2)

    cmap = matplotlib.colormaps.get_cmap("hsv")
    random.seed(0)
    colors = [matplotlib.colors.to_hex(cmap(i)) for i in np.linspace(0, 1, len(pred_ids))]
    random.shuffle(colors)

    img_mask = draw_segmentation_masks(img, pred_masks, alpha=0.9, colors=colors)
    img_mask_np = img_mask.numpy(force=True).transpose((1, 2, 0))
    plt.imshow(img_mask_np)
    plt.grid(False)
    plt.axis('off')
    plt.savefig(str(working_directory / Path(title)), bbox_inches='tight', pad_inches=0)
    if show:
        plt.show()
    plt.close()


if __name__ == '__main__':
    main()
