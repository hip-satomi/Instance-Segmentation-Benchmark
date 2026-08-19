<!-- Logo row: KIT floats left, FZJ floats right, Helmholtz Imaging sits centred between them.
     Source order matters - both floats must come before the centred image, otherwise the line box
     is not narrowed on both sides yet and the centred logo ends up off to one side.
     The logos are deliberately not wrapped in <a> links: GitHub rewrites a linked image and moves
     the <img> out of its <picture>, which kills the light/dark switching. -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/imgs/kit_logo_dark.jpg">
    <img align="left" height="96" alt="Karlsruhe Institute of Technology" src="docs/imgs/kit_logo_light.jpg">
  </picture>
  <img align="right" height="52" alt="Forschungszentrum Jülich" src="docs/imgs/fzj_logo.jpeg">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/imgs/hip_logo_dark.png">
    <img align="middle" height="56" alt="Helmholtz Imaging" src="docs/imgs/hip_logo_light.png">
  </picture>
</p>
<br clear="all">

# EAP4EMSIG instance segmentation benchmark

Evaluation pipeline that compares eleven instance-segmentation models on microfluidic
live-cell-imaging data, in the context of the EAP4EMSIG experiment automation pipeline.

It is the code artifact of two publications:

- N. Friederich et al., *EAP4EMSIG — Experiment Automation Pipeline for Event-Driven Microscopy
  to Smart Microfluidic Single-Cells Analysis*, Proceedings 34. Workshop Computational
  Intelligence, 2024. [arXiv:2411.05030](https://arxiv.org/abs/2411.05030),
  [doi:10.5445/KSP/1000174544](https://doi.org/10.5445/KSP/1000174544)
- N. Friederich et al., *EAP4EMSIG — enhancing event-driven microscopy for microfluidic
  single-cell analysis*, at - Automatisierungstechnik 73(10):808–823, 2025.
  [doi:10.1515/auto-2025-0018](https://doi.org/10.1515/auto-2025-0018)

Benchmarked models: CPN (celldetection), Cellpose, Omnipose, StarDist, a distance-based U-Net
(microbeSEG), Segment Anything, SAM 2, SAM 2.1, Florence-2, 4M-21 and BiomedParse.

## Repository layout

```
pipeline/
  emsig_model_comparison_pipeline.py  evaluation entry point
  models/                             one wrapper per benchmarked model
    general_model.py                  interface all wrappers implement
    mask_utils.py                     shared mask helpers
    utils/                            vendored from microbeSEG, see THIRD-PARTY-NOTICES.md
show_results.py                       print stored metrics
eval_all.sh                           run every model sequentially
setup.sh                              environment + checkpoints + BiomedParse clone
```

Runtime directories are excluded from version control and are created on demand:
`.data/` (dataset), `.out/` (results), `model_checkpoints/` (weights),
`.depen/BiomedParse/` (upstream clone).

## Installation

```bash
./setup.sh
```

This creates the Conda environment from `environment.yml`, clones BiomedParse into
`.depen/BiomedParse`, and downloads the checkpoints that are loaded from disk. Downloads are
best-effort: one failing does not abort the rest, and the script reports what is missing.

Options:

```bash
ENV_NAME=my_env ./setup.sh          # environment name (default: eap4emsig)
CREATE_ENV=0 ./setup.sh             # skip the Conda environment
CLONE_BIOMEDPARSE=0 ./setup.sh      # skip the BiomedParse clone
INSTALL_BIOMEDPARSE_REQS=1 ./setup.sh   # not recommended, see Environments
DOWNLOAD_MODEL_CHECKPOINTS=0 ./setup.sh
FORCE_REDOWNLOAD=1 ./setup.sh
```

Then:

```bash
conda activate eap4emsig
python -c "import torch, torchmetrics, cv2, tifffile; print('core ok', torch.__version__, torch.cuda.is_available())"
```

### Environments

All eleven models run from the single environment in `environment.yml`. PyTorch 2.4 (CUDA 11.8)
and TensorFlow 2.17 coexist there, and `cellpose` and `cellpose_omni` are separate top-level
packages that do not collide.

Two consequences are worth knowing before reading the numbers:

- **TensorFlow is installed without its CUDA extras, so StarDist runs on the CPU** while every
  other model uses the GPU. That is why its inference time is an order of magnitude above the
  rest, and its timing is not comparable with the others. Installing `tensorflow[and-cuda]`
  instead pulls a CUDA 12 runtime next to PyTorch's CUDA 11.8 — workable, but no longer the
  configuration the published numbers came from.
- **BiomedParse's own `requirements.txt` must not be installed into this environment.** It is
  the upstream *training* stack: it pins `torch 2.6.0+cu124` and `transformers 4.40.0`, which
  would replace the versions the other models are built against, and its `deepspeed` pin fails
  to build without `CUDA_HOME`. Inference needs only the cloned repository, which `setup.sh`
  provides. `INSTALL_BIOMEDPARSE_REQS` therefore defaults to `0`.

The pipeline imports model modules lazily, so if you do trim the environment, a missing
dependency only raises when that particular model is selected.

## Data

The benchmark uses five time-lapse sequences of microfluidic live-cell imaging in Cell Tracking
Challenge (CTC) format:

> J. Seiffarth et al., *Tracking one-in-a-million: large-scale benchmark for microbial
> single-cell tracking with experiment-aware robustness metrics.* Dataset,
> [doi:10.5281/zenodo.7260137](https://doi.org/10.5281/zenodo.7260137). Licence: CC BY 4.0.

```bash
mkdir -p .data && cd .data
curl -L -o ctc_format.zip "https://zenodo.org/records/7260137/files/ctc_format.zip?download=1"
unzip ctc_format.zip && rm ctc_format.zip
```

2.2 GB download, about 22 GB unpacked. Frame size differs slightly per sequence (1094x938,
1094x940, 1104x966, 1104x948, 1092x946); everything is resized to a 640 px longer side
before evaluation. Expected layout under `.data/` at the repository root:

```
.data/
├── 00/       t0000.tif … t0799.tif              800 frames, uint8
├── 00_GT/
│   ├── SEG/  man_seg0000.tif … man_seg0799.tif  uint16 instance labels
│   └── TRA/  (present in the archive, not used here)
├── 01/ 01_GT/  02/ 02_GT/  03/ 03_GT/  04/ 04_GT/
```

`load_paths()` derives the image path from the mask path, so the naming has to match exactly:
sequence directories `00`–`04`, ground truth in `NN_GT/SEG/`, and `man_segXXXX.tif` paired with
`tXXXX.tif`. Verify before trusting a run:

```bash
python -c "from pipeline.emsig_model_comparison_pipeline import load_paths; \
           print({i: len(load_paths(str(i))) for i in range(5)})"
# expected: {0: 800, 1: 800, 2: 800, 3: 800, 4: 800}
```

The pipeline refuses to start if no image/mask pair is found.

## Usage

Evaluate a single model:

```bash
python -m pipeline.emsig_model_comparison_pipeline --device cuda:0 --model cellpose
```

Useful flags: `--save_preds` writes one overlay PNG per frame to `.out/`, `--show_preds`
additionally displays them (only together with `--save_preds`), and `--inference_time_only`
skips the metrics and writes `<model>_timing.pt` instead of overwriting a full result file.

Evaluate several models:

```bash
./eval_all.sh                        # all models on cuda:0
DEVICE=cpu ./eval_all.sh
MODELS="cellpose cpn" ./eval_all.sh
./eval_all.sh --save_preds           # extra flags are forwarded
```

A failing model does not stop the others; the script prints a summary and exits non-zero if any
model failed. Results are written to `.out/<model>_results.pt` and can be printed with:

```bash
python show_results.py
```

## Metrics

Per model the pipeline stores mask AP (`torchmetrics.MeanAveragePrecision`, `iou_type="segm"`),
Panoptic Quality, Modified Panoptic Quality, and mean and median per-image inference time.
Five properties matter when reading the numbers:

- **Inference times are not uniformly GPU times.** StarDist runs on the CPU because TensorFlow
  is installed without CUDA extras (see "Environments"); its timing is not comparable with the
  other ten. Times are wall-clock per image including pre- and post-processing, measured after
  `torch.cuda.synchronize()`, and both mean and median are stored.
- **Evaluation resolution.** Images and ground truth are resized so the longer side is 640 px
  (masks with `INTER_NEAREST_EXACT`) before any metric is computed. The reported values are not
  native-resolution values.
- **AP is `AP@[.5:.95]` at `maxDets=10000`, not COCO's `AP@100`.** The cap is raised because
  dense frames contain more than 1000 annotated objects; `max_detection_thresholds` is
  `[100, 1000, 10000]`.
- **AP is only defined for models that return per-instance confidences.** Cellpose, Omnipose,
  the distance-based U-Net, Florence-2 and 4M-21 return none, so their result files store
  `AP: None` together with `AP_unavailable_reason` instead of a sentinel value. The confidence
  scores that do exist are not commensurable across models (SAM/SAM2 report predicted mask IoU,
  CPN objectness, StarDist an object probability), so AP is best read within a model family.
- **Panoptic Quality counts the image background as a class.** Cells are the "thing" category 1,
  background the "stuff" category 0, so the category-averaged PQ is
  `(PQ_cells + PQ_background) / 2` and an empty prediction already scores about 0.5. The metric
  is therefore configured with `return_per_class=True`: `PO` is a 2×3 tensor whose **first row is
  cells** (PQ, SQ, RQ) and second row background. Report the cells row. Modified Panoptic
  Quality has no per-class option in torchmetrics and stays category-averaged.

BiomedParse is prompted for a semantic foreground mask and returns a single foreground label
(one segment covering all foreground pixels, however scattered) plus one image-level
confidence, not separated instances. Its instance-level AP and PQ
are consequently not comparable with the instance segmenters.

## Model weights

`./setup.sh` downloads only the checkpoints the code loads from disk:

| File | Source |
| --- | --- |
| `model_checkpoints/sam/sam_vit_h_4b8939.pth` | Meta, `dl.fbaipublicfiles.com` (2.4 GB) |
| `model_checkpoints/sam2/sam2_hiera_large.pt` | Meta, `dl.fbaipublicfiles.com` (856 MB) |
| `model_checkpoints/sam2/sam2.1_hiera_large.pt` | Meta, `dl.fbaipublicfiles.com` (856 MB) |
| `model_checkpoints/fourm21/text_tokenizer_4m_wordpiece_30k.json` | `apple/ml-4m` (1.4 MB) |
| `model_checkpoints/distance_based/distance_model_ranger.pth` + `.json` | Zenodo 10.5281/zenodo.7221152 (177 MB) |

Everything else is fetched from the HuggingFace hub at first run and cached there: Florence-2,
the 4M-21 transformer and tokenizer weights, and BiomedParse. Cellpose, Omnipose, StarDist and
CPN download their own weights on first use.

BiomedParse is gated: accept the terms on
[huggingface.co/microsoft/BiomedParse](https://huggingface.co/microsoft/BiomedParse), then
export a token before running it.

```bash
export HUGGINGFACE_HUB_TOKEN=<your_token>
```

BiomedParse additionally needs the upstream repository at `.depen/BiomedParse`, which `setup.sh`
clones. Manually:

```bash
git clone https://github.com/microsoft/BiomedParse.git .depen/BiomedParse
```

Do not install that repository's `requirements.txt` into this environment — see "Environments".

## Credits and third-party code

The code in this repository is MIT-licensed (see `LICENSE`). That licence covers this code only.
**Several of the evaluated checkpoints are licensed for non-commercial or research use.** This
repository links to them and does not redistribute them; downstream users must comply with each
upstream licence.

### Vendored code

`pipeline/models/utils/{unets,utils,postprocessing}.py` are taken from
[microbeSEG](https://github.com/hip-satomi/microbeSEG) (MIT License, Copyright 2022 Tim Scherr,
KIT) and are byte-identical to upstream apart from an added attribution header. Full licence
text in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). If you use them, cite:

- T. Scherr, J. Seiffarth, B. Wollenhaupt, O. Neumann, M. P. Schilling, D. Kohlheyer, H. Scharr,
  K. Nöh, R. Mikut, "microbeSEG: A deep learning software tool with OMERO data management for
  efficient and accurate cell segmentation", PLOS ONE 17(11):e0277601, 2022,
  doi:10.1371/journal.pone.0277601
- T. Scherr, K. Löffler, M. Böhland, R. Mikut, "Cell segmentation and tracking using CNN-based
  distance predictions and a graph-based matching strategy", PLOS ONE 15(12):e0243219, 2020,
  doi:10.1371/journal.pone.0243219

### Weight licences

| Model | Code licence | Weights licence |
| --- | --- | --- |
| Segment Anything | Apache-2.0 | Apache-2.0 |
| SAM 2 / SAM 2.1 | Apache-2.0 | Apache-2.0 |
| CPN (celldetection) | Apache-2.0 | Apache-2.0 |
| Florence-2 | MIT | MIT |
| Cellpose (`cyto3`) | BSD-3-Clause | CC BY-NC (trained on CC BY-NC data) |
| Omnipose | MIT | see upstream |
| StarDist (`2D_versatile_fluo`) | BSD-3-Clause | see the model card |
| 4M-21 | Apache-2.0 (`apple/ml-4m`) | **EPFL/Apple Sample Code License v1.1 — non-commercial** |
| BiomedParse | Apache-2.0 | **CC BY-NC-SA 4.0, gated, research use only** |
| Distance-based (microbeSEG U-Net) | MIT | **CC BY-NC 3.0 — non-commercial** |

### Model citations

- **Segment Anything** — Kirillov et al., arXiv:2304.02643, 2023.
- **SAM 2 / SAM 2.1** — Ravi et al., arXiv:2408.00714, 2024.
- **Cellpose (`cyto3`)** — Stringer et al., Nature Methods 18(1):100–106, 2021, *and*
  Stringer & Pachitariu, "Cellpose3: one-click image restoration for improved cellular
  segmentation", Nature Methods 22:592–599, 2025, doi:10.1038/s41592-025-02595-5 (upstream asks
  for both for the `cyto3` model).
- **Omnipose** — Cutler et al., Nature Methods 19:1438–1448, 2022,
  doi:10.1038/s41592-022-01639-4 (also cite Cellpose; Omnipose runs on the `cellpose_omni` fork).
- **StarDist** — Schmidt et al., MICCAI 2018, doi:10.1007/978-3-030-00934-2_30; Weigert et al.,
  WACV 2020, doi:10.1109/WACV45572.2020.9093435.
- **CPN / celldetection** — Upschulte et al., Medical Image Analysis 77:102371, 2022,
  doi:10.1016/j.media.2022.102371.
- **Florence-2** — Xiao et al., arXiv:2311.06242.
- **4M-21** — Bachmann et al., arXiv:2406.09406, 2024.
- **BiomedParse** — Zhao et al., Nature Methods 22(1):166–176, 2025.
- **Distance-based U-Net** — the two microbeSEG citations above. The Zenodo record additionally
  asks users of these weights to cite Omnipose and the Cell Tracking Challenge (Ulman et al.,
  Nature Methods 14:1141–1152, 2017, doi:10.1038/nmeth.4473).

## How to cite

See [CITATION.cff](CITATION.cff), or cite the journal article:

```bibtex
@article{friederich2025eap4emsig,
  title   = {{EAP4EMSIG} -- enhancing event-driven microscopy for microfluidic single-cell analysis},
  author  = {Friederich, Nils and Yamachui Sitcheu, Angelo Jovin and Nassal, Annika and
             Yildiz, Erenus and Pesch, Matthias and Beichter, Maximilian and Scholtes, Lukas and
             Akbaba, Bahar and Lautenschlager, Thomas and Neumann, Oliver and
             Kohlheyer, Dietrich and Scharr, Hanno and Seiffarth, Johannes and N{\"o}h, Katharina and
             Mikut, Ralf},
  journal = {at - Automatisierungstechnik},
  volume  = {73},
  number  = {10},
  pages   = {808--823},
  year    = {2025},
  doi     = {10.1515/auto-2025-0018}
}
```

Please also cite the dataset (Zenodo 10.5281/zenodo.7260137) and the models you rely on.

## Known limitations

- There is no continuous integration and no test suite. The models need a GPU, gated weights and
  a 22 GB dataset, which makes automated runs impractical here.
- The results in `.out/` are not part of this repository.
- `environment.yml` is derived from the environment the published runs were produced in, and its
  Conda layer resolves to exactly those PyTorch builds. A full from-scratch install including the
  pip layer has not been re-validated; `cellpose-omni` in particular is pinned to the newest
  release available on PyPI rather than to the source install that environment happens to carry.
- Three model wrappers were corrected after the published runs: the 4M-21 prediction is mapped
  back into its centre crop instead of being stretched across the frame, SAM and SAM 2 no longer
  let a larger mask overwrite a smaller one nested inside it, and the BiomedParse confidence is
  averaged over the predicted region rather than over the whole frame. These shift the affected
  models' values but not the ranking: the models concerned score close to zero on this data either
  way, and the leading methods (Cellpose, Omnipose, CPN, distance-based) are untouched by all
  three fixes.
- Panoptic Quality is now reported per class. Earlier revisions printed the category average over
  cells and image background; the cells row is the more informative number, and the two differ
  considerably because the background class is easy. This is a reporting choice rather than a
  correction, so state which of the two you quote.


## Acknowledgments
This work was supported by the President’s Initiative and Networking Funds of the Helmholtz Association of German Research Centres [Grant EMSIG ZT-IPF-04-44]. The Helmholtz Association funds this project under the "Helmholtz Imaging Platform", the authors N. Friederich, A. J. Yamachui Sitcheu and R. Mikut under the program "Natural, Artificial and Cognitive Information Processing (NACIP)", the authors N. Friederich and A. J. Yamachui Sitcheu through the graduate school "Helmholtz Information & Data Science School for Health (HIDSS4Health)" and the author Johannes Seiffarth through the graduate school "Helmholtz School for Data Science in Life, Earth and Energy (HDS-LEE)".