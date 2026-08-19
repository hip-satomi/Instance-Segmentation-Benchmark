#!/usr/bin/env bash
set -uo pipefail

# Prepares a local setup for this repository: creates the Conda environment, clones the
# BiomedParse dependency, and downloads the model checkpoints that are loaded from disk.
#
# Checkpoints that the code pulls from the HuggingFace hub at run time (Florence-2, 4M-21
# transformer weights, BiomedParse weights) are deliberately NOT downloaded here.
#
# Downloads are best-effort: a failing one is reported and the script continues, so a partial
# setup still leaves the other models usable.
#
# INSTALL_BIOMEDPARSE_REQS defaults to 0 on purpose. BiomedParse's requirements.txt is its
# *training* stack: it pins torch 2.6.0+cu124 and transformers 4.40.0, which would replace the
# torch 2.4.0+cu118 / transformers 4.44.2 that the other models are built against, and its
# deepspeed pin fails to build without CUDA_HOME. Inference works without it -- verified by
# building the BiomedParse model graph in an environment created from environment.yml.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${ROOT_DIR}/environment.yml"
ENV_NAME="${ENV_NAME:-eap4emsig}"
CLONE_BIOMEDPARSE="${CLONE_BIOMEDPARSE:-1}"
INSTALL_BIOMEDPARSE_REQS="${INSTALL_BIOMEDPARSE_REQS:-0}"
DOWNLOAD_MODEL_CHECKPOINTS="${DOWNLOAD_MODEL_CHECKPOINTS:-1}"
CREATE_ENV="${CREATE_ENV:-1}"
FORCE_REDOWNLOAD="${FORCE_REDOWNLOAD:-0}"

SAM_VIT_H_URL="${SAM_VIT_H_URL:-https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth}"
SAM2_LARGE_URL="${SAM2_LARGE_URL:-https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt}"
SAM2_1_LARGE_URL="${SAM2_1_LARGE_URL:-https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt}"
# The 4M-21 text tokenizer ships with the apple/ml-4m source tree, not with the model repository.
FOURM21_TOKENIZER_URL="${FOURM21_TOKENIZER_URL:-https://raw.githubusercontent.com/apple/ml-4m/main/fourm/utils/tokenizer/trained/text_tokenizer_4m_wordpiece_30k.json}"

# Zenodo 10.5281/zenodo.7221152 -- CC BY-NC 3.0 (non-commercial). See the README credits
# section for the citations the upstream asks for.
DISTANCE_MODEL_RANGER_URL="${DISTANCE_MODEL_RANGER_URL:-https://zenodo.org/records/7221152/files/distance_model_ranger.pth?download=1}"
DISTANCE_MODEL_RANGER_JSON_URL="${DISTANCE_MODEL_RANGER_JSON_URL:-https://zenodo.org/records/7221152/files/distance_model_ranger.json?download=1}"

FAILED_DOWNLOADS=()

log() {
  printf "[setup] %s\n" "$*"
}

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf "[setup] ERROR: Required command '%s' not found.\n" "$1" >&2
    exit 1
  fi
}

create_or_update_env() {
  if [[ "${CREATE_ENV}" != "1" ]]; then
    log "Skipping Conda environment (CREATE_ENV=${CREATE_ENV})"
    return 0
  fi
  require_cmd conda
  if ! conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
    log "Creating Conda environment '${ENV_NAME}' from environment.yml"
    conda env create -f "${ENV_FILE}" -n "${ENV_NAME}" \
      || { log "ERROR: creating Conda environment '${ENV_NAME}' failed."; return 1; }
  else
    log "Updating existing Conda environment '${ENV_NAME}' from environment.yml"
    conda env update -f "${ENV_FILE}" -n "${ENV_NAME}" --prune \
      || { log "ERROR: updating Conda environment '${ENV_NAME}' failed."; return 1; }
  fi
}

prepare_directories() {
  mkdir -p "${ROOT_DIR}/.out"
  mkdir -p "${ROOT_DIR}/model_checkpoints/sam"
  mkdir -p "${ROOT_DIR}/model_checkpoints/sam2"
  mkdir -p "${ROOT_DIR}/model_checkpoints/fourm21"
  mkdir -p "${ROOT_DIR}/model_checkpoints/distance_based"
}

download_file_if_needed() {
  local url="$1"
  local target_path="$2"
  local label="$3"

  if [[ -s "${target_path}" && "${FORCE_REDOWNLOAD}" != "1" ]]; then
    log "Skipping ${label}; file already exists: ${target_path}"
    return 0
  fi

  log "Downloading ${label}"
  if curl -L --fail --retry 3 --retry-delay 3 -o "${target_path}.tmp" "${url}"; then
    mv "${target_path}.tmp" "${target_path}"
  else
    rm -f "${target_path}.tmp"
    log "WARNING: failed to download ${label} from ${url}"
    FAILED_DOWNLOADS+=("${label}")
  fi
}

download_model_checkpoints() {
  if [[ "${DOWNLOAD_MODEL_CHECKPOINTS}" != "1" ]]; then
    log "Skipping model checkpoint downloads (DOWNLOAD_MODEL_CHECKPOINTS=${DOWNLOAD_MODEL_CHECKPOINTS})"
    return 0
  fi
  require_cmd curl

  download_file_if_needed "${SAM_VIT_H_URL}" \
    "${ROOT_DIR}/model_checkpoints/sam/sam_vit_h_4b8939.pth" "SAM ViT-H checkpoint (2.4 GB)"

  download_file_if_needed "${SAM2_LARGE_URL}" \
    "${ROOT_DIR}/model_checkpoints/sam2/sam2_hiera_large.pt" "SAM2 large checkpoint (856 MB)"

  download_file_if_needed "${SAM2_1_LARGE_URL}" \
    "${ROOT_DIR}/model_checkpoints/sam2/sam2.1_hiera_large.pt" "SAM2.1 large checkpoint (856 MB)"

  download_file_if_needed "${FOURM21_TOKENIZER_URL}" \
    "${ROOT_DIR}/model_checkpoints/fourm21/text_tokenizer_4m_wordpiece_30k.json" "4M-21 text tokenizer (1.4 MB)"

  download_file_if_needed "${DISTANCE_MODEL_RANGER_URL}" \
    "${ROOT_DIR}/model_checkpoints/distance_based/distance_model_ranger.pth" "Distance-based ranger checkpoint (177 MB)"

  download_file_if_needed "${DISTANCE_MODEL_RANGER_JSON_URL}" \
    "${ROOT_DIR}/model_checkpoints/distance_based/distance_model_ranger.json" "Distance-based ranger config"
}

bootstrap_biomedparse_repo() {
  local dep_root="${ROOT_DIR}/.depen"
  local biomedparse_dir="${dep_root}/BiomedParse"

  if [[ "${CLONE_BIOMEDPARSE}" != "1" ]]; then
    log "Skipping BiomedParse clone (CLONE_BIOMEDPARSE=${CLONE_BIOMEDPARSE})"
    return 0
  fi
  require_cmd git
  mkdir -p "${dep_root}"

  if [[ -d "${biomedparse_dir}/.git" ]]; then
    log "BiomedParse already exists. Pulling latest changes."
    git -C "${biomedparse_dir}" pull --ff-only || true
  elif [[ -d "${biomedparse_dir}" ]]; then
    log "Directory ${biomedparse_dir} exists but is not a git repo. Skipping clone."
  else
    log "Cloning BiomedParse into .depen/BiomedParse"
    git clone https://github.com/microsoft/BiomedParse.git "${biomedparse_dir}" \
      || log "WARNING: cloning BiomedParse failed; the 'biomedparse' model will not be usable."
  fi

  if [[ "${INSTALL_BIOMEDPARSE_REQS}" != "1" ]]; then
    log "Not installing BiomedParse requirements (they are its training stack and would replace"
    log "  torch/transformers; inference works without them). Set INSTALL_BIOMEDPARSE_REQS=1 to override."
  elif [[ "${CREATE_ENV}" != "1" ]]; then
    log "Skipping BiomedParse requirements (CREATE_ENV=0: no Conda environment is managed here)"
  elif [[ -f "${biomedparse_dir}/assets/requirements/requirements.txt" ]]; then
    log "Installing BiomedParse requirements into '${ENV_NAME}' -- this REPLACES torch and transformers"
    conda run -n "${ENV_NAME}" pip install -r "${biomedparse_dir}/assets/requirements/requirements.txt" \
      || log "WARNING: installing BiomedParse requirements failed."
  fi
}

print_next_steps() {
  cat <<EOF

Setup finished.

Next steps:
  1) Activate the environment:
     conda activate ${ENV_NAME}

  2) Download the dataset into .data/ -- see the README section "Data".

  3) Check that the core dependencies import:
     python -c "import torch, torchmetrics, cv2, tifffile; print('core ok', torch.__version__, torch.cuda.is_available())"

  4) Check that the dataset is where the pipeline expects it:
     python -c "from pipeline.emsig_model_comparison_pipeline import load_paths; \\
                print({i: len(load_paths(str(i))) for i in range(5)})"
     # expected: {0: 800, 1: 800, 2: 800, 3: 800, 4: 800}

  5) Run one model (all eleven run from this environment):
     python -m pipeline.emsig_model_comparison_pipeline --device cuda:0 --model cellpose

  6) Or run all of them:
     ./eval_all.sh

BiomedParse needs its weights accepted on huggingface.co/microsoft/BiomedParse (gated) and
an authenticated session:
     export HUGGINGFACE_HUB_TOKEN=<your_token>
EOF

  if [ ${#FAILED_DOWNLOADS[@]} -ne 0 ]; then
    printf "\n[setup] WARNING: these downloads failed and the related models will not run:\n"
    printf "  - %s\n" "${FAILED_DOWNLOADS[@]}"
    return 1
  fi
}

main() {
  log "Repository root: ${ROOT_DIR}"
  create_or_update_env || exit 1
  prepare_directories
  bootstrap_biomedparse_repo
  download_model_checkpoints
  print_next_steps
}

main "$@"
