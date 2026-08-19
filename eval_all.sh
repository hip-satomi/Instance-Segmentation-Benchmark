#!/usr/bin/env bash
#
# Evaluate every model of the benchmark sequentially.
#
#   ./eval_all.sh                       # all models on cuda:0
#   DEVICE=cpu ./eval_all.sh            # pick another device
#   MODELS="cellpose cpn" ./eval_all.sh # only a subset
#   ./eval_all.sh --save_preds          # extra flags are forwarded to the pipeline
#
# Models are run one by one and a failure does not stop the remaining ones; a summary is
# printed at the end and the script exits non-zero if any model failed. Note that the models
# need different Python environments (see the README section "Environments"), so running the
# full list from a single environment is expected to report failures.

set -uo pipefail

# `python -m pipeline...` only resolves from the repository root.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

DEVICE="${DEVICE:-cuda:0}"
read -r -a MODELS <<< "${MODELS:-cpn florence-2 omnipose cellpose segment-anything segment-anything2 segment-anything2.1 distance-based 4m21 stardist biomedparse}"

failed=()
for model in "${MODELS[@]}"; do
  echo "=== ${model} (device: ${DEVICE}) ==="
  if ! python -m pipeline.emsig_model_comparison_pipeline --device "${DEVICE}" --model "${model}" "$@"; then
    echo "!!! ${model} failed"
    failed+=("${model}")
  fi
done

echo
echo "=== summary ==="
echo "ran:    ${#MODELS[@]} model(s)"
if [ ${#failed[@]} -eq 0 ]; then
  echo "failed: none"
else
  echo "failed: ${failed[*]}"
  exit 1
fi
