#!/bin/bash
# Multi-GPU training from a yaml config.
#
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/train.sh example_expts/train_wip_si.yaml
#
# Outputs (config copy, checkpoints, nohup.log) go to $WIP_EXPT_ROOT/<host>_G<gpus>_<config name>
# (default WIP_EXPT_ROOT: <repo>/experiments). Set DEBUG_MODE=True to disable Weights & Biases.

set -e

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <path_to_yaml>"
    exit 1
fi

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$REPO_ROOT/scripts/helper_fns.sh"

YAML_PATH=$(realpath "$1")
EXP_ROOT=${WIP_EXPT_ROOT:-$REPO_ROOT/experiments}
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

NEW_DIR="$EXP_ROOT/$(hostname)_G$(echo $CUDA_VISIBLE_DEVICES | tr -d ',')_$(basename "$YAML_PATH" .yaml)"
mkdir -p "$NEW_DIR"
cp "$YAML_PATH" "$NEW_DIR/config.yaml"

num_devices=$(get_cuda_visible_devices)
master_port=$(find_free_port)

# relative paths in the configs (datasets/, checkpoints/) are resolved from the repo root
cd "$REPO_ROOT"

echo -e "Using $num_devices GPUs"
echo -e "Logging to:\n\t $NEW_DIR/nohup.log"
python -m torch.distributed.run --nproc-per-node="$num_devices" --master_port="$master_port" \
    scripts/train_from_config.py -cfg="$YAML_PATH" -od="$NEW_DIR" > "$NEW_DIR/nohup.log" 2>&1
