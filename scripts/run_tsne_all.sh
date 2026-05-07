#!/bin/bash
# Run t-SNE for best checkpoints of CUB, Aircraft, SCARS
# Best = highest All accuracy on disjoint test set among fully completed runs
# Output: tsne_plots/*.png

set -e
source ~/anaconda3/etc/profile.d/conda.sh
conda activate seal
export PYTHONPATH=/media/RAID5Array/backup_home/tindd4/DiffusionSeal/SEAL

GPU=${1:-6}   # default GPU 6, override: bash run_tsne_all.sh 2

BASE="dev_outputs/simgcd_baseline/log"

echo "=== Running t-SNE on GPU $GPU ==="

# ──────────────────────────────────────────────
# CUB — Best: All=0.7993 (cub_diffusion_cgcw_w01, ep=199)
# ──────────────────────────────────────────────
CUDA_VISIBLE_DEVICES=$GPU python plot_tsne.py \
    --checkpoint "$BASE/cub_kltemp=1.5_cub_diffusion_cgcw_w01_seal_(10.04.2026_|_49.736)/checkpoints/model.pt" \
    --dataset_name cub --model_name vit_dino_v2 \
    --use_ssb_splits --tag cub_best

# ──────────────────────────────────────────────
# SCARS — Best: All=0.8034 (scars_abl_alpha_0.75, ep=199)
# ──────────────────────────────────────────────
CUDA_VISIBLE_DEVICES=$GPU python plot_tsne.py \
    --checkpoint "$BASE/scars_kltemp=0.5_scars_abl_alpha_0.75_seal_(05.05.2026_|_18.338)/checkpoints/model.pt" \
    --dataset_name scars --model_name vit_dino_v2 \
    --use_ssb_splits --tag scars_best

# ──────────────────────────────────────────────
# Aircraft — Best: All=0.7714 (aircraft_abl_alpha_0.0, ep=199)
# ──────────────────────────────────────────────
CUDA_VISIBLE_DEVICES=$GPU python plot_tsne.py \
    --checkpoint "$BASE/aircraft_kltemp=1.0_aircraft_abl_alpha_0.0_seal_(05.05.2026_|_18.415)/checkpoints/model.pt" \
    --dataset_name aircraft --model_name vit_dino_v2 \
    --use_ssb_splits --tag aircraft_best

echo "=== All t-SNE plots saved to tsne_plots/ ==="
