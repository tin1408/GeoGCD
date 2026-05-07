"""
t-SNE visualization for DiffusionSEAL checkpoints.

Usage:
    python plot_tsne.py --checkpoint <path/to/model.pt> \
                        --dataset_name cub \
                        --model_name vit_dino_v2 \
                        --output_dir tsne_plots/

Examples:
    # CUB - Diffusion
    python plot_tsne.py \
        --checkpoint dev_outputs/simgcd_baseline/log/cub_kltemp=1.5_cub_diffusion_seal_(08.04.2026_|_08.156)/checkpoints/model.pt \
        --dataset_name cub --model_name vit_dino_v2 --tag cub_diffusion

    # CUB - Diffusion + CGCW
    python plot_tsne.py \
        --checkpoint "dev_outputs/simgcd_baseline/log/cub_kltemp=1.5_cub_diffusion_cgcw_w01_seal_(10.04.2026_|_49.736)/checkpoints/model.pt" \
        --dataset_name cub --model_name vit_dino_v2 --tag cub_diffusion_cgcw_w01
"""

import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.manifold import TSNE

from data.augmentations import get_transform
from data.get_datasets import get_datasets_v2, get_class_splits
from model import vit_threeHeads_v2, vit_twoHeads_v2
import vision_transformer as vits
import vision_transformers_v2 as vits_v2
from config import dinov2_pretrain_path, dino_pretrain_path

from birds_category import trees as birds_category_list
from birds_category import get_order_family_target_np as get_birds_order_family_target
from aircraft_category import trees as aircraft_category_list
from aircraft_category import get_order_family_target_np as get_aircraft_order_family_target
from cars_category import trees as cars_category_list
from cars_category import get_order_family_target_np as get_cars_order_family_target

two_level_datasets = ['scars']


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(model, loader, device='cuda'):
    """Extract (backbone_feat, species_proj, label) from loader."""
    all_backbone = []
    all_proj     = []
    all_labels   = []

    model.eval()
    for images, labels, *_ in tqdm(loader, desc='Extracting features'):
        images = images.to(device)
        # backbone features
        feat_bb = model.module.backbone(images)          # (B, 768)
        feat    = model.module.features(feat_bb)          # (B, feat_size)
        # species projection (finest-grained)
        if hasattr(model.module, 'projector_fine'):
            if isinstance(model.module, vit_threeHeads_v2):
                feat_size = model.module.feature_size
                species_input = feat[:, feat_size // 3 * 2 : feat_size]
            else:  # twoHeads
                feat_size = model.module.feature_size
                species_input = feat[:, feat_size // 2 : feat_size]
            species_proj, _ = model.module.projector_fine(species_input)
        else:
            species_proj = feat_bb

        all_backbone.append(feat_bb.cpu().float())
        all_proj.append(species_proj.cpu().float())
        all_labels.append(labels.cpu())

    return (torch.cat(all_backbone).numpy(),
            torch.cat(all_proj).numpy(),
            torch.cat(all_labels).numpy())


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_tsne(embeddings_2d, labels, train_classes, title, save_path,
              coarse_labels=None, coarse_title=''):
    n_classes = len(np.unique(labels))
    is_old = np.array([l in train_classes for l in labels])

    fig, axes = plt.subplots(1, 2 if coarse_labels is not None else 1,
                             figsize=(14 if coarse_labels is not None else 7, 6))
    if coarse_labels is None:
        axes = [axes]

    # ---- Plot 1: Old vs New ----
    ax = axes[0]
    colors = np.where(is_old, 0, 1)
    scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1],
                         c=colors, cmap='coolwarm', s=4, alpha=0.6)
    ax.set_title(f'{title}\nOld (blue) vs New (red)')
    ax.axis('off')
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='steelblue',
                   markersize=8, label=f'Old ({is_old.sum()})'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='tomato',
                   markersize=8, label=f'New ({(~is_old).sum()})'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

    # ---- Plot 2: Coarse hierarchy label ----
    if coarse_labels is not None:
        ax2 = axes[1]
        unique_coarse = np.unique(coarse_labels)
        palette = cm.get_cmap('tab20', len(unique_coarse))
        for i, cl in enumerate(unique_coarse):
            mask = coarse_labels == cl
            ax2.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                        color=palette(i), s=4, alpha=0.5)
        ax2.set_title(f'{title}\n{coarse_title}')
        ax2.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved → {save_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',   type=str, required=True)
    parser.add_argument('--dataset_name', type=str, default='cub',
                        choices=['cub', 'aircraft', 'scars'])
    parser.add_argument('--model_name',   type=str, default='vit_dino_v2',
                        choices=['vit_dino', 'vit_dino_v2'])
    parser.add_argument('--tag',          type=str, default='model',
                        help='Short name used in output filenames')
    parser.add_argument('--output_dir',   type=str, default='tsne_plots')
    parser.add_argument('--num_workers',  type=int, default=4)
    parser.add_argument('--batch_size',   type=int, default=256)
    parser.add_argument('--use_ssb_splits', action='store_true', default=True)
    parser.add_argument('--n_views',      type=int, default=2)
    parser.add_argument('--transform',    type=str, default='imagenet')
    parser.add_argument('--perplexity',   type=float, default=30)
    parser.add_argument('--max_samples',  type=int, default=5000,
                        help='Max samples to run t-SNE on (for speed)')
    # SEAL-specific (needed for dataset loading)
    parser.add_argument('--grad_from_block', type=int, default=11)
    parser.add_argument('--image_size',   type=int, default=224)
    parser.add_argument('--feat_dim',     type=int, default=768)
    parser.add_argument('--num_mlp_layers', type=int, default=3)
    parser.add_argument('--feature_size', type=int, default=768)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Dataset split info ----
    args.interpolation = 3
    args.crop_pct = 0.875
    args.prop_train_labels = 0.5
    args.random_seed = 0
    args = get_class_splits(args)
    args.num_labeled_classes   = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)
    args.mlp_out_dim = args.num_labeled_classes + args.num_unlabeled_classes

    if args.dataset_name == 'cub':
        num_superclass = max(i[1] for i in birds_category_list)
        num_fine       = max(i[2] for i in birds_category_list)
        get_order_family = get_birds_order_family_target
    elif args.dataset_name == 'aircraft':
        num_superclass = max(i[2] for i in aircraft_category_list)
        num_fine       = max(i[1] for i in aircraft_category_list)
        get_order_family = get_aircraft_order_family_target
    else:  # scars
        num_superclass = max(i[1] for i in cars_category_list)
        num_fine       = 0
        get_order_family = get_cars_order_family_target

    # ---- Backbone ----
    if args.model_name == 'vit_dino_v2':
        backbone = vits_v2.__dict__['vit_base']()
        backbone.load_state_dict(torch.load(dinov2_pretrain_path, map_location='cpu'))
    else:
        backbone = vits.__dict__['vit_base']()
        backbone.load_state_dict(torch.load(dino_pretrain_path, map_location='cpu'))

    for p in backbone.parameters():
        p.requires_grad = False

    # ---- Model ----
    if args.dataset_name in two_level_datasets:
        model = vit_twoHeads_v2(backbone=backbone, in_dim=args.feat_dim,
                                num_class=num_fine, num_superclass=num_superclass,
                                num_fine=args.mlp_out_dim, nlayers=args.num_mlp_layers,
                                feature_size=args.feature_size)
    else:
        model = vit_threeHeads_v2(backbone=backbone, in_dim=args.feat_dim,
                                  num_class=num_fine, num_superclass=num_superclass,
                                  num_fine=args.mlp_out_dim, nlayers=args.num_mlp_layers,
                                  feature_size=args.feature_size)

    model = nn.DataParallel(model).cuda()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state = ckpt['model'] if 'model' in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    print(f'Loaded checkpoint: {args.checkpoint}')

    # ---- Data ----
    _, test_transform = get_transform(args.transform, image_size=args.image_size, args=args)
    from data.augmentations import get_transform as _gt
    _, test_dataset, _, _, _, _ = get_datasets_v2(
        args.dataset_name, None, test_transform, args)

    loader = DataLoader(test_dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers,
                        pin_memory=False)

    # ---- Extract ----
    backbone_feats, proj_feats, labels = extract_features(model, loader)

    # ---- Coarse labels ----
    if args.dataset_name not in two_level_datasets:
        order_l, family_l = get_order_family(labels)
        coarse_labels = family_l.numpy() if hasattr(family_l, 'numpy') else np.array(family_l)
        coarse_title  = 'Family labels'
    else:
        order_l = get_order_family(labels)
        coarse_labels = order_l.numpy() if hasattr(order_l, 'numpy') else np.array(order_l)
        coarse_title  = 'Order labels'

    # ---- Subsample for speed ----
    N = len(labels)
    if N > args.max_samples:
        idx = np.random.choice(N, args.max_samples, replace=False)
        backbone_feats = backbone_feats[idx]
        proj_feats     = proj_feats[idx]
        labels         = labels[idx]
        coarse_labels  = coarse_labels[idx]
        print(f'Subsampled {args.max_samples}/{N} points for t-SNE')

    # ---- t-SNE ----
    for feat_name, feats in [('backbone', backbone_feats), ('species_proj', proj_feats)]:
        print(f'Running t-SNE on {feat_name} ({feats.shape}) ...')
        tsne = TSNE(n_components=2, perplexity=args.perplexity,
                    random_state=42, n_iter=1000, verbose=1)
        emb = tsne.fit_transform(feats)

        save_path = os.path.join(
            args.output_dir, f'tsne_{args.tag}_{feat_name}.png')
        plot_tsne(emb, labels, set(args.train_classes),
                  title=f'{args.tag} | {feat_name}',
                  save_path=save_path,
                  coarse_labels=coarse_labels,
                  coarse_title=coarse_title)

    print('Done.')


if __name__ == '__main__':
    main()
