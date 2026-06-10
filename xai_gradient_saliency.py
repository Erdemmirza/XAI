"""
Gradient Saliency XAI for STG-NF Anomaly Detection
----------------------------------------------------
Computes |d(NLL)/d(input_coords)| for the top-K most anomalous test
segments, aggregates the absolute gradient by joint (18 joints), and
produces two figures:
  - bar chart of per-joint importance
  - skeleton overlay coloured by importance

Outputs → results/shanghaitech/
  gradient_saliency.npy
  gradient_saliency_bar.png
  gradient_saliency_skeleton.png

Usage:
  python xai_gradient_saliency.py \\
      --dataset ShanghaiTech \\
      --checkpoint checkpoints/ShanghaiTech_85_9.tar \\
      --num_workers 0
"""

import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from args import init_parser, init_sub_args
from dataset import get_dataset_and_loader
from models.STG_NF.model_pose import STG_NF
from utils.data_utils import trans_list
from utils.train_utils import init_model_params

# ── COCO-18 joint / skeleton metadata ──────────────────────────────────────────
JOINT_NAMES = [
    'Nose', 'Neck', 'R.Shldr', 'R.Elbow', 'R.Wrist',
    'L.Shldr', 'L.Elbow', 'L.Wrist',
    'R.Hip',  'R.Knee',  'R.Ankle',
    'L.Hip',  'L.Knee',  'L.Ankle',
    'R.Eye', 'L.Eye', 'R.Ear', 'L.Ear',
]

SKELETON_EDGES = [
    (1, 0),  (1, 2),  (2, 3),  (3, 4),
    (1, 5),  (5, 6),  (6, 7),
    (1, 8),  (8, 9),  (9, 10),
    (1, 11), (11, 12),(12, 13),
    (0, 14), (14, 16),
    (0, 15), (15, 17),
]

# Approximate normalised (x, y) positions for the skeleton plot (y=1 is top)
JPOS = {
    0:  (.50, .95),  1:  (.50, .82),
    2:  (.68, .72),  3:  (.78, .58),  4:  (.84, .44),
    5:  (.32, .72),  6:  (.22, .58),  7:  (.16, .44),
    8:  (.64, .52),  9:  (.64, .32),  10: (.64, .10),
    11: (.36, .52),  12: (.36, .32),  13: (.36, .10),
    14: (.57, 1.00), 15: (.43, 1.00),
    16: (.62, .98),  17: (.38, .98),
}


# ── model helpers ──────────────────────────────────────────────────────────────
def build_model(args, dataset):
    """Instantiate STG_NF and load the pretrained checkpoint."""
    model_args = init_model_params(args, dataset)
    model = STG_NF(**model_args)

    ck = torch.load(args.checkpoint, weights_only=False)
    model.load_state_dict(ck['state_dict'], strict=False)
    model.set_actnorm_init()
    print(f"Checkpoint loaded from '{args.checkpoint}' (epoch {ck['epoch']})")

    model.eval()
    return model.to(args.device)


def score_test_set(model, loader, device):
    """Run inference over the full test set; return (all_x, all_nll)."""
    all_x, all_nll = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc='Scoring test set'):
            data = [d.to(device, non_blocking=True) for d in batch]
            x    = data[0][:, :2].float()           # (B, 2, T, V)
            score = data[-2].amin(dim=-1)            # (B,)
            _, nll = model(x,
                           label=torch.ones(x.shape[0], device=device),
                           score=score)
            all_x.append(x.cpu())
            all_nll.append(nll.cpu())

    return torch.cat(all_x), torch.cat(all_nll)


# ── gradient saliency ──────────────────────────────────────────────────────────
def compute_saliency(model, samples, device):
    """
    For each sample compute |d(NLL)/d(x)|, then average over the xy-channel
    and time dimensions to get a per-joint importance vector.

    samples : (N, 2, T, V)
    Returns : (V,)  – mean absolute gradient per joint
    """
    model.eval()
    # Don't waste memory on parameter gradients during XAI
    for p in model.parameters():
        p.requires_grad_(False)

    V = samples.shape[-1]           # 18
    accum = np.zeros(V, dtype=np.float64)

    for i in tqdm(range(len(samples)), desc='Computing gradients'):
        x = samples[i:i+1].clone().to(device).float()
        x.requires_grad_(True)

        _, nll = model(x,
                       label=torch.ones(1, device=device),
                       score=torch.ones(1, device=device))
        nll.backward()

        # x.grad : (1, 2, T, V)  →  mean |grad| over xy and time → (V,)
        g = x.grad.detach().cpu().numpy()
        accum += np.abs(g[0]).mean(axis=(0, 1))     # mean over C=2 and T

    # Re-enable parameter gradients (good practice)
    for p in model.parameters():
        p.requires_grad_(True)

    return accum / len(samples)


# ── visualisation ──────────────────────────────────────────────────────────────
def _normalise(arr):
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-9)


def plot_bar(saliency, title, path):
    norm   = _normalise(saliency)
    colors = cm.Reds(0.30 + 0.70 * norm)

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(JOINT_NAMES, saliency, color=colors, edgecolor='white', linewidth=0.4)
    ax.set_ylabel('Mean |∂NLL / ∂x|', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  saved -> {path}')


def plot_skeleton(saliency, title, path):
    norm = _normalise(saliency)
    cmap = cm.Reds

    fig, ax = plt.subplots(figsize=(5, 7))
    ax.set_xlim(-.1, 1.1)
    ax.set_ylim(-.05, 1.12)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=11, fontweight='bold')

    for u, v in SKELETON_EDGES:
        xs = [JPOS[u][0], JPOS[v][0]]
        ys = [JPOS[u][1], JPOS[v][1]]
        edge_c = cmap((norm[u] + norm[v]) / 2)
        ax.plot(xs, ys, color=edge_c, linewidth=2.5,
                solid_capstyle='round', zorder=1)

    for j in range(18):
        x, y = JPOS[j]
        size  = 60 + 260 * norm[j]
        ax.scatter(x, y, s=size, c=[cmap(norm[j])],
                   edgecolors='#333', linewidths=.6, zorder=2)
        ax.annotate(JOINT_NAMES[j], (x, y),
                    xytext=(5, 3), textcoords='offset points',
                    fontsize=6.5, color='#222')

    sm = cm.ScalarMappable(cmap=cmap,
                           norm=plt.Normalize(vmin=saliency.min(),
                                              vmax=saliency.max()))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='Gradient saliency',
                 fraction=.025, pad=.02, shrink=.70)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  saved -> {path}')


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    parser = init_parser()
    parser.add_argument('--top_k', type=int, default=50,
                        help='Analyse the N most-anomalous test segments (default 50)')
    args = parser.parse_args()
    args, _ = init_sub_args(args)

    out_dir = os.path.join('results', args.dataset.lower().replace('-', '_'))
    os.makedirs(out_dir, exist_ok=True)

    # ── load data & model ──
    print('Loading test dataset …')
    dataset, loader = get_dataset_and_loader(
        args, trans_list=trans_list, only_test=True)

    print('Building model …')
    model = build_model(args, dataset)

    # ── select most-anomalous samples ──
    print(f'Selecting top-{args.top_k} anomalous segments …')
    all_x, all_nll = score_test_set(model, loader['test'], args.device)
    top_idx = torch.argsort(all_nll, descending=True)[:args.top_k]
    samples = all_x[top_idx]
    print(f'  NLL range: [{all_nll[top_idx].min():.4f}, {all_nll[top_idx].max():.4f}]')

    # ── gradient saliency ──
    print('Computing gradient saliency …')
    saliency = compute_saliency(model, samples, args.device)

    # ── save raw values ──
    np.save(os.path.join(out_dir, 'gradient_saliency.npy'), saliency)

    # ── print ranking ──
    top5 = np.argsort(saliency)[::-1][:5]
    print('\nTop-5 joints by gradient saliency:')
    for rank, j in enumerate(top5, 1):
        print(f'  {rank}. {JOINT_NAMES[j]:<12s} {saliency[j]:.5f}')

    # ── figures ──
    print('\nGenerating figures …')
    plot_bar(
        saliency,
        f'Gradient Saliency — {args.dataset}  (top-{args.top_k} anomalous segments)',
        os.path.join(out_dir, 'gradient_saliency_bar.png'),
    )
    plot_skeleton(
        saliency,
        'Gradient Saliency\n(colour = joint importance)',
        os.path.join(out_dir, 'gradient_saliency_skeleton.png'),
    )

    print('\nDone — results in', out_dir)


if __name__ == '__main__':
    main()
