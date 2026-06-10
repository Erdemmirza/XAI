"""
SHAP KernelExplainer XAI for STG-NF Anomaly Detection
------------------------------------------------------
Wraps the STG-NF model in a numpy-compatible prediction function, uses
SHAP KernelExplainer (model-agnostic) to attribute each anomalous
segment's NLL score across the 864 input features
(2 coords × 24 frames × 18 joints), then aggregates by joint.

Background = n_normal normal-scoring segments (the SHAP baseline).
Explained  = n_anomalous highest-NLL segments.

Outputs → results/shanghaitech/
  shap_values.npy             – raw array (n_anomalous, 864)
  shap_joint_importance.npy   – mean |SHAP| per joint (18,)
  shap_bar.png
  shap_skeleton.png
  comparison.png              – side-by-side vs gradient saliency (if run first)

Usage:
  python xai_shap.py \\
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

try:
    import shap
except ImportError:
    sys.exit(
        'shap is not installed.\n'
        'Run:  venv\\Scripts\\pip.exe install shap\n'
        'then re-run this script.'
    )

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

JPOS = {
    0:  (.50, .95),  1:  (.50, .82),
    2:  (.68, .72),  3:  (.78, .58),  4:  (.84, .44),
    5:  (.32, .72),  6:  (.22, .58),  7:  (.16, .44),
    8:  (.64, .52),  9:  (.64, .32),  10: (.64, .10),
    11: (.36, .52),  12: (.36, .32),  13: (.36, .10),
    14: (.57, 1.00), 15: (.43, 1.00),
    16: (.62, .98),  17: (.38, .98),
}

N_JOINTS = 18   # V — joints after COCO-18 conversion (fixed)
# N_TIME is derived from the dataset at runtime (24 for ShanghaiTech, 16 for UBnormal)


# ── model helpers ──────────────────────────────────────────────────────────────
def build_model(args, dataset):
    model_args = init_model_params(args, dataset)
    model = STG_NF(**model_args)

    ck = torch.load(args.checkpoint, weights_only=False)
    model.load_state_dict(ck['state_dict'], strict=False)
    model.set_actnorm_init()
    print(f"Checkpoint loaded from '{args.checkpoint}' (epoch {ck['epoch']})")

    model.eval()
    return model.to(args.device)


def score_test_set(model, loader, device):
    all_x, all_nll = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc='Scoring test set'):
            data  = [d.to(device, non_blocking=True) for d in batch]
            x     = data[0][:, :2].float()
            score = data[-2].amin(dim=-1)
            _, nll = model(x,
                           label=torch.ones(x.shape[0], device=device),
                           score=score)
            all_x.append(x.cpu())
            all_nll.append(nll.cpu())
    return torch.cat(all_x), torch.cat(all_nll)


# ── SHAP model wrapper ─────────────────────────────────────────────────────────
def make_predict_fn(model, device, n_time, n_joints=N_JOINTS):
    """
    Returns a numpy-in / numpy-out callable for SHAP KernelExplainer.

    Input  : X_flat  – (n, 2*n_time*n_joints)  float64 numpy array
    Output : nll     – (n,)                     float64 numpy array
    """
    model.eval()

    def predict(X_flat):
        X = torch.tensor(X_flat, dtype=torch.float32)
        X = X.reshape(-1, 2, n_time, n_joints).to(device)
        with torch.no_grad():
            _, nll = model(
                X,
                label=torch.ones(X.shape[0], device=device),
                score=torch.ones(X.shape[0], device=device),
            )
        return nll.cpu().numpy().astype(np.float64)

    return predict


# ── SHAP computation ───────────────────────────────────────────────────────────
def run_kernel_shap(predict_fn, background_flat, test_flat, nsamples):
    """
    background_flat : (n_bg,   864) — normal reference samples
    test_flat       : (n_test, 864) — anomalous samples to explain
    nsamples        : coalitions sampled per explained instance

    Returns shap_values of shape (n_test, 864).

    Note: SHAP KernelExplainer decomposes the model output as
        output(x) ≈ E[output(background)] + Σ shap_values_i
    Positive shap_i → feature i pushes NLL upward (more anomalous).
    """
    print(f'  KernelExplainer: {background_flat.shape[0]} background samples, '
          f'{nsamples} coalitions per instance …')
    explainer  = shap.KernelExplainer(predict_fn, background_flat, link='identity')
    shap_vals  = explainer.shap_values(test_flat, nsamples=nsamples, silent=False)
    return np.asarray(shap_vals)   # (n_test, 864)


def aggregate_per_joint(shap_values, n_time, n_joints=N_JOINTS):
    """
    shap_values : (n_test, 2*T*V)
    Returns mean |SHAP| per joint : (V=18,)
    """
    sv = shap_values.reshape(-1, 2, n_time, n_joints)   # (n, 2, T, V)
    return np.abs(sv).mean(axis=(0, 1, 2))              # (V,)


# ── visualisation ──────────────────────────────────────────────────────────────
def _normalise(arr):
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-9)


def plot_bar(importance, title, path, cmap_name='Blues', ylabel='Mean |SHAP|'):
    norm   = _normalise(importance)
    cmap   = getattr(cm, cmap_name)
    colors = cmap(0.30 + 0.70 * norm)

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(JOINT_NAMES, importance, color=colors, edgecolor='white', linewidth=0.4)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  saved -> {path}')


def plot_skeleton(importance, title, path, cmap_name='Blues'):
    norm = _normalise(importance)
    cmap = getattr(cm, cmap_name)

    fig, ax = plt.subplots(figsize=(5, 7))
    ax.set_xlim(-.1, 1.1)
    ax.set_ylim(-.05, 1.12)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=11, fontweight='bold')

    for u, v in SKELETON_EDGES:
        xs = [JPOS[u][0], JPOS[v][0]]
        ys = [JPOS[u][1], JPOS[v][1]]
        ax.plot(xs, ys, color=cmap((norm[u] + norm[v]) / 2),
                linewidth=2.5, solid_capstyle='round', zorder=1)

    for j in range(18):
        x, y = JPOS[j]
        ax.scatter(x, y, s=60 + 260 * norm[j], c=[cmap(norm[j])],
                   edgecolors='#333', linewidths=.6, zorder=2)
        ax.annotate(JOINT_NAMES[j], (x, y),
                    xytext=(5, 3), textcoords='offset points',
                    fontsize=6.5, color='#222')

    sm = cm.ScalarMappable(cmap=cmap,
                           norm=plt.Normalize(vmin=importance.min(),
                                              vmax=importance.max()))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='|SHAP|', fraction=.025, pad=.02, shrink=.70)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  saved -> {path}')


def plot_comparison(grad_sal, shap_imp, path, dataset=''):
    """Side-by-side bar chart — gradient saliency vs SHAP."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 4))

    for ax, vals, cname, ylabel, title in [
        (ax1, grad_sal, 'Reds',  'Mean |∂NLL/∂x|', 'Gradient Saliency'),
        (ax2, shap_imp, 'Blues', 'Mean |SHAP|',     'SHAP (KernelExplainer)'),
    ]:
        norm   = _normalise(vals)
        colors = getattr(cm, cname)(0.30 + 0.70 * norm)
        ax.bar(JOINT_NAMES, vals, color=colors, edgecolor='white', linewidth=0.4)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.tick_params(axis='x', rotation=45, labelsize=8)
        ax.spines[['top', 'right']].set_visible(False)

    plt.suptitle(f'XAI Method Comparison — {dataset} Anomalous Segments',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  saved -> {path}')


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    parser = init_parser()
    parser.add_argument('--n_anomalous', type=int, default=10,
                        help='Number of anomalous segments to explain (default 10)')
    parser.add_argument('--n_normal',    type=int, default=100,
                        help='Background normal samples for SHAP (default 100)')
    parser.add_argument('--n_shap',      type=int, default=200,
                        help='Coalitions sampled per instance in KernelExplainer (default 200)')
    args = parser.parse_args()
    args, _ = init_sub_args(args)

    out_dir = os.path.join('results', args.dataset.lower().replace('-', '_'))
    os.makedirs(out_dir, exist_ok=True)

    # ── data & model ──
    print('Loading test dataset …')
    dataset, loader = get_dataset_and_loader(
        args, trans_list=trans_list, only_test=True)

    print('Building model …')
    model = build_model(args, dataset)

    # ── score all test samples ──
    print('Scoring test set …')
    all_x, all_nll = score_test_set(model, loader['test'], args.device)
    order = torch.argsort(all_nll, descending=True)

    anomalous = all_x[order[:args.n_anomalous]]            # highest NLL
    normal    = all_x[order[-args.n_normal:]]              # lowest NLL

    print(f'  anomalous NLL range : [{all_nll[order[:args.n_anomalous]].min():.4f}, '
          f'{all_nll[order[:args.n_anomalous]].max():.4f}]')
    print(f'  normal    NLL range : [{all_nll[order[-args.n_normal:]].min():.4f}, '
          f'{all_nll[order[-args.n_normal:]].max():.4f}]')

    # ── derive T and V from the first test sample ──
    sample0 = dataset['test'][0][0]   # (C, T, V)
    n_time  = sample0.shape[1]        # T (24 for ShanghaiTech, 16 for UBnormal)
    n_joints = sample0.shape[2]       # V (18)
    print(f'  Input shape: C=2, T={n_time}, V={n_joints}')

    # ── SHAP ──
    predict_fn  = make_predict_fn(model, args.device, n_time, n_joints)
    bg_flat     = normal.numpy().reshape(args.n_normal,    -1).astype(np.float64)
    test_flat   = anomalous.numpy().reshape(args.n_anomalous, -1).astype(np.float64)

    print(f'\nRunning SHAP KernelExplainer '
          f'(n_anomalous={args.n_anomalous}, n_normal={args.n_normal}, '
          f'n_shap={args.n_shap}) …')
    sv = run_kernel_shap(predict_fn, bg_flat, test_flat, nsamples=args.n_shap)

    # ── aggregate per joint ──
    shap_imp = aggregate_per_joint(sv, n_time, n_joints)    # (18,)

    # ── save raw arrays ──
    np.save(os.path.join(out_dir, 'shap_values.npy'), sv)
    np.save(os.path.join(out_dir, 'shap_joint_importance.npy'), shap_imp)

    # ── print ranking ──
    top5 = np.argsort(shap_imp)[::-1][:5]
    print('\nTop-5 joints by SHAP importance:')
    for rank, j in enumerate(top5, 1):
        print(f'  {rank}. {JOINT_NAMES[j]:<12s} {shap_imp[j]:.5f}')

    # ── figures ──
    print('\nGenerating figures …')
    plot_bar(
        shap_imp,
        f'SHAP Joint Importance — {args.dataset}  '
        f'(n_anomalous={args.n_anomalous}, n_bg={args.n_normal})',
        os.path.join(out_dir, 'shap_bar.png'),
    )
    plot_skeleton(
        shap_imp,
        'SHAP Joint Importance\n(colour = mean |SHAP|)',
        os.path.join(out_dir, 'shap_skeleton.png'),
    )

    # comparison plot if gradient saliency was computed first
    gs_path = os.path.join(out_dir, 'gradient_saliency.npy')
    if os.path.exists(gs_path):
        grad_sal = np.load(gs_path)
        plot_comparison(grad_sal, shap_imp,
                        os.path.join(out_dir, 'comparison.png'),
                        dataset=args.dataset)

    print('\nDone — results in', out_dir)


if __name__ == '__main__':
    main()
