"""
Generate cross-dataset XAI comparison.

Reads the pre-computed .npy files from results/shanghaitech/ and
results/ubnormal/ and produces:

  results/joint_importance_comparison.csv   — top-5 table for both datasets
                                              and both methods
  results/xai_grid_2x2.png                 — 2×2 skeleton grid:
                                              rows = Gradient Saliency / SHAP
                                              cols = ShanghaiTech / UBnormal

Usage (run after both xai_*.py scripts on both datasets):
  python generate_comparison.py
"""

import os
import sys
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# ── joint / skeleton metadata ─────────────────────────────────────────────────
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

RESULTS_ROOT = 'results'

DATASETS = {
    'ShanghaiTech': 'shanghaitech',
    'UBnormal':     'ubnormal',
}

METHODS = {
    'Gradient Saliency': 'gradient_saliency.npy',
    'SHAP':              'shap_joint_importance.npy',
}

CMAPS = {
    'Gradient Saliency': 'Reds',
    'SHAP':              'Blues',
}


# ── helpers ───────────────────────────────────────────────────────────────────
def _normalise(arr):
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-9)


def load_all():
    """Return dict: data[method][dataset] = (18,) array, or None if missing."""
    data = {}
    for method, fname in METHODS.items():
        data[method] = {}
        for ds_name, ds_dir in DATASETS.items():
            path = os.path.join(RESULTS_ROOT, ds_dir, fname)
            if os.path.exists(path):
                data[method][ds_name] = np.load(path)
                print(f'  loaded {path}')
            else:
                data[method][ds_name] = None
                print(f'  MISSING: {path}')
    return data


# ── CSV comparison table ──────────────────────────────────────────────────────
def write_csv(data, out_path):
    """
    Writes a flat CSV with columns:
      Rank | Method | ShanghaiTech_joint | ShanghaiTech_score |
           | UBnormal_joint | UBnormal_score
    """
    rows = []
    for rank in range(1, 6):
        for method in METHODS:
            row = {'Rank': rank, 'Method': method}
            for ds in DATASETS:
                arr = data[method][ds]
                if arr is not None:
                    idx = np.argsort(arr)[::-1]
                    j = idx[rank - 1]
                    row[f'{ds}_joint'] = JOINT_NAMES[j]
                    row[f'{ds}_score'] = f'{arr[j]:.5f}'
                else:
                    row[f'{ds}_joint'] = 'N/A'
                    row[f'{ds}_score'] = 'N/A'
            rows.append(row)

    fieldnames = ['Rank', 'Method',
                  'ShanghaiTech_joint', 'ShanghaiTech_score',
                  'UBnormal_joint',     'UBnormal_score']
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f'\nCSV saved -> {out_path}')

    # Also print as a readable table
    print('\n' + '='*72)
    print(f'{"Rank":4}  {"Method":20}  {"ShanghaiTech":25}  {"UBnormal":25}')
    print('-'*72)
    for row in rows:
        st  = f"{row['ShanghaiTech_joint']:12} ({row['ShanghaiTech_score']})"
        ubn = f"{row['UBnormal_joint']:12} ({row['UBnormal_score']})"
        print(f"  {row['Rank']}   {row['Method']:20}  {st:25}  {ubn:25}")
    print('='*72)


# ── skeleton panel ────────────────────────────────────────────────────────────
def draw_skeleton_panel(ax, importance, title, cmap_name):
    norm = _normalise(importance)
    cmap = getattr(cm, cmap_name)

    ax.set_xlim(-.12, 1.12)
    ax.set_ylim(-.05, 1.12)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=10, fontweight='bold', pad=6)

    for u, v in SKELETON_EDGES:
        xs = [JPOS[u][0], JPOS[v][0]]
        ys = [JPOS[u][1], JPOS[v][1]]
        ax.plot(xs, ys, color=cmap((norm[u] + norm[v]) / 2),
                linewidth=2.0, solid_capstyle='round', zorder=1)

    for j in range(18):
        x, y = JPOS[j]
        size = 40 + 200 * norm[j]
        ax.scatter(x, y, s=size, c=[cmap(norm[j])],
                   edgecolors='#333', linewidths=.5, zorder=2)
        # Only label the most important joints to avoid clutter
        ax.annotate(JOINT_NAMES[j], (x, y),
                    xytext=(4, 2), textcoords='offset points',
                    fontsize=5.5, color='#333')


# ── 2×2 grid ──────────────────────────────────────────────────────────────────
def write_grid(data, out_path):
    methods  = list(METHODS.keys())   # rows
    datasets = list(DATASETS.keys())  # cols

    fig, axes = plt.subplots(2, 2, figsize=(10, 12))
    fig.suptitle('XAI Joint Importance  —  2 Methods × 2 Datasets',
                 fontsize=13, fontweight='bold', y=0.98)

    for r, method in enumerate(methods):
        cmap_name = CMAPS[method]
        for c, ds in enumerate(datasets):
            ax  = axes[r][c]
            arr = data[method][ds]
            if arr is None:
                ax.text(0.5, 0.5, f'No data\n{method}\n{ds}',
                        ha='center', va='center', fontsize=10, color='red')
                ax.axis('off')
                continue

            title = f'{method}\n{ds}'
            draw_skeleton_panel(ax, arr, title, cmap_name)

            # Per-panel colorbar
            sm = cm.ScalarMappable(cmap=getattr(cm, cmap_name),
                                   norm=plt.Normalize(vmin=arr.min(),
                                                      vmax=arr.max()))
            sm.set_array([])
            plt.colorbar(sm, ax=ax, fraction=.025, pad=.02, shrink=.65,
                         label='Importance')

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'2x2 grid saved -> {out_path}')


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    print('Loading XAI results …')
    data = load_all()

    os.makedirs(RESULTS_ROOT, exist_ok=True)

    write_csv(data, os.path.join(RESULTS_ROOT, 'joint_importance_comparison.csv'))
    write_grid(data, os.path.join(RESULTS_ROOT, 'xai_grid_2x2.png'))

    print('\nAll outputs saved to', RESULTS_ROOT)


if __name__ == '__main__':
    main()
