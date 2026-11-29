"""
Builds portfolio media from saved XAI results (no model / GPU needed):
  assets/xai_shap_temporal.gif  – per-frame mean |SHAP| per joint, ShanghaiTech vs UBnormal
  assets/report_page{1,2}.png   – report preview (needs pymupdf)

Usage: python make_portfolio_media.py   (run xai_shap.py for both datasets first)
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from generate_comparison import JOINT_NAMES, SKELETON_EDGES, JPOS

OUT = 'assets'
PANELS = [('ShanghaiTech', 'results/shanghaitech/shap_values.npy'),
          ('UBnormal', 'results/ubnormal/shap_values.npy')]


def temporal_importance(path):
    sv = np.load(path)                                   # (n, 2*T*18)
    sv = sv.reshape(sv.shape[0], 2, -1, 18)              # (n, 2, T, V)
    imp = np.abs(sv).mean(axis=(0, 1))                   # (T, V)
    # normalise over the whole clip so brightness changes over time stay visible
    return (imp - imp.min()) / (imp.max() - imp.min() + 1e-9)


def make_gif():
    data = [(name, temporal_importance(p)) for name, p in PANELS]
    n_frames = int(np.lcm.reduce([imp.shape[0] for _, imp in data]))  # 24 & 16 -> 48
    cmap = plt.get_cmap('magma_r')

    fig, axes = plt.subplots(1, 2, figsize=(7, 4.6), dpi=90)
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=0, right=1, top=0.86, bottom=0.01, wspace=0)

    def draw(i):
        for ax, (name, imp) in zip(axes, data):
            ax.clear()
            t = i % imp.shape[0]
            w = imp[t]
            ax.set_xlim(.05, .95); ax.set_ylim(.04, 1.06)
            ax.set_aspect('equal'); ax.axis('off')
            ax.set_title(f'{name}   frame {t + 1:2d}/{imp.shape[0]}', fontsize=10, fontweight='bold')
            for u, v in SKELETON_EDGES:
                ax.plot([JPOS[u][0], JPOS[v][0]], [JPOS[u][1], JPOS[v][1]],
                        color='#bbb', lw=2, zorder=1)
            for j in range(18):
                ax.scatter(*JPOS[j], s=30 + 420 * w[j], c=[cmap(0.15 + 0.85 * w[j])],
                           edgecolors='#222', linewidths=.5, zorder=2)
            top = int(np.argmax(w))
            ax.annotate(JOINT_NAMES[top], JPOS[top], xytext=(8, -4),
                        textcoords='offset points', fontsize=8, color='#b00')
        fig.suptitle('STG-NF anomaly score: mean |SHAP| per joint over time', fontsize=11)

    anim = FuncAnimation(fig, draw, frames=n_frames)
    path = os.path.join(OUT, 'xai_shap_temporal.gif')
    anim.save(path, writer=PillowWriter(fps=8))
    plt.close(fig)
    print('saved', path)


def make_report_previews():
    try:
        import pymupdf as fitz
    except ImportError:
        print('pymupdf not installed, skipping report preview')
        return
    doc = fitz.open('report/main.pdf')
    for i in range(min(2, len(doc))):
        path = os.path.join(OUT, f'report_page{i + 1}.png')
        doc[i].get_pixmap(dpi=110).save(path)
        print('saved', path)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    make_gif()
    make_report_previews()
