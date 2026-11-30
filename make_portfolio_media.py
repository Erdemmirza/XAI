"""
Builds portfolio media from saved XAI results (no model / GPU needed):
  assets/xai_shap_temporal.gif  – slow walkthrough: slides + per-frame mean |SHAP| per joint
                                  (ShanghaiTech vs UBnormal) + report page
  assets/report_page{1,2}.png   – report preview

Usage: python make_portfolio_media.py   (run xai_shap.py for both datasets first; needs pymupdf)
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import pymupdf as fitz

from generate_comparison import JOINT_NAMES, SKELETON_EDGES, JPOS

OUT = 'assets'
W, H = 800, 450                      # 16:9 canvas, same as the slides
PANELS = [('ShanghaiTech', 'results/shanghaitech/shap_values.npy'),
          ('UBnormal', 'results/ubnormal/shap_values.npy')]
# (slide index in report/slides.pdf, hold in ms)
INTRO = [(0, 2000),  (3, 1500), (4, 1500)]
OUTRO = [(7, 1500), ]
SUBSTEPS, STEP_MS = 3, 90           # 3 interpolated frames per data frame -> SUBSTEPS*STEP_MS ms per data frame


def temporal_importance(path):
    sv = np.load(path)                                   # (n, 2*T*18)
    sv = sv.reshape(sv.shape[0], 2, -1, 18)              # (n, 2, T, V)
    imp = np.abs(sv).mean(axis=(0, 1))                   # (T, V)
    # normalise over the whole clip so brightness changes over time stay visible
    return (imp - imp.min()) / (imp.max() - imp.min() + 1e-9)


def fit(img):
    """Letterbox a PIL image onto the white W x H canvas."""
    img = img.convert('RGB')
    img.thumbnail((W, H), Image.LANCZOS)
    canvas = Image.new('RGB', (W, H), 'white')
    canvas.paste(img, ((W - img.width) // 2, (H - img.height) // 2))
    return canvas


def pdf_page(doc, i, top_crop=False):
    page, clip = doc[i], None
    if top_crop:  # portrait page: keep only a 16:9 band from the top (title + abstract) so it fills the canvas
        r = page.rect
        x0, x1 = r.width * 0.08, r.width * 0.92
        y0 = r.height * 0.05
        clip = fitz.Rect(x0, y0, x1, y0 + (x1 - x0) * H / W)
    pix = page.get_pixmap(dpi=200, clip=clip)
    return fit(Image.frombytes('RGB', (pix.width, pix.height), pix.samples))


def skeleton_frames():
    data = [(name, temporal_importance(p)) for name, p in PANELS]
    n = max(imp.shape[0] for _, imp in data)   # one pass of the longest clip (24); shorter panels just wrap
    cmap = plt.get_cmap('magma_r')
    fig, axes = plt.subplots(1, 2, figsize=(W / 100, H / 100), dpi=100)
    fig.subplots_adjust(left=0, right=1, top=0.84, bottom=0.02, wspace=0)
    frames = []
    for k in range(n * SUBSTEPS):
        i, a = divmod(k, SUBSTEPS)
        a /= SUBSTEPS
        for ax, (name, imp) in zip(axes, data):
            ax.clear()
            T = imp.shape[0]
            t = i % T
            w = (1 - a) * imp[t] + a * imp[(t + 1) % T]     # linear blend -> smooth motion
            ax.set_xlim(.05, .95); ax.set_ylim(.04, 1.06)
            ax.set_aspect('equal'); ax.axis('off')
            ax.set_title(f'{name}   frame {t + 1:2d}/{T}', fontsize=11, fontweight='bold')
            for u, v in SKELETON_EDGES:
                ax.plot([JPOS[u][0], JPOS[v][0]], [JPOS[u][1], JPOS[v][1]], color='#bbb', lw=2, zorder=1)
            for j in range(18):
                ax.scatter(*JPOS[j], s=30 + 480 * w[j], c=[cmap(0.15 + 0.85 * w[j])],
                           edgecolors='#222', linewidths=.5, zorder=2)
            top = int(np.argmax(w))
            ax.annotate(JOINT_NAMES[top], JPOS[top], xytext=(9, -4),
                        textcoords='offset points', fontsize=9, color='#b00')
        fig.suptitle('STG-NF anomaly score: mean |SHAP| per joint over time\n'
                     '(bigger / darker = joint drives the anomaly score more)', fontsize=11)
        fig.canvas.draw()
        frames.append(fit(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))))
    plt.close(fig)
    return frames


def make_gif():
    slides, report = fitz.open('report/slides.pdf'), fitz.open('report/main.pdf')
    frames, durations = [], []
    for i, ms in INTRO:
        frames.append(pdf_page(slides, i)); durations.append(ms)
    skel = skeleton_frames()
    frames += skel; durations += [STEP_MS] * len(skel)
    for i, ms in OUTRO:
        frames.append(pdf_page(slides, i)); durations.append(ms)
    frames.append(pdf_page(report, 0, top_crop=True)); durations.append(2000)

    path = os.path.join(OUT, 'xai_shap_temporal.gif')
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=True)
    print(f'saved {path}: {len(frames)} frames, {sum(durations) / 1000:.1f} s, '
          f'{os.path.getsize(path) / 1e6:.2f} MB')


def make_report_previews():
    doc = fitz.open('report/main.pdf')
    for i in range(min(2, len(doc))):
        path = os.path.join(OUT, f'report_page{i + 1}.png')
        doc[i].get_pixmap(dpi=110).save(path)
        print('saved', path)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    make_gif()
    make_report_previews()
