#!/usr/bin/env python
import argparse
import csv
import glob
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def find_path(root, name):
    direct = os.path.join(root, name)
    if os.path.isfile(direct) or os.path.isdir(direct):
        return direct
    for match in glob.glob(os.path.join(root, '**', name), recursive=True):
        if os.path.isfile(match) or os.path.isdir(match):
            return match
    return None


def plot_csv(path, save_dir):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    numeric = []
    for key in rows[0]:
        try:
            [float(r[key]) for r in rows]
            numeric.append(key)
        except Exception:
            pass
    if not numeric:
        return None
    x = numeric[0]
    fig, ax = plt.subplots()
    for y in numeric:
        ax.plot([float(r[x]) for r in rows], [float(r[y]) for r in rows], label=y)
    ax.legend()
    out = os.path.join(save_dir, 'csv_results_plot.png')
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_images(folder, save_dir, max_images=16):
    images = []
    for ext in ('*.png', '*.jpg', '*.jpeg', '*.bmp'):
        images += glob.glob(os.path.join(folder, '**', ext), recursive=True)
    images = sorted(set(images))[:max(0, max_images)]
    if not images:
        return None
    n = len(images)
    cols = max(1, int(math.ceil(math.sqrt(n))))
    rows = int(math.ceil(n / cols))
    fig, ax = plt.subplots(rows, cols, squeeze=False)
    ax = [a for r in ax for a in r]
    for i, p in enumerate(images):
        ax[i].imshow(plt.imread(p))
        ax[i].axis('off')
    out = os.path.join(save_dir, '{}_demo.png'.format(os.path.basename(folder)))
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    p = argparse.ArgumentParser(description='Visualize cfcm training results.')
    p.add_argument('--results_dir', default='/data/model')
    p.add_argument('--save_dir', default=None)
    p.add_argument('--max_images', type=int, default=16)
    a = p.parse_args()
    save = a.save_dir or a.results_dir
    os.makedirs(save, exist_ok=True)
    saved = []
    csv_path = find_path(a.results_dir, 'csv_results.csv')
    if csv_path and os.path.isfile(csv_path):
        saved.append(plot_csv(csv_path, save))
    for d in ('train', 'valid'):
        folder = find_path(a.results_dir, d)
        if folder and os.path.isdir(folder):
            saved.append(plot_images(folder, save, a.max_images))
    saved = [path for path in saved if path]
    if saved:
        print('Saved visualization files:')
        for path in saved:
            print(path)
    else:
        print('No csv_results.csv or train/valid image folders found in {}'.format(a.results_dir))


if __name__ == '__main__':
    main()
