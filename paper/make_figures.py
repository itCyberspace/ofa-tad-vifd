"""Render the manuscript's vector figures from the recorded experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / 'results'
BLUE, ORANGE, TEAL, DARK, GRAY = '#1f5385', '#ae532c', '#197b77', '#172d41', '#697786'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9,
    'axes.labelcolor': DARK, 'xtick.color': DARK, 'ytick.color': DARK,
    'text.color': DARK, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#9ca8b2', 'axes.axisbelow': True, 'grid.color': '#e2e7eb',
    'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans',
})


def save(fig, name):
    fig.savefig(HERE / 'figures' / f'{name}.pdf')
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(5.5, 2.3))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 100), ylim=(0, 44))
    ax.axis('off')

    def box(x, y, w, h, title, detail, tint, ink):
        patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.35,rounding_size=1',
                               facecolor=tint, edgecolor=ink, linewidth=0.7, zorder=2)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.66, title, weight='bold', ha='center', va='center', fontsize=8)
        ax.text(x + w / 2, y + h * 0.27, detail, ha='center', va='center', fontsize=7)

    def arrow(start, end, color=GRAY, dashed=False):
        ax.annotate('', xy=end, xytext=start, arrowprops={
            'arrowstyle': '-|>', 'color': color, 'lw': 0.95, 'shrinkA': 0, 'shrinkB': 0,
            'linestyle': '--' if dashed else '-',
        }, zorder=1)

    neutral, a, b = '#f2f5f7', '#edf4fa', '#eaf5f3'
    box(1, 21, 17, 11, 'Claim row', '16 intake fields', neutral, GRAY)
    box(22, 21, 24, 11, 'Four metric views', '160 normal neighbors', neutral, GRAY)
    box(52, 31, 29, 11, '80/160 distance anchor', 'Percentiles + weighted mean', a, BLUE)
    box(52, 15, 29, 11, '20-rank distance profiles', 'Center • attend • gate', b, TEAL)
    box(86, 21, 13, 11, 'Risk score', r'$4(b-0.5)+r$', neutral, DARK)
    box(20, 1.5, 31, 10.5, 'Training only', 'Normal queries + perturbations', neutral, GRAY)
    arrow((18.5, 26.5), (21.5, 26.5))
    arrow((46.5, 28), (51.5, 36.5), BLUE)
    arrow((46.5, 24), (51.5, 20.5), TEAL)
    arrow((81.5, 36.5), (85.5, 29.5), BLUE)
    arrow((81.5, 20.5), (85.5, 23.5), TEAL)
    arrow((51.5, 7), (66.5, 14.5), GRAY, dashed=True)
    ax.text(68, 11.2, r'$|r|\leq 0.12$', color=TEAL, fontsize=7, ha='left', va='center')
    save(fig, 'architecture')


def queues():
    df = pd.read_csv(RESULTS / 'paper_evaluation/queues_summary.csv')
    rows = df.pivot(index='quota', columns='method')
    quota = rows.index
    precision, hits = rows['precision'], rows['caught']
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.5, 2.23))
    fig.subplots_adjust(left=0.10, right=0.973, bottom=0.28, top=0.83, wspace=0.41)

    for method, label, color, style in (
        ('ofa_multiscale', 'Full model', BLUE, '-'),
        ('distance_only', 'Distance anchor', ORANGE, '--'),
        ('knn_minmax', 'kNN (min–max)', GRAY, '-.'),
    ):
        left.plot(quota, 100 * precision[method], label=label, color=color, ls=style, lw=1.55)
    left.axhline(100 * 923 / 8172, color='#8c969d', ls=':', lw=1)
    left.text(1495, 100 * 923 / 8172 + 0.45, 'Random review', color=GRAY, ha='right', fontsize=7)
    diff = hits['ofa_multiscale'] - hits['distance_only']
    right.axhline(0, color='#8c969d', ls=':', lw=1)
    right.plot(quota, diff, color=TEAL, lw=1.6)
    right.scatter(923, diff.loc[923], color=TEAL, s=14, zorder=3)
    left.set(title='(a) Precision at a review budget', ylabel='Precision (%)')
    right.set(title='(b) Effect of the expert', ylabel='Extra frauds vs. anchor')
    for ax in (left, right):
        ax.axvline(923, color='#a9b5bf', lw=0.8)
        ax.set(xlabel='Claims reviewed', xlim=(100, 1500), xticks=(100, 500, 923, 1500))
        ax.grid(axis='y', lw=0.65)
    fig.legend(*left.get_legend_handles_labels(), frameon=False, ncol=3, fontsize=7.4,
               loc='lower center', bbox_to_anchor=(0.53, -0.01))
    save(fig, 'review_budgets')


def ablations():
    df = pd.read_csv(RESULTS / 'ablations/f1_paired_bootstrap.csv').set_index('method')
    choices = {
        'distance_only': 'Distance anchor only', 'equal_gate_retrained': 'Fixed uniform gate',
        'mean_pool': 'Mean pooling', 'no_position': 'No positions', 'no_centering': 'No centering',
        'nearby_expert': 'First 20 ranks only', 'anchor_80': '80-neighbor anchor only',
        'uniform_anchor': 'Uniform anchor weights', 'no_anchor': 'Experts only', 'no_cap': 'Unbounded correction',
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.5, 2.7), sharey=True,
                                     gridspec_kw={'width_ratios': [1.25, 1]})
    fig.subplots_adjust(left=0.37, right=0.975, bottom=0.22, top=0.84, wspace=0.26)
    vals = df.loc[list(choices)]
    y = np.arange(len(vals))
    for ax in (left, right):
        for i, row in enumerate(vals.itertuples()):
            color = BLUE if i < 6 else ORANGE
            ax.hlines(i, row.lower95_pp, row.upper95_pp, color=color, lw=1.3)
            ax.plot(row.f1_delta_pp, i, 'o', color=color, ms=3.6)
        ax.axvline(0, color='#8c969d', ls=':', lw=1)
        ax.grid(axis='x', lw=0.65)
        ax.tick_params(axis='y', length=0)
    left.set(xlim=(-6, 0.8), xticks=(-6, -4, -2, 0), title='Full range')
    right.set(xlim=(-0.23, 0.20), xticks=(-0.2, 0, 0.2), title='Near zero')
    left.set_yticks(y, choices.values())
    left.set_ylim(len(vals) - 0.5, -0.5)
    fig.supxlabel(r'$\Delta$F1@923 (percentage points)', x=0.66, y=0.045, fontsize=8)
    save(fig, 'ablation_intervals')


def transfer():
    folder = RESULTS / 'ablations/field_compatibility'
    probe = pd.read_csv(folder / 'synthetic_probe_by_split_seed.csv').groupby(['method', 'split']).mean(numeric_only=True)
    real = pd.read_csv(folder / 'metrics_by_split_seed.csv').groupby(['method', 'split']).mean(numeric_only=True)
    choices = {
        'field_compatibility': 'Context + local swaps', 'independent_fields': 'Independent fields',
        'global_field_swaps': 'Context + global swaps', 'permuted_swap_labels': 'Shuffled swap labels',
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.5, 1.95), sharey=True)
    fig.subplots_adjust(left=0.35, right=0.975, bottom=0.24, top=0.8, wspace=0.23)
    for i, method in enumerate(choices):
        color = BLUE if i == 0 else GRAY
        values = (100 * probe.loc[method, 'pair_concordance'],
                  100 * (real.loc[method, 'f1'] - real.loc['ofa_multiscale', 'f1']))
        for ax, points in zip((left, right), values, strict=True):
            ax.scatter(points, np.full(len(points), i), color=color, s=11, alpha=0.7, lw=0)
            ax.plot(points.mean(), i, 'D', color=color, ms=4.7, mec='white', mew=0.5)
    left.axvline(50, color='#8c969d', ls=':', lw=1)
    right.axvline(0, color='#8c969d', ls=':', lw=1)
    left.set(title='(a) Synthetic swaps', xlabel='Pair concordance (%)')
    right.set(title='(b) Real fraud', xlabel=r'$\Delta$F1@923 (pp)')
    left.set_yticks(np.arange(len(choices)), choices.values())
    left.set_ylim(len(choices) - 0.45, -0.55)
    for ax in (left, right):
        ax.grid(axis='x', lw=0.65)
        ax.tick_params(axis='y', length=0)
    save(fig, 'synthetic_transfer')


if __name__ == '__main__':
    architecture()
    queues()
    ablations()
    transfer()
