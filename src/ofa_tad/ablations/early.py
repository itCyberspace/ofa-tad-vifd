"""Paired OFA-TAD ablations under the official AnoLLM VIFD test protocol."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..studies.diagnosis import DIAGNOSIS, VARIANTS, train
from ..metrics import load_results, paired_f1
from ..protocol import PAPER, PAPER_LINK, SEED_OFFSETS, write_json
from ..experts import predict
from ..paths import EARLY_ABLATION_RESULTS as OUTPUT
from ..perturbations import RECIPES
from ..profiles import VIEWS, prepare_split
SOURCE = 'https://arxiv.org/html/2603.14407v2#S4.SS3'
BASE_SPEC = VARIANTS['soft_anchor_mild']
CONFIGS = {
    'full': ({}, BASE_SPEC),
    'no_gate': ({'use_gate': False}, BASE_SPEC),
    'no_attention': ({'use_attention': False}, BASE_SPEC),
    'no_position': ({'use_position': False}, BASE_SPEC),
    **{f'no_{recipe}': ({}, (*BASE_SPEC[:2], f'no_{recipe}')) for recipe in RECIPES},
    'no_anchor': ({'zero_init': True}, (BASE_SPEC[0], 0.0, BASE_SPEC[2])),
    'stronger_perturbation': ({}, (*BASE_SPEC[:2], 'mixed')),
    'no_row_entropy': ({'row_entropy': False}, BASE_SPEC),
    **{f'no_view_{view}': ({'views': tuple(v for v in VIEWS if v != view)}, BASE_SPEC) for view in VIEWS},
}
LABELS = {
    'full': '完整修正版', 'no_gate': '去门控，重训等权专家', 'no_moe': '去专家，四视图纯距离',
    'no_attention': '去注意力，改为平均池化', 'no_position': '去近邻位置编码',
    'no_extrapolation': '去外推', 'no_interpolation': '去跨簇插值', 'no_noise': '去高斯噪声',
    'no_mask_fill': '去遮蔽后填补', 'no_anchor': '去距离基础分与残差限幅',
    'stronger_perturbation': '恢复较强扰动', 'no_row_entropy': '去逐样本门控熵约束',
    'no_view_raw': '去原尺度视图', 'no_view_standard': '去标准化视图',
    'no_view_minmax': '去 MinMax 视图', 'no_view_quantile': '去分位数视图',
    'frozen_equal': '冻结专家，仅推理改等权',
}
PAPER_GROUP = ('no_gate', 'no_moe', 'no_attention', 'no_position', *(f'no_{r}' for r in RECIPES))
ADAPTATION_GROUP = ('no_anchor', 'stronger_perturbation', 'no_row_entropy',
                    *(f'no_view_{v}' for v in VIEWS), 'frozen_equal')


@torch.inference_mode()
def full_with_equal_weights(net, pool):
    net.eval()
    return torch.cat([net(batch, uniform=True)[0] for batch in pool.split(512)]).numpy()


def train_run(split, seed_offset, root):
    seed = 543 + split + seed_offset
    slot = f'split_{split:02d}'
    ids, profiles, _, audit, _ = prepare_split(split, ablate=True)
    fit_rows = len(profiles['fit'])
    for source in ('mixed', 'mild', *(f'no_{rule}' for rule in RECIPES)):
        assert len(profiles[source]) == fit_rows
    for rule in RECIPES:
        counts = audit['recipe_ablations'][f'no_{rule}']
        assert counts[rule] == 0 and sum(counts.values()) == fit_rows
    scores = {'no_moe': profiles['pool'].mean(dim=(1, 2)).numpy()}
    selected, history, states = {}, [], {}
    for name, (options, spec) in CONFIGS.items():
        net, selected[name], history_rows = train(profiles, spec, seed, **options)
        scores[name], _ = predict(net, profiles['pool'])
        history.extend(dict(method=name, **row) for row in history_rows)
        states[name] = net.state_dict()
        if name == 'full':
            scores['frozen_equal'] = full_with_equal_weights(net, profiles['pool'])
            if seed_offset == 0:
                with np.load(DIAGNOSIS / slot / 'scores.npz', allow_pickle=False) as previous:
                    np.testing.assert_array_equal(ids, previous['row_number'])
                    np.testing.assert_allclose(scores[name], previous['soft_anchor_mild'], atol=1e-6, rtol=0)
            print(f'{slot}, seed {seed}: full epoch {selected[name]["epoch"]}', flush=True)
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / 'scores.npz', row_number=ids, **scores)
    torch.save(states, root / 'checkpoints.pt')
    pd.DataFrame(history).to_csv(root / 'training_curve.csv', index=False)
    write_json(root / 'training.json', {'split': split, 'seed': seed, 'checkpoints': selected,
                                       'configs': CONFIGS, **audit})
    print(f'{slot}, seed {seed}: all {len(scores)} conditions complete', flush=True)


def summarize(root):
    entries, orders, labels = load_results(root, tuple(LABELS))
    assert not entries.duplicated(['split', 'seed', 'method']).any()
    measures = ['ap', 'roc_auc', 'f1', 'precision', 'recall', 'accuracy', 'caught']
    metrics = entries.groupby('method')[measures].agg(['mean', 'std'])
    metrics.columns = ['_'.join(pair) for pair in metrics.columns]
    split_means = entries.groupby(['method', 'split'])[measures].mean()
    reference = split_means.loc['full']
    split_deltas = split_means.subtract(reference, level='split')
    for item in ('ap', 'roc_auc', 'f1'):
        metrics[f'{item}_wins'] = (split_deltas[item] > 1e-10).groupby('method').sum()
        metrics[f'{item}_losses'] = (split_deltas[item] < -1e-10).groupby('method').sum()
        metrics[f'{item}_delta'] = split_deltas[item].groupby('method').mean()
    intervals = paired_f1(orders, labels, tuple(LABELS))
    np.testing.assert_allclose(metrics.loc[intervals.method, 'f1_delta'], intervals.f1_delta_pp / 100, atol=1e-12)
    entries.to_csv(root / 'metrics_by_split_seed.csv', index=False)
    split_deltas.to_csv(root / 'paired_deltas_by_split.csv')
    metrics.to_csv(root / 'metrics_summary.csv')
    intervals.to_csv(root / 'f1_paired_bootstrap.csv', index=False)
    write_report(root, metrics, intervals)


def write_report(root, summary, intervals):
    intervals = intervals.set_index('method')
    lines = [
        '# OFA-TAD 车险适配版消融实验', '',
        '每个条件使用 AnoLLM 官方的五个测试划分，每个划分固定三个训练种子，共 15 个配对结果。'
        '每个测试集包含 8,172 条案件和 923 条欺诈，F1 按原论文取前 923 条计算。'
        '参考库、字段输入、近邻数和监控样本固定。训练组只用正常训练样本和其伪异常，每组都用同一套训练端代理任务选轮次。'
        '每次移除一种扰动时，只对原本分到该策略的案件重新生成伪异常，其余伪异常逐条复用，数量固定为每划分 2,465 条。'
        f' [OFA-TAD §4.3 与表 2]({SOURCE})', '',
        'Δ 表示消融组减去完整修正版。单位是百分点。F1 区间按案件做 1,000 次分层配对重采样。'
        '同一案件在不同划分和训练种子间共用同一权重。区间用于描述现有数据上的配对差值，未经多重比较校正。', '',
    ]
    for title, group in [('原论文对应消融', ('full', *PAPER_GROUP)), ('车险适配消融', ADAPTATION_GROUP)]:
        lines.extend([f'## {title}', '',
                      '| 条件 | AP | ROC-AUC | F1@923 | Δ AP | Δ ROC-AUC | Δ F1 | Δ F1 配对区间 |',
                      '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
        for name in group:
            m = summary.loc[name]
            ci = intervals.loc[name]
            delta_range = '—' if name == 'full' else f'{ci.lower95_pp:+.2f} 至 {ci.upper95_pp:+.2f}'
            lines.append(f'| {LABELS[name]} | {m.ap_mean:.4f} | {m.roc_auc_mean:.4f} | {m.f1_mean:.2%} | '
                         f'{100*m.ap_delta:+.2f} | {100*m.roc_auc_delta:+.2f} | {100*m.f1_delta:+.2f} | {delta_range} |')
        lines.append('')
    full = summary.loc['full']
    lines.extend(['## 结果解读', '',
                  f'完整修正版的 15 次均值为 AP {full.ap_mean:.4f}、ROC-AUC {full.roc_auc_mean:.4f}、'
                  f'F1 {full.f1_mean:.2%}。AnoLLM 发表值为 AP {PAPER["ap"]:.3f}、ROC-AUC {PAPER["roc_auc"]:.3f}、'
                  f'F1 {PAPER["f1"]:.2%}。 [AnoLLM 论文]({PAPER_LINK})', ''])
    for key, title in [('ap', 'AP'), ('roc_auc', 'ROC-AUC'), ('f1', 'F1')]:
        loss = summary.loc[list(PAPER_GROUP + ADAPTATION_GROUP), f'{key}_delta'].idxmin()
        row = summary.loc[loss]
        lines.extend([f'{title} 下降最多的条件是「{LABELS[loss]}」，平均变化 {100*row[f"{key}_delta"]:+.2f} 个百分点，'
                      f'在 {int(row[f"{key}_losses"])} 个划分中下降。', ''])
    nonzero = intervals[(intervals.lower95_pp > 0) | (intervals.upper95_pp < 0)]
    if nonzero.empty:
        lines.extend(['各消融组 F1 差值的配对区间均跨零。以上下降在排序指标上的方向更一致。', ''])
    lines.extend([
                  '去专家组用四视图的非参数平均距离。去门控组在等权设置下重新训练，冻结专家组只在推理时把完整模型的权重改成等权。'
                  '删除一个视图时，从专家、门控和距离基础分同时移除这个视图。', '',
                  '三颗训练种子用于检验优化波动。各划分共用一个公开数据集及全部欺诈样本，结果用于这张车险表上的模块归因。'
                  '逐种子结果和划分级配对差值见 [指标明细](metrics_by_split_seed.csv) 和 [划分级对照](paired_deltas_by_split.csv)。'])
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', type=int, choices=range(5))
    parser.add_argument('--seed-offset', type=int, choices=SEED_OFFSETS, default=0)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.split is None:
        summarize(args.output)
    else:
        path = args.output / f'split_{args.split:02d}' / f'seed_{543 + args.split + args.seed_offset}'
        train_run(args.split, args.seed_offset, path)
