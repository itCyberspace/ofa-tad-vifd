"""Evaluate the OFA-TAD adaptation on the five official AnoLLM VIFD test sets."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ..protocol import (CSV_SHA256, MEASURES, METRIC_CODE, PAPER, PAPER_LINK, SOURCE,
                          SPLIT_CODE, at_quota, load_split, official_splits, write_json)
from ..paths import INITIAL_RESULTS as OUTPUT, display_path
from ..profiles import VIEWS

OFA_LINK = 'https://arxiv.org/html/2603.14407v2#S3'
LABELS = {'all_normal': '全部判为正常', 'ofa_full': 'OFA-TAD 车险迁移版', 'ofa_equal': '去门控 · 等权专家',
          'ofa_noise_only': '单一扰动 · 高斯噪声', 'ofa_mean_pool': '去注意力 · 平均池化',
          'ofa_minmax_only': '单视图 · MinMax 专家', 'distance_equal': '四视图等权距离',
          **{f'distance_{view}': f'纯距离 · {view}' for view in VIEWS}}


def load(root):
    entries, gate_entries, audit = [], [], []
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if digest != CSV_SHA256:
        raise ValueError('VIFD CSV does not match the archived Kaggle carclaims.csv')
    _, labels, _ = load_split(0)
    for split, (train, test) in enumerate(official_splits(labels)):
        _, saved_labels, rows = load_split(split)
        np.testing.assert_array_equal(saved_labels, labels)
        np.testing.assert_array_equal(rows['train'], train)
        np.testing.assert_array_equal(rows['pool'], np.sort(test))
        slot = f'split_{split:02d}'
        with np.load(root / slot / 'scores.npz', allow_pickle=False) as stored:
            ids = stored['row_number']
            np.testing.assert_array_equal(ids, rows['pool'] + 1)
            ofa = {key: stored[key] for key in stored.files if key != 'row_number'}
        ordered = np.searchsorted(ids, test + 1)
        np.testing.assert_array_equal(ids[ordered], test + 1)
        y = labels[test]
        n, k = len(y), int(y.sum())
        assert (len(train), n, k) == (7248, 8172, 923)
        # The official evaluator randomly permutes rows before taking Top-K.
        # A shared, explicitly seeded permutation makes the local tie rule reproducible.
        perm = np.random.RandomState(42 + split).permutation(n)
        y = y[perm]
        boundary = []
        for method, score in ofa.items():
            scores = score[ordered][perm]
            indices = np.argpartition(scores, -k)
            cutoff = scores[indices[-k]]
            ties_at_edge = scores[indices[:-k]].max() == cutoff
            if ties_at_edge:
                boundary.append(method)
            ranks = np.full(n, k + 1)
            ranks[indices[-k:]] = 1
            entries.append({'split': split, 'protocol': 'paper_pool', 'method': method,
                            'rows': n, 'positives': k, 'flagged': k, 'cutoff_tie': ties_at_edge,
                            'ap': average_precision_score(y, scores), 'roc_auc': roc_auc_score(y, scores),
                            **at_quota(y, ranks, k)})
        entries.append({'split': split, 'protocol': 'paper_pool', 'method': 'all_normal',
                        'rows': n, 'positives': k, 'flagged': 0, 'cutoff_tie': False,
                        'ap': np.nan, 'roc_auc': np.nan, **at_quota(y, np.ones(n), 0)})
        audit.append({'split': split, 'train_rows': len(train), 'test_rows': n, 'test_fraud': k,
                      'official_test_order_sha256': hashlib.sha256((test + 1).astype('<i8').tobytes()).hexdigest(),
                      'methods_with_cutoff_ties': boundary})
        with np.load(root / slot / 'gate_weights.npz', allow_pickle=False) as stored:
            np.testing.assert_array_equal(ids, stored['row_number'])
            weights = stored['ofa_full'][ordered]
        top = weights.argmax(axis=1)
        gate_entries.extend({'split': split, 'view': view, 'mean_weight': weights[:, i].mean(),
                             'row_weight_std': weights[:, i].std(), 'top_share': (top == i).mean()}
                            for i, view in enumerate(VIEWS))

    write_json(root / 'paper_split_audit.json', {'data': display_path(SOURCE), 'csv_sha256': digest,
                                               'official_split_code': SPLIT_CODE,
                                               'official_metric_code': METRIC_CODE,
                                               'splits': audit})
    return pd.DataFrame(entries), pd.DataFrame(gate_entries)


def report(root, summary, gates):
    lines = [
        '# OFA-TAD 架构迁移至车险欺诈检测', '', '## AnoLLM 论文测试协议', '',
        '在官方代码指定的 Kaggle carclaims.csv 上复核了五个划分的原始行号。每个划分用 7,248 条正常案件训练，'
        '用剩余 7,249 条正常案件和全部 923 条欺诈案件测试，共 8,172 条。'
        f'本实验对这 8,172 条逐行对齐并计算所有主指标。 [官方划分代码]({SPLIT_CODE}) · [行号核对记录](paper_split_audit.json)', '',
        'AP 和 ROC-AUC 使用完整测试排序。官方 F1@K 的 K 取测试集里真实欺诈的总数，因此这里取异常分最高的 923 条。'
        '预测为欺诈的件数与真实欺诈数相同，所以查准率、召回率与 F1 相等。'
        '本地评估按官方方法在取 Top-K 前打乱行，并为每个划分固定种子，便于复查同分案件。'
        '此前的前 327 条结果来自课程补充分析。'
        f' [AnoLLM 论文 §3.1、表 2、表 8、表 9]({PAPER_LINK}) · [官方指标代码]({METRIC_CODE})', '',
        '## 方法与对照', '',
        '每个划分训练一个车险模型。使用 16 个报案字段，以及 4,348 条正常参考、2,465 条正常训练查询和 435 条正常监控查询。'
        '原尺度、标准化、MinMax 和经验分位数四个视图各取最近 20 条正常参考的完整距离序列。'
        '四个专家分别用位置编码和注意力池化提取距离证据，门控为每条案件融合专家分数。'
        '训练使用从正常样本生成的外推、跨簇插值、高斯噪声和遮蔽后填补。'
        '所有统计量和扰动供体来自正常训练端。'
        f' [OFA-TAD 方法]({OFA_LINK})', '',
        '## 五个官方测试划分的平均结果', '',
        '| 方法 | AP | ROC-AUC | 查准率 | 召回率 | F1 | 准确率 | 平均命中 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    paper_accuracy = 1 - 2 * 923 * (1 - PAPER['f1']) / 8172
    lines.append(f'| AnoLLM-135M 发表值 | {PAPER["ap"]:.3f} | {PAPER["roc_auc"]:.3f} | '
                 f'≈{PAPER["f1"]:.2%} | ≈{PAPER["f1"]:.2%} | {PAPER["f1"]:.2%} | '
                 f'≈{paper_accuracy:.2%} | ≈{923 * PAPER["f1"]:.1f} |')
    methods = ['ofa_full', 'ofa_equal', 'ofa_noise_only', 'ofa_mean_pool',
               'ofa_minmax_only', 'distance_equal', *[f'distance_{view}' for view in VIEWS], 'all_normal']
    for method in methods:
        row = summary.loc['paper_pool', method]
        ap_roc = '— | —' if np.isnan(row.ap_mean) else f'{row.ap_mean:.4f} | {row.roc_auc_mean:.4f}'
        lines.append(f'| {LABELS[method]} | {ap_roc} | {row.precision_mean:.2%} | {row.recall_mean:.2%} | '
                     f'{row.f1_mean:.2%} | {row.accuracy_mean:.2%} | {row.caught_mean:.1f} |')
    lines.extend(['', '论文行的查准率、召回率、准确率及命中数由官方 F1@K 口径和样本数推算。'
                  '测试行一致，输入字段和训练过程各自有差异。', '',
                  '## 完整模型的门控权重', '',
                  '| 视图 | 均值 | 划分内标准差取均值 | 成为最大权重的比例 |',
                  '| --- | ---: | ---: | ---: |'])
    for view in VIEWS:
        stat = gates[gates.view == view][['mean_weight', 'row_weight_std', 'top_share']].mean()
        lines.append(f'| {view} | {stat.mean_weight:.1%} | {stat.row_weight_std:.1%} | {stat.top_share:.1%} |')
    lines.extend(['', '逐划分指标见 [metrics_by_split.csv](metrics_by_split.csv)。'])
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main(root):
    results, gates = load(root)
    assert (results.groupby('method').size() == 5).all()
    summary = results.groupby(['protocol', 'method'])[list(MEASURES)].agg(['mean', 'std'])
    summary.columns = ['_'.join(col) for col in summary.columns]
    results.to_csv(root / 'metrics_by_split.csv', index=False)
    summary.to_csv(root / 'metrics_summary.csv')
    gates.to_csv(root / 'gate_diagnostics.csv', index=False)
    report(root, summary, gates)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    main(parser.parse_args().output)
