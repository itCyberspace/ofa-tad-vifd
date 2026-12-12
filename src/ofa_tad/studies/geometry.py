"""Full OFA-TAD with stronger distance anchors and controlled expert correction."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from ..paths import EARLY_ABLATION_RESULTS as ABLATIONS, GEOMETRY_RESULTS as OUTPUT
from ..metrics import paired_f1
from ..protocol import PAPER, PAPER_LINK, SEED_OFFSETS, at_quota, load_split, official_splits, write_json
from ..model import build_anchors, score, train
from ..profiles import prepare_split
CONFIGS = {
    'full_small_correction': ('k20', 0.12, False),
    'full_multiscale': ('multi', 0.12, False),
    'full_wide': ('wide', 0.12, False),
    'full_local': ('local', 0.12, False),
    'full_multiscale_pair': ('multi', 0.12, True),
    'full_wide_pair': ('wide', 0.12, True),
}
GEOMETRY_CONFIGS = {
    'full_shape_k20': ('k20', True),
    'full_shape_wide': ('wide', True),
    'full_shape_joint': ('joint', True),
    'full_shape_covariance': ('covariance', True),
    'full_covariance': ('covariance', False),
}
LABELS = {
    'old_full': '上一版完整 OFA-TAD', 'old_equal': '上一版去门控', 'distance_k20': '原四视图纯距离',
    'selected': '正常代理任务选定的完整版本', 'full_small_correction': '完整 OFA-TAD · 缩小修正',
    'full_multiscale': '完整 OFA-TAD · 多尺度', 'full_wide': '完整 OFA-TAD · 扩大近邻范围',
    'full_local': '完整 OFA-TAD · 局部密度校正', 'full_multiscale_pair': '完整 OFA-TAD · 多尺度与配对训练',
    'full_wide_pair': '完整 OFA-TAD · 扩大近邻范围与配对训练', 'distance_multi': '多尺度纯距离',
    'distance_wide': '扩大近邻范围纯距离', 'distance_local': '局部密度校正纯距离',
}
GEOMETRY_LABELS = {
    'selected_combined': '两轮中由正常代理任务选定的完整版本',
    'full_shape_k20': '完整 OFA-TAD · 20 近邻与形状专家',
    'full_shape_wide': '完整 OFA-TAD · 扩大近邻范围与形状专家',
    'full_shape_joint': '完整 OFA-TAD · 近远范围融合与形状专家',
    'full_shape_covariance': '完整 OFA-TAD · 相关性校正与形状专家',
    'full_covariance': '完整 OFA-TAD · 相关性校正',
    'distance_joint': '近远范围融合纯距离', 'distance_covariance': '相关性校正纯距离',
}


def run(split, seed_offset, out):
    ids, profiles, _, audit, _ = prepare_split(split, extended=True)
    anchors = build_anchors(profiles)
    slot = f'split_{split:02d}'
    seed = 543 + split + seed_offset
    saved = ABLATIONS / slot / f'seed_{seed}' / 'scores.npz'
    with np.load(saved, allow_pickle=False) as old:
        np.testing.assert_array_equal(ids, old['row_number'])
        np.testing.assert_allclose(anchors['k20']['pool'], old['no_moe'], atol=1e-6, rtol=0)
        scores = {'old_full': old['full'], 'old_equal': old['no_gate']}
    scores.update({f'distance_{name}': centers['pool'].numpy() for name, centers in anchors.items() if name != 'k80'})
    selected, history, models = {}, [], {}
    for name, (source, cap, paired) in CONFIGS.items():
        net, selected[name], log = train(profiles, anchors[source], cap, paired, seed)
        history.extend(dict(method=name, **row) for row in log)
        models[name] = net
        print(f'{slot} seed={seed} {name} proxy={selected[name]["criterion"]:.4f}', flush=True)
    chosen = max(selected, key=lambda name: selected[name]['criterion'])
    for name, net in models.items():
        scores[name] = score(net, profiles['pool'], anchors[CONFIGS[name][0]]['pool'])
    scores['selected'] = scores[chosen]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'scores.npz', row_number=ids, **scores)
    torch.save({name: net.state_dict() for name, net in models.items()}, out / 'checkpoints.pt')
    write_json(out / 'training.json', {'split': split, 'seed': seed, 'proxy_selected': chosen,
                                     'configs': CONFIGS, 'checkpoints': selected, **audit})
    pd.DataFrame(history).to_csv(out / 'training_curve.csv', index=False)


def run_geometry(split, seed_offset, out):
    ids, profiles, _, audit, _ = prepare_split(split, extended=True, include_covariance=True)
    anchors = build_anchors(profiles)
    anchors['joint'] = {group: (2 * anchor + anchors['wide'][group]) / 3
                        for group, anchor in anchors['k20'].items()}
    anchors['covariance'] = {group: 0.75 * anchor + 0.25 * profiles['covariance_distances'][group]
                             for group, anchor in anchors['joint'].items()}
    seed = 543 + split + seed_offset
    with np.load(out / 'scores.npz', allow_pickle=False) as prior:
        np.testing.assert_array_equal(ids, prior['row_number'])
    training = json.loads((out / 'training.json').read_text())
    previous = training['checkpoints']
    outcomes, models, history = {}, {}, []
    for name, (source, shape) in GEOMETRY_CONFIGS.items():
        net, outcomes[name], log = train(profiles, anchors[source], 0.12, False, seed, shape=shape)
        models[name] = net
        history.extend(dict(method=name, **row) for row in log)
        print(f'split_{split:02d} seed={seed} {name} proxy={outcomes[name]["criterion"]:.4f}', flush=True)
    all_results = {**previous, **outcomes}
    selected = max(all_results, key=lambda name: all_results[name]['criterion'])
    scores = {f'distance_{key}': anchors[key]['pool'].numpy() for key in ('joint', 'covariance')}
    for name, net in models.items():
        scores[name] = score(net, profiles['pool'], anchors[GEOMETRY_CONFIGS[name][0]]['pool'])
    if selected in scores:
        scores['selected_combined'] = scores[selected]
    else:
        with np.load(out / 'scores.npz', allow_pickle=False) as prior:
            scores['selected_combined'] = prior[selected]
    np.savez_compressed(out / 'geometry_scores.npz', row_number=ids, **scores)
    torch.save({name: net.state_dict() for name, net in models.items()}, out / 'geometry_checkpoints.pt')
    write_json(out / 'geometry_training.json', {'split': split, 'seed': seed, 'proxy_selected': selected,
                                              'checkpoints': outcomes, 'configs': GEOMETRY_CONFIGS, **audit})
    pd.DataFrame(history).to_csv(out / 'geometry_training_curve.csv', index=False)


def report(root, geometry=False):
    names = {**LABELS, **GEOMETRY_LABELS} if geometry else LABELS
    _, labels, _ = load_split(0)
    entries, orders, choices = [], [], []
    for split, (_, test) in enumerate(official_splits(labels)):
        test = test[np.random.RandomState(42 + split).permutation(len(test))]
        truth = labels[test]
        k = int(truth.sum())
        assert (len(test), k) == (8172, 923)
        for offset in SEED_OFFSETS:
            seed = 543 + split + offset
            slot = root / f'split_{split:02d}' / f'seed_{seed}'
            picked = json.loads((slot / 'training.json').read_text())['proxy_selected']
            selection = {'split': split, 'seed': seed, 'selection': picked}
            if geometry:
                settings = json.loads((slot / 'geometry_training.json').read_text())
                selection['selection_combined'] = settings['proxy_selected']
            choices.append(selection)
            order_group = []
            with np.load(slot / 'scores.npz', allow_pickle=False) as archive:
                ids = archive['row_number']
                data = {name: archive[name] for name in LABELS}
            if geometry:
                with np.load(slot / 'geometry_scores.npz', allow_pickle=False) as archive:
                    np.testing.assert_array_equal(archive['row_number'], ids)
                    data.update({name: archive[name] for name in GEOMETRY_LABELS})
            np.testing.assert_array_equal(ids, np.sort(test) + 1)
            rel = np.searchsorted(ids, test + 1)
            for name in names:
                values = data[name][rel]
                selected = np.argpartition(values, -k)[-k:]
                ranks = np.full(len(test), k + 1)
                ranks[selected] = 1
                entries.append({'split': split, 'seed': seed, 'method': name,
                                'ap': average_precision_score(truth, values),
                                'roc_auc': roc_auc_score(truth, values), **at_quota(truth, ranks, k)})
                order_group.append(test[np.lexsort((ranks, -values))])
            orders.append(order_group)

    result = pd.DataFrame(entries)
    assert not result.duplicated(['split', 'seed', 'method']).any()
    fields = ['ap', 'roc_auc', 'precision', 'recall', 'f1', 'accuracy', 'caught']
    summary = result.groupby('method')[fields].mean()
    intervals = paired_f1(np.asarray(orders), labels, methods=tuple(names))
    np.testing.assert_allclose(intervals.f1_delta_pp,
                               100 * (summary.loc[list(names), 'f1'] - summary.loc['old_full', 'f1']), atol=1e-12)
    result.to_csv(root / 'metrics_by_split_seed.csv', index=False)
    summary.to_csv(root / 'metrics_summary.csv')
    intervals.to_csv(root / 'f1_paired_against_old.csv', index=False)
    pd.DataFrame(choices).to_csv(root / 'proxy_selections.csv', index=False)
    lines = [
        '# 完整 OFA-TAD 的距离基础分与专家修正实验', '',
        '验收沿用 AnoLLM 的五个官方测试划分和三个训练种子。每划分测试 8,172 条，其中 923 条欺诈。'
        'AP 和 ROC-AUC 使用所有测试分数，F1 取前 923 条。专家继续读取四视图各 20 个距离，保留注意力、位置编码和逐案件门控。'
        '新基础分同时考察近邻数 5、20、40、80 和参考邻域内的相对距离。'
        '所有距离分位数只在正常训练查询上拟合；相对距离使用正常参考库的留自身外距离。'
        '门控后的修正上限从 0.4 降到 0.12 logit。配对训练把部分训练权重分配给基础距离接近的正常和伪异常配对。', '',
        '每条训练查询仍与一条轻扰动配对，同一训练批次保留原始样本和对应的伪异常，四种扰动均参与。'
        '各变体都通过两套正常监控扰动的平均 AP、ROC-AUC 选训练轮次。'
        '表中「正常代理任务选定的完整版本」按同一规则选结构，配置选择与真实欺诈标签隔离。'
        '同一张公开车险表已用于此前几轮诊断，本轮属于探索性复评。', '',
    ]
    if geometry:
        lines.extend(['第二轮根据第一轮的距离对照提出。形状专家先扣除各视图 20 个距离的均值，专门读近邻距离序列的相对变化。'
                      '相关性校正用正常训练数据的收缩协方差进行部分白化，校正距离的权重固定为四分之一。'
                      '用于确定参数和选择完整版本的分数来自正常训练端的代理任务。第二轮构想属于查看第一轮结果后的探索性改动。', ''])
    lines.extend(['| 方法 | AP | ROC-AUC | 查准率 | 召回率 | F1 | 准确率 | 平均命中 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
    paper_accuracy = 1 - 2 * 923 * (1 - PAPER['f1']) / 8172
    lines.append(f'| [AnoLLM 发表值]({PAPER_LINK}) | {PAPER["ap"]:.3f} | {PAPER["roc_auc"]:.3f} | '
                 f'≈{PAPER["f1"]:.2%} | ≈{PAPER["f1"]:.2%} | {PAPER["f1"]:.2%} | '
                 f'≈{paper_accuracy:.2%} | ≈{923*PAPER["f1"]:.1f} |')
    for method, label in names.items():
        row = summary.loc[method]
        lines.append(f'| {label} | {row.ap:.4f} | {row.roc_auc:.4f} | {row.precision:.2%} | {row.recall:.2%} | '
                     f'{row.f1:.2%} | {row.accuracy:.2%} | {row.caught:.1f} |')
    lines.extend(['', 'F1 配对区间按案件做 1,000 次分层重采样，同一案件在所有划分和种子间共用重采样权重。'
                  '表中完整版本与对应的纯距离基础分同时报告，用于检查学习模块的增量。', '',
                  '结果文件包括 [逐划分逐种子指标](metrics_by_split_seed.csv)、[代理任务选择](proxy_selections.csv)'
                  '和 [相对上一版完整模型的 F1 配对区间](f1_paired_against_old.csv)。'])
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', type=int, choices=range(5))
    parser.add_argument('--seed-offset', type=int, choices=SEED_OFFSETS, default=0)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--geometry', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.split is None:
        report(args.output, args.geometry)
    else:
        seed = 543 + args.split + args.seed_offset
        runner = run_geometry if args.geometry else run
        runner(args.split, args.seed_offset, args.output / f'split_{args.split:02d}' / f'seed_{seed}')
