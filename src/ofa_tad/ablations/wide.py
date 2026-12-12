"""Ablations matched to the selected 40/80-neighbor full OFA-TAD model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from ..metrics import load_results, paired_f1
from ..paths import GEOMETRY_RESULTS as IMPROVEMENT, WIDE_ABLATION_RESULTS as OUTPUT
from ..model import AnchoredMixture, build_anchors, score, train
from ..protocol import PAPER, PAPER_LINK, SEED_OFFSETS, at_quota, load_split, official_splits, write_json
from ..perturbations import RECIPES
from ..profiles import VIEWS, prepare_split

SOURCE = 'https://arxiv.org/html/2603.14407v2#S4.SS3'
CAP = 0.12
SETTINGS = {
    'full': ('完整 OFA-TAD · 40/80 近邻', '用 40 和 80 近邻的平均距离分位构成基础分，四位专家和逐案件门控提供限幅修正。'),
    'no_gate': ('去门控，重训等权专家', '整套模型重新训练。每条案件都给四位专家各 25% 权重。近邻注意力和基础分继续照常使用。'),
    'no_moe': ('去专家，40/80 纯距离', '直接输出同一个四视图 40/80 基础距离分，省去整个专家、门控和训练分支。'),
    'no_attention': ('去注意力，改平均池化', '每位专家把 20 个近邻的向量等权平均。保留近邻位置编码和四视图门控。'),
    'no_position': ('去近邻位置编码', '各近邻距离仍分别编码，但输入向量不再加上表示第几个近邻的向量。注意力仍根据距离内容打权。'),
    'no_extrapolation': ('去外推', '删除沿两条正常记录的差异方向推远字段值的操作，被删的配额分给另外三种扰动。'),
    'no_interpolation': ('去跨簇插值', '删除把两组正常训练记录之间的字段值插合的操作。聚类只使用正常训练数据，被删配额分给另外三种。'),
    'no_noise': ('去高斯噪声', '删除对有序字段增加高斯随机偏移的操作，被删配额分给另外三种。'),
    'no_mask_fill': ('去遮蔽后填补', '删除先遮蔽字段、再从正常样本的该字段取值填入的操作，被删配额分给另外三种。'),
    'no_anchor': ('去基础分及限幅', '直接用四视图门控融合后的专家分排序，移除 40/80 基础分和 ±0.12 的输出限幅。'),
    'no_bound': ('只去残差限幅', '保留 40/80 基础分和全部专家，让专家融合分直接叠加，单独检查 ±0.12 限幅的作用。'),
    'stronger': ('改用较强扰动', '保持相同的原始训练记录及四种扰动的分配，每例挑选的字段数从 1–2 个增加到 2–4 个；插值还可能更换一个类别字段。'),
    'no_row_entropy': ('去逐案件门控熵约束', '取消针对单个案件的门控均衡损失，保留整批的门控使用率均衡项。'),
    'frozen_equal': ('冻结完整模型，仅推理等权', '复用完整版训练所得专家权重，推理时把四专家的权重改为各 25%，单独测已学门控的作用。'),
    'no_view_raw': ('去原尺度视图', '从基础分、专家和门控同时移除原尺度视图，剩下三个视图参加距离平均和评分。'),
    'no_view_standard': ('去标准化视图', '移除按正常训练均值和标准差变换的视图，剩下三个视图参加距离平均和评分。'),
    'no_view_minmax': ('去 MinMax 视图', '移除把有序数值缩放到 0–1 的 MinMax 视图，剩下三个视图参加距离平均和评分。'),
    'no_view_quantile': ('去分位数视图', '移除把有序数值变换为正常训练经验分位的视图，剩下三个视图参加距离平均和评分。'),
    'k20_only': ('基础分只用 20 近邻', '基础分用最近 20 条，专家也仍看前 20 条完整序列，检验扩大基础分范围的作用。'),
    'k40_only': ('基础分只用 40 近邻', '基础分只使用四视图各自的 40 近邻平均距离分位，专家仍看各视图前 20 条。'),
    'k80_only': ('基础分只用 80 近邻', '基础分只使用四视图各自的 80 近邻平均距离分位，专家仍看各视图前 20 条。'),
}
PAPER_METHODS = ('no_gate', 'no_moe', 'no_attention', 'no_position', *(f'no_{name}' for name in RECIPES))
ADAPTATION_METHODS = tuple(name for name in SETTINGS if name not in ('full', *PAPER_METHODS))
TRAIN = {
    'full': {}, 'no_gate': {'use_gate': False}, 'no_attention': {'use_attention': False},
    'no_position': {'use_position': False},
    **{f'no_{name}': {'recipe': f'no_{name}'} for name in RECIPES},
    'no_anchor': {'use_anchor': False, 'cap': None}, 'no_bound': {'cap': None},
    'stronger': {'recipe': 'matched_strong'}, 'no_row_entropy': {'row_entropy': False},
    **{f'no_view_{name}': {'views': tuple(view for view in VIEWS if view != name)} for name in VIEWS},
    'k20_only': {'scale': 'k20'}, 'k40_only': {'scale': 'k40'}, 'k80_only': {'scale': 'k80'},
}


def training_anchor(profiles, base, names, scale):
    if names == VIEWS and scale in ('wide', 'k20', 'k80'):
        return base[scale]
    columns = [VIEWS.index(name) for name in names]
    result = {}
    for group, values in profiles['extra_distances'].items():
        k40, k80 = values[:, columns, 1:3].mean(dim=1).unbind(dim=1)
        result[group] = {'k40': k40, 'k80': k80, 'wide': (k40 + k80) / 2}[scale]
    return result


def run(split, offset, root):
    seed = 543 + split + offset
    slot = f'split_{split:02d}'
    ids, profiles, _, audit, _ = prepare_split(split, ablate=True, extended=True)
    for kind in RECIPES:
        counts = audit['recipe_ablations'][f'no_{kind}']
        assert counts[kind] == 0 and sum(counts.values()) == len(profiles['fit'])
    base = build_anchors(profiles)
    scores = {'no_moe': base['wide']['pool'].numpy()}
    saved = IMPROVEMENT / slot / f'seed_{seed}' / 'scores.npz'
    with np.load(saved, allow_pickle=False) as benchmark:
        np.testing.assert_array_equal(ids, benchmark['row_number'])
        np.testing.assert_allclose(scores['no_moe'], benchmark['distance_wide'], atol=1e-6, rtol=0)
        archived = {name: benchmark[name].copy() for name in ('full_wide', 'full_small_correction')}

    checkpoints, history, states = {}, [], {}
    for method, options in TRAIN.items():
        settings = dict(options)
        anchor = training_anchor(profiles, base, settings.get('views', VIEWS), settings.pop('scale', 'wide'))
        net, checkpoints[method], history_rows = train(profiles, anchor, settings.pop('cap', CAP), False,
                                                        seed, **settings)
        scores[method] = score(net, profiles['pool'], anchor['pool'])
        history.extend(dict(method=method, **row) for row in history_rows)
        states[method] = net.state_dict()
        if method == 'full':
            np.testing.assert_allclose(scores[method], archived['full_wide'], atol=1e-6, rtol=0)
            scores['frozen_equal'] = score(net, profiles['pool'], anchor['pool'], uniform=True)
            print(f'{slot} seed={seed} reproduces full 40/80 model', flush=True)
        if method == 'k20_only':
            np.testing.assert_allclose(scores[method], archived['full_small_correction'], atol=1e-6, rtol=0)

    assert set(scores) == set(SETTINGS)
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / 'scores.npz', row_number=ids, **scores)
    pd.DataFrame(history).to_csv(root / 'training_curve.csv', index=False)
    torch.save(states, root / 'checkpoints.pt')
    write_json(root / 'training.json', {'split': split, 'seed': seed, 'cap': CAP, 'checkpoints': checkpoints,
                                       'configs': TRAIN, **audit})
    print(f'{slot} seed={seed} all {len(scores)} conditions complete', flush=True)


def table_row(name, label, stats):
    row = stats.loc[name]
    return (f'| {label} | {row.ap:.4f} | {row.roc_auc:.4f} | {row.precision:.2%} | {row.recall:.2%} | '
            f'{row.f1:.2%} | {row.accuracy:.2%} | {row.caught:.1f} |')


def audit_k80(split, root):
    ids, profiles, _, _, _ = prepare_split(split, extended=True)
    anchor = build_anchors(profiles)['k80']['pool']
    _, labels, _ = load_split(split)
    _, test = list(official_splits(labels))[split]
    test = test[np.random.RandomState(42 + split).permutation(len(test))]
    index = np.searchsorted(ids, test + 1)
    np.testing.assert_array_equal(ids[index], test + 1)
    y = labels[test]
    k = int(y.sum())
    entries = []
    for offset in SEED_OFFSETS:
        seed = 543 + split + offset
        folder = root / f'seed_{seed}'
        net = AnchoredMixture(CAP)
        states = torch.load(folder / 'checkpoints.pt', map_location='cpu', weights_only=True)
        net.load_state_dict(states['k80_only'])
        learned = score(net, profiles['pool'], anchor)
        with np.load(folder / 'scores.npz', allow_pickle=False) as data:
            np.testing.assert_array_equal(data['row_number'], ids)
            np.testing.assert_allclose(learned, data['k80_only'], atol=1e-6, rtol=0)
        controls = {'k80_full': learned, 'k80_distance': anchor.numpy(),
                    'k80_frozen_equal': score(net, profiles['pool'], anchor, uniform=True)}
        for method, values in controls.items():
            s = values[index]
            ranks = np.full(len(s), k + 1)
            ranks[np.argpartition(s, -k)[-k:]] = 1
            entries.append({'split': split, 'seed': seed, 'method': method,
                            'ap': average_precision_score(y, s), 'roc_auc': roc_auc_score(y, s),
                            **at_quota(y, ranks, k)})
    pd.DataFrame(entries).to_csv(root / 'k80_readout.csv', index=False)


def summarize(root):
    names = tuple(SETTINGS)
    results, orders, labels = load_results(root, methods=names)
    assert len(results) == 15 * len(names) and not results.duplicated(['split', 'seed', 'method']).any()
    measures = ['ap', 'roc_auc', 'precision', 'recall', 'f1', 'accuracy', 'caught']
    summary = results.groupby('method')[measures].mean()
    by_split = results.groupby(['method', 'split'])[measures].mean()
    deltas = by_split.subtract(by_split.loc['full'], level='split')
    for metric in ('ap', 'roc_auc', 'f1'):
        summary[f'{metric}_wins'] = (deltas[metric] > 1e-10).groupby('method').sum()
        summary[f'{metric}_losses'] = (deltas[metric] < -1e-10).groupby('method').sum()
    interval = paired_f1(orders, labels, methods=names)
    np.testing.assert_allclose(interval.f1_delta_pp, 100*(summary.loc[list(names), 'f1'] - summary.loc['full', 'f1']),
                               atol=1e-12)
    results.to_csv(root / 'metrics_by_split_seed.csv', index=False)
    summary.to_csv(root / 'metrics_summary.csv')
    deltas.to_csv(root / 'paired_deltas_by_split.csv')
    interval.to_csv(root / 'f1_paired_bootstrap.csv', index=False)
    write_report(root, summary, interval)


def write_report(root, summary, interval):
    previous = pd.read_csv(IMPROVEMENT / 'metrics_summary.csv', index_col='method')
    accuracy = 1 - 2 * 923 * (1 - PAPER['f1']) / 8172
    table = ['| 方法 | AP | ROC-AUC | 查准率 | 召回率 | F1 | 准确率 | 平均命中 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    lines = [
        '# 40/80 近邻完整版与配套消融', '',
        '在 AnoLLM 官方五个划分和每划分三个训练种子上复核。每划分 8,172 条测试案件，含 923 条真实欺诈。'
        '完整测试集计算 AP 和 ROC-AUC，前 923 条计算 F1。查准率、召回率和 F1 因固定 Top-923 相同。'
        '本轮重训时复现了此前 40/80 近邻完整模型的逐条得分。', '',
        '## 主模型与参照', '', *table,
        f'| [AnoLLM 发表值]({PAPER_LINK}) | {PAPER["ap"]:.3f} | {PAPER["roc_auc"]:.3f} | '
        f'≈{PAPER["f1"]:.2%} | ≈{PAPER["f1"]:.2%} | {PAPER["f1"]:.2%} | ≈{accuracy:.2%} | ≈{923*PAPER["f1"]:.1f} |',
        table_row('old_full', '上一版完整 OFA-TAD', previous),
        table_row('full', SETTINGS['full'][0], summary),
        table_row('k80_only', '按 F1 选出的完整版 · 80 近邻', summary),
        table_row('full_shape_covariance', 'ROC-AUC 较高的完整相关性校正版', previous), '',
        '## 当前完整模型做法', '',
        '从 7,248 条正常训练案例中分出 4,348 条正常参考、2,465 条训练查询和 435 条监控查询。'
        '对 16 个报案字段建立原尺度、标准化、MinMax 和经验分位数四个视图。每个视图各自按距离从近到远排序。', '',
        '每个视图求前 40 和前 80 条的平均距离，用正常训练查询的经验分位映射后，八项等权平均得到基础值 b。'
        '四位专家各读前 20 条距离，加入位置编码后用注意力聚合。Softmax 门控根据四个专家的表示生成案件级权重，'
        '将专家分加权得到 e。最终排序分是 4(b−0.5)+0.12·tanh(e)。', '',
        '每条训练查询配一条来自同一正常训练池的伪异常，四种轻扰动均参与，生成时保留合法字段域与原缺失位置。'
        '训练用正常 0、伪异常 1 的均方误差及门控均衡损失。根据正常监控与其轻、较强扰动的 AP 和 ROC-AUC 选训练轮次。', '',
    ]
    parts = sorted(root.glob('split_*/k80_readout.csv'))
    if len(parts) == 5:
        readout = pd.concat([pd.read_csv(path) for path in parts], ignore_index=True)
        assert len(readout) == 45 and not readout.duplicated(['split', 'seed', 'method']).any()
        readout.to_csv(root / 'k80_readout_by_split_seed.csv', index=False)
        averaged = readout.groupby('method').mean(numeric_only=True)
        lines.extend(['## 仅用 80 近邻时的匹配对照', '', *table,
                      table_row('k80_full', '完整模型，基础分只用 80 条', averaged),
                      table_row('k80_distance', '80 近邻纯距离', averaged),
                      table_row('k80_frozen_equal', '80 近邻模型冻结专家，推理等权', averaged), '',
                      '以下 20 组系统消融以原定的 40/80 完整模型为共同起点。只用 80 近邻的候选在近邻范围对照中产生。', ''])
    for title, keys in [('原论文对应消融', PAPER_METHODS), ('车险适配与近邻范围消融', ADAPTATION_METHODS)]:
        lines.extend([f'## {title}', '', *table])
        lines.extend(table_row(name, SETTINGS[name][0], summary) for name in keys)
        lines.extend(['', *[f'- **{SETTINGS[name][0]}**。{SETTINGS[name][1]}' for name in keys], ''])
    full = summary.loc['full']
    lines.extend(['## 模块贡献与近邻尺度', ''])
    for metric, label in [('ap', 'AP'), ('roc_auc', 'ROC-AUC'), ('f1', 'F1')]:
        weakest = summary.drop(index='full')[metric].idxmin()
        row = summary.loc[weakest]
        lines.extend([f'{label} 下降最多的组是「{SETTINGS[weakest][0]}」，相对完整版变化 '
                      f'{100*(row[metric]-full[metric]):+.2f} 个百分点，'
                      f'{int(row[f"{metric}_losses"])} 个划分方向为下降。', ''])
    nonzero = interval[(interval.lower95_pp > 0) | (interval.upper95_pp < 0)]
    if nonzero.empty:
        lines.extend(['各消融的 F1 差值 95% 配对区间均覆盖零。', ''])
    else:
        lines.extend(['F1 差值 95% 配对区间未覆盖零的条件如下。区间未经多重比较校正。', ''])
        for row in nonzero.itertuples(index=False):
            lines.append(f'- {SETTINGS[row.method][0]}，差值 {row.f1_delta_pp:+.2f} 个百分点，'
                         f'区间 {row.lower95_pp:+.2f} 至 {row.upper95_pp:+.2f}。')
        lines.append('')
    lines.extend([
        '四项单策略删除只重新生成原本分给该策略的伪异常。每个训练组保留 2,465 条正常查询及 2,465 条伪异常。'
        '去专家使用无训练的同距离分，冻结等权使用原完整模型权重。', '',
        '本数据曾用于此前的结构诊断。逐案件配对区间描述当前评估集上的差值，同一案件在各划分、种子间共用重采样权重。'
        f' [OFA-TAD 消融设计]({SOURCE})', '',
        '逐划分逐种子数字见 [明细](metrics_by_split_seed.csv)，配对差值见 [划分级结果](paired_deltas_by_split.csv)'
        '和 [F1 区间](f1_paired_bootstrap.csv)。',
    ])
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', type=int, choices=range(5))
    parser.add_argument('--seed-offset', type=int, choices=SEED_OFFSETS, default=0)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--k80-audit', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.split is None:
        summarize(args.output)
    elif args.k80_audit:
        audit_k80(args.split, args.output / f'split_{args.split:02d}')
    else:
        seed = 543 + args.split + args.seed_offset
        run(args.split, args.seed_offset, args.output / f'split_{args.split:02d}' / f'seed_{seed}')
