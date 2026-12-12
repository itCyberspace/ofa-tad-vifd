"""Diagnose full OFA-TAD and train variants that retain all three OFA modules."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from ..protocol import PAPER, PAPER_LINK, at_quota, load_split, official_splits, write_json
from ..experts import ViewMixture, predict
from ..model import ENTROPY, EPOCHS
from ..paths import DIAGNOSIS_RESULTS as DIAGNOSIS, INITIAL_RESULTS as OUTPUT
from ..perturbations import RECIPES
from ..profiles import VIEWS, prepare_split
VARIANTS = {
    'soft_gate': (1.0, 0.0, 'mixed'),
    'distance_anchor': (0.4, 0.4, 'mixed'),
    'soft_anchor': (1.0, 0.4, 'mixed'),
    'soft_anchor_mild': (1.0, 0.4, 'mild'),
}
LABELS = {
    'original': '上一版完整 OFA-TAD', 'original_equal_inference': '原权重冻结，门控临时等权',
    'original_soft_inference': '原权重冻结，推理门控升温', 'gated_distance': '原门控加权纯距离',
    'distance': '四视图等权纯距离', 'soft_gate': '完整 OFA-TAD · 平缓门控',
    'distance_anchor': '完整 OFA-TAD · 距离残差', 'soft_anchor': '完整 OFA-TAD · 平缓门控与距离残差',
    'soft_anchor_mild': '完整 OFA-TAD · 平缓门控、距离残差与轻扰动',
}


class RevisedMixture(ViewMixture):
    def __init__(self, temperature, cap, views=VIEWS, use_gate=True, use_attention=True,
                 use_position=True, row_entropy=True, zero_init=None):
        super().__init__(views, gate=use_gate, attention=use_attention, use_position=use_position)
        self.temperature, self.cap = temperature, cap
        self.row_entropy = row_entropy
        if (bool(cap) if zero_init is None else zero_init):
            for expert in self.experts:
                torch.nn.init.zeros_(expert.score[-1].weight)
                torch.nn.init.zeros_(expert.score[-1].bias)

    def forward(self, profile, uniform=False):
        evidence, logits = self.components(profile)
        weight = (torch.full_like(evidence, 1 / len(self.indices)) if logits is None or uniform else
                  (logits / self.temperature).softmax(dim=1))
        combined = (evidence * weight).sum(dim=1)
        if self.cap:
            active = profile if len(self.indices) == len(VIEWS) else profile[:, self.indices]
            combined = 4 * (active.mean(dim=(1, 2)) - 0.5) + self.cap * combined.tanh()
        return combined.sigmoid(), weight


def train(profiles, spec, seed, **model_options):
    temperature, cap, recipe = spec
    torch.manual_seed(seed)
    net = RevisedMixture(temperature, cap, **model_options)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    cases = torch.cat((profiles['fit'], profiles[recipe]))
    labels = torch.arange(len(cases)).ge(len(profiles['fit'])).float()
    monitor_size = len(profiles['monitor'])
    monitor = torch.cat([profiles[k] for k in ('monitor', 'monitor_alt', 'monitor_mild')])
    y = np.r_[np.zeros(monitor_size), np.ones(monitor_size)]
    best, checkpoint, history = -np.inf, None, []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        for batch in torch.randperm(len(cases)).split(256):
            scores, weights = net(cases[batch])
            loss = (scores - labels[batch]).square().mean()
            if net.gate is not None:
                n_views = len(net.indices)
                usage = weights.mean(dim=0).clamp_min(1e-8)
                loss += ENTROPY * (usage * (n_views * usage).log()).sum()
                if temperature > 0.4 and net.row_entropy:
                    loss += 0.025 * (weights * (n_views * weights.clamp_min(1e-8)).log()).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        clean, mixed, mild = np.split(predict(net, monitor)[0], 3)
        readings = {'epoch': epoch}
        for name, changed in [('mixed', mixed), ('mild', mild)]:
            probe = np.r_[clean, changed]
            readings[f'{name}_ap'] = average_precision_score(y, probe)
            readings[f'{name}_roc_auc'] = roc_auc_score(y, probe)
        criterion = np.mean([value for key, value in readings.items() if key != 'epoch'])
        history.append({'monitor_criterion': criterion, **readings})
        if criterion > best:
            best, checkpoint, selected = criterion, copy.deepcopy(net.state_dict()), history[-1]
    net.load_state_dict(checkpoint)
    return net, selected, history


@torch.inference_mode()
def counterfactual(model, profiles):
    rows = []
    for x in profiles.split(512):
        evidence, logits = model.components(x)
        gate = (logits / 0.4).softmax(dim=1)
        smooth = logits.softmax(dim=1)
        rows.append(torch.stack(((evidence * gate).sum(1).sigmoid(), evidence.mean(1).sigmoid(),
                                 (evidence * smooth).sum(1).sigmoid(), (x.mean(2) * gate).sum(1),
                                 x.mean(dim=(1, 2))), dim=0))
    names = ('original', 'original_equal_inference', 'original_soft_inference', 'gated_distance', 'distance')
    return dict(zip(names, torch.cat(rows, dim=1).numpy(), strict=True))


def train_split(split, root):
    ids, profiles, _, audit, recipes = prepare_split(split, diagnose=True)
    slot = f'split_{split:02d}'
    previous = OUTPUT / slot
    checkpoints = torch.load(previous / 'checkpoints.pt', map_location='cpu', weights_only=True)
    original = ViewMixture(VIEWS, gate=True, attention=True).eval()
    original.load_state_dict(checkpoints['ofa_full'])
    scores = counterfactual(original, profiles['pool'])
    with np.load(previous / 'scores.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(ids, saved['row_number'])
        np.testing.assert_allclose(scores['original'], saved['ofa_full'], atol=1e-6)
        np.testing.assert_allclose(scores['distance'], saved['distance_equal'], atol=1e-6)

    monitor = {name: counterfactual(original, profiles[name]) for name in ('monitor', 'monitor_alt', 'monitor_mild')}
    diagnostics = []
    for space in ('monitor_alt', 'monitor_mild'):
        for i, recipe in enumerate(RECIPES):
            mask = recipes[space] == i
            for method in scores:
                values = monitor[space][method][mask]
                clean = monitor['monitor'][method][mask]
                diagnostics.append({'split': split, 'monitor_set': space, 'recipe': recipe, 'method': method,
                                    'count': int(mask.sum()), 'mean_change': float((values - clean).mean()),
                                    'pair_win_rate': ((values > clean).sum() + 0.5 * (values == clean).sum()) / len(clean)})
    selected, states, weights, history = {}, {}, {}, []
    for name, spec in VARIANTS.items():
        net, selected[name], log = train(profiles, spec, 543 + split)
        scores[name], weights[name] = predict(net, profiles['pool'])
        np.testing.assert_allclose(weights[name].sum(axis=1), 1, atol=2e-6)
        states[name] = net.state_dict()
        history.extend(dict(method=name, **row) for row in log)
        print(f'{slot} {name}, epoch {selected[name]["epoch"]}', flush=True)

    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / 'scores.npz', row_number=ids, **scores)
    np.savez_compressed(root / 'gate_weights.npz', row_number=ids, **weights)
    torch.save(states, root / 'checkpoints.pt')
    pd.DataFrame(history).to_csv(root / 'training_curve.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(root / 'perturbations.csv', index=False)
    write_json(root / 'training.json', {'variants': VARIANTS, 'checkpoints': selected, **audit})


def report(root):
    _, labels, _ = load_split(0)
    results, diagnostics, routing, swaps, proxy_aps = [], [], [], [], []
    for split, (_, test) in enumerate(official_splits(labels)):
        slot = f'split_{split:02d}'
        run = root / slot
        diagnostics.append(pd.read_csv(run / 'perturbations.csv'))
        old_training = json.loads((OUTPUT / slot / 'training.json').read_text())
        proxy_aps.append([old_training['checkpoints'][key]['proxy_ap'] for key in ('ofa_full', 'ofa_equal')])
        with np.load(run / 'scores.npz', allow_pickle=False) as data:
            ids = data['row_number']
            np.testing.assert_array_equal(ids, np.sort(test) + 1)
            permutation = np.random.RandomState(42 + split).permutation(len(test))
            test = test[permutation]
            target = labels[test]
            order = np.searchsorted(ids, test + 1)
            k = int(target.sum())
            scores = {name: data[name][order] for name in LABELS}
        old = np.argpartition(scores['original'], -k)[-k:]
        reference = np.argpartition(scores['distance'], -k)[-k:]
        added = np.setdiff1d(old, reference)
        removed = np.setdiff1d(reference, old)
        swaps.append((len(added), target[added].sum(), target[removed].sum()))
        for method, values in scores.items():
            rank = np.full(len(test), k + 1)
            rank[np.argpartition(values, -k)[-k:]] = 1
            results.append({'split': split, 'method': method, 'ap': average_precision_score(target, values),
                            'roc_auc': roc_auc_score(target, values), **at_quota(target, rank, k),
                            'spearman_to_distance': spearmanr(values, scores['distance']).statistic})
        with np.load(OUTPUT / slot / 'gate_weights.npz', allow_pickle=False) as original_gate:
            np.testing.assert_array_equal(ids, original_gate['row_number'])
            gates = {'original': original_gate['ofa_full']}
        with np.load(run / 'gate_weights.npz', allow_pickle=False) as new_gates:
            np.testing.assert_array_equal(ids, new_gates['row_number'])
            gates.update({name: new_gates[name] for name in VARIANTS})
        for name, g in gates.items():
            routing.append({'split': split, 'method': name, 'mean_max_weight': g.max(1).mean(),
                            'share_over_70_percent': (g.max(1) > 0.7).mean()})
    all_scores = pd.DataFrame(results)
    summary = all_scores.groupby('method').mean(numeric_only=True).drop(columns='split')
    perturbations = pd.concat(diagnostics, ignore_index=True)
    gate_stats = pd.DataFrame(routing)
    all_scores.to_csv(root / 'metrics_by_split.csv', index=False)
    summary.to_csv(root / 'metrics_summary.csv')
    perturbations.to_csv(root / 'perturbations_by_split.csv', index=False)
    gate_stats.to_csv(root / 'routing_by_split.csv', index=False)

    lines = [
        '# 完整 OFA-TAD 车险迁移诊断', '',
        '沿用 AnoLLM 官方五个划分。每个划分测试 8,172 条，包含全部 923 条欺诈。F1 使用 Top-923。'
        '诊断从已训练的完整模型恢复原专家和门控权重，固定专家后改变推理权重，逐条核对原模型得分。'
        '新变体的各个训练轮次只用正常监控样本及其人造扰动选择。此前结果用于提出变体，'
        '同一批公开测试数据上的重新评估属于探索性验证。', '',
        '| 方法 | AP | ROC-AUC | F1 | 平均命中 | 与纯距离排名的 Spearman 相关 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        f'| [AnoLLM 发表值]({PAPER_LINK}) | {PAPER["ap"]:.3f} | {PAPER["roc_auc"]:.3f} | {PAPER["f1"]:.2%} | — | — |',
    ]
    for name, title in LABELS.items():
        row = summary.loc[name]
        lines.append(f'| {title} | {row.ap:.4f} | {row.roc_auc:.4f} | {row.f1:.2%} | {row.caught:.1f} | '
                     f'{row.spearman_to_distance:.3f} |')
    replace_count, added_fraud, removed_fraud = np.mean(swaps, axis=0)
    original_proxy, equal_proxy = np.mean(proxy_aps, axis=0)
    gated = summary.loc['original']
    frozen = summary.loc['original_equal_inference']
    routed = gate_stats[gate_stats.method == 'original'].mean(numeric_only=True)
    recipe_rates = (perturbations[(perturbations.monitor_set == 'monitor_alt') & (perturbations.method == 'original')]
                    .groupby('recipe').pair_win_rate.mean())
    lines.extend(['', '## 低分原因', '',
                  f'**推理门控降低了真实欺诈的排序质量。** 冻结同一组专家后，把门控临时改成等权，'
                  f'AP 从 {gated.ap:.4f} 升到 {frozen.ap:.4f}，F1 从 {gated.f1:.2%} 升到 {frozen.f1:.2%}。'
                  f'旧门控给单一视图的最大权重平均为 {routed.mean_max_weight:.1%}，'
                  f'{routed.share_over_70_percent:.1%} 的案件至少有一个视图拿到超过 70% 的权重。', '',
                  f'**伪异常的区分效果与实际欺诈排序存在落差。** 正常训练端的伪异常监控 AP，旧门控模型为 {original_proxy:.4f}，'
                  f'等权专家对照为 {equal_proxy:.4f}。在监控配对中，旧模型把外推样本排在其原记录之上的比例为 '
                  f'{recipe_rates.extrapolation:.1%}，遮蔽后填补为 {recipe_rates.mask_fill:.1%}。'
                  f'完整模型相对四视图纯距离平均替换了 Top-923 中的 {replace_count:.1f} 个席位，'
                  f'新增 {added_fraud:.1f} 条欺诈，同时移出 {removed_fraud:.1f} 条欺诈。', '',
                  '## 完整模型改动', '',
                  '- 平缓门控提高 Softmax 温度到 1.0，并加入每条案件的门控熵约束。',
                  '- 距离残差将完整 OFA-TAD 混合专家的输出限制在 ±0.4 logit，加到四视图平均距离分上。',
                  '- 轻扰动保留四种生成方式，减少每次修改的字段数量。', '',
                  '所有训练变体都保留四视图专家、近邻位置编码、注意力、自适应门控和四种伪异常。', '',
                  '分扰动的监控结果、逐案件门控集中程度的统计和划分级指标见同目录的 CSV。'])
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', type=int, choices=range(5))
    parser.add_argument('--output', type=Path, default=DIAGNOSIS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.split is None:
        report(args.output)
    else:
        train_split(args.split, args.output / f'split_{args.split:02d}')
