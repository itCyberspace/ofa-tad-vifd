# AnoLLM-135M 车险欺诈检测复现与改进

本项目在 AnoLLM 论文的 VIFD 车险测试划分上比较文本异常检测与表格异常检测。唯一主模型为 **OFA-TAD 多尺度近邻模型**。它用四个编码视图构建 80/160 近邻距离基础分，并以中心化多尺度距离序列训练注意力专家。逐案件门控融合四个专家的输出，生成限幅修正。训练样本为正常案件及其四种轻扰动。

| 方法 | AP | ROC-AUC | 查准率 | 召回率 | F1@923 | 准确率 | 平均命中 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AnoLLM-135M 论文发表值 | 0.1410 | 0.5690 | ≈16.20% | ≈16.20% | 16.20% | ≈81.07% | ≈149.5 |
| 本地 AnoLLM-135M 短训，16 字段、64 步 | 0.1358 | 0.5600 | 14.69% | 14.69% | 14.69% | 80.73% | 135.6 |
| **OFA-TAD 多尺度近邻模型** | **0.1448** | **0.5708** | **17.37%** | **17.37%** | **17.37%** | **81.33%** | **160.3** |

主模型在五个官方划分、每划分三个训练种子上取均值。F1@923 用于比较固定审核名额下的命中表现。仅用同一距离基础分的消融达到 **17.36%**，完整模型的额外收益很小。公开测试集曾参与结构选择，结果属于探索性比较。 [正式实验报告](docs/实验报告.md) · [主结果](results/final/metrics_summary.csv) · [消融结果](results/ablations/metrics_summary.csv)

## 目录

| 路径 | 内容 |
| --- | --- |
| [docs/实验报告.md](docs/实验报告.md) | 基线、研究设计、主结果、消融和局限 |
| [src/ofa_tad/](src/ofa_tad/) | 数据协议、视图编码、近邻检索、训练和评估 |
| [results/baselines/](results/baselines/) | 本地 AnoLLM-135M 短训的逐划分指标 |
| [results/final/](results/final/) | 完整模型的指标、测试划分审计、评分、权重和训练曲线 |
| [results/ablations/](results/ablations/) | 同一主模型的消融评分、配对差值和区间 |

## 复现

在 Python 3.12 环境中运行。把官方 AnoLLM 指定的原始 `carclaims.csv` 放入 `data/`，保留原始行序，也可用环境变量 `VIFD_CSV` 指定路径。程序校验文件 SHA-256。 [VIFD 数据集](https://www.kaggle.com/datasets/khusheekapoor/vehicle-insurance-fraud-detection/data) · [AnoLLM 官方划分代码](https://github.com/amazon-science/AnoLLM-large-language-models-for-tabular-anomaly-detection/blob/a051ba450743ea5a57175be305212464fb7bdc16/src/data_utils.py#L493-L547)

```bash
python -m pip install -e .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m ofa_tad
python -m ofa_tad.ablations.multiscale
```

第一条实验命令从原始 CSV 训练完整模型，输出五个划分的 15 次评分。第二条实验命令读取主模型的权重与逐案评分，生成匹配消融。评分中的行号从 CSV 的第一条数据行计为 1。已有产物时，可只重算汇总。

```bash
python -m ofa_tad --summarize-only
python -m ofa_tad.ablations.multiscale --summarize-only
```

单个划分和种子的运行示例，也可用于将实验写入独立目录。

```bash
python -m ofa_tad --split 0 --seed-offset 0 --output /tmp/ofa-final
python -m ofa_tad.ablations.multiscale --split 0 --seed-offset 0 \
  --final-output /tmp/ofa-final --output /tmp/ofa-ablations
```

本地 AnoLLM-135M 短训结果来自已完成的基线运行。原版文本微调流程可参照 [AnoLLM 官方实验脚本](https://github.com/amazon-science/AnoLLM-large-language-models-for-tabular-anomaly-detection/blob/a051ba450743ea5a57175be305212464fb7bdc16/scripts/exp1-mixed_benchmark/run_anollm.sh#L1-L26)。

## 专家与扰动消融

两项机制对照复用已完成的主模型评分。距离配对实验检验专家能否利用距离分接近的训练对。字段兼容性实验在保留单字段取值频数的情况下，检验跨字段信息和伪异常监督的作用。方法及合成检查与真实欺诈的对比见 [实验报告第 6 节](docs/实验报告.md#6-消融实验)。

```bash
python -m ofa_tad.experiments.paired_experts
python -m ofa_tad.experiments.field_compatibility
```
