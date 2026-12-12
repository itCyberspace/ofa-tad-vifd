# AnoLLM-135M 车险欺诈检测复现与改进

实验以 AnoLLM-135M 的文本异常检测为基线，比较两套本地短训复现、论文发表值和 OFA-TAD 改进方案。最终方案为**四视图 OFA-TAD，基础分只用最近 80 条正常案件**。四个注意力专家各自读取最近 20 条的距离序列，由逐案件门控融合，输出限幅修正。训练使用正常记录和四类轻扰动伪异常。

在 AnoLLM 官方五个测试划分、每划分三个训练种子上，最终模型的平均 **AP 为 0.1449、ROC-AUC 为 0.5706、F1@923 为 16.44%**。方法、七项完整指标、逐划分结果和 20 组消融见 [详细实验报告](docs/实验报告.md)。

## 项目结构

```text
data/                       原始车险 CSV
docs/                       详细实验报告
src/ofa_tad/                主入口、数据协议、模型与指标代码
├── ablations/              当前与早期消融入口
└── studies/                 初版迁移、门控诊断与距离尺度实验
results/
├── final/                   最终 80 近邻模型与匹配对照
├── ablations/               消融评分、权重和报告
└── studies/                 早期 OFA-TAD 实验产物
```

## 数据与环境

使用 Python 3.12。实验在 CPU 上运行，依赖版本见 [requirements.txt](requirements.txt)。把官方 AnoLLM 指定的原始 `carclaims.csv` 放在 `data/carclaims.csv`，保留原始行序。也可以用 `VIFD_CSV` 指定 CSV 的路径。代码会核对 SHA-256 和官方划分大小。 [VIFD 数据集](https://www.kaggle.com/datasets/khusheekapoor/vehicle-insurance-fraud-detection/data) · [AnoLLM 官方划分代码](https://github.com/amazon-science/AnoLLM-large-language-models-for-tabular-anomaly-detection/blob/a051ba450743ea5a57175be305212464fb7bdc16/src/data_utils.py#L493-L547)

```bash
python -m pip install -e .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## 复现最终方案

默认训练并评估五个划分、每划分三个种子，同时输出同样使用 80 近邻的纯距离对照和只在推理时改用等权的对照。安装后可以从其他目录运行，默认数据和结果仍定位到本项目。

```bash
python -m ofa_tad
```

快速验证一个划分和种子时可指定一个新目录。评估结果会写入 `scores.npz`，完整十五次结果可以用 `--summarize-only` 重新汇总。

```bash
python -m ofa_tad --split 0 --seed-offset 0 --output /tmp/ofa-smoke
python -m ofa_tad --summarize-only
```

结果目录 [results/final](results/final/) 包含三组的 `metrics_summary.csv`、逐划分逐种子的 `metrics_by_split_seed.csv`、测试行校验记录、配对 F1 区间，以及各划分的权重、训练曲线和逐案件评分。评分以原始 CSV 的 **1 起始数据行号**对齐。

## 消融与历史 OFA 对照

20 组系统消融以 **40/80 近邻完整版**为共同参照。80 近邻完整版是其中的尺度对照，也是当前主模型。已保留该轮的训练权重与结果，另保留较早 OFA 版本的结构、门控和尺度对照。

```bash
# 重算已有 20 组消融的汇总
python -m ofa_tad.ablations.wide

# 重训一组划分与种子，写入独立目录
python -m ofa_tad.ablations.wide --split 0 --seed-offset 0 --output /tmp/ofa-ablation
```

| 内容 | 入口 |
| --- | --- |
| 最终 80 近邻模型 | [final.py](src/ofa_tad/final.py) |
| 四视图编码、近邻距离和伪异常 | [profiles.py](src/ofa_tad/profiles.py) · [perturbations.py](src/ofa_tad/perturbations.py) |
| 注意力专家、门控与训练 | [experts.py](src/ofa_tad/experts.py) · [model.py](src/ofa_tad/model.py) |
| 数据划分与指标计算 | [protocol.py](src/ofa_tad/protocol.py) · [metrics.py](src/ofa_tad/metrics.py) |
| 系统消融 | [消融报告](results/ablations/wide/report.md) |
| OFA 早期版本与尺度探索 | [迁移起点](results/studies/initial_transfer/report.md) · [门控诊断](results/studies/gate_diagnosis/report.md) · [尺度与几何改进](results/studies/scale_geometry/report.md) |
