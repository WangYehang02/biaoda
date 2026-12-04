# FMGAD-H

FMGAD-H（H-only）在图自编码器的隐藏坐标上拟合单个无条件流。训练先拟合并冻结自编码器，再拟合流匹配模型。推断将生成向量还原到隐藏坐标并解码，结合图平滑和几何评分头给出每个节点的异常分数。

## 15 个数据集与参数

[生效参数表](configs/effective_parameters.csv) 汇总隐藏维度、自编码器学习率与 dropout、重建权重、流学习率、训练步数上限、Euler 步数、平滑权重及计算后端。`configs/<graph_id>.json` 是逐图冻结的原始配置。JSON 中继承的 `weight`、`use_proto`、`proto_alpha` 和 `flow_t_sampling` 等字段对应原有通用模型入口。`run.py` 固定使用 H-only，实际的原型引导权重为 0，流匹配的时间采样为均匀分布。

数据集 ID 为 `books`、`enron`、`reddit`、`facebook`、`amazon`、`amazon_all`、`inj_amazon`、`tfinance`、`elliptic`、`weibo`、`cora`、`acm`、`citeseer`、`pubmed`、`arc_cs`。每图使用种子 `0, 1, 2, 3, 42`。`amazon`、`amazon_all` 和 `inj_amazon` 分别对应 Amazon extension、Amazon all relations 和 BOND Amazon。`cora` 使用 150 个异常节点的 AutoGAD 预注入版本。

## 安装和数据

用 Python 3.11 或以上版本和支持 CUDA 的 PyTorch 环境训练。原九图在 RTX 5090 上使用 PyTorch 2.8.0+cu128 和 PyG 2.6.1，新增六图在 H100 上使用 PyTorch 2.10.0+cu128 和 PyG 2.8.0.post1。以下安装命令以新增六图的 PyTorch 版本为例。

```sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

按[数据来源和转换说明](data/SOURCES.md)准备冻结图。训练图放在 `inputs/<graph_id>.npz`，只包含 `x` 和 `edge_index`。训练按整图输入。评估标签单独放在 `labels/<graph_id>.npy`，其中 `0` 表示正常，`1` 表示异常，`-1` 表示未知且不纳入指标。训练和评估入口使用 `bundle_manifest.json` 核对图文件、标签版本及节点数。

## 运行和评价

```sh
python run.py cora 0 --inputs inputs --check-only
CUDA_VISIBLE_DEVICES=0 python run.py cora 0 --inputs inputs --output runs/cora/s0
python evaluate.py cora 0 --labels labels/cora.npy --run runs/cora/s0
```

`--check-only` 只检查输入和发布文件，适合在 CPU 上运行。训练每次使用一个 GPU，输出目录应为新目录。训练结束后，`scores.npz` 保存几何评分前的分数 `raw` 和用于评价的 `score`。`receipt.json` 记录输入、配置、权重、预测校验信息和运行环境。评价脚本输出百分数 AUROC 与 AP。

## AE-only 研究候选

`run_ae_only.py` 复用同一 AE、解码器及几何评分头，跳过无条件流拟合，也不启用残差或原型条件。它在新输出目录写入单独回执，由 `evaluate_ae_only.py` 校验和评价。此入口用于机制研究，尚未替换上述 H-only 发布方法。

```sh
python run_ae_only.py cora 0 --inputs inputs --check-only
CUDA_VISIBLE_DEVICES=0 python run_ae_only.py cora 0 --inputs inputs --output runs/ae_only/cora_s0
python evaluate_ae_only.py cora 0 --labels labels/cora.npy --run runs/ae_only/cora_s0
```

外部图的几何参照默认由输入计算。已有原实验冻结参照的用户可传 `--geometry-dir` 复用对应 `<graph_id>.npz`，运行器会校验归档哈希。不同软件栈重建参照时可能产生浮点差异。论文的九图消融复用了同次实验中已拟合的自编码器，以上公开入口为每个种子重新拟合。

```sh
for seed in 0 1 2 3 42; do
  CUDA_VISIBLE_DEVICES=0 python run.py cora "$seed" --inputs inputs --output "runs/cora/s$seed"
  python evaluate.py cora "$seed" --labels labels/cora.npy --run "runs/cora/s$seed"
done
```
