# 15 个图版本的数据来源与转换

以下列出 FMGAD-H 使用的 15 个图版本。按发布者的条款获取原始数据，再按对应规则转换。保留原节点顺序，`bundle_manifest.json` 给出图、标签和文件内容的核验信息。

## 原生四图

原始实验用 PyGOD 的 `load_data` 读取小写 ID，并分开保存图输入和评价标签。保留发布物的节点顺序、边方向、边重数及图中原有属性。[PyGOD 数据仓库](https://github.com/pygod-team/data)

| ID | 节点数 | 特征数 | 边条目数 |
| --- | ---: | ---: | ---: |
| `books` | 1,418 | 21 | 3,695 |
| `enron` | 13,533 | 18 | 176,987 |
| `reddit` | 10,984 | 64 | 168,016 |
| `weibo` | 8,405 | 400 | 407,963 |

## 外部十一图

同名图的输入可能不同。例如两种 Cora 节点数相同，但边数和异常标签来自不同发布物。表中“计分”是最终评价使用的节点数，训练使用整张无标签图。

| ID | 节点数 / 计分 | 图版本 | 原始发布物 |
| --- | ---: | --- | --- |
| `cora` | 2,708 / 2,708 | AutoGAD 的预注入 Cora，11,606 条边记录。 | [cora.mat](https://raw.githubusercontent.com/ZhongLIFR/AutoGAD2024/78ad77c5366941d567eb3824901e63cf77e20cbf/ANEMONE/dataset/cora.mat) |
| `acm` | 16,484 / 16,484 | AutoGAD 的预注入 ACM。 | [ACM.mat](https://raw.githubusercontent.com/ZhongLIFR/AutoGAD2024/78ad77c5366941d567eb3824901e63cf77e20cbf/ANEMONE/dataset/ACM.mat) |
| `facebook` | 1,081 / 1,081 | TAM 发布的 Facebook 属性图及其评价标签。 | [Facebook.mat](https://raw.githubusercontent.com/mala-lab/TAM-master/e82ead0584b9b807d4db56a9ffdf89ff94c74dfa/data/Facebook.mat) |
| `citeseer` | 3,327 / 3,327 | AutoGAD 的预注入 CiteSeer。 | [citeseer.mat](https://raw.githubusercontent.com/ZhongLIFR/AutoGAD2024/78ad77c5366941d567eb3824901e63cf77e20cbf/ANEMONE/dataset/citeseer.mat) |
| `pubmed` | 19,717 / 19,717 | AutoGAD 的预注入 PubMed。 | [pubmed.mat](https://raw.githubusercontent.com/ZhongLIFR/AutoGAD2024/78ad77c5366941d567eb3824901e63cf77e20cbf/ANEMONE/dataset/pubmed.mat) |
| `amazon` | 10,224 / 10,224 | TAM 的 10,224 节点 Amazon 版本，25 个属性。 | [Amazon.mat](https://raw.githubusercontent.com/mala-lab/TAM-master/e82ead0584b9b807d4db56a9ffdf89ff94c74dfa/data/Amazon.mat) |
| `inj_amazon` | 13,752 / 13,752 | PyGOD/BOND 已注入 Amazon，767 个属性。发布文件内有 511,042 条边记录。 | [inj_amazon.pt.zip](https://raw.githubusercontent.com/pygod-team/data/77976df4129f5f753907beea4945bd3e21d0251f/inj_amazon.pt.zip) |
| `arc_cs` | 18,333 / 18,333 | ARC 已注入的 Coauthor CS。原文件中的 Label 等于结构与属性异常标签的并集。 | [cs.mat](https://raw.githubusercontent.com/yixinliu233/ARC/f8be54f37710d8dc6449193b7fbc2260d433df34/dataset/cs.mat) |
| `amazon_all` | 11,944 / 8,639 | CARE-GNN 全关系 homo 图。节点 0 至 3304 属于无标签前缀。 | [Amazon.zip](https://raw.githubusercontent.com/YingtongDou/CARE-GNN/a64ff7523e187a24251f7ca88435d2c9d8f7dcd9/data/Amazon.zip) |
| `tfinance` | 39,357 / 39,357 | BWGNN 完整 DGL 图，保留 42,445,086 条有向边记录和全部 10 个属性。来源目录由作者维护。 | [作者数据目录](https://drive.google.com/drive/folders/1PpNwvZx_YRSCDiHaBUmRIS3x1rZR7fMr?usp=sharing) |
| `elliptic` | 203,769 / 46,564 | Kaggle ellipticco 版本 1，静态全图与已知标签评价。 | [特征](https://www.kaggle.com/api/v1/datasets/download/ellipticco/elliptic-data-set/elliptic_bitcoin_dataset%2Felliptic_txs_features.csv?datasetVersionNumber=1) · [边](https://www.kaggle.com/api/v1/datasets/download/ellipticco/elliptic-data-set/elliptic_bitcoin_dataset%2Felliptic_txs_edgelist.csv?datasetVersionNumber=1) · [类别](https://www.kaggle.com/api/v1/datasets/download/ellipticco/elliptic-data-set/elliptic_bitcoin_dataset%2Felliptic_txs_classes.csv?datasetVersionNumber=1) |

## 从发布物得到对应图版本

- **AutoGAD、TAM 与 ARC 的 MAT 文件。** 取原始属性矩阵（通常为 `Attributes`），稀疏属性转稠密 float32，保留全部列。按原邻接矩阵（通常为 `Network`）非零位置建立源行、目标列的边索引，合并重复的二元边并按源、目标顺序排列。保留文件已有自环和方向，评价使用异常标签字段 `Label`。对已注入异常的发布物保持原标注。
- **BOND Amazon。** 从各个固定版本的 PyG 图归档取得 `x` 和 `edge_index`，保留边的原列顺序、方向、自环及重数。评价将原 `y != 0` 映射为 1。该图保留发布文件的边顺序，无需按 MAT 的规则重新排序。
- **CARE-GNN Amazon 全关系图。** 对 MAT 的 `homo` 邻接取非零二元支持，按源、目标排序去重，保留其已有方向和自环。Amazon（全关系）前 3,305 个节点的评价标签设为 −1，其余节点沿用 0/1。图训练保留所有节点。
- **T-Finance。** 从完整 `tfinance.dgl` 按 DGL 的 EID 顺序读边；原图已有双向边。保留原特征顺序并转 float32，评价标签取原两列 one-hot 标签的 argmax。原实验使用的 DGL 文件 SHA-256 为 `b7d853ec4079e9f7137c03f78a044b1c33d0ff5ed6caa297b895542a7c8e3700`。外部共享目录的当前文件应自行对照该签名。
- **Elliptic。** 按特征文件的交易行顺序给节点编号，把有向边的两端交易 ID 映射为行号，保留边行顺序。去掉交易 ID 后保留含时间步在内的 166 个特征。原类别 1 映射为异常 1，类别 2 映射为正常 0，未知映射为 −1。157,205 个未知节点仍参与图训练。

## 打包并核验

完成对应发布物的转换后，将特征、边和标签保存为以下格式。这里的 `features`、`edges` 和 `node_labels` 分别是上一步得到的三个数组。

```python
from pathlib import Path

import numpy as np

Path("inputs").mkdir(exist_ok=True)
Path("labels").mkdir(exist_ok=True)
np.savez_compressed(
    "inputs/cora.npz",
    x=np.ascontiguousarray(features, dtype=np.float32),
    edge_index=np.ascontiguousarray(edges, dtype=np.int64),
)
np.save("labels/cora.npy", np.ascontiguousarray(node_labels, dtype=np.int8))
```

`x` 的形状为 `[节点数, 特征数]`，`edge_index` 为 `[2, 边条目数]`，标签为 `[节点数]`。核验接受冻结 NPZ 文件的哈希，也接受压缩容器不同但两个数组的形状、类型和内容完全相同的文件。核验命令可在 CPU 上运行。

```sh
python run.py cora 0 --inputs inputs --check-only
```
