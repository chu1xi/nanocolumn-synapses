# 突触纳米对齐启发的随机连接模型

[English](README.md) · [课程报告（PDF）](report.pdf) · [模型代码](experiment.py) · [结果汇总](results/summary.json) · [位置干预](misalignment_ablation.py)

当受体总量固定时，学习受体簇的位置能带来多少收益？这项 PyTorch 实验让每个输入连接拥有三个释放位点和三个受体簇。位置模型移动等量受体簇，对照组则在三个固定位置之间重新分配受体。

训练和测试均采用等概率释放时，位置模型在 Digits 上达到 **94.40%**，比学习分配比例高 **2.58 个百分点**。直接学习各位点响应的模型达到 **95.29%**。改变测试时的释放概率，几种模型的差别会更明显。

![偏置训练和均衡训练下，三种连接模型面对释放概率改变时的准确率](overview.png)

横轴表示第一个释放位点的概率，第二个位点的概率固定为 0.1，剩余概率分配给第三个位点。两张图使用相同的测试扫描。下表的均匀测试为单独设置的条件。

## 连接里有哪些可学习参数

每条输入连接有固定的符号和三种可能的响应。位置模型根据释放位点与各受体簇的距离，计算三个高斯核响应的平均值。前向传播时，每个样本的每条连接独立抽取一个释放位点。

| 模型 | 可改变的部分 | 全网可训练参数 |
| --- | --- | ---: |
| `nano` | 三个等量受体簇的位置 | 9,754 |
| `budget` | 三个固定位置的分配比例，总量为 1 | 9,754 |
| `independent` | 三个位点各自的响应幅度 | 9,754 |
| `fixed` | 只训练第一层偏置和后续读出 | 538 |

前三种模型共享连接符号、初始响应、数据顺序和释放抽样。学习率由验证集交叉熵选择。空间坐标没有物理单位。

## 改变测试分布

下表为五个训练种子的平均测试准确率。每个种子在每种测试条件下进行 16 次随机评估。

| 训练分布 | 模型 | 同分布测试 | 均匀测试 | 测试分布 (0.1, 0.1, 0.8) |
| --- | --- | ---: | ---: | ---: |
| (0.8, 0.1, 0.1) | 学习位置 | 94.69% | 83.77% | 18.29% |
| (0.8, 0.1, 0.1) | 学习分配 | 94.24% | 78.94% | 19.47% |
| (0.8, 0.1, 0.1) | 独立响应 | 95.36% | 94.47% | 92.75% |
| 均匀 | 学习位置 | 94.40% | 94.40% | 93.17% |
| 均匀 | 学习分配 | 91.82% | 91.82% | 88.10% |
| 均匀 | 独立响应 | 95.29% | 95.29% | 95.13% |

位置模型在偏置训练后对概率反转十分敏感。改用均匀训练，同一测试分布下的准确率达到 93.17%。所有模型共用[固定划分](results/split.json)，训练、验证和测试各含 800、300 和 450 张图像。种子只衡量该划分上的训练波动。

[偏置训练记录](results/final_results.json) · [分配对照](results/final_budget_results.json) · [均匀训练记录](results/balanced_results.json)

## 复现

验证环境使用 Python 3.12 和 CPU，数据集随 scikit-learn 提供。第一条命令只用标准库，即可从存档复算结果。

```bash
python verify.py
python -m pip install -r requirements.txt
python -m unittest -v
python plot.py
```

完整重跑按以下顺序进行。新结果写入 `runs/`。在全新目录跳过两个验证阶段时，程序会采用[存档学习率](results/validation_selected.json)。

```bash
python experiment.py --stage validation
python experiment.py --stage validation_budget
python experiment.py --stage final
python experiment.py --stage final_budget
python experiment.py --stage balanced
python misalignment_ablation.py
python verify.py --rerun
```

[位置干预](results/misalignment_results.json)在训练完成后把每条连接的三个受体簇一起平移，方向逐连接独立抽取，先用零位移复核原成绩。脚本读取本次训练生成的 `runs/data/` 权重。存档仅保留指标、轨迹与扫描结果，略去冗长的坐标向量。模型权重留在本地。

空间结构的设计受 [Tang 等人](https://doi.org/10.1038/nature19058)和 [Ramsey 等人](https://doi.org/10.1126/sciadv.abf3126)的研究启发。本项目考察这种连接结构在手写数字分类中的表现，不推断受体真实移动距离。

同系列另两项实验考察[更新幅度](https://github.com/chu1xi/er-plasticity)和[更新时机](https://github.com/chu1xi/time-dg)。
