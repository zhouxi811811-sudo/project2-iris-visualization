# Project 2：鸢尾花分类器可视化

本项目使用 Matplotlib 展示 Iris 数据集上分类器的预测结果。
二维部分比较逻辑回归与随机森林的分类区域、类别概率及验证准确率；
三维部分展示二分类逻辑回归的决策平面与概率分布，
并通过叠加图解释分类边界与预测概率之间的关系。

## 已完成功能

- Task 1：比较逻辑回归和随机森林，绘制二维分类区域及三个类别的概率图。
- Task 2：绘制 versicolor 与 virginica 二分类模型的三维决策平面。
- Task 3：使用三维网格点的颜色展示 virginica 的预测概率。
- Task 4：叠加三维决策平面、概率网格和真实样本，展示边界附近及两侧的概率变化。
- 检查预测概率的有效性，并验证决策平面上两类概率均接近 0.5。

## 安装与运行

以下命令适用于 macOS 或 Linux，请先进入包含 `main.py` 的项目目录。

### 创建并启用虚拟环境

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 安装依赖

```bash
python -m pip install -r requirements.txt
```

主要依赖包括 NumPy、Matplotlib、scikit-learn 和 Pillow。
Iris 数据集由 scikit-learn 提供，无需额外下载。

### 运行项目

```bash
python main.py --completed
```

程序会输出两个二维分类器的验证准确率，
并将 6 张基础图和 1 张扩展图保存到 `outputs/` 文件夹。

正常完成时，终端显示：

```text
Unfinished plotting calls: 0
```

也可以指定其他输出目录：

```bash
python main.py --completed --out results
```

## 输出文件

| 文件 | 内容 |
| --- | --- |
| `outputs/logistic_regions.png` | 逻辑回归的二维分类区域 |
| `outputs/forest_regions.png` | 随机森林的二维分类区域 |
| `outputs/logistic_probabilities.png` | 逻辑回归的三个类别概率面板 |
| `outputs/forest_probabilities.png` | 随机森林的三个类别概率面板 |
| `outputs/boundary_3d.png` | 二分类模型的三维决策平面 |
| `outputs/probability_3d.png` | virginica 的三维预测概率分布 |
| `outputs/boundary_probability_overlay.png` | 决策平面与概率网格的叠加扩展 |

### 扩展结果预览

![三维决策平面与概率网格叠加](outputs/boundary_probability_overlay.png)

## 实验设置与结果

二维比较使用花瓣长度和花瓣宽度作为特征。
采用分层划分，训练集包含 105 个样本，验证集包含 45 个样本，
随机种子为 42。标准化器仅在训练集上拟合，
再用于转换训练集、验证集和网格输入。
随机森林包含 100 棵树，随机种子为 42。

| 模型 | 验证准确率 | 正确数量 |
| --- | --- | --- |
| 逻辑回归 | 91.11% | 41 / 45 |
| 随机森林 | 95.56% | 43 / 45 |

以上为本次固定数据划分下的运行结果，
不能据此断言随机森林在所有情况下都优于逻辑回归。

三维部分使用全部 100 个 versicolor 与 virginica 样本，
以萼片宽度、花瓣长度和花瓣宽度的原始厘米数据拟合逻辑回归。
该部分未设置独立验证集，用于展示已拟合模型的几何结构。

网格点是人为选取的模型输入，并非额外采集的真实花朵。

## 代码结构与实现说明

- `main.py`：沿用课程提供的数据处理和模型训练流程，
  增加概率检查及 Task 4 的绘图调用。
- `tasks.py`：实现二维分类区域、类别概率图、三维决策平面、
  三维概率图及叠加扩展。
- `requirements.txt`：项目运行所需的依赖及版本范围。
- `outputs/`：程序生成的实验图片。

本项目基于课程提供的学生版框架完成。
补全内容包括四个必做绘图函数、三维叠加扩展、
类别颜色与概率尺度设置，以及概率和决策平面的数值检查。

