# 断点回归 (RDD)

## 解决什么问题

某些规则根据分数决定是否获得处理：信用评分超过阈值才能获得贷款，规模超过阈值才受监管。阈值两侧极近
的个体几乎相同，区别只在于是否受到处理。

## 经济直觉

得 60 分与 59 分的企业在能力上几乎没有差别，但只有前者获得补贴。比较它们之后的投资，相当于在断点附近
进行了一次随机实验。

## 数学形式

分数 $S_i$，断点 $c$，处理 $D_i=\mathbf 1(S_i\ge c)$。若 $E[Y(0)|S=s]$ 与 $E[Y(1)|S=s]$ 在 $c$ 处连续，

$$\tau=E[Y(1)-Y(0)\mid S=c]=\lim_{s\downarrow c}E[Y|S=s]-\lim_{s\uparrow c}E[Y|S=s].$$

两侧的极限用局部线性回归估计：只使用带宽 $h$ 内的观测值，离断点越近权重越大。

**模糊断点：** 越过断点只提高处理概率。效应是结果的跳跃除以处理概率的跳跃，等同于用"是否越过断点"作为
工具变量，解释为断点处服从者的效应。

## 识别假设

- 潜在结果的条件期望在断点处连续。
- 个体不能精确操纵分数。
- 同一断点没有同时触发其他政策。

## 使用

需要可选依赖：`uv sync --extra rdd`（GPL-3.0）。

```python
from fin_econometrics.causal import rdd
from fin_econometrics.data.synthetic import rdd_data
from fin_econometrics.visualization import plot_discontinuity

data = rdd_data(4000, effect=0.4, seed=2).frame
sharp = rdd(data, "y", "score", cutoff=0.0)
print(sharp.to_series().round(3))
figure = plot_discontinuity(data, "y", "score", 0.0, bandwidth=sharp.bandwidth[0])

partial = rdd_data(6000, effect=0.4, compliance=0.7, seed=3).frame
fuzzy = rdd(partial, "y", "score", treatment="treated")
print(fuzzy.estimate, (fuzzy.lower, fuzzy.upper))
```

## 推断

最优带宽在偏误与方差之间取舍，因此估计值含有不可忽略的偏误，普通置信区间过窄。结果中的区间和 p 值使用
稳健偏误修正方法 (Calonico, Cattaneo and Titiunik, 2014)，**不以点估计为中心**，这是正常的。

## 有效性检验

```python
from fin_econometrics.causal import (
    rdd_bandwidth_sensitivity,
    rdd_covariate_balance,
    rdd_density_test,
    rdd_donut,
    rdd_placebo_cutoffs,
)

print(rdd_density_test(data, "score"))
print(rdd_covariate_balance(data, ["covariate"], "score").round(3))
print(rdd_bandwidth_sensitivity(data, "y", "score").round(3))
print(rdd_placebo_cutoffs(data, "y", "score", cutoffs=[-0.5, 0.5]).round(3))
print(rdd_donut(data, "y", "score", radii=[0.0, 0.02]).round(3))
```

| 检验 | 发现的问题 |
|---|---|
| 密度检验 | 个体操纵分数以越过断点 |
| 协变量平衡 | 两侧个体不可比 |
| 带宽敏感性 | 结论取决于带宽 |
| 安慰剂断点 | 结果在没有政策的地方也有跳跃 |
| 甜甜圈 (donut) | 少数紧邻断点的个体决定了结论 |

## 系数解释

效应只适用于断点处的个体，不能推广到远离断点的个体。

## 常见错误

- 用全样本高阶多项式拟合，其结果不稳定且容易误导 (Gelman and Imbens, 2019)。
- 尝试多个带宽后只报告显著的一个。
- 分数为离散变量且取值很少时仍使用连续情形的方法。

完整示例：[regression_discontinuity.py](../../examples/causal/regression_discontinuity.py)。

**文献：** `hahn2001`、`mccrary2008`、`lee2010`、`calonico2014`、`gelman2019`、`cattaneo2020`。
