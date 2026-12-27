# 工具变量 (IV)

## 解决什么问题

解释变量与误差项相关（遗漏变量、反向因果、测量误差）时，OLS 不一致，增加样本也没有帮助。工具变量
只使用解释变量中由外生因素推动的那部分变化。

## 经济直觉

想知道负债对投资的影响，但前景好的企业既借得多也投得多。如果某项法规改变了部分企业的借款能力，而与
投资机会无关，就可以只看由法规引起的负债变化，以及投资如何随之变化。

## 数学形式

$$y=x\beta+w'\gamma+u,\qquad x=z'\pi+w'\delta+v,\qquad \operatorname{Cov}(x,u)\neq0.$$

只有一个工具变量且没有控制变量时，对第一式两边与 $z$ 求协方差。因为 $\operatorname{Cov}(z,u)=0$，

$$\operatorname{Cov}(z,y)=\beta\operatorname{Cov}(z,x)\;\Rightarrow\;
\beta=\frac{\operatorname{Cov}(z,y)}{\operatorname{Cov}(z,x)}=\frac{\text{简化式}}{\text{第一阶段}}.$$

一般情形使用 2SLS：先用 $z,w$ 预测 $x$，再用预测值回归。**不要手工分两步做**，第二步的标准误不正确。

## 识别假设

1. **相关性：** $\pi\neq0$。可以检验。
2. **外生性：** $z$ 在给定控制变量后与 $u$ 不相关。
3. **排他性：** $z$ 只通过 $x$ 影响 $y$。

后两条不能用数据证明，需要制度背景和经济学论证。效应因个体而异时，还需要单调性，此时 2SLS 估计的是
**服从者**（因工具变量而改变 $x$ 的个体）的平均效应 LATE (Imbens and Angrist, 1994)。不同工具变量对应不同的
服从者，因此估计值可以不同。

## 使用

```python
from fin_econometrics.causal import (
    anderson_rubin,
    endogeneity_test,
    first_stage_summary,
    iv_2sls,
    overidentification_test,
    weak_instrument_test,
)
from fin_econometrics.data.synthetic import iv_data
from fin_econometrics.regression import ols
from fin_econometrics.reporting import regression_table

data = iv_data(1500, beta=0.5, seed=2).frame
result = iv_2sls(data, "y ~ control", endogenous="x", instruments=["z1", "z2"])
table = {
    "OLS": ols(data, "y ~ x + control"),
    "First stage": result.first_stage["x"],
    "2SLS": result,
}
print(regression_table(table, title="真实效应为 0.5"))
```

公式只包含外生控制变量；内生变量和工具变量单独给出，避免写错位置。

## 弱工具变量

第一阶段很弱时，2SLS 偏向 OLS，t 检验严重过度拒绝，即使样本很大也是如此
(Bound, Jaeger and Baker, 1995)。

```python
print(first_stage_summary(result))
print(weak_instrument_test(result))
print(anderson_rubin(result))
```

- **有效 F 统计量** (Montiel Olea and Pflueger, 2013) 在异方差和聚类下有效。只有一个工具变量时，允许
  10% 偏误的临界值为 23.1，远高于流行的"F > 10"。
- **Anderson–Rubin 置信集** (Anderson and Rubin, 1949) 无论工具变量强弱都有正确的覆盖率，应始终报告。
  工具变量很弱时它可能无界，这如实反映了数据没有提供多少信息。
- 不要根据 F 值筛选设定后再报告通常的 t 检验，这会引入新的偏误 (Andrews, Stock and Sun, 2019)。

```python
import warnings

from fin_econometrics.utils import IdentificationWarning

weak = iv_data(400, first_stage=(0.12,), endogeneity=0.9, seed=8).frame
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", IdentificationWarning)
    fragile = iv_2sls(weak, "y ~ control", endogenous="x", instruments="z1")
print(caught[0].message)
print("普通置信区间:", fragile.conf_int().loc["x"].round(2).tolist())
print(anderson_rubin(fragile))
```

## 其他检验

```python
print(overidentification_test(result))  # 同方差时为 Sargan，否则为 Hansen J
print(endogeneity_test(result))
```

- **过度识别检验**只能发现不同工具变量给出不同答案。若它们以相同方式无效，检验没有功效。
- **内生性检验**以工具变量有效且足够强为前提。未拒绝不能证明可以使用 OLS。

## 系数解释

2SLS 估计值大于 OLS 时，不要立即解释为"消除了向下的偏误"。也可能是服从者的效应更大、工具变量违反
排他性，或弱工具变量使结果不稳定。

## 常见错误

- 用滞后的内生变量作工具变量，却不讨论误差的序列相关。
- 用行业均值或同地区其他企业的均值作工具变量：共同冲击使其违反外生性。
- 手工两阶段。
- 第一阶段遗漏第二阶段中的控制变量。
- 只报告第二阶段。

## 稳健性检验

报告简化式（$y$ 对 $z$）；分别使用每个工具变量；在 $z$ 不应影响 $x$ 的样本中检验 $z$ 与 $y$ 是否相关；
Anderson–Rubin 置信集。

完整示例：[instrumental_variables.py](../../examples/causal/instrumental_variables.py)。

**文献：** `anderson1949`、`sargan1958`、`hansen1982`、`imbens1994`、`bound1995`、`staiger1997`、
`montielolea2013`、`andrews2019`、`lee2022`；应用：`angrist1991`。
