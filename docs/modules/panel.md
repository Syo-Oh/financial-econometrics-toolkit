# 面板数据

## 解决什么问题

企业之间的差异（管理能力、文化、行业地位）往往既影响解释变量也影响结果，并且无法观测。如果这些
因素**不随时间变化**，同一企业在不同年份的数据可以消除它们。

## 经济直觉

高 Q 的企业投资更多，可能只是因为它们一直是好企业。固定效应不比较不同的企业，而是问：同一家企业在
Q 高于自身平均水平的年份，投资是否也高于自身平均水平？

## 数学形式

$$y_{it}=x_{it}'\beta+\alpha_i+\lambda_t+\varepsilon_{it}.$$

对每个企业取时间平均：$\bar y_i=\bar x_i'\beta+\alpha_i+\bar\varepsilon_i$（暂不考虑 $\lambda_t$）。两式相减，$\alpha_i$ 消失：

$$y_{it}-\bar y_i=(x_{it}-\bar x_i)'\beta+(\varepsilon_{it}-\bar\varepsilon_i).$$

对它做 OLS 就是组内估计量。双向固定效应同时去除年份均值；非平衡面板需要迭代，工具包自动处理。

各估计量使用不同的变异：

| 估计量 | 使用的变异 | 一致性需要 |
|---|---|---|
| 混合 OLS | 组内与组间 | $x_{it}$ 与 $\alpha_i$、$\varepsilon_{it}$ 都不相关 |
| 固定效应 | 组内 | 严格外生性 |
| 一阶差分 | 相邻两期的变化 | 与固定效应类似，略弱 |
| 随机效应 | 组内与组间的最优加权 | 严格外生性，且 $E[\alpha_i\mid x_i]=0$ |
| 组间 | 企业均值 | $E[\alpha_i\mid x_i]=0$ |

## 识别假设

**严格外生性：** $E[\varepsilon_{it}|x_{i1},\dots,x_{iT},\alpha_i]=0$。今天的冲击不能影响任何时期的解释变量。以下情形
违反它：

- 投资增加提高下一年的现金流（反馈）。
- 解释变量包含滞后的被解释变量。偏误的量级为 $1/T$ (Nickell, 1981)，短面板中不可忽略。
- 随时间变化的遗漏变量，例如企业更换管理层。

固定效应**不能**消除随时间变化的混淆因素。

## 使用

```python
from fin_econometrics.data.synthetic import corporate_panel
from fin_econometrics.panel import (
    first_difference,
    fixed_effects,
    mundlak_test,
    pooled_ols,
    random_effects,
    variation,
)
from fin_econometrics.reporting import regression_table

data = corporate_panel(300, 12, seed=1).frame
ids = {"entity": "firm", "time": "year"}
formula = "investment ~ tobin_q + cash_flow + epu_exposure"

print(variation(data, "firm", ["tobin_q", "cash_flow", "size"]))
models = {
    "Pooled": pooled_ols(data, formula, **ids),
    "RE": random_effects(data, formula, **ids),
    "FE": fixed_effects(data, formula, **ids),
    "Two-way": fixed_effects(data, formula, time_effects=True, **ids),
}
print(regression_table(models, drop=["Intercept"]))
```

## 被吸收的变量

个体效应吸收一切不随时间变化的变量，时间效应吸收一切对所有企业相同的变量。全国性的 EPU 指数就是
后者：加入年份效应后无法识别。工具包会指出被吸收的变量，而不是悄悄删除它：

```python
from fin_econometrics.utils import SpecificationError

try:
    fixed_effects(data, "investment ~ tobin_q + epu", time_effects=True, **ids)
except SpecificationError as error:
    print(error)
```

常见的解决办法是与企业层面的暴露程度交互，即上面的 `epu_exposure`。此时识别的是**相对效应**：
高暴露企业比低暴露企业多反应多少，而不是总效应。

## 标准误

同一企业的误差通常序列相关，因此默认按企业聚类。只对异方差稳健的标准误在短面板固定效应中不一致
(Stock and Watson, 2008)。共同冲击未被年份效应充分控制时，可用双向聚类
`cluster=["firm", "year"]`，但两个维度都需要足够多的类；只有 12 年时，年份维度的聚类并不可靠。

`cov_type="driscoll-kraay"` 允许截面相关与序列相关，需要较长的时间维度。

只出现一次的企业对斜率没有信息，却会使聚类标准误偏小 (Correia, 2015)，默认删除并报告数量。

## 固定效应还是随机效应？

随机效应假设 $\alpha_i$ 与解释变量不相关。在公司金融的观测数据中，这一假设很少可信。

```python
print(mundlak_test(data, formula, **ids))
```

```python
from fin_econometrics.panel import effects_f_test, hausman_test

simple = "investment ~ tobin_q + cash_flow"
fe = fixed_effects(data, simple, cov_type="conventional", **ids)
re = random_effects(data, simple, cov_type="conventional", **ids)
print(effects_f_test(fe))  # H0：所有企业效应相同，混合 OLS 即可
try:
    print(hausman_test(fe, re))
except SpecificationError as error:
    print(error)
```

此样本中统计量没有定义，因此函数给出原因而不是数字。

- **Hausman 检验** (Hausman, 1978) 比较两组估计。它假设误差独立同方差；在有限样本中方差之差可能不是
  正定的，此时统计量没有定义，函数会报错而不是返回无意义的数。
- **Mundlak 检验** (Mundlak, 1978) 把企业均值加入回归并检验其系数，允许聚类标准误，因此通常更合适。

**检验不是选择模型的自动规则。** 未拒绝可能只是功效不足；拒绝也不说明固定效应没有其他偏误。
选择应当首先基于经济学上的理由。

## 组间估计与组内变换

`between_ols` 用企业均值做横截面回归，反映长期差异，但保留了所有企业层面的混淆因素。`within_transform` 返回去除组
均值后的数据，便于作图或自己验证固定效应估计。

## 常见错误

- 用固定效应估计几乎不变的变量，得到非常大的标准误，然后解释为"没有效应"。
- 声称控制了固定效应就解决了内生性。
- 只比较 R²。`r2` 包含固定效应的解释力，`r2_within` 只反映解释变量。
- 在短面板中加入滞后被解释变量后直接使用固定效应。需要动态面板 GMM (Arellano and Bond, 1991)，
  见[路线图](../roadmap_zh.md)。

## 稳健性检验

```python
fd = first_difference(data, formula + " + C(year)", **ids)
print(fd.coef_table().loc[["tobin_q", "cash_flow"], ["coef", "std_error"]])
```

固定效应与一阶差分相差很大，说明严格外生性可能不成立，或者效应需要时间才能显现。其他检验：
平衡子样本、不同的聚类层级、加入行业–年份效应 `C(industry):C(year)`。

完整示例：[corporate_investment.py](../../examples/panel/corporate_investment.py)。

**文献：** `mundlak1978`、`hausman1978`、`nickell1981`、`arellano1991`、`stock2008`、`petersen2009`、
`driscoll1998`、`correia2015`（需核实）、`gormley2014`；应用：`gulen2016`、`julio2012`、`fazzari1988`、
`erickson2000`、`hassan2019`。
