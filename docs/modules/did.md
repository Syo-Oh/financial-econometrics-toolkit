# 双重差分 (DID)

## 解决什么问题

政策在某一时点影响一部分企业。直接比较政策前后，会混入同期发生的其他变化；直接比较两组企业，会混入
它们原有的差异。DID 用两次差分同时消除二者。

## 经济直觉

某地区收紧排放标准后，当地企业投资下降 2%。同期未受影响地区的企业投资下降 0.5%，这反映了共同的
经济环境。政策的效应是二者之差：−1.5%。对照组的变化代替了处理组"如果没有政策"时的变化。

## 数学形式

$Y_{it}(1)$、$Y_{it}(0)$ 表示受到和未受到处理时的潜在结果。目标是处理组的平均处理效应

$$ATT=E[Y_{i,post}(1)-Y_{i,post}(0)\mid D_i=1].$$

$E[Y_{i,post}(0)|D_i=1]$ 不可观测。**平行趋势**假设

$$E[Y_{post}(0)-Y_{pre}(0)\mid D=1]=E[Y_{post}(0)-Y_{pre}(0)\mid D=0]$$

允许用对照组的变化代替它，于是

$$ATT=\big(E[Y_{post}|D{=}1]-E[Y_{pre}|D{=}1]\big)-\big(E[Y_{post}|D{=}0]-E[Y_{pre}|D{=}0]\big).$$

同一个量是下面回归中的 $\delta$：

$$y_{it}=\beta_0+\beta_1 Group_i+\beta_2 Post_t+\delta\,(Group_i\times Post_t)+\varepsilon_{it}.$$

## 识别假设

1. **平行趋势。** 关于不可观测的反事实，只能佐证，不能检验。它与函数形式有关：水平值平行时，对数值
   一般不平行。
2. **无预期。** 政策实施前企业没有提前反应。
3. **无溢出 (SUTVA)。** 对照组不受影响，例如没有生产转移到对照地区。

处理组与对照组的**水平**可以不同。

## 使用：一个处理时点

```python
from fin_econometrics.causal import did_two_by_two, event_study, twfe_did
from fin_econometrics.data.synthetic import did_data

data = did_data(200, 10, effect=1.0, seed=1).frame
ids = {"entity": "unit", "time": "period"}

data["post"] = (data["period"] >= 6).astype(int)
classical = did_two_by_two(data, "y", group="ever_treated", post="post", cluster="unit")
twfe = twfe_did(data, "y", "treated", **ids)
print(classical.params["did"], twfe.params["treated"])  # 平衡面板、同一时点：二者相等
```

## 事件研究与平行趋势

$$y_{it}=\alpha_i+\lambda_t+\sum_{k\neq-1}\delta_k\mathbf 1(t-g_i=k)+\varepsilon_{it}.$$

$\delta_k$ 是相对于处理前一期的差异。$k<0$ 的系数应接近零，$k\ge 0$ 的系数描述效应如何随时间变化。

```python
from fin_econometrics.visualization import plot_event_time

dynamic = event_study(data, "y", "first_treated", window=(-4, 4), **ids)
print(dynamic.estimates.round(3))
print(dynamic.pretrend_test())
figure = plot_event_time(dynamic.estimates, title="Event study")
```

处理前系数的联合检验未拒绝，**不能**证明平行趋势：

- 检验的功效常常不足，无法发现足以改变结论的趋势差异。
- 只在"通过检验"后才报告结果，会使估计产生额外偏误 (Roth, 2022)。

更好的做法是说明为什么平行趋势在经济上合理，并报告结论对偏离的敏感性 (Rambachan and Roth, 2023)。

## 分批处理：不要只用 TWFE

不同企业在不同时间受到处理时，TWFE 估计值是许多 2×2 比较的加权平均 (Goodman-Bacon, 2021)，其中一类以
**已经受到处理的企业作为对照**。如果它们的效应还在增长，增长部分会被当作共同趋势扣除，估计值偏小，甚至
符号相反。

```python
import warnings

from fin_econometrics.causal import bacon_decomposition, callaway_santanna
from fin_econometrics.utils import IdentificationWarning

simulated = did_data(300, 12, cohorts={5: 0.35, 9: 0.35}, effect=0.5, effect_growth=0.25, seed=5)
staggered = simulated.frame

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", IdentificationWarning)
    biased = twfe_did(staggered, "y", "treated", **ids)
print(caught[0].message)

decomposition = bacon_decomposition(staggered, "y", "first_treated", **ids)
print(decomposition.by_type.round(3))

robust = callaway_santanna(staggered, "y", "first_treated", **ids)
print("真值", round(simulated.truth["att"], 3))
print("TWFE", round(biased.params["treated"], 3), " CS", round(robust.overall["coef"], 3))
```

**Callaway and Sant'Anna (2021)** 对每一批 $g$ 和每一期 $t$ 分别估计

$$ATT(g,t)=E[Y_t-Y_{g-1}\mid G=g]-E[Y_t-Y_{g-1}\mid \text{尚未处理}],$$

再用非负权重加总。它允许效应在批次之间和时间上任意变化。`by_event_time` 给出按事件时间的效应，
`by_cohort` 给出按批次的效应；传入 `bootstrap=999` 得到同时置信带。

| 方法 | 状态 | 适用 |
|---|---|---|
| 2×2 DID、TWFE | 已实现 | 同一处理时点，或效应同质 |
| Callaway–Sant'Anna | 已实现（`did` 选项） | 分批处理 |
| Goodman-Bacon 分解 | 已实现（`did` 选项） | 诊断 TWFE，不是估计量 |
| Sun–Abraham、插补法 (Borusyak, Jaravel and Spiess, 2024) | 计划中 | 分批处理的替代方法 |
| 可逆处理 (de Chaisemartin and D'Haultfoeuille, 2020) | 未实现 | 函数会拒绝可逆处理的数据 |

数据只有 0/1 处理变量时，先求首次处理时间，并检查各批次的规模。处理后又退出的数据会报错。0 表示从未受到处理，
因此时期必须是正整数（例如年份）。日期需要先转换；`201501` 这样的月份代码也不行，因为相减得不到期数，可改用
`year * 12 + month`：

```python
from fin_econometrics.causal import describe_treatment, first_treatment_period

staggered["first"] = first_treatment_period(staggered, "treated", **ids)
print(describe_treatment(staggered, "first", **ids))
```

**样本开始前已受到处理的单位**没有处理前的数据。TWFE 仍把它们当作对照，若其效应还在变化，估计值就有偏，函数会给出
`IdentificationWarning`；事件研究和 Callaway–Sant'Anna 不使用它们；Bacon 分解把相应的比较单独列为
`treated vs always treated`，并计入 `forbidden_weight`。样本结束后才受到处理的单位则是有效的对照。

## 标准误

按处理分配的层级聚类。政策在省级实施，就按省聚类，即使数据是企业层面的。忽略序列相关会严重低估标准误
(Bertrand, Duflo and Mullainathan, 2004)。只有少数几个处理单位时，聚类标准误不可靠，可以使用随机化推断：

```python
from fin_econometrics.causal import permutation_test, placebo_timing_test

test = permutation_test(data, "y", "treated", repetitions=499, seed=1, **ids)
print("随机化推断 p =", test.pvalue)
placebo = placebo_timing_test(data, "y", "first_treated", shift=2, **ids)
print("提前两期的安慰剂效应：", placebo.coef_table().loc["placebo", ["coef", "pvalue"]].to_dict())
```

置换检验的原假设是"对任何单位都没有效应"，比"平均效应为零"更强，并假设处理在单位之间随机分配。

## 系数解释

$\delta$ 是处理组的平均效应，不是对全体企业的效应。处理组可能正是政策最能影响的企业。

## 常见错误

- 分批处理时只报告 TWFE。
- 控制受政策影响的变量。
- 把"处理前系数不显著"写成"平行趋势成立"。
- 对照组受到溢出影响。
- 用 $\ln(1+y)$ 处理大量零值 (Chen and Roth, 2024)。

## 稳健性检验

不同的对照组；`control_group="not_yet_treated"`；安慰剂时点与安慰剂结果；允许 `anticipation`；去掉个别
处理单位；不同的样本窗口。

完整示例：[policy_evaluation.py](../../examples/causal/policy_evaluation.py)。

**文献：** `card1994`（经典应用，需核实）、`bertrand2004`、`goodmanbacon2021`、`callaway2021`、`sun2021`、
`dechaisemartin2020`、`borusyak2024`、`roth2022`、`rambachan2023`；综述 `roth2023`；金融中的分批处理
`baker2022`。
