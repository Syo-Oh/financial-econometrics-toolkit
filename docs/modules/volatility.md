# 波动率模型

## 解决什么问题

收益率几乎不可预测，但它的波动幅度可以预测：大波动之后往往还是大波动。风险管理、期权定价和组合配置
都需要对未来方差的预测。

## 经济直觉

信息成批到达。金融危机期间每天都有重要消息，平静时期则没有。GARCH 用昨天的意外和昨天的方差来推断
今天处于哪一种状态。

## 数学形式

$$r_t=\mu+e_t,\qquad e_t=\sigma_t z_t,\qquad \sigma_t^2=\omega+\alpha e_{t-1}^2+\beta\sigma_{t-1}^2.$$

对两边取无条件期望，并设 $E[e_t^2]=\sigma^2$，得到

$$\sigma^2=\frac{\omega}{1-\alpha-\beta}.$$

$\alpha+\beta$ 是持续性，必须小于 1 才存在无条件方差。冲击的半衰期为 $\ln(0.5)/\ln(\alpha+\beta)$：持续性为 0.98 时约
34 天。

| 模型 | 方差方程 | 特点 |
|---|---|---|
| ARCH(p) | $\omega+\sum\alpha_ie_{t-i}^2$ | 需要很多滞后 |
| GARCH(1,1) | 见上 | 常用基准，难以超越 (Hansen and Lunde, 2005) |
| GJR | 增加 $\gamma e_{t-1}^2\mathbf 1(e_{t-1}<0)$ | 坏消息的影响更大（杠杆效应） |
| EGARCH | 对 $\ln\sigma_t^2$ 建模 | 方差自动为正，允许非对称 |

## 使用

```python
import numpy as np

from fin_econometrics.data.synthetic import garch_data
from fin_econometrics.diagnostics import arch_lm
from fin_econometrics.volatility import (
    VolatilitySpec,
    compare_volatility_models,
    fit_volatility,
    volatility_diagnostics,
)

returns = garch_data(2500, alpha=0.02, gamma=0.13, beta=0.90, degrees_of_freedom=6, seed=11)
returns = returns.frame["ret"]
print(arch_lm(returns - returns.mean(), 10))

specs = [
    VolatilitySpec("GARCH"),
    VolatilitySpec("GARCH", distribution="t"),
    VolatilitySpec("GJR", distribution="t"),
]
table, results = compare_volatility_models(returns, specs)
print(table.round(2))

model = results[table.index[0]]
print(model.summary())
print(model.persistence, model.half_life, model.unconditional_volatility)
```

收益率用小数输入。优化时内部乘以 100，因为方差约为 $10^{-4}$ 时优化器容易失败；报告的系数对应百分数收益，
波动率换算回原单位。

**标准误**使用 Bollerslev–Wooldridge 稳健形式：即使新息不是正态分布，只要均值和方差方程正确，正态似然
仍得到一致估计（拟极大似然）。

## 杠杆效应

`news_impact_curve` 给出今天的冲击如何影响明天的波动率 (Engle and Ng, 1993)。GARCH 的曲线左右对称；GJR 与 EGARCH 在负冲击
一侧更陡：

```python
from fin_econometrics.volatility import news_impact_curve

print(news_impact_curve(model, shocks=[-0.03, 0.0, 0.03]))
```

## 诊断

```python
print(volatility_diagnostics(model, lags=10))
```

标准化残差 $\hat z_t=e_t/\hat\sigma_t$ 应当没有自相关，平方后也没有。`sign_bias_test` 检查是否还有未被捕捉的非对称。

## 预测与评价

真实方差不可观测，只能用代理变量。平方收益率是无偏的，但噪声极大：即使模型完全正确，它对平方收益率的
R² 也很低 (Andersen and Bollerslev, 1998)。因此：

- 用 QLIKE 或 MSE 比较模型。这两种损失函数在代理变量有噪声时仍给出正确排序 (Patton, 2011)，MAE 不能。
- 用 Diebold–Mariano 检验判断差异是否显著。

```python
from fin_econometrics.volatility import evaluate_volatility_forecasts, rolling_volatility_forecast

forecasts = rolling_volatility_forecast(returns, specs[1:], initial=2000, refit_every=125)
evaluation = evaluate_volatility_forecasts(forecasts, benchmark=specs[1].name)
print(evaluation.drop(columns=["mse", "mae"]).round(4))
print(model.forecast(5))
```

`mincer_zarnowitz` 检验预测是否无偏（截距为 0、斜率为 1）；`volatility_loss` 返回逐期损失，可用于自己的检验。

多期预测会逐渐回到无条件方差；持续性越高，回归越慢。

## 常见错误

- 只看样本内的似然值，就声称模型预测更好。
- 持续性接近 1 时不检查结构突变：均值水平的变化会被误认为高持续性。
- 忽略未收敛的警告。`converged` 为假时不要使用结果。
- 把条件波动率当作可观测数据用于第二步回归，却不考虑它的估计误差。

## 稳健性检验

不同分布与滞后阶数、滚动窗口、分样本、已实现波动率作为代理变量（需要日内数据）。

完整示例：[garch_workflow.py](../../examples/volatility/garch_workflow.py)。

**文献：** `engle1982`、`bollerslev1986`、`nelson1991`、`glosten1993`、`engle1993`、`bollerslev1992`、
`andersen1998`、`hansen2005`、`patton2011`、`mincer1969`（需核实）。
