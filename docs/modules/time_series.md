# 时间序列

## 解决什么问题

收益率、利率、EPU 指数等变量按时间排列，今天的值依赖于过去。本模块处理三类问题：序列是否平稳、
如何预测、多个序列如何动态地相互作用。

## 平稳性

**直觉。** 平稳序列在冲击后回到均值；含单位根的序列（例如随机游走）中，冲击的影响是永久的。两个互不
相关的随机游走互相回归，往往得到很高的 R² 和"显著"的系数，这就是虚假回归。

**数学。** 对 $y_t=\rho y_{t-1}+u_t$ 两边减去 $y_{t-1}$，并加入滞后差分以吸收序列相关，得到 ADF 回归

$$\Delta y_t=\mu+\gamma y_{t-1}+\sum_{j=1}^{p}\phi_j\Delta y_{t-j}+e_t,\qquad H_0:\gamma=\rho-1=0.$$

原假设下 $y_{t-1}$ 不平稳，$\hat\gamma$ 的 t 统计量不服从 t 分布，需要专门的临界值 (Dickey and Fuller, 1979)。

| 检验 | 原假设 | 说明 |
|---|---|---|
| `adf`、`phillips_perron`、`dfgls` | 单位根 | DF-GLS 功效更高 |
| `kpss` | 平稳 | 序列持续性强时过度拒绝 |
| `zivot_andrews` | 单位根，无突变 | 备择假设允许一次突变 |

两类检验的原假设相反，结合使用更有信息：

```python
import numpy as np
import pandas as pd

from fin_econometrics.data.synthetic import var_data
from fin_econometrics.time_series import stationarity_summary

changes = var_data(400, ((0.4, 0.0), (-0.25, 0.1)), names=("d_epu", "ret"), seed=5).frame
levels = changes.cumsum().add_prefix("level_")
print(stationarity_summary(pd.concat([levels, changes], axis=1)).round(3))
```

`reading` 列中 `conflicting` 和 `uninformative` 是正常结果：检验无法区分单位根与非常持久的平稳序列。
经济学上的理由同样重要，例如利率不可能无限增长。

**确定性成分。** `trend="c"` 只含常数，`"ct"` 再加线性趋势。它决定备择假设：对有增长趋势的序列（例如对数 GDP）使用
`"c"`，会把趋势误认为单位根；对没有趋势的序列使用 `"ct"`，则降低功效。

**滞后阶数。** 滞后太少，残差有自相关，检验水平不正确；太多则功效下降。ADF 默认用 AIC 选择，也可以用 `lags` 指定
并检查结论是否改变。

**临界值**取决于确定性成分和样本量，结果对象会列出：

```python
from fin_econometrics.time_series import adf, kpss

print(adf(levels["level_ret"], trend="ct"))
print(kpss(changes["ret"]))
```

## ARIMA

ARIMA(p, d, q)：差分 d 次后服从 ARMA(p, q)。

$$\phi(L)(1-L)^d y_t = c+\theta(L)\varepsilon_t.$$

```python
from fin_econometrics.data.synthetic import arma_data
from fin_econometrics.time_series import correlogram, residual_diagnostics, select_arima

series = arma_data(600, ar=(0.6,), ma=(0.3,), seed=2).frame.iloc[:, 0]
print(correlogram(series, 5))
selection = select_arima(series, d=0, max_p=2, max_q=2, criterion="bic")
print(selection.table.head(3))
best = selection.best
print(residual_diagnostics(best))
print(best.forecast(5))
```

已知阶数时直接用 `fit_arima` 估计。季节项和外生变量分别由 `seasonal_order` 和 `exog` 指定，即 SARIMA 与 SARIMAX：

```python
from fin_econometrics.time_series import fit_arima

exog = pd.DataFrame({"x": np.random.default_rng(0).standard_normal(len(series))}, series.index)
sarimax = fit_arima(series, (1, 0, 1), seasonal_order=(1, 0, 0, 12), exog=exog)
print(sarimax.coef_table().round(3))
```

使用 `exog` 预测时必须提供它的未来值。如果这些值在预测时并不可知，"样本外"结果就是虚假的。

- d 由单位根检验和经济含义决定，不能用 AIC 比较不同的 d，因为被解释变量不同。
- 残差应当没有自相关。预测区间假设参数已知且误差正态，因此偏窄。
- 估计时序列先除以其变动的标准差，再把结果换算回原单位，因为优化器对很小的数（例如以小数表示的收益率变化）不可靠。
  只有 `result.native` 使用换算后的单位，倍数为 `result.scale`。

## 预测评价

样本内拟合好不说明预测好。用滚动的样本外预测，并与简单基准比较：

```python
from fin_econometrics.time_series import diebold_mariano, forecast_accuracy, rolling_arima_forecast

arma = rolling_arima_forecast(series, (1, 0, 1), initial=450, refit_every=25)
mean = rolling_arima_forecast(series, (0, 0, 0), initial=450, refit_every=25)
combined = arma.rename(columns={"forecast": "ARMA"}).assign(Mean=mean["forecast"])
print(forecast_accuracy(combined, models=["ARMA", "Mean"]))
errors = combined[["ARMA", "Mean"]].rsub(combined["actual"], axis=0)
print(diebold_mariano(errors["ARMA"] ** 2, errors["Mean"] ** 2))
```

Diebold–Mariano 检验比较两组预测的平均损失。两个模型互相嵌套且参数为估计值时，正态近似不成立
(Clark and McCracken, 2001)，此时 p 值只能作参考。

## VAR 与格兰杰因果

$$y_t=c+A_1y_{t-1}+\dots+A_py_{t-p}+u_t,\qquad V(u_t)=\Sigma.$$

**格兰杰因果** (Granger, 1969)：若 $x$ 的过去值有助于预测 $y$（在已使用 $y$ 的过去值之后），则称 $x$ 是
$y$ 的格兰杰原因。这是预测关系。股价可以"格兰杰引起"GDP，因为它反映预期，而不是因为它推动 GDP。

```python
from fin_econometrics.time_series import (
    fit_var,
    granger_causality,
    impulse_responses,
    var_diagnostics,
    variance_decomposition,
)

model = fit_var(changes, max_lags=6, criterion="bic")
print(model.lags, model.stable)
print(var_diagnostics(model)[["statistic", "pvalue"]])
print(granger_causality(model, "ret", "d_epu"))
```

F 检验只对平稳系统有效。变量含单位根时需要 Toda and Yamamoto (1995) 的方法（计划中）。

## 脉冲响应：识别来自假设

$u_t$ 的各分量同期相关，因此"EPU 冲击"没有唯一定义。Cholesky 分解 $\Sigma=PP'$ 把它写成
$u_t=P\varepsilon_t$，其中 $\varepsilon_t$ 互不相关。$P$ 是下三角矩阵，这等于假设：排在前面的变量在当期不受后面
变量的影响。

```python
from fin_econometrics.visualization import plot_impulse_responses

responses = impulse_responses(model, 10)
figure = plot_impulse_responses(responses)

swapped = fit_var(changes[["ret", "d_epu"]], lags=model.lags)
alternative = impulse_responses(swapped, 10)
print(variance_decomposition(model, 10).tail(4))
```

排序是经济学假设，数据无法检验。始终报告另一种排序的结果，并说明为什么采用基准排序。新闻类指数在当月
是否会对股价作出反应？如果会，"EPU 在前"就不成立。

## 协整

两个序列各自含单位根，但某个线性组合平稳，则它们协整，存在长期均衡关系，例如现货与期货价格。

$$\Delta y_t=\alpha(\beta'y_{t-1})+\sum_j\Gamma_j\Delta y_{t-j}+u_t.$$

$\beta$ 是长期关系，$\alpha$ 是偏离均衡后的调整速度。

```python
from fin_econometrics.data.synthetic import cointegrated_data
from fin_econometrics.time_series import engle_granger, fit_vecm, johansen

pair = cointegrated_data(800, beta=2.0, seed=1).frame
print(engle_granger(pair, pair.columns[0]))
ranks = johansen(pair, lags=1)
print(ranks.trace)
vecm = fit_vecm(pair, rank=1, lags=1)
print(vecm.beta, vecm.alpha, sep="\n")
```

存在协整时，对差分建立 VAR 遗漏了误差修正项，应使用 VECM。

## 结构突变

```python
from fin_econometrics.time_series import chow_test, cusum_test, sup_wald_test

frame = pd.DataFrame({"x": np.random.default_rng(0).standard_normal(300)})
shift = np.where(frame.index >= 180, 1.0, 0.0)
frame["y"] = 0.5 * frame["x"] + shift + np.random.default_rng(1).standard_normal(300)
print(chow_test(frame, "y ~ x", break_at=180))  # 突变点必须事先已知
print(sup_wald_test(frame, "y ~ x"))  # 突变点未知
```

看过图形之后再选择突变点，Chow 检验的 p 值就不再正确；此时使用 sup-Wald 检验 (Andrews, 1993)。

## 常见错误

- 对非平稳水平值直接回归或建立 VAR，然后使用普通的 t、F 检验。
- 把格兰杰因果写成因果效应。
- 不说明 Cholesky 排序的理由。
- 用全样本选择模型后再做"样本外"评价。
- 删除缺失月份后把剩余观测值当作连续的。

## 稳健性检验

不同滞后阶数、不同排序、分样本、加入其他宏观变量、用局部投影 (Jordà, 2005) 代替 VAR（计划中）。

完整示例：[epu_and_returns.py](../../examples/time_series/epu_and_returns.py)。

**文献：** `dickey1979`、`phillips1988`、`kwiatkowski1992`、`elliott1996`、`zivot1992`、`granger1969`、
`sims1980`、`engle1987`、`johansen1991`、`andrews1993`、`diebold1995`、`harvey1997`、`clark2001`、`toda1995`、
`jorda2005`；应用：`baker2016`、`bloom2009`、`brogaard2015`。
