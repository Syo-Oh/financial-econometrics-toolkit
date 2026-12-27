# 线性回归与稳健推断

## 解决什么问题

描述条件均值，并在识别假设成立时估计因果效应。它也是 DID、IV、固定效应等方法的基础。

## 经济直觉

想知道 Q 每提高 1，投资平均变化多少，同时保持现金流不变。回归用数据中现金流相近而 Q 不同的企业
作比较。这种比较是否"公平"，取决于这些企业在未观测的方面是否也相近。

## 数学形式

模型 $y = X\beta + \varepsilon$。OLS 选择使残差平方和最小的 $b$：

$$\min_b (y-Xb)'(y-Xb).$$

对 $b$ 求导并令其为零，得到正规方程 $X'(y-Xb)=0$，即残差与每个解释变量正交。若 $X'X$ 可逆，

$$\hat\beta=(X'X)^{-1}X'y.$$

把 $y=X\beta+\varepsilon$ 代入：

$$\hat\beta = \beta + (X'X)^{-1}X'\varepsilon.$$

第二项说明了两件事。它的期望为零需要**外生性** $E[\varepsilon|X]=0$；它的方差决定标准误：

$$V(\hat\beta|X) = (X'X)^{-1}\,X'\Omega X\,(X'X)^{-1},\qquad \Omega=V(\varepsilon|X).$$

标准误的不同类型只是对中间的 $X'\Omega X$ 作不同的假设：

| 类型 | 对误差的假设 | 中间项的估计 |
|---|---|---|
| conventional | 同方差、无相关，$\Omega=\sigma^2 I$ | $\hat\sigma^2X'X$ |
| HC1–HC3 | 异方差、无相关 (White, 1980) | $\sum_i \hat e_i^2x_ix_i'$，含小样本修正 |
| HAC | 异方差与序列相关 (Newey and West, 1987) | 加权的自协方差之和 |
| cluster | 组内任意相关 | $\sum_g X_g'\hat e_g\hat e_g'X_g$ |

## 识别假设

因果解释需要 $E[\varepsilon|X]=0$。它在以下情形失败：遗漏变量、反向因果、测量误差、样本选择。
遗漏变量 $w$ 的偏误为

$$\operatorname{plim}\hat\beta_x = \beta_x + \gamma\,\delta,$$

其中 $\gamma$ 是 $w$ 对 $y$ 的影响，$\delta$ 是 $w$ 对 $x$ 回归的系数。符号可以事先讨论，这在论文中很有用。

## 使用

```python
from fin_econometrics.data.synthetic import linear_data
from fin_econometrics.regression import compare_models, ols, wald_test
from fin_econometrics.reporting import regression_table

data = linear_data(1000, (1.0, 0.5, -0.8), n_clusters=50, seed=1).frame

robust = ols(data, "y ~ x1 + x2")  # 默认 HC1
clustered = ols(data, "y ~ x1 + x2", cluster="cluster")
print(regression_table({"HC1": robust, "Clustered": clustered}))
print(wald_test(clustered, "x1 = 0.5, x2 = -0.8"))
```

公式语法（patsy）：

| 写法 | 含义 |
|---|---|
| `C(industry)` | 行业虚拟变量 |
| `x1:x2` | 只有交互项 |
| `x1 * x2` | 主效应和交互项 |
| `I(x1**2)` | 平方项 |
| `np.log(size)` | 变换 |

**交互项。** 模型 $y=\beta_1x+\beta_2z+\beta_3xz+\varepsilon$ 中，$\beta_1$ 是 $z=0$ 时 $x$ 的效应，不是平均效应。
$z=0$ 没有意义时，先把 $z$ 减去均值。

**加权最小二乘 (WLS)。** `wls(data, formula, weights="w")` 最小化 $\sum_i w_i(y_i-x_i'b)^2$。两种情形需要它：每个
观测值是不同数量个体的均值（权重为个体数），或抽样概率不同（权重为其倒数）。即使权重来自方差模型，也应使用稳健
标准误，因为方差模型可能是错的。

```python
from fin_econometrics.regression import wls

weighted = wls(data.assign(group_size=1 + data.index % 5), "y ~ x1 + x2", weights="group_size")
print(weighted.coef_table().round(3))
```

## 诊断

```python
from fin_econometrics.diagnostics import influence, regression_diagnostics, variance_inflation

conventional = ols(data, "y ~ x1 + x2", cov_type="conventional")
print(regression_diagnostics(conventional)[["statistic", "pvalue"]])
print(variance_inflation(conventional))
print(influence(conventional).head())
```

| 检验 | 拒绝时意味着 | 做法 |
|---|---|---|
| Breusch–Pagan、White | 异方差 | 使用稳健标准误；系数不受影响 |
| RESET | 函数形式可能不对 | 考虑非线性项或对数 |
| Jarque–Bera | 残差非正态 | 大样本中不影响推断 |
| Breusch–Godfrey | 序列相关 | HAC 标准误，或改变动态设定 |
| 方差膨胀因子 | 解释变量高度相关 | 标准误已经反映了这一点，不要仅因此删除变量 |

每个检验也可以单独调用：`breusch_pagan`、`white`、`reset`、`breusch_godfrey`、`durbin_watson`、`ljung_box`、
`jarque_bera`。`newey_west_lags(n)` 给出 HAC 默认使用的滞后阶数 $\lfloor 4(n/100)^{2/9}\rfloor$。

除 Breusch–Godfrey 外，这些检验都假设观测值相互独立。上面的示例数据在组内相关，因此即使线性模型完全正确，
它们也会过度拒绝：模拟中名义水平 5% 的异方差检验拒绝率约为 20%–26%。

直接使用稳健标准误优于"先检验、再决定"：事前检验会使后续推断失真。

## 模型比较

```python
small = ols(data, "y ~ x1")
print(compare_models({"small": small, "large": robust}))
```

嵌套模型可以正式检验：

```python
from fin_econometrics.regression import f_test_nested, likelihood_ratio_test

print(f_test_nested(small, robust))  # 假设同方差
print(likelihood_ratio_test(small, robust))  # 假设误差正态且独立
print(wald_test(robust, "x2 = 0"))  # 使用模型的稳健协方差矩阵
```

误差异方差或聚类时，F 检验和似然比检验不正确，应使用 `wald_test`。

AIC、BIC 和调整 R² 只能比较**同一被解释变量、同一样本**的模型；函数会检查样本是否一致。
加入变量后 R² 提高，不说明模型更接近因果效应。

## 系数解释

| 模型 | $\beta$ 的含义 |
|---|---|
| $y$ 对 $x$ | $x$ 增加 1 单位，$y$ 变化 $\beta$ 单位 |
| $\ln y$ 对 $x$ | $x$ 增加 1 单位，$y$ 变化约 $100\beta$%（$\beta$ 较小时） |
| $\ln y$ 对 $\ln x$ | 弹性 |
| $y$ 对 $\ln x$ | $x$ 增加 1%，$y$ 变化约 $\beta/100$ 单位 |

## 常见错误

- 加入受处理影响的变量（"坏控制变量"），例如研究政策对投资的影响时控制政策之后的负债率。
- 用行业均值调整被解释变量来代替行业固定效应 (Gormley and Matsa, 2014)。
- 用滞后变量"解决"内生性。滞后一期并不使变量外生。
- 只报告显著的设定。

## 稳健性检验

不同的控制变量集合、标准误层级、缩尾方式、样本区间和变量定义。稳健性检验针对的是**具体的担忧**，
不是越多越好。

**文献：** `white1980`、`mackinnon1985`、`newey1987`、`cameron2015`、`abadie2023`、`gormley2014`、
`breusch1979`、`ramsey1969`。
