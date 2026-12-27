# 资产定价

## 解决什么问题

为什么有的资产平均收益更高？可能的答案是：它们承担了更多投资者不愿承担的风险。本模块检验因子模型能否
解释平均收益，以及企业特征能否预测横截面收益。

## 经济直觉

投资者关心的不是单个股票的波动，而是它在坏时期的表现。在市场下跌时跌得更多的股票必须提供更高的平均
收益，才有人愿意持有。beta 衡量这种共同变动。

## 数学形式

无套利意味着存在随机贴现因子 $m$，使超额收益满足 $E[mR^e]=0$。若 $m=a-b'f$ 对因子线性，整理得到 beta 定价：

$$E[R^e_i]=\beta_i'\lambda,$$

其中 $\beta_i$ 是时间序列回归的斜率，$\lambda$ 是因子的风险溢价。CAPM 是只有市场因子的情形。

若因子本身是可交易的超额收益，则 $\lambda=E[f]$，模型的含义可以用时间序列回归的截距检验：

$$R^e_{it}=\alpha_i+\beta_i'f_t+\varepsilon_{it},\qquad H_0:\alpha_i=0\ \ \forall i.$$

## 因子数据准备

准备与估计分开。最常见的错误都在这里：百分数与小数混用、没有减去无风险利率、月份没有对齐。

从 Kenneth French 数据库手动下载 CSV 后，用 `read_french_csv` 读取：它找到月度数据块、把百分数转换为小数、
把缺失代码 −99.99 替换为缺失值。标题表明是企业数量或规模的数据块不会除以 100。

```python
import pandas as pd

from fin_econometrics.asset_pricing import align_returns, factor_regression, grs_test
from fin_econometrics.data.synthetic import factor_model_returns

excess, factors, truth = factor_model_returns(720, 25, premia=(0.006, 0.003, 0.005), seed=3)
raw = excess + 0.002  # 模拟尚未减去无风险利率的收益
returns, factors = align_returns(raw, factors.assign(RF=0.002), risk_free="RF")
```

月末交易日与日历月末不一致时，传入 `frequency="M"`。

## CAPM、多因子模型与 GRS 检验

```python
capm = factor_regression(returns, factors["MKT"])
three = factor_regression(returns, factors)
print(three.table().head(3).round(3))
print(grs_test(capm))
print(grs_test(three))
```

GRS 检验 (Gibbons, Ross and Shanken, 1989) 检验所有 alpha 同时为零。它等价于问：加入测试资产后，能否得到比
因子组合更高的夏普比率？逐个检验 25 个 alpha 会遇到多重检验问题。

**解释。** alpha 显著说明模型没有完全解释收益。它可能来自错误定价，也可能来自遗漏的风险因子，回归无法
区分（联合假设问题）。

## 组合排序

按上一期特征把股票分组，比较各组随后的收益。它不假设线性关系，也容易理解。

```python
from fin_econometrics.asset_pricing import sort_portfolios
from fin_econometrics.data.synthetic import stock_panel

stocks = stock_panel(300, 120, seed=4)
panel = {"returns": "ret_excess", "entity": "stock", "time": "date"}
sort = sort_portfolios(
    stocks.frame,
    signal="book_to_market",
    signal_lag=0,
    quantiles=5,
    weight="market_equity",
    breakpoint_filter="exchange == 'NYSE'",
    **panel,
)
print(sort.summary().round(4))
```

`sort_portfolios` 由三个可以单独使用的步骤组成：`assign_portfolios` 分组，`portfolio_returns` 计算组合收益，
`average_returns` 检验平均收益；传入因子时还给出 alpha。

三个必须明确的选择：

1. **信号何时已知。** `signal_lag` 默认为 1，用上一期的信号。示例数据的特征已经滞后，因此设为 0。年报数据通常
   至少滞后六个月。使用未来信息的排序会得到惊人而虚假的结果。
2. **权重。** 等权重使小股票影响很大，而它们难以交易。同时报告市值加权的结果。
3. **断点。** NYSE 断点避免大量小盘股决定分组。`breakpoint_filter` 在信号所在的时期求值，因此 `"price > 1"`
   这样的条件不含未来信息。

有信号但在收益期没有记录的股票会触发警告：它们可能已经退市，遗漏退市收益会高估组合收益 (Shumway, 1997)。

`double_sort` 做双重排序，`size_value_factors` 用 2×3 排序构造 SMB 和 HML。

## Fama–MacBeth 回归

每一期做一次横截面回归，再对斜率取时间平均 (Fama and MacBeth, 1973)：

$$R_{it}=\gamma_{0t}+\gamma_t'x_{i,t-1}+\eta_{it},\qquad \hat\gamma=\frac1T\sum_t\hat\gamma_t,\qquad
\widehat{V}(\hat\gamma)=\frac1T\widehat{V}_{LR}(\hat\gamma_t).$$

标准误来自斜率在时间上的波动，因此自动包含同一时期股票之间的相关。

```python
from fin_econometrics.asset_pricing import fama_macbeth
from fin_econometrics.reporting import regression_table

models = {
    "(1)": fama_macbeth(stocks.frame, "ret_excess ~ book_to_market", time="date"),
    "(2)": fama_macbeth(stocks.frame, "ret_excess ~ book_to_market + log_size", time="date"),
}
print(regression_table(models, decimals=4))
```

每个斜率都是一个零成本组合的收益，所以平均斜率可以解释为：特征每增加一单位，平均每期收益增加多少。

## 非可交易因子：两步法

EPU 创新或气候新闻不是收益率，截距没有定价误差的含义。先估计 beta，再用平均收益对 beta 做横截面回归：

```python
from fin_econometrics.asset_pricing import two_pass_regression

pricing = two_pass_regression(returns, factors)
print(pricing.premia.round(4))
print(pricing.test)
```

beta 是估计值，因此标准误需要 Shanken (1992) 修正。若因子与资产几乎不相关，风险溢价无法识别，t 统计量却
可能很大 (Kan and Zhang, 1999)；务必检查 `pricing.betas`。

## 绩效

```python
from fin_econometrics.asset_pricing import performance_summary

print(performance_summary(sort.returns[["High-Low"]]).round(3))
```

`drawdowns` 返回每一期相对历史最高点的损失。夏普比率本身有估计误差 (Lo, 2002)：十年月度数据的年化标准误约为 0.3。

## 常见错误

- 前视偏差与幸存者偏差；忽略退市收益 (Shumway, 1997)。
- 尝试许多信号后只报告成功的。单个 t 值超过 2 远远不够 (Harvey, Liu and Zhu, 2016)；许多异象在市值加权后
  消失 (Hou, Xue and Zhang, 2020)，发表后减弱 (McLean and Pontiff, 2016)。
- 忽略交易成本与换手率。
- 把已实现平均收益当作预期收益。样本短时差别很大，气候金融研究尤其如此。

## 稳健性检验

等权与市值加权、不同断点、剔除微型股、不同因子模型、分样本、发表前后。

完整示例：[factors_and_portfolios.py](../../examples/asset_pricing/factors_and_portfolios.py)。

**文献：** `sharpe1964`、`lintner1965`、`fama1973`、`gibbons1989`、`shanken1992`、`fama1993`、
`jegadeesh1993`、`carhart1997`、`shumway1997`、`kan1999`、`lo2002`、`lewellen2010`、`fama2015`、`mclean2016`、
`harvey2016`、`hou2020`、`gu2020`；政策不确定性与气候：`pastor2012`、`pastor2013`、`brogaard2015`、
`bolton2021`、`engle2020`、`giglio2021`、`hong2020`、`sautner2023`。
