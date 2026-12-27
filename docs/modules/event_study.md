# 金融事件研究

> 这里指公告等事件附近的**异常收益**，与 DID 中的"事件研究回归"不同，后者见[双重差分](did.md)。

## 解决什么问题

市场如何评价一项消息，例如并购公告、盈利公布或气候政策？如果市场有效，消息的价值会立即反映在股价中，
短窗口的异常收益就是对其价值影响的估计。

## 经济直觉

某企业公告当天股价上涨 3%，而市场上涨 1%。若该股票的 beta 为 1，约 2% 是正常市场变动以外的部分。
把许多企业的异常收益平均，个别企业的偶然波动相互抵消。

## 数学形式

以事件日为 0。在事件之前的估计窗口中估计正常收益模型，例如市场模型

$$R_{i\tau}=\alpha_i+\beta_iR_{m\tau}+\varepsilon_{i\tau}.$$

异常收益与累计异常收益：

$$AR_{i\tau}=R_{i\tau}-\hat\alpha_i-\hat\beta_iR_{m\tau},\qquad
CAR_i(\tau_1,\tau_2)=\sum_{\tau=\tau_1}^{\tau_2}AR_{i\tau}.$$

$\hat\alpha,\hat\beta$ 的估计误差使事件窗口内异常收益的方差大于残差方差，标准化时应当计入：

$$V(AR_i)=\hat\sigma_i^2\big[I+X_\tau(X'X)^{-1}X_\tau'\big].$$

## 识别假设

- 事件未被预期。否则公告前股价已经反应，公告日的异常收益低估影响。
- 窗口内没有其他重要消息。
- 正常收益模型合适。对短窗口影响很小，对长窗口影响很大 (Kothari and Warner, 2007)。

## 使用

```python
from fin_econometrics.causal import abnormal_returns
from fin_econometrics.data.synthetic import event_study_returns
from fin_econometrics.visualization import plot_event_time

returns, market, events, truth = event_study_returns(80, 500, event_volatility=2.0, seed=6)
print(returns.shape, events.head(3), truth, sep="\n")

result = abnormal_returns(
    returns, events, market=market, event_window=(-10, 10), estimation_window=(-250, -21)
)
print(result.test_table([(-1, 1), (0, 0), (2, 10)]).round(4))
print(result.car((-1, 1)).describe())
figure = plot_event_time(result.average(cumulative=True), reference_period=None, title="CAAR")
```

`returns` 是日期 × 企业的宽表，`events` 含 `firm` 和 `date` 两列。非交易日的事件移到下一个交易日。无法使用的
事件列在 `result.excluded` 中并说明原因。公告的**时刻**会被忽略：收盘后发布的消息应由你把日期改为下一天。

结果保留 `events` 的索引，因此可以直接与企业特征合并，做 CAR 的横截面回归：

```python
import numpy as np

from fin_econometrics.regression import ols

deals = events.assign(size=np.random.default_rng(0).normal(size=len(events)))
deals["car"] = result.car((-1, 1))
print(ols(deals, "car ~ size").coef_table().round(4))
```

正常收益模型：`"market"`（默认）、`"market_adjusted"`、`"mean"`、`"factor"`（传入 `factors`）。

## 显著性检验的选择

| 方法 | 允许 | 问题 |
|---|---|---|
| `cross_section` | 事件引起的方差变化 | 噪声大的股票权重过高 |
| `patell` | 各股票方差不同 | 事件提高方差时过度拒绝 |
| `bmp` | 二者都允许 | 假设事件相互独立 |
| `kolari_pynnonen` | 再加上事件日重合引起的截面相关 | 需要估计相关系数 |
| `rank` | 非正态、极端值 | 检验的是位置移动而不是均值 |

事件几乎总会提高方差，因此默认使用 BMP。**所有企业的事件日相同**时（例如一项全国性政策），异常收益彼此
相关，其他检验会严重过度拒绝；测试中，名义水平 5% 的 BMP 检验拒绝率超过 20%。此时使用
`kolari_pynnonen`。

## 系数解释

CAR 是对股东价值的影响，不是对全社会的影响。1.5% 乘以市值得到以货币衡量的影响。窗口 [2, 10] 没有显著的
CAR 与市场迅速反应一致；存在漂移则需要检验是否来自模型设定。

## 常见错误

- 把数月或数年的 CAR 当作短窗口方法使用。
- 估计窗口与事件窗口重叠。
- 事件日取为数据库录入日期，而不是市场得知消息的日期。
- 只保留有完整数据的企业而不报告排除数量。

## 稳健性检验

不同窗口、不同正常收益模型、不同估计窗口长度、排除同期有其他公告的事件、把事件日随机移动作安慰剂。

完整示例：[earnings_event_study.py](../../examples/causal/earnings_event_study.py)。

**文献：** `fama1969`、`patell1976`、`brown1985`、`corrado1989`、`boehmer1991`、`cowan1992`、`kothari2007`、
`kolari2010`、`mackinlay1997`（需核实）。
