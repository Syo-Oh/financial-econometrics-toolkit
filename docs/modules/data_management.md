# 数据管理

## 解决什么问题

实证结果的多数错误来自数据而不是模型：重复的企业–年份、单位不一致、错误的滞后、悄悄消失的
观测值。本模块使这些问题在估计之前显现，并记录从原始文件到分析样本的每一步。

## 数据的四个阶段

| 目录 | 内容 | 规则 |
|---|---|---|
| `data/raw` | 收到的原始文件 | 只读，手工放入，工具包拒绝写入 |
| `data/interim` | 中间结果 | 可随时重新生成 |
| `data/processed` | 清理后的数据 | 由代码生成 |
| `data/final` | 回归使用的样本 | 由代码生成 |

## 检验

```python
import numpy as np
import pandas as pd

from fin_econometrics.data import panel_structure, validate
from fin_econometrics.data.synthetic import corporate_panel

panel = corporate_panel(50, 8, missing_share=0.1, seed=1).frame
panel.loc[0, "tobin_q"] = np.nan

report = validate(
    panel, entity="firm", time="year", required=["investment", "tobin_q"], outlier_method="mad"
)
print(report.to_frame())
print(panel_structure(panel, "firm", "year").to_series())
```

`validate` 区分三个等级：`error`（重复的主键，或 `required` 中的变量有缺失）、`warning`（例如企业历史中的
年份空缺）和 `info`。
`report.raise_if_errors()` 在存在错误时停止程序，适合放在流程开头。

标记出的极端值不一定是错误。先查明原因，再决定修正、缩尾还是保留。

## 滞后必须按日历计算

面板中常有缺失年份。`groupby("firm").shift(1)` 取的是**上一行**，如果 2015 年缺失，2016 年的
"滞后值"实际上是 2014 年的。`panel_shift` 按时间匹配，此时返回缺失值：

```python
from fin_econometrics.data import panel_shift

gap = pd.DataFrame({"firm": ["A", "A", "A"], "year": [2013, 2014, 2016], "q": [1.0, 2.0, 4.0]})
by_calendar = panel_shift(gap, "q", entity="firm", time="year")
by_row = gap.groupby("firm")["q"].shift(1)
print(pd.concat([gap, by_calendar, by_row.rename("shift by row")], axis=1))
assert np.isnan(by_calendar.iloc[2, 0])
```

时间列可以是整数年份、`201501` 或 `20150131` 形式的整数、日期或 `Period`。文本日期按字母排序，没有日历含义
（`"2005M10"` 排在 `"2005M2"` 之前），因此会被拒绝。日期列默认以样本中的下一个日期为一期，适合交易日；月度数据
请指定 `frequency="M"`，这样整个样本都缺失的月份也不会被跳过。

`simple_returns`、`lag` 等按行计算的函数要求日期索引递增。数据供应商的文件常把最新日期放在最前面，此时会报错，
而不会悄悄算出反向的收益率。用 `load` 读取 `20240131` 这样的数字日期时必须给出 `date_format`。

## 收益率

简单收益 $R_t = P_t/P_{t-1}-1$ 可以在资产之间加权平均，对数收益 $r_t=\ln(P_t/P_{t-1})$ 可以在时间上
相加。组合收益必须用简单收益计算；多期累计使用对数收益更方便。

```python
from fin_econometrics.data import cumulative_returns, log_returns, simple_returns

prices = pd.Series([100.0, 110.0, 99.0], pd.bdate_range("2024-01-01", periods=3))
print(cumulative_returns(simple_returns(prices).dropna()).iloc[-1])  # -1%
print(np.exp(log_returns(prices).sum()) - 1)  # 同样是 -1%
```

## 函数一览

| 函数 | 用途与注意事项 |
|---|---|
| `missing_summary`、`find_duplicates`、`detect_outliers` | 只报告，不修改数据 |
| `check_time_index` | 日期是否有序、唯一、等频 |
| `excess_returns` | 减去**同频率**的无风险利率 |
| `percentage_change` | 分母取绝对值，因此基期为负时符号仍正确 |
| `lag`、`lead`、`first_difference` | 单一时间序列，按行移动 |
| `panel_shift`、`panel_difference` | 面板数据，按日历移动 |
| `rolling_mean`、`rolling_std` | 只使用过去的数据；窗口不足时为缺失值 |
| `annualize_return`、`annualize_volatility` | 几何平均年化；波动率乘以 $\sqrt{\text{每年期数}}$，假设无序列相关 |

## 缩尾与缺失值

`winsorize(values, 0.01, 0.99, by=...)` 把极端值替换为分位数。通常按年份缩尾，以免用未来的信息
决定过去的阈值。缩尾改变数据，因此应在论文中说明，并报告不缩尾的结果。不要对被解释变量为收益率的
资产定价检验随意缩尾，极端收益正是投资者承担的风险。

`handle_missing` 要求明确指定方法。向前填充假设变量在此期间不变；插值使用未来信息，不能用于
预测。

`log_transform` 遇到零或负值时报错。`log(1+x)` 不是无害的修正：系数取决于 x 的单位
(Chen and Roth, 2024)。

## 记录处理步骤

```python
from fin_econometrics.data import Dataset, DataStore, winsorize


def clean(frame, lower, upper):
    """每一步写成函数，参数会被记录。"""
    ratios = ["investment", "tobin_q", "cash_flow"]
    limits = {c: winsorize(frame[c], lower, upper, by=frame["year"]) for c in ratios}
    return frame.assign(**limits).dropna(subset=ratios)


dataset = Dataset.from_frame(panel, source="simulated").apply(clean, 0.01, 0.99)
print(dataset.history())

store = DataStore("data")
store.save(dataset, "final", "firms")
print(store.load("final", "firms").history())
```

读取时会核对校验和；如果文件在保存之后被手工修改，则报错。

## 常见错误

- 合并数据后没有检查行数，一对多合并产生重复观测。
- 用期末信息解释同期结果，例如用年报数据解释报告公布之前的收益。
- 只保留至今存续的公司（幸存者偏差）。
- 把百分数与小数混用。

完整流程见 [prepare_firm_data.py](../../examples/data_management/prepare_firm_data.py)。

**文献：** `chen2024`（含零值的对数变换）、`shumway1997`（退市收益缺失造成的偏差）。
