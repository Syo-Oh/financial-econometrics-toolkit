# 描述统计与图形

## 解决什么问题

在估计模型之前了解数据：分布是否厚尾、变量之间如何相关、差异来自个体之间还是个体之内。
描述统计还让读者判断样本是否具有代表性。

## 汇总与分布

```python
from fin_econometrics.data.synthetic import corporate_panel, garch_data
from fin_econometrics.descriptive import (
    correlation_matrix,
    distribution_analysis,
    format_correlations,
    return_analysis,
    summary_statistics,
)

panel = corporate_panel(200, 10, seed=1).frame
columns = ["investment", "tobin_q", "cash_flow"]
print(summary_statistics(panel, columns))

correlations, pvalues, counts = correlation_matrix(panel, columns)
print(format_correlations(correlations, pvalues))

returns = garch_data(2000, degrees_of_freedom=5, seed=1).frame["ret"]
print(distribution_analysis(returns))
print(return_analysis(returns, periods_per_year=252))
```

**解读：**

- 金融收益率的超额峰度通常为正（厚尾）。均值与标准差不足以描述尾部风险。
- 相关系数的显著性检验假设观测值独立。面板数据中 p 值偏小，只能作为描述。
- `spearman` 相关对极端值稳健；它与 `pearson` 差异很大时，应检查散点图。
- 年化波动率 $\sigma\sqrt{252}$ 假设收益没有序列相关。

按组、按期和滚动窗口汇总：

```python
from fin_econometrics.descriptive import (
    compare_groups,
    covariance_matrix,
    cross_sectional_summary,
    grouped_statistics,
    outlier_analysis,
    rolling_statistics,
)

print(grouped_statistics(panel, "industry", ["investment"]).head(3))
print(cross_sectional_summary(panel, "year", columns))  # 每年横截面统计量的时间平均
panel["high_q"] = panel["tobin_q"] > panel["tobin_q"].median()
print(compare_groups(panel, "high_q", ["investment"]))  # Welch t 检验
print(outlier_analysis(panel, columns, method="mad"))  # 极端值对均值和标准差的影响
print(covariance_matrix(panel, columns))
print(rolling_statistics(returns, 250).dropna().head(2))
```

`compare_groups` 假设观测值独立。面板数据中应改用以虚拟变量为解释变量、按个体聚类的回归。

面板变量的组内与组间变异见 `panel.variation`：如果一个变量几乎只有组间变异，固定效应估计必然
不精确。

## 图形

图形函数返回 matplotlib 的 `Figure`，可以继续修改。默认颜色经过色觉缺陷检验，字体大小适合论文。

```python
from fin_econometrics.visualization import (
    PlotStyle,
    plot_correlation_heatmap,
    plot_return_distribution,
    save_figure,
)

figure = plot_return_distribution(returns, title="Daily returns")
save_figure(figure, "figures/returns", formats=["pdf", "png"])

wide = PlotStyle(width=7.0, height=4.0)
figure = plot_correlation_heatmap(correlations, title="相关系数", style=wide)
save_figure(figure, "figures/correlations.png")
```

投稿时使用 PDF（矢量格式）。不提供双纵轴图：调整两个纵轴的刻度可以制造任何视觉上的相关。

| 函数 | 用途 |
|---|---|
| `plot_time_series` | 时间序列，可用 `shade` 标出衰退期等区间 |
| `plot_return_distribution`、`plot_qq`、`plot_histogram`、`plot_ecdf` | 分布 |
| `plot_scatter`、`plot_box`、`plot_correlation_heatmap` | 变量关系 |
| `plot_rolling_volatility` | 滚动波动率 |
| `plot_coefficients` | 系数与置信区间 |
| `plot_event_time` | 事件研究、异常收益 |
| `plot_forecast`、`plot_correlogram`、`plot_impulse_responses` | 时间序列模型 |
| `plot_discontinuity` | 断点回归 |

## 常见错误

- 只报告均值和标准差，不报告分位数和观测值个数。
- 用全样本的分布统计代替回归实际使用的样本。
- 把描述性的组间差异当作因果效应。
