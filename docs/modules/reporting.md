# 表格与报告

## 解决什么问题

手工把数字从屏幕复制到论文是错误的常见来源，也使结果难以更新。表格应由代码生成。

## 回归表

所有估计方法的结果都可以放进同一张表，包括 OLS、固定效应、2SLS、DID 和 Fama–MacBeth。

```python
from fin_econometrics.data.synthetic import corporate_panel
from fin_econometrics.panel import fixed_effects, pooled_ols
from fin_econometrics.reporting import Report, regression_table, table_from_frame

data = corporate_panel(200, 10, seed=1).frame
ids = {"entity": "firm", "time": "year"}
formula = "investment ~ tobin_q + cash_flow"
table = regression_table(
    {
        "(1)": pooled_ols(data, formula, **ids),
        "(2)": fixed_effects(data, formula, time_effects=True, **ids),
    },
    labels={"tobin_q": "Tobin's Q", "cash_flow": "Cash flow"},
    drop=["Intercept"],
    extra_rows={"Firm and year effects": ["No", "Yes"]},
    title="Investment and Tobin's Q",
    label="tab:investment",
)
print(table)
```

表注自动说明标准误类型、显著性水平、删除的观测值以及估计时的警告。这些是读者判断结果所需的信息，
不要删除。`uncertainty="conf_int"` 显示置信区间，`stars=None` 不显示星号。

## 导出

```python
for suffix in ("tex", "docx", "html", "md", "csv", "xlsx"):
    table.save(f"tables/investment.{suffix}")
```

| 格式 | 说明 |
|---|---|
| `.tex` | 需要 `\usepackage{booktabs}`；中文还需要 `ctex` 和 XeLaTeX |
| `.docx` | 三线表，西文 Times New Roman、中文宋体；需要 `uv sync --extra app` |
| `.xlsx` | 数字保存为数值；带星号的系数和括号中的标准误是文本，因为标记属于单元格内容 |
| `.csv` | UTF-8（带 BOM），Excel 可正确显示中文 |
| `.html` | 可直接粘贴到 Word |

任何 DataFrame 都可以用 `table_from_frame` 转换，因此描述统计、诊断检验、预测和组合结果使用同样的格式。
整数按原样输出，因为它们可能是年份或证券代码；观测数等计数可用 `group_integers=True` 加上千位分隔符。

## 报告

```python
from fin_econometrics.visualization import plot_coefficients

report = Report("投资回归")
report.heading("主要结果")
report.text("数据为模拟数据。")
report.table(table)
report.table(table_from_frame(data[["investment", "tobin_q"]].describe(), title="Summary"))
figure = plot_coefficients(fixed_effects(data, formula, **ids))
report.figure(figure, "系数与 95% 置信区间")
report.save("report.html")  # 单个文件，图形已嵌入
report.save("report.md")
report.save("report.tex")
report.save("report.docx")
```

含中文的 `.tex` 报告用 XeLaTeX 编译。报告也可以存为 `.xlsx`：每张表一个工作表，文字在最后一个工作表中，不含图形。

## 常见错误

- 只报告星号，不讨论经济意义。
- 不同列使用不同样本而没有说明。
- 表中没有写明标准误类型和聚类层级。
