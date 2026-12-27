# Financial Econometrics Toolkit

面向金融与经济学研究的 Python 计量工具包。它在成熟的软件包（statsmodels、linearmodels、arch、rdrobust
等）之上提供一致的接口、明确的推断约定和可追溯的样本处理，并为研究生写了中文方法指南。

> *A modular Python toolkit for empirical research in financial economics. Documentation is in Chinese with
> English terminology; code, docstrings and messages are in English.*

## 功能

| 模块 | 内容 |
|---|---|
| `data` | 读入、检验、按日历的滞后、收益率、缩尾、来源与步骤记录、模拟数据 |
| `descriptive`、`visualization` | 汇总、分布、相关、论文图形 |
| `regression`、`diagnostics` | OLS/WLS，HC0–HC3、HAC、单向与双向聚类，诊断，模型比较 |
| `time_series` | 单位根、ARIMA、VAR、格兰杰、脉冲响应、协整、VECM、结构突变、预测评价 |
| `volatility` | ARCH、GARCH、EGARCH、GJR，滚动预测与评价 |
| `panel` | 混合、固定、随机、组间、一阶差分，Hausman、Mundlak |
| `causal` | DID、事件研究、Callaway–Sant'Anna、Bacon 分解、2SLS、弱工具变量稳健推断、金融事件研究、断点回归 |
| `asset_pricing` | CAPM 与多因子模型、GRS、Fama–MacBeth、两步法、组合排序、SMB/HML、绩效 |
| `reporting` | 回归表与报告，导出 LaTeX、Word、HTML、Markdown、CSV、Excel |
| `app` | 本机运行的网页工作台：上传数据、选择方法、导出结果，并记录每一个运行过的设定 |

尚未实现的方法见[路线图](docs/roadmap_zh.md)，软件包中没有占位代码。

## 安装

需要 Git 和 [uv](https://docs.astral.sh/uv/)。所有依赖安装在项目自己的 `.venv` 中。

```powershell
git clone https://github.com/Syo-Oh/financial-econometrics-toolkit.git
```

```powershell
cd financial-econometrics-toolkit
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

## 网页工作台

不想写代码时，双击项目文件夹中的 `start_app.cmd`，或运行：

```powershell
uv run --extra app python -m fin_econometrics.app
```

浏览器会打开一个只在本机运行的页面，可以上传 CSV 或 Excel，做描述统计、OLS、面板固定效应和双重差分，并导出 Word、
Excel 或 LaTeX。数据不会离开你的电脑。详见[网页工作台](docs/workbench_zh.md)。

## 一分钟示例

```python
from fin_econometrics.causal import callaway_santanna, twfe_did
from fin_econometrics.data.synthetic import did_data

# 分批实施的政策，效应随时间增长
simulated = did_data(300, 12, cohorts={5: 0.35, 9: 0.35}, effect=0.5, effect_growth=0.25, seed=5)
data, ids = simulated.frame, {"entity": "unit", "time": "period"}

twfe = twfe_did(data, "y", "treated", **ids)  # 发出 IdentificationWarning
robust = callaway_santanna(data, "y", "first_treated", **ids)

print("真实效应          ", round(simulated.truth["att"], 2))
print("TWFE              ", round(twfe.params["treated"], 2))
print("Callaway-Sant'Anna", round(robust.overall["coef"], 2))
```

TWFE 把已经受到处理的企业当作对照，因而低估效应。工具包会在这种情况下给出警告并说明替代方法。

## 文档

- [快速上手](docs/getting_started_zh.md)：安装、第一个分析、Jupyter、测试
- [网页工作台](docs/workbench_zh.md)：不写代码完成一次分析
- [方法论总览](docs/methodology_zh.md)：从研究问题到方法，标准误的选择
- [模块指南](docs/modules/README.md)：每种方法的直觉、数学、假设、代码和常见错误
- [架构](docs/architecture_zh.md)：设计决定、验证策略、如何增加新方法
- [路线图](docs/roadmap_zh.md)：计划与已知限制
- [文献](references/references.bib)：带 DOI 的条目已与 Crossref 核对

## 示例

| 示例 | 主题 |
|---|---|
| [corporate_investment.py](examples/panel/corporate_investment.py) | 不确定性与企业投资 |
| [garch_workflow.py](examples/volatility/garch_workflow.py) | 波动率建模与预测 |
| [epu_and_returns.py](examples/time_series/epu_and_returns.py) | EPU 与市场收益 |
| [policy_evaluation.py](examples/causal/policy_evaluation.py) | 分批政策的评估 |
| [factors_and_portfolios.py](examples/asset_pricing/factors_and_portfolios.py) | 因子模型与组合 |
| [其他](examples) | 数据准备、OLS 推断、IV、金融事件研究、断点回归 |

所有示例使用模拟数据，不需要网络或付费数据库。

## 检查

```powershell
powershell -ExecutionPolicy Bypass -File scripts\check.ps1
```

## 使用须知

软件不能替代研究设计。显著的系数不说明因果关系；每种方法的识别假设都写在指南和文档字符串中，需要研究者
自己论证。

## 许可

本项目使用 [MIT 许可证](LICENSE)。断点回归的可选依赖 rdrobust 与 rddensity 使用 GPL-3.0 许可，不包含在本仓库中；
如果要分发包含它们的软件，需要遵守 GPL。
