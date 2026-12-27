# 快速上手

本页说明如何安装、运行第一个分析、打开 Jupyter 以及运行测试。所有命令都在 PowerShell 中、
在项目根目录下执行。

## 1. 安装

前提：Git、Python 3.11 或更新版本，以及 [uv](https://docs.astral.sh/uv/)。项目使用自己的虚拟环境
`.venv`，不会改动系统中的 Python。

```powershell
git clone https://github.com/Syo-Oh/financial-econometrics-toolkit.git
```

```powershell
cd financial-econometrics-toolkit
```

```powershell
uv sync --all-extras --group notebook
```

`uv sync` 按照 `uv.lock` 安装完全确定的版本，所以在另一台电脑上得到同样的环境。可选依赖：

| 选项 | 内容 | 用途 |
|---|---|---|
| `--extra did` | diff-diff (MIT) | Goodman-Bacon 分解、Callaway–Sant'Anna 估计量 |
| `--extra app` | Streamlit、python-docx、diff-diff | [网页工作台](workbench_zh.md)、导出 Word |
| `--extra rdd` | rdrobust、rddensity (GPL-3.0) | 断点回归 |
| `--all-extras` | 以上全部 | |
| `--group notebook` | JupyterLab | 笔记本 |

不安装可选依赖时，其余功能不受影响；调用相应函数会提示需要哪一条命令。

检查安装：

```powershell
uv run python -c "import fin_econometrics; print(fin_econometrics.__version__)"
```

第一次导入需要几秒钟，因为 statsmodels、linearmodels 和 arch 都较大。

### 激活环境（可选）

`uv run` 会自动使用项目环境，不需要激活。如果希望直接输入 `python`：

```powershell
.\.venv\Scripts\Activate.ps1
```

若 PowerShell 提示禁止运行脚本，继续使用 `uv run` 即可，不必修改系统的执行策略。
在 VS Code 或 PyCharm 中，把解释器设为 `.venv\Scripts\python.exe`。

## 2. 第一个分析

下面的数据是模拟的，真实系数已知，因此可以检查估计是否正确。

```python
from fin_econometrics.data.synthetic import corporate_panel
from fin_econometrics.panel import fixed_effects, pooled_ols
from fin_econometrics.reporting import regression_table

simulated = corporate_panel(n_firms=200, n_years=10, seed=1)
data = simulated.frame
print(simulated.truth)

ids = {"entity": "firm", "time": "year"}
formula = "investment ~ tobin_q + cash_flow"
models = {
    "Pooled OLS": pooled_ols(data, formula, **ids),
    "Two-way FE": fixed_effects(data, formula, time_effects=True, **ids),
}
print(regression_table(models, title="Investment and Tobin's Q"))
```

Q 的真实系数是 0.03。混合 OLS 明显高估，因为企业固有的投资机会同时提高 Q 和投资；
加入企业固定效应后估计值接近真值。

每个结果对象都有同样的接口：

```python
result = models["Two-way FE"]
print(result.summary())  # 完整输出，包括样本如何形成
print(result.coef_table())  # DataFrame：系数、标准误、p 值、置信区间
print(result.cov_description)  # 使用了哪一种标准误
native = result.native  # linearmodels 的原始结果，什么都没有隐藏
```

## 3. 使用自己的数据

```python
import pandas as pd

from fin_econometrics.data import load, validate

data.to_csv("my_panel.csv", index=False)  # 这里用模拟数据代替你的文件

dataset = load("my_panel.csv", description="我的企业面板")
report = validate(dataset.frame, entity="firm", time="year", required=["investment"])
print(report.to_frame())
```

`load` 支持 CSV、Excel (.xlsx)、Parquet 和 JSON 文件，并记录文件的校验和。Stata 等其他格式可先用
`pandas.read_stata` 读取，再用 `Dataset.from_frame` 包装。数据放在哪里，见
[data/README.md](../data/README.md)；真实数据不会进入 Git。
练习时可以使用自带的模拟文件 `data/sample/corporate_panel.csv`。

## 4. 运行示例

每个示例都可以单独运行，不需要网络，报告写入 `reports/`。

```powershell
uv run python examples/panel/corporate_investment.py
```

```powershell
uv run python examples/volatility/garch_workflow.py
```

```powershell
uv run python examples/time_series/epu_and_returns.py
```

```powershell
uv run python examples/causal/policy_evaluation.py
```

```powershell
uv run python examples/asset_pricing/factors_and_portfolios.py
```

其余示例在 `examples/data_management`、`examples/regression` 和 `examples/causal` 中。

## 5. Jupyter

```powershell
uv run --group notebook jupyter lab notebooks/quickstart_zh.ipynb
```

## 6. 测试与检查

```powershell
uv run pytest -n auto
```

一次运行全部检查（格式、类型、测试）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\check.ps1
```

这里的 `-ExecutionPolicy Bypass` 只对这一次运行有效，不会改变系统设置。

## 7. 更新依赖

```powershell
uv lock --upgrade
```

```powershell
uv sync --all-extras --group notebook
```

更新后务必重新运行测试：测试把结果与独立实现和手工计算对照，能发现上游软件包改变默认设置
造成的差异。确认无误后提交新的 `uv.lock`。需要回退时恢复旧的 `uv.lock` 再运行 `uv sync`。

## 8. 常见问题

**警告是不是说明出错了？** 不是。工具包用三类警告提醒你做判断：

| 警告 | 含义 |
|---|---|
| `DataHandlingWarning` | 有观测值被删除或移动，说明数量和原因 |
| `EstimationWarning` | 估计可以进行，但推断可能不可靠（例如聚类太少） |
| `IdentificationWarning` | 估计值可能不是你想要的因果效应（例如弱工具变量、分批处理的 TWFE） |

不希望自动删除缺失值时，传入 `missing="raise"`。

**图中的中文显示为方框？** Windows 上默认使用自带的 Microsoft YaHei。其他系统可以传入
`PlotStyle(chinese_fonts=["已安装的字体"])`。

不想写代码时可以使用[网页工作台](workbench_zh.md)。

下一步：[方法论总览](methodology_zh.md) 说明如何选择方法，[模块指南](modules/README.md) 逐一介绍
每种方法。
