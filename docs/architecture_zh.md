# 架构与设计决定

## 1. 设计目标

工具包把经过检验的计量软件包放在一致的接口之后。它不重新发明估计量，而是解决研究中反复出现的
问题：样本如何形成、用了哪一种标准误、识别假设是什么、结果如何进入表格。

原则：

1. **优先使用成熟的软件包。** 只有在没有可靠实现、或现有实现的约定不适用时才自己实现，并且
   必须与独立实现或手工计算对照。
2. **不隐藏任何东西。** 每个结果的 `native` 保存底层软件包的原始对象。
3. **不静默处理。** 删除观测值、样本外事件、收敛失败、弱工具变量都会发出警告或报错。
4. **错误要有用。** 错误信息说明原因和可行的做法，例如指出哪一个变量被固定效应吸收。
5. **不替研究者做决定。** 没有"自动选择最好的模型"的函数；检验结果附带其局限。

## 2. 目录与依赖方向

```text
src/fin_econometrics/
├── utils/           结果对象、公式与样本、时期、异常、实验记录（不依赖其他模块）
├── data/            读入、检验、变换、模拟数据
├── descriptive/     描述统计
├── diagnostics/     残差与设定检验
├── regression/      OLS、WLS、稳健推断、模型比较
├── time_series/     单位根、ARIMA、VAR、协整、结构突变、预测评价
├── volatility/      ARCH/GARCH/EGARCH/GJR 与预测评价
├── panel/           混合、固定、随机、组间、一阶差分
├── causal/          DID、IV、金融事件研究、RDD
├── asset_pricing/   因子数据、因子模型、组合排序、横截面回归
├── visualization/   论文级图形
├── reporting/       表格与报告（HTML、Markdown、LaTeX、Word、CSV、Excel）
└── app/             网页工作台（可选）；其他模块都不依赖它
```

依赖方向自上而下：`utils` ← `data` ← 估计模块 ← `causal`、`asset_pricing`。`visualization` 和
`reporting` 只依赖结果对象，不依赖具体的估计方法，因此新方法自动得到表格和图形支持。

顶层包不导入子模块，所以只使用面板模型时不会加载 GARCH 的依赖：
`from fin_econometrics.panel import fixed_effects`。

## 3. 核心对象

| 对象 | 作用 |
|---|---|
| `EstimationResult` | 系数、协方差矩阵、推断分布的自由度、拟合统计量、设定、样本说明、注释、`native` |
| `HypothesisTest` | 统计量、p 值，以及用文字写明的原假设和备择假设 |
| `SampleInfo` | 输入多少行、使用多少行、因为什么原因删除 |
| `ResearchTable` | 与格式无关的表格，可导出为六种格式 |
| `Dataset` | 数据、来源（含 SHA-256 校验和）和处理步骤 |
| `ExperimentRecord` | 随机种子、参数、软件版本和 Git 提交 |

标准误、t 值、p 值和置信区间都由系数与协方差矩阵计算，不分别存储，因此不可能互相矛盾。

所有基于公式的估计都经过 `utils.design.build_design`。它是形成样本的唯一途径：检查变量、报告缺失值、
拒绝无穷值、指出完全共线的变量。

## 4. 推断约定

| 情形 | 约定 | 原因 |
|---|---|---|
| OLS 默认 | HC1 | 同方差很少成立；与 Stata 的 `robust` 一致 |
| 面板默认 | 按个体聚类 | 短面板中只对异方差稳健的标准误不一致 (Stock and Watson, 2008) |
| 聚类的分布 | t(G − 1) | 与 Stata、fixest 一致 |
| 面板聚类的自由度 | reghdfe / fixest 约定 | 嵌套在聚类内的固定效应不计入参数个数 |
| 时间序列因子回归 | Newey–West | 残差可能序列相关 |
| Fama–MacBeth | Newey–West | 传统标准误假设各期斜率独立 |

`linearmodels` 默认的聚类修正与 reghdfe 不同：它把嵌套在聚类内的企业效应也计入参数个数。在模拟的双向固定
效应回归中，这使标准误在 12 年的面板中大约 4%，在 4 年的面板中大约 15%。工具包取
未修正的协方差矩阵，再乘以

$$\frac{G}{G-1}\cdot\frac{n-1}{n-K},\qquad K = k + 1 + \sum_{\text{未嵌套的效应}}(\text{水平数}-1),$$

测试确认结果与 pyfixest 一致。

## 5. 依赖及其理由

| 软件包 | 用途 | 许可 |
|---|---|---|
| numpy、pandas、scipy | 基础 | BSD |
| statsmodels (≥ 0.15) | OLS、ARIMA、VAR、协整、诊断 | BSD |
| linearmodels | 面板模型、IV/GMM | NCSA |
| arch | GARCH 类模型、单位根检验 | NCSA |
| patsy | 公式 | BSD |
| matplotlib | 图形 | PSF 类 |
| openpyxl、pyarrow | Excel、Parquet | MIT、Apache-2.0 |
| streamlit（可选） | 网页工作台 | Apache-2.0 |
| python-docx（可选） | 导出 Word | MIT |
| diff-diff（可选） | Bacon 分解、Callaway–Sant'Anna | MIT |
| rdrobust、rddensity（可选） | 断点回归，由方法提出者编写 | GPL-3.0 |

三点说明：

- **diff-diff 是年轻且变化快的软件包**，因此限制在 5.0 以下，并且测试用手工计算的 2×2 DID 验证它的
  估计值。
- **GPL-3.0 软件包设为可选。** 自己做研究时没有影响；如果要分发包含它们的软件，需要遵守 GPL。
- **Streamlit 要求 pyarrow 低于 27**，所以锁定文件中的 pyarrow 不是最新版本。

有意不采用的软件包：

| 软件包 | 原因 |
|---|---|
| scikit-learn | 目前没有功能需要它；机器学习扩展时再加入（见[路线图](roadmap_zh.md)） |
| seaborn、plotly | matplotlib 足以生成论文图形 |
| tabulate、jinja2 | 表格导出只需几十行代码，并且需要控制细节 |
| pyfixest | 只在开发环境中用于对照；它与 linearmodels 功能重复 |

## 6. 验证策略

测试不追求数量，每一类方法至少有一种独立证据：

| 方法 | 对照 |
|---|---|
| OLS 的 HC0–HC3、HAC、聚类标准误 | 矩阵公式手工计算；pyfixest |
| 固定效应 | LSDV；pyfixest（12 种固定效应与聚类的组合） |
| 随机效应 | 准离差 OLS |
| 聚类推断、BMP、Kolari–Pynnönen、AR、置换检验 | 蒙特卡洛检验水平 |
| 2SLS、有效 F 统计量 | pyfixest；二次方程闭式解（AR 置信集）；按定义计算的 Hansen J |
| TWFE、事件研究 | 均值之差；pyfixest |
| Callaway–Sant'Anna、Bacon 分解 | 手工 2×2 DID；加权和等于 TWFE |
| 断点回归 | 核加权最小二乘 |
| GARCH | 已知参数的模拟数据；手工递推的条件方差 |
| Fama–MacBeth、两步法 | linearmodels |
| GRS | 多元回归的精确 F 检验；p 值的均匀分布 |
| Johansen、Engle–Granger、ADF | 按定义计算；statsmodels 与 arch 互相对照 |

"对照通过"说明实现与公式一致，不说明方法适合你的数据。

### 网页工作台

- **页面不含计算。** `app/` 中读入数据（`datafile`）、估计（`analysis`）、导出（`export`）和记录（`runlog`）的模块
  不导入 Streamlit，可以单独测试；页面只负责选择和显示。
- **显示的代码就是执行的代码。** 每个设定先转换成一个函数名和一组参数，既用来调用，也用来生成页面上的 Python 代码。
  测试执行这段代码，并与页面的结果比较。
- **记录只追加。** 失败的运行也会写入，因为选择性报告的问题正是由不被提起的运行造成的。
- **消息在显示时翻译。** 工具包的消息仍是英文，`app/messages.py` 给出对应的中文；没有译文时显示原文，不会丢失。
  测试检查每条译文对应的英文消息仍然存在。

## 7. 如何增加一种新方法

以增加估计量 `my_estimator` 为例：

1. **确认需要它。** 现有软件包是否已有可靠实现？如果有，写一个薄的适配层。
2. **选择位置。** 按研究问题而不是按算法归类，例如 `src/fin_econometrics/causal/my_method.py`。
3. **使用 `build_design`** 形成样本，不要自己调用 `dropna()`。
4. **返回 `EstimationResult`**（或其子类），检验返回 `HypothesisTest`。表格和系数图立即可用。
5. **写文档字符串：** 公式、识别假设、参数、标准误的类型，以及方法何时不适用。
6. **写测试：** 已知数据生成过程、与独立实现或手工计算的对照、边界情形（缺失、共线、小样本）。
7. **导出名称：** 加入子模块的 `__init__.py`。
8. **写中文指南：** 在 `docs/modules/` 中按现有结构说明；文档中的 Python 代码会被测试执行。
9. **登记文献：** 加入 `references/references.bib` 并运行 `scripts/verify_references.py`。

最小的骨架：

```python
import numpy as np
import pandas as pd

from fin_econometrics.utils import EstimationResult
from fin_econometrics.utils.design import build_design


def median_regression(data: pd.DataFrame, formula: str) -> EstimationResult:
    """Median regression, as an example of wrapping an existing library."""
    from statsmodels.regression.quantile_regression import QuantReg

    design = build_design(data, formula, caller_depth=2)
    native = QuantReg(design.y, design.X).fit(q=0.5)
    return EstimationResult(
        estimator="Median regression",
        dependent=formula.split("~")[0].strip(),
        params=native.params.rename("coef"),
        cov=native.cov_params(),
        nobs=int(native.nobs),
        cov_description="robust (kernel density)",
        df_inference=float(native.df_resid),
        fit_stats={},
        spec={"formula": formula, "quantile": 0.5},
        sample=design.sample,
        native=native,
    )


rng = np.random.default_rng(0)
frame = pd.DataFrame({"x": rng.normal(size=500)})
frame["y"] = 1 + 2 * frame["x"] + rng.standard_t(3, 500)

from fin_econometrics.reporting import regression_table

print(regression_table({"Median": median_regression(frame, "y ~ x")}))
```

## 8. 已知限制

- 数据量以单机内存为限；百万行以上的高维固定效应应使用 pyfixest 或 reghdfe。
- 固定效应最多两维（个体与时间）；更多维度可以用 `C()` 加入虚拟变量。
- 双向聚类最多两维。聚类较少时只给出警告，尚未提供 wild cluster bootstrap。
- IV 没有内置固定效应吸收；弱工具变量检验限于一个内生变量。
- 完整列表和计划见[路线图](roadmap_zh.md)。
