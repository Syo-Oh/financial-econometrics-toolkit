"""Chinese versions of the toolkit's English messages, for display in the app.

The run log keeps the original text. A message without a translation is shown as it is, so
nothing is lost when the toolkit gains a new one.
"""

from __future__ import annotations

import re

_FEW = "聚类稳健标准误很可能偏小，显著性会被高估"
_STAGGERED = "如果各批次或各时期的效应不同，估计有偏（{0}）。请与 Callaway–Sant'Anna 的结果比较"

# Pattern and translation; groups fill the placeholders.
_TRANSLATIONS: tuple[tuple[str, str], ...] = (
    # Data handling
    (r"dropped (\d+) of (\d+) rows have missing values \((.*)\)", "{1} 行中有 {0} 行因缺失值没有进入估计（{2}）"),
    (r"removed (\d+) singleton rows", "删除了 {0} 行只出现一次的个体或时期：它们不提供组内信息，却会使标准误偏小"),
    (r"excluded (\d+) always-treated units \((\d+) rows\).*", "排除了 {0} 个从样本第一期就受到处理的个体（{1} 行）：它们没有处理前的时期"),
    (r"(\d+) always-treated units are not used", "没有使用 {0} 个从样本第一期就受到处理的个体"),
    (r"Unbalanced panel detected.*", "面板不平衡：每个效应只用在基期和当期都有观测的个体计算"),
    # Estimation and identification
    (r"only (\d+) clusters:.*", "只有 {0} 个聚类：" + _FEW),
    (r"the regressors fit the dependent variable perfectly.*", "解释变量完全拟合了被解释变量，标准误和检验没有意义。请检查是否把同一个变量放在了等式两边"),
    (r"the joint F test is not available:.*", "没有给出联合 F 检验：系数的协方差矩阵是奇异的，常见原因是聚类数少于解释变量个数"),
    (r"the estimated covariance is not positive semi-definite: no standard errors for (.*?)\. This happens.*", "{0} 没有标准误：双向聚类的聚类数太少时协方差矩阵不是半正定的，请只按一个变量聚类"),
    (r"heteroskedasticity-robust errors are inconsistent for fixed effects.*", "时期较少时，只对异方差稳健的标准误在固定效应模型中不一致（Stock and Watson, 2008），建议改用聚类标准误"),
    (r"Driscoll-Kraay errors rely on many periods; there are (\d+)", "Driscoll–Kraay 标准误依赖较多的时期，而这里只有 {0} 期，请谨慎使用"),
    (r"treatment starts at different dates:.*\((.*?)\).*", "处理时间不同：双向固定效应会把已经受到处理的个体当作对照。" + _STAGGERED),
    (r"treatment is staggered:.*\((.*?)\).*", "处理分批开始：各期系数会混入其他时期的效应。" + _STAGGERED),
    (r"(\d+) units are treated in every period.*", "有 {0} 个个体在所有时期都受到处理，并被当作对照：如果它们的效应仍在变化，估计有偏，可以考虑排除"),
    (r"event times beyond (-?\d+) and (-?\d+) are pooled.*", "第 {0} 期以前和第 {1} 期以后的观测合并到两端，两端的系数不宜单独解释"),
    (r"causal interpretation requires parallel trends.*", "作因果解释需要平行趋势、没有预期效应、没有溢出效应"),
    (r"requires parallel trends and no anticipation", "需要平行趋势，并且没有预期效应"),
    (r"control group: never treated units", "对照组：从未受到处理的个体"),
    (r"control group: not yet treated units", "对照组：尚未受到处理的个体"),
    (r"standard errors: analytic, clustered by (.*)", "标准误：解析公式，按 {0} 聚类"),
    # Findings of the data check
    (r"(\d+) rows share their values on \['?(.*?)'?, '?(.*?)'?\]", "有 {0} 行的 {1}—{2} 组合重复：面板中每个个体每期只能有一行"),
    (r"'(.*)' has (\d+) infinite values", "{0} 有 {1} 个无穷大的值，常见原因是对 0 取对数或除以 0"),
    (r"'(.*)' is constant", "{0} 只有一个取值，不能作为解释变量"),
    (r"unbalanced: (\d+) observations for (\d+) entities x (\d+) periods", "非平衡面板：{1} 个个体、{2} 个时期，共 {0} 行"),
    (r"(\d+) gaps inside entity histories", "个体的时间序列中间共缺 {0} 期：取滞后或差分时要按日历而不是按行"),
    (r"(\d+) entities are observed only once", "有 {0} 个个体只出现一次，固定效应估计不会使用它们"),
    # Errors
    (r"perfect collinearity: \[(.*?)\] are linear.*", "完全共线：{0} 可以由其他解释变量线性表示，请去掉其中一个"),
    (r"regressors are identically zero in the sample: \[(.*?)\]", "这些解释变量在样本中全部为 0：{0}"),
    (r"the fixed effects in \[(.*?)\] absorb \[(.*?)\].*", "{1} 被固定效应（{0}）完全吸收：个体效应吸收不随时间变化的变量，时间效应吸收所有个体共同的变量"),
    (r"no complete observations for .*", "没有一行同时具备所有选中的变量，请检查缺失值"),
    (r"infinite values in \[?(.*?)\]?\. A common cause.*", "{0} 含有无穷大的值，常见原因是对 0 取对数。请先决定如何处理这些行"),
    (r"(\d+) observations cannot identify (\d+) coefficients.*", "{0} 个观测值不足以估计 {1} 个系数，请减少变量或扩大样本"),
    (r"(\d+) repeated \((.*?), (.*?)\) pairs.*", "有 {0} 行的 {1}—{2} 组合重复：面板中每个个体每期只能有一行"),
    (r"repeated \((.*?), (.*?)\) pairs", "{0}—{1} 组合有重复：面板中每个个体每期只能有一行"),
    (r"a panel needs at least two periods", "面板至少需要两个时期"),
    (r"every group is observed only once.*", "每个个体都只出现一次，固定效应会吸收全部信息"),
    (r"'(.*)' must be numeric or datetime, got .*", "时间变量 {0} 是文本。请在“数据”页面的“时间换算”中选择年、季度或月"),
    (r"'(.*)' must be an integer period, because.*", "这种方法需要整数期数。请在“数据”页面把 {0} 换算成年、季度或月"),
    (r"'(.*)' must be an integer period counter.*", "这种方法需要整数期数。请在“数据”页面把 {0} 换算成年、季度或月"),
    (r"'(.*)' holds codes such as (\d+).*", "{0} 是 {1} 这样的日期代码，相减不等于期数。请在“数据”页面把它换算成年、季度或月"),
    (r"'(.*)' must be positive, because.*", "{0} 必须是正整数，因为 0 用来表示从未受到处理"),
    (r"'(.*)' must contain only 0 and 1, found.*", "{0} 只能包含 0 和 1"),
    (r"'(.*)' does not vary", "{0} 在样本中没有变化"),
    (r"all four combinations of group and post must be observed", "处理组与对照组在政策前后都必须有观测值"),
    (r"treatment and identifiers must be complete", "处理变量、个体或时间变量有缺失值，请先补全或删除这些行"),
    (r"some units leave treatment.*", "有个体在受到处理后又退出。这里的方法假设处理一旦开始就持续；可逆的处理需要其他方法（de Chaisemartin and D'Haultfoeuille, 2020）"),
    (r"no never-treated units: leads.*", "没有从未受到处理的个体，事件研究回归无法区分事件时间与双向固定效应"),
    (r"no never-treated units; use.*", "没有从未受到处理的个体，请把对照组改为“尚未受到处理的个体”"),
    (r"no unit switches into treatment during the sample", "样本期内没有个体开始受到处理"),
    (r"the reference period (-?\d+) is never observed", "没有个体在事件时间 {0}（基准期）有观测值"),
    (r"need window\[0\] <= reference.*", "窗口必须包含处理前至少一期和处理当期"),
    (r"no residual degrees of freedom left for clustered inference", "聚类数太少，没有剩余自由度可用于推断"),
    (r"at most two cluster dimensions are supported", "最多按两个变量聚类"),
    (r"cannot cluster on a constant variable: \[(.*?)\]", "聚类变量 {0} 只有一个取值"),
    (r"the dependent variable must be one numeric column.*", "被解释变量必须是数字"),
    (r"no pre-treatment coefficients besides the reference", "除基准期外没有处理前的系数，无法检验处理前趋势"),
    (r"the covariance matrix of the restrictions is singular.*", "聚类数少于要检验的系数个数，无法做联合检验"),
    (r"this method needs the optional package (\S+); run: (.*)", "这种方法需要可选软件包 {0}，请在项目文件夹运行：{1}"),
    (r"Word output needs the optional package (\S+); run: (.*)", "导出 Word 需要软件包 {0}，请在项目文件夹运行：{1}"),
)  # fmt: skip


def in_chinese(message: str) -> str:
    """Return the Chinese version of a toolkit message, or the message itself."""
    text = message.strip().rstrip(".")
    for pattern, translation in _TRANSLATIONS:
        found = re.fullmatch(pattern, text, flags=re.S)
        if found:
            return translation.format(*(group.replace("'", "") for group in found.groups()))
    return message
