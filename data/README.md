# 数据目录

| 目录 | 内容 | 是否进入 Git |
|---|---|---|
| `raw/` | 原始文件，手工放入，之后不修改 | 否 |
| `interim/` | 中间结果 | 否 |
| `processed/` | 清理后的数据 | 否 |
| `final/` | 回归使用的样本 | 否 |
| `sample/` | 用于练习的小型**模拟**数据，不是真实企业 | 是 |

`.gitignore` 排除这些目录中的所有数据文件，因为数据通常受许可限制（例如 WRDS、Wind、CSMAR）。提交代码前
仍应检查 `git status`。

建议为每个原始文件记录：来源、下载日期、查询条件和许可。`fin_econometrics.data.load` 会计算 SHA-256
校验和，便于确认合作者使用同一份数据。

API 密钥不要写入代码，也不要放在此目录；使用环境变量。

项目自带的示例只使用 `fin_econometrics.data.synthetic` 生成的模拟数据，不需要下载任何内容。可免费手动下载的
公开数据包括 Kenneth French Data Library（因子收益，用 `read_french_csv` 读取）和 Economic Policy Uncertainty
网站（EPU 指数）；使用前请查看各自的条款并引用来源。
