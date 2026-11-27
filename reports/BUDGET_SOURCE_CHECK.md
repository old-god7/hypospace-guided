# 官方预算来源核对

2026-11-27。用户要求在扩展运行前确认 2M 是否属于官方推荐。本轮只核对来源，没有启动模型或新实验。

结论：**2M 是固定版本官方 Causal 命令行和评测函数的默认倍数，但不能称为论文／三个领域统一推荐，更不是已提供课程说明的强制要求。**

| 来源 | 可核实内容 | 准确表述 |
|---|---|---|
| [官方 Causal runner，固定 commit](https://github.com/CTT-Pavilion/_HypoSpace/blob/c69e9318577b34b5b896996571aefd4ba6053f58/causal/run_causal_benchmark.py) | CLI `--n-queries` 默认为 None；`--query-multiplier` 默认为 2.0；计算为 `max(1, int(n_gt * query_multiplier))` | 不覆盖参数时，该因果脚本按 2M 分配逻辑查询 |
| [官方 README，固定 commit](https://github.com/CTT-Pavilion/_HypoSpace/blob/c69e9318577b34b5b896996571aefd4ba6053f58/README.md) | 三个领域的命令示例均显式使用 `--query-multiplier 1.0` | 示例采用 M，覆盖了 Causal 的 2.0 默认值 |
| [作者论文公开版本 arXiv v3，第 3 节](https://arxiv.org/html/2510.15614v3#S3) | Sampling protocol 说明多数实验采用 N=合法假设数，并允许其他采样预算 | 论文多数实验为 M，不是统一 2M |
| 已提供的课程说明 | 开发 novel ML method，改善该 benchmark；没有给定每题预算 | 不能写成教师强制 2M |

本地已固定官方 commit `c69e9318577b34b5b896996571aefd4ba6053f58`：Causal CLI 对应原文件 934—938 行，预算计算为 617—621 行。其内部 `run_benchmark` 的默认倍数同为 2.0。3D 与 Boolean 的 CLI 默认倍数为 1.0，进一步说明不能把 Causal 默认泛化为全域统一要求。

本轮在线读取了固定官方源码、README 和作者 arXiv v3 正文；PMLR 页面提供的 PDF 下载地址未能被网页工具解析。因此论文预算事实明确归于作者公开 v3，不冒称已逐字核对 PMLR 最终 PDF。

后续对齐建议：若对齐论文公开协议，以 M 作为主报告点，2M 作为额外预算扩展；固定同一条轨迹可以同时读取达到 M 与 2M 时的覆盖。固定 32 次仍只属于已完成的开发筛选，不应称为官方默认设置。若方法有早停、无重试或逐 token 调用，分别记录允许的逻辑查询、实际完整候选、HTTP／模型前向和时间，不能只因预算倍数相同就声称整个 runner 已完全复现。

此前将 2M 简称为“官方推荐／官方标准”的说法不够准确，后续统一使用上述有范围的表述。已有实验的真实预算和分数不改写。
