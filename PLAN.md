# PLAN — learning-agency-lab-automated-essay-scoring-2

> 实习初试题目:在 aicodinggym 平台冲击该 MLE 竞赛的个人最高排名。
> 本文档是指挥后续工作的唯一计划来源,里程碑完成后逐项勾选。

## 任务背景(已核实)

- 原题 = Kaggle 2024「Learning Agency Lab - Automated Essay Scoring 2.0」。
  给定学生议论文文本,预测 1–6 分,指标为 **quadratic weighted kappa (QWK)**。
- 本地数据 = 原 Kaggle 训练集重新 90/10 切分:train 15,576 / test 1,731,ID 无重叠;
  `sample_submission.csv` 为随机占位符(无标签泄漏)。
- 文本平均 ~2073 字符(max 20,459),score 严重不平衡(6 分仅 135 条)。
- 原竞赛冠军技巧(公开知识,已核实):DeBERTa-v3 回归 + dropout=0、加 `\n`/双空格 token、
  two-stage 训练、pseudo/soft labeling、ordinal loss、MLM 域内预训练、多模型大集成、
  OOF 阈值优化。原竞赛难点是 test 与 train 分布漂移(CV↔LB 相关性差)。

## 环境选型

- **uv** 管理虚拟环境:项目内 `.venv`,依赖全部项目内,系统零污染。
- **torch ≥ 2.7 + CUDA 12.8 wheel**(RTX 5080 = Blackwell sm_120),通过 PyTorch cu128 索引安装。
- **Python 3.12**(uv 自管),兼容性最稳。
- 若 uv 不可用,备选 `python -m venv + pip --index-url cu128`。

## 目录结构

```
/home/eric/projects/aicodinggym/
├── PLAN.md                               # 本计划
├── README.md                             # 说明 + 复现步骤
├── pyproject.toml                        # 依赖 + uv 配置
├── uv.lock                               # 锁文件(提交)
├── .gitignore
├── .venv/                                # 虚拟环境(忽略)
├── data/ -> learning-agency-lab-automated-essay-scoring-2/data   # 符号链接(忽略)
├── src/aes2/                             # 代码包
│   ├── __init__.py
│   ├── config.py                         # 路径/超参集中管理
│   ├── data.py                           # 读数据、切分、预处理
│   ├── train.py                          # 训练主流程
│   ├── evaluate.py                       # QWK + 阈值优化
│   └── predict.py                        # 推理 → submission.csv
├── submissions/                          # 各版本预测文件(忽略)
└── learning-agency-lab-automated-essay-scoring-2/   # aicodinggym 问题目录(整个忽略,提交用)
```

## Git 管理

- workspace 根 `git init`(与 problem 目录内 `.git` 无关)。
- `.gitignore`:`*.csv`、`.venv/`、`data/`、`submissions/`、`learning-agency-lab-automated-essay-scoring-2/`、
  `__pycache__/`、模型权重。
- 每个里程碑一个 commit,祈使句 message;不提交密钥/日志。

## 里程碑

- [ ] **M0 环境骨架**:装 uv → `pyproject.toml`(torch cu128)→ 目录骨架 → git init + 首 commit;
  验收 `torch.cuda.is_available() == True`。
- [ ] **M1 基线跑通**:`src/` 实现 读数据→5-fold→deberta-v3-base 回归(MSE,dropout=0,`\n` token)
  → OOF QWK → 预测 test → `submissions/v1.csv`。
- [ ] **M2 首提基准**:`aicodinggym mle submit … -F submissions/v1.csv`,确认 `--workspace-dir` 解析,
  拿到平台分数与初始排名。
- [ ] **M3 迭代冲榜**(按已验证收益排序):① OOF 阈值优化 ② seed 平均 ③ ordinal loss
  ④ 数据新旧构成验证(Persuade 语料匹配)→ 决定是否 two-stage ⑤ base/large 集成。
- [ ] **M4 收尾**:选最高分版本次终提交 → 整理 README → commit → 报告排名。

## 待验证 / 风险

1. `mle submit` 默认在 `~/learning-agency-lab-automated-essay-scoring-2` 找问题目录,
   M2 需用 `--workspace-dir /home/eric/projects/aicodinggym` 或确认默认解析。
2. 本地 test「新旧数据」构成未知 → M3 用公开 Persuade 2.0 语料匹配(唯一需联网的外部数据)。
3. 16GB VRAM 上限:large 需 gradient checkpointing + batch≤4;v1 仅用 base。
