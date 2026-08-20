# 实习初试结果报告 — Learning Agency Lab - Automated Essay Scoring 2.0

## 一、题目

aicodinggym 平台 MLE-bench 竞赛 `learning-agency-lab-automated-essay-scoring-2`(原 Kaggle 2024「Automated Essay Scoring 2.0」):给定学生议论文文本,预测其 1–6 分的整体得分,评测指标为 **quadratic weighted kappa (QWK)**。

本地数据:训练集 15,576 条 / 测试集 1,731 条(原 Kaggle 训练集重新 90/10 切分)。

## 二、最终成绩

| 版本 | 方案 | 平台 QWK |
|---|---|---|
| v1 | DeBERTa-v3-base 单 seed + 阈值优化 | 0.84185 |
| v2 | base 2-seed 集成 | 0.84576 |
| v3 | base 2-seed + large 集成 | 0.84785 |
| **v4(最终)** | **base 3-seed + large 集成** | **0.85085** |

最终提交文件:`submissions/final_submission.csv`(与 v4 相同)。

> 排名请以平台「Check Results」页为准(该页需登录,无法由脚本抓取)。参考:原 Kaggle 竞赛冠军(带 train/test 分布漂移)private LB 约 0.82,本方案在无漂移的随机 holdout 上取得 0.85085。

## 三、技术方案

**模型**:`microsoft/deberta-v3-base`(184M)与 `microsoft/deberta-v3-large`(435M),统一走分类头回归(`num_labels=1`,MSE loss)。

**关键技巧**(均有对应代码,非空谈):
1. **回归 + dropout=0**:连续值回归后取整/阈值化,关闭 dropout(回归任务下经验有效)。
2. **特殊 token**:tokenizer 显式加入 `\n` 与双空格 token(DeBERTa 默认忽略换行,段落结构对作文评分重要)。
3. **5 折分层交叉验证**:按 score 分层,固定切分 seed,使不同 seed 的 OOF 位置一致、可平均。
4. **QWK 阈值优化**:在 OOF 预测上拟合 5 个分数边界(Nelder-Mead),修正回归"均值回归、回避极端分"的偏差,提升约 +0.01。
5. **多模型集成**:base 3 seed + large 1 seed 共 4 个 5 折模型,预测值直接平均后再做阈值优化。

**遇到的问题与解决**:
- HF 仓库缺 `tokenizer.json` → 显式使用慢速 `DebertaV2Tokenizer`(补 `sentencepiece`)。
- 网络不稳 → 模型缓存后 `HF_HUB_OFFLINE=1` 离线加载。
- large 模型 16GB 显存放不下 → `bf16` + 非重入 gradient checkpointing。
- large 单 seed 偶发折退化(预测塌缩为常数)→ 增加 `--only-fold` 支持单折重训修复。

## 四、复现方法

```bash
# 环境
uv sync                          # 建 .venv 并安装依赖(torch cu128)

# 训练(各 tag 独立,可并行/串行)
uv run python -m aes2.train --tag s42 --seed 42
uv run python -m aes2.train --tag s43 --seed 43
uv run python -m aes2.train --tag s44 --seed 44
uv run python -m aes2.train --tag large --model microsoft/deberta-v3-large \
    --bf16 --grad-ckpt --batch 8 --epochs 2 --seed 42

# 集成 + 阈值优化 + 生成提交文件
uv run python -m aes2.predict --tags s42,s43,s44,large --out final_submission.csv

# 提交
aicodinggym mle submit learning-agency-lab-automated-essay-scoring-2 \
    -F submissions/final_submission.csv --workspace-dir /home/eric/projects/aicodinggym
```

## 五、仓库结构

```
aicodinggym/
├── PLAN.md / README.md / RESULT.md   # 计划 / 说明 / 本报告
├── pyproject.toml / uv.lock          # 依赖(uv 管理)
├── src/aes2/
│   ├── config.py   data.py   evaluate.py   train.py   predict.py
├── submissions/final_submission.csv  # 最终提交文件
└── models/                           # 训练产物(OOF/test 预测、fold 权重,不入库)
```
