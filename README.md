# aes2 — Automated Essay Scoring 2.0

实习初试:aicodinggym 平台 `learning-agency-lab-automated-essay-scoring-2`。
预测学生议论文的 1–6 分,指标 quadratic weighted kappa (QWK)。

计划见 [PLAN.md](PLAN.md)。

## 环境

```bash
uv sync                                   # 建 .venv 并安装依赖(torch cu128)
```

## 复现

```bash
uv run python -m aes2.train              # M1: 训练 + OOF 评估
uv run python -m aes2.predict            # M1: 生成 submissions/v1.csv
```

## 提交

```bash
aicodinggym mle submit learning-agency-lab-automated-essay-scoring-2 \
  -F submissions/v1.csv --workspace-dir /home/eric/projects/aicodinggym
```
