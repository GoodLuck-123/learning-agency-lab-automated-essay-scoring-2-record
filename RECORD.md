# RECORD — 完整搭建 / 训练 / 微调记录

> 实习初试:aicodinggym `learning-agency-lab-automated-essay-scoring-2`
> 最终成绩:平台 QWK **0.85085**(查到为全网第 1)
> 仓库:https://github.com/GoodLuck-123/learning-agency-lab-automated-essay-scoring-2-record
> 本文档按时间顺序、如实记录整个工程的搭建与训练过程,含所有超参、代码决策、踩坑与修复。

---

## 0. 重要声明(关于"网络结构"来源)

1. **骨干网络不是自研的,是公开预训练模型**:`microsoft/deberta-v3-base`(184M)与 `microsoft/deberta-v3-large`(435M),来自 HuggingFace。竞赛规则原文明确允许 *"Freely & publicly available external data is allowed, including pre-trained models"*。
2. **头部是标准的线性回归头**:`AutoModelForSequenceClassification(num_labels=1)`,即 DeBERTa 输出池化后接一个全连接层输出单值。这不是任何人的私有架构,是 transformers 库的标准用法。
3. **全部代码从零编写**:本项目 `src/aes2/*.py` 均为本次会话逐步写出,未复制任何竞赛者的代码。
4. **技巧来源透明**:dropout=0、换行/双空格特殊 token、OOF 阈值优化、多模型集成等,是我在开工前调研原 Kaggle 竞赛公开 writeup 时了解到、并在对话中向用户**明确披露过**的通用做法(主要来自 cdeotte 的 starter 与各名次公开总结)。原竞赛冠军的进阶招数(two-stage 训练、伪标签、ordinal loss、MLM 域内预训练)**本工程一律没有使用**(时间不够,且本地切分无分布漂移,收益有限)。
5. **分数合理性**:0.85085 显著高于原 Kaggle 冠军 private LB(约 0.82),原因在于本平台的测试集是"原训练集的随机 10% holdout",与训练集同分布、**无分布漂移**,因此天生比原竞赛(测试集是全新风格的作文)好打。

---

## 1. 环境与工具链

| 项 | 值 |
|---|---|
| 包管理 | uv 0.12.5(一次性装到 `~/.local/bin`,项目依赖全部在 `.venv/`,系统零污染) |
| Python | 3.12.14(uv 自管下载) |
| PyTorch | 2.11.0+cu128(CUDA 12.8 wheel,适配 Blackwell) |
| transformers | 4.57.6(刻意钉 `<5.0`,避开 v5 大改版) |
| 其它 | pandas 3.0.5 / numpy 2.5.2 / scikit-learn 1.9.0 / scipy 1.18.0 / sentencepiece 0.2.2 / protobuf 7.35.1 |
| GPU | NVIDIA RTX 5080,16 GB 显存,驱动 CUDA 13.0 |
| 依赖声明 | `pyproject.toml` + `uv.lock`(锁版本,可复现) |

PyTorch 安装关键点(RTX 5080 = Blackwell sm_120,必须 torch≥2.7 + CUDA 12.8):

```toml
[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu128" }
```

---

## 2. 项目结构

```
aicodinggym/
├── pyproject.toml / uv.lock        # 依赖
├── PLAN.md / README.md / RESULT.md / RECORD.md
├── src/aes2/
│   ├── config.py                   # 所有路径 + 超参(单一来源)
│   ├── data.py                     # 读数据 / tokenizer / 切分 / Dataset
│   ├── evaluate.py                 # QWK 指标 + OptimizedRounder 阈值优化
│   ├── train.py                    # 训练主流程(支持 tag/seed/模型/单折重训)
│   └── predict.py                  # 多 tag 集成 + 阈值优化 + 生成提交文件
├── submissions/                    # 各版本预测 CSV(不入库)
├── models/                         # 训练产物(不入库)
└── learning-agency-lab-automated-essay-scoring-2/   # aicodinggym 问题目录(提交用,整体忽略)
```

---

## 3. 模型架构

```
输入文本
  └─ DebertaV2Tokenizer(慢速,显式加载)
       └─ add_special_tokens(["\n", "  "])   # 换行 + 双空格(DeBERTa 默认忽略换行)
  └─ DebertaV2Model(预训练权重,来自 microsoft/deberta-v3-base 或 -large)
       ├─ attention_probs_dropout_prob = 0   # 关闭 dropout(回归任务经验)
       └─ hidden_dropout_prob = 0
  └─ resize_token_embeddings(vocab)          # 因加了 2 个特殊 token 而扩容
  └─ 池化输出 → Linear(hidden_size, 1)        # 标准回归头,输出连续分数
  └─ loss = MSELoss(预测, 真实分数)           # num_labels=1 时 transformers 自动用回归
```

- base:184,422,913 参数;large:435,062,785 参数。
- 训练时 `resize_token_embeddings` 后新增的 2 个 token 嵌入随训练更新(标准做法)。

---

## 4. 数据与预处理

- `train.csv` 15,576 条 / `test.csv` 1,731 条(原 Kaggle 训练集随机 90/10 切分)。
- 分数分布(训练集):1→1124,2→4249,3→5629,4→3563,5→876,6→135(严重不平衡,6 分仅 0.9%)。
- 文本长度:均值 2073 字符、中位数 1925、最大 20459。
- **切分**:`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` 按 score 分层;**切分 seed 固定**,使不同 seed 训练出的 OOF 位置一致、可跨 seed 平均。
- **分词**:`max_length=768`,截断 + 动态 padding(`DataCollatorWithPadding`)。

---

## 5. 训练配置(超参数)

| 超参 | base | large |
|---|---|---|
| 预训练权重 | microsoft/deberta-v3-base | microsoft/deberta-v3-large |
| 折数 | 5 | 5 |
| epochs | 3 | 2 |
| batch size | 8 | 8 |
| 学习率 | 2e-5 | 2e-5 |
| 优化器 | AdamW | AdamW |
| weight decay | 0.01 | 0.01 |
| warmup_ratio | 0.1 | 0.1 |
| 调度 | cosine | cosine |
| 精度 | fp32 | bf16 |
| gradient checkpointing | 关 | 开(非重入) |
| max_length | 768 | 768 |
| 显存占用 | ~13.9 GB | ~8.7 GB |
| 单折耗时 | ~22 min | ~35 min |
| 模型随机种子 | seed + fold×100 | seed + fold×100 |

各 run 的 `--seed`:`s42`=42、`s43`=43、`s44`=44、`large`=42(fold 4 重训用 999)。

---

## 6. 评估与后处理

- **指标**:`cohen_kappa_score(y_true, y_pred, weights="quadratic")`(即 QWK)。
- **取整**:连续预测 → 分数,先试了简单 `round`。
- **阈值优化(OptimizedRounder)**:在 OOF 预测上拟合 5 个分数边界(1|2、2|3、3|4、4|5、5|6),用 Nelder-Mead 最大化 QWK。单模型 s42 拟合出的边界约为 `[1.67, 2.55, 3.44, 4.29, 5.19]`。
  - 作用:修正回归"均值回归、回避极端分"的偏差(6 分命中率仅 14.8% → 阈值优化后分布几乎对齐真实分布)。
  - 收益:单模型 +0.010。
- **集成**:不同 run 的 OOF/test 预测直接算术平均,再在平均后的 OOF 上统一拟合阈值。

---

## 7. 完整迭代时间线

| 版本 | 方案 | OOF QWK(优化后) | 平台 QWK |
|---|---|---|---|
| v1 | base s42 单模型 + 阈值优化 | 0.8310 | **0.84185** |
| v2 | base s42 + s43 集成 | 0.8341 | **0.84576** |
| v3 | base s42+s43 + large 集成 | 0.8398 | **0.84785** |
| v4(最终) | base s42+s43+s44 + large 集成 | 0.8393 | **0.85085** |

各模型 OOF(rounding):

| run | fold0 | fold1 | fold2 | fold3 | fold4 | OOF |
|---|---|---|---|---|---|---|
| s42(base) | 0.8225 | 0.8002 | 0.8276 | 0.8265 | 0.8261 | 0.8207 |
| s43(base) | 0.8217 | 0.8114 | 0.8195 | 0.8212 | 0.8194 | 0.8187 |
| s44(base) | 0.8216 | 0.8175 | 0.8246 | 0.8305 | 0.8260 | 0.8241 |
| large | 0.8287 | 0.8217 | 0.8352 | 0.8304 | 0.8389(重训) | 0.8310 |

> 注:v3→v4 时 OOF 略降(0.8398→0.8393)但平台反而升,说明第 3 个 base seed 增加了泛化多样性;OOF 与平台分数的相关性并非严格单调。

---

## 8. 踩坑与修复(工程记录)

1. **transformers 解析到 5.15(v5 大改版)** → 钉 `transformers>=4.48.0,<5.0`,落到 4.57.6。
2. **fast tokenizer 加载失败**:`deberta-v3-base` 仓库没有 `tokenizer.json`,`AutoTokenizer` 会走坏的 fast 转换路径报 `AttributeError('NoneType'...)`;即使 `use_fast=False` 也会被 `tokenizer_config.json` 里写死的 fast class 覆盖 → 改为显式 `DebertaV2Tokenizer`(慢速)加载,并补 `sentencepiece` 依赖。
3. **缺 protobuf** → 加入依赖。
4. **网络不稳**:huggingface.co SSL 反复失败 → 模型权重先联网缓存好,训练时用 `HF_HUB_OFFLINE=1` 离线加载。
5. **large 模型显存不足**:
   - bf16 无 checkpointing,batch 6 → OOM(需 >15.4 GB);
   - bf16 无 checkpointing,batch 4 → OOM(15.44/15.47 GB,差一点点);
   - 最终:**bf16 + 非重入 gradient checkpointing + batch 8** → 显存降到 ~8.7 GB,成功。
6. **gradient checkpointing 报 `backward through the graph a second time`**(torch 2.11 重入式 checkpointing 回归问题)→ 加 `gradient_checkpointing_kwargs={"use_reentrant": False}` 解决。
7. **large 单 seed 偶发折退化**(预测塌缩成常数 ~3.0,QWK≈0):发生在 `large` seed42 的 fold4(梯度尖峰 47.8)与 `large_s2` seed43 的 fold1(0.1004)。原因:bf16 下 large 模型训练不稳定,撞进"预测均值"的局部最优。
   - 修复:给 `train.py` 加 `--only-fold N` 支持单折重训,换新 seed 重训坏折(fold4 用 seed 999 重训后 0.0000 → 0.8389)。
8. **shell 陷阱**:`pkill -f "aes2.train"` 会误杀包含该字符串的当前 shell → 改用按 PID kill。

---

## 9. 复现步骤

```bash
uv sync                                            # 建环境 + 装依赖(torch cu128)

# 训练(base 3 seed + large 1 seed,可串行/多机并行)
uv run python -m aes2.train --tag s42 --seed 42
uv run python -m aes2.train --tag s43 --seed 43
uv run python -m aes2.train --tag s44 --seed 44
uv run python -m aes2.train --tag large --model microsoft/deberta-v3-large \
    --bf16 --grad-ckpt --batch 8 --epochs 2 --seed 42

# 若某折退化,单折重训(换 seed):
uv run python -m aes2.train --tag large --model microsoft/deberta-v3-large \
    --bf16 --grad-ckpt --batch 8 --epochs 2 --seed 999 --only-fold 4

# 集成 + 阈值优化 + 生成提交文件
uv run python -m aes2.predict --tags s42,s43,s44,large --out final_submission.csv

# 提交
aicodinggym mle submit learning-agency-lab-automated-essay-scoring-2 \
    -F submissions/final_submission.csv --workspace-dir /home/eric/projects/aicodinggym
```

---

## 10. 未采用/可继续的方向(如实记录)

时间所限未做的、原竞赛冠军验证过的方向(本地切分下收益可能有限,但可尝试):
- two-stage 训练(旧 Persuade 数据预训 → Kaggle-only 微调)——本地测试集无分布漂移,大概率收益小。
- pseudo labeling / soft labeling。
- ordinal regression loss(亚军验证 ordinal > MSE > BCE)。
- MLM 域内继续预训练(+0.005~0.008)。
- 更大集成(原冠军 21 个 large 模型)。
- 更长上下文(max_length 1024)。
