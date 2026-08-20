"""Fine-tune a DeBERTa-v3 regression model, save OOF/test predictions per run-tag.

The fold split is fixed across runs (config.SEED) so that different `--seed` runs
can be averaged on the same OOF positions. The model init seed is `--seed` (plus
a per-fold offset) to create ensemble diversity.

Examples:
  uv run python -m aes2.train --tag s43 --seed 43
  uv run python -m aes2.train --tag large --model microsoft/deberta-v3-large \
      --bf16 --grad-ckpt --batch 4 --epochs 2
"""

import argparse
import random

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from . import config, data, evaluate


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(model_name: str, tokenizer) -> AutoModelForSequenceClassification:
    cfg = AutoConfig.from_pretrained(model_name)
    cfg.num_labels = 1  # regression
    cfg.attention_probs_dropout_prob = 0.0
    cfg.hidden_dropout_prob = 0.0
    model = AutoModelForSequenceClassification.from_pretrained(model_name, config=cfg)
    model.resize_token_embeddings(len(tokenizer))
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="base")
    p.add_argument("--model", default=config.MODEL_NAME)
    p.add_argument("--folds", type=int, default=config.N_FOLDS)
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--batch", type=int, default=config.BATCH_SIZE)
    p.add_argument("--max-length", type=int, default=config.MAX_LENGTH)
    p.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--only-fold", type=int, default=None, help="retrain a single fold, patching existing artifacts")
    args = p.parse_args()

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train = data.load_csv(config.TRAIN_CSV)
    test = data.load_csv(config.TEST_CSV)
    if args.limit:
        train = train.iloc[: args.limit].reset_index(drop=True)

    tokenizer = data.build_tokenizer(args.model)
    texts = train["full_text"].tolist()
    labels = train["score"].to_numpy(dtype=float)
    encodings = data.tokenize(tokenizer, texts, args.max_length)
    test_enc = data.tokenize(tokenizer, test["full_text"].tolist(), args.max_length)

    # Fixed fold split (independent of --seed) so runs share OOF positions.
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=config.SEED)
    splits = list(skf.split(texts, labels))

    if args.only_fold is not None:
        oof_preds = np.load(config.MODELS_DIR / f"oof_preds_{args.tag}.npy")
        test_preds = np.load(config.MODELS_DIR / f"test_preds_{args.tag}.npy")
        run_folds = [args.only_fold]
    else:
        oof_preds = np.zeros(len(train))
        test_preds = np.zeros((args.folds, len(test)))
        run_folds = range(args.folds)

    for fold in run_folds:
        tr_idx, va_idx = splits[fold]
        fold_seed = args.seed + fold * 100
        set_seed(fold_seed)

        tr_enc = {k: [v[i] for i in tr_idx] for k, v in encodings.items()}
        va_enc = {k: [v[i] for i in va_idx] for k, v in encodings.items()}
        tr_ds = data.EssayDataset(tr_enc, labels[tr_idx])
        va_ds = data.EssayDataset(va_enc, labels[va_idx])
        test_ds = data.EssayDataset(test_enc)

        model = build_model(args.model, tokenizer)
        training_args = TrainingArguments(
            output_dir=str(config.MODELS_DIR / f"fold_{args.tag}_{fold}"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch,
            learning_rate=args.lr,
            weight_decay=config.WEIGHT_DECAY,
            warmup_ratio=config.WARMUP_RATIO,
            lr_scheduler_type="cosine",
            logging_steps=200,
            save_strategy="no",
            report_to=[],
            bf16=args.bf16,
            gradient_checkpointing=args.grad_ckpt,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            seed=fold_seed,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tr_ds,
            data_collator=DataCollatorWithPadding(tokenizer),
        )
        trainer.train()
        trainer.save_model(str(config.MODELS_DIR / f"fold_{args.tag}_{fold}"))

        oof_preds[va_idx] = np.asarray(trainer.predict(va_ds).predictions).reshape(-1)
        test_preds[fold] = np.asarray(trainer.predict(test_ds).predictions).reshape(-1)
        del model, trainer
        torch.cuda.empty_cache()

        qwk = evaluate.qwk_score(labels[va_idx], evaluate.to_scores(oof_preds[va_idx]))
        print(f"[{args.tag} fold {fold}] val QWK = {qwk:.4f}", flush=True)

    np.save(config.MODELS_DIR / f"oof_preds_{args.tag}.npy", oof_preds)
    np.save(config.MODELS_DIR / "oof_labels.npy", labels)
    np.save(config.MODELS_DIR / f"test_preds_{args.tag}.npy", test_preds)

    oof_qwk = evaluate.qwk_score(labels, evaluate.to_scores(oof_preds))
    print(f"== {args.tag} OOF QWK (rounding) = {oof_qwk:.4f}", flush=True)


if __name__ == "__main__":
    main()
