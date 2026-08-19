"""Fine-tune DeBERTa-v3 regression models and produce OOF / test predictions.

Run: uv run python -m aes2.train
Add `--folds 1 --epochs 1 --limit 400` for a fast smoke test.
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


def build_model(tokenizer) -> AutoModelForSequenceClassification:
    cfg = AutoConfig.from_pretrained(config.MODEL_NAME)
    cfg.num_labels = 1  # regression
    cfg.attention_probs_dropout_prob = 0.0
    cfg.hidden_dropout_prob = 0.0
    model = AutoModelForSequenceClassification.from_pretrained(config.MODEL_NAME, config=cfg)
    model.resize_token_embeddings(len(tokenizer))
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=config.N_FOLDS)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--limit", type=int, default=None, help="debug: use only N rows")
    args = parser.parse_args()

    set_seed(config.SEED)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train = data.load_csv(config.TRAIN_CSV)
    test = data.load_csv(config.TEST_CSV)
    if args.limit:
        train = train.iloc[: args.limit].reset_index(drop=True)

    tokenizer = data.build_tokenizer()
    test_enc = data.tokenize(tokenizer, test["full_text"].tolist())

    texts = train["full_text"].tolist()
    labels = train["score"].to_numpy(dtype=float)
    encodings = data.tokenize(tokenizer, texts)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=config.SEED)
    oof_preds = np.zeros(len(train))
    test_preds = np.zeros((args.folds, len(test)))

    for fold, (tr_idx, va_idx) in enumerate(skf.split(texts, labels)):
        tr_enc = {k: [v[i] for i in tr_idx] for k, v in encodings.items()}
        va_enc = {k: [v[i] for i in va_idx] for k, v in encodings.items()}
        tr_ds = data.EssayDataset(tr_enc, labels[tr_idx])
        va_ds = data.EssayDataset(va_enc, labels[va_idx])
        test_ds = data.EssayDataset(test_enc)

        model = build_model(tokenizer)
        training_args = TrainingArguments(
            output_dir=str(config.MODELS_DIR / f"fold_{fold}"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=config.BATCH_SIZE,
            learning_rate=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
            warmup_ratio=config.WARMUP_RATIO,
            lr_scheduler_type="cosine",
            logging_steps=100,
            save_strategy="no",
            report_to=[],
            bf16=False,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tr_ds,
            data_collator=DataCollatorWithPadding(tokenizer),
        )
        trainer.train()
        trainer.save_model(str(config.MODELS_DIR / f"fold_{fold}"))

        oof_preds[va_idx] = np.asarray(trainer.predict(va_ds).predictions).reshape(-1)
        test_preds[fold] = np.asarray(trainer.predict(test_ds).predictions).reshape(-1)
        del model, trainer
        torch.cuda.empty_cache()

        qwk = evaluate.qwk_score(labels[va_idx], evaluate.to_scores(oof_preds[va_idx]))
        print(f"[fold {fold}] val QWK = {qwk:.4f}")

    np.save(config.MODELS_DIR / "oof_preds.npy", oof_preds)
    np.save(config.MODELS_DIR / "oof_labels.npy", labels)
    np.save(config.MODELS_DIR / "test_preds.npy", test_preds)

    oof_qwk = evaluate.qwk_score(labels, evaluate.to_scores(oof_preds))
    print(f"== OOF QWK (rounding) = {oof_qwk:.4f}")


if __name__ == "__main__":
    main()
