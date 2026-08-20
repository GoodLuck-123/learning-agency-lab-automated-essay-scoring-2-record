"""Ensemble multiple run-tags, threshold-optimize on OOF, write submission.

Example:
  uv run python -m aes2.predict --tags s42,s43,s44,large --out v2.csv
"""

import argparse

import numpy as np
import pandas as pd

from . import config, data, evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tags", default="s42", help="comma-separated run tags")
    p.add_argument("--out", default="v2.csv")
    args = p.parse_args()
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]

    labels = np.load(config.MODELS_DIR / "oof_labels.npy")
    oof = np.mean([np.load(config.MODELS_DIR / f"oof_preds_{t}.npy") for t in tags], axis=0)
    # stack -> (n_tags, n_folds, n_test) -> mean over tags and folds
    test_pred = np.mean(np.stack([np.load(config.MODELS_DIR / f"test_preds_{t}.npy") for t in tags]), axis=(0, 1))

    rounder = evaluate.OptimizedRounder()
    rounder.fit(labels, oof)
    print(f"[{','.join(tags)}] OOF QWK round={evaluate.qwk_score(labels, evaluate.to_scores(oof)):.4f} "
          f"opt={evaluate.qwk_score(labels, rounder.apply(oof)):.4f}")

    test = data.load_csv(config.TEST_CSV)
    sub = pd.DataFrame({"essay_id": test["essay_id"], "score": rounder.apply(test_pred)})
    config.SUBMISSIONS_DIR.mkdir(exist_ok=True)
    out = config.SUBMISSIONS_DIR / args.out
    sub.to_csv(out, index=False)
    print(f"wrote {out} | dist={sub['score'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
