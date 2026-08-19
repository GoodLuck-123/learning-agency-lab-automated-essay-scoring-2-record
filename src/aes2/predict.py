"""Average fold test predictions and write submissions/v1.csv.

Run: uv run python -m aes2.predict
"""

import numpy as np
import pandas as pd

from . import config, data, evaluate


def main():
    test = data.load_csv(config.TEST_CSV)
    test_preds = np.load(config.MODELS_DIR / "test_preds.npy")
    pred = test_preds.mean(axis=0)
    scores = evaluate.to_scores(pred)

    sub = pd.DataFrame({"essay_id": test["essay_id"], "score": scores})
    out = config.SUBMISSIONS_DIR / "v1.csv"
    config.SUBMISSIONS_DIR.mkdir(exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"wrote {out} ({len(sub)} rows)")
    print(sub["score"].value_counts().sort_index())


if __name__ == "__main__":
    main()
