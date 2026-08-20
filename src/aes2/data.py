"""Data loading, tokenization and fold splitting."""

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import DebertaV2Tokenizer

from . import config


def load_csv(path) -> pd.DataFrame:
    return pd.read_csv(path)


def build_tokenizer(model_name: str = config.MODEL_NAME) -> DebertaV2Tokenizer:
    """Tokenizer with newline / double-space added as special tokens.

    Uses the slow tokenizer explicitly: the HF repo ships no tokenizer.json, and
    AutoTokenizer falls back to the (broken) fast path via tokenizer_config.json.
    """
    tok = DebertaV2Tokenizer.from_pretrained(model_name)
    tok.add_special_tokens({"additional_special_tokens": list(config.EXTRA_TOKENS)})
    return tok


def tokenize(
    tokenizer: DebertaV2Tokenizer, texts: list[str], max_length: int = config.MAX_LENGTH
) -> dict:
    """Tokenize a list of essay texts (dynamic padding done by the collator)."""
    return tokenizer(
        texts,
        truncation=True,
        padding=False,
        max_length=max_length,
        return_tensors=None,
    )


class EssayDataset(Dataset):
    """torch Dataset wrapping tokenized essays and (optional) float labels."""

    def __init__(self, encodings: dict, labels=None):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = torch.tensor(labels, dtype=torch.float) if labels is not None else None

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        item = {
            "input_ids": torch.tensor(self.input_ids[idx]),
            "attention_mask": torch.tensor(self.attention_mask[idx]),
        }
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item
