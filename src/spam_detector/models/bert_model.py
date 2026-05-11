"""Transfer learning : DistilBERT fine-tuné pour la classification spam/ham."""
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from spam_detector.config import (
    BERT_MODEL_NAME, BERT_MAX_LEN, BERT_BATCH_SIZE,
    BERT_LR, BERT_WARMUP_RATIO,
)


# ── Dataset ───────────────────────────────────────────────────────────────────

class SMSDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=BERT_MAX_LEN):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.labels[idx],
        }


# ── Factory ───────────────────────────────────────────────────────────────────

def build_bert_components(X_train, X_val, X_test, y_train, y_val, y_test, n_epochs: int):
    """
    Retourne (tokenizer, model, train_dl, val_dl, test_dl, optimizer, scheduler).
    L'encodeur est gelé par défaut (fine-tune de la tête uniquement).
    """
    tokenizer = DistilBertTokenizerFast.from_pretrained(BERT_MODEL_NAME)
    model     = DistilBertForSequenceClassification.from_pretrained(
        BERT_MODEL_NAME, num_labels=2
    )

    # Geler l'encodeur — seule la tête de classification est entraînée
    for param in model.distilbert.parameters():
        param.requires_grad = False

    train_dl = DataLoader(SMSDataset(X_train, y_train, tokenizer), batch_size=BERT_BATCH_SIZE, shuffle=True)
    val_dl   = DataLoader(SMSDataset(X_val,   y_val,   tokenizer), batch_size=BERT_BATCH_SIZE)
    test_dl  = DataLoader(SMSDataset(X_test,  y_test,  tokenizer), batch_size=BERT_BATCH_SIZE)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=BERT_LR, weight_decay=0.01,
    )
    total_steps   = len(train_dl) * n_epochs
    warmup_steps  = int(total_steps * BERT_WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    return tokenizer, model, train_dl, val_dl, test_dl, optimizer, scheduler
