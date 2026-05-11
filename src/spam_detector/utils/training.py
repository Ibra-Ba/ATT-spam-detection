"""Boucles d'entraînement et d'évaluation génériques (Dense et BERT)."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score


# ── Dense ─────────────────────────────────────────────────────────────────────

def train_epoch_dense(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for X_b, y_b in dataloader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_b), y_b)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def eval_epoch_dense(model, dataloader, criterion, device):
    model.eval()
    total_loss, probs, trues = 0.0, [], []
    with torch.no_grad():
        for X_b, y_b in dataloader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            logits = model(X_b)
            total_loss += criterion(logits, y_b).item()
            probs.extend(torch.softmax(logits, -1)[:, 1].cpu().numpy())
            trues.extend(y_b.cpu().numpy())
    return total_loss / len(dataloader), np.array(probs), np.array(trues)


# ── BERT ──────────────────────────────────────────────────────────────────────

def train_epoch_bert(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        mask      = batch["attention_mask"].to(device)
        labels    = batch["labels"].to(device)
        optimizer.zero_grad()
        out = model(input_ids=input_ids, attention_mask=mask, labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += out.loss.item()
    return total_loss / len(dataloader)


def eval_epoch_bert(model, dataloader, device):
    model.eval()
    total_loss, probs, trues = 0.0, [], []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            mask      = batch["attention_mask"].to(device)
            labels    = batch["labels"].to(device)
            out = model(input_ids=input_ids, attention_mask=mask, labels=labels)
            total_loss += out.loss.item()
            probs.extend(torch.softmax(out.logits, -1)[:, 1].cpu().numpy())
            trues.extend(labels.cpu().numpy())
    return total_loss / len(dataloader), np.array(probs), np.array(trues)


# ── Training loop générique ───────────────────────────────────────────────────

def fit(
    model, train_dl, val_dl, epochs, device,
    optimizer=None, criterion=None, scheduler=None,
    save_path=None, model_type="dense", verbose=True,
):
    """
    Boucle complète avec early-stopping sur val_loss et sauvegarde du meilleur modèle.

    model_type : "dense" | "bert"
    """
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "val_auc": []}

    for epoch in range(1, epochs + 1):
        if model_type == "bert":
            tr_loss = train_epoch_bert(model, train_dl, optimizer, scheduler, device)
            val_loss, val_probs, val_trues = eval_epoch_bert(model, val_dl, device)
        else:
            tr_loss = train_epoch_dense(model, train_dl, optimizer, criterion, device)
            val_loss, val_probs, val_trues = eval_epoch_dense(model, val_dl, criterion, device)

        val_auc = roc_auc_score(val_trues, val_probs)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if save_path:
                torch.save(model.state_dict(), save_path)

        if verbose:
            print(
                f"Epoch {epoch:2d}/{epochs} | "
                f"train_loss={tr_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_AUC={val_auc:.4f}"
            )

    return history
