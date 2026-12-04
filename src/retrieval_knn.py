"""Lectures 3, 13, 14: retrieval-style classification and frozen pretrained features.

  tfidf_knn             cosine top-k nearest training paragraphs (TF-IDF), similarity-weighted vote
  distilbert_frozen_knn same, using frozen DistilBERT mean-pooled embeddings (no fine-tuning)
  distilbert_frozen_lr  logistic regression on the frozen embeddings (L13: features vs. fine-tuning)

k is tuned on validation. Compare with fine-tuned DistilBERT (distilbert.py).

Usage: python src/retrieval_knn.py
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from transformers import AutoModel, AutoTokenizer

from evaluate import score
from text_utils import tfidf_vectorizer
from train_utils import finish, get_device, load_splits

CHECKPOINT = "distilbert-base-uncased"
K_GRID = (1, 5, 10, 25, 50, 100)


def knn_predict(train_vecs, query_vecs, train_labels, k, labels, bs=1024):
    """Cosine similarity-weighted vote over the top-k neighbors. Vectors must be L2-normalized."""
    preds = []
    for i in range(0, query_vecs.shape[0], bs):
        sims = query_vecs[i:i + bs] @ train_vecs.T
        sims = sims.toarray() if hasattr(sims, "toarray") else np.asarray(sims)
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        votes = np.zeros((len(top), len(labels)))
        for r, (idx, s) in enumerate(zip(top, np.take_along_axis(sims, top, 1))):
            np.add.at(votes[r], train_labels[idx], s)
        preds.append(votes.argmax(1))
    return np.concatenate(preds)


def tune_k(train_vecs, val_vecs, ytr, val, labels):
    accs = {k: score(val["decade"], labels[knn_predict(train_vecs, val_vecs, ytr, k, labels)])["accuracy"] for k in K_GRID}
    print("  val acc by k:", {k: round(a, 3) for k, a in accs.items()})
    return max(accs, key=accs.get)


@torch.no_grad()
def embed(texts, tokenizer, model, device, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        enc = tokenizer(texts[i:i + bs], truncation=True, max_length=128, padding=True, return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1)
        out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())  # mean pooling over real tokens
    return np.concatenate(out)


def main():
    train, val, test, decades = load_splits()
    labels = np.array(decades)
    d2i = {d: i for i, d in enumerate(decades)}
    ytr = train["decade"].map(d2i).values

    # 1) TF-IDF cosine kNN (TfidfVectorizer rows are already L2-normalized, so dot = cosine).
    vec = tfidf_vectorizer()
    Ttr, Tva, Tte = vec.fit_transform(train["text"]), vec.transform(val["text"]), vec.transform(test["text"])
    print("tfidf_knn")
    k = tune_k(Ttr, Tva, ytr, val, labels)
    finish("tfidf_knn", {"model": "tfidf_knn", "k": k}, labels, val, test,
           knn_predict(Ttr, Tva, ytr, k, labels), knn_predict(Ttr, Tte, ytr, k, labels), decades)

    # 2) Frozen DistilBERT embeddings.
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModel.from_pretrained(CHECKPOINT).to(device).eval()
    Etr, Eva, Ete = (embed(df["text"].tolist(), tokenizer, model, device) for df in (train, val, test))
    Ntr, Nva, Nte = normalize(Etr), normalize(Eva), normalize(Ete)
    print("distilbert_frozen_knn")
    k = tune_k(Ntr, Nva, ytr, val, labels)
    finish("distilbert_frozen_knn", {"model": "distilbert_frozen_knn", "k": k}, labels, val, test,
           knn_predict(Ntr, Nva, ytr, k, labels), knn_predict(Ntr, Nte, ytr, k, labels), decades)

    print("distilbert_frozen_lr")
    best = None
    for C in (0.1, 1, 10):
        m = LogisticRegression(C=C, max_iter=3000).fit(Etr, ytr)
        acc = score(val["decade"], labels[m.predict(Eva)])["accuracy"]
        if best is None or acc > best[0]:
            best = (acc, C, m)
    _, C, m = best
    finish("distilbert_frozen_lr", {"model": "distilbert_frozen_lr", "C": C}, labels, val, test,
           m.predict(Eva), m.predict(Ete), decades)


if __name__ == "__main__":
    main()
