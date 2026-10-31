"""Воспроизводимые эксперименты ЛР1. Запуск и пояснения — в task.ipynb."""

from __future__ import annotations

import copy
import hashlib
import html
import json
import random
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "lab1" / "artifacts"


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    ARTIFACTS.mkdir(exist_ok=True)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(name, obj):
    path = ARTIFACTS / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


class TabularDataset(Dataset):
    """Хранит подготовленные признаки и цели; DataLoader собирает их в батчи."""

    def __init__(self, features, targets, classification=False):
        self.features = torch.as_tensor(np.asarray(features), dtype=torch.float32)
        dtype = torch.long if classification else torch.float32
        self.targets = torch.as_tensor(np.asarray(targets), dtype=dtype)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.features[index], self.targets[index]


class DenseNetwork(nn.Module):
    def __init__(self, n_features, n_outputs, classification=False):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_outputs),
        )
        self.output = nn.Softmax(dim=1) if classification else nn.Identity()

    def forward(self, x):
        return self.output(self.layers(x))


def probability_nll(probabilities, targets):
    """NLL получает логарифмы вероятностей softmax, а не сырые вероятности."""
    return nn.functional.nll_loss(probabilities.clamp_min(1e-9).log(), targets)


def fit(model, train_loader, val_loader, loss_fn, epochs=60, lr=0.001,
        patience=10):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train": [], "validation": []}
    best_loss, stale = float("inf"), 0
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        for phase, loader in [("train", train_loader), ("validation", val_loader)]:
            training = phase == "train"
            model.train(training)
            total, n = 0.0, 0
            with torch.set_grad_enabled(training):
                for features, target in loader:
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    prediction = model(features)
                    loss = loss_fn(prediction, target)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Функция потерь стала NaN/Inf")
                    if training:
                        loss.backward()
                        optimizer.step()
                    total += loss.item() * len(target)
                    n += len(target)
            history[phase].append(total / n)
        if history["validation"][-1] < best_loss - 1e-6:
            best_loss = history["validation"][-1]
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return history


def plot_history(history, name, ylabel):
    fig, ax = plt.subplots(figsize=(7, 4))
    for split, values in history.items():
        ax.plot(range(1, len(values) + 1), values, label=split)
    ax.set(xlabel="Epoch", ylabel=ylabel, title=name)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ARTIFACTS / f"{name}_loss.png", dpi=140)
    return fig


def run_tabular(path, target, task, *, drop_columns=(), log_target=False,
                categorical_columns=(), sep=",", max_rows=50000, epochs=70):
    """Разделяет до обучения преобразований: train/validation/test = 64/16/20%."""
    seed_everything()
    classification = task == "classification"
    if task not in {"classification", "regression"}:
        raise ValueError("Неизвестный тип задачи")
    frame = pd.read_csv(path, sep=sep)
    if target not in frame:
        raise ValueError(f"В {path} нет цели {target!r}: {list(frame.columns)}")
    raw_rows = len(frame)
    frame = frame.dropna(subset=[target]).drop_duplicates().reset_index(drop=True)
    if len(frame) > max_rows:
        frame, _ = train_test_split(
            frame, train_size=max_rows, random_state=SEED,
            stratify=frame[target] if classification else None,
        )
    # Убираем только явно заданные идентификаторы/утечки; не угадываем их по данным.
    x = frame.drop(columns=[target, *drop_columns]).replace([np.inf, -np.inf], np.nan)
    for column in categorical_columns:
        x[column] = x[column].astype("str")
    if x.empty:
        raise ValueError("Нет признаков после исключения столбцов")
    encoder = LabelEncoder() if classification else None
    y = encoder.fit_transform(frame[target]) if classification else frame[target].to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError("Целевой признак содержит NaN/Inf")
    if log_target and (y < 0).any():
        raise ValueError("log1p цены требует неотрицательной цели")
    indices = np.arange(len(x))
    dev, test = train_test_split(indices, test_size=0.2, random_state=SEED,
                                stratify=y if classification else None)
    train, val = train_test_split(dev, test_size=0.2, random_state=SEED,
                                 stratify=y[dev] if classification else None)
    numeric = list(x.select_dtypes(include=["number", "bool"]).columns)
    categorical = [c for c in x if c not in numeric]
    # Строковые пропуски приводим к np.nan до sklearn SimpleImputer.
    if categorical:
        x[categorical] = x[categorical].astype(object).where(x[categorical].notna(), np.nan)
    transforms = []
    if numeric:
        transforms.append(("numeric", make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), numeric))
    if categorical:
        transforms.append(("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False)), categorical))
    processor = ColumnTransformer(transforms)
    features = [processor.fit_transform(x.iloc[train])]
    features += [processor.transform(x.iloc[i]) for i in (val, test)]
    target_scaler = None
    targets = [y[i] for i in (train, val, test)]
    if not classification:
        if log_target:
            targets = [np.log1p(a) for a in targets]
        target_scaler = StandardScaler().fit(targets[0].reshape(-1, 1))
        targets = [target_scaler.transform(a.reshape(-1, 1)).astype(np.float32) for a in targets]
    datasets = [TabularDataset(a, b, classification) for a, b in zip(features, targets)]
    generator = torch.Generator().manual_seed(SEED)
    loaders = [DataLoader(ds, batch_size=256, shuffle=i == 0, generator=generator)
               for i, ds in enumerate(datasets)]
    n_outputs = len(encoder.classes_) if classification else 1
    model = DenseNetwork(features[0].shape[1], n_outputs, classification)
    loss_fn = probability_nll if classification else nn.MSELoss()
    history = fit(model, loaders[0], loaders[1], loss_fn, epochs=epochs)
    with torch.no_grad():
        prediction = torch.cat([model(a) for a, _ in loaders[2]]).numpy()
    if classification:
        probabilities = prediction
        prediction = probabilities.argmax(axis=1)
        truth = y[test]
        baseline = np.full_like(truth, np.bincount(y[train]).argmax())
        metrics = {"accuracy": accuracy_score(truth, prediction),
                   "f1_macro": f1_score(truth, prediction, average="macro"),
                   "f1_weighted": f1_score(truth, prediction, average="weighted"),
                   "baseline_accuracy": accuracy_score(truth, baseline)}
        names = [str(c) for c in encoder.classes_]
        metrics["classification_report"] = classification_report(
            truth, prediction, labels=list(range(n_outputs)), target_names=names,
            output_dict=True, zero_division=0)
        fig, ax = plt.subplots(figsize=(6, 5))
        matrix = confusion_matrix(truth, prediction, labels=list(range(n_outputs)))
        ax.imshow(matrix, cmap="Blues")
        for row in range(n_outputs):
            for col in range(n_outputs):
                ax.text(col, row, matrix[row, col], ha="center", va="center")
        ax.set(xticks=range(n_outputs), yticks=range(n_outputs),
               xticklabels=names, yticklabels=names, xlabel="Predicted", ylabel="True")
        fig.tight_layout()
        fig.savefig(ARTIFACTS / "classification_confusion.png", dpi=140)
    else:
        prediction = target_scaler.inverse_transform(prediction).ravel()
        if log_target:
            prediction = np.expm1(prediction)
        truth = y[test]
        baseline = np.full_like(truth, y[train].mean())
        metrics = {"mae": mean_absolute_error(truth, prediction),
                   "rmse": float(np.sqrt(mean_squared_error(truth, prediction))),
                   "r2": r2_score(truth, prediction),
                   "baseline_mae": mean_absolute_error(truth, baseline),
                   "baseline_rmse": float(np.sqrt(mean_squared_error(truth, baseline))),
                   "baseline_r2": r2_score(truth, baseline)}
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(truth, prediction, s=6, alpha=0.3)
        limits = [min(truth.min(), prediction.min()), max(truth.max(), prediction.max())]
        ax.plot(limits, limits, "r--")
        ax.set(xlabel="True target", ylabel="Predicted target")
        fig.tight_layout()
        fig.savefig(ARTIFACTS / "regression_predictions.png", dpi=140)
    plot_history(history, task, "NLL" if classification else "MSE (scaled target)")
    summary = {"metrics": metrics, "epochs": len(history["train"]),
               "history": history, "target": target, "source_sha256": file_sha256(path),
               "raw_rows": raw_rows, "used_rows": len(frame),
               "split_sizes": dict(zip(["train", "validation", "test"], map(len, datasets))),
               "n_features": features[0].shape[1], "seed": SEED,
               "dropped_columns": list(drop_columns), "log_target": log_target}
    save_json(f"{task}_metrics.json", summary)
    pd.DataFrame({"true": truth, "predicted": prediction}).to_csv(
        ARTIFACTS / f"{task}_predictions.csv", index=False)
    checkpoint = {"state_dict": model.state_dict(), "n_features": features[0].shape[1],
                  "n_outputs": n_outputs, "classification": classification}
    checkpoint_dir = ROOT / "checkpoints" / "lab1"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_dir / f"{task}.pt")
    joblib.dump({"preprocessor": processor, "target_scaler": target_scaler,
                 "label_encoder": encoder, "log_target": log_target,
                 "categorical_columns": list(categorical_columns)},
                checkpoint_dir / f"{task}_preprocessing.joblib")
    return model, processor, summary


def tokenize(text):
    """Каждый документ обрабатывается независимо; пары не пересекают границы."""
    clean = html.unescape(str(text)).lower()
    clean = re.sub(r"https?://\S+|<[^>]*>", " ", clean)
    return re.findall(r"[a-z]+(?:'[a-z]+)?", clean)


def make_vocabulary(documents, max_vocab=2000, min_count=3):
    counts = Counter(word for doc in documents for word in doc)
    words = [word for word, count in counts.most_common() if count >= min_count][:max_vocab]
    # PAD/UNK нужны для документов и padding контекстов; не являются целями обучения.
    return {word: i for i, word in enumerate(["<PAD>", "<UNK>", *words])}


def make_examples(documents, vocabulary, window=2):
    cbow_contexts, cbow_targets, sg_centers, sg_targets = [], [], [], []
    for doc in documents:
        ids = [vocabulary.get(word, 1) for word in doc]
        for i, center in enumerate(ids):
            if center < 2:
                continue
            context = [ids[j] for j in range(max(0, i - window), min(len(ids), i + window + 1))
                       if j != i and ids[j] >= 2]
            if not context:
                continue
            cbow_contexts.append(context + [0] * (2 * window - len(context)))
            cbow_targets.append(center)
            for neighbor in context:
                sg_centers.append(center)
                sg_targets.append(neighbor)
    if not cbow_targets:
        raise ValueError("В корпусе недостаточно известных слов для контекстных пар")
    return {"cbow": TensorDataset(torch.tensor(cbow_contexts), torch.tensor(cbow_targets)),
            "skipgram": TensorDataset(torch.tensor(sg_centers), torch.tensor(sg_targets))}


class CBOW(nn.Module):
    def __init__(self, vocab_size, dimension=48):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dimension, padding_idx=0)
        self.output = nn.Linear(dimension, vocab_size)

    def forward(self, contexts):
        mask = (contexts != 0).unsqueeze(-1)
        pooled = (self.embedding(contexts) * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.output(pooled)


class SkipGram(nn.Module):
    def __init__(self, vocab_size, dimension=48):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dimension, padding_idx=0)
        self.output = nn.Linear(dimension, vocab_size)

    def forward(self, centers):
        return self.output(self.embedding(centers))


def document_vectors(documents, vocabulary, weights):
    vectors = []
    for doc in documents:
        ids = [vocabulary[w] for w in doc if w in vocabulary and vocabulary[w] >= 2]
        vectors.append(weights[ids].mean(0) if ids else np.zeros(weights.shape[1]))
    return np.asarray(vectors)


def export_embeddings(name, model, vocabulary, documents, metadata, train_indices):
    weights = model.embedding.weight.detach().numpy()
    words = list(vocabulary)[2:]
    word_vectors = weights[2:]
    doc_vectors = document_vectors(documents, vocabulary, weights)
    pca_words = PCA(n_components=2).fit(word_vectors)
    # PCA документов обучается только на обучающих документах.
    pca_docs = PCA(n_components=2).fit(doc_vectors[train_indices])
    matrices = {"words": word_vectors, "words_pca": pca_words.transform(word_vectors),
                "documents": doc_vectors, "documents_pca": pca_docs.transform(doc_vectors)}
    for kind, matrix in matrices.items():
        np.savetxt(ARTIFACTS / f"{name}_{kind}.tsv", matrix, delimiter="\t", fmt="%.7f")
    pd.DataFrame({"word": words}).to_csv(ARTIFACTS / f"{name}_words_metadata.tsv", sep="\t", index=False)
    metadata.to_csv(ARTIFACTS / f"{name}_documents_metadata.tsv", sep="\t", index=False)
    context_vectors = model.output.weight.detach().numpy()[2:]
    pca_context = PCA(n_components=2).fit(context_vectors)
    np.savetxt(ARTIFACTS / f"{name}_context_matrix.tsv", context_vectors, delimiter="\t", fmt="%.7f")
    np.savetxt(ARTIFACTS / f"{name}_context_pca.tsv", pca_context.transform(context_vectors),
               delimiter="\t", fmt="%.7f")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    xy = matrices["words_pca"][:70]
    axes[0].scatter(xy[:, 0], xy[:, 1], s=12)
    for word, (x, y) in zip(words[:70], xy):
        axes[0].annotate(word, (x, y), fontsize=7)
    axes[0].set_title(f"{name.upper()}: word embeddings / PCA")
    xy = matrices["documents_pca"]
    points = axes[1].scatter(xy[:, 0], xy[:, 1], c=metadata["label"], s=5, alpha=0.45, cmap="tab10")
    axes[1].set_title("Document means / PCA (color = news category)")
    axes[1].legend(*points.legend_elements(), title="Category")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / f"{name}_pca.png", dpi=140)
    result = {"word_pca_explained_variance": pca_words.explained_variance_ratio_.tolist(),
              "context_pca_explained_variance": pca_context.explained_variance_ratio_.tolist(),
              "document_pca_explained_variance": pca_docs.explained_variance_ratio_.tolist(),
              "document_shape": list(doc_vectors.shape), "word_shape": list(word_vectors.shape)}
    return words, word_vectors, result


def nearest_neighbors(words, vectors, query, k=5):
    if query not in words:
        return []
    normalized = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    index = words.index(query)
    similarities = normalized @ normalized[index]
    indices = np.argsort(-similarities)
    return [(words[i], float(similarities[i])) for i in indices if i != index][:k]


def run_word2vec(path, n_documents=4000, epochs=12, tensorboard=True):
    seed_everything()
    # Файл AG News не имеет заголовка: label, title, description.
    frame = pd.read_csv(path, header=None, names=["label", "title", "description"])
    frame = frame.drop_duplicates(subset=["title", "description"]).dropna()
    subset, _ = train_test_split(frame, train_size=n_documents, stratify=frame["label"], random_state=SEED)
    subset = subset.reset_index(drop=True)
    texts = (subset["title"] + ". " + subset["description"]).tolist()
    documents = [tokenize(text)[:60] for text in texts]
    train_idx, val_idx = train_test_split(np.arange(len(documents)), test_size=0.2,
                                        stratify=subset["label"], random_state=SEED)
    train_docs = [documents[i] for i in train_idx]
    val_docs = [documents[i] for i in val_idx]
    vocabulary = make_vocabulary(train_docs)
    train_examples = make_examples(train_docs, vocabulary)
    val_examples = make_examples(val_docs, vocabulary)
    metadata = pd.DataFrame({"label": subset["label"],
                             "split": ["train" if i in set(train_idx) else "validation" for i in range(len(documents))],
                             "title": subset["title"].str.replace(r"[\t\r\n]", " ", regex=True).str.strip()})
    result = {"seed": SEED, "source_sha256": file_sha256(path), "documents": len(documents),
              "train_documents": len(train_idx), "validation_documents": len(val_idx),
              "vocabulary_size": len(vocabulary), "window": 2, "dimension": 48, "models": {}}
    writer = None
    if tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(ROOT / "runs" / "lab1"))
    try:
        for name, cls in [("cbow", CBOW), ("skipgram", SkipGram)]:
            seed_everything()
            model = cls(len(vocabulary))
            generator = torch.Generator().manual_seed(SEED)
            loaders = [DataLoader(data[name], batch_size=512, shuffle=i == 0, generator=generator)
                       for i, data in enumerate([train_examples, val_examples])]
            history = fit(model, *loaders, nn.CrossEntropyLoss(), epochs=epochs, lr=0.005, patience=4)
            plot_history(history, name, "Cross entropy")
            words, vectors, exported = export_embeddings(
                name, model, vocabulary, documents, metadata, train_idx)
            neighbors = {q: nearest_neighbors(words, vectors, q) for q in ["market", "game", "computer", "president"]}
            result["models"][name] = {"history": history, "pairs_train": len(train_examples[name]),
                                       "pairs_validation": len(val_examples[name]),
                                       "neighbors": neighbors, **exported}
            if writer:
                writer.add_embedding(torch.tensor(vectors), metadata=words, tag=f"{name}/words")
                doc_vectors = document_vectors(documents, vocabulary, model.embedding.weight.detach().numpy())
                writer.add_embedding(torch.tensor(doc_vectors), metadata=metadata.astype(str).values.tolist(),
                                     metadata_header=list(metadata.columns), tag=f"{name}/documents")
                for i, value in enumerate(history["train"]):
                    writer.add_scalar(f"{name}/loss_train", value, i + 1)
                    writer.add_scalar(f"{name}/loss_validation", history["validation"][i], i + 1)
            checkpoint_dir = ROOT / "checkpoints" / "lab1"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "vocabulary": vocabulary, "dimension": 48},
                       checkpoint_dir / f"{name}.pt")
    finally:
        if writer:
            writer.close()
    save_json("word2vec_metrics.json", result)
    return result
