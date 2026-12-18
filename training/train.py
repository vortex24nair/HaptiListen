"""Step 3: train the classifier head on YAMNet embeddings, test it, save it.

    python -m training.train

Tries a logistic regression (two strengths) and a small neural network, keeps
whichever scores best on the validation split, then reports on the untouched
test split. It also picks a threshold per category that keeps false alarms
rare (precision >= 90% on validation); the server uses those automatically.

Saves the model to models/ and everything you'd want to look at to
results/run_<date>_<time>/:

  summary.md                  all results in one readable page
  model_comparison.csv        every model: accuracy, precision, recall, F1,
                              parameters, size, training time
  per_class_metrics.csv       precision / recall / F1 / support per class
  confusion_matrix.png        test clips, counts
  confusion_matrix_normalized.png   same, as % of each true class
  threshold_curves.png        precision, recall and F1 vs alert threshold
  precision_recall_curves.png precision vs recall per class, with average precision
  learning_curves.png         accuracy, precision and F1 vs amount of training data
  training_curve.png          loss per epoch (neural network only)
  metrics.json                every number above, machine-readable

Charts need matplotlib (pip install matplotlib); without it the tables are
still written.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_recall_fscore_support,
                             precision_score, recall_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.labels import ALL_CLASSES, BACKGROUND, CATEGORIES

PRECISION_TARGET = 0.90
LEARNING_CURVE_FRACTIONS = (0.1, 0.25, 0.5, 0.75, 1.0)
COLORS = {"horn": "#d9a400", "siren": "#2f6fdb", "alarm": "#d23a2f", "background": "#7a808a"}


# ---------------- data helpers ----------------

def oversample(X, y, rng):
    """Repeat minority-class rows so each class is equally represented."""
    classes, counts = np.unique(y, return_counts=True)
    n = counts.max()
    idx = np.concatenate([rng.choice(np.where(y == c)[0], n, replace=True) for c in classes])
    return X[idx], y[idx]


def candidates(seed: int):
    """(name, model, needs_oversampling)."""
    yield "logistic C=0.1", make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, max_iter=3000, class_weight="balanced")), False
    yield "logistic C=1", make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, max_iter=3000, class_weight="balanced")), False
    yield "mlp 256", make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(256,), alpha=1e-3, early_stopping=True, max_iter=300,
        random_state=seed)), True


def fit(model, X, y, needs_oversample, rng):
    Xt, yt = oversample(X, y, rng) if needs_oversample else (X, y)
    t0 = time.time()
    model.fit(Xt, yt)
    return time.time() - t0


def clip_level(probs: np.ndarray, y: np.ndarray, clip: np.ndarray):
    """Average frame probabilities per clip: closer to how the app sees a sound."""
    ids = np.unique(clip)
    P = np.stack([probs[clip == c].mean(axis=0) for c in ids])
    Y = np.array([y[clip == c][0] for c in ids])
    return P, Y


# ---------------- model facts ----------------

def count_parameters(model) -> dict:
    """Learned numbers in the head. The scaler's mean/scale are fitted but not trained."""
    trainable, scaler = 0, 0
    for _, step in model.steps:
        if isinstance(step, StandardScaler):
            scaler += step.mean_.size + step.scale_.size
        elif isinstance(step, LogisticRegression):
            trainable += step.coef_.size + step.intercept_.size
        elif isinstance(step, MLPClassifier):
            trainable += sum(w.size for w in step.coefs_) + sum(b.size for b in step.intercepts_)
    return {"head_trainable": int(trainable), "head_scaler": int(scaler)}


def model_size_kb(model) -> float:
    import io

    import joblib

    buf = io.BytesIO()
    joblib.dump(model, buf)
    return round(buf.tell() / 1024, 1)


def count_backbone_parameters() -> int | None:
    """YAMNet's own weight count (loads it from the local cache). None if unavailable."""
    try:
        from backend.model import YamnetBackbone

        m = YamnetBackbone()._model
        return int(sum(int(np.prod(v.shape)) for v in m.variables))
    except Exception:
        return None


# ---------------- metrics ----------------

def pick_thresholds(P: np.ndarray, Y: np.ndarray, classes: list[str]) -> dict[str, float]:
    """Lowest threshold per category that reaches the precision target."""
    out = {}
    for cat in CATEGORIES:
        j = classes.index(cat)
        best = 0.6
        for thr in np.arange(0.2, 0.96, 0.05):
            pred = P[:, j] >= thr
            if pred.sum() == 0:
                break
            if float((Y[pred] == cat).mean()) >= PRECISION_TARGET:
                best = float(round(thr, 2))
                break
        out[cat] = best
    return out


def summarize(P, Y, classes) -> dict:
    pred = np.array([classes[i] for i in P.argmax(axis=1)])
    labels = list(ALL_CLASSES)
    return {
        "accuracy": float((pred == Y).mean()),
        "macro_precision": float(precision_score(Y, pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(Y, pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(Y, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(Y, pred, labels=labels, average="weighted", zero_division=0)),
    }


def report(P, Y, classes, thresholds) -> dict:
    pred = np.array([classes[i] for i in P.argmax(axis=1)])
    labels = list(ALL_CLASSES)
    p, r, f, s = precision_recall_fscore_support(Y, pred, labels=labels, zero_division=0)
    cm = confusion_matrix(Y, pred, labels=labels)
    bg = Y == BACKGROUND
    false_alarms = {}
    for cat in CATEGORIES:
        j = classes.index(cat)
        false_alarms[cat] = float((P[bg, j] >= thresholds[cat]).mean()) if bg.any() else None
    ap = {}
    for c in labels:
        if (Y == c).any():
            ap[c] = float(average_precision_score(Y == c, P[:, classes.index(c)]))
    return {
        **summarize(P, Y, classes),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "support": int(s[i]), "average_precision": ap.get(c)}
                      for i, c in enumerate(labels)},
        "confusion": {"labels": labels, "matrix": cm.tolist()},
        "background_false_alarm_rate": false_alarms,
    }


def threshold_curves(P, Y, classes) -> dict:
    """Precision, recall and F1 for each category as the alert threshold moves."""
    thr = np.round(np.arange(0.05, 0.96, 0.05), 2)
    out = {"thresholds": thr.tolist()}
    for cat in CATEGORIES:
        j = classes.index(cat)
        truth = Y == cat
        prec, rec, f1 = [], [], []
        for t in thr:
            fired = P[:, j] >= t
            tp = int((fired & truth).sum())
            pr = tp / fired.sum() if fired.sum() else 1.0
            rc = tp / truth.sum() if truth.sum() else 0.0
            prec.append(round(float(pr), 4))
            rec.append(round(float(rc), 4))
            f1.append(round(float(2 * pr * rc / (pr + rc)) if pr + rc else 0.0, 4))
        out[cat] = {"precision": prec, "recall": rec, "f1": f1}
    return out


def learning_curve(model, needs_oversample, X, y, clip, tr, va, seed) -> dict:
    """Retrain on growing slices of the training data (whole clips at a time)."""
    rng = np.random.default_rng(seed)
    train_clips = np.unique(clip[tr])
    rng.shuffle(train_clips)
    out = {"fraction": [], "clips": [], "train": [], "val": []}
    for frac in LEARNING_CURVE_FRACTIONS:
        keep = set(train_clips[: max(1, int(len(train_clips) * frac))].tolist())
        m = tr & np.isin(clip, list(keep))
        if len(np.unique(y[m])) < len(ALL_CLASSES):
            continue  # too small to contain every class
        mdl = clone(model)
        fit(mdl, X[m], y[m], needs_oversample, rng)
        classes = list(mdl.classes_)
        Pt, Yt = clip_level(mdl.predict_proba(X[m]), y[m], clip[m])
        Pv, Yv = clip_level(mdl.predict_proba(X[va]), y[va], clip[va])
        out["fraction"].append(frac)
        out["clips"].append(len(keep))
        out["train"].append(summarize(Pt, Yt, classes))
        out["val"].append(summarize(Pv, Yv, classes))
        print(f"    {frac:>4.0%} of training clips: val macro-F1 {out['val'][-1]['macro_f1']:.3f}")
    return out


# ---------------- charts ----------------

def get_plt():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("matplotlib isn't installed, so no charts (pip install matplotlib). Tables are still saved.")
        return None


def plot_confusion(plt, cm, labels, path: Path, normalized: bool, title: str) -> None:
    cm = np.asarray(cm, float)
    shown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalized else cm
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalized else max(1, shown.max()))
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = shown[i, j]
            txt = f"{v:.0%}" if normalized else f"{int(v)}"
            dark = v > (0.5 if normalized else shown.max() / 2)
            ax.text(j, i, txt, ha="center", va="center", color="white" if dark else "black", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_threshold_curves(plt, curves: dict, chosen: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, len(CATEGORIES), figsize=(13, 4), sharey=True)
    t = curves["thresholds"]
    for ax, cat in zip(axes, CATEGORIES):
        c = curves[cat]
        ax.plot(t, c["precision"], label="Precision", color="#2f6fdb")
        ax.plot(t, c["recall"], label="Recall", color="#d9a400")
        ax.plot(t, c["f1"], label="F1", color="#1b1f24", linewidth=2.2)
        ax.axvline(chosen[cat], color="#7a808a", linestyle="--", linewidth=1)
        ax.text(chosen[cat], 0.03, f" used: {chosen[cat]}", color="#5b616b", fontsize=8)
        ax.set_title(cat)
        ax.set_xlabel("Alert threshold")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Score (test clips)")
    axes[0].legend(loc="lower left", frameon=False)
    fig.suptitle("Precision, recall and F1 vs alert threshold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pr_curves(plt, P, Y, classes, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    for c in ALL_CLASSES:
        if not (Y == c).any():
            continue
        j = classes.index(c)
        prec, rec, _ = precision_recall_curve(Y == c, P[:, j])
        ap = average_precision_score(Y == c, P[:, j])
        ax.plot(rec, prec, label=f"{c} (AP {ap:.2f})", color=COLORS[c], linewidth=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=False)
    ax.set_title("Precision-recall curves (test clips)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curves(plt, lc: dict, path: Path) -> None:
    if not lc["fraction"]:
        return
    x = lc["clips"]
    metrics = (("accuracy", "Accuracy"), ("macro_precision", "Precision (macro)"), ("macro_f1", "F1 (macro)"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (key, title) in zip(axes, metrics):
        ax.plot(x, [m[key] for m in lc["train"]], marker="o", label="Training", color="#7a808a")
        ax.plot(x, [m[key] for m in lc["val"]], marker="o", label="Validation", color="#2f6fdb", linewidth=2.2)
        ax.set_title(title)
        ax.set_xlabel("Training clips")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="lower right", frameon=False)
    fig.suptitle("Learning curves: does more data still help?")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curve(plt, model, path: Path) -> bool:
    mlp = model.steps[-1][1]
    if not isinstance(mlp, MLPClassifier):
        return False
    fig, ax1 = plt.subplots(figsize=(6.4, 4))
    ax1.plot(mlp.loss_curve_, color="#1b1f24", label="Training loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training loss")
    ax1.grid(alpha=0.25)
    if getattr(mlp, "validation_scores_", None):
        ax2 = ax1.twinx()
        ax2.plot(mlp.validation_scores_, color="#2f6fdb", label="Validation accuracy (frames)")
        ax2.set_ylabel("Validation accuracy")
        ax2.set_ylim(0, 1.02)
        fig.legend(loc="center right", frameon=False)
    ax1.set_title("Neural network training")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# ---------------- tables and report ----------------

def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def markdown(m: dict) -> str:
    t = m["test_clip"]
    pct = lambda v: "n/a" if v is None else f"{v:.1%}"
    lines = ["# Haptilisten model report\n",
             f"Model: **{m['chosen']}**, trained {m['trained_at']}\n",
             f"Test clips: accuracy **{t['accuracy']:.1%}**, macro precision **{t['macro_precision']:.3f}**, "
             f"macro recall **{t['macro_recall']:.3f}**, macro F1 **{t['macro_f1']:.3f}**\n"]

    if m.get("comparison"):
        lines += ["## All models\n",
                  "Chosen by validation macro F1; test numbers are shown for reference.\n",
                  "| Model | Val F1 | Test accuracy | Test precision | Test recall | Test F1 | "
                  "Head parameters | Total with YAMNet | Size | Train time |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in m["comparison"]:
            star = " (chosen)" if r["model"] == m["chosen"] else ""
            total = f"{r['total_parameters']:,}" if r["total_parameters"] else "n/a"
            lines.append(
                f"| {r['model']}{star} | {r['val_macro_f1']:.3f} | {r['test_accuracy']:.1%} | "
                f"{r['test_macro_precision']:.3f} | {r['test_macro_recall']:.3f} | {r['test_macro_f1']:.3f} | "
                f"{r['head_trainable_parameters']:,} | {total} | {r['size_kb']} KB | {r['train_seconds']} s |")
        lines.append("")

    lines += ["## Per class (test clips)\n",
              "| Class | Precision | Recall | F1 | Avg precision | Clips |", "|---|---|---|---|---|---|"]
    for c, v in t["per_class"].items():
        ap = "n/a" if v.get("average_precision") is None else f"{v['average_precision']:.2f}"
        lines.append(f"| {c} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} | {ap} | {v['support']} |")

    lines += ["\n## Confusion matrix (rows = true, columns = predicted)\n",
              "| | " + " | ".join(ALL_CLASSES) + " |", "|---" * (len(ALL_CLASSES) + 1) + "|"]
    for c, row in zip(ALL_CLASSES, t["confusion"]["matrix"]):
        lines.append(f"| **{c}** | " + " | ".join(map(str, row)) + " |")

    lines.append("\n## False alerts on background clips\n")
    for c, v in t["background_false_alarm_rate"].items():
        lines.append(f"- {c}: {pct(v)} (threshold {m['thresholds'][c]})")

    if m.get("data"):
        d = m["data"]
        lines += ["\n## Data\n",
                  f"- Embedding frames: {d['frames']['train']:,} train, {d['frames']['val']:,} val, "
                  f"{d['frames']['test']:,} test",
                  f"- Clips: {d['clips']['train']:,} train, {d['clips']['val']:,} val, {d['clips']['test']:,} test",
                  f"- Embedding size: {d['embedding_dim']}"]
    if m.get("charts"):
        lines += ["\n## Charts\n"] + [f"![{c}]({c})" for c in m["charts"]]
    return "\n".join(lines) + "\n"


# ---------------- main ----------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", type=Path, default=Path("data/embeddings.npz"))
    ap.add_argument("--out", type=Path, default=Path("models"), help="where the model is saved")
    ap.add_argument("--results", type=Path, default=Path("results"), help="where results folders go")
    ap.add_argument("--no-learning-curve", action="store_true", help="skip learning curves (faster)")
    ap.add_argument("--no-backbone-count", action="store_true", help="don't load YAMNet to count its weights")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import joblib

    d = np.load(args.embeddings)
    X, y, split, clip = d["X"].astype(np.float32), d["y"], d["split"], d["clip"]
    aug = d["aug"] if "aug" in d else np.zeros(len(y), int)
    rng = np.random.default_rng(args.seed)
    tr, va, te = split == "train", (split == "val") & (aug == 0), (split == "test") & (aug == 0)
    for name, mask in (("train", tr), ("val", va), ("test", te)):
        missing = set(ALL_CLASSES) - set(np.unique(y[mask]))
        if missing:
            raise SystemExit(f"The {name} split has no examples of {sorted(missing)}. Add more data.")

    run_dir = args.results / time.strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    backbone_params = None if args.no_backbone_count else count_backbone_parameters()

    # 1. Train and score every candidate
    print("Training candidates...")
    comparison, fitted = [], {}
    for name, model, needs_oversample in candidates(args.seed):
        secs = fit(model, X[tr], y[tr], needs_oversample, rng)
        classes = list(model.classes_)
        Pv, Yv = clip_level(model.predict_proba(X[va]), y[va], clip[va])
        Pt, Yt = clip_level(model.predict_proba(X[te]), y[te], clip[te])
        val, test = summarize(Pv, Yv, classes), summarize(Pt, Yt, classes)
        params = count_parameters(model)
        comparison.append({
            "model": name,
            "val_accuracy": round(val["accuracy"], 4), "val_macro_f1": round(val["macro_f1"], 4),
            "test_accuracy": round(test["accuracy"], 4),
            "test_macro_precision": round(test["macro_precision"], 4),
            "test_macro_recall": round(test["macro_recall"], 4),
            "test_macro_f1": round(test["macro_f1"], 4),
            "test_weighted_f1": round(test["weighted_f1"], 4),
            "head_trainable_parameters": params["head_trainable"],
            "head_scaler_values": params["head_scaler"],
            "backbone_parameters": backbone_params,
            "total_parameters": (params["head_trainable"] + backbone_params) if backbone_params else None,
            "size_kb": model_size_kb(model),
            "train_seconds": round(secs, 1),
        })
        fitted[name] = (model, needs_oversample)
        print(f"  {name:16} val F1 {val['macro_f1']:.3f}  test F1 {test['macro_f1']:.3f}  "
              f"{params['head_trainable']:,} params  ({secs:.0f}s)")

    # 2. Pick by validation only, then measure on test
    chosen = max(comparison, key=lambda r: r["val_macro_f1"])["model"]
    model, needs_oversample = fitted[chosen]
    classes = list(model.classes_)
    Pv, Yv = clip_level(model.predict_proba(X[va]), y[va], clip[va])
    thresholds = pick_thresholds(Pv, Yv, classes)
    Pt, Yt = clip_level(model.predict_proba(X[te]), y[te], clip[te])
    test = report(Pt, Yt, classes, thresholds)
    curves = threshold_curves(Pt, Yt, classes)

    lc = None
    if not args.no_learning_curve:
        print(f"Learning curve for {chosen}...")
        lc = learning_curve(model, needs_oversample, X, y, clip, tr, va, args.seed)

    # 3. Charts (from the model as trained on the training split)
    charts = []
    plt = get_plt()
    if plt:
        cm = test["confusion"]["matrix"]
        plot_confusion(plt, cm, list(ALL_CLASSES), run_dir / "confusion_matrix.png", False,
                       f"Confusion matrix, test clips ({chosen})")
        plot_confusion(plt, cm, list(ALL_CLASSES), run_dir / "confusion_matrix_normalized.png", True,
                       "Confusion matrix, % of each true class")
        plot_threshold_curves(plt, curves, thresholds, run_dir / "threshold_curves.png")
        plot_pr_curves(plt, Pt, Yt, classes, run_dir / "precision_recall_curves.png")
        charts = ["confusion_matrix.png", "confusion_matrix_normalized.png",
                  "threshold_curves.png", "precision_recall_curves.png"]
        if lc and lc["fraction"]:
            plot_learning_curves(plt, lc, run_dir / "learning_curves.png")
            charts.append("learning_curves.png")
        if plot_training_curve(plt, model, run_dir / "training_curve.png"):
            charts.append("training_curve.png")

    # 4. Refit the chosen model on train + val and save it for the app
    trva = tr | (split == "val")
    fit(model, X[trva], y[trva], needs_oversample, rng)

    metrics = {
        "chosen": chosen, "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        "thresholds": thresholds, "test_clip": test, "comparison": comparison,
        "threshold_curves": curves, "learning_curve": lc, "charts": charts,
        "data": {
            "frames": {s: int((split == s).sum()) for s in ("train", "val", "test")},
            "clips": {s: int(len(np.unique(clip[split == s]))) for s in ("train", "val", "test")},
            "embedding_dim": int(X.shape[1]),
        },
        "counts": {s: int((split == s).sum()) for s in ("train", "val", "test")},
    }
    summary = f"{chosen}; test accuracy {test['accuracy']:.1%}, macro F1 {test['macro_f1']:.3f}"

    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "classes": list(model.classes_),
                 "meta": {"thresholds": thresholds, "summary": summary, "metrics": metrics}},
                args.out / "head.joblib")
    md = markdown(metrics)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (args.out / "report.md").write_text(md)

    write_csv(run_dir / "model_comparison.csv", comparison)
    write_csv(run_dir / "per_class_metrics.csv", [
        {"class": c, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in vals.items()},
         "background_false_alarm_rate": test["background_false_alarm_rate"].get(c)}
        for c, vals in test["per_class"].items()])
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (run_dir / "summary.md").write_text(md)

    print("\n" + md)
    print(f"Model saved to {args.out / 'head.joblib'} (restart the server to use it)")
    print(f"Results saved to {run_dir}/")


if __name__ == "__main__":
    main()