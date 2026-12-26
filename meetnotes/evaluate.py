"""Score generated notes against the AMI human summary.

Matching: each generated item is paired with at most one reference sentence of
the same category, greedily by similarity, above a threshold.
- token: content-word F1 (no dependencies, used in CI)
- embed: cosine similarity with sentence-transformers (pip install sentence-transformers)

Edits = generated items with no match (the user deletes them)
      + reference items with no match (the user adds them).
"""
from __future__ import annotations

import re

from .schema import CATEGORIES, Notes

STOPWORDS = set("""a an the and or but of to in on at for with by from is are was were be been it this that
they them their we our you your he she his her i me my so as about will would should could can do did does
also then than there here which who what when how not no yes um uh okay ok just like going gonna""".split())

THRESHOLDS = {"token": 0.25, "embed": 0.55}


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def token_f1(a: str, b: str) -> float:
    wa, wb = content_words(a), content_words(b)
    if not wa or not wb:
        return 0.0
    common = 0
    pool = list(wb)
    for w in wa:
        if w in pool:
            pool.remove(w)
            common += 1
    if common == 0:
        return 0.0
    p, r = common / len(wa), common / len(wb)
    return 2 * p * r / (p + r)


class Matcher:
    def __init__(self, method: str = "token"):
        self.method = method
        self.threshold = THRESHOLDS[method]
        self._model = None

    def similarity(self, preds: list[str], refs: list[str]) -> list[list[float]]:
        if self.method == "token":
            return [[token_f1(p, r) for r in refs] for p in preds]
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer("all-MiniLM-L6-v2")
        if not preds or not refs:
            return [[0.0] * len(refs) for _ in preds]
        ep = self._model.encode(preds, normalize_embeddings=True)
        er = self._model.encode(refs, normalize_embeddings=True)
        return (ep @ er.T).tolist()

    def match(self, preds: list[str], refs: list[str]) -> list[tuple[int, int, float]]:
        sim = self.similarity(preds, refs)
        pairs = sorted(((sim[i][j], i, j) for i in range(len(preds)) for j in range(len(refs))), reverse=True)
        used_p, used_r, out = set(), set(), []
        for s, i, j in pairs:
            if s < self.threshold:
                break
            if i not in used_p and j not in used_r:
                used_p.add(i)
                used_r.add(j)
                out.append((i, j, round(s, 3)))
        return out


def _prf(tp: int, n_pred: int, n_ref: int) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f, 3)


def score(notes: Notes, reference: dict[str, list[str]], matcher: Matcher) -> dict:
    row, tp_all, pred_all, ref_all = {}, 0, 0, 0
    for cat in CATEGORIES:
        preds = [i.text for i in getattr(notes, cat)]
        refs = reference.get(cat, [])
        tp = len(matcher.match(preds, refs))
        row[f"{cat}_p"], row[f"{cat}_r"], row[f"{cat}_f1"] = _prf(tp, len(preds), len(refs))
        row[f"{cat}_pred"], row[f"{cat}_ref"] = len(preds), len(refs)
        tp_all, pred_all, ref_all = tp_all + tp, pred_all + len(preds), ref_all + len(refs)
    row["precision"], row["recall"], row["f1"] = _prf(tp_all, pred_all, ref_all)
    row["edits"] = (pred_all - tp_all) + (ref_all - tp_all)
    items = list(notes.items())
    grounded = [i.grounded for _, i in items if i.grounded is not None]
    row["grounded_rate"] = round(sum(grounded) / len(grounded), 3) if grounded else None
    row["n_items"] = len(items)
    return row
