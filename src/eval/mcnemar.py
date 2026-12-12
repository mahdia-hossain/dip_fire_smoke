import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import binom

from src.deep.data import CLASSES

OUT = ROOT / "outputs"
STAGES = r"^e0[5-9]"
DEFAULT_REF = "e07d_mobilevit_adaptive_noiseaug/run_20261111_153248"
KEYS = ["path", "rel_path", "image_path", "image", "file", "filepath", "id"]
TRUE = ["label", "y_true", "true", "true_label", "target"]
PRED = ["pred", "y_pred", "pred_label", "prediction", "predicted"]
EMPTY = pd.DataFrame(columns=["key", "split", "correct", "run"])


def pick(cols, names):
    hit = [c for c in names if c in cols]
    return hit[0] if hit else None


def as_name(s):
    v = s.astype(str)
    num = v.str.fullmatch(r"\d+").to_numpy()
    idx = pd.to_numeric(v, errors="coerce").fillna(0).astype(int).clip(0, len(CLASSES) - 1).to_numpy()
    return np.where(num, np.array(CLASSES)[idx], v.str.lower().to_numpy())


def load(p):
    d = pd.read_csv(p, keep_default_na=False)
    c = [pick(d.columns, n) for n in (KEYS, TRUE, PRED, ["split"])]
    if None in c:
        print(f"skipped {p.relative_to(OUT).as_posix()} (columns: {list(d.columns)})")
        return EMPTY
    k, t, y, s = c
    folder = p.parent.relative_to(OUT).as_posix()
    run = folder + ("/" + d["model"].astype(str) if "model" in d.columns and d["model"].nunique() > 1 else "")
    return pd.DataFrame({"key": d[k].astype(str), "split": d[s].astype(str),
                         "correct": as_name(d[t]) == as_name(d[y]), "run": run})


def compare(ref, other):
    m = ref.merge(other, on=["key", "split"], suffixes=("_ref", "_other"))
    m["ref_only"] = m["correct_ref"] & ~m["correct_other"]
    m["other_only"] = ~m["correct_ref"] & m["correct_other"]
    g = m.groupby("split").agg(images=("key", "size"), ref_acc=("correct_ref", "mean"),
                               other_acc=("correct_other", "mean"), ref_only=("ref_only", "sum"),
                               other_only=("other_only", "sum")).reset_index()
    n = g["ref_only"] + g["other_only"]
    g["p_value"] = np.minimum(1.0, 2 * binom.cdf(np.minimum(g["ref_only"], g["other_only"]), n, 0.5))
    g.insert(0, "other", other["run"].iat[0])
    return g


def holm(p):
    o = np.argsort(p.to_numpy())
    m = len(p)
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p.to_numpy()[o]))
    out = np.empty(m)
    out[o] = adj
    return pd.Series(out, index=p.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    files = sorted(f for f in OUT.glob("*/run_*/records.csv") if pd.Series([f.parent.parent.name]).str.match(STAGES).iat[0])
    if not files:
        sys.exit(f"No classifier records.csv found under {OUT}")
    data = pd.concat(map(load, files), ignore_index=True)
    data["correct"] = data["correct"].astype(bool)
    runs = data.groupby("run").agg(images=("key", "size"),
                                   splits=("split", lambda s: ",".join(sorted(s.unique())))).reset_index()
    print(runs.to_string(index=False))
    if a.list:
        return
    if a.ref not in set(data["run"]):
        sys.exit(f"--ref {a.ref} is not in the list above")
    ref = data[data["run"] == a.ref].drop(columns="run")
    res = pd.concat(map(lambda g: compare(ref, g[1]), data[data["run"] != a.ref].groupby("run")), ignore_index=True)
    res["p_holm"] = res.groupby("split")["p_value"].transform(holm)
    res["significant_0.05"] = res["p_holm"] < 0.05
    res["better"] = np.select([~res["significant_0.05"], res["ref_only"] > res["other_only"]],
                              ["no real difference", "ref"], "other")
    res[["ref_acc", "other_acc"]] = res[["ref_acc", "other_acc"]].round(4)
    run_dir = OUT / "e13_mcnemar" / f"run_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(run_dir / "mcnemar.csv", index=False)
    (run_dir / "mcnemar.md").write_text(res.to_markdown(index=False), encoding="utf-8")
    runs.to_csv(run_dir / "runs_found.csv", index=False)
    (run_dir / "meta.json").write_text(json.dumps({"ref": a.ref, "test": "exact McNemar (binomial, two-sided)",
                                                   "correction": "Holm within each split", "alpha": 0.05,
                                                   "files": [f.relative_to(OUT).as_posix() for f in files]},
                                                  indent=2), encoding="utf-8")
    print(res.to_string(index=False))
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
