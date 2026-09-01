#!/usr/bin/env python3
"""
sample_docs.py — pull N sample documents from every downloaded dataset.

A data-quality eyeball before pre-tokenising: confirms each source's real
schema, which field carries the text, and whether the text is what the audit
claims it is.

    python sample_docs.py                  # 10 samples each -> samples.json + console
    python sample_docs.py --n 3            # fewer
    python sample_docs.py --chars 2000     # longer excerpts

Reads only the head of each file — the 8.4 GB NyayaAnumana CSV is streamed from
inside its zip, never extracted.
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import io
import json
import os
import sys
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
csv.field_size_limit(20_000_000)

HUB = r"D:\SLM++\hf_cache\hub"


def snap(repo: str):
    d = glob.glob(os.path.join(HUB, "datasets--" + repo.replace("/", "--"),
                               "snapshots", "*"))
    return d[0] if d else None


def clean(v, chars):
    s = " ".join(str(v).split())
    if not chars:                      # 0 = keep the full document
        return s
    return s[:chars] + (" …" if len(s) > chars else "")


# ---------------------------------------------------------------- readers
def from_parquet(root, pattern, n):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(root, pattern)))
    if not files:
        return []
    pf = pq.ParquetFile(files[0])
    batch = next(pf.iter_batches(batch_size=max(n, 8)))
    return batch.to_pylist()[:n]


def from_csv(path, n):
    out = []
    with io.open(path, encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            out.append(row)
            if len(out) >= n:
                break
    return out


def from_jsonl(path, n):
    out = []
    with io.open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
            if len(out) >= n:
                break
    return out


def from_zip_csv(zip_path, member_match, n):
    """Stream the head of a CSV inside a zip without extracting it."""
    with zipfile.ZipFile(zip_path) as z:
        members = [i for i in z.infolist() if member_match in i.filename]
        if not members:
            return []
        with z.open(members[0]) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
            out = []
            for row in csv.DictReader(text):
                out.append(row)
                if len(out) >= n:
                    break
            return out


def from_zip_any(zip_path, n):
    """First data member of a zip, csv or json."""
    with zipfile.ZipFile(zip_path) as z:
        members = [i for i in z.infolist()
                   if not i.is_dir() and i.file_size > 1000]
        if not members:
            return []
        m = sorted(members, key=lambda i: -i.file_size)[0]
        with z.open(m) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
            head = text.read(4_000_000)
        if m.filename.lower().endswith(".json"):
            try:
                obj = json.loads(head)
                return (obj if isinstance(obj, list) else [obj])[:n]
            except Exception:
                pass
        out = []
        for row in csv.DictReader(io.StringIO(head)):
            out.append(row)
            if len(out) >= n:
                break
        return out


# ---------------------------------------------------------------- sources
def collect(n, chars):
    S = []

    r = snap("L-NLProc/NyayaAnumana-Classification-Data")
    if r:
        S.append(("NyayaAnumana", "the one CSV the audit says to use",
                  from_zip_csv(os.path.join(r, "train", "binary_multi_train.zip"),
                               "daily_orders_multi.csv", n)))

    r = snap("Immanuel30303/Indian-High-Court-Judgments-all")
    if r:
        S.append(("High Court judgments", "instruction/output — SFT-shaped",
                  from_parquet(r, os.path.join("data", "*.parquet"), n)))

    r = snap("Exploration-Lab/IL-TUR")
    if r:
        S.append(("IL-TUR cjpe/multi_train", "judgment prediction",
                  from_parquet(r, os.path.join("cjpe", "multi_train-*.parquet"), n)))
        S.append(("IL-TUR lsi/train", "statute identification",
                  from_parquet(r, os.path.join("lsi", "train-*.parquet"), n)))

    r = snap("L-NLProc/InLegalLlama-training-data")
    if r:
        S.append(("InLegalLlama CPT", "38k SC + 100k HC, continued pretraining",
                  from_zip_any(os.path.join(r, "For CPT", "Train_data.zip"), n)))

    r = snap("L-NLProc/VidhikDastaavej")
    if r:
        S.append(("VidhikDastaavej", "anonymised document generation",
                  from_csv(os.path.join(r, "final_anonymized_docgen_train.csv"), n)))

    r = snap("opennyaiorg/InJudgements_dataset")
    if r:
        S.append(("InJudgements", "Indian Kanoon judgments 1950-2017",
                  from_parquet(r, os.path.join("data", "*.parquet"), n)))

    r = snap("L-NLProc/TathyaNyaya-and-FactLegalLlama-NyayaFacts-Datasets")
    if r:
        S.append(("TathyaNyaya NyayaFacts", "factual judgment prediction",
                  from_csv(os.path.join(r, "train_multi.csv"), n)))

    r = snap("sukantan/nyaya-acts")
    if r:
        S.append(("India Code statutes", "central Acts, section by section",
                  from_parquet(r, os.path.join("data", "*.parquet"), n)))

    r = snap("nandhakumarg/IPC_and_BNS_transformation")
    if r:
        raw = from_csv(os.path.join(r, "IPC and BNS transformation .csv"), n)
        parsed = []
        for row in raw:
            try:
                d = ast.literal_eval(row["response"])
                d["_prompt"] = row.get("prompts", "")
                parsed.append(d)
            except Exception:
                parsed.append(row)
        S.append(("IPC to BNS mapping", "563 pairs incl. both statute texts", parsed))

    r = snap("iamhimanshu95/bns-statutory-triage-sft")
    if r:
        S.append(("BNS scenarios", "scenario -> BNS section reasoning",
                  from_jsonl(os.path.join(r, "bns_ipc_dataset_raw.jsonl"), n)))

    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--chars", type=int, default=900)
    ap.add_argument("--out", default=r"D:\SLM++\samples.json")
    ap.add_argument("--csv", default=r"D:\SLM++\samples.csv",
                    help="long-format CSV: source, doc, field, chars, value")
    args = ap.parse_args()

    sources = collect(args.n, args.chars)
    dump = []
    for name, note, docs in sources:
        keys = list(docs[0].keys()) if docs else []
        print(f"\n{'='*78}\n{name}   —   {note}")
        print(f"  {len(docs)} samples | fields: {keys}")
        if docs:
            longest = max(keys, key=lambda k: len(str(docs[0].get(k, ""))))
            print(f"  longest field: '{longest}'")
            print(f"  [1] {clean(docs[0].get(longest, ''), 300)}")
        dump.append(dict(source=name, note=note, fields=keys,
                         docs=[{k: clean(v, args.chars) for k, v in d.items()}
                               for d in docs]))

    with io.open(args.out, "w", encoding="utf-8") as fh:
        json.dump(dump, fh, ensure_ascii=False, indent=1)
    with io.open(args.csv, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL)
        w.writerow(["source", "doc", "field", "is_main_text", "chars", "value"])
        nrows = 0
        for blk in dump:
            for i2, doc in enumerate(blk["docs"], 1):
                main = max(doc, key=lambda k: len(str(doc[k]))) if doc else ""
                for k, v in doc.items():
                    v = str(v)
                    w.writerow([blk["source"], i2, k,
                                "1" if k == main else "0", len(v), v])
                    nrows += 1
    print("  csv  -> " + args.csv + "  (" + str(nrows) + " field rows)")
    total = sum(len(d["docs"]) for d in dump)
    print(f"\n{'='*78}\n{total} samples from {len(dump)} sources -> {args.out}")


if __name__ == "__main__":
    main()
