#!/usr/bin/env python3
"""
build_corpus.py — convert every downloaded source to ONE schema, clean it, and
write parquet plus a manifest.

Implements Section 5.1 (schema) and 5.4 (clean) of the Data & Execution Plan,
with source-specific rules added from the data-quality audit — the generic
filters in 5.5 do not catch what we found (see RULES below).

    python build_corpus.py --limit 500        # smoke test, a few hundred docs each
    python build_corpus.py                    # full conversion
    python build_corpus.py --only nyayaanumana

Writes:
    data/clean/<source>__<subset>.parquet
    data/manifest.json      per-source doc/char/token counts - show this to the instructors
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import io
import json
import os
import re
import sys
import unicodedata
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
csv.field_size_limit(20_000_000)

HUB = r"D:\SLM++\hf_cache\hub"
OUTDIR = r"D:\SLM++\data\clean"
MANIFEST = r"D:\SLM++\data\manifest.json"

SCHEMA = pa.schema([
    ("id", pa.string()), ("text", pa.string()), ("source", pa.string()),
    ("subset", pa.string()), ("court", pa.string()), ("year", pa.int32()),
    ("url", pa.string()), ("license", pa.string()), ("slice", pa.string()),
])

# ---------------------------------------------------------------- 5.4 clean
DROP_LINE = [re.compile(p, re.I) for p in [
    r"^\s*Page \d+ of \d+\s*$",
    r"^\s*\d{1,3}\s*$",
    r"^\s*Signature Not Verified",
    r"^\s*Digitally signed by",
    r"^\s*Signing Date:",
    r"^\s*Reason:\s*$",
    r"^\s*(WWW\.LIVELAW\.IN|www\.\S+\.com)\s*$",
]]
# audit finding: NyayaAnumana and InLegalLlama lose the space after a full stop
# ("in 1978.He was given"), ~35 instances per 10 documents.
NOSPACE = re.compile(r"(?<=[a-z])\.(?=[A-Z])")
YEAR_IN_TEXT = re.compile(r"\b(19[4-9]\d|20[0-2]\d)\b")


def clean(text: str, fix_spacing: bool = False) -> str:
    text = unicodedata.normalize("NFKC", str(text)).replace("\x00", "")
    lines = [l for l in text.splitlines() if not any(p.search(l) for p in DROP_LINE)]
    text = "\n".join(lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    if fix_spacing:
        text = NOSPACE.sub(". ", text)
    return text.strip()


def snap(repo):
    d = glob.glob(os.path.join(HUB, "datasets--" + repo.replace("/", "--"),
                               "snapshots", "*"))
    return d[0] if d else None


THIS_YEAR = 2026


def year_of(text):
    """Derive the year from the document, never from the filename.

    Audit finding: the High Court set's year_1950 file holds 2001-2003
    judgments, and its instruction text repeats the filename's year as fact.

    Uses the most frequent plausible year, not the maximum - taking the max
    produced impossible values (2028, 2029) from case numbers that look like
    years.
    """
    from collections import Counter
    m = [int(y) for y in YEAR_IN_TEXT.findall(text[:3000])
         if 1940 <= int(y) <= THIS_YEAR]
    if not m:
        return None
    c = Counter(m)
    top = c.most_common(1)[0][1]
    return max(y for y, n in c.items() if n == top)


# ---------------------------------------------------------------- readers
def rd_parquet(root, pattern, field, limit=None):
    n = 0
    for f in sorted(glob.glob(os.path.join(root, pattern))):
        for b in pq.ParquetFile(f).iter_batches(batch_size=1000):
            for row in b.to_pylist():
                yield row
                n += 1
                if limit and n >= limit:
                    return


def rd_zip_csv(zp, match, limit=None):
    with zipfile.ZipFile(zp) as z:
        ms = [i for i in z.infolist() if match in i.filename]
        if not ms:
            return
        with z.open(ms[0]) as raw:
            n = 0
            for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8",
                                                       errors="replace")):
                yield row
                n += 1
                if limit and n >= limit:
                    return


def rd_csv(path, limit=None):
    with io.open(path, encoding="utf-8", errors="replace", newline="") as fh:
        for n, row in enumerate(csv.DictReader(fh)):
            yield row
            if limit and n + 1 >= limit:
                return


def rd_jsonl(path, limit=None):
    with io.open(path, encoding="utf-8", errors="replace") as fh:
        for n, line in enumerate(fh):
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except Exception:
                    pass
            if limit and n + 1 >= limit:
                return


# ---------------------------------------------------------------- sources
# 'note' records WHY a rule exists so nobody silently undoes it later.
def sources(limit):
    S = []

    r = snap("L-NLProc/NyayaAnumana-Classification-Data")
    if r:
        S.append(dict(
            source="nyayaanumana", subset="all_courts", slice="indian_legal",
            license="research (see card)", fix_spacing=True,
            note="only the daily_orders_multi CSV - the other members are nested subsets",
            rows=rd_zip_csv(os.path.join(r, "train", "binary_multi_train.zip"),
                            "daily_orders_multi.csv", limit),
            text=lambda x: x.get("text", ""), doc_id=lambda x: x.get("filename", "")))

    r = snap("L-NLProc/InLegalLlama-training-data")
    if r:
        S.append(dict(
            source="inlegalllama", subset="cpt", slice="indian_legal",
            license="research (see card)", fix_spacing=True,
            note="38k SC + 100k HC, purpose-built for continued pretraining",
            rows=_zipany(os.path.join(r, "For CPT", "Train_data.zip"), limit),
            text=lambda x: max((v for v in x.values() if isinstance(v, str)),
                               key=len, default="")))

    r = snap("opennyaiorg/InJudgements_dataset")
    if r:
        S.append(dict(
            source="injudgements", subset="kanoon", slice="indian_legal",
            license="see card", fix_spacing=True,
            note="cleanest full judgments in the set; real court/url metadata",
            rows=rd_parquet(r, os.path.join("data", "*.parquet"), "Text", limit),
            text=lambda x: x.get("Text", ""),
            court=lambda x: x.get("Court_Name_Normalized") or x.get("Court_Name"),
            url=lambda x: x.get("Doc_url")))

    r = snap("Immanuel30303/Indian-High-Court-Judgments-all")
    if r:
        S.append(dict(
            source="highcourt", subset="hc", slice="indian_legal",
            license="see card", fix_spacing=True,
            note="AUDIT: 'instruction' is ONE template with a filename-derived year "
                 "that is wrong pre-2016 (year_1950 holds 2001-2003). Use 'output' "
                 "only; derive year from the text.",
            rows=rd_parquet(r, os.path.join("data", "*.parquet"), "output", limit),
            text=lambda x: x.get("output", "")))

    r = snap("Exploration-Lab/IL-TUR")
    if r:
        S.append(dict(
            source="iltur", subset="cjpe_train", slice="indian_legal_QUARANTINE",
            license="see card", fix_spacing=True,
            note="AUDIT: 97% of documents corrupted (con/cou/com -> 'company', "
                 "306k occurrences). QUARANTINED - do not pretrain until repaired.",
            rows=rd_parquet(r, os.path.join("cjpe", "multi_train-*.parquet"),
                            "text", limit),
            text=lambda x: x.get("text", "")))

    r = snap("L-NLProc/VidhikDastaavej")
    if r:
        S.append(dict(
            source="vidhikdastaavej", subset="docgen", slice="indian_legal_MASKED",
            license="research (see card)", fix_spacing=True,
            note="AUDIT: heavily anonymised ([ORG], [FAC]) - 134 placeholders per "
                 "10 docs. Pretraining on it teaches placeholder emission.",
            rows=rd_csv(os.path.join(r, "final_anonymized_docgen_train.csv"), limit),
            text=lambda x: x.get("Actual_Document", "")))

    r = snap("sukantan/nyaya-acts")
    if r:
        S.append(dict(
            source="indiacode", subset="central_acts", slice="statutes",
            license="public domain (India Code)", fix_spacing=True,
            note="53,788 sections. IPC-era, contains no BNS.",
            rows=rd_parquet(r, os.path.join("data", "*.parquet"),
                            "section_content", limit),
            text=lambda x: ((x.get("act_short_title") or "") + "\n" +
                            (x.get("section_title") or "") + "\n" +
                            (x.get("section_content") or "")),
            url=lambda x: x.get("section_href")))

    r = snap("L-NLProc/TathyaNyaya-and-FactLegalLlama-NyayaFacts-Datasets")
    if r:
        S.append(dict(
            source="tathyanyaya", subset="nyayafacts", slice="indian_legal",
            license="research (see card)", fix_spacing=True,
            note="facts + reasoning; SFT-shaped but the text is genuine",
            rows=rd_csv(os.path.join(r, "train_multi.csv"), limit),
            text=lambda x: x.get("text", "")))

    r = snap("nandhakumarg/IPC_and_BNS_transformation")
    if r:
        S.append(dict(
            source="ipc_bns_map", subset="mapping", slice="posttrain",
            license="see card", fix_spacing=True,
            note="563 pairs WITH both statute texts - the BNS bare-act source. "
                 "Post-training only. 13/13 spot-checks correct.",
            rows=rd_csv(os.path.join(r, "IPC and BNS transformation .csv"), limit),
            text=_ipcbns))

    r = snap("iamhimanshu95/bns-statutory-triage-sft")
    if r:
        S.append(dict(
            source="bns_scenarios", subset="raw", slice="posttrain",
            license="see card", fix_spacing=True,
            note="use raw.jsonl only - final_dense + skipped partition it exactly",
            rows=rd_jsonl(os.path.join(r, "bns_ipc_dataset_raw.jsonl"), limit),
            text=lambda x: (x.get("instruction", "") + "\n\n" + x.get("output", ""))))

    return S


def _zipany(zp, limit=None):
    with zipfile.ZipFile(zp) as z:
        m = sorted([i for i in z.infolist() if not i.is_dir()],
                   key=lambda i: -i.file_size)[0]
        with z.open(m) as raw:
            for n, row in enumerate(csv.DictReader(
                    io.TextIOWrapper(raw, encoding="utf-8", errors="replace"))):
                yield row
                if limit and n + 1 >= limit:
                    return


def _ipcbns(row):
    try:
        d = ast.literal_eval(row["response"])          # python repr, NOT json
    except Exception:
        return ""
    return "\n\n".join(filter(None, [
        f"IPC Section {d.get('IPC Section','')}: {d.get('IPC Heading','')}",
        d.get("IPC Descriptions", ""),
        f"BNS Section {d.get('BNS Section','')}: {d.get('BNS Heading','')}",
        d.get("BNS description", "")]))


# ---------------------------------------------------------------- run
def convert(spec, limit):
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, f"{spec['source']}__{spec['subset']}.parquet")
    writer, buf = None, []
    ndoc = nchar = nskip = 0
    for i, row in enumerate(spec["rows"]):
        raw = spec["text"](row) or ""
        if not isinstance(raw, str):
            raw = str(raw)
        txt = clean(raw, spec.get("fix_spacing", False))
        if len(txt) < 200:
            nskip += 1
            continue
        did = spec.get("doc_id", lambda x: None)(row) or str(i)
        buf.append(dict(
            id=f"{spec['source']}:{spec['subset']}:{did}", text=txt,
            source=spec["source"], subset=spec["subset"],
            court=(spec.get("court", lambda x: None)(row) or None),
            year=year_of(txt),
            url=(spec.get("url", lambda x: None)(row) or None),
            license=spec["license"], slice=spec["slice"]))
        ndoc += 1
        nchar += len(txt)
        if len(buf) >= 5000:
            t = pa.Table.from_pylist(buf, schema=SCHEMA)
            writer = writer or pq.ParquetWriter(out, SCHEMA, compression="zstd")
            writer.write_table(t)
            buf = []
    if buf:
        t = pa.Table.from_pylist(buf, schema=SCHEMA)
        writer = writer or pq.ParquetWriter(out, SCHEMA, compression="zstd")
        writer.write_table(t)
    if writer:
        writer.close()
    return dict(docs=ndoc, chars=nchar, skipped_short=nskip,
                est_tokens=int(nchar / 4.4), slice=spec["slice"],
                note=spec["note"], path=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()

    man = {}
    for spec in sources(a.limit):
        if a.only and a.only not in spec["source"]:
            continue
        print(f"\n[{spec['slice']:22s}] {spec['source']}/{spec['subset']}")
        print(f"    {spec['note'][:96]}")
        try:
            st = convert(spec, a.limit)
        except Exception as e:
            print(f"    FAILED {type(e).__name__}: {str(e)[:110]}")
            continue
        man[f"{spec['source']}__{spec['subset']}"] = st
        print(f"    {st['docs']:>9,} docs | {st['chars']/1e9:6.2f} GB chars | "
              f"~{st['est_tokens']/1e6:8.1f}M tokens | dropped {st['skipped_short']:,} short")

    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    with io.open(MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1)

    print(f"\n{'='*76}")
    for sl in ("indian_legal", "statutes", "posttrain",
               "indian_legal_QUARANTINE", "indian_legal_MASKED"):
        t = sum(v["est_tokens"] for v in man.values() if v["slice"] == sl)
        d = sum(v["docs"] for v in man.values() if v["slice"] == sl)
        if d:
            print(f"  {sl:26s} {d:>10,} docs  ~{t/1e6:9.1f}M tokens")
    ok = sum(v["est_tokens"] for v in man.values()
             if v["slice"] in ("indian_legal", "statutes"))
    print(f"  {'PRETRAIN-ELIGIBLE':26s} {'':>10}  ~{ok/1e9:9.2f}B tokens")
    print(f"\nmanifest -> {MANIFEST}")


if __name__ == "__main__":
    main()
