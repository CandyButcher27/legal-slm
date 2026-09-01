#!/usr/bin/env python3
"""
download_corpus.py — fetch the verified corpus for the 300M legal SLM.

Every entry below was measured against the live Hub (see CLAUDE.md and
Legal_SLM_Corpus_Audit.pdf). Sources proven redundant are listed in EXCLUDED
with the reason, so nobody re-adds them.

    python download_corpus.py --list                 # manifest, no network
    python download_corpus.py --dry-run              # resolve real sizes, download nothing
    python download_corpus.py --tier A               # Indian legal only
    python download_corpus.py                        # everything

Resumable: interrupted downloads continue where they stopped.

Before first run, put the cache on the big disk (C: has little room):
    setx HF_HOME "D:\\SLM++\\hf_cache"
and accept the terms in a browser for each repo marked GATED, signed in as the
same account as `hf auth login`. Login alone is not enough (401 -> 403 -> 200).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # cp1252 console

# Pile of Law: lean selection. courtlisteneropinions has 16 shards (.0-.15);
# two is already ~2B tokens, far past the ~1B the mix calls for. Subset names
# are inconsistent — courtlisteneropinions has NO underscore, state_code does.
POL_SUBSETS = [
    "courtlisteneropinions.0", "courtlisteneropinions.1",
    "uscode", "us_bills", "cfr", "eurlex", "echr",
    "canadian_decisions", "constitutions", "state_code",
]

MANIFEST = [
    # ---------------- Tier A — Indian legal ----------------
    dict(tier="A", repo="L-NLProc/NyayaAnumana-Classification-Data", gated=True,
         allow=["train/binary_multi_train.zip"], gb=6.54, tokens="1.82B",
         note="Only this zip. Inside it use ONLY CJPE_ext_SCI_HCs_Tribunals_"
              "daily_orders_multi.csv — the other members are nested subsets."),
    dict(tier="A", repo="Immanuel30303/Indian-High-Court-Judgments-all", gated=False,
         allow=None, gb=9.24, tokens="3.10B",
         note="instruction/output schema — SFT-shaped, not raw judgment text."),
    dict(tier="A", repo="Exploration-Lab/IL-TUR", gated=True,
         allow=None, gb=1.60, tokens="590M",
         note="Train splits only for pretraining. HOLD OUT cjpe/test — it also "
              "sits inside ILDC."),
    dict(tier="A", repo="L-NLProc/InLegalLlama-training-data", gated=True,
         allow=["For CPT/*"], gb=0.58, tokens="339M",
         note="38k SC + 100k HC, built for continued pretraining. 0% overlap "
              "with NyayaAnumana (verified full-shingle)."),
    dict(tier="A", repo="opennyaiorg/InJudgements_dataset", gated=True,
         allow=None, gb=0.29, tokens="140M",
         note="11,970 judgments, Indian Kanoon 1950-2017. 0% overlap."),
    dict(tier="A", repo="L-NLProc/VidhikDastaavej", gated=False,
         allow=None, gb=0.47, tokens="173M", note="11,825 docs, 14,619 tok each."),
    dict(tier="A", repo="L-NLProc/TathyaNyaya-and-FactLegalLlama-NyayaFacts-Datasets",
         gated=False, allow=None, gb=0.27, tokens="60M", note="25,431 rows, SFT-shaped."),
    dict(tier="A", repo="sukantan/nyaya-acts", gated=False,
         allow=None, gb=0.04, tokens="48M",
         note="53,788 sections of Indian central Acts. IPC-era, NOT BNS."),
    dict(tier="A", repo="nandhakumarg/IPC_and_BNS_transformation", gated=False,
         allow=None, gb=0.01, tokens="288K",
         note="563 IPC->BNS pairs WITH both statute texts. Covers 343/358 BNS "
              "sections. Parse `response` with ast.literal_eval, NOT json.loads."),
    dict(tier="A", repo="iamhimanshu95/bns-statutory-triage-sft", gated=False,
         allow=None, gb=0.01, tokens="1.22M",
         note="2,480 scenarios (use raw.jsonl — dense+skipped partition it). "
              "load_dataset() fails on mixed schemas; read files individually."),

    # ---------------- Tier B — global legal ----------------
    dict(tier="B", repo="pile-of-law/pile-of-law", gated=False,
         allow=[f"data/train.{s}.jsonl.xz" for s in POL_SUBSETS], gb=8.0, tokens="~8B",
         note="Script loader is DEAD on datasets>=3. Load via data_files= on the "
              ".xz paths. 14 more courtlisteneropinions shards exist if needed."),
    dict(tier="B", repo="HFforLegal/case-law", gated=False,
         allow=None, gb=9.53, tokens="1.66B",
         note="534,289 US decisions, UNGATED. This is the CAP fallback. "
              "Split is 'us', not 'train'."),
    dict(tier="B", repo="umarbutler/open-australian-legal-corpus", gated=False,
         allow=None, gb=9.40, tokens="~2.3B",
         note="Split is 'corpus', not 'train'."),

    # ---------------- Tier C — general text ----------------
    dict(tier="C", repo="HuggingFaceFW/fineweb-edu", gated=False,
         allow=["sample/10BT/*"], gb=27.0, tokens="~10B",
         note="sample-10BT only — the full set is 5.8 TB."),

    # ---------------- Tier D — evaluation / SFT (NEVER pretrain on these) ----
    dict(tier="D", repo="nguha/legalbench", gated=False, allow=None,
         gb=0.08, tokens="—", note="Legal reasoning eval."),
    dict(tier="D", repo="coastalcph/lex_glue", gated=False, allow=None,
         gb=0.56, tokens="—", note="CaseHOLD is the useful task."),
    dict(tier="D", repo="cais/mmlu", gated=False, allow=None,
         gb=0.27, tokens="—", note="professional_law / jurisprudence."),
    dict(tier="D", repo="HuggingFaceTB/smoltalk", gated=False, allow=None,
         gb=4.15, tokens="—", note="General SFT, ~20% of the SFT mix."),
]

EXCLUDED = [
    ("jayadityagandham9/ILDC_35k_COMPLETE",
     "100% duplicate of IL-TUR cjpe — MinHash, 38,685/38,685 docs. Adds nothing."),
    ("L-NLProc/NyayaRAG",
     "Base file is SCI_56k_multi_5k_summarised.json — summaries of cases already "
     "counted, not new coverage."),
    ("NyayaAnumana ternary_* / dev / test zips",
     "Same cases relabelled, and splits of the train set. ~8.5 GB of redundancy."),
    ("free-law/ + TeraflopAI/Caselaw_Access_Project",
     "gated='manual' on BOTH mirrors (byte-identical, 38 GB). Use HFforLegal/case-law."),
    ("coastalcph/multi_eurlex",
     "Dead script loader and data only as .tar.gz — no supported load path. "
     "Use pile-of-law eurlex instead."),
    ("labofsahil/Indian-Supreme-Court-Judgments",
     "130 GB of PDFs for only ~450M tokens. Text layer IS present (no OCR needed) "
     "but extraction is a separate pipeline — add later if you want the tokens."),
    ("ncbi/pubmed, pmc/open_access",
     "Script-only repos; dead on datasets>=3. Not legal anyway."),
]


def human(gb: float) -> str:
    return f"{gb*1024:.0f} MB" if gb < 1 else f"{gb:.2f} GB"


def show_manifest(tiers):
    rows = [e for e in MANIFEST if e["tier"] in tiers]
    print(f"\n{'T':<2}{'repository':<58}{'size':>10}{'tokens':>9}  gated")
    print("-" * 92)
    total = 0.0
    for e in rows:
        total += e["gb"]
        print(f"{e['tier']:<2}{e['repo']:<58}{human(e['gb']):>10}{e['tokens']:>9}"
              f"  {'YES' if e['gated'] else '-'}")
        for line in _wrap(e["note"], 84):
            print(f"     {line}")
    print("-" * 92)
    print(f"{'TOTAL':<60}{human(total):>10}")
    by = {}
    for e in rows:
        by[e["tier"]] = by.get(e["tier"], 0) + e["gb"]
    print("  per tier: " + " | ".join(f"{k} {human(v)}" for k, v in sorted(by.items())))
    print("\nDELIBERATELY EXCLUDED")
    for repo, why in EXCLUDED:
        print(f"  - {repo}")
        for line in _wrap(why, 84):
            print(f"      {line}")
    return total


def _wrap(text, width):
    words, line, out = text.split(), "", []
    for w in words:
        if len(line) + len(w) + 1 > width:
            out.append(line); line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        out.append(line)
    return out


def check_env(need_gb: float, dest: str):
    print(f"\nHF_HOME = {os.environ.get('HF_HOME', '(unset — defaults to C:\\Users\\...)')}")
    free = shutil.disk_usage(dest).free / 1e9
    print(f"free on {dest}: {free:.0f} GB   |   manifest needs ~{need_gb:.0f} GB")
    if free < need_gb * 1.15:
        print("  [!] Not enough headroom. Point HF_HOME at a bigger drive.")
        return False
    try:
        from huggingface_hub import HfApi
        print(f"logged in as: {HfApi().whoami()['name']}")
    except Exception:
        print("  [!] Not logged in. Run `hf auth login`, then accept terms in a")
        print("      browser for each GATED repo. Login alone gives 403.")
        return False
    return True


# This connection drops intermittently (getaddrinfo failures mid-run), so every
# repo is retried with backoff. Partial files are kept, so a retry resumes.
RETRIES = 6
BACKOFF = 20


def _transient(msg):
    m = msg.lower()
    keys = ("getaddrinfo", "connecterror", "timeout", "timed out", "connection",
            "temporarily", "502", "503", "504", "reset by peer", "incompleteread",
            # Xet/CAS transport failures - the dominant failure mode on this link
            "cas client", "reconstruction", "decoding response body",
            "xet", "task error")
    return any(k in m for k in keys)


def download(entry):
    from huggingface_hub import snapshot_download
    label = entry["repo"]
    print("")
    print("[" + entry["tier"] + "] " + label + "  (~" + human(entry["gb"]) + ")")
    delay = BACKOFF
    for attempt in range(1, RETRIES + 1):
        t0 = time.time()
        try:
            path = snapshot_download(repo_id=label, repo_type="dataset",
                                     allow_patterns=entry["allow"], max_workers=12)
            print("  done in " + str(int(time.time() - t0)) + "s -> " + str(path))
            return True
        except Exception as e:
            msg = str(e)[:200]
            if "403" in msg or "gated" in msg.lower():
                print("  [GATED] accept terms at "
                      "https://huggingface.co/datasets/" + label)
                return False
            if attempt < RETRIES and _transient(msg):
                print("  [net] attempt " + str(attempt) + "/" + str(RETRIES) +
                      " dropped (" + type(e).__name__ + "); resuming in " +
                      str(delay) + "s")
                time.sleep(delay)
                delay = min(delay * 2, 300)
                continue
            print("  [FAIL] " + type(e).__name__ + ": " + msg)
            return False
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print manifest and exit")
    ap.add_argument("--dry-run", action="store_true", help="check env, download nothing")
    ap.add_argument("--tier", default="ABCD", help="tiers to fetch, e.g. A or AB")
    ap.add_argument("--dest", default=os.environ.get("HF_HOME", "D:\\SLM++"),
                    help="drive to check for free space")
    args = ap.parse_args()
    tiers = set(args.tier.upper())

    need = show_manifest(tiers)
    if args.list:
        return

    ok = check_env(need, args.dest if os.path.exists(args.dest) else "D:\\")
    if args.dry_run:
        print("\ndry run — nothing downloaded.")
        return
    if not ok:
        print("\nfix the above first.")
        sys.exit(1)

    done, failed = [], []
    for e in [x for x in MANIFEST if x["tier"] in tiers]:
        (done if download(e) else failed).append(e["repo"])

    if failed:
        print("")
        print("=" * 60)
        print("second pass over " + str(len(failed)) + " failed repo(s)")
        again = []
        for e in [x for x in MANIFEST if x["repo"] in failed]:
            (done if download(e) else again).append(e["repo"])
        failed = again

    print(f"\n{'='*60}\ncomplete: {len(done)}   failed: {len(failed)}")
    for r in failed:
        print(f"  FAILED  {r}")
    if failed:
        print("\nRe-run to resume; finished repos are skipped from cache.")


if __name__ == "__main__":
    main()
