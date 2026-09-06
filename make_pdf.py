#!/usr/bin/env python3
"""
make_pdf.py — render an artifact HTML page to a print-ready PDF.

    python make_pdf.py --src docs/slot2-worklist.html --out docs/Slot2_Worklist.pdf

The artifact pages in this project are written as HTML *fragments*: no
`<!doctype>`, no `<head>`, no `<body>`, because the Artifact publisher wraps
them at publish time. Opening one directly in a browser therefore works only by
quirks-mode accident, and printing it produces a page with no metadata and the
wrong theme. This script supplies the wrapper and a print stylesheet, then
drives headless Chrome.

THREE THINGS THE PRINT STYLESHEET HAS TO UNDO, none of them optional:

- **Force the light palette.** The page defines its colours through tokens with
  a `prefers-color-scheme: dark` branch. Headless Chrome inherits the OS
  setting, so on a dark-mode machine the PDF comes out white-on-near-black and
  costs a toner cartridge to print. Stamping `data-theme="light"` on the root
  pins it, because the dark branch is guarded `:not([data-theme="light"])`.

- **Keep the signal colours.** Print defaults strip backgrounds, which would
  flatten the status pills and the risk callouts to identical grey boxes — and
  those colours carry meaning here (a red `p-new` pill marks a script that does
  not exist yet). `print-color-adjust: exact` preserves them.

- **Unstack the timeline.** The window schedule positions its time labels
  absolutely at a negative offset against a spine drawn with `::before`. Across
  a page break the spine and the labels separate from their cards. The page
  already ships a static fallback for narrow screens, so print reuses it rather
  than inventing a second layout.

Chrome needs `--virtual-time-budget` or it snapshots before the Google Fonts
stylesheet resolves, and the PDF silently falls back to Georgia and a system
sans. With no network it will do that anyway; the fallback stacks are real, so
the result is legible rather than broken.
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import tempfile
import sys
from datetime import date

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CHROME = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

PRINT_CSS = """
@page { size: A4; margin: 13mm 12mm 15mm; }

html, body { background: #FFFFFF !important; }
body { font-size: 10.2pt; line-height: 1.5; }
.wrap { max-width: none; padding: 0 0 8mm; }

*, *::before, *::after {
  -webkit-print-color-adjust: exact !important;
  print-color-adjust: exact !important;
}

/* Keep a unit and its heading together. A card split across a page loses the
   pairing between an activity and the measurement that judges it, which is the
   whole point of the layout. */
.act, .risk, .dec-q, .thesis, .tw, pre, .slot { break-inside: avoid; }
h1, h2, h3, h4 { break-after: avoid; }
section { break-inside: auto; }
.sec-head { break-after: avoid; }

header.mast { padding-top: 0; }
h1 { font-size: 26pt; }
.dek { font-size: 11.5pt; }
.sec-head h2 { font-size: 15pt; }
.act h3 { font-size: 11.5pt; }
table { font-size: 8.6pt; min-width: 0; }
th { padding: 6px 9px; }
td { padding: 5px 9px; }
pre { font-size: 8.4pt; padding: 9px 11px; }
.act-top { padding: 14px 17px 12px; }
.act-meas { padding: 11px 17px; }
section { margin-bottom: 26px; }
.thesis { margin-bottom: 30px; padding: 20px 22px; }

/* The spine cannot survive a page break; use the page's own narrow-screen
   fallback rather than inventing a second layout for print. */
.clock { padding-left: 0; }
.clock::before, .slot::after { display: none; }
.slot-time {
  position: static; width: auto; text-align: left; margin-bottom: 5px;
  font-size: 10.5pt; color: #2F5D8C;
}
.slot-time span { display: inline; margin-left: 9px; color: #8A929C; }

.printnote {
  margin: 0 0 22px; padding: 9px 0 0;
  font-family: "IBM Plex Mono", monospace; font-size: 8.2pt; color: #8A929C;
  border-top: 1px solid #EBE9E4;
}
"""


def build(src: str, url: str | None) -> str:
    frag = io.open(src, encoding="utf-8").read()
    title = "Slot 2 Worklist"
    if "<title>" in frag:
        title = frag.split("<title>", 1)[1].split("</title>", 1)[0].strip()
    stamp = date.today().isoformat()
    note = f"Generated {stamp} from {os.path.basename(src)}"
    if url:
        note += f" &middot; live version: {url}"
    # data-theme pins the light palette; the dark branch is guarded against it.
    return (
        "<!doctype html>\n<html lang=\"en\" data-theme=\"light\">\n<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=1100\">\n"
        f"<title>{title}</title>\n{frag}\n"
        f"<style>{PRINT_CSS}</style>\n</head>\n<body>\n"
        f"<script>document.addEventListener('DOMContentLoaded',function(){{"
        f"var w=document.querySelector('.wrap');if(!w)return;"
        f"var d=document.createElement('div');d.className='printnote';"
        f"d.innerHTML={note!r};w.appendChild(d);}});</script>\n"
        "</body>\n</html>\n"
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="artifact HTML fragment")
    p.add_argument("--out", required=True, help="destination .pdf")
    p.add_argument("--url", default=None, help="live artifact URL, footed on page 1")
    p.add_argument("--keep-html", action="store_true",
                   help="leave the wrapped HTML beside the PDF for inspection")
    a = p.parse_args()

    browser = next((c for c in CHROME if os.path.exists(c)), None) or \
        shutil.which("chrome") or shutil.which("msedge")
    if not browser:
        sys.exit("no Chrome or Edge found — install one or render another way")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    tmp = os.path.splitext(os.path.abspath(a.out))[0] + ".print.html"
    io.open(tmp, "w", encoding="utf-8").write(build(a.src, a.url))

    # A PRIVATE PROFILE, ALWAYS. With a browser already open, --headless=new
    # attaches to the running instance, exits at once and prints nothing. The
    # old check was os.path.exists(out), which is satisfied by the PREVIOUS
    # run's file -- so this reported "wrote ... (374 KB)" over a stale PDF and
    # the edit it was built for was silently absent. Found by extracting the
    # text and failing to find a paragraph that was definitely in the source.
    profile = tempfile.mkdtemp(prefix="makepdf-")
    before = os.path.getmtime(a.out) if os.path.exists(a.out) else 0
    cmd = [browser, "--headless=new", "--disable-gpu", "--no-sandbox",
           "--no-pdf-header-footer",
           f"--user-data-dir={profile}",
           # a fresh profile means Chrome does its FIRST-RUN work: default
           # browser prompt, bundled web-app installs, extension setup. It
           # spends its startup on that and exits without printing, so the
           # private profile alone traded one silent failure for another.
           "--no-first-run", "--no-default-browser-check",
           "--disable-extensions", "--disable-default-apps",
           "--disable-sync", "--disable-background-networking",
           "--disable-component-update",
           "--virtual-time-budget=20000",       # let webfonts resolve
           f"--print-to-pdf={os.path.abspath(a.out)}",
           "file:///" + tmp.replace("\\", "/")]
    print(f"{os.path.basename(browser)} → {a.out}")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    if not os.path.exists(a.out):
        print(r.stderr[-2000:] or r.stdout[-2000:])
        sys.exit("chrome produced no PDF")
    # existence is not proof of writing: require a NEWER file than we started
    # with, or this silently ships the previous build again
    if os.path.getmtime(a.out) <= before:
        print(r.stderr[-2000:] or r.stdout[-2000:])
        sys.exit(f"chrome left {a.out} untouched — the PDF on disk is STALE, "
                 "not the page you just edited. Read chrome's message above: "
                 "'used by another process' means a viewer has the PDF open, "
                 "so close it or render to a different --out.")
    if not a.keep_html:
        os.remove(tmp)
    print(f"wrote {a.out} ({os.path.getsize(a.out)/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
