"""Does labofsahil's Supreme Court PDF archive carry a text layer?

Range-requests the head of a year's tar, pulls the first complete PDF out of
it, and tries to extract text. Downloads a few MB, not 130 GB.
"""
import io
import tarfile
import urllib.request

import pypdf

BASE = "https://huggingface.co/datasets/labofsahil/Indian-Supreme-Court-Judgments/resolve/main"
HEAD_BYTES = 4_000_000


def first_pdf(year):
    url = f"{BASE}/data/tar/year={year}/english/english.tar"
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{HEAD_BYTES}"})
    blob = urllib.request.urlopen(req, timeout=120).read()
    # tarfile stops cleanly at the truncation point if we ignore the error
    try:
        tf = tarfile.open(fileobj=io.BytesIO(blob), mode="r|")
        for member in tf:
            if member.name.lower().endswith(".pdf") and member.size < HEAD_BYTES // 2:
                data = tf.extractfile(member).read()
                if len(data) == member.size:
                    return member.name, data
    except Exception as error:
        print(f"    (tar walk stopped: {type(error).__name__})")
    return None, None


for year in (1950, 1985, 2010, 2024):
    print(f"\n=== year {year} ===")
    try:
        name, data = first_pdf(year)
    except Exception as error:
        print(f"  fetch failed: {type(error).__name__}: {error}")
        continue
    if not data:
        print("  no complete PDF in the fetched head")
        continue

    reader = pypdf.PdfReader(io.BytesIO(data))
    pages = len(reader.pages)
    text = ""
    for page in reader.pages[:5]:
        text += page.extract_text() or ""
    chars = len(text.strip())
    per_page = chars / min(pages, 5)
    verdict = ("DIGITAL TEXT LAYER" if per_page > 500 else
               "SCANNED / IMAGE-ONLY (needs OCR)" if per_page < 50 else
               "SPARSE - mixed or partial")
    print(f"  {name}  {len(data)/1e6:.2f} MB, {pages} pages")
    print(f"  extracted {chars:,} chars over first {min(pages,5)} pages "
          f"({per_page:,.0f} chars/page)")
    print(f"  => {verdict}")
    if chars:
        print(f"  sample: {text.strip()[:160]!r}")
