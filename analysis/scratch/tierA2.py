"""Measure NyayaAnumana by parsing the zip central directory (zip64-aware)."""
import io
import struct
import sys
import urllib.parse
import urllib.request
import warnings
import zlib

import transformers
from huggingface_hub import HfApi, get_token
from transformers import AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # cp1252 console
transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore")
TOK = AutoTokenizer.from_pretrained("openai-community/gpt2")
TOKEN = get_token()
api = HfApi()
RID = "L-NLProc/NyayaAnumana-Classification-Data"


def fetch(rid, member, start, end):
    url = (f"https://huggingface.co/datasets/{rid}/resolve/main/"
           + urllib.parse.quote(member))
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {TOKEN}", "Range": f"bytes={start}-{end}"})
    return urllib.request.urlopen(req, timeout=300).read()


def central_directory(rid, member, size):
    """Return [(name, comp_size, uncomp_size, local_offset)] from the zip CD."""
    tail = fetch(rid, member, max(0, size - 200_000), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        return []
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    # zip64 locator sits just before the EOCD
    j = tail.rfind(b"PK\x06\x07")
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or j >= 0:
        k = tail.rfind(b"PK\x06\x06")
        if k >= 0:
            cd_size, cd_off = struct.unpack("<QQ", tail[k + 40:k + 56])
    cd = fetch(rid, member, cd_off, cd_off + cd_size - 1)

    out, p = [], 0
    while p + 46 <= len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        comp, unco = struct.unpack("<II", cd[p + 20:p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        lho = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        if 0xFFFFFFFF in (comp, unco, lho):          # zip64 extra field
            q = 0
            while q + 4 <= len(extra):
                hid, hsz = struct.unpack("<HH", extra[q:q + 4])
                if hid == 0x0001:
                    vals = struct.unpack("<" + "Q" * (hsz // 8), extra[q + 4:q + 4 + hsz])
                    vi = 0
                    if unco == 0xFFFFFFFF:
                        unco = vals[vi]; vi += 1
                    if comp == 0xFFFFFFFF:
                        comp = vals[vi]; vi += 1
                    if lho == 0xFFFFFFFF:
                        lho = vals[vi]
                    break
                q += 4 + hsz
        if not name.endswith("/"):
            out.append((name, comp, unco, lho))
        p += 46 + nlen + elen + clen
    return out


info = api.dataset_info(RID, files_metadata=True)
zips = sorted([f for f in info.siblings if f.rfilename.endswith(".zip")],
              key=lambda f: -(f.size or 0))

total_uncomp = 0
tok_per_byte = None
print(f"{'zip':42s}{'comp MB':>10s}{'members':>9s}{'uncomp MB':>12s}")
for z in zips:
    try:
        members = central_directory(RID, z.rfilename, z.size)
    except Exception as e:
        print(f"{z.rfilename:42s}  CD FAIL {type(e).__name__}: {str(e)[:60]}")
        continue
    unc = sum(m[2] for m in members)
    total_uncomp += unc
    print(f"{z.rfilename:42s}{z.size/1e6:>10.0f}{len(members):>9d}{unc/1e6:>12.0f}")
    for name, comp, unco, lho in members[:3]:
        print(f"      {name[:60]:60s} {unco/1e6:8.1f} MB")

    if tok_per_byte is None and members:
        name, comp, unco, lho = members[0]
        # local header: 30 + name + extra, then the deflate stream
        head = fetch(RID, z.rfilename, lho, lho + 512)
        nlen, elen = struct.unpack("<HH", head[26:30])
        data_off = lho + 30 + nlen + elen
        want = min(comp - 1, 20_000_000)
        raw = fetch(RID, z.rfilename, data_off, data_off + want)
        try:
            text = zlib.decompressobj(-zlib.MAX_WBITS).decompress(raw)
        except Exception:
            text = raw
        text = text.decode("utf-8", "replace")
        lines = text.split("\n")
        print(f"      header: {lines[0][:110]}")
        body = "\n".join(lines[1:-1])[:3_000_000]
        if body:
            tk = len(TOK.encode(body, add_special_tokens=False))
            tok_per_byte = tk / len(body.encode("utf-8"))
            print(f"      sampled {len(body)/1e6:.1f} MB of text -> "
                  f"{tok_per_byte:.3f} tokens/byte")
    sys.stdout.flush()

print(f"\ntotal uncompressed across all zips: {total_uncomp/1e9:.2f} GB")
if tok_per_byte:
    print(f"tokens/byte: {tok_per_byte:.3f}")
    print(f"=> ALL zips summed        : {total_uncomp*tok_per_byte/1e9:.2f}B tokens")
    tr = [z for z in zips if z.rfilename.startswith("train/")]
    big = max(tr, key=lambda f: f.size)
    bm = sum(m[2] for m in central_directory(RID, big.rfilename, big.size))
    print(f"=> largest train zip only : {bm*tok_per_byte/1e9:.2f}B tokens "
          f"({big.rfilename})")
    print("   (binary_* and ternary_* are the SAME cases relabelled - do not sum)")
