# Bundled teaching data

`train.txt` and `valid.txt` contain a small selection of public-domain lines
from Shakespeare, normalized to plain UTF-8 text for this assignment. This is a
teaching corpus, not a critical edition and not a benchmark.

`tokenizer.json` is a pre-trained byte-level BPE merge table built only from
`train.txt`. The base vocabulary contains every byte, so it can encode any
UTF-8 prompt without an unknown token.

No file in this directory is downloaded at runtime.

