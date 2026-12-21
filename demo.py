#!/usr/bin/env python3
"""Browser demo for the released legal-slm-336m.

    hf download legalslm/legal-slm-336m-release --local-dir data/release
    python demo.py                      # then open http://127.0.0.1:7860

Stdlib server, so it needs only torch + transformers. CPU only: this machine's
MX450 bugchecks under sustained CUDA load. Expect ~6 tokens/s, hence streaming.
"""
import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="data/release")
ap.add_argument("--port", type=int, default=7860)
A = ap.parse_args()

print("loading", A.model)
TOK = AutoTokenizer.from_pretrained(A.model)
MODEL = AutoModelForCausalLM.from_pretrained(A.model, dtype=torch.float32).eval()
NPARAM = sum(p.numel() for p in MODEL.parameters())
# ponytail: one request at a time; fine for a single presenter
LOCK = threading.Lock()


def stream(body):
    ids = TOK(body["tags"] + body["prompt"], return_tensors="pt")
    room = 1024 - int(body["max"])
    ids = {k: v[:, -room:] for k, v in ids.items()}
    st = TextIteratorStreamer(TOK, skip_prompt=True, skip_special_tokens=True)
    temp = float(body["temp"])
    kw = dict(**ids, max_new_tokens=int(body["max"]), streamer=st, pad_token_id=0,
              repetition_penalty=float(body["rep"]), do_sample=temp > 0)
    if temp > 0:
        kw.update(temperature=temp, top_p=0.92)
    with LOCK:
        threading.Thread(target=MODEL.generate, kwargs=kw, daemon=True).start()
        yield from st


@torch.no_grad()
def score(body):
    pid = TOK(body["tags"] + body["prompt"], return_tensors="pt")["input_ids"][0]
    rows = []
    with LOCK:
        for cand in body["candidates"]:
            cid = TOK(" " + cand.strip(), add_special_tokens=False,
                      return_tensors="pt")["input_ids"][0]
            x = torch.cat([pid, cid]).unsqueeze(0)
            lp = torch.log_softmax(MODEL(x[:, :-1]).logits.float(), -1)
            tlp = lp.gather(2, x[:, 1:].unsqueeze(-1))[0, len(pid) - 1:, 0]
            rows.append({"text": cand, "logprob": tlp.mean().item()})
    return sorted(rows, key=lambda r: -r["logprob"])


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        page = PAGE.replace("{{NPARAM}}", f"{NPARAM/1e6:.1f}M").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/score":
            out = json.dumps(score(body)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        for piece in stream(body):
            self.wfile.write(piece.encode())
            self.wfile.flush()


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>legal-slm-336m · demo</title>
<style>
:root{--ink:#1c1a17;--paper:#f6f2ea;--rule:#d8cfbf;--mute:#6f675c;--accent:#8a2b1d}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 Georgia,"Times New Roman",serif}
header{padding:28px 40px 18px;border-bottom:3px double var(--ink)}
h1{margin:0;font-size:30px;letter-spacing:.5px}h1 small{font-size:15px;color:var(--mute);font-weight:normal}
.sub{color:var(--mute);margin-top:4px}
nav{display:flex;gap:0;padding:0 40px;border-bottom:1px solid var(--rule)}
nav button{background:none;border:0;border-bottom:3px solid transparent;padding:12px 18px;font:inherit;cursor:pointer;color:var(--mute)}
nav button.on{color:var(--ink);border-color:var(--accent)}
main{padding:24px 40px;max-width:1150px}section{display:none}section.on{display:block}
label{font:12px/1.2 ui-monospace,Consolas,monospace;text-transform:uppercase;letter-spacing:1px;color:var(--mute);display:block;margin:14px 0 5px}
textarea,select,input{font:14px ui-monospace,Consolas,monospace;background:#fffdf8;border:1px solid var(--rule);padding:8px;color:var(--ink);width:100%}
textarea{min-height:90px;resize:vertical}
.row{display:flex;gap:12px;flex-wrap:wrap}.row>div{flex:1;min-width:120px}
.presets{display:flex;gap:8px;flex-wrap:wrap}
.presets button,.go{font:13px Georgia,serif;border:1px solid var(--ink);background:#fffdf8;padding:6px 12px;cursor:pointer}
.go{background:var(--ink);color:var(--paper);padding:9px 22px;margin-top:16px;font-size:15px}
.go:disabled{opacity:.5}
.out{white-space:pre-wrap;background:#fffdf8;border:1px solid var(--rule);border-left:4px solid var(--accent);padding:16px;min-height:140px;margin-top:16px;font-size:15px}
.out .p{color:var(--mute)}.meta{font:12px ui-monospace,monospace;color:var(--mute);margin-top:6px}
code{font:13px ui-monospace,Consolas,monospace;background:#ece5d8;padding:1px 4px}
table{border-collapse:collapse;margin-top:12px;width:100%}td,th{padding:7px 10px;border-bottom:1px solid var(--rule);text-align:right;font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left}tr.us{background:#efe3cf;font-weight:bold}td.best{color:var(--accent);font-weight:bold}
.bar{height:8px;background:var(--accent);display:inline-block;vertical-align:middle}
.note{border-left:3px solid var(--rule);padding:2px 14px;color:var(--mute);margin:14px 0}
</style></head><body>
<header><h1>legal-slm-336m <small>· {{NPARAM}} params · pretrained from scratch on 12B tokens of legal text</small></h1>
<div class="sub">Running live on this laptop's CPU. Base model: it continues text, it does not answer questions.</div></header>
<nav><button class="on" data-t="gen">Generate</button><button data-t="score">Score candidates</button><button data-t="bench">Benchmark</button></nav>
<main>

<section id="gen" class="on">
<label>Presets</label><div class="presets" id="gp"></div>
<label>Structural tags (every training document began with these five)</label>
<div class="row" id="tags"></div>
<label>Prompt: write the opening of the text, not a question</label>
<textarea id="prompt"></textarea>
<div class="row"><div><label>Temperature (0 = greedy)</label><input id="temp" type="number" step="0.1" value="0"></div>
<div><label>Max new tokens</label><input id="max" type="number" value="120"></div>
<div><label>Repetition penalty</label><input id="rep" type="number" step="0.05" value="1.1"></div></div>
<button class="go" id="run">Generate</button>
<div class="out" id="out"></div><div class="meta" id="gm"></div>
</section>

<section id="score">
<div class="note">Nothing is generated here. The model rates each candidate continuation by mean log-probability per token.
This is the mode the bits-per-byte benchmark measures.</div>
<label>Presets</label><div class="presets" id="sp"></div>
<label>Context</label><textarea id="sprompt"></textarea>
<label>Candidates, one per line</label><textarea id="cands"></textarea>
<button class="go" id="srun">Score</button>
<div id="sout"></div>
</section>

<section id="bench">
<p>Bits per byte on held-out text (lower is better). All models scored at context 1024 on identical documents.
BPB, not perplexity, because perplexity depends on the tokenizer.</p>
<table id="bt"></table>
<div class="note">30.9% better than the best competitor on Indian legal text, 25.2% on statutes.
Worst model in the table on general web text: the price of specialising.
Our corpus was decontaminated against these eval sets (415,481 documents removed); the comparison models carry no such guarantee.</div>
<div class="note"><b>Limits.</b> It invents citations (4.7% of section numbers emitted are fabricated).
It does not reliably know which punishment attaches to which section. Pair it with retrieval for anything that must be correct.</div>
</section>
</main>
<script>
const V={jur:["in","us","au","ca","eu","uk","wo","xx"],doc:["judgment","statute","bill","contract","commentary","instruction","web"],
court:["supreme","high","district","tribunal","foreign","unknown","na"],era:["ipc","bns","both","na"],
decade:["pre1950","1950","1960","1970","1980","1990","2000","2010","2020","unk"]};
const T=document.getElementById("tags");
for(const k in V){T.insertAdjacentHTML("beforeend",`<div><label style="margin-top:0">${k}</label><select id="t_${k}"><option value="">(off)</option>${V[k].map(v=>`<option>${v}</option>`).join("")}</select></div>`)}
const tags=()=>Object.keys(V).map(k=>{const v=document.getElementById("t_"+k).value;return v?`<|${k}:${v}|>`:""}).join("");
const setTags=a=>Object.keys(V).forEach((k,i)=>document.getElementById("t_"+k).value=a[i]);
const GP=[
 ["BNS statute",["in","statute","na","bns","2020"],"Section 303 of the Bharatiya Nyaya Sanhita, 2023 — Theft.\n"],
 ["IPC → BNS",["in","commentary","na","both","2020"],"Under the new criminal laws, Section 302 of the Indian Penal Code, which punished murder, has been replaced by Section"],
 ["Supreme Court judgment",["in","judgment","supreme","bns","2020"],"IN THE SUPREME COURT OF INDIA\nCRIMINAL APPELLATE JURISDICTION\n"],
 ["High Court bail order",["in","judgment","high","bns","2020"],"The applicant seeks regular bail in connection with an FIR registered under Sections 318(4) and 61(2) of the Bharatiya Nyaya Sanhita. Learned counsel for the applicant submits that"],
 ["Tags only: US statute",["us","statute","na","na","unk"],"Section 1."],
 ["Tags only: Indian statute",["in","statute","na","bns","2020"],"Section 1."],
 ["Tags only: contract",["in","contract","na","na","unk"],"Section 1."],
];
GP.forEach(([n,t,p])=>{const b=document.createElement("button");b.textContent=n;b.onclick=()=>{setTags(t);prompt.value=p};gp.appendChild(b)});
setTags(GP[0][1]);prompt.value=GP[0][2];
run.onclick=async()=>{run.disabled=true;out.innerHTML=`<span class="p"></span><span></span>`;
 out.firstChild.textContent=prompt.value;const s=out.lastChild;const t0=performance.now();let n=0;
 const r=await fetch("/generate",{method:"POST",body:JSON.stringify({tags:tags(),prompt:prompt.value,temp:temp.value,max:max.value,rep:rep.value})});
 const rd=r.body.getReader(),dec=new TextDecoder();
 for(;;){const{done,value}=await rd.read();if(done)break;s.textContent+=dec.decode(value,{stream:true});n++;
  gm.textContent=`streaming… ${((performance.now()-t0)/1000).toFixed(1)}s`}
 gm.textContent=`done in ${((performance.now()-t0)/1000).toFixed(1)}s · tags ${tags()||"(none)"}`;run.disabled=false};
const SP=[
 ["Punishment for murder","Section 103 of the Bharatiya Nyaya Sanhita, 2023 — Punishment for murder. Whoever commits murder shall be punished with",
  "death or imprisonment for life, and shall also be liable to fine.\nimprisonment for a term which may extend to two years, or with fine.\nfine which may extend to one thousand rupees."],
 ["Legal register","The appellant was convicted by the Sessions Court and the conviction was upheld by the High Court. The present appeal",
  "is directed against the judgment of the High Court affirming the conviction.\nis my favourite recipe for a quick weeknight pasta dinner.\nwas uploaded to YouTube and got a million views overnight."],
 ["IPC → BNS renumbering","Section 420 of the Indian Penal Code (cheating) now corresponds, under the Bharatiya Nyaya Sanhita, to Section",
  "318\n103\n64"],
];
SP.forEach(([n,p,c])=>{const b=document.createElement("button");b.textContent=n;b.onclick=()=>{sprompt.value=p;cands.value=c};sp.appendChild(b)});
sprompt.value=SP[0][1];cands.value=SP[0][2];
srun.onclick=async()=>{srun.disabled=true;sout.innerHTML='<div class="meta">scoring…</div>';
 const r=await(await fetch("/score",{method:"POST",body:JSON.stringify({tags:"<|jur:in|><|doc:statute|><|court:na|><|era:bns|><|decade:2020|>",prompt:sprompt.value,candidates:cands.value.split("\n").filter(x=>x.trim())})})).json();
 const lo=Math.min(...r.map(x=>x.logprob)),hi=Math.max(...r.map(x=>x.logprob));
 sout.innerHTML="<table><tr><th>candidate</th><th>log-prob / token</th><th></th></tr>"+r.map((x,i)=>`<tr${i?"":' class="us"'}><td>${i?"":"→ "}${x.text.replace(/</g,"&lt;")}</td><td>${x.logprob.toFixed(3)}</td><td style="width:160px"><span class="bar" style="width:${hi>lo?10+140*(x.logprob-lo)/(hi-lo):150}px"></span></td></tr>`).join("")+"</table>";
 srun.disabled=false};
const B=[["Qwen2.5-0.5B","494M",.8346,1.2951,.9319,.6719],["pythia-410m","405M",.8917,1.2655,.9903,.7877],["SmolLM2-360M","362M",.8002,1.3669,.9851,.7696],
 ["gpt2-medium","355M",.9264,1.5731,1.0195,.7574],["legal-slm (ours)","332M",1.0332,1.3249,.6444,.5029],["gpt2","124M",1.0123,1.8129,1.1133,.8569]];
const best=[2,3,4,5].map(c=>Math.min(...B.map(r=>r[c])));
bt.innerHTML="<tr><th>model</th><th>params</th><th>general</th><th>global legal</th><th>Indian legal</th><th>statutes</th></tr>"+
 B.map(r=>`<tr${r[0].includes("ours")?' class="us"':""}><td>${r[0]}</td><td>${r[1]}</td>${[2,3,4,5].map((c,i)=>`<td${r[c]===best[i]?' class="best"':""}>${r[c].toFixed(4)}</td>`).join("")}</tr>`).join("");
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{document.querySelectorAll("nav button,section").forEach(e=>e.classList.remove("on"));b.classList.add("on");document.getElementById(b.dataset.t).classList.add("on")});
</script></body></html>"""

if __name__ == "__main__":
    print(f"ready: http://127.0.0.1:{A.port}  ({NPARAM/1e6:.1f}M params, CPU)")
    ThreadingHTTPServer(("127.0.0.1", A.port), H).serve_forever()
