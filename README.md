# local-light-researcher

A small, CPU-only question answering tool. It searches the web, reads the pages,
compresses them to a few hundred tokens of evidence, and answers with a 1.5B
int4 model. Every answer is grounded in fetched text, so it does not depend on
the model's training cutoff and cannot answer from memory.

Built for an Intel i7-6600U (2 cores, AVX2, no GPU, 7.6 GB RAM): ~20 s for a
new question, ~3 s when repeating a prompt shape, ~2.3 GB RSS.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 893 MB, once
.venv/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download(
    "OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov",
    local_dir="models/qwen2.5-1.5b-ov-int4",
    allow_patterns=["*.xml", "*.bin", "*.json", "*.txt", "*.model"],
)
EOF

.venv/bin/python research.py                     # interactive (recommended)
.venv/bin/python research.py "who is imran khan" # one-shot
```

Options: `--sources 5`, `--evidence-tokens 700`, `--max-new-tokens 64`,
`--show-evidence`, `--json`, `--no-search`, `--no-warmup`, `--quiet`,
`--device CPU`.

## How it works

```
question
   |
   v
search.py     ddgs, tries several engines, 2 results per domain
   |
   v
fetch.py      httpx + trafilatura, 5 pages in parallel, cached in .cache/pages
   |
   v
compress.py   split -> filter boilerplate -> BM25 + title/lead boost -> dedupe
   |          (~25k tokens of HTML becomes ~700 tokens of evidence)
   v
llm.py        Qwen2.5-1.5B-Instruct int4 via OpenVINO GenAI, greedy decode
   |
   v
pipeline.py   strip the NOT IN SOURCES sentinel, validate citations, tidy
```

Compression is fully deterministic — no model call, no JSON parsing, ~0.1 s.
The model is asked once, with a strict prompt: answer only from the evidence,
cite as `[1]`, and otherwise output `NOT IN SOURCES`.

### Progress output

Every stage reports to stderr with a timestamp, so a 30 s wait never looks like
a hang:

```
[  0.43s] loading model
[  2.79s] model loaded
[  2.84s] searching auto
[  7.43s]   auto: 5 results
[  7.43s] found 5 results
[  7.43s] reading 5 pages
[  7.43s]   cached en.wikipedia.org
[  7.95s]   failed britannica.com (HTTP 403)
[  7.95s]   3/5 pages usable
[  7.95s] selecting evidence
[  8.01s]   kept 9 sentences from 3 pages (~394 tokens)
[  8.04s] thinking (467 prompt tokens)
[  8.04s]   new prompt length: OpenVINO is compiling kernels for it, ...
[ 29.10s]   thinking: 8 tokens
[ 30.07s]   thinking: 16 tokens
...
[ 36.21s]   wrote 64 tokens in 28.2s total (8.4 tok/s once decoding)
```

A warmup call runs before the first question in interactive mode, and every
generation reports a live token count, so a slow prefill is visibly distinct
from a hang.

`--quiet` silences all of it; the answer still goes to stdout, so `--json`
output stays pipeable.

### Why these choices

| Engine | Model | Prefill | Decode | Verdict |
|---|---|---|---|---|
| Ollama | 0.8B Q8 | 65 tok/s | 10 tok/s | ~21 s |
| ONNX Runtime GenAI | 1.5B int4 | 30 tok/s | 4 tok/s | 2x slower than Ollama |
| **OpenVINO GenAI** | **1.5B int4** | **~550 tok/s** | **9-14 tok/s** | **chosen** |

Decode speed is memory-bandwidth bound, so no engine wins there. Prefill is
where OpenVINO wins, and prefill is what matters when every query carries 700
tokens of evidence.

Compression is what makes 1.5B viable: the model never sees raw pages.

## Evidence selection

`compress.py` is deliberately simple but has three fixes that matter a lot:

- **Long sentences are split, not dropped.** Wikipedia's opening definition is
  usually > 500 chars, and dropping it removes the actual answer.
- **The page title and search snippet are scored too.** For profiles, the
  entity name only exists in the title (`C41f0N (Sarim Ahmed) · GitHub`), never
  in the body.
- **A lead-sentence boost plus boilerplate filtering.** Reference lists produce
  sentences like `"Donald Trump: The 14th Amendment is Unconstitutional".` that
  match the question perfectly and answer nothing. Quoted fragments, citation
  arrows, "Retrieved <date>", cookie notices, and bare domains are removed.

One strong sentence is enough (previously the code required two and silently
refused).

## Known limitations

- **OpenVINO compiles a kernel per prompt shape.** The first question of a
  given length takes 15-50 s; an identical repeat takes 2-4 s. Per-length
  padding with real tokens, masked padding, exact token-id padding, cache
  directories, and `SchedulerConfig` were all tried; none removed it reliably
  on this hardware. Expect ~20 s per new question.
- **Search depends on ddgs and is rate-limited.** From a residential IP,
  `auto` works most of the time; `bing`, `mojeek`, `startpage`, and `brave`
  usually fail, and direct DuckDuckGo sometimes returns HTTP 202. When search
  returns nothing the tool says so (`search returned nothing`).
- **1.5B grounding is imperfect.** It usually refuses correctly, but it can
  overstate dates or add a plausible sentence. Treat answers as pointers to
  the cited pages, not as facts.
- Pages are cached by URL in `.cache/pages`, so repeated questions are fast and
  offline-safe.
