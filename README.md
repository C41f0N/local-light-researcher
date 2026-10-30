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
`--rephrase auto|always|off`, `--device CPU`.

### Browsing sources

Every answer lists numbered sources, and in interactive mode you can read the
pages behind them:

```
> who is sarim ahmed, the programmer
...answer...

Sources:
  [1] Sarim Ahmed - Senior Software Engineer — https://sarimahmed.net/

  (type 1 to read the source, or 'help')

> 1
```

`1` opens that page in `less` — the sentences that were used as evidence come
first, then the full extracted text. Scroll with the usual keys, `/` to search,
`q` to come back to the prompt. With no `less`, or when output is piped, it
prints inline instead.

Commands:

| Command | What it does |
|---|---|
| `1`, `2`, … | read that source (also `read 2`) |
| `sources`, `s` | list the current sources again |
| `url 2` | print just the URL |
| `open 2` | open it in the default browser |
| `history`, `h` | list the last 5 questions |
| `pick 2` | switch the current answer to history item 2 |
| `evidence` | toggle the evidence sent to the model |
| `help`, `?` | command list |
| `exit`, `quit`, `q` | leave |

The last five answers are kept in memory (full page text capped at 120k
characters per source), so `history` / `pick` can revisit earlier pulls without
searching again.

### Search refinement

Vague wording ("can you tell me who…", two-part questions, comparisons) is
rewritten into a couple of keyword searches before searching. Plain factual
questions are left alone unless the first attempt is weak — no results, fewer
than two usable pages, no evidence, or evidence that covers less than 60% of
the question (weighted by word length, so a stray "2026" can't mask a missing
name).

When it runs, the model gets one short call ("at most 2 keyword queries, one
per line"). Output is parsed defensively: full questions, quoted prose, lines
longer than 10 words, and duplicates of the original query are discarded, with
a deterministic keyword fallback if nothing survives. Extra results are merged
behind the original ones, only unseen URLs are fetched, and the better evidence
pack wins — but only if it also covers at least as much of the question.

`--rephrase auto` (default) does the above, `always` forces it, `off` disables
it. `--show-evidence` lists the extra searches used, and `--json` includes them
under `queries`.

The first refined question in a session pays a one-time kernel compile for the
query prompt (~20 s); after that the call is ~1–2 s. A simple question never
pays it at all.

## How it works

```
question
   |
   +--> refine.py   chatty/weak? one model call -> up to 2 extra queries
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

A single status line spins in place on stderr, so a 30 s wait feels alive
without filling the terminal:

```
⠹ Waking up the model
⠼ Searching the web
⠴ Reading pages… 3/5
⠦ Picking out the relevant parts
⠇ Thinking… 24 tokens
```

It then clears and leaves the answer, followed by one quiet line:

```
Imran Khan is a Pakistani politician, cricketer, and philanthropist ...

  answered in 12.4s

Sources:
  [1] Imran Khan - Wikipedia — https://en.wikipedia.org/wiki/Imran_Khan
```

When stderr is not a terminal (piping, `--json`) it degrades to one plain line
per stage with no spinner and no timestamps. `--quiet` silences it entirely;
answers always go to stdout.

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
