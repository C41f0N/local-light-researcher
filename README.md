# local-light-researcher

A small, CPU-only question answering tool. It searches the web, reads the pages,
compresses them to a few hundred tokens of evidence, and answers with a 1.7B
int4 model. Every answer is grounded in fetched text, so it does not depend on
the model's training cutoff and cannot answer from memory.

Built for an Intel i7-6600U (2 cores, AVX2, no GPU, 7.6 GB RAM): ~20 s for a
new question, ~3 s when repeating a prompt shape, ~2.3 GB RSS.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1.2 GB, once
.venv/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download(
    "OpenVINO/Qwen3-1.7B-int4-ov",
    local_dir="models/qwen3-1.7b-ov-int4",
    allow_patterns=["*.xml", "*.bin", "*.json", "*.txt", "*.model"],
)
EOF

.venv/bin/python research.py                     # interactive (recommended)
.venv/bin/python research.py "who is imran khan" # one-shot
```

Options: `--sources 5`, `--evidence-tokens 700`, `--max-new-tokens 64`,
`--show-evidence`, `--json`, `--no-search`, `--no-warmup`, `--quiet`,
`--no-fire`, `--demo-fire`, `--rephrase auto|always|off`, `--device CPU`.

### Browsing sources

Every answer lists numbered sources, and in interactive mode you can read the
pages behind them. The list can be hidden with `--no-sources` or toggled live
with `Alt+S` (or `sources off` / `sources on`); toggling it back on reprints
the current answer's sources.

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

### Follow-up questions

Follow-ups are explicit. Ask a question normally, then press `Alt+F` to turn
context on; the last answer becomes the first turn of the thread, and every
question after that carries the conversation until `Alt+N` clears it.

While context is on, a follow-up is first retrieved from the pages of the
previous answer: the compressor re-scores those documents against the new
question, and if the resulting evidence covers it the answer is produced
without searching the web again. Only when those sources fall short is the
search query condensed from the thread's topic (e.g. `gpu prices` +
`what about the 4090?` → `gpu prices what about the 4090`) and a fresh search
run. Anaphoric follow-ups ("its", "that", "what about...") are rewritten into
a standalone question (e.g. `what is its population?` → `What is the
population of Paris?`) before the answer step, so the answer prompt stays a
plain evidence-and-question pair. Feeding the raw conversation into this small
model made it refuse; resolving the question first avoids that.
A question that clearly leaves the topic skips the condensed query and the
context block, so old threads cannot pollute a new subject.

The footer shows `context: <topic> · N turns · ~T tokens` and the token count
is a rough prefill cost. At ~400 tokens it warns (`⚠`) and repeats the warning
every ~100 tokens; clear with `Alt+N`. Nothing is truncated automatically.

| Key | Action |
| --- | --- |
| `Alt+F` | follow-up mode on/off |
| `Alt+N` | clear the thread and leave follow-up mode |
| `Alt+S` | sources for the current answer |
| `Alt+H` | help |
| `Alt+Q` | quit |

`follow` and `new` work as typed commands too.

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
llm.py        Qwen3-1.7B-Instruct int4 via OpenVINO GenAI, greedy decode
   |
   v
pipeline.py   strip the NOT IN SOURCES sentinel, validate citations, tidy
```

Compression is fully deterministic — no model call, no JSON parsing, ~0.1 s.
The model is asked once, with a strict prompt: answer only from the evidence,
cite as `[1]`, and otherwise output `NOT IN SOURCES`.

### Progress output

On a terminal the status is a two-pane `rich` view on stderr: the stage line
and the streamed answer on the left, a small bonfire on the right. Keeping
them in separate columns means the animation and the text never overwrite
each other. The fire starts as a few embers, grows while the model loads, and
burns fully once the model is warm. It is only shown while the model is
actually running; search, reading and compression use a plain spinner. The
view is hidden while the REPL waits at the prompt.

```
The capital of France is Paris.          ░░▄▄░░
It is the largest city in France.       ░░▄▄▄░░
                                         ░▄▄▄▄░
                                        ░▄▄▄▄▄░
                                        ░▄▄▄▄▄░
                                       ░▄▄▄▄▄▄░
                                       ░▄▄▄▄▄▄░
```

The fire is eight columns wide and seven terminal rows tall (two pixel rows
per cell). Its base is a small hill of permanent fuel that starts black like
coal and ignites as heat rises; heat diffuses upward so the flame builds instead of
scrolling, dim pixels render as near-black smoke, and the hottest core is
bright yellow. Each cell is a `▄` with the upper pixel as background and the
lower as foreground. `NO_COLOR` falls back to a monochrome ramp, and the
animation costs ~0.2% of one core at 15 fps. `--demo-fire` plays the ignition
without loading the model; `--no-fire` keeps the old one-line spinner.

The block clears itself and leaves the answer, followed by one quiet line:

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

`compress.py` is deliberately simple but has these fixes that matter a lot:

- **Long sentences are split, not dropped.** Wikipedia's opening definition is
  usually > 500 chars, and dropping it removes the actual answer.
- **The page title and search snippet are scored too.** For profiles, the
  entity name only exists in the title (`C41f0N (Sarim Ahmed) · GitHub`), never
  in the body.
- **A lead-sentence boost plus boilerplate filtering.** Reference lists produce
  sentences like `"Donald Trump: The 14th Amendment is Unconstitutional".` that
  match the question perfectly and answer nothing. Quoted fragments, citation
  arrows, "Retrieved <date>", cookie notices, and bare domains are removed.
- **Question-shaped sentences are skipped.** FAQ pages repeat the question as a
  heading; selecting it fills the evidence with things like "How old is Hasan
  Raheem?" and crowds out the answer.
- **Common question words are expanded.** "wife" also matches sentence 3
  wording like `Spouse: Noor-Us-Saba`, which otherwise scores zero and never
  reaches the model. Covers wife/husband/spouse/married/name/born/died/age.
- **Title and lead bonuses only rank real matches.** A sentence with no lexical
  overlap is kept only when the page title *is* the entity (profile pages),
  instead of letting incidental title overlap drag in junk paragraphs.

One strong sentence is enough (previously the code required two and silently
refused).

## Multi-part questions

`hasan raheem's wife's name? Is she hazara?` used to get a single verdict for
both parts, so one unsupported half could sink the other. Now:

- The question is split on `?`, or on `and` when both sides have at least three
  words ("black and white" is left alone).
- The parts are numbered in the prompt, and the model is asked for one line per
  part, writing `not in sources` on the line it cannot support.
- Only a fully unsupported answer counts as a refusal. A partial answer keeps
  the supported half and marks the rest.

```
> hasan raheem's wife's name? Is she hazara?
1) Hasan Raheem's wife's name is Noor-us-Sabah.
2) No information found about her being Hazara.
```

The small model only does this when the evidence actually contains the name — if the
fetched pages never mention it, the whole answer is still a refusal, correctly.

## Benchmark

`bench/qa.py` runs a fixed set of 19 questions through the real pipeline —
search, fetch, compression and generation — and scores each answer.

```bash
.venv/bin/python bench/qa.py                                  # default model
.venv/bin/python bench/qa.py --model models/qwen2.5-3b-ov-int4   # a slower 3B
.venv/bin/python bench/qa.py --limit 5 --rephrase off
```

Each case expects either any of a few substrings or a refusal. Numeric
expectations are compared within 5%, so `260,644,372` and `about 260 million`
both satisfy the population question. Results go to
`/tmp/opencode/bench/<model>.jsonl` (one JSON object per question, including
timings, coverage, extra queries and sources) and a summary beside it.

Current results (19 questions, `--rephrase auto`, default settings):

| Model | Size | Pass | Median | Generate | Peak RSS |
|---|---|---|---|---|---|
| Qwen2.5-1.5B int4 | 0.89 GB | 16/19 | 28.3 s | 20.4 s | 2.3 GB |
| **Qwen3-1.7B int4** | 1.21 GB | **18/19** | **26.0 s** | 20.8 s | 2.3 GB |
| Qwen2.5-3B int4 (sym) | 1.78 GB | 17/19 | 55.6 s | 46.6 s | 4.0 GB |
| LFM3-1.7B int4 | 1.09 GB | 14/19 | 58.9 s | 42.5 s | — |
| MiniCPM5-1B int4 | 0.77 GB | 14/19 | 26.3 s | 15.2 s | — |

The 3B is twice as slow without being more accurate, so it is not the default.
LFM3 requires OpenVINO 2026.5 and on 2026.4 prefixes every answer with the
refusal sentinel before answering anyway, so it is unusable here. MiniCPM5-1B
is the fastest option but chatty: it sometimes explains the sources instead of
answering, and it repeated Wikipedia's disputed 1952 birth date.
Qwen3-1.7B matches the 1.5B on speed while answering the questions both others
got wrong (the 2022 World Cup, Trump's term numbers, Imran Khan's birth date).
Its only failure is a question where search returned nothing at all.

Qwen3 thinks by default, which would spend the whole answer budget on a
reasoning trace. `llm.py` detects an `enable_thinking` variable in the chat
template and renders with `extra_context={"enable_thinking": False}`, so the
prompt ends with an empty `thinking` block and generation starts on the answer.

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
- **Small-model grounding is imperfect.** It usually refuses correctly, but it can
  overstate dates or repeat a disputed footnote (it once answered "25 November
  1952" from Wikipedia's "some sources state… this mistake" sentence). Treat
  answers as pointers to the cited pages, not as facts.
- Pages are cached by URL in `.cache/pages`, so repeated questions are fast and
  offline-safe.
