from __future__ import annotations

import os
import sys
import time

import openvino_genai as ov_genai

from . import progress

SYSTEM_PROMPT = (
    "Answer using ONLY the evidence. Cite sources as [1], [2], etc.\n"
    "Write 1-2 sentences. Do not explain your reasoning or restate the question.\n"
    "If nothing in the evidence answers it, reply exactly: NOT IN SOURCES"
)

FREEFORM_PROMPT = (
    "Answer the question from your own knowledge in 1-3 sentences. "
    "If you are not sure, say so plainly."
)

QUERY_PROMPT = (
    "Turn the question into web search queries. Use keywords, not sentences.\n"
    "One query per line, at most 2. No numbering, no quotes, no explanation.\n"
    "Reply with the queries only."
)

QUERY_TERMS_PROMPT = (
    "Extract 3 to 5 keywords from the question that would appear verbatim in a "
    "factual answer. Output only the keywords, space-separated, no explanation.\n"
    "Example: 'who is the CEO of Microsoft' -> 'CEO Microsoft Satya Nadella'"
)

CONDENSE_PROMPT = (
    "Rewrite the follow-up as a standalone web search query using the "
    "conversation. Output only the query, no explanation."
)

RESOLVE_PROMPT = (
    "Rewrite the follow-up as a complete standalone question using the "
    "conversation. Output only the question, no explanation."
)

_STOP_WORDS = set(
    "a an and are as at be by for from in into is it of on or the to was were "
    "what who when where why how which".split()
)

# OpenVINO's CPU plugin compiles a kernel for each prompt shape, so the first
# question of a given length costs ~30 s and repeats cost ~2 s. We keep prompts
# under one budget and accept that cost; masking/padding did not avoid it.
PROMPT_TOKENS = 1024
QUESTION_MARKER = "\n\nQUESTION:"


class _TokenTicker(ov_genai.StreamerBase):
    """Count tokens and, when ``stream`` is set, print them live.

    Decode speed is ~10 tok/s on this CPU, so an unreported 64-token answer
    looks frozen for ~6 s. When streaming, the text is written to stderr as it
    is produced; otherwise only the token count is tracked and the final text
    is tidied and validated before the user sees it.
    """

    def __init__(
        self,
        label: str = "thinking",
        stream: bool = False,
        tokenizer=None,
    ) -> None:
        super().__init__()
        self.label = label
        self.stream = stream
        self._tokenizer = tokenizer
        self.tokens = 0
        self.first_at = 0.0
        self.last_at = 0.0
        self._next_report = 8
        self._chunks: list[str] = []
        self._streaming = False
        if stream:
            # Keep the fire animating in place while tokens stream below it.
            progress.start_streaming()
            self._streaming = True

    def _detok(self, token) -> str:  # noqa: ANN001
        if isinstance(token, str):
            return token
        if isinstance(token, (list, tuple)):
            ids = list(token)
        else:
            ids = [token]
        try:
            return self._tokenizer.decode(ids) if hasattr(self, "_tokenizer") else ""
        except Exception:
            return ""

    def write(self, token) -> ov_genai.StreamingStatus:  # noqa: ANN001
        now = time.perf_counter()
        if not self.first_at:
            self.first_at = now
        self.last_at = now

        text = self._detok(token)
        if isinstance(token, int):
            self.tokens += 1
        elif isinstance(token, (list, tuple)):
            self.tokens += len(token)
        else:
            self.tokens += max(1, len(str(token).split()))

        if text:
            self._chunks.append(text)
            if self.stream:
                progress.append_answer(text)

        if not self.stream and self.tokens >= self._next_report:
            self._next_report = self.tokens + 8
            progress.status(f"{self.label}… {self.tokens} tokens")
        return ov_genai.StreamingStatus.RUNNING

    def end(self) -> None:
        if self._streaming:
            progress.stop_streaming()
            self._streaming = False

    def streamed_text(self) -> str:
        return "".join(self._chunks)

    def decode_rate(self) -> float:
        span = self.last_at - self.first_at
        return self.tokens / span if span > 0 else 0.0



def _template_toggles_thinking(tokenizer: ov_genai.Tokenizer) -> bool:
    """True when rendering with ``enable_thinking: False`` changes the prompt.

    Qwen3, LFM3 and MiniCPM5 all default to a reasoning trace and all accept
    the variable; Qwen2.5 ignores it and renders identically. Comparing the
    two renders is more reliable than parsing tokenizer_config, which some
    OpenVINO IRs ship without a chat template at all.
    """
    messages = [{"role": "user", "content": "ping"}]
    try:
        plain = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        quiet = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            extra_context={"enable_thinking": False},
        )
    except Exception:
        return False
    return quiet != plain


class LocalLLM:
    """Thin wrapper around an OpenVINO GenAI int4 pipeline.

    Handles both plain text exports (``openvino_model.xml``) and VLM exports
    whose language model lives in ``openvino_language_model.xml`` next to
    separate text-embedding and vision submodels. Qwen3.5 ships in that layout;
    it is used text-only here, so the vision weights are loaded but never fed.
    """

    def __init__(self, model_dir: str, device: str = "CPU") -> None:
        self.model_dir = model_dir
        self.device = device
        progress.ignite()
        progress.set_fire_allowed(True)
        progress.status("Waking up the model")
        self._vlm = os.path.isfile(
            os.path.join(str(model_dir), "openvino_language_model.xml")
        )
        if self._vlm:
            self.pipe = ov_genai.VLMPipeline(model_dir, device)
        else:
            self.pipe = ov_genai.LLMPipeline(model_dir, device)
        self.tokenizer = self.pipe.get_tokenizer()
        self._shapes: set[int] = set()
        self._no_think = _template_toggles_thinking(self.tokenizer)
        self.last_stats: tuple[int, float, float] = (0, 0.0, 0.0)
        self.last_streamed: bool = False
        progress.status("Model ready")

    # -- prompt construction -------------------------------------------------
    def _render(self, system: str, user: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if self._no_think:
            # Qwen3 thinks by default, which would spend the whole answer
            # budget on  thinking and leave nothing for the grounded line.
            return self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                extra_context={"enable_thinking": False},
            )
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True
        )

    def _encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text).input_ids.data.reshape(-1))

    def _count(self, text: str) -> int:
        return len(self._encode(text))

    def _fit(self, system: str, user: str) -> str:
        """Trim only the evidence if the prompt would overflow the bucket.

        Trimming from the end of ``user`` would delete the question itself, and
        the model then sees evidence with nothing to answer.
        """
        evidence, sep, question = user.partition(QUESTION_MARKER)
        for _ in range(10):
            if self._count(self._render(system, user)) <= PROMPT_TOKENS:
                break
            # Keep at least a short stub of the evidence so the task is clear.
            cut = max(int(len(evidence) * 0.8), 120)
            if cut >= len(evidence):
                break
            evidence = evidence[:cut]
            user = f"{evidence}{sep}{question}"
        return user

    def _pad_to_bucket(self, system: str, user: str) -> str:
        """Return the rendered prompt (padding disabled, see PROMPT_TOKENS)."""
        return self._render(system, user)

    # -- generation ----------------------------------------------------------
    def answer(
        self,
        user_content: str,
        system: str = SYSTEM_PROMPT,
        max_new_tokens: int = 64,
        label: str = "Thinking",
        fit: bool = True,
        stream: bool = False,
    ) -> str:
        stream = stream and progress.is_view()
        # The fire belongs to model runs, not search/fetch stages.
        progress.set_fire_allowed(True)
        progress.burn()
        body = self._fit(system, user_content) if fit else user_content
        prompt = self._pad_to_bucket(system, body)

        # Render the stage line (and fire, if it is the model's turn) before
        # streaming starts, so the left pane has something to append to.
        progress.status(f"{label}…")

        config = ov_genai.GenerationConfig()
        config.max_new_tokens = max_new_tokens
        config.do_sample = False
        config.repetition_penalty = 1.05
        config.apply_chat_template = False

        ticker = _TokenTicker(label, stream=stream, tokenizer=self.tokenizer)
        n_prompt = self._count(prompt)
        if n_prompt not in self._shapes:
            self._shapes.add(n_prompt)
            if not stream:
                progress.status(f"{label}… (first time at this length, give it a moment)")
        else:
            if not stream:
                progress.status(f"{label}…")
        start = time.perf_counter()
        if self._vlm:
            # VLMPipeline takes its payload as keyword arguments; with no
            # images/videos it runs the text-only path.
            result = self.pipe.generate(
                prompt, generation_config=config, streamer=ticker
            )
        else:
            result = self.pipe.generate(prompt, config, ticker)
        elapsed = time.perf_counter() - start

        # Prefer the text we streamed; fall back to the result object.
        streamed = ticker.streamed_text().strip()
        self.last_streamed = bool(streamed)
        if streamed:
            text = streamed
        elif isinstance(result, str):
            text = result
        elif hasattr(result, "texts"):
            text = result.texts[0]
        else:
            text = str(result)
        # A template that ignored enable_thinking may still leave a stray
        # close tag at the start of the answer; it is never content.
        text = text.strip().removeprefix("</think>").strip()
        rate = ticker.decode_rate()
        self.last_stats = (ticker.tokens, elapsed, rate)
        # The first answer also compiles the prompt shape, which is most of the
        # "warmup" in one-shot mode; flare up as soon as it lands.
        progress.burn()
        return text.strip()

    def write_queries(self, question: str, max_new_tokens: int = 48) -> str:
        """Ask the model for a few short search queries (raw text, unparsed)."""
        return self.answer(
            f"QUESTION: {question}",
            system=QUERY_PROMPT,
            max_new_tokens=max_new_tokens,
            label="Writing better searches",
            fit=False,
        )

    def generate_query_terms(self, question: str, max_new_tokens: int = 20) -> list[str]:
        """Generate 3-5 retrieval keywords from the question (RAG path).

        These are fed to BM25 instead of the raw question tokens, so the
        retrieval step benefits from the model's understanding of what words
        actually appear in a factual answer.
        """
        terms_text = self.answer(
            f"QUESTION: {question}",
            system=QUERY_TERMS_PROMPT,
            max_new_tokens=max_new_tokens,
            label="Extracting search terms",
            fit=False,
            stream=False,
        )
        # Pull out the first line, split on whitespace, drop junk.
        first = terms_text.strip().splitlines()[0] if terms_text.strip() else ""
        terms = [t.strip(".,;:!?\"'()[]") for t in first.split()]
        terms = [t for t in terms if len(t) > 1 and t.lower() not in _STOP_WORDS]
        return terms[:6]

    def condense_query(self, conversation: str, question: str) -> str:
        """Rewrite a follow-up into a standalone search query (model fallback)."""
        raw = self.answer(
            f"CONVERSATION:\n{conversation}\n\nFOLLOW-UP: {question}",
            system=CONDENSE_PROMPT,
            max_new_tokens=24,
            label="Resolving the follow-up",
            fit=False,
            stream=False,
        )
        first = raw.strip().splitlines()[0] if raw.strip() else ""
        return first.strip() or question

    def resolve_question(self, conversation: str, question: str) -> str:
        """Rewrite an anaphoric follow-up as a standalone question."""
        raw = self.answer(
            f"CONVERSATION:\n{conversation}\n\nFOLLOW-UP: {question}",
            system=RESOLVE_PROMPT,
            max_new_tokens=32,
            label="Resolving the follow-up",
            fit=False,
            stream=False,
        )
        first = raw.strip().splitlines()[0] if raw.strip() else ""
        return first.strip().rstrip("?") + "?" if first.strip() else question

    def warmup(self, max_new_tokens: int = 64) -> None:
        """Compile the warmup shape once, up front."""
        self.answer(
            "EVIDENCE\n[1] Warmup.\n\nQUESTION: Reply with OK.",
            max_new_tokens=max_new_tokens,
            label="Warming up (only on the first run)",
        )
        progress.burn()
        progress.status("Ready")
