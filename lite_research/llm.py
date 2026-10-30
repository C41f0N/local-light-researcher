from __future__ import annotations

import time

import openvino_genai as ov_genai

from . import progress

SYSTEM_PROMPT = (
    "Answer using ONLY the evidence. Cite sources as [1], [2], etc.\n"
    "Write 1-2 sentences. Do not explain your reasoning or restate the question.\n"
    "If the evidence lacks the answer, output exactly: NOT IN SOURCES"
)

FREEFORM_PROMPT = (
    "Answer the question from your own knowledge in 1-3 sentences. "
    "If you are not sure, say so plainly."
)

# OpenVINO's CPU plugin compiles a kernel for each prompt shape, so the first
# question of a given length costs ~30 s and repeats cost ~2 s. We keep prompts
# under one budget and accept that cost; masking/padding did not avoid it.
PROMPT_TOKENS = 1024
QUESTION_MARKER = "\n\nQUESTION:"


class _TokenTicker(ov_genai.StreamerBase):
    """Report generation progress by token count, at most every 8 tokens.

    Decode speed is ~10 tok/s on this CPU, so an unreported 64-token answer
    looks frozen for ~6 s. Tokens are counted, not printed: the final text is
    tidied and validated before the user sees it.
    """

    def __init__(self, label: str = "thinking") -> None:
        super().__init__()
        self.label = label
        self.tokens = 0
        self.first_at = 0.0
        self.last_at = 0.0
        self._next_report = 8

    def write(self, token) -> ov_genai.StreamingStatus:  # noqa: ANN001
        now = time.perf_counter()
        if not self.first_at:
            self.first_at = now
        self.last_at = now
        self.tokens += 1 if isinstance(token, int) else len(token)
        if self.tokens >= self._next_report:
            self._next_report = self.tokens + 8
            progress.log(f"  {self.label}: {self.tokens} tokens")
        return ov_genai.StreamingStatus.RUNNING

    def end(self) -> None:
        pass

    def decode_rate(self) -> float:
        span = self.last_at - self.first_at
        return self.tokens / span if span > 0 else 0.0



class LocalLLM:
    """Thin wrapper around an OpenVINO GenAI int4 pipeline."""

    def __init__(self, model_dir: str, device: str = "CPU") -> None:
        self.model_dir = model_dir
        self.device = device
        progress.log("loading model")
        self.pipe = ov_genai.LLMPipeline(model_dir, device)
        self.tokenizer = self.pipe.get_tokenizer()
        self._shapes: set[int] = set()
        progress.log("model loaded")

    # -- prompt construction -------------------------------------------------
    def _render(self, system: str, user: str) -> str:
        return self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            add_generation_prompt=True,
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
        label: str = "thinking",
    ) -> str:
        prompt = self._pad_to_bucket(system, self._fit(system, user_content))

        config = ov_genai.GenerationConfig()
        config.max_new_tokens = max_new_tokens
        config.do_sample = False
        config.repetition_penalty = 1.05
        config.apply_chat_template = False

        ticker = _TokenTicker(label)
        n_prompt = self._count(prompt)
        progress.log(f"{label} ({n_prompt} prompt tokens)")
        if n_prompt not in self._shapes:
            self._shapes.add(n_prompt)
            progress.log(
                "  new prompt length: OpenVINO is compiling kernels for it, "
                "so the first token can take ~20-40s"
            )
        start = time.perf_counter()
        result = self.pipe.generate(prompt, config, ticker)
        elapsed = time.perf_counter() - start

        text = result.texts[0] if hasattr(result, "texts") else str(result)
        rate = ticker.decode_rate()
        progress.log(
            f"  wrote {ticker.tokens} tokens in {elapsed:.1f}s total "
            f"({rate:.1f} tok/s once decoding)"
        )
        return text.strip()

    def warmup(self, max_new_tokens: int = 64) -> None:
        """Compile the warmup shape once, up front."""
        self.answer(
            "EVIDENCE\n[1] Warmup.\n\nQUESTION: Reply with OK.",
            max_new_tokens=max_new_tokens,
            label="warming up (one-time kernel compile, can take ~30s)",
        )
        progress.log("ready")
