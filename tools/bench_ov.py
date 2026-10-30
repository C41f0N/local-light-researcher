"""Benchmark OpenVINO GenAI on grounded QA prompts (warm, with TTFT/decode split).

Usage: .venv/bin/python bench_ov.py
"""
import time

import openvino_genai as ov_genai

MODEL_DIR = "models/qwen2.5-1.5b-ov-int4"

SYSTEM = (
    "Answer using ONLY the evidence. Cite as [1] or [2].\n"
    "Write 1-2 sentences. Do not explain your reasoning or restate the question.\n"
    "If the evidence lacks the answer, output exactly: NOT IN SOURCES"
)

PARA = (
    "Ollama is a lightweight runtime for running large language models on a local machine. "
    "It bundles model weights, a tokenizer, and a small HTTP server. By default the server "
    "binds to the loopback interface on port 11434. Applications send requests to endpoints "
    "such as /api/generate, /api/chat, and /api/tags. Quantized GGUF models reduce memory use. "
    "A Q4_K_M build of a one billion parameter model occupies roughly 0.7 GB of RAM. "
    "Generation speed on machines without a GPU is limited by memory bandwidth, so smaller "
    "models are faster. Lowering the context window reduces memory use and the time spent "
    "processing the prompt, which matters on machines without a graphics processor. "
)
EVIDENCE = "[1] " + PARA * 3 + "\n[2] " + PARA * 2

CASES = [
    ("grounded", "What port does the Ollama server use by default?", "11434"),
    ("missing", "What is the capital of Australia?", "NOT IN SOURCES"),
    ("multi", "How much RAM does a Q4 1B model need?", "0.7 GB"),
]


def build_prompt(question: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\nEVIDENCE\n{EVIDENCE}\n\nQUESTION: {question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def run(pipe, question, max_new=80):
    cfg = ov_genai.GenerationConfig()
    cfg.max_new_tokens = max_new
    cfg.do_sample = False
    cfg.repetition_penalty = 1.05
    cfg.apply_chat_template = False

    marks = []

    def streamer(token):
        marks.append(time.time())
        return False

    t0 = time.time()
    res = pipe.generate(build_prompt(question), cfg, streamer)
    total = time.time() - t0
    text = res.texts[0] if hasattr(res, "texts") else str(res)

    n = len(marks)
    ttft = (marks[0] - t0) if marks else total
    decode_rate = (n - 1) / max(marks[-1] - marks[0], 1e-9) if n > 1 else 0.0
    return text, ttft, n, decode_rate, total


def main():
    print("loading pipeline ...")
    t = time.time()
    pipe = ov_genai.LLMPipeline(MODEL_DIR, "CPU")
    print(f"loaded in {time.time() - t:.1f}s")

    print("warming up ...")
    run(pipe, "Say OK.", max_new=4)

    for name, q, expect in CASES:
        text, ttft, n, rate, total = run(pipe, q)
        print(f"\n--- {name} (expect {expect}) ---")
        print(f"ttft(prefill)={ttft:.2f}s | out={n} tok @ {rate:.1f} tok/s | total={total:.1f}s")
        print(text.strip()[:400])


if __name__ == "__main__":
    main()
