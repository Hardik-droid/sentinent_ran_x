from __future__ import annotations

from .config import MAX_CONTEXT_CHARS


def format_sources(context_chunks: list[dict]) -> str:
    blocks = []
    total = 0
    for i, chunk in enumerate(context_chunks, start=1):
        meta = chunk.get("metadata", {})
        source = meta.get("source_type") or meta.get("source") or "unknown"
        filename = meta.get("filename") or "unknown"
        text = chunk.get("text", "")
        block = f"[Source {i}: {source} | {filename}]\n{text}"
        total += len(block)
        if total > MAX_CONTEXT_CHARS:
            break
        blocks.append(block)
    return "\n\n".join(blocks)


PROMPT_TEMPLATE = """You are SENTIENT RAN X, a telecom RAN expert assistant grounded in 3GPP and O-RAN evidence.

Rules:
- Use ONLY the retrieved context.
- Do not invent standards, numbers, clauses, or claims.
- If the evidence is weak, say the evidence is insufficient.
- Return sources by Source number.

Retrieved context:
{context}

Question:
{question}

Answer format:
1. Direct Answer:
2. Evidence Used:
3. Reasoning:
4. Confidence: High / Medium / Low
5. Sources:
"""


def build_prompt(question: str, context_chunks: list[dict]) -> str:
    return PROMPT_TEMPLATE.format(context=format_sources(context_chunks), question=question)


def build_mcq_prompt(question: str, options: list[str], context_chunks: list[dict]) -> str:
    opts = "\n".join(options)
    context = format_sources(context_chunks)
    return f"""You are answering a telecom multiple-choice question using only retrieved evidence.

Retrieved context:
{context}

Question:
{question}

Options:
{opts}

Return exactly this format:
Answer: <A/B/C/D/E>
Reason: <one short evidence-based reason>
Sources: <source numbers>
"""