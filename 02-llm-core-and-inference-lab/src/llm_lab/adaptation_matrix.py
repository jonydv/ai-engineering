from __future__ import annotations

from pydantic import BaseModel


class AdaptationOption(BaseModel):
    approach: str
    adds_fresh_knowledge: bool
    enforces_consistent_behavior: bool
    best_when: str
    primary_risk: str


def adaptation_decision_matrix() -> list[AdaptationOption]:
    """Enterprise framework for choosing Prompting vs RAG vs Fine-Tuning vs Both."""
    return [
        AdaptationOption(
            approach="Prompting (Zero/Few-Shot)",
            adds_fresh_knowledge=False,
            enforces_consistent_behavior=False,
            best_when="Start here: fast prototyping, general reasoning, stable instructions.",
            primary_risk="Brittle on strict schemas or domain-specific jargon; cannot access private data.",
        ),
        AdaptationOption(
            approach="RAG",
            adds_fresh_knowledge=True,
            enforces_consistent_behavior=False,
            best_when="Dynamic private documents, compliance citations, low hallucination tolerance.",
            primary_risk="Retrieval recall failures and extra context-token cost/latency.",
        ),
        AdaptationOption(
            approach="Fine-Tuning (LoRA / QLoRA)",
            adds_fresh_knowledge=False,
            enforces_consistent_behavior=True,
            best_when="Consistent tone, strict JSON/classification, distilling large models into small fast ones.",
            primary_risk="Stale knowledge, training data curation cost, catastrophic forgetting.",
        ),
        AdaptationOption(
            approach="RAG + Fine-Tuning",
            adds_fresh_knowledge=True,
            enforces_consistent_behavior=True,
            best_when="High-volume enterprise assistants needing both fresh grounded facts and reliable formatting.",
            primary_risk="Highest operational complexity (index pipeline + model versioning + evals).",
        ),
    ]
