"""Shared model specifications, task budgets, and prompts for SLM4MobileHealth."""

from __future__ import annotations

from dataclasses import dataclass

TASKS = ("mortality", "readmission", "los")

# Validation-selected task-aware budgets and scoring methods (Section IV / Experimental Setup)
TASK_BUDGETS = {
    "mortality": 1024,
    "readmission": 256,
    "los": 512,
}

TASK_SELECTORS = {
    "mortality": "semantic",
    "readmission": "lexical",
    "los": "lexical",
}

INPUT_POLICIES = ("full_input", "head_tail", "task_aware", "random_chunks")
SMALL_MODELS = ("Gemma-3-4B-IT", "Qwen3-4B", "MedGemma-4B-IT")
LARGE_MODELS = ("Gemma-3-27B-IT", "Qwen3-32B", "MedGemma-27B-IT")


@dataclass(frozen=True)
class ModelSpec:
    hf_id: str
    revision: str | None
    scale: str  # "4b" or "large"


MODELS: dict[str, ModelSpec] = {
    "Gemma-3-4B-IT": ModelSpec(
        hf_id="google/gemma-3-4b-it",
        revision="093f9f388b31de276ce2de164bdc2081324b9767",
        scale="4b",
    ),
    "Qwen3-4B": ModelSpec(
        hf_id="Qwen/Qwen3-4B",
        revision="1cfa9a7208912126459214e8b04321603b3df60c",
        scale="4b",
    ),
    "MedGemma-4B-IT": ModelSpec(
        hf_id="google/medgemma-4b-it",
        revision="290cda5eeccbee130f987c4ad74a59ae6f196408",
        scale="4b",
    ),
    "Gemma-3-27B-IT": ModelSpec(
        hf_id="google/gemma-3-27b-it",
        revision="005ad3404e59d6023443cb575daa05336842228a",
        scale="large",
    ),
    "Qwen3-32B": ModelSpec(
        hf_id="Qwen/Qwen3-32B",
        revision="9216db5781bf21249d130ec9da846c4624c16137",
        scale="large",
    ),
    "MedGemma-27B-IT": ModelSpec(
        hf_id="google/medgemma-27b-it",
        revision="2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f",
        scale="large",
    ),
}

SYSTEM_PROMPT = (
    "You are producing a numeric prediction for a retrospective clinical-note "
    "benchmark. Some explicit target statements have been replaced with "
    "[TARGET_INFORMATION_REMOVED]. Use the remaining clinical evidence. Return only "
    "the requested JSON object, with no explanation or Markdown."
)

PROMPT_TASK_INSTRUCTIONS = {
    "mortality": (
        "Estimate the probability that this hospital admission ended in death "
        "(hospital_expire_flag=1). Return exactly one JSON object with one key "
        "named risk and a numeric probability from 0 to 1."
    ),
    "readmission": (
        "Estimate the probability that the same patient has a subsequent recorded "
        "hospital admission beginning strictly after discharge and within 30 days. "
        "A qualifying recorded admission is positive regardless of the mortality "
        "indicator; absence of that admission is negative. Return exactly one JSON "
        "object with one key named risk and a numeric probability from 0 to 1."
    ),
    "los": (
        "Estimate the duration, in hours, of the final ICU stay within this hospital "
        "admission. If there are multiple ICU stays, use only the final stay. "
        "Return exactly one JSON object with one key named los_hours and a "
        "nonnegative numeric value."
    ),
}

SFT_TASK_PROMPTS = {
    "mortality": (
        "Predict whether this hospital admission ended in death "
        "(hospital_expire_flag=1). Use label 1 for death and label 0 for survival."
    ),
    "readmission": (
        "Predict whether the same patient has a subsequent recorded hospital "
        "admission beginning strictly after discharge and within 30 days. Use "
        "label 1 when that admission exists and label 0 otherwise."
    ),
    "los": (
        "Estimate the duration, in hours, of the final ICU stay within this "
        "hospital admission. If there are multiple ICU stays, use only the "
        "final stay. Return the final-stay duration, not combined ICU or "
        "hospital duration."
    ),
}
