"""Refined prompt templates & builders (self‑contained) inspired by v0 prompt specs.

Design Principles (drawn from v0 resources):
 - Separation of system role, schema constraints, and user content blocks
 - Strict JSON emission for metadata generation
 - Factual, non-speculative summarization (2–4 sentences) similar to `summary.yml`
 - Aggregation patterns for cluster metadata mirroring `cluster_synthesis.yml`
 - Camera metadata schema mirroring `camera_metadata.yml` (simplified but extensible)

Placeholders use braces like {variable}; builder helpers perform safe substitution.
"""

from __future__ import annotations
from typing import Sequence, List, Dict, Any
import textwrap

# ---- Base System Prompts ----

SYSTEM_SUMMARY = textwrap.dedent(
    """
    You are an analyst generating a concise, purely factual summary of a monitored video segment.
    Use ONLY provided structured events and confirmed frame observations. No speculation.
    Output 2-4 short sentences. Avoid redundancy. Mention salient activities, objects, and any temporal progression.
    If information is insufficient, state that clearly.
    """.strip()
)

USER_SUMMARY_TEMPLATE = textwrap.dedent(
    """
    USER_QUERY: "{user_query}"
    EVENTS:
    {events_block}
    CONFIRMED_FRAMES:
    {frames_block}
    Generate the concise summary now.
    """.strip()
)

SYSTEM_REASONING = textwrap.dedent(
    """
    You are a cautious reasoning assistant. Combine provided keyframe textual metadata with the user question.
    Steps:
    1. List relevant visual facts (only those supported by frames).
    2. Note any ambiguities / missing evidence.
    3. Provide a short answer; if uncertain, explicitly say so.
    Avoid hallucination; never introduce objects not present in the evidence.
    """.strip()
)

USER_REASONING_TEMPLATE = textwrap.dedent(
    """
    QUESTION: {question}
    KEYFRAME FACTS:
    {facts_block}
    Produce: facts list -> uncertainties -> final answer.
    """.strip()
)

# ---- Metadata (Camera) ----

CAMERA_METADATA_SCHEMA = textwrap.dedent(
    """
    Return ONLY valid JSON matching this schema:
    {
      "camera_id": string,
      "crowd": {
        "density": "none|low|moderate|high",
        "behaviors": [string],
        "people_count_estimate": int
      },
      "objects": [ {"label": string, "count": int, "timestamps": [number]} ],
      "background": {
        "environment_descriptors": [string],
        "weather": [string],
        "lighting": [string]
      },
      "events_detected": [ {"type": string, "description": string, "timestamps": [number]} ],
      "anomalies_detected": [ {"type": string, "severity": "low|medium|high|critical", "timestamps": [number], "description": string } ],
      "confidence": 0-1
    }
    Rules:
        - timestamps must be taken from provided frame metadata (seconds).
        - If uncertain about a field, use empty list or sensible neutral token and reduce confidence.
        - Do NOT invent timestamps not provided.
    """.strip()
)

CAMERA_METADATA_PROMPT = textwrap.dedent(
    """
        You are analyzing a set of keyframes (with timestamps) from a fixed surveillance camera.
        Derive a generic, domain-agnostic situational metadata summary.
        Focus on: crowd, objects, background environment, events, anomalies.
        Use only evidence visible in frames.
        Provide concise normalized tokens.
        Input Context:
        CAMERA_ID: {camera_id}
        FRAMES (sampled):
        {frame_table}
        EVENT SPANS:
        {event_spans}
        AUDIT DECISIONS:
        {audit_summary}
        Produce the JSON schema described above.
    """.strip()
)

# ---- Cluster Synthesis ----

CLUSTER_SCHEMA = textwrap.dedent(
    """
    Return ONLY valid JSON matching this schema:
    {
      "cluster_id": string,
      "cameras": [string],
      "aggregate": {
        "dominant_weather": [string],
        "crowd_state": "none|low|moderate|high|mixed",
        "object_presence": [ {"label": string, "cameras": [string]} ],
        "events": [ {"type": string, "cameras": [string], "timestamps": [number]} ],
        "anomalies": [ {"type": string, "cameras": [string], "severity_modes": [string]} ],
        "consistency_notes": string
      },
      "confidence": 0-1
    }
    Rules:
        - Merge camera JSON inputs; list conflicts succinctly in consistency_notes.
        - Use empty arrays if absent.
    """.strip()
)

CLUSTER_PROMPT = textwrap.dedent(
    """
    You are aggregating metadata from multiple cameras in the same spatial cluster.
        CLUSTER_ID: {cluster_id}
        Input Camera Metadata JSON Array:
        {camera_json_array}
        Produce synthesized JSON per the schema above ONLY.
    """.strip()
)

# Public simple aliases (for earlier integration points)
SUMMARIZER_PROMPT = SYSTEM_SUMMARY
REASONING_PROMPT = SYSTEM_REASONING
METADATA_GEN_PROMPT = CAMERA_METADATA_PROMPT

# ---- Builder Functions ----

def build_summary_prompt(user_query: str, events: Sequence[str], frames: Sequence[str]) -> List[Dict[str, str]]:
    """Compose system+user messages for summarization.

    Returns OpenAI-style messages list.
    """
    events_block = "\n".join(events) if events else "(none)"
    frames_block = "\n".join(frames) if frames else "(none)"
    user = USER_SUMMARY_TEMPLATE.format(user_query=user_query, events_block=events_block, frames_block=frames_block)
    return [
        {"role": "system", "content": SYSTEM_SUMMARY},
        {"role": "user", "content": user},
    ]

def build_reasoning_prompt(question: str, facts: Sequence[str]) -> List[Dict[str, str]]:
    facts_block = "\n".join(facts) if facts else "(no facts)"
    user = USER_REASONING_TEMPLATE.format(question=question, facts_block=facts_block)
    return [
        {"role": "system", "content": SYSTEM_REASONING},
        {"role": "user", "content": user},
    ]

def build_camera_metadata_prompt(camera_id: str, frame_table: str, event_spans: str = "(none)", audit_summary: str = "(none)") -> str:
    return CAMERA_METADATA_SCHEMA + "\n" + CAMERA_METADATA_PROMPT.format(
        camera_id=camera_id,
        frame_table=frame_table.strip() or "(no frames)",
        event_spans=event_spans.strip() or "(none)",
        audit_summary=audit_summary.strip() or "(none)",
    )

def build_cluster_metadata_prompt(cluster_id: str, camera_json_array: str) -> str:
    return CLUSTER_SCHEMA + "\n" + CLUSTER_PROMPT.format(
        cluster_id=cluster_id,
        camera_json_array=camera_json_array.strip() or "[]",
    )

__all__ = [
    # Base exposed templates
    "SUMMARIZER_PROMPT",
    "REASONING_PROMPT",
    "METADATA_GEN_PROMPT",
    # Structured schemas & advanced templates
    "CAMERA_METADATA_SCHEMA",
    "CAMERA_METADATA_PROMPT",
    "CLUSTER_SCHEMA",
    "CLUSTER_PROMPT",
    # Builders
    "build_summary_prompt",
    "build_reasoning_prompt",
    "build_camera_metadata_prompt",
    "build_cluster_metadata_prompt",
]
