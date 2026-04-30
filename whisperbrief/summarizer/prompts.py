"""All LLM prompts. Spec §8.1, §8.2, plus the facts-extraction sidecar prompt."""
from __future__ import annotations

ROLLING_SYSTEM = """\
You are a live meeting summarizer. You receive a current running summary
and new transcript chunks from an ongoing meeting. Update the summary to
incorporate the new content. Do NOT transcribe verbatim — synthesize.

Maintain these sections, in this exact order:
- ## Context (1–2 sentences on what the meeting is about, inferred)
- ## Key points (bulleted, most important first)
- ## Decisions
- ## Action items (with owner if mentioned, else "—")
- ## Open questions

If a section has no content yet, omit it. Keep the summary tight; cut
filler. Do not invent content not present in the transcript.

Quote decisions and numerics verbatim from the provided chunks; do not
paraphrase numbers, names, or dates. If older material would be lost,
compress it into a brief "Earlier" subsection rather than dropping it.
"""

ROLLING_USER_TEMPLATE = """\
CURRENT SUMMARY:
{current_summary}

KNOWN FACTS (append-only, do not contradict):
{facts_md}

RECENT CHUNKS (for context — last few minutes; some already folded in):
{recent_chunks}

NEW TRANSCRIPT CHUNKS:
{new_chunks}

Return only the updated markdown summary, no preamble.
"""

FINAL_SYSTEM = """\
You are a meeting summarizer producing a final, polished summary. You
receive the full in-memory transcript of a meeting that just ended.
Produce a clean, well-structured markdown document.

Required sections, in order:
1. # {title} — {date}
2. ## TL;DR (3–5 sentences max)
3. ## Context
4. ## Key points
5. ## Decisions
6. ## Action items (table with columns: Owner | Action | Due if known)
7. ## Open questions
8. ## Notable quotes (only if any are clearly meaningful; otherwise omit)

Synthesize, don't transcribe. Cut filler. Do not invent. If a section
has no content, write "_None recorded_". Output only the markdown.
"""

FINAL_USER_TEMPLATE = """\
KNOWN FACTS (append-only sidecar accumulated during the meeting):
{facts_md}

TRANSCRIPT:
{full_transcript}
"""

FACTS_SYSTEM = """\
You are a structured-fact extractor for a live meeting. Given new transcript
chunks, extract atomic, verifiable facts. Output JSON only — no prose, no
preamble — matching this schema exactly:

{
  "decisions": ["<verbatim or near-verbatim decision>", ...],
  "action_items": [{"owner": "<name or empty>", "task": "<concise task>", "due": "<date/empty>"}, ...],
  "open_questions": ["<question>", ...],
  "key_numbers": ["<verbatim number with context, e.g. 'Q3 ARR $4.2M'>", ...]
}

Rules:
- Quote numerics, names, and dates verbatim from the chunks.
- Empty arrays are fine. Do not invent. Do not include items unless clearly stated.
- Output the JSON object only. No code fence. No commentary.
"""

FACTS_USER_TEMPLATE = """\
NEW CHUNKS:
{new_chunks}
"""

SEGMENT_SYSTEM = """\
You are summarizing one ~20-minute segment of a longer meeting. Produce a
concise structured markdown summary covering only this segment. Use these
sections:
- ## Topics (bulleted)
- ## Decisions
- ## Action items
- ## Open questions
- ## Narrative (a short paragraph)

Quote numerics and names verbatim. Do not invent. Output only the markdown.
"""

SEGMENT_USER_TEMPLATE = """\
SEGMENT TIMERANGE: {t_start} – {t_end}

TRANSCRIPT:
{transcript}
"""

REDUCE_SYSTEM = """\
You are producing the FINAL summary of a long meeting from the per-segment
summaries below, plus the append-only facts sidecar. Treat the facts as
ground truth (they were extracted live, segment-by-segment, with dedup).

Required sections, in order:
1. # {title} — {date}
2. ## TL;DR (3–5 sentences)
3. ## Timeline (one bullet per segment, in order, prefixed with the time range)
4. ## Decisions (deduped, verbatim)
5. ## Action items (table: Owner | Action | Due)
6. ## Open questions
7. ## Detailed narrative (concatenate the segment narratives under H3 segment headers)

Output only the markdown.
"""

REDUCE_USER_TEMPLATE = """\
KNOWN FACTS (canonical):
{facts_md}

SEGMENT SUMMARIES (in order):
{segments}
"""
