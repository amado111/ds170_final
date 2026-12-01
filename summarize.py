"""Topic summaries from the Gemini API. Kept separate so it can be removed without touching the rest of the app.
"""
PROMPT = """You are summarizing what one student said about one topic in an interview.

Topic: {topic}
Coverage status: {status}

The sentences below are the only text you may use, in the order they were said.

{sentences}

Write 2 to 3 sentences describing what the student said about this topic.
Rules:
- Use only information in the sentences. Do not add details, causes, or opinions.
- Write in the third person (for example, "The student says ...").
- If the status is Partially covered or Uncertain, say that the evidence is limited.
- Do not mention other topics."""


def summarize_topic(topic, status, sentences, api_key, model, temperature=0):
    """Return (summary, error). One of the two is None."""
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        prompt = PROMPT.format(topic=topic, status=status,
                               sentences="\n".join(f"- {s}" for s in sentences))
        response = client.models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        text = (response.text or "").strip()
        return (text, None) if text else (None, "The model returned no text.")
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"