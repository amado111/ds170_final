"""Topic summaries from the Gemini API. Kept separate so it can be removed without touching the rest of the app."""
import json
import time

PROMPT = """You are summarizing a transcript. For each topic below, write a detailed summary of what the speaker said about it.

Rules:
- Write 4 to 6 sentences per topic, in the third person (for example, "The speaker says ...").
- Cover every distinct point in that topic's sentences: specific details, examples, numbers, times, places, and any contrast or exception the speaker mentions.
- Keep the order in which the points were made.
- Use only the sentences given for that topic. Do not add details, causes, or opinions, and do not judge or praise.
- Skip details that are not about the topic.
- If the status is Partially covered or Uncertain, say that the evidence is limited.
- Do not mention other topics.

Return only JSON: {{"<topic>": "<summary>", ...}}

{blocks}"""

RETRY_CODES = ("429", "500", "502", "503", "504", "UNAVAILABLE", "DEADLINE")


def summarize_topics(items, api_key, model, timeout_s=45, max_sentences=15):
    """items: {topic: (status, [sentences])}. Return (summaries, error). One is None."""
    try:
        from google import genai
        from google.genai import types

        blocks = "\n\n".join(
            f"Topic: {t}\nStatus: {status}\n" + "\n".join(f"- {s}" for s in sents[:max_sentences])
            for t, (status, sents) in items.items() if sents
        )
        if not blocks:
            return {}, None

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_s * 1000))
        config = types.GenerateContentConfig(
            temperature=0,
            max_output_tokens=2000,
            response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )
        prompt = PROMPT.format(blocks=blocks)

        for attempt in range(2):
            try:
                response = client.models.generate_content(model=model, contents=prompt, config=config)
                break
            except Exception as e:
                if attempt == 1 or not any(c in str(e) for c in RETRY_CODES):
                    raise
                time.sleep(2)

        data = json.loads(response.text or "{}")
        return {t: str(data[t]).strip() for t in items if t in data}, None
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:300]}"