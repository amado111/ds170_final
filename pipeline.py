import json
import re
from pathlib import Path

import pandas as pd
import spacy

_nlp = None

def load_settings(path="config/settings.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_topics(path="config/topics.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_transcripts(folder):
    paths = sorted(Path(folder).glob("*.txt"))
    return {p.stem: p.read_text(encoding="utf-8") for p in paths}


def get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.blank("en")
        _nlp.add_pipe("sentencizer")
    return _nlp


def mask_markers(text, marker_pattern):
    # Same length as the original, so offsets stay valid
    return re.sub(marker_pattern, lambda m: " " * len(m.group()), text)


def clean_text(text, marker_pattern):
    text = re.sub(marker_pattern, " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([.,!?;:])", r"\1", text)


def split_sentences(text, marker_pattern):
    sentences = []
    for sent in get_nlp()(mask_markers(text, marker_pattern)).sents:
        raw = sent.text
        if not raw.strip():
            continue
        start = sent.start_char + len(raw) - len(raw.lstrip())
        end = sent.start_char + len(raw.rstrip())
        original = text[start:end]
        cleaned = clean_text(original, marker_pattern)
        if not re.search(r"\w", cleaned):
            continue
        sentences.append({"start": start, "end": end, "text": original, "clean": cleaned})
    return sentences


def build_sentence_table(transcripts, marker_pattern):
    rows = []
    for tid, text in transcripts.items():
        for i, s in enumerate(split_sentences(text, marker_pattern)):
            rows.append({"sentence_id": f"{tid}_{i}", "transcript": tid,
                         "sentence_index": i, **s})
    return pd.DataFrame(rows)


def check_offsets(transcripts, table, marker_pattern):
    problems = []
    for tid, text in transcripts.items():
        position, gaps = 0, []
        for r in table[table["transcript"] == tid].itertuples():
            if text[r.start:r.end] != r.text:
                problems.append(f"{r.sentence_id}: offset mismatch")
            if r.start < position:
                problems.append(f"{r.sentence_id}: overlap")
            if re.search(marker_pattern, r.clean):
                problems.append(f"{r.sentence_id}: marker left in clean text")
            gaps.append(text[position:r.start])
            position = r.end
        gaps.append(text[position:])
        if re.search(r"\w", re.sub(marker_pattern, "", "".join(gaps))):
            problems.append(f"{tid}: spoken text lost between sentences")
    return problems