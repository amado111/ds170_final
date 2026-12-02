"""Sentence labeler.

Run from the project root with:
    streamlit run labeler.py

Input:
    labels/sentences_train.csv  one row per sentence (sentence_id, transcript,
                                sentence_index, text)
    config/topics.json          topic names and descriptions

Output:
    labels/labels_<name>.csv    one row per labeled sentence, saved after every sentence
        sentence_id  matches the sentence file
        labels       topics separated by ";", or "other" when no topic is checked
        unsure       "1" if the labeler was not confident, otherwise "0"

Labeling resumes at the first unlabeled sentence when the same name is entered again.
"""
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

# Settings
SENTENCE_FILE = Path("labels/sentences_train.csv")
TOPICS_FILE = Path("config/topics.json")
LABEL_DIR = Path("labels")

RULES = """
1. Label the sentence on its own. Check a topic if the sentence says something about the student's own experience with it, whether positive, negative, or neutral. "The wifi is fine" counts.
2. Label by meaning, not by keywords.
3. A sentence that only names a topic has no experience in it, such as "As for the internet" or "Internet, there are two sides." Check no topic.
4. If the sentence only makes sense with its neighbors, check no topic and check Unsure. Use "Show context" only to check a decision.
5. Check more than one topic only when the sentence says something about each.
6. Check Unsure whenever you are not confident.
7. No topic checked is saved as other.
"""


# Helpers

def esc(text):
    """Escape dollar signs, which Streamlit would otherwise treat as math formatting."""
    return text.replace("$", "\\$")


def clean_name(raw):
    """Reduce a name to lowercase letters and digits, so it is safe in a file name."""
    return re.sub(r"[^a-z0-9]", "", raw.lower())


def read_labels(label_file):
    """Read saved labels. Returns {sentence_id: (labels, unsure)}, empty if there is no file."""
    if not label_file.exists():
        return {}
    df = pd.read_csv(label_file, dtype=str, keep_default_na=False)
    return {r.sentence_id: (r.labels, r.unsure) for r in df.itertuples()}


def write_labels(label_file, saved):
    """Write all labels to the file. Called after every sentence, so nothing is lost
    if the app is closed."""
    rows = [{"sentence_id": k, "labels": v[0], "unsure": v[1]} for k, v in saved.items()]
    pd.DataFrame(rows).to_csv(label_file, index=False)


# Page and data
st.set_page_config(page_title="Sentence labeler", layout="centered")

topics = json.loads(TOPICS_FILE.read_text(encoding="utf-8"))
sentences = pd.read_csv(SENTENCE_FILE)

# Sidebar: name, transcript selection, rules
st.sidebar.header("Labeler")
name = clean_name(st.sidebar.text_input("Your name"))
all_ids = sentences["transcript"].unique().tolist()
chosen = st.sidebar.multiselect("Transcripts to label", all_ids, default=all_ids)
with st.sidebar.expander("Labeling rules"):
    st.markdown(RULES)

if not name:
    st.info("Enter your name in the sidebar to start.")
    st.stop()

LABEL_DIR.mkdir(exist_ok=True)
label_file = LABEL_DIR / f"labels_{name}.csv"

# Queue of sentences to label, in file order
queue = sentences[sentences["transcript"].isin(chosen)].reset_index(drop=True)
if queue.empty:
    st.warning("Select at least one transcript.")
    st.stop()

# Session state. It is reset when the name or the transcript selection changes, and
# starts at the first sentence that has no label yet.
signature = (name, tuple(chosen))
if st.session_state.get("signature") != signature:
    st.session_state.signature = signature
    st.session_state.saved = read_labels(label_file)
    st.session_state.pos = next(
        (i for i, sid in enumerate(queue["sentence_id"]) if sid not in st.session_state.saved),
        len(queue),
    )
saved = st.session_state.saved   # {sentence_id: (labels, unsure)}
pos = st.session_state.pos       # position in the queue

if label_file.exists():
    st.sidebar.download_button("Download my labels", label_file.read_bytes(), file_name=label_file.name)

# Progress
done = sum(sid in saved for sid in queue["sentence_id"])
st.progress(done / len(queue), text=f"{done} of {len(queue)} labeled")

# End of the queue
if pos >= len(queue):
    st.success(f"All selected transcripts are labeled. Commit and push {label_file}.")
    if st.button("Back"):
        st.session_state.pos = len(queue) - 1
        st.rerun()
    st.stop()

# Current sentence
row = queue.iloc[pos]
sid = row["sentence_id"]
st.caption(f"{row['transcript']} | sentence {row['sentence_index'] + 1}")
st.markdown(f"#### {esc(row['text'])}")

# Neighboring sentences, for checking a decision only
with st.expander("Show context"):
    same = sentences[sentences["transcript"] == row["transcript"]].set_index("sentence_index")["text"]
    i = row["sentence_index"]
    st.markdown("**Before:** " + esc(same.get(i - 1, "(start of transcript)")))
    st.markdown("**After:** " + esc(same.get(i + 1, "(end of transcript)")))

# Label inputs. Saved labels are shown again when the labeler goes back.
prior_labels, prior_unsure = saved.get(sid, ("", "0"))
prior = prior_labels.split(";")
picked = {
    t: st.checkbox(d["name"], value=t in prior, key=f"{sid}_{t}", help=d["description"])
    for t, d in topics.items()
}
unsure = st.checkbox("Unsure", value=prior_unsure == "1", key=f"{sid}_unsure")
st.caption("No topic checked is saved as other.")

# Buttons
left, right = st.columns(2)
if left.button("Back", disabled=pos == 0):
    st.session_state.pos = pos - 1
    st.rerun()
if right.button("Save and next", type="primary"):
    picked_topics = [t for t, v in picked.items() if v]
    saved[sid] = (";".join(picked_topics) or "other", "1" if unsure else "0")
    write_labels(label_file, saved)
    st.session_state.pos = pos + 1
    st.rerun()