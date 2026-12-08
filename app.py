"""
    Streamlit app: Sentence-Level Topic Classification in Transcripts Using Embeddings and Logistic Regression.
    Upload one transcript; the pipeline classifies each sentence by topic,
    then the app shows per-topic coverage, supporting passages, and a highlighted transcript.
    Run with: streamlit run app.py
"""
from pathlib import Path
import html

import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

import pipeline as pl
import os

from summarize import summarize_topics

MIN_WORDS_WARNING = 150   # transcripts shorter than this get a reliability warning

# Streamlit color name for each coverage status (used in :color[text] markdown)
STATUS_COLOR = {"Covered": "green", "Partially covered": "orange", "Uncertain": "violet", "Not detected": "gray"}
# Display text overrides; statuses not listed here are shown as-is
STATUS_LABEL = {"Uncertain": "Uncertain, needs review"}

st.set_page_config(page_title="Sentence-level topic classification", layout="wide")

# Load config (thresholds, paths, model names) and topic definitions from the config folder
settings = pl.load_settings()
topic_defs = pl.load_topics()
TOPICS = list(topic_defs)
rules = settings["expert_system"]   # rule thresholds that map strong-sentence counts to statuses
classifier_path = Path(settings["paths"]["model_dir"]) / "classifier.joblib"

# About text shown on the Overview tab
ABOUT = """
### What this app does

Upload a transcript and the app tells you **which topics it talks about and how well each one is covered**. It reads every sentence, decides which topic (if any) the sentence is about, and then adds up the evidence for each topic across the whole transcript. You get a status for each topic, the passages that support it, and a color-highlighted copy of the transcript so you can check the result yourself.

### How it works

1. **Split into sentences.** The transcript is cut into sentences, and each sentence keeps its position in the original text so it can be highlighted later. Bracketed markers such as `[noise]` are removed before analysis.
2. **Turn each sentence into numbers.** A pretrained language model (`all-MiniLM-L6-v2`) converts each sentence into a list of 384 numbers called an embedding. Sentences with similar meaning get similar numbers, even if they use different words. The model is used as is and is not retrained.
3. **Classify each sentence.** A logistic regression, trained on 446 hand-labeled sentences, scores every sentence against every topic. A positive score means the sentence belongs to that topic, and a higher score means more confidence. A sentence with no positive score is labeled `other`.
4. **Gather evidence per topic.** Predicted sentences with a score of at least 1.3 count as **strong**, and the rest count as **weak**. In validation, strong sentences were about 92% correct and weak ones about 55%. Neighboring predicted sentences are grouped into **passages**.
5. **Apply expert rules.** A short set of fixed rules turns the counts into a status:
   - **Covered:** 3 or more strong sentences
   - **Partially covered:** 1 or 2 strong sentences
   - **Uncertain, needs review:** only weak sentences
   - **Not detected:** no sentence predicted for the topic

### Why this design

Classifying single sentences keeps each label tied to one piece of text, which makes the result easy to inspect. The rules at the end are written by hand and not learned, so you can read exactly why a topic got its status. The optional AI summary only rewrites the sentences already assigned to a topic. It does not change any status.

### Analysis Results

The classifier was trained and checked on 16 synthetic interview transcripts, with a macro F1 of 0.84 under leave-one-transcript-out cross-validation. Results on real transcripts may differ, and the topics are set in `config/topics.json`.
"""

def esc(s):
    """Escape dollar signs so Streamlit's markdown doesn't render them as LaTeX math."""
    return s.replace("$", "\\$")

def get_api_key():
    """Return the Gemini API key from Streamlit secrets or the environment, else None."""
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.environ.get("GEMINI_API_KEY")


def key_excerpts(res, t, n=2):
    """Return the n highest-scoring sentences for topic t, in transcript order.
    Used as a fallback when no AI summary is available."""
    sents = res["sentences"]
    ids = res["topics"][t]["sentence_ids"]
    top = sents.loc[ids, f"{t}_score"].nlargest(n).index
    return [sents.loc[i, "text"] for i in sorted(top, key=list(sents.index).index)]

# One highlight color per topic, cycled if there are more topics than colors
PALETTE = ["#a5d8ff", "#d0bfff", "#ffd8a8", "#b2f2bb", "#ffc9c9"]
TOPIC_COLOR = {t: PALETTE[i % len(PALETTE)] for i, t in enumerate(TOPICS)}


def safe(s):
    """Make text safe to embed in HTML: escape tags, neutralize "$", and keep line breaks."""
    return html.escape(s).replace("$", "&#36;").replace("\n", "<br>")


def highlight_html(text, sents, shown, strong_only):
    """Rebuild the transcript from character offsets, wrapping each sentence in a span."""
    parts, pos, n_marked = [], 0, 0
    for _, s in sents.sort_values("start").iterrows():
        start, end = int(s["start"]), int(s["end"])
        parts.append(safe(text[pos:start]))   # text between sentences (spacing, speaker labels)

        # "predicted" = all topics the classifier assigned; "strong" = the high-confidence subset
        predicted = [t for t in s["topics"].split(";") if t in TOPICS]
        strong = [t for t in s["strong_topics"].split(";") if t in TOPICS]
        # Which topics to actually color: respects the topic filter and the strong-only toggle
        marked = [t for t in (strong if strong_only else predicted) if t in shown]

        # Hover tooltip listing the sentence's score for every topic
        scores = " | ".join(f"{topic_defs[t]['name']} {s[f'{t}_score']:.2f}" for t in TOPICS)
        tip = html.escape(scores, quote=True)
        body = safe(text[start:end])

        if marked:
            n_marked += 1
            n = len(marked)
            if n == 1:
                bg = TOPIC_COLOR[marked[0]]
            else:
                # Multi-topic sentence: split the background into equal side-by-side color bands
                stops = ", ".join(f"{TOPIC_COLOR[t]} {i * 100 // n}% {(i + 1) * 100 // n}%" for i, t in enumerate(marked))
                bg = f"linear-gradient(90deg, {stops})"
            weak = not any(t in strong for t in marked)   # dotted underline if no marked topic is strong
            border = "border-bottom:2px dotted #555;" if weak else ""
            style = f"background:{bg};color:#1a1a1a;padding:1px 2px;border-radius:3px;{border}"
            parts.append(f'<span title="{tip}" style="{style}">{body}</span>')
        else:
            parts.append(f'<span title="{tip}">{body}</span>')   # unhighlighted, but keep the hover scores
        pos = end

    parts.append(safe(text[pos:]))   # any trailing text after the last sentence
    return '<div style="line-height:2;font-size:1.02rem">' + "".join(parts) + "</div>", n_marked

# Stop early with a helpful message if the trained model hasn't been saved yet
if not classifier_path.exists():
    st.error(f"Classifier not found at {classifier_path}. Run the fit and save cell in step 8 of the notebook first.")
    st.stop()


# Cached so the embedding model and classifier load once per server session, not on every rerun
@st.cache_resource(show_spinner="Loading the embedding model and classifier...")
def load_models(model_name, path, topics):
    encoder = SentenceTransformer(model_name)
    classifier = pl.load_classifier(path, model_name, list(topics))
    return encoder, classifier


encoder, models = load_models(settings["embeddings"]["model"], str(classifier_path), tuple(TOPICS))

# Sidebar: file upload, Analyze button, and a read-only view of the active settings, also added a manual text input option
st.sidebar.title("Sentence-level topic classification")

mode = st.sidebar.radio("Input", ["Upload file", "Paste text"], horizontal=True)
uploaded, pasted = None, ""
if mode == "Upload file":
    uploaded = st.sidebar.file_uploader("Upload one transcript (.txt)", type=["txt"])
else:
    pasted = st.sidebar.text_area("Paste transcript text", height=250,
                                  placeholder="Paste a transcript here, then press Analyze.")

has_input = uploaded is not None or bool(pasted.strip())
analyze = st.sidebar.button("Analyze", type="primary", disabled=not has_input)

with st.sidebar.expander("Model settings (read only)"):
    st.write(f"Embedding model: `{settings['embeddings']['model']}`")
    st.write(f"Classifier: logistic regression, C = {settings['classifier']['final_c']}")
    st.write(f"Strong sentence: score of at least {settings['aggregation']['t_strong']}")
    st.write(f"Covered: at least {rules['covered_min_strong']} strong sentences")

# Run the analysis when the button is pressed; results are kept in session_state so they
# survive Streamlit reruns (e.g., switching tabs or toggling widgets)
if analyze:
    if mode == "Upload file":
        try:
            text = uploaded.getvalue().decode("utf-8-sig")   # utf-8-sig also strips a BOM if present
        except UnicodeDecodeError:
            st.error("The file is not UTF-8 text.")
            st.stop()
        name = Path(uploaded.name).stem
    else:
        text = pasted
        name = "Pasted text"
    if not text.strip():
        st.error("The text is empty.")
        st.stop()
    try:
        with st.spinner("Analyzing..."):
            st.session_state["result"] = pl.analyze_transcript(
                text, encoder, models, TOPICS, settings, name=name)
        st.session_state["text"] = text
        st.session_state["summaries"] = {}
        st.session_state["summary_error"] = None
    except ValueError as e:
        st.error(str(e))
        st.stop()

# Main area: show instructions until a transcript has been analyzed
st.title("Sentence-Level Topic Classification in Transcripts")
st.caption("Using embeddings and logistic regression")

if "result" not in st.session_state:
    st.write(
        "Upload one transcript in the sidebar and press Analyze. "
        "Each sentence is classified by topic, and the tool reports which of the configured topics appear in the "
        "transcript and how well each is covered. The topics are set in config/topics.json "
        "(this demo uses five student-concern topics)."
    )
    st.stop()

res = st.session_state["result"]
text = st.session_state["text"]
n_words = len(text.split())
st.caption(f"{res['name']} | {len(res['sentences'])} sentences | {n_words} words")
if n_words < MIN_WORDS_WARNING:
    st.warning("This transcript is short, so the coverage statuses will be unreliable.")

# Five views of the same result
tab_overview, tab_summary, tab_detail, tab_transcript = st.tabs(
    ["Overview", "Readable summary", "Topic detail", "Transcript"])

with tab_overview:
    st.markdown(ABOUT)
    # One card per topic: status, evidence level, and strong/weak sentence counts
    cols = st.columns(len(TOPICS))
    for col, t in zip(cols, TOPICS):
        r = res["topics"][t]
        with col, st.container(border=True):
            st.markdown(f"**{topic_defs[t]['name']}**")
            st.markdown(f":{STATUS_COLOR[r['status']]}[**{STATUS_LABEL.get(r['status'], r['status'])}**]")
            st.caption(f"Evidence: {r['strength']}")
            st.write(f"{r['n_strong']} strong, {r['n_weak']} weak")

    # Bar chart of strong vs. weak sentence counts for each topic
    st.subheader("Predicted sentences per topic")
    counts = pd.DataFrame(
        {"Strong": [res["topics"][t]["n_strong"] for t in TOPICS],
         "Weak": [res["topics"][t]["n_weak"] for t in TOPICS]},
        index=[topic_defs[t]["name"] for t in TOPICS],
    )
    st.bar_chart(counts)

    # Pipeline summary table with column names made user-friendly
    st.subheader("Summary")
    table = res["summary"].copy()
    table["topic"] = table["topic"].map(lambda t: topic_defs[t]["name"])
    table["status"] = table["status"].map(lambda s: STATUS_LABEL.get(s, s))
    table.columns = ["Topic", "Status", "Evidence", "Strong", "Weak", "Passages", "Best score", "Explanation"]
    st.dataframe(table, hide_index=True)

    with st.expander("How the statuses are decided"):
        st.markdown(
            f"- **Covered:** at least {rules['covered_min_strong']} strong sentences.\n"
            f"- **Partially covered:** {rules['partial_min_strong']} to {rules['covered_min_strong'] - 1} strong sentences.\n"
            "- **Uncertain, needs review:** no strong sentence, but at least one weak sentence.\n"
            "- **Not detected:** no sentence predicted for the topic.\n\n"
            f"A sentence is strong when its classifier score is at least {settings['aggregation']['t_strong']}. "
            f"Evidence is High with {rules['high_min_strong']} or more strong sentences, "
            f"Moderate with {rules['covered_min_strong']} or more, and Low with fewer."
        )

with tab_summary:
    api_key = get_api_key()
    cfg = settings.get("summary", {})   # optional model name and temperature for the Gemini call
    st.write("Summaries are written by an AI model from all the sentences the system assigned to each topic. They do not affect the statuses.")
    if api_key is None:
        st.info("No Gemini API key found, so key excerpts are shown. Set GEMINI_API_KEY as a Streamlit secret or an environment variable.")
    st.caption("Note: These generated summaries are not part of the methodology pipeline and were done through API calls to Gemini.")

    # Summaries are generated only on demand, in one API call for all detected topics
    if st.button("Generate readable summary", disabled=api_key is None):
        items = {}
        for t in TOPICS:
            r = res["topics"][t]
            if r["n_sentences"] > 0:   # nothing to summarize for undetected topics
                items[topic_defs[t]["name"]] = (r["status"], res["sentences"].loc[r["sentence_ids"], "text"].tolist())
        with st.spinner("Writing summaries..."):
            by_name, error = summarize_topics(items, api_key, cfg.get("model", ""))
        # Store by topic key so the display loop below can look them up
        st.session_state["summaries"] = {t: by_name[topic_defs[t]["name"]] for t in TOPICS
                                         if by_name and topic_defs[t]["name"] in by_name}
        st.session_state["summary_error"] = error

    # Show each topic's summary if generated; otherwise (or on error) fall back to key excerpts
    summaries = st.session_state.get("summaries", {})
    error = st.session_state.get("summary_error")
    if error:
        st.warning(f"Summary unavailable ({error}). Showing key excerpts.")
    for t in TOPICS:
        r = res["topics"][t]
        with st.container(border=True):
            st.markdown(f"**{topic_defs[t]['name']}**  :{STATUS_COLOR[r['status']]}[{STATUS_LABEL.get(r['status'], r['status'])}]")
            if r["n_sentences"] == 0:
                st.write("No summary. No sentence was predicted for this topic.")
                continue
            summary = summaries.get(t)
            if summary:
                st.write(esc(summary))
            else:
                if not error:
                    st.caption("Key excerpts. Generate a summary to replace them.")
                for line in key_excerpts(res, t):
                    st.markdown(f"> {esc(line)}")

with tab_detail:
    # Breakdown for one topic: metrics, supporting passages, and key excerpts
    choice = st.radio("Topic", TOPICS, format_func=lambda t: topic_defs[t]["name"], horizontal=True)
    r = res["topics"][choice]
    sents = res["sentences"]
    score_col = f"{choice}_score"
    t_strong = settings["aggregation"]["t_strong"]

    st.subheader(topic_defs[choice]["name"])
    st.markdown(f":{STATUS_COLOR[r['status']]}[**{STATUS_LABEL.get(r['status'], r['status'])}**] | Evidence: {r['strength']}")
    st.write(r["why"])

    # Shared = sentences that also belong to another topic; Passages = groups of nearby sentences
    m = st.columns(5)
    m[0].metric("Strong", r["n_strong"])
    m[1].metric("Weak", r["n_weak"])
    m[2].metric("Shared", r["n_shared"])
    m[3].metric("Passages", r["n_passages"])
    m[4].metric("Best score", f"{r['best_score']:.2f}")

    # Supporting passages: consecutive predicted sentences grouped by the pipeline
    if r["n_sentences"] == 0:
        st.info("No sentence was predicted for this topic.")
        closest = sents.loc[r["best_sentence_id"]]   # highest-scoring sentence, even though it fell short
        st.caption(f"Closest sentence (score {closest[score_col]:.2f}, below the decision boundary of 0):")
        st.markdown(f"> {esc(closest['text'])}")
    else:
        if r["status"] == "Uncertain":
            st.warning("Only weak evidence was found. These sentences need review.")
        st.markdown(f"#### Supporting passages ({r['n_passages']})")
        for k, p in enumerate(r["passages"], 1):
            # All sentences whose character span falls inside this passage
            inside = sents[(sents["start"] >= p["start"]) & (sents["end"] <= p["end"])]
            with st.container(border=True):
                st.caption(f"Passage {k} | {len(inside)} sentence(s)")
                for sid, s in inside.iterrows():
                    tag = ":green[strong]" if s[score_col] >= t_strong else ":orange[weak]"
                    # Flag sentences that also belong to other topics
                    others = [topic_defs[o]["name"] for o in s["topics"].split(";") if o in topic_defs and o != choice]
                    extra = f" | also: {', '.join(others)}" if others else ""
                    st.markdown(f"{tag} `{s[score_col]:.2f}`{extra}")
                    st.markdown(f"> {esc(s['text'])}")

        # Key excerpts, shown until generated summaries are added
        st.markdown("#### Key excerpts")
        st.caption("The two highest-scoring sentences for this topic, in transcript order.")
        top = sents.loc[r["sentence_ids"], score_col].nlargest(2).index
        for sid in sorted(top, key=list(sents.index).index):
            st.markdown(f"> {esc(sents.loc[sid, 'text'])}")

with tab_transcript:
    # Controls for the highlighted transcript view
    left, right = st.columns([3, 2])
    shown = left.multiselect("Topics to highlight", TOPICS, default=TOPICS,
                             format_func=lambda t: topic_defs[t]["name"])
    strong_only = right.toggle("Strong sentences only", value=False)

    # Color legend showing only the currently selected topics
    legend = " ".join(
        f'<span style="background:{TOPIC_COLOR[t]};color:#1a1a1a;padding:2px 10px;'
        f'border-radius:10px;margin-right:6px">{html.escape(topic_defs[t]["name"])}</span>'
        for t in TOPICS if t in shown
    )
    st.markdown(legend, unsafe_allow_html=True)
    st.caption(
        "Colored sentences are predicted for the topic. A sentence with two topics shows two colors side by side. "
        "A dotted underline marks a weak sentence. Plain text has no predicted topic. "
        "Hover over any sentence to see its score for every topic."
    )

    # unsafe_allow_html is needed for the colored spans; all transcript text is escaped in safe()
    body, n_marked = highlight_html(text, res["sentences"], set(shown), strong_only)
    st.markdown(body, unsafe_allow_html=True)
    st.caption(f"{n_marked} of {len(res['sentences'])} sentences highlighted")