"""
    Streamlit app: whole-transcript topic analysis.
"""
from pathlib import Path
import html

import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

import pipeline as pl
import os

from summarize import summarize_topic

MIN_WORDS_WARNING = 150   # shorter transcripts get a warning

STATUS_COLOR = {"Covered": "green", "Partially covered": "orange", "Uncertain": "violet", "Not detected": "gray"}
STATUS_LABEL = {"Uncertain": "Uncertain, needs review"}

st.set_page_config(page_title="Interview topic analysis", layout="wide")

# Settings and topics
settings = pl.load_settings()
topic_defs = pl.load_topics()
TOPICS = list(topic_defs)
rules = settings["expert_system"]
classifier_path = Path(settings["paths"]["model_dir"]) / "classifier.joblib"

def esc(s):
    return s.replace("$", "\\$")   # a dollar sign would start math formatting in Streamlit

def get_api_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.environ.get("GEMINI_API_KEY")


def key_excerpts(res, t, n=2):
    sents = res["sentences"]
    ids = res["topics"][t]["sentence_ids"]
    top = sents.loc[ids, f"{t}_score"].nlargest(n).index
    return [sents.loc[i, "text"] for i in sorted(top, key=list(sents.index).index)]

PALETTE = ["#a5d8ff", "#d0bfff", "#ffd8a8", "#b2f2bb", "#ffc9c9"]
TOPIC_COLOR = {t: PALETTE[i % len(PALETTE)] for i, t in enumerate(TOPICS)}


def safe(s):
    # Escape HTML, and keep dollar signs from starting math formatting
    return html.escape(s).replace("$", "&#36;").replace("\n", "<br>")


def highlight_html(text, sents, shown, strong_only):
    """Rebuild the transcript from character offsets, wrapping each sentence in a span."""
    parts, pos, n_marked = [], 0, 0
    for _, s in sents.sort_values("start").iterrows():
        start, end = int(s["start"]), int(s["end"])
        parts.append(safe(text[pos:start]))

        predicted = [t for t in s["topics"].split(";") if t in TOPICS]
        strong = [t for t in s["strong_topics"].split(";") if t in TOPICS]
        marked = [t for t in (strong if strong_only else predicted) if t in shown]

        scores = " | ".join(f"{topic_defs[t]['name']} {s[f'{t}_score']:.2f}" for t in TOPICS)
        tip = html.escape(scores, quote=True)
        body = safe(text[start:end])

        if marked:
            n_marked += 1
            n = len(marked)
            if n == 1:
                bg = TOPIC_COLOR[marked[0]]
            else:
                stops = ", ".join(f"{TOPIC_COLOR[t]} {i * 100 // n}% {(i + 1) * 100 // n}%" for i, t in enumerate(marked))
                bg = f"linear-gradient(90deg, {stops})"
            weak = not any(t in strong for t in marked)
            border = "border-bottom:2px dotted #555;" if weak else ""
            style = f"background:{bg};color:#1a1a1a;padding:1px 2px;border-radius:3px;{border}"
            parts.append(f'<span title="{tip}" style="{style}">{body}</span>')
        else:
            parts.append(f'<span title="{tip}">{body}</span>')
        pos = end

    parts.append(safe(text[pos:]))
    return '<div style="line-height:2;font-size:1.02rem">' + "".join(parts) + "</div>", n_marked

if not classifier_path.exists():
    st.error(f"Classifier not found at {classifier_path}. Run the fit and save cell in step 9 of the notebook first.")
    st.stop()


@st.cache_resource(show_spinner="Loading the embedding model and classifier...")
def load_models(model_name, path, topics):
    encoder = SentenceTransformer(model_name)
    classifier = pl.load_classifier(path, model_name, list(topics))
    return encoder, classifier


encoder, models = load_models(settings["embeddings"]["model"], str(classifier_path), tuple(TOPICS))

# Sidebar
st.sidebar.title("Interview topic analysis")
uploaded = st.sidebar.file_uploader("Upload one transcript (.txt)", type=["txt"])
analyze = st.sidebar.button("Analyze", type="primary", disabled=uploaded is None)

with st.sidebar.expander("Model settings (read only)"):
    st.write(f"Embedding model: `{settings['embeddings']['model']}`")
    st.write(f"Classifier: logistic regression, C = {settings['classifier']['final_c']}")
    st.write(f"Strong sentence: score of at least {settings['aggregation']['t_strong']}")
    st.write(f"Covered: at least {rules['covered_min_strong']} strong sentences")

# Run the analysis
if analyze:
    try:
        text = uploaded.getvalue().decode("utf-8-sig")
    except UnicodeDecodeError:
        st.error("The file is not UTF-8 text.")
        st.stop()
    if not text.strip():
        st.error("The file is empty.")
        st.stop()
    try:
        with st.spinner("Analyzing..."):
            st.session_state["result"] = pl.analyze_transcript(
                text, encoder, models, TOPICS, settings, name=Path(uploaded.name).stem)
        st.session_state["text"] = text
        st.session_state["summaries"] = {}
    except ValueError as e:
        st.error(str(e))
        st.stop()

# Main area
st.title("Whole-transcript topic analysis")

if "result" not in st.session_state:
    st.write(
        "Upload one respondent-only interview transcript in the sidebar and press Analyze. "
        "The tool reports which of five student-concern topics appear in the transcript and how well each is covered."
    )
    st.stop()

res = st.session_state["result"]
text = st.session_state["text"]
n_words = len(text.split())
st.caption(f"{res['name']} | {len(res['sentences'])} sentences | {n_words} words")
if n_words < MIN_WORDS_WARNING:
    st.warning("This transcript is short, so the coverage statuses will be unreliable.")

tab_overview, tab_summary, tab_detail, tab_transcript, tab_sentences = st.tabs(
    ["Overview", "Readable summary", "Topic detail", "Transcript", "Sentences"])

with tab_overview:
    # Topic cards
    cols = st.columns(len(TOPICS))
    for col, t in zip(cols, TOPICS):
        r = res["topics"][t]
        with col, st.container(border=True):
            st.markdown(f"**{topic_defs[t]['name']}**")
            st.markdown(f":{STATUS_COLOR[r['status']]}[**{STATUS_LABEL.get(r['status'], r['status'])}**]")
            st.caption(f"Evidence: {r['strength']}")
            st.write(f"{r['n_strong']} strong, {r['n_weak']} weak")

    # Sentences per topic
    st.subheader("Predicted sentences per topic")
    counts = pd.DataFrame(
        {"Strong": [res["topics"][t]["n_strong"] for t in TOPICS],
         "Weak": [res["topics"][t]["n_weak"] for t in TOPICS]},
        index=[topic_defs[t]["name"] for t in TOPICS],
    )
    st.bar_chart(counts)

    # Summary table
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

    st.caption(
        "Topic detection is an aid for reading interviews and not a judgment about a student. "
        "Thresholds were set on 16 synthetic transcripts, so scores on real transcripts may differ."
    )

with tab_summary:
    api_key = get_api_key()
    cfg = settings.get("summary", {})
    st.write("Summaries are written by an AI model from the sentences the system assigned to each topic. They do not affect the statuses.")
    if api_key is None:
        st.info("No Gemini API key found, so key excerpts are shown. Set GEMINI_API_KEY as a Streamlit secret or an environment variable.")
    st.caption("Pressing the button sends the predicted sentences of each detected topic to the Gemini API.")

    if st.button("Generate readable summary", disabled=api_key is None):
        summaries = {}
        with st.spinner("Writing summaries..."):
            for t in TOPICS:
                r = res["topics"][t]
                if r["n_sentences"] == 0:
                    continue
                texts_t = res["sentences"].loc[r["sentence_ids"], "text"].tolist()
                summaries[t] = summarize_topic(
                    topic_defs[t]["name"], r["status"], texts_t, api_key,
                    cfg.get("model", ""), cfg.get("temperature", 0))
        st.session_state["summaries"] = summaries

    summaries = st.session_state.get("summaries", {})
    for t in TOPICS:
        r = res["topics"][t]
        with st.container(border=True):
            st.markdown(f"**{topic_defs[t]['name']}**  :{STATUS_COLOR[r['status']]}[{STATUS_LABEL.get(r['status'], r['status'])}]")
            if r["n_sentences"] == 0:
                st.write("No summary. No sentence was predicted for this topic.")
                continue
            summary, error = summaries.get(t, (None, None))
            if summary:
                st.write(esc(summary))
            else:
                if error:
                    st.caption(f"Summary unavailable ({error}). Showing key excerpts.")
                else:
                    st.caption("Key excerpts. Generate a summary to replace them.")
                for line in key_excerpts(res, t):
                    st.markdown(f"> {esc(line)}")

with tab_detail:
    choice = st.radio("Topic", TOPICS, format_func=lambda t: topic_defs[t]["name"], horizontal=True)
    r = res["topics"][choice]
    sents = res["sentences"]
    score_col = f"{choice}_score"
    t_strong = settings["aggregation"]["t_strong"]

    st.subheader(topic_defs[choice]["name"])
    st.markdown(f":{STATUS_COLOR[r['status']]}[**{STATUS_LABEL.get(r['status'], r['status'])}**] | Evidence: {r['strength']}")
    st.write(r["why"])

    m = st.columns(5)
    m[0].metric("Strong", r["n_strong"])
    m[1].metric("Weak", r["n_weak"])
    m[2].metric("Shared", r["n_shared"])
    m[3].metric("Passages", r["n_passages"])
    m[4].metric("Best score", f"{r['best_score']:.2f}")

    # Supporting passages
    if r["n_sentences"] == 0:
        st.info("No sentence was predicted for this topic.")
        closest = sents.loc[r["best_sentence_id"]]
        st.caption(f"Closest sentence (score {closest[score_col]:.2f}, below the decision boundary of 0):")
        st.markdown(f"> {esc(closest['text'])}")
    else:
        if r["status"] == "Uncertain":
            st.warning("Only weak evidence was found. These sentences need review.")
        st.markdown(f"#### Supporting passages ({r['n_passages']})")
        for k, p in enumerate(r["passages"], 1):
            inside = sents[(sents["start"] >= p["start"]) & (sents["end"] <= p["end"])]
            with st.container(border=True):
                st.caption(f"Passage {k} | {len(inside)} sentence(s)")
                for sid, s in inside.iterrows():
                    tag = ":green[strong]" if s[score_col] >= t_strong else ":orange[weak]"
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
    left, right = st.columns([3, 2])
    shown = left.multiselect("Topics to highlight", TOPICS, default=TOPICS,
                             format_func=lambda t: topic_defs[t]["name"])
    strong_only = right.toggle("Strong sentences only", value=False)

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

    body, n_marked = highlight_html(text, res["sentences"], set(shown), strong_only)
    st.markdown(body, unsafe_allow_html=True)
    st.caption(f"{n_marked} of {len(res['sentences'])} sentences highlighted")

with tab_sentences:
    st.info("Coming in the next build.")