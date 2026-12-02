"""Pipeline functions for whole-transcript topic analysis.

Sections:
    1. Loading files
    2. Text processing
    3. Topic classifiers
    4. Evaluation
    5. Experiments (not used in the final pipeline)
    6. Evidence aggregation
    7. Expert system
    8. Final classifier
    9. End-to-end analysis

The Streamlit app uses sections 1, 2, 6, 7, 8, and 9.
"""
import copy
import gc
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import spacy
import torch
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import LeaveOneGroupOut


# 1. Loading files

def load_settings(path="config/settings.json"):
    """Read the settings file and return it as a dictionary."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_topics(path="config/topics.json"):
    """Read the topic definitions (name, description, keywords) as a dictionary."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_transcripts(folder):
    """Read every .txt file in a folder. Returns {file name without extension: text}."""
    paths = sorted(Path(folder).glob("*.txt"))
    return {p.stem: p.read_text(encoding="utf-8") for p in paths}


# 2. Text processing
# Each sentence keeps its character offsets in the original text, so results can be
# highlighted in the transcript exactly as uploaded.

_nlp = None


def get_nlp():
    """Return the sentence splitter. It is a blank English pipeline with a rule-based
    sentencizer and is created once."""
    global _nlp
    if _nlp is None:
        _nlp = spacy.blank("en")
        _nlp.add_pipe("sentencizer")
    return _nlp


def mask_markers(text, marker_pattern):
    """Replace each marker such as [noise] with spaces of the same length.
    The length does not change, so offsets stay valid."""
    return re.sub(marker_pattern, lambda m: " " * len(m.group()), text)


def clean_text(text, marker_pattern):
    """Return the text used for embedding: markers removed, whitespace collapsed,
    and no space left before punctuation. Words are not changed."""
    text = re.sub(marker_pattern, " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([.,!?;:])", r"\1", text)


def split_sentences(text, marker_pattern):
    """Split a transcript into sentences.

    Markers are masked before splitting so they cannot break a sentence. A sentence
    with no word characters after cleaning is dropped.

    Returns a list of dicts with the keys:
        start, end  character offsets in the original text
        text        original sentence, used for display
        clean       cleaned sentence, used for embedding
    """
    sentences = []
    for sent in get_nlp()(mask_markers(text, marker_pattern)).sents:
        raw = sent.text
        if not raw.strip():
            continue
        # Trim leading and trailing whitespace from the offsets
        start = sent.start_char + len(raw) - len(raw.lstrip())
        end = sent.start_char + len(raw.rstrip())
        original = text[start:end]
        cleaned = clean_text(original, marker_pattern)
        if not re.search(r"\w", cleaned):
            continue
        sentences.append({"start": start, "end": end, "text": original, "clean": cleaned})
    return sentences


def build_sentence_table(transcripts, marker_pattern):
    """Split every transcript and return one table with one row per sentence.

    Columns: sentence_id (for example P01_3), transcript, sentence_index, start, end,
    text, clean.
    """
    rows = []
    for tid, text in transcripts.items():
        for i, s in enumerate(split_sentences(text, marker_pattern)):
            rows.append({"sentence_id": f"{tid}_{i}", "transcript": tid,
                         "sentence_index": i, **s})
    return pd.DataFrame(rows)


def check_offsets(transcripts, table, marker_pattern):
    """Check a sentence table against its transcripts. Returns a list of problems,
    which is empty when everything is correct.

    Checks that each sentence matches the text at its offsets, that sentences do not
    overlap, that no marker is left in the cleaned text, and that no spoken text is
    lost between sentences.
    """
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


# 3. Topic classifiers
# Arrays used below:
#   X  sentence embeddings, shape (sentences, 384)
#   Y  labels, shape (sentences, topics), True or False
# Score functions return one score per sentence and topic. A score above 0 means the topic.

def keyword_predict(texts, topics, topic_defs):
    """Keyword baseline. A topic is predicted when any of its keywords appears as a
    whole word, ignoring case. The endings s, es, ed, and ing are allowed.
    The number of matches does not matter. A topic with no keywords is never predicted.

    Returns a True or False array of shape (sentences, topics).
    """
    out = np.zeros((len(texts), len(topics)), dtype=bool)
    for j, t in enumerate(topics):
        if not topic_defs[t]["keywords"]:
            continue
        words = "|".join(re.escape(k) for k in topic_defs[t]["keywords"])
        pattern = re.compile(rf"\b(?:{words})(?:s|es|ed|ing)?\b", re.IGNORECASE)
        out[:, j] = [bool(pattern.search(x)) for x in texts]
    return out


def centroid_scores(Xtr, Ytr, Xte):
    """Nearest centroid. For each topic, the score of a sentence is its cosine similarity
    to the mean embedding of the topic's sentences minus its cosine similarity to the
    mean embedding of all other sentences. Embeddings must be normalized."""
    out = np.zeros((len(Xte), Ytr.shape[1]))
    for j in range(Ytr.shape[1]):
        pos = Xtr[Ytr[:, j]].mean(axis=0)
        neg = Xtr[~Ytr[:, j]].mean(axis=0)
        out[:, j] = Xte @ (pos / np.linalg.norm(pos)) - Xte @ (neg / np.linalg.norm(neg))
    return out


def logreg_scores(Xtr, Ytr, Xte, C):
    """Logistic regression. One model per topic is fitted on (Xtr, Ytr) and scores Xte.
    Class weights are balanced. C sets how closely the model fits the training data.
    The score is the decision function, which is the distance from the boundary."""
    out = np.zeros((len(Xte), Ytr.shape[1]))
    for j in range(Ytr.shape[1]):
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
        out[:, j] = clf.fit(Xtr, Ytr[:, j]).decision_function(Xte)
    return out


def leave_one_transcript_out(score_fn, X, Y, groups):
    """Cross-validation by transcript. Each transcript is held out in turn, the model is
    fitted on the others, and the held-out sentences are scored. No transcript is in both
    the fitting and the scoring data.

    score_fn takes (Xtrain, Ytrain, Xtest) and returns scores.
    groups holds the transcript of each sentence.
    """
    out = np.zeros(Y.shape)
    for train, test in LeaveOneGroupOut().split(X, groups=groups):
        out[test] = score_fn(X[train], Y[train], X[test])
    return out


# 4. Evaluation

def evaluate(P, Y, topics):
    """Compare predicted topics P with labeled topics Y (True or False, sentences x topics).

    Returns two items:
        per_topic  precision, recall, F1, labeled count, and predicted count for each topic
        overall    micro F1, macro F1, F1 for other, and exact match

    Other means no topic. Exact match is the share of sentences where every topic
    decision is correct.
    """
    Y, P = Y.astype(int), P.astype(int)

    per_topic = pd.DataFrame(
        [precision_recall_fscore_support(Y[:, j], P[:, j], average="binary", zero_division=0)[:3]
         for j in range(len(topics))],
        index=topics, columns=["precision", "recall", "f1"],
    )
    per_topic["labeled"] = Y.sum(axis=0)
    per_topic["predicted"] = P.sum(axis=0)

    micro = precision_recall_fscore_support(Y.ravel(), P.ravel(), average="binary", zero_division=0)
    other = precision_recall_fscore_support(1 - Y.max(axis=1), 1 - P.max(axis=1), average="binary", zero_division=0)
    overall = {
        "micro_f1": micro[2],
        "macro_f1": per_topic["f1"].mean(),
        "other_f1": other[2],
        "exact_match": (P == Y).all(axis=1).mean(),
    }
    return per_topic, overall


# 5. Experiments
# These were tested in the notebook and did not beat their base methods.
# They are kept for reproducibility and are not used by the app.

def learn_keywords(texts, Y, groups, topics, top_k=15, min_df=3, min_transcripts=3):
    """Pick keywords for each topic from labeled sentences.

    A word is scored by its log-odds of appearing in sentences with the topic against
    sentences without it. A word must appear in at least min_df sentences and in at least
    min_transcripts transcripts, so words tied to one transcript are not kept.
    Only single words are used.

    Returns {topic: [keywords]}, with at most top_k words per topic.
    """
    groups = np.asarray(groups)
    vec = CountVectorizer(binary=True, stop_words="english", min_df=min_df)
    B = vec.fit_transform(np.asarray(texts, dtype=object)).tocsr()
    terms = vec.get_feature_names_out()

    keywords = {}
    for j, t in enumerate(topics):
        pos = Y[:, j].astype(bool)
        df_pos = np.asarray(B[pos].sum(axis=0)).ravel()
        df_neg = np.asarray(B[~pos].sum(axis=0)).ravel()
        p_pos = (df_pos + 1) / (pos.sum() + 2)
        p_neg = (df_neg + 1) / ((~pos).sum() + 2)
        log_odds = np.log(p_pos / (1 - p_pos)) - np.log(p_neg / (1 - p_neg))

        # Number of transcripts in which each word appears in a sentence with the topic
        n_transcripts = np.zeros(B.shape[1], dtype=int)
        for g in np.unique(groups[pos]):
            rows = pos & (groups == g)
            n_transcripts += np.asarray(B[rows].sum(axis=0)).ravel() > 0

        ok = (df_pos >= min_df) & (n_transcripts >= min_transcripts) & (log_odds > 0)
        order = np.argsort(-log_odds)
        keywords[t] = [terms[k] for k in order if ok[k]][:top_k]
    return keywords


def cross_validate_keywords(texts, Y, groups, topics, **params):
    """Learn keywords on the training transcripts of each fold and predict the held-out
    transcript. Returns a True or False array of shape (sentences, topics)."""
    texts = np.asarray(texts, dtype=object)
    groups = np.asarray(groups)
    out = np.zeros(Y.shape, dtype=bool)
    for train, test in LeaveOneGroupOut().split(texts, groups=groups):
        kws = learn_keywords(texts[train], Y[train], groups[train], topics, **params)
        out[test] = keyword_predict(texts[test], topics, {t: {"keywords": kws[t]} for t in topics})
    return out


def multicentroid_scores(Xtr, Ytr, Xte, k=3, k_neg=1, seed=42):
    """Nearest centroid with several centroids per side. The sentences of a topic are
    clustered into k groups, and all other sentences into k_neg groups. The score is the
    similarity to the closest topic centroid minus the similarity to the closest other
    centroid. With k and k_neg both set to 1 this equals centroid_scores."""
    def centers(A, n):
        km = KMeans(n_clusters=min(n, len(A)), n_init=10, random_state=seed).fit(A)
        return km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)

    out = np.zeros((len(Xte), Ytr.shape[1]))
    for j in range(Ytr.shape[1]):
        pos = centers(Xtr[Ytr[:, j]], k)
        neg = centers(Xtr[~Ytr[:, j]], k_neg)
        out[:, j] = (Xte @ pos.T).max(axis=1) - (Xte @ neg.T).max(axis=1)
    return out


def finetune_encoder(model, texts, classes, n_classes, epochs=3, batch_size=8, lr=2e-5,
                     train_layers=2, max_seq_length=96, seed=42):
    """Fine-tune a copy of a SentenceTransformer model. The original model is not changed.

    A temporary layer that predicts one of n_classes classes is attached and trained
    together with the last train_layers transformer layers. The layer is discarded
    afterward and only the tuned model is returned. Fewer trained layers use less memory.

    classes holds one integer per sentence, from 0 to n_classes - 1.
    """
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tuned = copy.deepcopy(model).to(device)
    tuned.max_seq_length = max_seq_length
    head = torch.nn.Linear(tuned.get_sentence_embedding_dimension(), n_classes).to(device)

    # Freeze everything except the last train_layers encoder layers
    n_layers = tuned[0].auto_model.config.num_hidden_layers
    keep = tuple(f"encoder.layer.{i}." for i in range(n_layers - train_layers, n_layers))
    for name, p in tuned.named_parameters():
        p.requires_grad = any(k in name for k in keep)
    n_train = sum(p.numel() for p in tuned.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_train:,} of {sum(p.numel() for p in tuned.parameters()):,}")

    opt = torch.optim.AdamW([
        {"params": [p for p in tuned.parameters() if p.requires_grad], "lr": lr},
        {"params": head.parameters(), "lr": 1e-3},
    ])
    y = torch.as_tensor(np.asarray(classes), dtype=torch.long, device=device)
    rng = np.random.default_rng(seed)

    tuned.train()
    for _ in range(epochs):
        order = rng.permutation(len(texts))
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            features = tuned.tokenize([texts[k] for k in idx])
            features = {k: v.to(device) if torch.is_tensor(v) else v for k, v in features.items()}
            emb = tuned(features)["sentence_embedding"]
            loss = torch.nn.functional.cross_entropy(head(emb), y[torch.as_tensor(idx, device=device)])
            opt.zero_grad()
            loss.backward()
            opt.step()
        gc.collect()
    tuned.eval()
    return tuned


# 6. Evidence aggregation
# A predicted sentence is one piece of evidence. A passage is a run of adjacent
# predicted sentences.

def aggregate_transcript(sent, pred, score, topics, t_strong):
    """Collect the evidence for each topic in one transcript.

    sent   the transcript's sentences in order, indexed by sentence id, with start and
           end columns
    pred   True or False table (sentence id x topic), predicted topics
    score  score table with the same shape
    A predicted sentence is strong when its score is at least t_strong, and weak otherwise.

    Returns {topic: facts}. The facts are:
        n_sentences       predicted sentences
        n_strong, n_weak  predicted sentences split by strength
        n_shared          predicted sentences that also have another topic
        n_passages        runs of adjacent predicted sentences
        best_score        highest score of any sentence for the topic, predicted or not
        best_sentence_id  the sentence with that score
        passages          list of (start, end) character offsets, one per passage
        sentence_ids      ids of the predicted sentences
    """
    ids = sent.index
    P = pred.loc[ids, topics].to_numpy()
    S = score.loc[ids, topics].to_numpy()
    n_pred = P.sum(axis=1)   # number of topics predicted for each sentence

    facts = {}
    for j, t in enumerate(topics):
        mask = P[:, j]
        pos = np.flatnonzero(mask)
        strong = mask & (S[:, j] >= t_strong)

        # Group adjacent sentence positions into passages
        runs = []
        for i in pos:
            if runs and i == runs[-1][-1] + 1:
                runs[-1].append(i)
            else:
                runs.append([i])

        facts[t] = {
            "n_sentences": int(mask.sum()),
            "n_strong": int(strong.sum()),
            "n_weak": int(mask.sum() - strong.sum()),
            "n_shared": int((mask & (n_pred > 1)).sum()),
            "n_passages": len(runs),
            "best_score": float(S[:, j].max()),
            "best_sentence_id": ids[int(S[:, j].argmax())],
            "passages": [(int(sent.iloc[r[0]]["start"]), int(sent.iloc[r[-1]]["end"])) for r in runs],
            "sentence_ids": [ids[i] for i in pos],
        }
    return facts


def facts_to_frame(facts):
    """Turn {transcript: {topic: facts}} into one table with a row per transcript and topic.
    The passages and sentence_ids columns are left out."""
    rows = [
        {"transcript": tid, "topic": t, **{k: v for k, v in f.items() if k not in ("passages", "sentence_ids")}}
        for tid, fs in facts.items() for t, f in fs.items()
    ]
    return pd.DataFrame(rows)


# 7. Expert system

def coverage_status(f, rules):
    """Coverage status, evidence strength, and explanation for one topic in one transcript.

    f      the facts for the topic from aggregate_transcript
    rules  the expert_system settings: covered_min_strong, partial_min_strong,
           and high_min_strong

    The first matching rule decides the status:
        Covered            at least covered_min_strong strong sentences
        Partially covered  at least partial_min_strong strong sentences
        Uncertain          no strong sentence, at least one weak sentence
        Not detected       no predicted sentence

    Evidence strength is High with high_min_strong or more strong sentences, Moderate
    with covered_min_strong or more, Low with any evidence, and None with none.

    Returns (status, strength, explanation).
    """
    s, w = f["n_strong"], f["n_weak"]
    shared = f" {f['n_shared']} predicted sentence(s) are shared with another topic." if f["n_shared"] else ""

    if s >= rules["covered_min_strong"]:
        status = "Covered"
        why = f"{s} strong sentence(s) in {f['n_passages']} passage(s), at least {rules['covered_min_strong']} needed."
    elif s >= rules["partial_min_strong"]:
        status = "Partially covered"
        why = f"Only {s} strong sentence(s), {rules['covered_min_strong']} needed for Covered."
    elif w >= 1:
        status = "Uncertain"
        why = f"No strong sentence. {w} weak sentence(s), best score {f['best_score']:.2f}."
    else:
        status = "Not detected"
        why = f"No sentence predicted for the topic. Best score {f['best_score']:.2f}."

    if s >= rules["high_min_strong"]:
        strength = "High"
    elif s >= rules["covered_min_strong"]:
        strength = "Moderate"
    elif s >= 1 or w >= 1:
        strength = "Low"
    else:
        strength = "None"
    return status, strength, why + shared


def ablate_topic(sent, gold_col, keep, rng):
    """Build a test case for the expert system. Drop the sentences labeled with a topic,
    except `keep` of them chosen at random, and return the remaining sentences.

    sent      sentences of one transcript, indexed by sentence id
    gold_col  True or False Series (sentence id) marking the topic's labeled sentences
    rng       numpy random Generator
    """
    labeled = [i for i in sent.index if gold_col.loc[i]]
    kept = set(rng.choice(labeled, size=min(keep, len(labeled)), replace=False)) if keep > 0 else set()
    return sent.drop(index=[i for i in labeled if i not in kept])


# 8. Final classifier
# The final classifier is fitted on all labeled sentences and saved to one file.

def fit_final_classifier(X, Y, C):
    """Fit one logistic regression per topic on all labeled sentences.
    Returns a list of models, one per topic, in topic order."""
    return [LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(X, Y[:, j])
            for j in range(Y.shape[1])]


def score_sentences(models, X):
    """Score sentence embeddings with the fitted models. Returns an array of shape
    (sentences, topics). A score above 0 means the topic."""
    return np.column_stack([m.decision_function(X) for m in models])


def save_classifier(path, models, topics, embedding_model, C):
    """Save the models with the topic list, the embedding model name, and C."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "topics": list(topics),
                 "embedding_model": embedding_model, "C": C}, path)


def load_classifier(path, embedding_model, topics):
    """Load a saved classifier. Raises ValueError if it was fitted with a different
    embedding model or a different topic list."""
    bundle = joblib.load(path)
    if bundle["embedding_model"] != embedding_model:
        raise ValueError(f"Classifier was fitted on {bundle['embedding_model']}, not {embedding_model}.")
    if bundle["topics"] != list(topics):
        raise ValueError("Topics in the saved classifier differ from topics.json.")
    return bundle["models"]


# 9. End-to-end analysis

def analyze_transcript(text, encoder, models, topics, settings, name="T"):
    """Analyze one transcript from raw text. The app calls this function.

    text      the transcript
    encoder   the SentenceTransformer model
    models    the fitted classifier from load_classifier
    settings  the settings dictionary
    name      label used in sentence ids

    Steps: split into sentences, embed, score, predict topics, aggregate evidence,
    and apply the expert rules.

    Returns a dict with:
        name       the transcript name
        sentences  table with one row per sentence: start, end, text, a score for each
                   topic, topics (predicted topics or other), and strong_topics
        topics     {topic: facts, plus status, strength, why}. The passages are dicts
                   with start, end, and text.
        summary    table with one row per topic

    Raises ValueError if the text has no sentences.
    """
    sentences = split_sentences(text, settings["preprocessing"]["marker_pattern"])
    if not sentences:
        raise ValueError("No sentences found in the transcript.")

    # Score each sentence
    ids = [f"{name}_{i}" for i in range(len(sentences))]
    sent = pd.DataFrame(sentences, index=ids)
    X = encoder.encode(sent["clean"].tolist(), normalize_embeddings=True, batch_size=64)
    score = pd.DataFrame(score_sentences(models, X), index=ids, columns=topics)
    pred = score > 0
    t_strong = settings["aggregation"]["t_strong"]
    strong = pred & (score >= t_strong)

    # Evidence and status for each topic
    facts = aggregate_transcript(sent, pred, score, topics, t_strong)
    results = {}
    for t in topics:
        status, strength, why = coverage_status(facts[t], settings["expert_system"])
        r = dict(facts[t])
        r["passages"] = [{"start": a, "end": b, "text": text[a:b]} for a, b in facts[t]["passages"]]
        r.update(status=status, strength=strength, why=why)
        results[t] = r

    # Sentence table
    out = sent[["start", "end", "text"]].copy()
    for t in topics:
        out[f"{t}_score"] = score[t].round(3)
    out["topics"] = pred.apply(lambda r: ";".join(t for t in topics if r[t]) or "other", axis=1)
    out["strong_topics"] = strong.apply(lambda r: ";".join(t for t in topics if r[t]), axis=1)

    # Summary table
    summary = pd.DataFrame([{
        "topic": t, "status": r["status"], "strength": r["strength"],
        "strong": r["n_strong"], "weak": r["n_weak"], "passages": r["n_passages"],
        "best_score": round(r["best_score"], 2), "explanation": r["why"],
    } for t, r in results.items()])
    return {"name": name, "sentences": out, "topics": results, "summary": summary}