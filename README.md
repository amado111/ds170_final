# Transcript Topic Analysis of Student Interviews through Text Classification

Done as our DS170 final project, the tool reads one interview transcript (the respondent's words only, as a single block of text) and reports which of five student-concern topics are discussed and how well each is covered. It does not reconstruct the questions or check whether a question was answered.

**Topics:** academic workload, internet connectivity, campus transportation, campus food access, study spaces.

## How it works

1. The transcript is split into sentences, and each sentence keeps its character offsets in the original text.
2. Each sentence is embedded with the pretrained `all-MiniLM-L6-v2` model, used as is without fine-tuning.
3. A logistic regression classifier, trained on hand-labeled sentences, assigns zero or more topics to each sentence. A sentence with no topic is `other`.
4. Predicted sentences are counted per topic and split into strong and weak by classifier score.
5. Rules turn the counts into a status for each topic: Covered, Partially covered, Uncertain, or Not detected, with an explanation.
6. Optional: an external language model writes a short readable summary for each detected topic. It does not affect the statuses.

The data is 16 synthetic interview transcripts (446 labeled sentences) in the train split. The valid and test splits are not labeled yet and have not been used. On the train split, with each transcript held out in turn, the classifier reaches a macro F1 of 0.843, against 0.704 for a keyword baseline. This is a development estimate and not a held-out result.

## Files

| File | Purpose |
| :---- | :---- |
| `main.ipynb` | The analysis notebook: data check, preprocessing, labels, classifier comparison, evidence aggregation, expert rules, and the end-to-end function. |
| `pipeline.py` | All processing functions: text splitting, classifiers, evaluation, evidence aggregation, expert rules, and `analyze_transcript()`, which the app calls. |
| `app.py` | Streamlit app. Upload a transcript and view the topic overview, topic detail, highlighted transcript, and readable summary. |
| `summarize.py` | Optional summaries through the Gemini API. Kept separate so it can be removed without affecting the rest. |
| `labeler.py` | Streamlit tool used to label sentences by hand. Saves one label file per labeler. |
| `config/settings.json` | Thresholds, rule cutoffs, model name, and paths. |
| `config/topics.json` | Topic names, descriptions, and the keyword lists for the baseline. |
| `labels/` | Exported sentences (`sentences_train.csv`) and the labels (`labels_<name>.csv`). |
| `models/classifier.joblib` | The final classifier, fitted on all labeled train sentences. |
| `dataset/` | Interview transcripts in `train`, `valid`, and `test` folders. |
| `cache/` | Cached sentence embeddings. Created by the notebook and not committed. |
| `requirements.txt` | Python packages. |
| `Final-Project-Brief.pdf`, `Final-Project-Introduction.pdf` | Course documents. |

## Setup

```text
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The embedding model downloads on first use and needs a network connection.

## Run

**App**

```text
streamlit run app.py
```

Upload one `.txt` transcript in the sidebar and press Analyze. The classifier file `models/classifier.joblib` must exist. It is created by the fit and save cell in step 9 of the notebook.

**Readable summaries (optional)**

Set `GEMINI_API_KEY` as an environment variable or in `.streamlit/secrets.toml`, and set the model name under `summary` in `config/settings.json`. Pressing the button sends the predicted sentences of each detected topic to the Gemini API. Without a key, the tab shows key excerpts instead. Do not commit the secrets file.

**Notebook**

Open `main.ipynb` and run the cells from the top. Only the train split is loaded during development.

**Labeler**

```text
streamlit run labeler.py
```

Enter a name in the sidebar. Each labeler needs a different name. Labels are saved after every sentence, and labeling resumes where it stopped.

## Limitations

- All data is synthetic, and the labels come from one labeler, so there is no agreement figure.
- The model and classifier settings were chosen on the same train scores that are reported, so those scores are optimistic.
- Every train transcript covers all five topics, so the rules for Partially covered, Uncertain, and Not detected are tested only on cases built by deleting labeled sentences.
- Topic detection is an aid for reading interviews and not a judgment about a student.

## Team

Amado Vicente Mendoza - amado111
Franz Jerick Sazon - franzSazon