# DS170 synthetic student interview dataset

This dataset contains 60 newly written synthetic university interviews. The five pilot interviews are separate. Each interview has a clean and a raw text file with one block of English respondent speech. The university and respondents are fictional.

Use the files under raw/ for model input. The same interview ID appears in the matching clean/ folder for that split. Use metadata.csv for the split, case, length, and raw noise labels. Keep coverage_key.csv and clean/ with the evaluation materials.

| Split | Standard | Edge | Failure-oriented | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 27 | 6 | 7 | 40 |
| Validation | 5 | 2 | 1 | 8 |
| Test | 4 | 4 | 4 | 12 |
| Total | 36 | 12 | 12 | 60 |

Standard and edge interviews address all five topics. Edge interviews put relevant evidence for multiple topics in the same passages or revisit topics across the interview. Each failure-oriented interview has four meaningfully covered topics and one limited topic. Six limited answers are absent, four are incomplete, and two are mostly off topic.

## Length and noise

There are 13 short (450–649 words), 39 medium (650–899 words), and 8 long (900–1,200 words) interviews. The clean files range from 510 to 1,123 words. The raw files range from 509 to 1,121 words. Counts use whitespace-delimited words and exclude bracketed transcription markers.

| Raw noise | Deliberate edits per interview | Interviews |
| --- | ---: | ---: |
| Clean | 0 | 11 |
| Mild | 1–3 | 27 |
| Moderate | 4–7 | 19 |
| Heavy | 8–10 | 3 |

One edit is one deliberate change to punctuation, capitalization, a word, or a transcription marker. A marker replacing a word counts as one edit. Raw files with zero edits match their clean counterparts. Heavy noise occurs only in failure-oriented interviews. Topic coverage labels refer to the authored clean version.

## Coverage key

The key has one row per interview and topic. The coverage values are meaningful, absent, incomplete, and mostly_off_topic. The clean_start_end_offsets column gives zero-based character ranges in the decoded clean text, with an inclusive start and exclusive end. Entries have the form start:end, with a space between multiple ranges. These ranges point to authored passages, which can support more than one topic. Incomplete and mostly off-topic rows point to the attempted answer. An absent topic has no range.
