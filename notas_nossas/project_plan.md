# Project plan

**Deadline:** 22 December 2026, 17:59. Each day early earns +0.15 points (up to +1 point). Each day late costs −1 point. **Target:** 19 December.

Who does what, branches and milestones: see the [README](../README.md). Tasks are GitHub issues.

## 1. Workflow

The workflow is a loop, not a straight line:

```
question → look at the data → clean → EDA ─┐
               ▲                           │ EDA finds new problems
               └───────── clean again ◄────┘
                              │
                              ▼
                   apply techniques → share insights
```

Example: the `[?]`, `[x2]` and `[Guitar Solo]` tags were only found by exploring, and they meant more cleaning.

## 2. Two tasks, two pipelines

| | Genre identification | Sentiment analysis |
|---|---|---|
| Type | Supervised (we have genre labels) | No sentiment labels, so a lexicon or pretrained model |
| Data | Train on `train.csv`, predict `test.csv` (no `tag` column) | `train.csv` only (true genre, year and views are all there) |
| Output | Kaggle submission | Answers to our sentiment questions |
| Needs the other task? | No (idea: sentiment score as an extra feature) | No, it uses the real genres, not predicted ones |

The two tasks share data loading, EDA and section splitting. After that they need **different preprocessing**.

## 3. Rules about order (and why)

| Rule | Why | Example |
|---|---|---|
| Split into sections **before** cleaning | Cleaning removes the brackets, so we would lose where each chorus starts | `[Chorus]` → `Chorus` → just a word |
| Do not remove negations before sentiment | The meaning flips | "I don't love you no more" → "love" (positive!) |

## 4. Shared steps (both tasks)

- [x] Load data and look at it (data description for the report). *Notebook 01.*
- [x] Split lyrics into sections using the tags. This also answers the brief's question: *"Did you use the entire song or split sections into different columns?"* *Notebook 02 §4: sections table, but the analyses use the whole song.*
- [x] Clean the tags: catch variants (`[Verse One]`, `[Hook x2]`, `[Pre Chorus]`), and put `[?]`, `[Instrumental]` and similar tags in "other". *Notebook 02 §3 and §4.*
- [x] EDA that leads to decisions (the brief says: no charts that don't help answer the problem). *Notebook 01, each plot ends with what it means for preprocessing or the models.*

## 5. Genre pipeline

**Decisions so far**
- Slang marks the genre ("ain't", "y'all", "gonna"). **Do not lemmatize**, because it would erase that signal. Confirmed in notebook 03 §4.2 (lemmatization and stemming both score lower).
- Without lemmatization, **POS tagging is not needed**. We didn't use it.
- Representation: TF-IDF. Common words like "the" get a weight close to zero, so removing stopwords matters less than with plain counts.
- **Final model:** TF-IDF (unigrams + bigrams, `min_df=5`) + Logistic Regression with balanced class weights and C=2. Macro-F1 0.51 in 3-fold CV and 0.51 on the 20% validation set (notebook 03).

**Evaluation**
- Score on a part of `train.csv` the model never saw (holdout or cross-validation). Never score on the same songs used to train.
- Metric: **macro F1**, not accuracy. The classes are unbalanced (confirmed in EDA 5.1: pop 41.3%, rap 28.6%, rock 18.8%, rb 4.6%, misc 4.2%, country 2.6%). A model that always says "pop" gets ~41% accuracy and finds zero country songs.
- [ ] Check which metric the Kaggle competition uses

**Ablations** (change one thing at a time and compare macro F1)
All in notebook 03 §4.2 and §5.
- [x] Stopwords removed vs kept. Kept (removing them scores lower).
- [x] Lemmatization vs none. None (lemmatization and stemming score lower).
- [x] Slang protected vs not. Protected, the token pattern keeps contractions like `ain't` as one word.
- [x] TF-IDF vs plain counts. TF-IDF wins.
- [x] Unigrams vs bigrams. Bigrams win (the biggest gain).
- [x] With vs without the Genius translations. Same score, so they stay.
- [ ] (Creativity) Add a sentiment score as a feature. Not done.

## 6. Sentiment pipeline

**Decisions so far**
- VADER and TextBlob (TM07) on `lyrics_clean`, with **no stopword removal and no lemmatization**, so negations, case and punctuation stay (notebook 02 §3 and §8).
- Scores per line, then the mean of the lines, because lyrics have no full stops (a line plays the role of a sentence).

**Questions to answer**
- [x] (a) Main sentiments per genre. *Notebook 04 §5.*
- [x] (b) Change in sentiment over the years. *Notebook 04 §6.*
- [x] (c) Does sentiment affect popularity (views)? *Notebook 04 §7.*
- ~~(extra) Chorus vs verse sentiment~~ dropped on 15 Dec (see decisions.md)

## 7. Open questions

Answered:
- **Slang and tokenization:** curly apostrophes become `'` (02 §3) and the vectorizer's token pattern keeps `y'all`, `ain't` and `don't` as one word (03).
- **Sentiment tool:** lexicons (VADER and TextBlob, TM07) on the lightly cleaned text, without stopword removal.
- **misc genre:** mostly books, poems and speeches ("not a song"). We keep it, because the test set has the same kind of texts (01 §5.4, §5.6 and §5.10).

Still open:
- [ ] Which metric the Kaggle competition uses.
- [ ] The report.

## 8. Limitations to report

- Genre labels are probably user-tagged, so some are likely wrong. The classifier learns from those same labels and can't fix them. About 0.9% of the songs don't follow their artist's main genre (01 §5.12), and pop and rock overlap a lot.
- Section tags are more common in recent songs (2000s: 18%, 2020s: 44%), so the chorus vs verse analysis is biased toward recent songs.
- Everything in the notebook must be something we can explain. The professors will ask about it.
