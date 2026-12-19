# Text Mining G08 – Genre and sentiment in song lyrics

**Project:** *Decoding the rhythms of emotion* (Text Mining 2026/27, NOVA IMS). Brief: [`Text Mining Project 26_27.pdf`](Text%20Mining%20Project%2026_27.pdf).

Two tasks:
1. **Genre identification.** Predict the genre of a song from its lyrics (Kaggle, macro-F1).
2. **Sentiment analysis.** How sentiment changes across genres, over the years and with popularity.

**Deadline:** 22 Dec 2026, 17:59. **Our target:** 19 Dec (+0.15 points per day early, up to +1).

## Notebooks

Run them in this order. 02 saves the cleaned data that 03 and 04 read.

| # | Notebook | What it does | Main output |
|---|---|---|---|
| 01 | [`01_Data_Exploration.ipynb`](01_Data_Exploration.ipynb) | Data understanding and EDA. Every plot ends with what it means for the cleaning or the models | decisions for 02 and 03 |
| 02 | [`02_Preprocessing.ipynb`](02_Preprocessing.ipynb) | Cleans the lyrics (`lyrics_clean`), splits sections, drops bad rows and duplicates from train, fixes the metadata | `datasets/processed/` |
| 03 | [`03_Genre_Classification.ipynb`](03_Genre_Classification.ipynb) | Baseline, one change at a time tests, model comparison and the final model | `submissions/submission.csv` |
| 04 | [`04_Sentiment_Analysis.ipynb`](04_Sentiment_Analysis.ipynb) | VADER and TextBlob scores, and the answers to questions a, b and c | figures and findings |

**Final genre model:** TF-IDF (unigrams + bigrams) + Logistic Regression with balanced class weights and C=2. Macro-F1 0.51 in 3-fold CV and on the 20% validation set.

## How to run

1. Clone the repo with **Git LFS** installed (`datasets/train.csv` and `test.csv` are stored in LFS), or run `git lfs pull` after cloning.
2. Each notebook installs its packages in the first cell (`%pip install -r requirements.txt`).
3. Run 01, 02, 03 and 04 from start to finish, in this order.

## Repository

```
datasets/        train.csv, test.csv, sample_submission.csv (raw data, Git LFS)
utils/           EDA.py (plots and checks for 01), preprocessing.py (cleaning, sections, sentiment wrappers)
submissions/     Kaggle submission files
notas_nossas/    our notes (below)
```

## Our notes

| File | What's in it |
|---|---|
| [`project_plan.md`](notas_nossas/project_plan.md) | The plan: the two pipelines, order rules, tests and what is done |
| [`decisions.md`](notas_nossas/decisions.md) | One line per decision and why. Read it before the discussion |
| [`data_quality_train.md`](notas_nossas/data_quality_train.md) | Data quality problems in train and where each one is handled |
| [`defence_prep.md`](notas_nossas/defence_prep.md) | Study notes for the oral discussion |
| [`notas_pesquisa_lince.md`](notas_nossas/notas_pesquisa_lince.md) | Research notes: class materials, TF-IDF and sentiment cautions |

## What the notebooks must have

- **Abstract**, 200–300 words with the problem, methods, main results and conclusions.
- **Introduction**, with our objectives, relevant research and what we expect to find.
- **Data exploration and preprocessing**, what the data looks like, the problems we found, and **how and why we cleaned** it.
- **Genre identification**, how we represent the lyrics, which models we compare, how we evaluate them and what the results mean.
- **Sentiment analysis**, our questions, methods, findings and interpretation.
- **Conclusion**, the main findings, whether they match what we expected, limitations and future work.

For preprocessing, the professors ask us to **justify our choices** (for example, why keep or remove the chorus labels). A choice isn't right or wrong, it has to be explained.

## Rules from the brief

- Submit a Jupyter notebook, or a ZIP with several notebooks. It must **run from start to finish** (the professors run it, and failures are heavily penalised).
- Include the experiments that informed our decisions. Extra experiments can go in the separate submission form.
- An expensive grid search can be commented out, but the final model must run on its own with the chosen parameters.
- Models: only our own code, vanilla scikit-learn, TensorFlow/Keras, PyTorch, skorch or Transformers. **No XGBoost, LightGBM, CatBoost, AutoML or Lazy Predict** (−1 point each time).
- Cite credible, preferably peer-reviewed sources. No Medium, TowardsDataScience or LLMs.
- Techniques not taught in class go in an appendix. Don't explain theory already covered in class.
- Late submission costs 1 point per day.
- Everyone must attend the discussion (absence means 0) and be able to explain the whole project, every technique and every step. The work goes through plagiarism and AI checks.

## How we work

1. Work on a branch and open a small PR into `main`.
2. **Only one person edits a notebook at a time.** Notebooks merge badly, `utils/*.py` files merge fine.
3. `main` must always run from start to finish.
4. Before starting work, `git pull origin main`.
