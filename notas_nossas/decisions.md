# Project decisions

One line per decision. Add new ones at the bottom of their section.

## Data and EDA
- The EDA uses the raw data; all cleaning is done in notebook 02.
- Non-English lyrics are not a concern: almost none in the data (45 flagged texts are tables and credits, not other languages).
- Translations (Genius translation accounts) are kept: they are translations into English with a valid genre. They are flagged so we can test with and without them.

## Preprocessing
- The raw `lyrics` column is never changed; one cleaned column is shared by both tasks.
- Removed: section headers, `[?]` notes, `(x2)` marks, URLs and HTML, because they are not sung.
- Fixed: curly apostrophes (`don’t` → `don't`) and the Cyrillic "е" (`thе` → `the`), because otherwise they create fake new words.
- Kept: capitals, punctuation, negations, contractions and line breaks, because VADER uses them.
- Rows are removed only from train (placeholders, empty lyrics, same lyrics with different tags, duplicates); test is never filtered because Kaggle needs every id.
- For duplicates we keep the copy with the most views, so the same text can't be in a training fold and its validation fold.
- Years 1–1499 are set to NaN and the songs are kept: most are rap and pop, styles that didn't exist then.
- No row is removed because of its year or length: old texts are real books (misc) and long texts are rap battles.
- `views` → `log1p(views)`: the distribution is very skewed.
- The processed CSVs go to `datasets/processed/` (ignored by git, over 100 MB). Run 02 before 03 and 04.

## Genre classification
- The model uses the whole song, not sections.
- Start with TF-IDF on unigrams, with stopwords kept; bigrams, stopword removal, lemmatization and BoW are tested one at a time.
- Contractions stay one word (`ain't`, `y'all`): rap uses them 2–3 times more than other genres.
- The vectorizer is fitted inside each CV fold, so the validation songs never leak into the vocabulary.
- Main metric: macro-F1, because the classes are very unbalanced (pop 41% vs country 3%).

## Sentiment analysis
- Tools: VADER and TextBlob on the cleaned lyrics, with no stopword removal or lemmatization.
- Main VADER score: the mean of the lines. On whole lyrics VADER gives extreme scores (half the songs below -0.94 or above 0.97).
- Extra question: is the chorus's sentiment different from the verses'? Only songs with both a chorus and a verse (~36%) are used. The sample is biased towards recent rap and rb, which goes in the limitations.
- misc is left out of the chorus vs verse comparison: only 5% of its texts have both tags.

## Still to decide
- Keep one notebook 02 (Lourenço's or Afonso's).
- Remove all sound effects (`*gunshot*`, everything between asterisks): only ~2,100 in 135k songs, 879 different ones, too rare to learn from.
- Section types: use Lourenço's header rules (post-chorus kept separate from chorus, `[Interlude]` starts a new section).
- Functions in `.py` files or inside the notebooks: ask the professor.
- Notebook 01: rename it to `01_Data_Exploration.ipynb`, and update the year text (5.3, 5.4) to match the NaN decision.
