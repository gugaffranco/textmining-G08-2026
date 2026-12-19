# Project decisions

One line per decision: **what** we decided, then **why**. Add new ones at the bottom of their section.

## Data and EDA
- The EDA uses the raw data; all cleaning is done in notebook 02: the EDA shows the data as we received it, and every cleaning step is then justified by something the EDA found.
- Non-English lyrics are not a concern: almost none in the data (45 flagged texts are tables and credits, not other languages).
- Translations (Genius translation accounts) are kept: they are translations into English with a valid genre. They are flagged so we can test with and without them.

## Preprocessing
- The raw `lyrics` column is never changed; one cleaned column is shared by both tasks: the song sections have to be split from the raw text (the cleaned one has no headers), and anyone can compare raw and clean.
- Removed: section headers, `[?]` notes, `(x2)` marks, URLs and HTML, because they are not sung.
- Fixed: curly apostrophes (`don’t` → `don't`) and the Cyrillic "е" (`thе` → `the`), because otherwise they create fake new words.
- Kept: capitals, punctuation, negations, contractions and line breaks, because VADER uses them.
- Rows are removed only from train (placeholders, empty lyrics, same lyrics with different tags, duplicates); test is never filtered because Kaggle needs every id.
- For duplicates we keep the copy with the most views, so the same text can't be in a training fold and its validation fold.
- Years 1–1499 are set to NaN and the songs are kept: most are rap and pop, styles that didn't exist then.
- No row is removed because of its year or length: old texts are real books (misc) and long texts are rap battles.
- `views` → `log1p(views)`: the distribution is very skewed.
- Notebook 02 is Afonso's (was `02_Preprocessing_simple`, now `02_Preprocessing`; Lourenço's file was removed and is kept in git history), with the good parts of Lourenço's added to it: it follows the class code more closely and keeps the functions in one place for notebooks 03 and 04.
- The processed CSVs go to `datasets/processed/` (ignored by git, over 100 MB). Run 02 before 03 and 04: they read those files instead of repeating the cleaning.
- Sound effects (`*gunshot*`, `*phone rings*`) are removed (`sh*t` and `f**k` are not touched). We were unsure: they are in 1.1% of the songs and 68% of those are rap, so they could help the genre model as tokens (`soundeffect_gunshot`). We chose to remove them because they are not sung, they are rare, and the cleaning stays simpler. Keeping them is a possible test for the genre model.

## Genre classification
- The model uses the whole song, not sections: the genre belongs to the whole song, and only ~36% of the songs have section headers.
- Section headers are removed from the text: they show how Genius users format the page, not the lyrics (65% of rap songs have them vs 8% of misc). The task is to classify from the lyrics, so the model must not learn the formatting.
- Start with TF-IDF on unigrams, with stopwords kept; bigrams, stopword removal, lemmatization and BoW are tested one at a time: TF-IDF already gives common words a low weight, and changing one thing at a time shows what each step adds.
- Contractions stay one word (`ain't`, `y'all`): rap uses them 2–3 times more than other genres.
- The vectorizer is fitted inside each CV fold, so the validation songs never leak into the vocabulary.
- Main metric: macro-F1, because the classes are very unbalanced (pop 41% vs country 3%).
- Stopwords are kept in the final model (17 Dec): removing them is a choice, not a rule, and the target is the genre, which depends on style (rap uses i / my / i'm, pop and rb use you / me, rock and country the / and). Tested in notebook 03: without stopwords the macro-F1 drops (0.45 vs 0.46 in the 15 Dec run). The IDF already lowers the weight of common words, the logistic regression gives ~0 weight to words that don't separate the genres, and bigrams like "you know" need them.
- Custom stopwords are not removed either (18 Dec). We took the words that are in the top 30 TF-IDF words of all 6 genres after removing the NLTK stopwords: know, like, go, time, one, get, see, never, back, say. Removing them makes no real difference (3-fold CV macro-F1: unigrams 0.458 with and without, final model with bigrams and C=2 0.507 vs 0.508). The gain of 0.001 is smaller than the variation between folds (0.002 to 0.003) and far from our 0.01 rule, and removing the NLTK stopwords makes it worse (0.495). Why keeping stopwords makes sense: removing them helps topic tasks (spam, news), where "the" or "you" say nothing about the subject, but genre depends on style, and stopwords are part of the style (rap i / my / ain't, pop and rb you / me / baby, misc the / of / upon). TF-IDF already gives them a low weight (low IDF), and the logistic regression gives ~0 weight to the words that don't help. The test stays in notebook 03 to show that we tried the idea. Choosing 10 words from the training data and then removing them for +0.001 would also be hard to defend.
- Linear SVM (`LinearSVC`) removed from notebook 03 (18 Dec): it was not taught with code in any practical class (only mentioned in the slides of class 07), so it would need a theory appendix, and it was already below the chosen model (0.49 vs 0.51). We compare only the class models: Multinomial Naive Bayes (TM08) and Logistic Regression (TM09).

## Sentiment analysis
- Tools: VADER and TextBlob on the cleaned lyrics, with no stopword removal or lemmatization, as TM07 says ("Keep the sentiment input close to the original text"). Words without a score ("the") count as 0 in both tools, so repeating them changes nothing, while the stopword list holds not, no, don't, very and but, which flip or strengthen the sentiment ("I am not happy": VADER -0.46, without stopwords +0.57); VADER reads capitals, `!!!` and negations, so the text must stay close to the original; TextBlob is a second opinion to see where they disagree.
- Main VADER score: the mean of the lines. On whole lyrics VADER gives extreme scores (half the songs below -0.94 or above 0.97).
- Main VADER label: above 0.05 positive, below -0.05 negative, in between neutral. This is not from TM07: it's the cut-off recommended by VADER's authors (Hutto & Gilbert, 2014). TM07 warns that the compound score "is neither a star rating nor a measure of confidence", so we also show the scores themselves (boxplot and means per genre), not only the labels.
- Lines instead of sentences: TM07 splits reviews into sentences with `sent_tokenizer`, but lyrics have almost no full stops, so a line plays the role of a sentence.
- Only the train set is used: the test set has no genre.
- Question b) uses the decades from the 1960s, and a genre only in decades with at least 100 songs: before 1960 there are only ~1,400 songs, and rap only starts in the 1980s.
- Question c) uses `log_views` and `pearsonr` (TM07), inside each genre and across genres: views are very skewed (median 90, top song 3.6 million).
- misc is shown in a) but left out of b) and c): most of its texts are poems and books, not songs.
- VADER on the mean of the lines + TextBlob polarity on the whole lyric, computed in notebook 04 with TM07's `vader_wrapper` and `textblob_wrapper` (about 10 minutes, so no saved file is needed). Columns are named as in TM07: `mean_line_polarity_vader` (TM07: `mean_sentence_polarity_vader`) and `content_polarity_textblob`.
- TextBlob subjectivity is not used: TM07 only looks at it on one example, and in our first run it was about 0.5 in every genre, so it didn't separate them.
- The check of the two tools follows TM07: `pearsonr`, a `regplot` of one score against the other, and the 3 songs where they disagree most (`nlargest(3)`). The slang check uses TM07's table of `polarity_scores` (as the `cue_examples`).
- The slang words are checked with the words around them in all rap lyrics (word and bigram counts with `CountVectorizer(ngram_range=(1, 2))`, as TM07's vocabulary frequencies and TM04's vectorizer), not with a few example lines: we only say VADER is wrong about a word when the counts show it ("bad bitch", "ill" + a verb = "I'll"), and the counts also show how rare these words are, so how much they can change the result.
- Question b) has a second panel with the number of songs per decade, as TM07 asks for the British Airways months ("so a sparse month is not mistaken for strong evidence of a trend").
- The plots and tables stay close to the classes: `value_counts(normalize=True)` (TM08), `groupby` (TM01, TM04), `sns.boxplot`, `plt.subplots(2, 1, sharex=True)` and `plt.title` (TM07), no `crosstab`, `pivot_table` or `bar_label`. The only extra is `unstack()`, which turns the genre × label counts into a table with one column per label.
- VADER uses NLTK's `vader_lexicon` instead of TM07's `vader_lexicon_dump.txt` (`lexicon_file=`): we checked, both have the same 7,502 words with the same scores.
- VADER on whole lyrics and TextBlob per line are not computed: the first saturates and the second takes 12 more minutes for almost the same result (r ≈ 0.85).
- Why VADER and not another tool: it's from class (TM07), it's built for short informal text with negations, CAPS and `!`, it handles negations written as contractions, which lyrics are full of, while TextBlob misses them ("I don't love you": VADER -0.52, TextBlob +0.50; with a plain "not" both are right), and its authors publish a ±0.05 cut-off for the labels, and it's fast enough for every song. NRC (emotions) and transformer models were considered: not in class, and a transformer is too slow for 135k songs on a CPU.
- No extra question about chorus vs verse sentiment (dropped on 15 Dec): there isn't time before the deadline, so we focus on the three questions of the brief. The sections table stays in notebook 02, because the brief asks whether we split the songs into sections; we use the whole song.
- Section types are kept in a separate table (chorus, verse, other) in notebook 02, to show how the songs could be split (the brief asks about it); the analyses use the whole song. Post-chorus and pre-chorus count as other: they are the transitions around the chorus, not the chorus, so counting them as chorus would mix them in.
- Section labels are fixed: a whole line in [brackets] starts a new section ([Interlude] is not part of the verse before it), and only the name before ":" decides the type ([Chorus: Elvis Presley] is a chorus). Otherwise ~4,000 "choruses" would really be post-choruses, and the sections table would label the wrong text.

## Code: following the classes
- Where the classes have code that does what we need, we use it: the professors know it, and we can explain it in the defence.
  - Cleaning: one `x_pattern` per problem, joined with `"|"` in one `re.sub` (TM02 `extraneous_cleaner`).
  - Section headers in brackets: the book header pattern of TM07 (`r'^\s*\[[^\]]+\]'`).
  - Splitting a song at its headers: `re.split` with a group and slices, as the chapters of The Two Towers (TM02).
  - Grouping header names into chorus / verse / other: a chain of `if name.startswith(...)`, most specific first (pre/post before chorus), as `pos_family` groups POS tags (TM04).
  - Taking the name before ":" (`[Chorus: Elvis Presley]` → `chorus`): `.split(":")[0].strip()`, as in TM09.
  - VADER and TextBlob: `vader_wrapper` and `textblob_wrapper` from TM07. Lemmatization: `lemmatize_all` from TM02.
- Where we differ from the class code, it is on purpose:
  - URLs: the class `url_pattern` matches words like `you...` and `i.e.` in 15,107 songs (11%) and would delete them; ours only finds the 151 real URLs.
  - Line breaks are kept (the classes replace them with spaces): lyrics have almost no punctuation, so a line plays the role of a sentence (TM07 scores sentences).
- Package versions: the ones tested in the course (TM06, TM13), installed by the first cell of each notebook: so the notebooks run the same on any computer, also on the older TM01 setup.

## Still to decide
- Functions in `.py` files or inside the notebooks: ask the professor.
- Notebook 01: rename it to `01_Data_Exploration.ipynb`, and update the year text (5.3, 5.4) to match the NaN decision.
