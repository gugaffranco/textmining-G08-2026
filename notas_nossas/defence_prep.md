# Defence preparation

The defence is 40 minutes and the professors can ask about any step. This file is to **study**: how each part works, the questions they are likely to ask, and answers we can give in our own words.

- **decisions.md** = the record: one line per decision and its reason. Read it the night before.
- **this file** = the explanations behind those lines. It doesn't repeat decisions.md; where a decision is there, this file explains it.

Rule for all of us: if something is in the notebook, we must be able to explain it ("if it's good enough to be mentioned, it's good enough to know"). If you don't know an answer, say what the code does and what we would check: never invent.

Sections: one per notebook. Notebook 04 is done; 01, 02 and 03 are still to fill in, in the same format.

---

## Notebook 04: Sentiment analysis

### The whole notebook in 30 seconds
1. Load the cleaned training lyrics from notebook 02 (134,667 songs; the test set has no genre, so it can't answer questions about genres).
2. Give every song two sentiment scores (TM07): **VADER**, the mean of the scores of its lines, and **TextBlob**, the polarity of the whole lyric.
3. Turn the VADER score into a label: positive (> 0.05), neutral, or negative (< -0.05).
4. Check whether the scores can be trusted: do the two tools agree, where do they disagree, and which rap words VADER gets wrong.
5. Answer the three questions of the brief:
   - **a)** Sentiment per genre: % of each label, a boxplot and the means.
   - **b)** Over time: the mean per genre and decade, with the number of songs underneath.
   - **c)** Popularity: the correlation between sentiment and `log_views`, and the median views per label.

### VADER and TextBlob in two sentences
- **VADER:** a dictionary of words rated by people, adjusted for negations ("not"), intensifiers ("very"), CAPITALS and "!", then **added up** and squashed into a score from -1 to +1. No training: it's a ready-made scorer.
- **TextBlob:** also a dictionary of rated words with similar rules, but it mostly **averages** the words it knows, which is why it works on a whole lyric.

The details below are for when they ask more.

### How VADER works (know this well)
VADER has a dictionary of **7,502 words**, each scored by people from -4 (very negative) to +4 (very positive). "love" is +3.2, "happy" +2.7, "broke" -1.8. Words that aren't in the dictionary ("baby", "heart", "dance") count as 0.

For **one piece of text** (we give it one line):
1. It looks up each word.
2. It applies rules:
   - **Negation:** "not", "don't" and so on multiply the word's score by **-0.74**. This flips the sign **and** makes the word weaker: "good" gives +0.44, "not good" gives **-0.34**, less negative than "bad" (-0.54). That's how people talk: "not good" is milder than "bad".
   - **Intensifiers:** "very good" is +0.49, stronger than "good".
   - **CAPITALS and "!!!"** make it stronger: "GOOD!!!" is +0.58.
   - **"but":** the words after "but" count more than the words before it.
3. It adds everything up and squeezes the total into -1 to +1 with `total / √(total² + 15)`. TM07 shows this formula as `vader_normalize`. The result is the **compound** score.

**Our song score = the average of the compound scores of its lines.** An example with a made-up lyric:

| Line | VADER | Why |
|:--|--:|:--|
| I love you baby | +0.637 | "love" +3.2; "baby" isn't in the dictionary |
| But you broke my heart | -0.572 | "broke" -1.8, made stronger because it comes after "but" |
| I'm not happy without you | -0.459 | "happy" +2.7, flipped and weakened by "not" |
| We dance all night | 0.000 | no word in the dictionary |
| **Song score (mean)** | **-0.098** | slightly negative, so the label is "negative" |

**Why lines and not the whole song:** the sum keeps growing with every word. On a whole song the total is huge and the formula pushes it to about ±0.99: half of the songs would score below -0.94 or above 0.97 (notebook 02), so every song would look extreme. The mean of the lines gives moderate scores we can compare. TM07 does the same with the sentences of a review (`mean_sentence_polarity_vader`). Lyrics have almost no full stops, so a line plays the role of a sentence.

### How TextBlob works
TextBlob also has a dictionary of scored words, with its own rules for negation and intensifiers. It **averages** the scores of the words and phrases it knows and ignores the rest. Because it averages instead of adding, a whole song doesn't get pushed to ±1, so we give it the **whole lyric**, as TM07's `content_polarity_textblob` does. It returns **polarity** (-1 to +1) and **subjectivity** (0 = facts, 1 = opinions). We only use polarity; see the question about subjectivity below.

### Cell by cell
| Cell | What it does | Where it comes from |
|:--|:--|:--|
| `%pip install -r requirements.txt` | installs the versions tested in the course environment | course setup (TM06, TM13) |
| imports | libraries, our `utils` modules, fixed genre order and colours | — |
| load data | reads `train_clean.csv` from notebook 02 and counts songs per genre | — |
| scores | `lines_of` → `vader_wrapper` (mean of the lines), and `textblob_wrapper` on the whole lyric | TM07 (`vader_wrapper` and `textblob_wrapper` are copied from it) |
| `sentiment_label` + `describe()` | turns the VADER score into a label and summarises both scores | the 0.05 cut-off comes from VADER's authors, not TM07 |
| `pearsonr` + `regplot` | how much the two tools agree (r = 0.49), shown as a scatter plot | TM07 |
| `nlargest(3)` | the 3 songs where the two tools disagree most | TM07 |
| slang table | VADER's score for each slang word and swear word | TM07 (the `cue_examples` table) |
| word and bigram counts in rap | how often each word appears in rap, and with which neighbouring words | TM07 (vocabulary frequencies) + TM04 (`ngram_range`, `token_pattern`) |
| % per genre, bar chart | the share of negative, neutral and positive songs in each genre | `value_counts(normalize=True)` (TM08), `.plot` bars (TM08, TM09) |
| boxplot + means | the spread of the scores per genre, and the means and medians of both tools | `sns.boxplot` (TM07) |
| decades, two panels | the mean per genre and decade, with the number of songs below | `plt.subplots(2, 1, sharex=True)` (TM07, British Airways plot) |
| correlation with views | `pearsonr` per genre with `log_views` | the idea comes from TM07 (stars vs score); the loop over genres is ours |
| median views per label | the direction of the effect, in numbers | **ours** (`groupby` + `unstack`) |

### Names in the code
- **`pp`** is just the short name we give our module `utils/preprocessing.py` when importing it, like `pd` for pandas. Shared functions live in `utils/` so every notebook uses the same version.
- **`vader_wrapper` / `textblob_wrapper`** are the **exact names from TM07**. A "wrapper" is a small function around the tool's own function: give it one text and it returns one score; give it a list of lines and it returns the mean.
- **`lines_of`** is **our** name. It splits a lyric into its non-empty lines; in TM07 the same job is done by `sent_tokenizer.tokenize`, which splits a review into sentences.
- **Column names** follow TM07: `mean_line_polarity_vader` (TM07: `mean_sentence_polarity_vader`) and `content_polarity_textblob`.
- **Fixed genre order** (`Genre_Order`): the same order in every table and plot, so they're easy to compare, with misc last because it's mostly poems and books. The colours are looked up by name, so they don't depend on the order.

### Questions they may ask, with answers

**Why VADER and TextBlob?**
Both are from class (TM07), and both are fast enough to score 135k songs on a laptop.

**Why VADER as the main score, and not TextBlob?** *(they will almost certainly ask)*
1. **Negations written as contractions.** Lyrics are full of "don't", "can't", "ain't". TextBlob misses them: "I don't love you" is **+0.50** in TextBlob (positive!) but **-0.52** in VADER. With a plain "not" both are right ("I am not happy": VADER -0.46, TextBlob -0.40), so don't say TextBlob ignores negation in general.
2. **It was built for short, informal text** (social media), which is closer to lyrics than the texts TextBlob's word list comes from.
3. **It has a published cut-off** for the labels (±0.05, see "Why the ±0.05 cut-off?" below). TextBlob has none.
4. **It suits the line-by-line scoring.** TM07 scores each sentence with VADER and averages them; we do the same with lines.

Why we still use TextBlob: see "Why compare VADER and TextBlob?" below.

**Why not a transformer or a trained model?**
To train a model we would need songs labelled with their true sentiment, and we have none. A pre-trained transformer wasn't covered in class and is too slow for 135k songs on a CPU. NRC (emotions) was considered, but it wasn't in class either.

**Why didn't you remove stopwords or lemmatize before the sentiment?**
The stopword list contains "not", "no", "don't", "very" and "but", which flip or strengthen the sentiment. "I am not happy" is -0.46 in VADER, but +0.57 once the stopwords are removed. TM07 says to keep the text close to the original. Neutral words like "the" score 0 anyway, so keeping them changes nothing.

**Why the mean of the lines and not the whole song?**
See "How VADER works": the whole song saturates at ±0.99. The mean is also what TM07's `vader_wrapper` computes (`np.mean`).

**Why lines and not sentences?**
TM07 splits text with `sent_tokenizer`, which looks for full stops. Lyrics have almost none, so a whole verse would become one "sentence". The line is the natural unit of a song.

**Why the ±0.05 cut-off? What did the professor use?**
In class, TM07 never splits documents into positive, neutral and negative. It keeps the compound number and compares it with the star ratings, and it warns that compound "is neither a star rating nor a measure of confidence". The only cut-off in class is 0, used to colour single words in the Macbeth word cloud, and TM07 says this is "not a validated document classification threshold". So we used the cut-off recommended by VADER's authors (Hutto & Gilbert, 2014), and we also show the raw scores (boxplot and means), as TM07 does.

**Why compare VADER and TextBlob?**
1. **We have no correct answers.** In TM07 the reviews had star ratings to check the scores against; lyrics have no "true sentiment". Agreement between two independent tools, plus reading the cases where they disagree, is the only check we have.
2. **It shows the conclusion doesn't depend on one tool.** TextBlob gives the same genre order as VADER (rap lowest, rb and country highest).
3. **They make different mistakes.** TextBlob misses contractions like "don't" (see above); VADER adds words up, so long texts push it to the extremes.
4. TM07 does this comparison itself, with the same code.

**r = 0.49 is low. Can you trust the scores?**
They agree partly. The scatter plot shows why: most songs are close to 0, where a small difference can flip the sign. The songs with clearer sentiment follow the line. Where they disagree most, VADER is right: those 3 songs are about sexual predators, dead men and evil, and TextBlob calls them positive. And the genre conclusions are the same with both tools.

**Doesn't VADER misread rap slang?**
Partly, and we measured it instead of guessing. We counted the words around each slang word in all rap lyrics (bigrams):
- **"bad"** is "bad bitch(es)", a compliment, in 2,306 of its 13,209 uses (17%).
- **"ill"** is followed by a verb in at least 352 of its 2,275 uses (15%), so it's "I'll" without the apostrophe.
- **"sick"** ("sick of") and **"killer"** ("a killer", "serial killer") are mostly literal, so VADER is right about them.
- For **"fire"** and **"savage"** the neighbouring words don't show the meaning, so we don't claim anything about them.

All six words together are only 0.16% of the words in rap, so they can't explain rap's place, and TextBlob also puts rap last.

**Why not fix VADER's dictionary for rap slang?**
We would have to decide by hand which uses are praise. The counts show that most words are mixed (literal and praise), so changing their score would introduce new errors. We report it as a limitation instead.

**Why did you drop subjectivity?**
In TM07 it's only looked at on one example, never stored. In our first run it was about 0.5 in every genre, so it didn't separate the genres.

**Why grouped bars and not a stacked 100% bar?**
The question is "which sentiment is predominant?". With grouped bars you look for the tallest bar in each genre, and the same label is easy to compare across genres. In a stacked bar the middle part (neutral) has no common baseline. The table under the plot shows the exact percentages.

**Rap and rock: which sentiment is predominant?**
Careful: in both, **neutral** is the largest group (39% and 38%). What's true is that they are the only genres with more negative than positive songs: rap clearly (38% vs 23%), rock barely (33% vs 29%).

**Why only decades from the 1960s, and at least 100 songs?**
Before 1960 there are only about 1,400 songs. A mean over a handful of songs is unreliable, so a genre is only shown in a decade where it has at least 100 songs. 100 is a round minimum, not a magic number. That's why the plot shows the number of songs underneath, as TM07 asks ("so a sparse month is not mistaken for strong evidence of a trend").

**Why `log_views` and not views?**
Views are extremely skewed: the median is about 90 and the top song has 3.6 million. A correlation on raw views would be driven by a few huge songs. The log (created in notebook 02 with `log1p`) evens that out.

**The p-values are tiny. Isn't the effect significant?**
With 55,000 pop songs, even a meaningless effect gets a tiny p-value. What matters is r: every correlation is below 0.1, so sentiment barely relates to popularity. The p-value says the effect probably isn't zero; r says it's tiny.

**Why is misc left out of b) and c)?**
Most of its texts are poems and books (Genius "misc"), not songs. It's shown in a) for completeness but not compared with the songs.

**Why use only the train set?**
The questions are about genres and the test set has no genre column.

**Why does VADER use NLTK's lexicon and not TM07's `vader_lexicon_dump.txt`?**
We checked: both have the same 7,502 words with the same scores. It's the same dictionary.

**Repeated lines (a chorus written out 4 times) count 4 times. Is that a problem?** *(answer to agree as a group)*
Suggested answer: the score reflects the song as it's sung, and a repeated chorus is heard several times, so it weighs more. Choruses marked only as "(x2)" are not expanded (the mark is removed in notebook 02), so those count once. This wasn't tested, so say it honestly if asked.

### Numbers to know by heart
| What | Number |
|:--|:--|
| Songs used (train) | 134,667 |
| VADER vs TextBlob agreement | r = 0.49 |
| Half of the songs have a VADER score between | -0.06 and 0.08 |
| Rap: negative / neutral / positive | 38% / 39% / 23% |
| Rock | 33% / 38% / 29% |
| rb, country | about 15% negative, 50–52% positive |
| Pop | 20% negative, 43% positive |
| Rock goes below 0 | from the 2000s |
| rb peak | 1980s (0.14), then the biggest drop (to 0.05) |
| Pop songs in the 1960s vs 2010s | 955 vs 24,366 |
| Sentiment vs log_views, all genres | r = 0.036 (every genre below 0.1) |
| Median views, pop (positive vs negative) | 127 vs 83 |
| Slang words' share of rap words | 0.16% |

### Limitations (say them before they ask)
- VADER and TextBlob were built for reviews and tweets, not lyrics.
- VADER misreads some rap words ("bad bitch", "ill" written for "I'll"), but they are rare.
- The two tools agree only partly (r = 0.49).
- The early decades have few songs.
- Views also depend on how long a song has been online.
- There's no ground truth, so we can't compute an accuracy for the sentiment.

---

## Notebook 01: Data exploration
*To fill in.*

## Notebook 02: Preprocessing
*To fill in. First entry below.*

### The section-header cleaning (Afonso's fix, 17 Dec)
**What it does:** removes Genius section marks, which are not sung, from the lyrics:
- **Whole header lines:** `[Verse 2: Lil Wayne]`, `(Hook x2)`, `Chorus:`.
- **Marks inside a line:** `repeat chorus`, `(Chorus)`, `chorus:`, `hook x2`.

**Why:** notebook 03 showed "repeat chorus" among the top words for pop, so these marks were getting through and being counted as lyrics.

**How it's built:** like TM02's `extraneous_cleaner`, with one named pattern per problem, joined with `"|"` and applied with `re.sub`. The flags `IGNORECASE` and `MULTILINE` are used in TM07.

**The part that goes beyond class: the lookahead `(?=...)`.** A section word (verse, chorus, hook, bridge, intro, outro…) only counts as a header when something header-like comes **after** it: a number (`Verse 1`), `x2`, a colon (`Chorus:`), a Roman numeral, "repeat" or "to fade". The lookahead checks what follows without removing it. That's why the sung line "Bridge over troubled water" stays: "over" isn't header-like.

*To prepare later: walk through `header_pattern` and `mark_pattern` in `utils/preprocessing.py` line by line.*

## Notebook 03: Genre classification
*To fill in.*
