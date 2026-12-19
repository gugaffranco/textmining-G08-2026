# Data quality notes: `train.csv`

Notes from exploring `datasets/train.csv` (134,967 rows; columns `title, tag, artist, year, views, features, lyrics, id`).
The goal is to decide **what to clean, what to drop and what to leave alone** before modelling.

> **Main takeaway:** the labels are noisy but *mostly* fine. Fewer than 1% of songs look clearly mislabelled.
> The bigger problems are formatting artifacts, non-lyric pages and genres that genuinely overlap (pop and rock).
> Don't over-clean: `test.csv` comes from the same source and has the same quirks.

> **Where each point was used** is written in a *Used in* note under each point (sections 0 to 4.3).
> Points that no notebook uses were removed from this file.

---

## 0. Quick facts

| | |
|---|---|
| Rows | 134,967 train / 33,742 test |
| Missing values | only 2 in `title` |
| Exact duplicate rows | 0 |

*Used in:* 01 section 4 (initial inspection). The 2 rows without a title are kept, since we classify from the lyrics.

**Class balance** (very unbalanced; use macro-F1 and/or class weights):

| tag | share |
|---|---|
| pop | 41.3% |
| rap | 28.6% |
| rock | 18.8% |
| rb | 4.6% |
| misc | 4.2% |
| country | 2.6% |

*Used in:* 01 section 5.1 (genre distribution). In 03, the models are chosen by macro-F1 (stratified 3-fold CV) and Logistic Regression uses `class_weight="balanced"` (03 sections 2, 3 and 5).

**Lyric length (words) per genre.** Length on its own is a strong signal:

| tag | median | mean | max |
|---|---|---|---|
| rap | 415 | 437 | 9,831 |
| rb | 291 | 309 | 2,293 |
| misc | 258 | **974** | 18,221 |
| country | 217 | 232 | 7,092 |
| pop | 205 | 227 | 3,775 |
| rock | 188 | 202 | 2,246 |

*Used in:* 01 section 5.6 (lyric length by genre). No row is dropped because of its length, since long texts are rap battles and books (misc).

---

## 1. Mislabelled songs (rap tagged as another genre, and the reverse)

We checked this by **artist majority**. For artists with 5 or more songs where at least 80% share one tag, we looked at the songs that don't follow the majority.
There are **1,242 of them (0.9% of train)**. About half are pop and rock swapped, and 290 are songs by mostly rap artists tagged as something else, most of them pop.
There are also some clear non-songs tagged rap, like Darwin's *Chapter 2: Variation Under Nature* and Thoreau's *The Bean-Field*.

These are only *candidates*, not confirmed errors (a rap artist can have a real rb song), so **we don't remove or relabel them**. The test set comes from the same source and has the same noise.

*Used in:* 01 section 5.12 (the artist majority cell after the split artists plot) and 01 section 5.6 (Darwin and Thoreau tagged rap). No rows are removed in 02.

---

## 2. Genre is assigned per artist, not per song

- **6,575 artists** have songs under more than one tag (31,814 songs).
- Well-known artists are split almost in half:

| artist | split |
|---|---|
| Elvis Presley | country 23 / rock 13 / pop 5 |
| Taylor Swift | country 13 / pop 9 / misc 2 |
| The Cure | pop 14 / rock 13 |
| Billy Joel | pop 12 / rock 11 |
| Prince | pop 13 / rock 7 / rb 5 |
| Aretha Franklin | rb 15 / pop 7 / rock 2 |
| Tory Lanez | rap 16 / rb 7 |

- **Pop and rock are the noisiest pair.** This is real genre overlap, not a cleaning issue. Expect pop, rock, rb and country to score worse than rap and misc.

*Used in:* 01 section 5.12 (split artists plot; 01 shows 6,568 artists because it leaves out the Genius translation accounts) and 01 section 5.11 (pop is very close to rock, country and rb in vocabulary). Also in the 03 Wrapping up (rb and country are the hardest genres).

---

## 3. Non-lyric content

### 3.1 `misc` is basically "not a song"
The top `misc` artists are writers and institutions, not musicians:

> Emily Dickinson (74), Abraham Lincoln (59), Holy Bible (KJV) (50), Charles Dickens (48), William Shakespeare (48), Thomas Hardy, Leo Tolstoy, Walt Whitman, Mark Twain, Nietzsche, Karl Marx, The SCP Foundation…

**➡ Keep it.** The label is consistent ("not music"), and the test set almost surely has the same kind of rows. Deleting them would make our test predictions worse.

*Used in:* 01 sections 5.4 and 5.6 (old years and very long texts are almost only misc). No misc row is removed in 02.

### 3.2 Translations
**606 rows** come from Genius translation accounts instead of the real artist:

| account | rows |
|---|---|
| Genius English Translations | 555 |
| Genius Traductions Françaises | 21 |
| Genius Romanizations | 13 |
| Genius Brasil Traduções | 9 |
| others | 8 |

These are real songs (pop 321, rap 192, rock 57, rb 35), but the text is a translation and the `artist` field is wrong.

*Used in:* 01 section 5.9 (data quality summary). 02 section 6 keeps them with the flag `is_translation`, and 03 section 4.2 trains the baseline with and without them (same macro-F1), so they stay.

### 3.3 Empty or broken lyrics
- Two texts have no lyrics at all: *Activated part 1 - Origins of a Rap Acrobat* (`This page has been moved to here...`) and *Alison Ritz … Minimum Wage Debate Project* (just a link).
- **154 lyrics contain URLs.** Remove them with a regex.
- Some short entries are mostly instrumental markers, e.g.
  `"[Instrumental]\n\n[Instrumental buildup]\n*inaudible high-pitched voice*\n[Beat Drop]\nInsane inflame"`.

*Used in:* 01 section 5.9. In 02, `lyrics_cleaner` (section 3) removes the URLs, the `[...]` markers and the `*...*` sound effects. The instrumental songs are **not removed**, only their markers (the example above becomes "Insane inflame"). `drop_bad_rows` (02 section 5) then drops the texts with no words left, which is only 1 row (Alison Ritz).

### 3.4 Not in English
The dataset is English. Texts with few English stopwords are mostly lists, tables or credits, not songs in other languages.

*Used in:* 01 section 5.14 (language of the lyrics, 134,960 of 134,967 train texts detected as English) and 5.9. Nothing is removed.

---

## 4. Duplicates and test-set overlap

There are **343 rows with exactly the same lyrics as another row** (165 groups; 178 rows are "extra copies").
They fall into three types.

*Used in:* 01 section 4 and 5.9 (duplicate lyrics). All three types are handled by `drop_bad_rows` in 02 section 5, in this order: placeholders, no words, conflicting tags, duplicates. It compares the **cleaned** lyrics in lower case, so it finds a few more copies than the raw counts below (80 conflicting rows and 211 duplicates; 300 rows removed in total).

### 4.1 Placeholder text: DROP (8 rows in train, 4 in test)
This isn't really a duplicate problem: it's **fake lyrics that Genius shows when the real lyrics are missing**:

> *"Tell us that you would like to have the lyrics of this song. Then we'll make it our highest priority"*

| title | artist | tag |
|---|---|---|
| If I Only Had Time | Jason Donovan | pop |
| Camber Sands | Fatboy Slim | pop |
| Life At Sea | Wiley | pop |
| … (8 in total, all pop) | | |

Drop them from train. The 4 in test can't be dropped, but there's no text to learn from anyway; predicting `pop` (the majority class) for them is fine.

*Used in:* 02 section 5 (dropped from train, and the 4 test rows get the flag `is_placeholder`). 03 section 7 predicts pop for them.

### 4.2 Same text, different tags: 13 groups (26 rows)
Almost all are **the same song in two versions** (live, acoustic, first/second pressing, cover), labelled differently:

| title | artist | tag |
|---|---|---|
| Fingertips Part 1 First Pressing | Stevie Wonder | pop |
| Fingertips Part 1 Second Pressing | Stevie Wonder | rb |
| Honey Honey | Feist | rock |
| Honey Honey BBC session | Feist | pop |
| Wrong | Evergrey | rock |
| Wrong live unplugged | Evergrey | pop |

Almost every case is pop against rock/rb, which is the same overlap as in section 2.
**➡ Drop all of them.** It's so few that it doesn't matter, and we avoid guessing which tag is right.

*Used in:* 02 section 5 (`drop_bad_rows`, step "same lyrics, different tags", 80 rows after cleaning).

### 4.3 Same text, same tag: 152 groups (317 rows)
These are harmless for the labels, but they are **copies**: remixes, radio edits, instrumentals or the same poem posted by two users.

| group | tag |
|---|---|
| "Switch It Off" / "Switch It Off - Radio Edit" (Redlight) | pop |
| "Virtual Friend" / "Virtual Friend Acoustic Version" (Armin van Buuren) | pop |
| MLK's *"I Have a Dream"* speech (3 copies) | misc |

**➡ Keep one copy per group.**
**Why this matters:** with cross-validation, one copy can land in the training fold and the other in the validation fold.
The model then "predicts" a text it already saw, and the validation score comes out too optimistic.

*Used in:* 02 section 5 (`drop_bad_rows`, step "duplicates", 211 rows). We keep the copy with the most views.

### 4.4 Overlap with test
- **90 train rows** have lyrics that appear word for word in `test.csv` (pop 64, misc 17, rock 6, country 2, rap 1).
- Nothing to remove here; just be aware of it.

*Used in:* 01 section 5.2 (train vs test). We only report the number and don't use it to tune anything.

**Order of operations** (as in `drop_bad_rows`, 02 section 5): (1) drop placeholders, (2) drop lyrics with no words left, (3) drop conflicting groups, (4) drop duplicates, keeping the copy with the most views.

---

## 5. Formatting: section headers

Genius lyrics often contain markers like `[Verse 1: Artist]`, `[Hook]`, `[Chorus]`, `[Intro]`, `*inaudible*`, `(x2)`.
How often a song has them depends heavily on the genre:

| tag | has `[Verse]`/`[Chorus]`… |
|---|---|
| rap | 65% |
| rb | 60% |
| country | 50% |
| rock | 36% |
| pop | 29% |
| misc | 8% |

If we keep them, the model learns *"has brackets → rap/rb"*, which describes how Genius users format pages, not the lyrics.
They also include artist names (`[Verse 2: Lil Wayne]`), which leaks information about the artist.
**➡ Remove them during preprocessing.**

*Used in:* 01 section 5.8 (section markers). 02 section 3 (`lyrics_cleaner`) removes the headers, the marks inside a line, `(x2)` and the `*...*` sound effects. 02 section 6 keeps the flag `has_section_markers`, and 02 section 4 splits the sections **before** cleaning.

---

## 5b. Rap battles: KEEP them (as rap)

Real battle content comes from leagues and channels like URLtv, King of the Dot and Epic Rap Battles of History.
Most of them are already tagged rap (the 2 URLtv battles tagged misc are *"Calicoe vs. Aye Verb"* and *"Murda Mook vs. Tay Roc"*).

**Why keep them:**
- The label is already consistent (rap).
- Battles are rap: rhymes, slang, insults, wordplay. They teach the model real rap vocabulary.
- **The test set has battles too.** If we delete them from train, the model has never seen one and could guess misc for them.
- They are long, but rap songs in general are already the longest genre.

*Used in:* 01 section 5.6 (10 of the 15 longest rap texts are battles, kept as rap). No row is removed or relabelled.

---

## 5c. Book words ("chapter", "act", "poem"…): DON'T remove them

The question was whether to delete words that show a text is a book, like *chapter*.
**No: these words are useful signal, not noise.**

| word | rows in train (title / lyrics) | rows in test (title / lyrics) | tags of the train rows whose lyrics contain it |
|---|---|---|---|
| `Chap.` | 567 / 10 | **158** / 5 | misc 9, rap 1 |
| `chapter` | 191 / 676 | 43 / 145 | misc 250, **rap 242**, pop 110, rock 56 |
| `poem` | 46 / 303 | 12 / 66 | misc 110, rap 106 |
| `scene` | 167 / 3,032 | 47 / 869 | rap 1,555, pop 708 |

**Why keep them:**
1. **`misc` = "not a song" is a real class we have to predict.** The test set has the same books: 158 test titles contain `Chap.`.
   Words like *chapter* are exactly what lets the model recognise misc. Removing them makes misc harder to predict, and misc is one of our better classes (F1 0.59 in notebook 03).
2. **They aren't only book words.** *"chapter"* appears in 242 rap lyrics (*"new chapter in my life"*) and *"scene"* mostly in rap.
   A manual word list would remove real lyric words too.
3. TF-IDF already gives these words the right weight. Rare, class-specific words get high IDF, so we don't need to decide by hand.

*Rule of thumb: remove something only if it's (a) formatting rather than content, or (b) wouldn't be available or the same in test.*

*Used in:* 02 section 3, "Kept" table (book words row). 01 section 5.10 shows misc is recognised by book language.

---

## 6. `year` and `views`

- **45 rows have `year = 1`**, plus other impossible values such as 3, 4, 6, 14, 17, 22, 69 and 210. These are missing values written as a placeholder; the lyrics are fine.
- **Old years can be real**: Darwin (1859), Thoreau (1854) and Shakespeare (1590s) are all `misc` and correctly dated.
- It's better to set impossible years to `NaN` and keep the row, since we classify from the lyrics anyway.
- `views` is very skewed (median 89, mean 3,413, max 3.6M). Use `log1p(views)` if we use it.

*Used in:* 01 sections 4, 5.3 and 5.5. 02 section 6 sets years **before 1500** to `NaN` (the rows are kept) and adds `log_views`, used in notebook 04 for question c.

---

## 7. Recommended cleaning plan

| step | action | why | done? |
|---|---|---|---|
| 1 | Drop the empty, URL-only or placeholder lyrics | no content | Yes, 02 section 5 (only 1 row had no words left) |
| 2 | Remove URLs inside lyrics | noise | Yes, `lyrics_cleaner`, 02 section 3 |
| 3 | Drop the 8 "Tell us that you would like to have the lyrics…" placeholders; drop the conflicting-tag groups; then keep one copy of each duplicate (see §4) | fake text, contradictory labels, CV leakage | Yes, `drop_bad_rows`, 02 section 5 (duplicates compared on the cleaned lyrics, keeping the most viewed copy) |
| 4 | Remove `[Verse]`/`[Chorus]`/`*…*` markers | formatting habit, leaks artist names | Yes, 02 section 3 |
| 5 | Set impossible years to `NaN` instead of dropping the rows | keeps good lyrics | Yes, years below 1500, 02 section 6 |
| 6 | **Keep `misc`** non-song texts | consistent class, also in test | Yes |
| 7 | Decide on translations (keep, or test dropping them) | trade-off | Yes, kept with a flag (02 section 6). 03 section 4.2 gives the same score with and without them |
| 8 | **Don't mass-relabel** with a model | relabelling with a model is circular; test has the same noise | Partly. Nothing is relabelled or dropped. The noise is measured with the artist majority check in 01 section 5.12 instead |
| 9 | Use class weights and macro-F1 | strong class imbalance | Yes, notebook 03 |
| 10 | In the report, describe the label noise (rap tagged pop, split artists) | explains the weaker pop/rock/rb/country scores | In the notebooks (01 section 5.12, 03 Wrapping up). Still to write in the report |

---

### Old baseline (not comparable with notebook 03)
An earlier exploratory run (TF-IDF 1–2-grams + logistic regression, 5-fold CV on all of train, 300k features) reported **macro-F1 ≈ 0.55 / accuracy ≈ 0.65**.
Its script is not in the repo, so we can't reproduce it exactly.

When we rerun that setup on the raw lyrics (19 Dec), we get **0.46** without class weights and **0.52** with balanced class weights, so the 0.55 doesn't reproduce.
Removing the section markers alone (which carry artist names, see §5) lowers it to **0.50**. Part of the old score came from that leakage, so the two numbers can't be compared directly.
Our reference is the 3-fold CV of notebook 03 (macro-F1 0.51).
