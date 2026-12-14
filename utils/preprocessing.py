"""
Preprocessing functions. The notebook 02 only calls them, and notebooks 03 and 04
import them with:  from utils import preprocessing as pp

The cleaning follows the extraneous_cleaner of the classes: one regex pattern per
problem found in the EDA, applied with re.sub.
"""
import html
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer


# Text cleaning (shared by genre and sentiment)

# A section header is a whole line: [Verse 2: Lil Wayne], (Hook x2), {Chorus}, Chorus:, Verse 1: Jay-Z  (5.8)
header_pattern = (r"(?im)^\s*[\[\(\{]?\s*(?:pre-?|post-?)?(?:verse|chorus|hook|refrain|bridge|intro|outro)"
                  r"\b[^\n\]\)\}]{0,40}[\]\)\}]?\s*:?\s*$")

def sound_effect_token(match):
    """*gunshot* -> soundeffect_gunshot, *phone rings* -> soundeffect_phone_rings.
    Sound effects are a genre signal (2/3 of the songs with them are rap), so we keep them
    as one word. *chorus* and *hook* are section markers, so they are removed."""
    words = match.group(1).lower()
    if words in ("chorus", "hook", "verse", "bridge", "intro", "outro", "instrumental"):
        return " "
    return " soundeffect_" + words.replace(" ", "_") + " "


def lyrics_cleaner(raw_text):
    """Light cleaning of one lyric. Removes only what is not sung (EDA 5.8, 5.9, 5.13, 5.14).
    Keeps upper case, punctuation, negations and line breaks, because VADER uses them."""
    if not isinstance(raw_text, str):
        return ""

    #patterns
    section_pattern = r"\[[^\]\n]*\]"                 # [Verse 2: Lil Wayne], [Chorus], [?]  (5.8)
    repeat_pattern = r"\((?:x\s?\d+|\d+\s?x)\)|\sx\d+[ \t]*$"  # (x2), (2x), x2 at the end of a line  (5.8)
    sound_pattern = r"(?<![\w*])\*([a-z]+(?: [a-z]+)?)\*(?![\w*])"  # *gunshot*, *phone rings*, but not sh*t or f**k  (5.9)
    url_pattern = r"https?://\S+|www\.\S+"           # (5.9)
    html_pattern = r"<[^>\n]*>"                      # <br>  (5.9)

    clean_text = unicodedata.normalize("NFKC", raw_text)  # special spaces and fancy letters -> normal
    clean_text = html.unescape(clean_text)                # &amp; -> &
    clean_text = re.sub("[‘’`]", "'", clean_text)         # curly apostrophes: don't stays one word (5.13)
    clean_text = re.sub("[“”]", '"', clean_text)          # curly quotes
    clean_text = clean_text.replace("\u200b", "")         # invisible zero-width space
    clean_text = clean_text.replace("е", "e")        # Cyrillic e that looks like a Latin e (5.14)

    clean_text = re.sub(header_pattern, " ", clean_text)
    clean_text = re.sub(section_pattern + "|" + repeat_pattern, " ", clean_text, flags=re.IGNORECASE | re.MULTILINE)
    clean_text = re.sub(sound_pattern, sound_effect_token, clean_text, flags=re.IGNORECASE)
    clean_text = re.sub(url_pattern + "|" + html_pattern, " ", clean_text)

    clean_text = re.sub(r"[ \t]+", " ", clean_text)       # repeated spaces -> one space
    clean_text = re.sub(r" ?\n ?", "\n", clean_text)      # spaces at the start/end of a line
    clean_text = re.sub(r"\n{3,}", "\n\n", clean_text)    # at most one empty line between stanzas
    return clean_text.strip()


# Song sections (chorus vs verse), from the RAW lyrics

def section_type(header):
    """Groups the header names: Hook and Refrain are a chorus."""
    header = header.lower()
    if "pre" in header:
        return "other"                     # pre-chorus is neither a chorus nor a verse
    if "chorus" in header or "hook" in header or "refrain" in header:
        return "chorus"
    if "verse" in header:
        return "verse"
    return "other"


def split_sections(raw_text):
    """Splits a lyric at its header lines. Returns a list of (section_type, clean text)."""
    if not isinstance(raw_text, str):
        return []
    # re.split with a group returns [text before, header 1, text 1, header 2, text 2, ...]
    parts = re.split("(" + header_pattern[5:] + ")", raw_text, flags=re.IGNORECASE | re.MULTILINE)
    sections = []
    for header, text in zip(parts[1::2], parts[2::2]):
        text = lyrics_cleaner(text)
        if text:
            sections.append((section_type(header), text))
    return sections


def sections_table(df):
    """One row per section: id, tag, year, views, section_type, text."""
    rows = []
    for song in df.itertuples(index=False):
        for kind, text in split_sections(song.lyrics):
            rows.append({"id": song.id, "tag": song.tag, "year": song.year, "views": song.views,
                         "section_type": kind, "text": text})
    return pd.DataFrame(rows)


# Rows removed from train (the test set is never filtered)

def drop_bad_rows(df, clean_col="lyrics_clean"):
    """Order from data_quality_train.md: placeholders -> empty -> conflicting tags -> duplicates.
    Returns the clean df and a table with how many rows each step removed."""
    report = {"before": len(df)}

    placeholder = "Tell us that you would like to have the lyrics"           # 5.9
    df = df[~df["lyrics"].str.contains(placeholder, regex=False)]
    report["placeholders"] = report["before"] - len(df)

    n = len(df)
    df = df[df[clean_col].str.count(r"[a-zA-Z]+") > 0]                       # no words left
    report["no lyrics"] = n - len(df)

    n = len(df)
    key = df[clean_col].str.lower().str.split().str.join(" ")               # same text, any spacing
    tags_per_text = df.groupby(key)["tag"].transform("nunique")
    df = df[tags_per_text == 1]                                             # can't know which tag is right
    report["same lyrics, different tags"] = n - len(df)

    n = len(df)
    df = (df.assign(key=key)
            .sort_values("views", ascending=False)                          # keep the most viewed copy
            .drop_duplicates("key")
            .drop(columns="key")
            .sort_index())
    report["duplicates"] = n - len(df)

    report["after"] = len(df)
    return df, pd.Series(report, name="rows")


# Genre branch: text representation

def make_vectorizer(kind="tfidf", ngram_range=(1, 1), stop_words=None, min_df=2):
    """BoW or TF-IDF. Lower case is done here, so lyrics_clean keeps its capitals for VADER.
    The token pattern keeps don't, ain't and y'all as one word.
    Fit it inside a Pipeline, so each CV fold learns its own vocabulary."""
    params = dict(lowercase=True, token_pattern=r"(?u)\b\w+(?:'\w+)*\b",
                  ngram_range=ngram_range, stop_words=stop_words, min_df=min_df)
    if kind == "bow":
        return CountVectorizer(**params)
    return TfidfVectorizer(sublinear_tf=True, **params)


def lemmatize_text(text):
    """Only for the lemmatization ablation. WordNet lemmatizer, as in the classes."""
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize
    lemmatizer = WordNetLemmatizer()
    return " ".join(lemmatizer.lemmatize(word) for word in word_tokenize(text.lower()))


# Sentiment branch (same functions as in TM07, the lyric line plays the role of the sentence)

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob

nltk.download("vader_lexicon", quiet=True)
vader = SentimentIntensityAnalyzer()


def lines_of(text):
    """The non-empty lines of a lyric (in TM07 these were the sentences of a review)."""
    return [line for line in text.split("\n") if line.strip()]


def vader_wrapper(user_review):
    """As in TM07: a list gives the mean compound of its lines, a string the compound of the whole text."""
    if isinstance(user_review, list):
        scores = [vader.polarity_scores(sentence)["compound"] for sentence in user_review]
        return float(np.mean(scores)) if scores else np.nan
    return vader.polarity_scores(user_review)["compound"]


def textblob_wrapper(user_review):
    """As in TM07: a list gives the mean polarity of its lines, a string the polarity of the whole text."""
    if isinstance(user_review, list):
        scores = [TextBlob(sentence).sentiment.polarity for sentence in user_review]
        return float(np.mean(scores)) if scores else np.nan
    return TextBlob(user_review).sentiment.polarity
