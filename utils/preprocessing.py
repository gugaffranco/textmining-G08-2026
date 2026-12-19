#Preprocessing and model functions, each NB imports them if they are needed

import html
import re
import unicodedata

import nltk
import numpy as np
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from textblob import TextBlob


# Text cleaning steps (they are shared by genre and sentiment)

# A section header is a whole line, anything in square brackets like ([Verse 2: Lil Wayne], [Interlude])
# a section name in brackets ((Hook x2), {Chorus}), or a section name alone or followed by a symbol, a number,
# "repeat" or "to fade" (Chorus:, Verse 1: Jay-Z, Verse Two). So the sung "Bridge over troubled water" stays
header_name = r"(?:pre|post)?[- ]?(?:verse|chorus|hook|refrain|bridge|intro|outro)\b"
after_name = (r"(?=\s*$"  # Chorus
              r"|[^\S\n]*(?:\d|x ?\d|[^\w\s',])"  # Verse 1, Hook x2, Chorus (x2)
              r"|[^\n:]*:"  # Chorus:, Verse One: Nas
              r"|\s+(?:one|two|three|four|[ivx]+)\s*(?:[^\w\s',]|$)"  # Verse Two, Verse II
              r"|\s+(?:repeat|(?:to|till?|until|'til) (?:fade|end)))")  # Chorus repeat, Chorus to fade
header_end = r"[^\n\]\)\}]{0,40}[\]\)\}]?\s*:?\s*$"
header_pattern = (r"^\s*\[[^\]\n]+\]\s*:?\s*$"
                  r"|^\s*[\[\(\{]\s*" + header_name + header_end +
                  r"|^\s*" + header_name + after_name + header_end)


def lyrics_cleaner(raw_text):
    """Light cleaning. Removes only what is not sung. Keeps upper case, punctuation, 
    negations and line breaks, because VADER uses them."""
    if not isinstance(raw_text, str):
        return ""

    # Patterns
    section_pattern = r"\[[^\]\n]*\]"                 # [Verse 2: Lil Wayne], [Chorus], [?]  (5.8)
    repeat_pattern = r"\((?:x\s?\d+|\d+\s?x)\)|\sx\d+[ \t]*$"  # (x2), (2x), x2 at the end of a line  (5.8)
    section_name = r"(?:(?:pre|post)[- ]*)?(?:chorus|hook|refrain|verse|bridge|intro|outro)"
    mark_pattern = (r"\(?\brepeat (?:the )?" + section_name + r"s?\b(?: ?\d?x ?\d?)?\)?"    # repeat chorus, (Repeat Hook 2x)
                    r"|\(" + section_name + r" ?\d*\)"                                      # (chorus), (Verse 1)
                    r"|\(?\b" + section_name + r" ?(?:x ?\d+|\d+ ?x)\b\)?"                  # chorus x2, (hook 2x)
                    r"|\b" + section_name + r" ?\d* ?:")                                     # chorus:, verse 1:
    sound_pattern = r"(?<![\w*])\*[^*\n]{1,40}\*(?![\w*])"  # *gunshot*, *phone rings*, but not sh*t or f**k  (5.9)
    url_pattern = r"https?://\S+|www\.\S+"           # (5.9)
    html_pattern = r"<[^>\n]*>"                      # <br>  (5.9)

    clean_text = unicodedata.normalize("NFKC", raw_text)  # special spaces and fancy letters -> normal
    clean_text = html.unescape(clean_text)                # &amp; -> &
    clean_text = re.sub("[‘’`]", "'", clean_text)         # curly apostrophes: don't stays one word (5.13)
    clean_text = re.sub("[“”]", '"', clean_text)          # curly quotes
    clean_text = clean_text.replace("\u200b", "")         # invisible zero-width space
    clean_text = clean_text.replace("е", "e")        # Cyrillic e that looks like a Latin e (5.14)

    clean_text = re.sub(header_pattern, " ", clean_text, flags=re.IGNORECASE | re.MULTILINE)
    clean_text = re.sub(section_pattern + "|" + repeat_pattern, " ", clean_text, flags=re.IGNORECASE | re.MULTILINE)
    clean_text = re.sub(mark_pattern, " ", clean_text, flags=re.IGNORECASE)  # marks in the middle of a line (5.8)
    clean_text = re.sub(sound_pattern + "|" + url_pattern + "|" + html_pattern, " ", clean_text)

    clean_text = re.sub(r"[ \t]+", " ", clean_text)       # repeated spaces -> one space
    clean_text = re.sub(r" ?\n ?", "\n", clean_text)      # spaces at the start/end of a line
    clean_text = re.sub(r"\n{3,}", "\n\n", clean_text)    # at most one empty line between stanzas
    return clean_text.strip()


# Song sections, from the raw lyrics (the sections table of notebook 02)

def section_type(header):
    """Groups the header names into chorus, verse or other. Only the name before ":" counts,
    so [Chorus: Elvis Presley] is a chorus. Pre-chorus and post-chorus are other."""
    name = header.lower().strip(" \t\n[](){}:")
    name = name.split(":")[0].strip()
    if name.startswith(("pre", "post")):
        return "other"
    if name.startswith(("chorus", "hook", "refrain")):
        return "chorus"
    if name.startswith("verse"):
        return "verse"
    return "other"


def split_sections(raw_text):
    # splits a lyric at its header lines and returns a list of (section_type, clean text).
    if not isinstance(raw_text, str):
        return []
    # re.split with a group returns [text before, header 1, text 1, header 2, text 2, ...]
    parts = re.split("(" + header_pattern + ")", raw_text, flags=re.IGNORECASE | re.MULTILINE)
    sections = []
    for header, text in zip(parts[1::2], parts[2::2]):
        text = lyrics_cleaner(text)
        if text:
            sections.append((section_type(header), text))
    return sections


def sections_table(df):
    #one row per section: id, tag, year, views, section_type, text.
    rows = []
    for song in df.itertuples(index=False):
        for kind, text in split_sections(song.lyrics):
            rows.append({"id": song.id, "tag": song.tag, "year": song.year, "views": song.views,
                         "section_type": kind, "text": text})
    return pd.DataFrame(rows)


# Rows removed from train (the test set is never filtered)

def drop_bad_rows(df, clean_col="lyrics_clean"):
    """Removes, in this order: placeholders -> empty -> conflicting tags -> duplicates.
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


# NB3: lemmatization and stemming tests

nltk.download(["wordnet", "omw-1.4", "punkt_tab"], quiet=True)
wordnet_lem = WordNetLemmatizer()
porterstemmer = PorterStemmer()


def lemmatize_all(token):
    """Lemmatizes the token as a noun, verb, adjective, adverb and satellite adjective, one after the other."""
    arg_list = ["n", "v", "a", "r", "s"]
    for arg_1 in arg_list:
        token = wordnet_lem.lemmatize(token, arg_1)
    return token


def lemmatize_text(text):
    """Only for the lemmatization test: word_tokenize, lower case and lemmatize_all."""
    return " ".join(lemmatize_all(item.lower()) for item in word_tokenize(text))


def stem_text(text):
    """Only for the stemming test: word_tokenize, lower case and PorterStemmer."""
    tokens = [item.lower() for item in word_tokenize(text)]
    return " ".join([porterstemmer.stem(item) for item in tokens])


# NB4: VADER and TextBlob scores (a lyric line plays the role of a sentence)

nltk.download("vader_lexicon", quiet=True)
vader = SentimentIntensityAnalyzer()


def lines_of(text):
    #cuts the lyrics into lines and drop empty lines
    return [line for line in text.split("\n") if line.strip()]


def vader_wrapper(user_review):
    #VADER scores each sentence and then averages to give the final result
    if isinstance(user_review, list):
        scores = [vader.polarity_scores(sentence)["compound"] for sentence in user_review]
        return float(np.mean(scores)) if scores else np.nan
    return vader.polarity_scores(user_review)["compound"]


def textblob_wrapper(user_review):
    #TextBlob scores the whole text at once
    if isinstance(user_review, list):
        scores = [TextBlob(sentence).sentiment.polarity for sentence in user_review]
        return float(np.mean(scores)) if scores else np.nan
    return TextBlob(user_review).sentiment.polarity
