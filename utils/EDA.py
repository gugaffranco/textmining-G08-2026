"""
The notebook only calls these functions, so it stays short and readable.
"""
import re
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from wordcloud import WordCloud
from nltk.corpus import stopwords


# Settings used in every plot

# Genres ordered from most to least frequent, each one with a fixed colour
Genre_Order = ["pop", "rap", "rock", "rb", "misc", "country"]
Genre_Colors = {
    "pop":"#2a78d6",
    "rap": "#eb6834",
    "rock": "#1baf7a",
    "rb": "#eda100",
    "misc": "#e87ba4", 
    "country": "#008300",
}
Genre_Palete = [Genre_Colors[g] for g in Genre_Order]
MainColor = "#2a78d6"
SecondColor = "#eb6834"

Seed = 39  # same seed as in the classes, so the word clouds always have the same layout

# Year intervals. All the years are kept as they are, even the very old ones
# (the test set can also have texts from those times)
Year_bins = [-np.inf, 1500, 1900, 2000, np.inf]
Year_labels = ["1-1499", "1500-1899", "1900-1999", "2000-today"]

# Regular expressions
URL = r"https?://\S+|www\.\S+"
Section = r"\[\s*(?:verse|chorus|hook|intro|outro|bridge|pre-chorus|refrain|interlude)"
Performer = r"\[[^\]]*:[^\]]+\]"       # [Verse 2: Lil Wayne]
Word = r"(?u)\b[a-z][a-z']+\b"

# Contractions are not in sklearn's stopword list, so we add them
Contractions = {"i'm", "you're", "it's", "don't", "i'll", "we're", "i've", "there's", "you've",
                "that's", "can't", "won't", "didn't", "i'd", "you'll", "we'll", "they're", "let's",
                "isn't", "doesn't", "wasn't", "what's", "he's", "she's", "we've", "you'd",
                "couldn't", "wouldn't"}
EDA_stopwords = list(ENGLISH_STOP_WORDS | Contractions)


def set_plot_style():
    """Same look for all the plots."""
    sns.set_theme(style="whitegrid")
    plt.rcParams["axes.titleweight"] = "bold" 
    plt.rcParams["axes.spines.top"] = False #just to eleminate the line that is delimitating the graph from the top
    plt.rcParams["axes.spines.right"] = False


# Extra columns used in the EDA
# (no cleaning here: the EDA looks at the raw data, the cleaning is done in preprocessing)

def add_eda_columns(df):
    """Returns a copy of df with descriptive columns: number of words, log of views
    and the year interval (decade) of each song."""
    eda = df.copy()
    eda["word_count"] = eda["lyrics"].str.split().str.len()
    eda["log_views"] = np.log1p(eda["views"])
    eda["year_interval"] = pd.cut(eda["year"], bins=Year_bins, labels=Year_labels, right=False)
    return eda


# 5.1 Genre distribution

def plot_genre_distribution(df):
    counts = df["tag"].value_counts().reindex(Genre_Order)
    shares = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(Genre_Order, counts, color=Genre_Palete)
    ax.bar_label(bars, labels=[f"{n:,} ({p:.1f}%)" for n, p in zip(counts, shares)], padding=3) 
    ax.invert_yaxis() # biggest genre on top
    ax.set_xlim(0, counts.max() * 1.25) #to fit
    ax.set_xlabel("Number of songs")
    ax.set_title("Genre distribution in the training set")
    plt.tight_layout()
    plt.show()

    print(f"Imbalance ratio (largest / smallest class): {counts.max() / counts.min():.1f}x")
    # Like in class TM08: the accuracy of a model that always predicts the biggest class
    print(f"Always-{counts.idxmax()} accuracy: {counts.max() / counts.sum():.3f}")


# 5.2 Train vs test

def plot_train_vs_test(train, test):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Histograms like in class TM08. stat="density" so train and test can be compared
    # even though train is 4x bigger; element="step" draws only the outline, so both are visible

    # Lyric length (log scale because of the very long texts)
    sns.histplot(train["word_count"], ax=axes[0], bins=40, log_scale=True, stat="density",
                 element="step", fill=False, color=MainColor, label="train")
    sns.histplot(test["word_count"], ax=axes[0], bins=40, log_scale=True, stat="density",
                 element="step", fill=False, color=SecondColor, label="test")
    axes[0].set(title="Lyric length", xlabel="Words per lyric (log scale)", ylabel="Density")
    axes[0].legend()

    # Release year (only 1950-2024 so the plot is readable)
    train_years = train.loc[train["year"].between(1950, 2024), "year"]
    test_years = test.loc[test["year"].between(1950, 2024), "year"]
    sns.histplot(train_years, ax=axes[1], binwidth=1, stat="density",
                 element="step", fill=False, color=MainColor, label="train")
    sns.histplot(test_years, ax=axes[1], binwidth=1, stat="density",
                 element="step", fill=False, color=SecondColor, label="test")
    axes[1].set(title="Release year", xlabel="Release year (1950-2024)", ylabel="Density")
    axes[1].legend()

    fig.suptitle("Train vs test: do both sets come from the same distribution?", fontweight="bold")
    plt.tight_layout()
    plt.show()


def train_test_summary(train, test):
    """Small table comparing train and test."""
    def summary(df):
        return {
            "rows": len(df),
            "median words": df["word_count"].median(),
            "median year": df["year"].median(),
            "oldest year": df["year"].min(),
            "median log1p(views)": df["log_views"].median(),
        }
    return pd.DataFrame({"train": summary(train), "test": summary(test)}).round(2)


# 5.3 Release year

def plot_release_year(df):
    print(f"Years go from {df['year'].min():.0f} to {df['year'].max():.0f} "
          f"(songs per interval in section 5.4)")
    print(f"Share of songs with year = 2015: {(df['year'] == 2015).mean() * 100:.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Songs per year, with 2015 in a different colour
    years = df.loc[df["year"].between(1960, 2024), "year"].astype(int)
    per_year = years.value_counts().sort_index()
    colors = [SecondColor if y == 2015 else MainColor for y in per_year.index]
    axes[0].bar(per_year.index, per_year.values, color=colors)
    axes[0].set_xlabel("Release year")
    axes[0].set_ylabel("Number of songs")
    axes[0].set_title("Songs per year (1960-2024), 2015 in orange")

    # Year by genre
    sns.boxplot(data=df[df["year"] >= 1950], x="year", y="tag", hue="tag", legend=False,
                order=Genre_Order, palette=Genre_Colors, fliersize=1, ax=axes[1])
    axes[1].set_xlabel("Release year (>= 1950)")
    axes[1].set_ylabel("")
    axes[1].set_title("Release year by genre")

    plt.tight_layout()
    plt.show()


# 5.4 Genres over time (year intervals)

def plot_genres_over_time(df):
    """Number of songs per year interval and the share of each genre inside each interval."""
    counts = pd.crosstab(df["year_interval"], df["tag"])
    counts = counts.reindex(index=Year_labels, columns=Genre_Order, fill_value=0)  # show every interval
    shares = (counts.div(counts.sum(axis=1), axis=0) * 100).fillna(0)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 2]})

    # How many songs there are in each interval (with the number on top, the old intervals are small)
    total = counts.sum(axis=1)
    bars = axes[0].bar(total.index.astype(str), total.values, color=MainColor)
    axes[0].bar_label(bars, labels=[f"{n:,}" for n in total.values])
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Number of songs")
    axes[0].set_title("Songs per interval")
    axes[0].tick_params(axis="x", rotation=45)

    # Which genres are in each interval (each bar adds up to 100%)
    shares.plot(kind="bar", stacked=True, color=Genre_Palete, width=0.8, ax=axes[1])
    axes[1].set_xlabel("")
    axes[1].set_ylabel("% of the songs in the interval")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Genre share per interval")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend(title="", bbox_to_anchor=(1.01, 1), loc="upper left")

    plt.tight_layout()
    plt.show()

    return shares.round(1)


# 5.5 / 5.6 / 5.7 Boxplots by genre (views, length, lexical richness)

def plot_by_genre(df, column, ylabel, title, log_scale=False):
    """Boxplot of one numeric column for each genre."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.boxplot(data=df, x="tag", y=column, hue="tag", legend=False, order=Genre_Order, palette=Genre_Colors,
                fliersize=1, ax=ax)
    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def median_by_genre(df, column):
    """Median of a column for each genre, as a one-row table."""
    return df.groupby("tag")[column].median().reindex(Genre_Order).to_frame(f"median {column}").T


def show_longest_lyrics(df, genre, n=15):
    """The n longest lyrics of one genre (to see what the very long texts are)."""
    genre_df = df[df["tag"] == genre]
    return genre_df[["title", "artist", "views", "word_count"]].sort_values(
        "word_count", ascending=False
    ).head(n)


def add_lexical_richness(df):
    """Type-token ratio = unique words / total words (low value = repetitive lyric)."""
    tokens = df["lyrics"].fillna("").str.lower().str.findall(r"[a-z']+")
    df["n_tokens"] = tokens.str.len()
    df["ttr"] = tokens.apply(lambda t: len(set(t)) / len(t) if len(t) > 0 else np.nan)
    return df


def lexical_richness_table(df):
    # The TTR goes down when texts get longer, so we also compare songs of similar length
    similar_length = df[df["n_tokens"].between(150, 300)]
    table = pd.DataFrame({
        "median TTR (all)": df.groupby("tag")["ttr"].median(),
        "median TTR (150-300 words)": similar_length.groupby("tag")["ttr"].median(),
    })
    return table.reindex(Genre_Order).round(3).T


# 5.8 Section markers []

def plot_section_markers(df):
    has_section = df["lyrics"].str.contains(Section, case=False, regex=True)
    share = (has_section.groupby(df["tag"]).mean() * 100).reindex(Genre_Order)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(Genre_Order, share, color=Genre_Palete)
    ax.bar_label(bars, fmt="%.0f%%")
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of songs with section markers")
    ax.set_title("Songs containing [Verse] / [Chorus] / [Hook] ... markers, by genre")
    plt.tight_layout()
    plt.show()

    n_performer = df["lyrics"].str.contains(Performer, regex=True).sum()
    print("Songs whose markers name a performer, e.g. [Verse 1: Artist]:", n_performer)


# 5.9 Data quality

def english_stopword_share(text):
    """Share of the words that are English stopwords (low value = probably not English)."""
    words = re.findall(r"[a-z']+", text.lower())
    if len(words) == 0:
        return 0
    return np.mean([w in ENGLISH_STOP_WORDS for w in words])


def data_quality_issues(df):
    """Number of rows with each problem, grouped in three types of problem."""
    tags_per_lyric = df.groupby("lyrics")["tag"].transform("nunique")
    english_share = df["lyrics"].fillna("").apply(english_stopword_share)
    translation_accounts = r"^Genius .*(?:Transl|Tradu|Romaniz|Übersetz)"
    placeholder = "Tell us that you would like to have the lyrics"

    issues = [
        ("Integrity", "Duplicate lyrics (extra copies)", df["lyrics"].duplicated().sum()),
        ("Integrity", "Rows in same-lyrics groups with conflicting tags", (tags_per_lyric > 1).sum()),
        ("Integrity", "Very short lyrics (< 18 words)", (df["word_count"] < 18).sum()),
        ("Integrity", "Missing title", df["title"].isna().sum()),
        ("Extra content", "Placeholder text (\"Tell us that you would like...\")",
            df["lyrics"].str.contains(placeholder, regex=False).sum()),
        ("Extra content", "Lyrics containing URLs", df["lyrics"].str.contains(URL, regex=True).sum()),
        ("Language", "Genius translation accounts", df["artist"].str.contains(translation_accounts, regex=True).sum()),
        ("Language", "Few English stopwords (< 10%, see 5.14)", (english_share < 0.10).sum()),
    ]
    return pd.DataFrame(issues, columns=["type", "issue", "rows"])


Issue_Colors = {"Integrity": MainColor, "Extra content": SecondColor, "Language": "#1baf7a"}


def plot_data_quality(issues, n_rows):
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [Issue_Colors[t] for t in issues["type"]]
    bars = ax.barh(issues["issue"], issues["rows"], color=colors)
    ax.bar_label(bars, labels=[f"{v:,} ({v / n_rows * 100:.2f}%)" for v in issues["rows"]], padding=3)
    ax.invert_yaxis()  # first issue on top
    ax.set_xlim(0, issues["rows"].max() * 1.3)

    # One legend entry per type of problem
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in Issue_Colors.values()]
    ax.legend(handles, Issue_Colors.keys(), loc="upper right")

    ax.set_xlabel("Rows affected in train")
    ax.set_title(f"Data-quality issues in train (n = {n_rows:,})")
    plt.tight_layout()
    plt.show()


def minor_checks(df):
    """Other checks we did. They affect (almost) no rows, so they are not in the plot."""
    lyrics = df["lyrics"].fillna("")
    letters = lyrics.str.count(r"[A-Za-z]")
    characters = lyrics.str.count(r"\S")  # every character that is not a space

    checks = {
        "Missing lyrics": df["lyrics"].isna().sum(),
        "Empty lyrics": (lyrics.str.strip() == "").sum(),
        "HTML tags": lyrics.str.contains(r"<[a-zA-Z/][^>]*>", regex=True).sum(),
        "Emojis and symbols": lyrics.str.contains("[\U0001F300-\U0001FAFF\u2600-\u27BF]", regex=True).sum(),
        "Mostly symbols or numbers (< 50% letters)": (letters / characters.clip(lower=1) < 0.5).sum(),
    }
    return pd.Series(checks).to_frame("rows")



# 5.10 / 5.11 TF-IDF of the lyrics (used for the distinctive words and the similarity)

def tfidf_per_song(df):
    """TF-IDF matrix of the raw lyrics, one row per song (like in the classes).
    min_df=20: only words that appear in at least 20 songs."""
    vectorizer = TfidfVectorizer(stop_words=EDA_stopwords, min_df=20, token_pattern=Word)
    X = vectorizer.fit_transform(df["lyrics"].fillna(""))
    return X, vectorizer.get_feature_names_out()


def mean_tfidf(X, rows):
    """Average TF-IDF vector of the selected songs."""
    return np.asarray(X[rows].mean(axis=0)).ravel()


def distinctive_scores(X, words, df, genre):
    """Mean TF-IDF of the genre minus mean TF-IDF of all the other genres.
    A high score means the word is much more important in this genre than in the rest."""
    in_genre = (df["tag"] == genre).values
    return pd.Series(mean_tfidf(X, in_genre) - mean_tfidf(X, ~in_genre), index=words)


# 5.10 Most distinctive words per genre

def plot_distinctive_wordclouds(X, words, df, max_words=60):
    """One word cloud per genre (like in class TM09). The size of each word is its
    distinctive score, so the big words are the most typical of the genre."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for genre, ax in zip(Genre_Order, axes.flat):
        scores = distinctive_scores(X, words, df, genre)
        frequencies = scores[scores > 0].to_dict()  # only the words more important in this genre
        wc = WordCloud(background_color="white", max_words=max_words, width=500, height=400,
                       random_state=Seed, color_func=lambda *args, **kwargs: Genre_Colors[genre])
        ax.imshow(wc.generate_from_frequencies(frequencies), interpolation="bilinear")
        ax.set_title(genre)
        ax.axis("off")
    fig.suptitle("Most distinctive words per genre (word size = TF-IDF of the genre minus the others)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_distinctive_words(X, words, df, top_n=15):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for genre, ax in zip(Genre_Order, axes.flat):
        top_words = distinctive_scores(X, words, df, genre).sort_values().tail(top_n)
        ax.barh(top_words.index, top_words.values, color=Genre_Colors[genre])
        ax.set_title(genre)
        ax.set_xlabel("mean TF-IDF (genre - others)")
    fig.suptitle("Most distinctive words per genre (raw lyrics, stopwords removed)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


# 5.11 Vocabulary similarity between genres

def plot_genre_similarity(X, df):
    # Average TF-IDF vector of each genre, then cosine similarity between them (like in class TM11)
    mean_vectors = [mean_tfidf(X, (df["tag"] == g).values) for g in Genre_Order]
    sim = pd.DataFrame(cosine_similarity(mean_vectors), index=Genre_Order, columns=Genre_Order)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(sim, annot=True, fmt=".2f", cmap="Blues", vmin=0.6, vmax=1, square=True,
                cbar_kws={"label": "Cosine similarity"}, ax=ax)
    ax.set_title("Vocabulary similarity between genres\n(cosine similarity of mean TF-IDF vectors)")
    plt.tight_layout()
    plt.show()


# 5.12 Artists split across genres

def plot_split_artists(df, min_songs=15, n_artists=12):
    # Songs per artist and genre (Genius translation accounts are not real artists)
    real_artists = df[~df["artist"].str.startswith("Genius ")]
    artist_tags = pd.crosstab(real_artists["artist"], real_artists["tag"])[Genre_Order]

    multi = artist_tags[(artist_tags > 0).sum(axis=1) > 1]
    n_songs = multi.values.sum()
    print(f"Artists with songs under more than one tag: {len(multi):,} "
          f"({n_songs:,} songs, {n_songs / len(df) * 100:.1f}% of train)")

    # Most evenly split artists = the smallest share for their main genre
    big = multi[multi.sum(axis=1) >= min_songs]
    main_genre_share = big.max(axis=1) / big.sum(axis=1)
    top = big.loc[main_genre_share.sort_values().index[:n_artists]]
    top = top.loc[top.sum(axis=1).sort_values().index]   # longest bar on top

    ax = top.plot(kind="barh", stacked=True, color=Genre_Palete, figsize=(10, 6), width=0.7)
    ax.set_xlabel("Number of songs")
    ax.set_ylabel("")
    ax.set_title(f"{n_artists} most evenly split artists (>= {min_songs} songs each)")
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    plt.tight_layout()
    plt.show()


# 5.13 Co-occurrence of the distinctive words (like in class TM04)

# Only for this plot we also remove interjections, section markers and pieces of contractions
# written with ’ (I’ve -> ve). Pairs like "oh - oh" or "pre - chorus" say nothing about the themes.
Interjections = ["oh", "ooh", "yeah", "la", "na", "da", "uh", "ah", "hey", "whoa", "woah",
                 "yo", "ha", "mmm", "doo", "huh", "ay", "ayy", "eh"]
Markers = ["verse", "chorus", "hook", "intro", "outro", "bridge", "pre", "refrain", "interlude"]
Contraction_pieces = ["ve", "ll", "re"]
Cooc_stopwords = set(EDA_stopwords) | set(Interjections) | set(Markers) | set(Contraction_pieces)


def lyrics_to_lines(lyrics):
    """Splits the lyrics into lines (lyrics have no full stops, so a line is the 'sentence'
    of a song) and keeps only the words that are not stopwords. Returns one list of words per line."""
    lines = []
    for lyric in lyrics:
        for line in lyric.lower().split("\n"):
            words = [w for w in re.findall(Word, line) if w not in Cooc_stopwords]
            if len(words) >= 2:  # a line with one word has no pairs
                lines.append(words)
    return lines


def cooccurrence_matrix_window(lines, words, window_size=2):
    """Same idea as cooccurrence_matrix_window_generator from class TM04, but only for the
    given words (the matrix of the whole vocabulary would not fit in memory)."""
    co_occurrences = defaultdict(Counter)

    for line in lines:
        for i, word in enumerate(line):
            if word not in words:
                continue
            for j in range(max(0, i - window_size), min(len(line), i + window_size + 1)):
                if i != j and line[j] in words:
                    co_occurrences[word][line[j]] += 1

    co_matrix = pd.DataFrame(0, index=words, columns=words)
    for word1 in words:
        for word2 in words:
            if word1 != word2:
                co_matrix.loc[word1, word2] = co_occurrences[word1][word2]
    return co_matrix


def cooccurrence_network_generator(co_matrix, ax, color):
    """Draws a co-occurrence matrix as a weighted network (cooccurrence_network_generator from class TM04)."""
    graph = nx.Graph()

    # Add nodes for words and set their sizes based on frequency
    for word in co_matrix.columns:
        graph.add_node(word, size=co_matrix[word].sum())

    # Add weighted edges to the graph based on co-occurrence frequency
    for word1 in co_matrix.columns:
        for word2 in co_matrix.columns:
            if word1 != word2:
                graph.add_edge(word1, word2, weight=co_matrix.loc[word1, word2])

    # Generate positions for the nodes
    pos = nx.spring_layout(graph, k=0.5, seed=Seed)

    # Edge widths and node sizes. In class they were 0.1 * weight and 2 * size, but the counts
    # are very different between genres, so we divide by the biggest value of each genre
    max_weight = co_matrix.values.max()
    edge_weights = [6 * graph[u][v]["weight"] / max_weight for u, v in graph.edges()]
    max_size = co_matrix.sum().max()
    node_sizes = [1500 * data["size"] / max_size for _, data in graph.nodes(data=True)]

    # Create the network graph
    nx.draw_networkx_nodes(graph, pos, node_color=color, node_size=node_sizes, ax=ax)
    nx.draw_networkx_edges(graph, pos, edge_color="gray", width=edge_weights, ax=ax)
    nx.draw_networkx_labels(graph, pos, font_size=11, font_weight="bold", ax=ax)


def plot_cooccurrence_networks(X, words, df, n_words=20):
    """One network per genre. Nodes = the n_words most distinctive words of the genre (section 5.10)."""
    co_matrices = {}
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    for genre, ax in zip(Genre_Order, axes.flat):
        scores = distinctive_scores(X, words, df, genre)
        scores = scores[~scores.index.isin(Cooc_stopwords)]
        top_words = scores.sort_values().tail(n_words).index.tolist()

        lines = lyrics_to_lines(df.loc[df["tag"] == genre, "lyrics"].fillna(""))
        co_matrices[genre] = cooccurrence_matrix_window(lines, top_words)

        cooccurrence_network_generator(co_matrices[genre], ax, Genre_Colors[genre])
        ax.set_title(genre)
        ax.axis("off")

    fig.suptitle("Co-occurrence of the 20 most distinctive words per genre (window of 2 words)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()

    return co_matrices

    

# 5.14 Language of the lyrics

# NLTK has stopword lists for many languages (in class we used the English one). A text is
# written in the language whose stopwords cover the most of its words.
Languages = ["english", "spanish", "portuguese", "french", "german", "italian", "dutch",
             "swedish", "danish", "norwegian", "finnish", "romanian", "hungarian", "turkish",
             "indonesian"]
Language_stopwords = {language: set(stopwords.words(language)) for language in Languages}
Any_word = r"[^\W\d_]+"  # words in any alphabet (with é, ñ, ç, ...)

# Alphabets that are not Latin, so these songs are not in any of the languages above
Scripts = {
    "Korean": r"[가-힯]",
    "Japanese / Chinese": r"[぀-ヿ一-鿿]",
    "Cyrillic": r"[Ѐ-ӿ]",
    "Arabic": r"[؀-ۿ]",
}


def detect_language(lyrics):
    """Language whose stopwords are the biggest share of the different words of the lyric.
    Each word counts only once, otherwise a repeated sound like "come, come, come" (Italian) would decide the language of an English song."""
    words = set(re.findall(Any_word, lyrics.lower()))
    if len(words) == 0:
        return "unknown", 0
    shares = {}
    for language, language_words in Language_stopwords.items():
        shares[language] = len(words & language_words) / len(words)
    best = max(shares, key=shares.get)  # in a tie English wins, because it is the first
    return best, shares[best]


def non_latin_alphabet(lyrics, min_letters=20):
    """Non-Latin alphabet used in the lyric (if it has at least min_letters letters of it)
    and the share of the letters written in it."""
    n_letters = max(len(re.findall(r"[^\W\d_]", lyrics)), 1)
    counts = {script: len(re.findall(pattern, lyrics)) for script, pattern in Scripts.items()}
    script = max(counts, key=counts.get)
    if counts[script] < min_letters:
        return "Latin", 0
    return script, counts[script] / n_letters


def detect_languages(df, dataset):
    """One row per song with the detected language, its stopword share and the non-Latin alphabet."""
    languages = df["lyrics"].apply(detect_language).tolist()
    scripts = df["lyrics"].apply(non_latin_alphabet).tolist()
    return pd.DataFrame({
        "raw_lyrics": df["lyrics"].str[:60].values,
        "dataset": dataset,
        "detected_language": [language for language, share in languages],
        "stopword_share": [round(share, 2) for language, share in languages],
        "script": [script for script, share in scripts],
        "non_latin_share": [round(share, 2) for script, share in scripts],
    }, index=df["id"].values)


def language_counts(train_languages, test_languages):
    """Number of songs per detected language, in train and in test."""
    both = pd.concat([train_languages, test_languages])
    return pd.crosstab(both["detected_language"], both["dataset"]).sort_values("train", ascending=False)


def plot_non_latin(languages):
    """How much of each song with a non-Latin alphabet is really written in that alphabet."""
    non_latin = languages[languages["script"] != "Latin"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    counts = non_latin["script"].value_counts()
    bars = axes[0].bar(counts.index, counts.values, color=MainColor)
    axes[0].bar_label(bars)
    axes[0].set_ylabel("Songs")
    axes[0].set_title("Songs with a non-Latin alphabet")

    axes[1].hist(non_latin["non_latin_share"] * 100, bins=20, range=(0, 100), color=SecondColor)
    axes[1].axvline(50, color="gray", linestyle="--")
    axes[1].set_xlabel("% of the letters in the non-Latin alphabet")
    axes[1].set_ylabel("Songs")
    axes[1].set_title("How much of the song is in that alphabet")
    plt.tight_layout()
    plt.show()


# Cyrillic letter "е" (U+0435) looks exactly like the Latin "e", but for Python it is another letter
Cyrillic_e = "е"


def cyrillic_e_check(df, name):
    """Songs with a Cyrillic "е" inside Latin words (thе, mе), and the words where it appears."""
    mixed = df["lyrics"].str.contains(f"[a-zA-Z]{Cyrillic_e}|{Cyrillic_e}[a-zA-Z]", regex=True)
    examples = Counter(re.findall(rf"[a-zA-Z]*{Cyrillic_e}[a-zA-Z]*", " ".join(df.loc[mixed, "lyrics"])))
    print(f"{name}: {mixed.sum():,} songs ({mixed.mean() * 100:.1f}%) have a Cyrillic \"е\" inside Latin words, "
          f"median {df.loc[mixed, 'lyrics'].str.count(Cyrillic_e).median():.0f} per song, "
          f"median year {df.loc[mixed, 'year'].median():.0f}")
    print("   most common words with it:", [word for word, n in examples.most_common(10)])
