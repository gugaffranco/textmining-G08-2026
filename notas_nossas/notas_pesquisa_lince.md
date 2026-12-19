# Search made by Afonso

## Search on how can i start implementing the project

### 1. Data collection and preprocessing

The pipeline should start with the **1. data collection and preprocessing**, where we can find in the first two notebook how to text clean the data! Some exemples are:

- Convert all text to lowercase
- Remove ponctuation, special characters and numbers
- Strip out common stopwords
- Aplly tokenization and lemmatiation.

### 2. Feature Extraction & Vectorization

To turn words into numbers that models can interpret, use one of these approaches:

- **Traditional Bag-of-Words / TF-IDF:** Measures word frequency relative to how often it appears across all songs.
- **Static Word Embeddings:** Word2Vec or GloVe (e.g., Stanford GloVe vectors) to capture semantic meaning.

---

## Sites de projetos

- [Music lyrics analysis (Medium)](https://medium.com/@alexwbell/music-lyrics-analysis-using-natural-language-processing-to-create-a-lyrics-based-music-recommender-43e35896a4de)
- No site abaixo tem bons exemplos de documentação: [arxiv.org/html/2407.21068v1](https://arxiv.org/html/2407.21068v1)
- Um projeto do github mas não gostei muito: [josch14/song-genre-classification-with-lyrics](https://github.com/josch14/song-genre-classification-with-lyrics)

---

## Materiais das aulas

| Material | Onde está | Para que serve no projeto |
|---|---|---|
| **TM01 — Setup + RegEx** | Na raiz da pasta | Expressões regulares para limpar etiquetas e padrões nas letras. |
| **TM02 — Text Preprocessing** | `TM02_Text_Preprocessing` | Preparação do texto: tokenização e tratamento das palavras. |
| **TM03 — Feature Extraction** | `TM03-Solved` | **BoW e TF-IDF:** transformar letras em variáveis numéricas. |
| **TM04 — Visualisation / Co-occurrence** | `TM04-Visualisation-Co-occurrence_solved` | Explorar palavras e bigrams, visualizar vocabulário e coocorrências. |
| **TM05 — Word Embeddings** | `TM-05-Word_Embeddings` | Word2Vec, GloVe e Doc2Vec, caso queiram comparar representações. |
| **TM06 — Metrics** | `TM06-Metrics-main` | Avaliação dos resultados; selecionar as métricas adequadas à classificação. |
| **TM07 — Sentiment Analysis** | `TM07-Sentiment_Analysis_solved_2` | **VADER e TextBlob**, com comparação entre texto completo e frases. |
| **TM08 — Spam Filtering** | `TM08-Spam_Filtering_(Binary_Topic_Classification)_unsolved` | **A base mais direta para a classificação:** representações, Naive Bayes, validação e prevenção de fuga de informação. |

---

## TF-IDF: o que é (aula TM03 - Feature Extraction)

O **TF-IDF** dá a cada palavra de um texto um peso que diz quão importante ela é **nesse texto**.

**1. TF (Term Frequency):** quantas vezes a palavra aparece no texto.
- Se uma letra diz "baby" 20 vezes e "car" 1 vez, o TF de *baby* é muito maior.
- Problema: palavras como *love*, *know*, *like* aparecem muito em quase todas as músicas, por isso um TF alto nelas não diz nada de especial.

**2. IDF (Inverse Document Frequency):** quão rara é a palavra no conjunto de todos os textos.
- Palavra que aparece em quase todas as músicas (*love*) → IDF **baixo**
- Palavra que aparece em poucas músicas (*whiskey*, *thou*) → IDF **alto**

**3. TF-IDF = TF × IDF:** o peso é alto quando a palavra aparece muito **nesta** música e pouco nas **outras**.

| Palavra numa letra de country | TF | IDF | TF-IDF |
|---|---|---|---|
| *love* (aparece em quase tudo) | alto | baixo | médio |
| *whiskey* (rara no dataset) | alto | alto | **alto** |
| *the* (stopword) | removida antes | - | - |

Ou seja, o TF-IDF destaca as palavras que **caracterizam** um texto, não só as mais frequentes.

### Como usamos na EDA (`utils/EDA.py`)
1. `TfidfVectorizer` calcula o TF-IDF de cada uma das ~135 mil músicas → tabela com uma linha por música, uma coluna por palavra e o peso em cada célula (`tfidf_per_song`).
2. **Secção 5.10 (palavras distintivas):** para cada género fazemos a **média do TF-IDF das suas músicas menos a média das músicas dos outros géneros** (`distinctive_scores`). Ex.: *thou* tem peso alto no misc e quase zero no resto → aparece grande na word cloud do misc.
3. **Secção 5.11 (semelhança entre géneros):** comparamos o TF-IDF médio de cada género com a **semelhança do cosseno** (aula TM11). Se dois géneros dão peso às mesmas palavras, a semelhança é perto de 1 (ex.: pop e rock = 0.97).

### Porque é importante para o resto do projeto
O TF-IDF é também uma forma de **transformar as letras em números para o modelo de classificação** (parte *Text Representation*). Nas aulas TM03 e TM08 o professor compara-o com o **BoW** (só contagens) e com o **Doc2Vec**.

> **Nota:** na aula TM09 o professor junta todas as letras de cada género num só documento e aplica TF-IDF. Testámos isso, mas com só 6 documentos todos os géneros ficam com as mesmas palavras no topo (*love, know, just, like*), por isso usamos o TF-IDF por música e depois a média por género.

---

## Sentiment analysis

### Cuidados próprios das letras de músicas

- **O preprocessamento tem de ser diferente do da classificação.** O VADER precisa das maiúsculas, da pontuação e de palavras como *not*. Se tirarmos stopwords e pusermos tudo em minúsculas, o sentimento fica errado. A TM07 cria precisamente uma coluna própria "sem remover pistas de sentimento". Teremos portanto duas versões do texto: uma para classificar e outra para o sentimento.
- **As letras não têm frases com ponto final, têm versos (linhas).** A unidade natural para pontuar "frase a frase" é cada linha da letra. É uma adaptação nossa da aula, e fica bem no relatório.
- **O refrão repetido conta várias vezes.** Um refrão positivo repetido 6 vezes puxa a média para cima. É preciso decidir se isso é correto (a música repete mesmo aquilo) ou se se contam só linhas únicas.
- **Os palavrões do rap.** O VADER vai dar sentimento negativo a muitas letras de rap por causa dos palavrões, mesmo quando a música é de festa ou de "bragging". É uma limitação a discutir.
- **Não há "resposta certa".** Na TM07 o professor comparou com as estrelas das reviews; nós não temos isso. Podemos validar comparando o VADER com o TextBlob (se concordam) e lendo à mão algumas letras com a pontuação mais alta e mais baixa.
- **Textos não ingleses** (e o misc, que são livros): o VADER só funciona bem em inglês.
