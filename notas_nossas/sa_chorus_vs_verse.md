# SA extra question: is the chorus's sentiment different from the verses'?

**Idea:** split each song's lyrics by its section tags (`[Chorus]`, `[Verse]`, ...), give each section a sentiment score, and compare chorus with verses within and across genres.

## How many songs have tags (`train.csv`, 134,967 songs)

**43,730 songs (32%)** have both a chorus tag and a verse tag.

| genre | have chorus and verse | songs |
|---|---|---|
| rb | 51.7% | 3,206 |
| rap | 45.9% | 17,724 |
| country | 42.1% | 1,459 |
| rock | 30.3% | 7,671 |
| pop | 24.0% | 13,387 |
| misc | 5.0% | 283 → **drop** |

- Chorus = `chorus`, `hook` or `refrain`; verse = `verse`. Text after `:` and trailing numbers are ignored (`[Verse 2: X]` counts as `verse`).

## Caveats

1. **Sample bias:** recent songs have more tags (2000s: 18%, 2010s: 35%, 2020s: 44%). Check that tagged and untagged songs have similar average sentiment, and report this as a limitation.
2. **Clean the tags:** there are `[?]` (4%), `[x2]`, `[Instrumental]`, `[Guitar Solo]`, etc. Keep only chorus, verse, pre-chorus, bridge, intro and outro; put the rest in "other".
3. **Catch variants** the first count missed: `[Verse One]`, `[Hook x2]`, `[Pre Chorus]`.
4. **Untagged songs:** leave them out. Splitting them by stanza is possible (78% have stanzas) but hard to justify.

## Next step

Write a function in `utils/preprocessing.py` that splits each song's lyrics into sections (one row per section). It also answers the brief's question about splitting song sections into separate columns.
