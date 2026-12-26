# twin-pt

[![CI](https://github.com/Kurdeus/twin-pt/actions/workflows/ci.yml/badge.svg)](https://github.com/Kurdeus/twin-pt/actions/workflows/ci.yml)

A command-line tool that predicts the score **you** would give an anime, learned from your own AniList list.

## Features
- OAuth2 login; the session is reused between runs.
- Predicts one anime, with a genre and tag breakdown.
- Ranks anime you have not watched (100 by default) using search filters.

## Setup
Requires Python 3.10+, an AniList account with at least 20 scored anime, and an
[AniList API client](https://anilist.co/settings/developer) with redirect URL `http://localhost:8000/callback`.

```bash
git clone https://github.com/Kurdeus/twin-pt.git
cd twin-pt
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env           # then add your client ID and secret
```

## Usage
```bash
python main.py                      # predict the default anime
python main.py --id 21519           # predict a specific anime
python main.py --search             # rank 100 unseen anime
python main.py --search --genre Drama --year 2024 --min-score 70 --count 150
python main.py --sync               # re-download your list and retrain
python main.py --logout
```

| Option | Meaning |
|---|---|
| `--count N` | Number of results, 1–500 |
| `--query TEXT` | Title search |
| `--genre`, `--tag` | Repeatable filters |
| `--year`, `--season`, `--format` | Release filters |
| `--min-score N` | Minimum AniList average |
| `--sort` | `popularity`, `score`, `trending`, `newest`: which anime are collected |
| `--order` | `predicted` (default) or `source`: how they are listed |

Anime on your Planning list count as unseen. Adult titles are excluded from search.

## How it works
1. Downloads your whole list to `anime_data.json`. Only entries with a score are used for training.
2. Learns the difference between your score and the AniList average from genres, tags, studios,
   format, source, popularity, length, year and your scores for related seasons.
3. Compares Ridge, SVR and Random Forest with 10-fold cross-validation and blends the best three.

Training prints the model error (MAE) next to the error of always guessing your mean score.
If the two are close, treat rankings with caution. The reported MAE is slightly optimistic,
because the same folds are used to choose the models.

## Project structure
```
main.py            entry point
app/cli.py         arguments and orchestration
app/auth/          OAuth2 login and session
app/api/           AniList client and queries
app/ml/            features, training, prediction
app/display/       console output
app/config/        settings and constants
tests/             unit tests
```

## Development
```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

## Security
`.env`, `session.pickle`, `anime_data.json` and `anime_model.joblib` are gitignored; never commit or share them.
`session.pickle` and the model file are loaded with pickle, so only use files created on your own machine.
If a secret leaks, revoke access at <https://anilist.co/settings/apps> and rotate your client secret.

## Author
[Shahabadin on AniList](https://anilist.co/user/Shahabadin/)

## License
MIT, see [LICENSE](LICENSE).
