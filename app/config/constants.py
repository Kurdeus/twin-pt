"""
Static constants: API endpoints, GraphQL queries and local file paths.

IMPORTANT: this file must never contain personal credentials (cookies,
tokens, secrets). Authentication is handled via OAuth2 in
`app/auth/oauth.py` and persisted locally in `session.pickle`
(see `app/auth/session_manager.py`), which is gitignored.
"""

# ── AniList API ──────────────────────────────────────────────────────────
BASE_URL = "https://graphql.anilist.co"
ANILIST_AUTHORIZE_URL = "https://anilist.co/api/v2/oauth/authorize"
ANILIST_TOKEN_URL = "https://anilist.co/api/v2/oauth/token"

# ── OAuth callback server ────────────────────────────────────────────────
OAUTH_CALLBACK_PORT = 8000
OAUTH_CALLBACK_PATH = "/callback"
OAUTH_TIMEOUT_SECONDS = 300  # 5 minutes to complete login in the browser

# ── Local file paths ─────────────────────────────────────────────────────
DATA_PATH = "anime_data.json"
MODEL_PATH = "anime_model.pt"
SESSION_PATH = "session.pickle"

# ── Default request headers (no secrets - auth is added per-session) ────
DEFAULT_HEADERS = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/86.0.4240.75 Safari/537.36',
            'Content-Type': 'application/json',
            'accept': 'application/json',
            'Accept-Encoding': '*',
            'Connection': 'keep-alive'
        }

# ── GraphQL queries ───────────────────────────────────────────────────────
VIEWER_QUERY = """
query {
  Viewer {
    id
    name
  }
}
"""

MEDIA_QUERY = """
query ($id: Int) {
  Media(id: $id, type: ANIME) {
    id
    title { userPreferred }
    genres
    tags { name rank }
    averageScore
    popularity
    episodes
    format
    status
  }
}
"""

TRAIN_QUERY = """
query ($page: Int, $type: MediaType = ANIME, $onList: Boolean = true) {
  Page(page: $page, perPage: 50) {
    pageInfo {
      hasNextPage
    }
    media(type: $type, onList: $onList, sort: [POPULARITY_DESC, SCORE_DESC]) {
      id
      title {
        userPreferred
      }
      genres
      tags {
        name
        rank
      }
      mediaListEntry {
        status
        score
        repeat
      }
    }
  }
}
"""
