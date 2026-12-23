import html
import pickle
import random
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

IMG = "https://image.tmdb.org/t/p/"

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

st.html("""<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;600&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Big+Shoulders+Display:wght@800&display=swap');
.stApp {background: radial-gradient(ellipse at 50% -10%, #3d2350, #150F1C 55%);}
.stApp, .stApp p, .stApp button, .stApp input {font-family: 'Instrument Sans', sans-serif;}
.block-container {max-width: 1180px; padding-top: 3.5rem;}
.display, .hero h1 {font-family: 'Big Shoulders Display', Impact, sans-serif !important;
  font-weight: 800; line-height: .95; color: #F4EEF7;}
.bulbs {height: 12px; background: radial-gradient(circle, #FFB43A 3px, transparent 4px) 0 0/24px 12px;
  filter: drop-shadow(0 0 6px #FFB43A);}
.landing {text-align: center; padding: 48px 0 24px;}
.landing .display {font-size: clamp(3.2rem, 9vw, 7rem); margin: 20px 0;}
.hero {position: relative; min-height: 460px; display: flex; align-items: flex-end; overflow: hidden;
  border-radius: 20px; background: #231A2E center 20%/cover;}
.hero::before {content: ""; position: absolute; inset: 0; background:
  linear-gradient(90deg, #150F1C 8%, #150f1cbb 50%, #150f1c22),
  linear-gradient(0deg, #150F1C, transparent 60%);}
.hero-body {position: relative; display: flex; gap: 28px; align-items: flex-end; padding: 32px;}
.hero img {width: 200px; border-radius: 12px; box-shadow: 0 18px 50px #000b;}
.hero h1 {font-size: clamp(2.6rem, 7vw, 5.5rem); padding: 0; margin: 0 0 10px;}
.hero p {max-width: 62ch; margin: 8px 0 0;}
.meta {color: #FFB43A; font-weight: 600;}
.card {position: relative; aspect-ratio: 2/3; overflow: hidden; border-radius: 12px;
  background: #231A2E; box-shadow: 0 10px 24px #0007; transition: transform .25s;}
.card img {width: 100%; height: 100%; object-fit: cover;}
.over {position: absolute; inset: 0; padding: 14px; overflow: auto; opacity: 0;
  background: #150f1cee; font-size: .82rem; transition: opacity .25s;}
.card:hover, .card:focus {transform: translateY(-6px); outline: 2px solid #FFB43A;}
.card:hover .over, .card:focus .over {opacity: 1;}
.name {font-weight: 600; min-height: 3em; margin-top: 8px; line-height: 1.4;}
.brand {font-size: 2rem; color: #FFB43A;}
.sub {font-size: 2.4rem; margin: 24px 0 0;}
.stButton button {border-radius: 99px;}
.chip {display: inline-block; padding: 3px 12px; margin: 8px 6px 0 0; border: 1px solid #fff4; border-radius: 99px; font-size: .8rem;}
.badge {position: absolute; top: 8px; left: 8px; padding: 2px 8px; border-radius: 99px; background: #150f1cdd; color: #FFB43A; font-size: .8rem; font-weight: 600;}
.over {z-index: 2;}
.blank {height: 100%; display: grid; place-items: center; text-align: center; padding: 12px;}
.cast {display: flex; gap: 18px; overflow-x: auto; padding: 10px 0;}
.person {flex: 0 0 100px; text-align: center; font-size: .8rem;}
.person b, .person span {display: block;}
.person span {opacity: .65;}
.face {width: 88px; height: 88px; margin: 0 auto 6px; border-radius: 50%; background: center/cover; border: 2px solid #FFB43A;}
@media (max-width: 640px) {
  .hero img {display: none;}
  .hero-body {padding: 20px;}
  .st-key-grid [data-testid="stColumn"] {min-width: calc(50% - .6rem) !important; flex: 1 1 calc(50% - .6rem) !important;}
}
@media (prefers-reduced-motion: reduce) {.card, .over {transition: none;}}
</style>""")


@st.cache_resource(show_spinner="Loading movies...")
def load_model():
    with open("movie_dict.pkl", "rb") as f:
        movies = pd.DataFrame(pickle.load(f)).reset_index(drop=True)
    vectors = TfidfVectorizer(max_features=5000, stop_words="english").fit_transform(movies["tags"])
    repeat = movies.groupby("title").cumcount()
    labels = [t if n == 0 else f"{t} ({n + 1})" for t, n in zip(movies["title"], repeat)]
    return movies, vectors, labels


@st.cache_resource
def details_cache():
    return {}


def fetch_details(movie_id, api_key, cache):
    """Return TMDB details and videos, or {} on failure."""
    if movie_id not in cache:
        try:
            response = requests.get(
                f"https://api.themoviedb.org/3/movie/{movie_id}",
                params={"api_key": api_key, "append_to_response": "videos,credits"},
                timeout=8,
            )
            response.raise_for_status()
            cache[movie_id] = response.json()
        except (requests.RequestException, ValueError):
            return {}
    return cache[movie_id]


def choose(index):
    st.session_state.movie = index


def toggle(index):
    saved = st.session_state.saved
    if index in saved:
        saved.remove(index)
    else:
        saved.append(index)


def facts(info):
    parts = [(info.get("release_date") or "")[:4]]
    if info.get("vote_average"):
        parts.append(f"⭐ {info['vote_average']:.1f}")
    if info.get("runtime"):
        parts.append(f"{info['runtime']} min")
    return "&emsp;".join(p for p in parts if p)


def load_details(indices):
    cache = details_cache()
    with st.spinner("Rolling the reels..."), ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(
            lambda i: fetch_details(int(movies.at[i, "movie_id"]), API_KEY, cache), indices))


def poster_grid(indices, infos, action):
    with st.container(key="grid"):
        for start in range(0, len(indices), 5):
            for column, i, info in zip(st.columns(5), indices[start:start + 5], infos[start:start + 5]):
                title = html.escape(movies.at[i, "title"])
                art = (f'<img src="{IMG}w500{info["poster_path"]}" alt="{title}">'
                       if info.get("poster_path") else f'<div class="blank">{title}</div>')
                score = info.get("vote_average")
                badge = f'<span class="badge">⭐ {score:.1f}</span>' if score else ""
                overview = html.escape(info.get("overview") or "No overview available.")
                year = (info.get("release_date") or "")[:4]
                with column:
                    st.html(f'<div class="card" tabindex="0">{badge}{art}<div class="over">{overview}</div></div>'
                            f'<div class="name">{title}</div><div class="meta">{year}</div>')
                    with st.container(horizontal=True):
                        st.button(action, key=f"more_{i}", on_click=choose, args=(i,), width="stretch")
                        st.button("♥" if i in st.session_state.saved else "♡", key=f"save_{i}",
                                  on_click=toggle, args=(i,), help="Save to my list")


@st.dialog("Trailer", width="large")
def play(video_key):
    st.video(f"https://www.youtube.com/watch?v={video_key}")


try:
    API_KEY = st.secrets["TMDB_API_KEY"]
except (KeyError, FileNotFoundError):
    st.error("Add TMDB_API_KEY to .streamlit/secrets.toml or your app's Secrets settings.")
    st.stop()

movies, vectors, labels = load_model()
st.session_state.setdefault("saved", [])

st.html('<div class="display brand">Movie Recommender</div>')
search, surprise, mylist = st.columns([6, 1.3, 1.3], vertical_alignment="bottom")
search.selectbox("Search a movie you liked", range(len(movies)), index=None,
                 format_func=lambda i: labels[i], placeholder="Type a movie name", key="movie")
surprise.button("Surprise me", type="primary", width="stretch",
                on_click=lambda: choose(random.randrange(len(movies))))
with mylist.popover(f"My list ({len(st.session_state.saved)})", width="stretch"):
    if not st.session_state.saved:
        st.write("Save a film and it appears here.")
    for i in st.session_state.saved:
        st.button(labels[i], key=f"list_{i}", on_click=choose, args=(i,), width="stretch")
    if st.session_state.saved:
        st.download_button("Download list", "\n".join(labels[i] for i in st.session_state.saved),
                           "watchlist.txt")

selected = st.session_state.movie
CREDIT = "This product uses the TMDB API but is not endorsed or certified by TMDB."

if selected is None:
    st.html('<div class="landing"><div class="bulbs"></div>'
            '<div class="display">What did you watch last?</div><div class="bulbs"></div></div>')
    quick = ["Avatar", "Inception", "Interstellar", "The Dark Knight", "Spectre",
             "Titanic", "The Avengers", "Jurassic World", "Toy Story", "The Matrix"]
    found = [int(m[0]) for t in quick if len(m := movies.index[movies["title"] == t])]
    st.html('<h2 class="display sub">Start with a favourite</h2>')
    poster_grid(found, load_details(found), "Find similar")
    st.caption(CREDIT)
    st.stop()

top = st.container()
count = st.segmented_control("How many recommendations?", [5, 10, 15], default=5) or 5

scores = linear_kernel(vectors[selected], vectors).ravel()
scores[selected] = -1
picks = scores.argsort()[::-1][:count].tolist()
results = load_details([selected, *picks])
main, others = results[0], results[1:]

with top:
    backdrop = main.get("backdrop_path")
    style = f"background-image:url({IMG}w1280{backdrop})" if backdrop else ""
    poster = f'<img src="{IMG}w342{main["poster_path"]}" alt="">' if main.get("poster_path") else ""
    genres = "".join(f'<span class="chip">{html.escape(g["name"])}</span>' for g in main.get("genres", []))
    st.html(f'<div class="hero" style="{style}"><div class="hero-body">{poster}<div>'
            f'<h1>{html.escape(movies.at[selected, "title"])}</h1>'
            f'<div class="meta">{facts(main)}</div>{genres}'
            f'<p><i>{html.escape(main.get("tagline") or "")}</i></p>'
            f'<p>{html.escape(main.get("overview") or "")}</p></div></div></div>')
    trailer, save, _ = st.columns([1.3, 1.3, 4])
    video = next((v["key"] for v in main.get("videos", {}).get("results", [])
                  if v.get("site") == "YouTube" and v.get("type") == "Trailer"), None)
    if video and trailer.button("▶ Watch trailer", type="primary", width="stretch"):
        play(video)
    save.button("Remove from list" if selected in st.session_state.saved else "Add to my list",
                on_click=toggle, args=(selected,), width="stretch")
    people = "".join(
        f'<div class="person"><div class="face" style="background-image:url({IMG}w185{c["profile_path"]})"></div>'
        f'<b>{html.escape(c["name"])}</b><span>{html.escape(c.get("character") or "")}</span></div>'
        for c in main.get("credits", {}).get("cast", [])[:10] if c.get("profile_path"))
    if people:
        st.html(f'<h2 class="display sub">Cast</h2><div class="cast">{people}</div>')

st.html('<h2 class="display sub">You might like these</h2>')
poster_grid(picks, others, "More like this")
st.caption(CREDIT)
