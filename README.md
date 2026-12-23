# 🎬 Movie Recommender

A content-based movie recommender built with Python and Streamlit.

**[Try the live app](https://ankit-movie.streamlit.app/)**

## Features
- Search any movie in the dataset, or let the app pick one
- 5, 10 or 15 recommendations with poster, year, rating and overview
- "More like this" to keep exploring from any result
- Cinematic backdrop, trailer link, hover overviews and a per-session watchlist

## How it works
1. Each movie has a preprocessed `tags` text field.
2. `TfidfVectorizer` turns the tags into vectors, giving common words less weight.
3. Cosine similarity ranks all other movies against your choice.
4. Posters and details come from the TMDB API.

## Run locally
```bash
git clone https://github.com/Ankit-82/movierec2.git
cd movierec2
pip install -r requirements.txt
```
Create `.streamlit/secrets.toml` (never commit it):
```toml
TMDB_API_KEY = "your_key_here"
```
Then run `streamlit run app.py`.

On Streamlit Community Cloud, add the same line under the app's **Settings → Secrets**.

## Limitations
- Recommendations use text similarity only, not viewers' ratings or history.
- Only movies in the bundled dataset can be searched.

## Author
[Ankit](https://github.com/Ankit-82)

*This product uses the TMDB API but is not endorsed or certified by TMDB.*
