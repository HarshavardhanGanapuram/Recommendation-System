import base64, re, zipfile
from html import escape, unescape
from pathlib import Path

import docx
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from docx.table import Table
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Book Recommendation System", page_icon="📚", layout="wide")
DIR = Path(__file__).resolve().parent
DOC = DIR / "Book_Recommendation_System_idea.docx"
COUNTS = [5, 10, 15, 20]
SECTIONS = ["Overview", "Exploration", "Model Building & Evaluation", "Project Outcome & Limitations"]

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600&display=swap');
.stApp{background:radial-gradient(at 92% 0,#cbc8ee 0,transparent 42%),radial-gradient(at 25% 8%,#dcebd2 0,transparent 38%),linear-gradient(150deg,#d8ecea,#eef4f2 55%,#d3e6e7);color:#17302f}
.stApp :is(p,h1,h2,h3,h4,label,button,input,td,th,li){font-family:Poppins,sans-serif}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1200px;padding:2.6rem 2.2rem 1.5rem}
[data-testid="stSidebar"]{background:rgba(255,255,255,.45);border-right:1px solid rgba(255,255,255,.8)}
.brand{font-size:1.25rem;font-weight:600;margin:0 0 1.4rem}
.stButton button{border-radius:12px;min-height:2.9rem;border:1px solid rgba(13,127,137,.18);background:rgba(255,255,255,.5)}
.stButton button[kind="primary"]{background:#0d7f89;color:#fff;border-color:#0d7f89}
.stApp h1{font-size:2.1rem;font-weight:600;padding:0 0 .6rem}
.stApp h3{font-size:1.15rem;font-weight:600;margin:1.6rem 0 .5rem;padding:0}
.stApp h4{font-size:.98rem;font-weight:600;margin:1rem 0 .35rem;padding:0}
.stApp p{line-height:1.7}
.model{text-align:right;color:#0d7f89;font-weight:500;padding-top:.8rem}
.st-key-panel,.st-key-controls{background:rgba(255,255,255,.5);border:1px solid rgba(255,255,255,.9);border-radius:20px;padding:1.3rem 1.5rem;box-shadow:0 10px 28px rgba(30,90,95,.07)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin:.6rem 0 1rem}
.stat{background:rgba(255,255,255,.65);border-radius:16px;padding:1rem 1.1rem}
.stat b{display:block;font-size:1.55rem;font-weight:600;color:#0d7f89}.stat small{display:block;color:#587270;line-height:1.5}
.tbl{overflow-x:auto;margin:.6rem 0}.tbl table{width:100%;border-collapse:collapse;font-size:.9rem}
.tbl :is(td,th){border:0;border-bottom:1px solid #cfe0de;padding:.6rem .7rem;text-align:left}
.viz{width:100%;border-radius:16px;background:#fff;padding:10px;margin:.8rem 0}
.books{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:28px 20px;margin:1.3rem 0}
.book{min-width:0;overflow-wrap:anywhere}
.cover{position:relative;height:210px;margin-bottom:.75rem}
.cover span{position:absolute;inset:0;width:140px;margin:auto;display:flex;align-items:center;justify-content:center;border-radius:8px;background:#cfe4e2;color:#48706f;font-size:.8rem}
.cover img{position:relative;width:100%;height:100%;object-fit:contain}
.book div{font-size:.78rem;line-height:1.55;color:#587270}
.book .t{font-size:.9rem;font-weight:600;color:#17302f;margin-bottom:.25rem}
.foot{text-align:center;color:#587270;font-size:.85rem;margin-top:3rem}
@media(max-width:1100px){.books{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:640px){.books{grid-template-columns:repeat(2,minmax(0,1fr))}.model{text-align:left}}
</style>"""

def html(s):
    st.markdown(s, unsafe_allow_html=True)

def image(name, cls):
    p = DIR / name
    if not p.exists():
        st.info(f"Image not found: {name}")
        return
    html(f'<img class="{cls}" alt="" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">')

# ---------- data ----------
@st.cache_resource(show_spinner="Loading the book catalogue…")
def load():
    art = joblib.load(DIR / "book_recommender.pkl")
    matrix = art["TFIDF_Matrix"].tocsr()
    books = art["Book_Content_Df"].reset_index(drop=True).copy()
    for c in ["Book-Title", "Book-Author", "Publisher"]:
        books[c] = books[c].fillna("").map(unescape)

    # Read the book metadata directly from the ZIP file (no extraction needed).
    with zipfile.ZipFile(DIR / "Books_compressed.zip") as zf:
        with zf.open("Books.csv") as books_file:
            raw = pd.read_csv(books_file, usecols=["ISBN", "Image-URL-M"], dtype=str)
    raw["ISBN"] = raw["ISBN"].str.strip()
    raw = raw[~raw["ISBN"].isin(["078946697X", "0789466953", "2070426769"])]
    covers = raw.assign(ISBN=raw["ISBN"].str.upper()).drop_duplicates("ISBN").set_index("ISBN")["Image-URL-M"]
    books["img"] = books["ISBN"].map(covers)

    # Same order as the notebook: inner join on ISBN, then drop exact duplicates
    path = DIR / "Ratings.csv"
    ratings = pd.read_csv(path if path.exists() else DIR / "ratings.csv", dtype={"ISBN": str})
    ratings = ratings[ratings["ISBN"].isin(raw["ISBN"])].drop_duplicates()
    ratings["ISBN"] = ratings["ISBN"].str.upper()
    books["n"] = books["ISBN"].map(ratings["ISBN"].value_counts()).fillna(0).astype(int)

    # Popularity: interactions per title; the most-used edition supplies the card
    seen = books[books["n"] > 0].sort_values("n", ascending=False)
    seen = seen.assign(row=seen.index).groupby("Book-Title", sort=False).agg(row=("row", "first"), total=("n", "sum"))
    popular = seen.sort_values("total", ascending=False).head(20)

    users = set(pd.read_csv(DIR / "Users.csv", usecols=["User-ID"])["User-ID"])
    row_of = pd.Series(books.index, index=books["ISBN"])
    lower = {c: books[c].str.lower() for c in ["Book-Title", "Book-Author", "Publisher"]}
    return matrix, books, ratings, users, row_of, popular, lower

def search(field, query, n):
    q = query.strip().lower()
    if not q:
        return []
    if field == "Publication Year":
        if not q.isdigit():
            return []
        mask = BOOKS["Year-Of-Publication"] == int(q)
    elif field == "ISBN":
        mask = BOOKS["ISBN"] == q.upper().replace("-", "")
    else:
        mask = LOWER[{"Book Title": "Book-Title", "Author Name": "Book-Author"}.get(field, field)].str.contains(q, regex=False)
    return BOOKS[mask].sort_values("n", ascending=False, kind="stable").head(n).index.tolist()

@st.cache_data(max_entries=50, show_spinner="Finding similar books…")
def recommend(liked, exclude, n):
    """Mean TF-IDF profile of the liked books, ranked by cosine similarity."""
    profile = np.asarray(MATRIX[list(liked)].mean(axis=0))
    scores = cosine_similarity(profile, MATRIX).ravel()
    scores[list(exclude)] = -1
    return [int(i) for i in np.argsort(scores)[::-1][:n] if scores[i] > 0]

def label(i):
    b = BOOKS.loc[i]
    return f"{b['Book-Title']} — {b['Book-Author']} ({b['ISBN']})"

def cards(rows, notes=None):
    out = []
    for k, i in enumerate(rows):
        b = BOOKS.loc[i]
        year = b["Year-Of-Publication"]
        meta = [b["Book-Author"], b["Publisher"], "" if pd.isna(year) else str(int(year)), f"ISBN {b['ISBN']}"]
        if notes:
            meta.append(notes[k])
        img = "" if pd.isna(b["img"]) else f'<img src="{escape(b["img"].replace("http://", "https://"))}" alt="" loading="lazy">'
        lines = "".join(f"<div>{escape(m)}</div>" for m in meta if m and m != "Unknown")
        out.append(f'<div class="book"><div class="cover"><span>No cover</span>{img}</div><div class="t">{escape(b["Book-Title"])}</div>{lines}</div>')
    html(f'<div class="books">{"".join(out)}</div>')

# ---------- project overview (text and tables come from the project document) ----------
NUM = re.compile(r"^[\d.,]+[M%]?$")
VISUALS = {"06.": "rating_distribution.png", "07.": "top_10_popular_books.png", "08.": "user_book_sparsity.png"}

@st.cache_data
def read_doc():
    d = docx.Document(DOC)
    sections, cur = {}, None
    for el in d.element.body.iterchildren():
        if el.tag.endswith("}tbl"):
            if cur:
                sections[cur].append([[c.text for c in r.cells] for r in Table(el, d).rows])
        elif el.tag.endswith("}p"):
            t = "".join(x.text or "" for x in el.iter() if x.tag.endswith("}t")).strip()
            m = re.match(r"^0([1-4]) — ", t)
            if m:
                cur = int(m[1]) - 1
                sections[cur] = []
            elif t.startswith("Recommendation System Button"):
                cur = None
            elif t and cur is not None:
                sections[cur].append(t)
    return sections

def project_section(k):
    items, i, stats, visual = read_doc()[k], 0, [], None

    def flush():
        if stats:
            html('<div class="stats">' + "".join(stats) + "</div>")
            stats.clear()

    while i < len(items):
        t = items[i]
        nxt = items[i + 1] if i + 1 < len(items) and isinstance(items[i + 1], str) else ""
        if isinstance(t, str) and (NUM.match(t) or (t in ("Books", "Users", "Ratings") and NUM.match(nxt))):
            value, name = (t, nxt) if NUM.match(t) else (nxt, t)
            i += 2
            sub = items[i] if i < len(items) and isinstance(items[i], str) else ""
            if sub.startswith(("Contains", "Found")) or sub.endswith(("columns", "%")):
                i += 1
            else:
                sub = ""
            stats.append(f'<div class="stat"><b>{value}</b>{escape(name)}<small>{escape(sub)}</small></div>')
            continue
        flush()
        if isinstance(t, list):
            head = "".join(f"<th>{escape(c)}</th>" for c in t[0])
            body = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in r) + "</tr>" for r in t[1:])
            html(f'<div class="tbl"><table><tr>{head}</tr>{body}</table></div>')
        elif re.match(r"^\d\d(\.| /|  )", t):
            if visual:
                image(visual, "viz")
            visual = VISUALS.get(t[:3]) if k == 1 else None
            html(f"<h3>{escape(t)}</h3>")
        elif len(t) < 60 and not t.endswith("."):
            html(f"<h4>{escape(t.capitalize() if t.isupper() else t)}</h4>")
        else:
            st.write(t)
        i += 1
    flush()
    if visual:
        image(visual, "viz")
    if k == 3:
        st.info("In this app, a new user creates a preference history by selecting books they like.")

def overview_page():
    st.title("Project Overview")
    nav, body = st.columns([1, 3.3], gap="large")
    with nav:
        for k, name in enumerate(SECTIONS):
            st.button(name, key=f"sec{k}", use_container_width=True, on_click=st.session_state.update,
                      kwargs={"sec": k}, type="primary" if st.session_state.sec == k else "secondary")
    with body, st.container(key="panel"):
        if DOC.exists():
            project_section(st.session_state.sec)
        else:
            st.error(f"Missing project document: {DOC.name}")

# ---------- recommendation system ----------
def add_book():
    pick = st.session_state.get("newpick")
    if pick is not None and pick not in st.session_state.liked:
        st.session_state.liked = st.session_state.liked + [pick]

def pick_book(query_key, pick_key):
    q = st.text_input("Search by book title", key=query_key, placeholder="e.g. The Da Vinci Code")
    if not q.strip():
        return None
    matches = search("Book Title", q, 50)
    if not matches:
        st.warning("No books match that title. Try a shorter part of it.")
        return None
    return st.selectbox("Matching books", matches, format_func=label, key=pick_key)

def discover():
    a, b = st.columns([2.2, 1])
    a.title("Recommendation System")
    b.markdown('<div class="model">Content-Based Filtering</div>', unsafe_allow_html=True)
    st.write("Using book information and reader interactions, discover popular titles, find similar reads and get recommendations based on your preferences.")
    html('<div class="stats">' + "".join(f'<div class="stat"><b>{v}</b>{k}</div>' for v, k in
         [("271,360", "Books"), ("278,858", "Users"), ("1,149,780", "Ratings & interactions")]) + "</div>")
    feature = st.radio("Feature", ["Search & Discover", "Popular Books", "Similar Books", "Personalized Recommendations"],
                       key="feat", horizontal=True, label_visibility="collapsed")
    rows, notes = [], None
    with st.container(key="controls"):
        if feature == "Search & Discover":
            x, y, z = st.columns([1.1, 2.2, .8])
            field = x.selectbox("Search by", ["Book Title", "Author Name", "Publisher", "Publication Year", "ISBN"], key="stype")
            q = y.text_input(f"Enter {field}", key="q")
            n = z.selectbox("Results", COUNTS, key="sn")
            rows = search(field, q, n)
            if not q.strip():
                st.caption("Enter a value and press Enter to search.")
            elif not rows:
                st.warning("No matching books. Check the spelling or try another search type.")
        elif feature == "Popular Books":
            n = st.selectbox("Results", COUNTS, key="pn")
            top = POPULAR.head(n)
            rows, notes = top["row"].tolist(), [f"{t:,} interactions" for t in top["total"]]
        elif feature == "Similar Books":
            chosen = pick_book("simq", "simpick")
            n = st.selectbox("Results", COUNTS, key="simn")
            if chosen is not None:
                rows = recommend((chosen,), (chosen,), n)
        else:
            kind = st.radio("Who is this for?", ["Existing User", "New User"], key="utype", horizontal=True)
            n = st.selectbox("Results", COUNTS, key="recn")
            if kind == "Existing User":
                uid = st.text_input("User ID", key="uid", placeholder="e.g. 11676").strip()
                if uid:
                    if not uid.isdecimal() or int(uid) not in USERS:
                        st.error("That User ID was not found. Enter a numeric ID from the Users dataset.")
                    else:
                        hist = RATINGS[(RATINGS["User-ID"] == int(uid)) & (RATINGS["Book-Rating"] > 0)]
                        liked = ROW_OF.reindex(hist.loc[hist["Book-Rating"] >= 7, "ISBN"]).dropna().astype(int)
                        if liked.empty:
                            st.warning("This user has no books rated 7–10. Try the New User option.")
                        else:
                            rated = ROW_OF.reindex(hist["ISBN"]).dropna().astype(int)
                            rows = recommend(tuple(liked), tuple(rated), n)
                            st.caption(f"Profile built from {len(liked):,} books rated 7–10. {len(rated):,} rated books excluded.")
            else:
                chosen = pick_book("newq", "newpick")
                if chosen is not None:
                    st.button("Add to my books", on_click=add_book, type="primary")
                for i in st.session_state.liked:
                    x, y = st.columns([5, 1])
                    x.write(label(i))
                    y.button("Remove", key=f"rm{i}", on_click=st.session_state.update,
                             kwargs={"liked": [j for j in st.session_state.liked if j != i]})
                picked = tuple(st.session_state.liked)
                if picked:
                    rows = recommend(picked, picked, n)
                else:
                    st.caption("Search for books you like and add at least one.")
    if rows:
        cards(rows, notes)
    image("main_page_image.png", "hero-img")
    html('<p style="text-align:center">Your next favourite book might be one you haven’t discovered yet.</p>')

# ---------- app ----------
html(CSS + "<style>img.hero-img{display:block;margin:2rem auto 0;width:min(320px,80%);mix-blend-mode:multiply;mask-image:radial-gradient(closest-side,#000 82%,transparent)}</style>")
for key, default in {"page": "Project Overview", "sec": 0, "liked": []}.items():
    st.session_state.setdefault(key, default)
# Keep inputs when their widgets are off screen
for key in ["feat", "stype", "q", "sn", "pn", "simq", "simpick", "simn", "utype", "recn", "uid", "newq"]:
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

with st.sidebar:
    html('<div class="brand">📚 Book Recommender</div>')
    for name in ["Project Overview", "Recommendation System"]:
        st.button(name, use_container_width=True, on_click=st.session_state.update, kwargs={"page": name},
                  type="primary" if st.session_state.page == name else "secondary")

if st.session_state.page == "Project Overview":
    overview_page()
else:
    missing = [f for f in ["book_recommender.pkl", "Books_compressed.zip", "Users.csv"] if not (DIR / f).exists()]
    if missing:
        st.error("Missing files: " + ", ".join(missing))
    else:
        MATRIX, BOOKS, RATINGS, USERS, ROW_OF, POPULAR, LOWER = load()
        discover()
html('<div class="foot">Built by Harshavardhan Ganapuram</div>')
