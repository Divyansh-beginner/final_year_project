from __future__ import annotations

import html
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from pdfminer.high_level import extract_text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


REQUEST_TIMEOUT = 12
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"

EMPTY_JOB_COLUMNS = [
    "title",
    "company",
    "description",
    "url",
    "source",
    "remote",
    "tech_stack",
]


def _empty_job_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=EMPTY_JOB_COLUMNS)


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value)


def _strip_html(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<script[\s\S]*?</script>", " ", text, flags=re.I)
    text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return text


def _normalize_whitespace(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = _strip_html(text)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s\+\#]", " ", text)
    text = _normalize_whitespace(text)
    return text


def _tokenize(text: str) -> list[str]:
    text = _clean_text(text)
    if not text:
        return []
    return [tok for tok in text.split() if len(tok) > 1]


def parse_resume(pdf_file) -> str:
    """
    Extract plain text from an uploaded PDF file.
    Works with Streamlit's uploaded file object or a file path.
    """
    try:
        text = extract_text(pdf_file) or ""
    except Exception:
        return ""

    text = _strip_html(text)
    return _normalize_whitespace(text)


def extract_resume_text(pdf_file) -> str:
    """
    Legacy-friendly alias.
    """
    return parse_resume(pdf_file)


def _normalize_remote_flag(value) -> bool:
    if isinstance(value, bool):
        return value
    s = _as_text(value).strip().lower()
    return s in {"1", "true", "yes", "y", "remote"}


def _infer_source(company: str, url: str, fallback: str = "Online") -> str:
    company_l = _as_text(company).lower()
    url_l = _as_text(url).lower()

    if "microsoft" in company_l or "microsoft" in url_l:
        return "Microsoft"
    if "wellfound" in url_l or "angellist" in url_l:
        return "Startup"
    if fallback:
        return fallback
    return "Online"


def _standardize_job_frame(df: pd.DataFrame, source_label: str = "") -> pd.DataFrame:
    if df is None or df.empty:
        return _empty_job_frame()

    out = df.copy()
    out.columns = [_as_text(c).strip() for c in out.columns]

    rename_map = {
        "job_title": "title",
        "position": "title",
        "role": "title",
        "name": "title",
        "employer": "company",
        "company_name": "company",
        "job_company": "company",
        "job_description": "description",
        "summary": "description",
        "details": "description",
        "apply_link": "url",
        "job_url": "url",
        "link": "url",
        "job_link": "url",
        "stack": "tech_stack",
        "skills": "tech_stack",
        "tags": "tech_stack",
        "origin": "source",
    }
    out = out.rename(columns=rename_map)

    for col in EMPTY_JOB_COLUMNS:
        if col not in out.columns:
            out[col] = ""

    out["title"] = out["title"].map(_as_text).str.strip()
    out["company"] = out["company"].map(_as_text).str.strip()
    out["description"] = out["description"].map(_as_text).fillna("").map(_normalize_whitespace)
    out["url"] = out.apply(lambda row: _normalize_url(row.get("url", ""), row.get("source", "")), axis=1)
    out["tech_stack"] = out["tech_stack"].map(_as_text).fillna("").map(_normalize_whitespace)

    if "remote" in out.columns:
        out["remote"] = out["remote"].map(_normalize_remote_flag)
    else:
        out["remote"] = True

    if "source" in out.columns:
        out["source"] = out["source"].map(_as_text).str.strip()
    else:
        out["source"] = ""

    if source_label:
        out["source"] = out["source"].replace("", source_label)
        out["source"] = out["source"].fillna(source_label)
    else:
        out["source"] = out.apply(
            lambda row: _infer_source(row.get("company", ""), row.get("url", ""), row.get("source", "Online")),
            axis=1,
        )

    out["source"] = out["source"].replace("", "Online")
    out["tech_stack"] = out["tech_stack"].replace("", "")

    out = out[out["title"].str.len() > 0].copy()
    out = out.drop_duplicates(subset=["title", "company", "url"], keep="first").reset_index(drop=True)

    return out[EMPTY_JOB_COLUMNS]


def _fetch_json(url: str, headers: dict | None = None):
    response = requests.get(url, headers=headers or {}, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def _fetch_remoteok_jobs() -> pd.DataFrame:
    """
    RemoteOK is used as one live source.
    """
    url = "https://remoteok.com/api"
    headers = {"User-Agent": USER_AGENT}
    data = _fetch_json(url, headers=headers)

    rows = []
    for item in data:
        if not isinstance(item, dict):
            continue

        title = _as_text(item.get("position") or item.get("title"))
        company = _as_text(item.get("company"))
        description = _as_text(item.get("description"))
        job_url = _as_text(item.get("url") or item.get("apply_url"))
        tags = item.get("tags") or []

        if not title or not job_url:
            continue

        if job_url and not job_url.startswith("http"):
            job_url = "https://remoteok.com" + job_url

        if isinstance(tags, list):
            tech_stack = ", ".join(_as_text(x) for x in tags if _as_text(x).strip())
        else:
            tech_stack = _as_text(tags)

        rows.append(
            {
                "title": title,
                "company": company or "RemoteOK",
                "description": description,
                "url": job_url,
                "source": "RemoteOK",
                "remote": True,
                "tech_stack": tech_stack,
            }
        )

    return _standardize_job_frame(pd.DataFrame(rows), source_label="RemoteOK")


def _fetch_remotive_jobs() -> pd.DataFrame:
    """
    Remotive is a useful second live source for remote roles.
    """
    url = "https://remotive.com/api/remote-jobs"
    headers = {"User-Agent": USER_AGENT}
    data = _fetch_json(url, headers=headers)

    jobs = data.get("jobs", []) if isinstance(data, dict) else []
    rows = []

    for item in jobs:
        if not isinstance(item, dict):
            continue

        title = _as_text(item.get("title"))
        company = _as_text(item.get("company_name"))
        description = _as_text(item.get("description"))
        job_url = _as_text(item.get("url"))
        tags = item.get("tags") or []

        if not title or not job_url:
            continue

        tech_stack = ", ".join(_as_text(x) for x in tags if _as_text(x).strip()) if isinstance(tags, list) else _as_text(tags)

        rows.append(
            {
                "title": title,
                "company": company or "Remotive",
                "description": description,
                "url": job_url,
                "source": "Remotive",
                "remote": True,
                "tech_stack": tech_stack,
            }
        )

    return _standardize_job_frame(pd.DataFrame(rows), source_label="Remotive")


def _normalize_url(url: str, source: str = "") -> str:
    url = _as_text(url).strip()

    if not url or url == "#":
        return ""

    if url.startswith("http://") or url.startswith("https://"):
        return url

    source_l = _as_text(source).lower()

    if source_l == "remoteok" and url.startswith("/"):
        return "https://remoteok.com" + url

    if source_l == "remotive" and url.startswith("/"):
        return "https://remotive.com" + url

    if url.startswith("www."):
        return "https://" + url

    if url.startswith("/"):
        return "https://" + url.lstrip("/")

    return "https://" + url

def _load_local_jobs() -> pd.DataFrame:
    """
    Optional local fallback if jobs.csv exists.
    """
    csv_path = Path(__file__).with_name("jobs.csv")
    if not csv_path.exists():
        return _empty_job_frame()

    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return _empty_job_frame()

    return _standardize_job_frame(df, source_label="Local")


def _fallback_jobs() -> pd.DataFrame:
    """
    Small demo fallback so the app can still show results if all live sources fail.
    """
    rows = [
        {
            "title": "Python Developer",
            "company": "Nova Labs",
            "description": "Build Python-based automation tools and maintain backend services.",
            "url": "https://example.com/python-developer",
            "source": "Fallback",
            "remote": True,
            "tech_stack": "Python, Backend, APIs",
        },
        {
            "title": "Data Analyst",
            "company": "Insight Works",
            "description": "Analyze business data, build dashboards, and support decision making.",
            "url": "https://example.com/data-analyst",
            "source": "Fallback",
            "remote": True,
            "tech_stack": "SQL, Excel, Data Analysis, Dashboards",
        },
        {
            "title": "Machine Learning Engineer",
            "company": "VectorCraft",
            "description": "Create ML pipelines, train models, and ship intelligent features.",
            "url": "https://example.com/ml-engineer",
            "source": "Fallback",
            "remote": True,
            "tech_stack": "Machine Learning, Python, NLP",
        },
    ]
    return _standardize_job_frame(pd.DataFrame(rows), source_label="Fallback")


@lru_cache(maxsize=1)
def _cached_job_data() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    for loader in (_fetch_remoteok_jobs, _fetch_remotive_jobs, _load_local_jobs):
        try:
            df = loader()
            if df is not None and not df.empty:
                frames.append(df)
        except Exception:
            continue

    if not frames:
        return _fallback_jobs()

    combined = pd.concat(frames, ignore_index=True)

    # Keep only useful rows
    combined["description"] = combined["description"].map(_as_text).map(_normalize_whitespace)
    combined["tech_stack"] = combined["tech_stack"].map(_as_text).map(_normalize_whitespace)
    combined["title"] = combined["title"].map(_as_text).str.strip()
    combined["company"] = combined["company"].map(_as_text).str.strip()
    combined["url"] = combined["url"].map(_as_text).str.strip()
    combined["source"] = combined["source"].map(_as_text).str.strip()

    combined = combined[combined["title"].str.len() > 0].copy()
    combined = combined.drop_duplicates(subset=["title", "company", "url"], keep="first").reset_index(drop=True)

    # If all live rows are too thin, still keep them rather than failing hard.
    return combined[EMPTY_JOB_COLUMNS]


def get_job_data() -> pd.DataFrame:
    """
    Main public function used by the app.
    Returns a copy so Streamlit filtering does not mutate the cache.
    """
    return _cached_job_data().copy()


def fetch_all_jobs() -> pd.DataFrame:
    """
    Legacy-friendly alias.
    """
    return get_job_data()


def _build_job_text(row: pd.Series) -> str:
    parts = [
        row.get("title", ""),
        row.get("company", ""),
        row.get("description", ""),
        row.get("tech_stack", ""),
        row.get("source", ""),
    ]
    return _normalize_whitespace(" ".join(_as_text(p) for p in parts if _as_text(p).strip()))


def _simple_overlap_score(resume_tokens: set[str], job_text: str) -> float:
    job_tokens = set(_tokenize(job_text))
    if not resume_tokens or not job_tokens:
        return 0.0
    shared = resume_tokens.intersection(job_tokens)
    return len(shared) / max(len(job_tokens), 1)


def rank_jobs(resume_text: str, jobs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank jobs against a resume using a mixed text-similarity strategy:
    - TF-IDF cosine similarity
    - small token-overlap boost on title/company/tech stack
    """
    if jobs_df is None or jobs_df.empty:
        return _empty_job_frame()

    resume_clean = _clean_text(resume_text)
    if not resume_clean:
        return _empty_job_frame()

    df = jobs_df.copy()
    for col in EMPTY_JOB_COLUMNS:
        if col not in df.columns:
            if col == "remote":
                df[col] = True
            else:
                df[col] = ""

    df["search_text"] = df.apply(_build_job_text, axis=1)
    df = df[df["search_text"].str.len() > 0].copy()

    if df.empty:
        return _empty_job_frame()

    resume_tokens = set(_tokenize(resume_clean))

    try:
        corpus = [resume_clean] + df["search_text"].tolist()
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=7000,
        )
        matrix = vectorizer.fit_transform(corpus)
        tfidf_scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    except Exception:
        tfidf_scores = [0.0] * len(df)

    overlap_scores = df["search_text"].apply(lambda text: _simple_overlap_score(resume_tokens, text)).astype(float)

    # Weighted score: semantic-ish text match + overlap boost
    df["similarity"] = (0.85 * pd.Series(tfidf_scores, index=df.index).astype(float)) + (0.15 * overlap_scores)

    df = df.sort_values(by=["similarity", "title"], ascending=[False, True], kind="mergesort").reset_index(drop=True)

    result_cols = ["title", "company", "similarity", "url", "source", "remote", "tech_stack", "description"]
    return df[result_cols]


def match_resume_to_jobs(resume_text: str, jobs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Legacy-friendly alias.
    """
    return rank_jobs(resume_text, jobs_df)