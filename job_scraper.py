from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests


DB_PATH = "jobs.db"
REQUEST_TIMEOUT = 15
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"


@dataclass
class JobRecord:
    title: str
    company: str
    description: str
    url: str
    source: str = "Online"
    remote: int = 1
    tech_stack: str = ""


def _db_connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            company TEXT NOT NULL,
            description TEXT NOT NULL,
            url TEXT,
            source TEXT,
            remote INTEGER DEFAULT 1,
            tech_stack TEXT
        )
        """
    )
    conn.commit()
    return conn


def _safe_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        try:
            if pd.isna(value):
                return ""
        except Exception:
            pass
    return str(value).strip()


def _normalize_job_dict(item: dict, source: str, remote: int = 1) -> dict:
    title = _safe_text(item.get("title") or item.get("position") or item.get("role"))
    company = _safe_text(item.get("company") or item.get("company_name") or item.get("employer"))
    description = _safe_text(item.get("description") or item.get("summary") or item.get("details"))
    url = _safe_text(item.get("url") or item.get("job_url") or item.get("link"))
    tech_stack = item.get("tech_stack") or item.get("tags") or item.get("skills") or ""

    if isinstance(tech_stack, list):
        tech_stack = ", ".join(_safe_text(x) for x in tech_stack if _safe_text(x))
    else:
        tech_stack = _safe_text(tech_stack)

    if not title or not company or not description:
        return {}

    return {
        "title": title,
        "company": company,
        "description": description,
        "url": url,
        "source": source,
        "remote": int(remote),
        "tech_stack": tech_stack,
    }


def _get_json(url: str, params: dict | None = None) -> dict | list:
    response = requests.get(
        url,
        params=params,
        headers={"User-Agent": USER_AGENT},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def fetch_remoteok(limit: int = 25) -> list[dict]:
    """
    Fetch jobs from RemoteOK.
    """
    try:
        payload = _get_json("https://remoteok.com/api")
    except Exception:
        return []

    results: list[dict] = []
    count = 0

    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue

            title = _safe_text(item.get("position"))
            company = _safe_text(item.get("company"))
            description = _safe_text(item.get("description"))
            url = _safe_text(item.get("url"))
            tags = item.get("tags") or []

            if not title or not company or not description:
                continue

            if url and not url.startswith("http"):
                url = "https://remoteok.com" + url

            tech_stack = ", ".join(_safe_text(x) for x in tags if _safe_text(x)) if isinstance(tags, list) else _safe_text(tags)

            results.append(
                {
                    "title": title,
                    "company": company,
                    "description": description,
                    "url": url,
                    "source": "RemoteOK",
                    "remote": 1,
                    "tech_stack": tech_stack,
                }
            )

            count += 1
            if count >= limit:
                break

    return results


def fetch_remotive(limit: int = 25) -> list[dict]:
    """
    Fetch jobs from Remotive.
    """
    try:
        payload = _get_json("https://remotive.com/api/remote-jobs")
    except Exception:
        return []

    jobs = payload.get("jobs", []) if isinstance(payload, dict) else []
    results: list[dict] = []

    for item in jobs[:limit * 2]:
        if not isinstance(item, dict):
            continue

        record = _normalize_job_dict(
            {
                "title": item.get("title"),
                "company": item.get("company_name"),
                "description": item.get("description"),
                "url": item.get("url"),
                "tech_stack": item.get("tags", []),
            },
            source="Remotive",
            remote=1,
        )

        if record:
            results.append(record)

        if len(results) >= limit:
            break

    return results


def fetch_local_csv(csv_path: str = "jobs.csv", limit: int = 25) -> list[dict]:
    """
    Optional local fallback from jobs.csv if it exists.
    """
    path = Path(csv_path)
    if not path.exists():
        return []

    try:
        df = pd.read_csv(path)
    except Exception:
        return []

    if df.empty:
        return []

    # Flexible column mapping.
    rename_map = {
        "job_title": "title",
        "position": "title",
        "employer": "company",
        "company_name": "company",
        "job_description": "description",
        "summary": "description",
        "details": "description",
        "apply_link": "url",
        "job_url": "url",
        "link": "url",
        "skills": "tech_stack",
        "tags": "tech_stack",
    }
    df = df.rename(columns=rename_map)

    records: list[dict] = []
    for _, row in df.head(limit).iterrows():
        item = _normalize_job_dict(row.to_dict(), source="Local CSV", remote=0)
        if item:
            records.append(item)

    return records


def collect_jobs(limit_per_source: int = 25) -> pd.DataFrame:
    """
    Collect jobs from all configured sources and return a normalized DataFrame.
    """
    rows: list[dict] = []
    rows.extend(fetch_remoteok(limit=limit_per_source))
    rows.extend(fetch_remotive(limit=limit_per_source))
    rows.extend(fetch_local_csv(limit=limit_per_source))

    if not rows:
        return pd.DataFrame(columns=["title", "company", "description", "url", "source", "remote", "tech_stack"])

    df = pd.DataFrame(rows)

    # Clean up and deduplicate.
    for col in ["title", "company", "description", "url", "source", "tech_stack"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip()

    if "remote" not in df.columns:
        df["remote"] = 1

    df["remote"] = df["remote"].fillna(1).astype(int)
    df = df[df["title"].str.len() > 0]
    df = df.drop_duplicates(subset=["title", "company", "url"], keep="first").reset_index(drop=True)

    return df[["title", "company", "description", "url", "source", "remote", "tech_stack"]]


def save_jobs_to_db(jobs_df: pd.DataFrame, db_path: str = DB_PATH) -> int:
    """
    Replace the current jobs table contents with the supplied dataframe.
    Returns number of inserted rows.
    """
    if jobs_df is None or jobs_df.empty:
        return 0

    df = jobs_df.copy()

    for col in ["title", "company", "description", "url", "source", "tech_stack"]:
        if col not in df.columns:
            df[col] = ""

    if "remote" not in df.columns:
        df["remote"] = 1

    df = df[["title", "company", "description", "url", "source", "remote", "tech_stack"]].copy()

    conn = _db_connect(db_path)
    try:
        conn.execute("DELETE FROM jobs")
        conn.executemany(
            """
            INSERT INTO jobs (title, company, description, url, source, remote, tech_stack)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    str(row.title).strip(),
                    str(row.company).strip(),
                    str(row.description).strip(),
                    str(row.url).strip(),
                    str(row.source).strip(),
                    int(row.remote),
                    str(row.tech_stack).strip(),
                )
                for row in df.itertuples(index=False)
            ],
        )
        conn.commit()
        return len(df)
    finally:
        conn.close()


def refresh_job_database(limit_per_source: int = 25, db_path: str = DB_PATH) -> int:
    """
    Fetch fresh jobs and store them in SQLite.
    """
    jobs_df = collect_jobs(limit_per_source=limit_per_source)
    return save_jobs_to_db(jobs_df, db_path=db_path)


def load_jobs_from_db(db_path: str = DB_PATH) -> pd.DataFrame:
    """
    Read jobs back from SQLite.
    """
    path = Path(db_path)
    if not path.exists():
        return pd.DataFrame(columns=["title", "company", "description", "url", "source", "remote", "tech_stack"])

    conn = _db_connect(db_path)
    try:
        df = pd.read_sql_query(
            "SELECT title, company, description, url, source, remote, tech_stack FROM jobs",
            conn,
        )
        return df
    except Exception:
        return pd.DataFrame(columns=["title", "company", "description", "url", "source", "remote", "tech_stack"])
    finally:
        conn.close()


if __name__ == "__main__":
    inserted = refresh_job_database(limit_per_source=25, db_path=DB_PATH)
    print(f"Saved {inserted} jobs into {DB_PATH}")