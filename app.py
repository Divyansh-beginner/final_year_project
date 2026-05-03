import streamlit as st
from utils import parse_resume, get_job_data, rank_jobs

st.set_page_config(
    page_title="Smart Career Assistant",
    layout="wide"
)

st.title("🚀 Intelligent Job Recommendation System")
st.caption("Analyze your profile and discover relevant career opportunities")

st.markdown(
    """
    <style>
    body {
        background-color: #121212;
        color: #E0E0E0;
        font-family: Arial, sans-serif;
    }

    .job-box {
        background-color: #1E1E1E;
        padding: 20px;
        border-radius: 14px;
        margin-bottom: 15px;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.2);
    }

    .job-box:hover {
        transform: translateY(-4px);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
    }

    .action-btn {
        display: inline-block;
        padding: 10px 20px;
        background-color: #0066cc;
        color: white !important;
        border-radius: 6px;
        text-decoration: none;
        font-weight: 600;
    }

    .action-btn:hover {
        background-color: #004d99;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Sidebar controls
st.sidebar.title("🔍 Search Controls")
remote_only = st.sidebar.checkbox("Remote Only")
microsoft_only = st.sidebar.checkbox("Filter: Microsoft")
startup_roles = st.sidebar.checkbox("Startup Roles")
skill_keyword = st.sidebar.text_input("Skill Keyword")
top_n = st.sidebar.slider("Number of recommendations", 3, 15, 5)

# File upload
uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

if uploaded_file:
    # Step 1: Parse resume
    try:
        with st.spinner("Analyzing resume..."):
            resume_text = parse_resume(uploaded_file)
        st.success("Resume processed successfully")
    except Exception as e:
        st.error(f"Could not read resume: {e}")
        st.stop()

    # Optional preview
    with st.expander("View extracted resume text"):
        st.text_area("Resume Text", resume_text, height=250)

    # Step 2: Fetch jobs
    try:
        with st.spinner("Retrieving job data..."):
            jobs_df = get_job_data()
    except Exception as e:
        st.error(f"Could not fetch job data: {e}")
        st.stop()

    if jobs_df is None or jobs_df.empty:
        st.warning("No job data available at the moment.")
        st.stop()

    # Normalize expected columns
    if "source" not in jobs_df.columns:
        jobs_df["source"] = "Online"

    if "title" not in jobs_df.columns:
        jobs_df["title"] = "Untitled Role"

    if "company" not in jobs_df.columns:
        jobs_df["company"] = "Unknown Company"

    if "url" not in jobs_df.columns:
        jobs_df["url"] = "#"

    if "similarity" not in jobs_df.columns:
        jobs_df["similarity"] = 0.0

    # Step 3: Apply filters before ranking
    filtered_jobs = jobs_df.copy()

    if remote_only and "remote" in filtered_jobs.columns:
        filtered_jobs = filtered_jobs[filtered_jobs["remote"] == True]

    if microsoft_only:
        filtered_jobs = filtered_jobs[
            filtered_jobs["company"].astype(str).str.contains("Microsoft", case=False, na=False)
        ]

    if startup_roles:
        filtered_jobs = filtered_jobs[
            filtered_jobs["source"].astype(str).str.contains("startup", case=False, na=False)
        ]

    if skill_keyword and "tech_stack" in filtered_jobs.columns:
        filtered_jobs = filtered_jobs[
            filtered_jobs["tech_stack"].astype(str).str.contains(skill_keyword, case=False, na=False)
        ]

    if filtered_jobs.empty:
        st.warning("No jobs matched your filters. Try adjusting them.")
        st.stop()

    # Step 4: Rank jobs
    try:
        with st.spinner("Ranking jobs based on your profile..."):
            matched_jobs = rank_jobs(resume_text, filtered_jobs)
    except Exception as e:
        st.error(f"Job ranking failed: {e}")
        st.stop()

    if matched_jobs is None or matched_jobs.empty:
        st.warning("No relevant jobs found. Try adjusting filters.")
        st.stop()

    # Keep only top results
    if "similarity" in matched_jobs.columns:
        matched_jobs = matched_jobs.sort_values("similarity", ascending=False)

    matched_jobs = matched_jobs.head(top_n)

    # Output
    st.subheader("📊 Recommended Opportunities")

    for _, row in matched_jobs.iterrows():
        title = row.get("title", "Untitled Role")
        company = row.get("company", "Unknown Company")
        similarity = row.get("similarity", 0.0)
        url = str(row.get("url", "")).strip()

        if not url or url == "#":
            url = "https://www.google.com/search?q=" + title.replace(" ", "+")

        if not url.startswith("http://") and not url.startswith("https://"):
            url = "https://" + url.lstrip("/")

        st.markdown(
            f"""
            <div class="job-box">
                <h3>{title} at {company}</h3>
                <p><strong>Match Confidence:</strong> {similarity:.2f}</p>
                <a class="action-btn" href="{url}" target="_blank" rel="noopener noreferrer">View Details</a>
            </div>
            """,
            unsafe_allow_html=True
        )

else:
    st.info("Upload your resume to begin analysis.")