# 🚀 Smart Career Assistant

Smart Career Assistant is a Streamlit-based web application that helps users explore relevant job opportunities by analyzing a resume or profile text and matching it with available job listings.

It provides a simple workflow:

- Upload a resume in PDF format
- Extract and analyze the text
- Fetch job listings from online sources or local data
- Rank and display the most relevant opportunities

The project is built with **Python**, **Streamlit**, **Pandas**, **scikit-learn**, **pdfminer.six**, and **requests**.

---

## ✨ Features

- 📄 PDF resume upload
- 🧠 Resume text extraction
- 🔍 Profile-aware job ranking
- 🌐 Online job data collection
- 🗂 Local CSV / SQLite fallback support
- 🎛 Filter-based job browsing
- 🌙 Clean dark-themed UI
- 🔗 Direct job links for quick access

---

## 📁 Project Overview

### Main application
`app.py`
- Streamlit interface
- Resume upload
- Filter controls
- Ranked job display

### Utility layer
`utils.py`
- Resume parsing
- Job data loading
- Text normalization
- Job ranking logic

### Job collection script
`job_scraper.py`
- Fetches job data from online sources
- Saves normalized records into `jobs.db`

### Sample data
`jobs.csv`
- Optional local fallback source for job records

### Database
`jobs.db`
- SQLite storage for collected job listings

---

## 🛠 Installation

### 1) Clone the repository

```bash
git clone <your-repo-url>
cd <your-repo-folder>