"""
Skill Gap Analysis Tool
- Loads intern skills and target-role requirements from CSV files.
- Performs TF-IDF text representation and K-Means clustering (exploratory).
- Uses a simple skill-list comparison to produce understandable skill-gap reports.
Run: python main.py
"""
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "skill_gap_report.csv"

def normalize_skills(text):
    return {s.strip().lower() for s in str(text).split(",") if s.strip()}

def main():
    interns = pd.read_csv(DATA / "intern_skills.csv")
    jobs = pd.read_csv(DATA / "job_requirements.csv")

    # Role-specific requirements lookup.
    job_map = {
        row["job_role"].strip().lower(): normalize_skills(row["required_skills"])
        for _, row in jobs.iterrows()
    }

    # TF-IDF + K-Means are used to explore similarities among intern profiles.
    documents = interns["skills"].fillna("").astype(str).tolist()
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(documents)

    if len(interns) >= 2:
        cluster_count = min(2, len(interns))
        model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
        interns["cluster"] = model.fit_predict(matrix)
    else:
        interns["cluster"] = 0

    rows = []
    for _, intern in interns.iterrows():
        role = str(intern["target_role"]).strip()
        current = normalize_skills(intern["skills"])
        required = job_map.get(role.lower(), set())
        matched = sorted(current & required)
        gaps = sorted(required - current)
        rows.append({
            "intern_id": intern["intern_id"],
            "target_role": role,
            "current_skills": ", ".join(sorted(current)),
            "matched_skills": ", ".join(matched) or "None",
            "skill_gaps": ", ".join(gaps) or "None",
            "training_recommendations": "; ".join(
                f"Learn/practice {skill}" for skill in gaps
            ) or "Continue advanced practice",
            "cluster": int(intern["cluster"]),
        })

    report = pd.DataFrame(rows)
    report.to_csv(OUTPUT, index=False)
    print("Skill Gap Analysis Report")
    print(report[["intern_id", "target_role", "matched_skills", "skill_gaps"]].to_string(index=False))
    print(f"\nFull report saved to: {OUTPUT}")
    print("\nNote: clustering is exploratory; skill gap labels come from direct skill-list comparison.")

if __name__ == "__main__":
    main()
