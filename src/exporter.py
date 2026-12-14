import csv
import io

def export_rankings_to_csv(ranked_candidates):
    output = io.StringIO()

    fieldnames = [
        "Rank",
        "Candidate Name",
        "Final Match Score",
        "Semantic Score",
        "Skill Match Score",
        "Matched Skills",
        "Missing Skills",
        "Recommendations"
    ]

    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()

    for candidate in ranked_candidates:
        writer.writerow({
            "Rank": candidate["rank"],
            "Candidate Name": candidate["name"],
            "Final Match Score": candidate["score"],
            "Semantic Score": candidate["semantic_score"],
            "Skill Match Score": candidate["skill_score"],
            "Matched Skills": ", ".join(candidate["matched_skills"]),
            "Missing Skills": ", ".join(candidate["missing_skills"]),
            "Recommendations": ", ".join(candidate["recommendations"])
        })

    return output.getvalue()