
from src.ranker import rank_candidates


# Sample candidates
candidates = [

    {
        "name": "Candidate A",
        "resume_text": """
        AI and ML student with knowledge of Python,
        SQL, Pandas, NumPy, Machine Learning,
        Deep Learning and TensorFlow.
        Experience in data analysis.
        """
    },

    {
        "name": "Candidate B",
        "resume_text": """
        Python developer with SQL, Pandas,
        NumPy and Machine Learning knowledge.
        Experience in data analysis and visualization.
        """
    },

    {
        "name": "Candidate C",
        "resume_text": """
        Java developer with HTML, CSS,
        JavaScript and MySQL experience.
        Interested in web development.
        """
    }

]


# Common job description
job_description = """
We are hiring an AI and ML developer.

Required skills:
Python, SQL, Pandas, NumPy,
Machine Learning, Deep Learning,
TensorFlow and data analysis.
"""


# Rank all candidates
results = rank_candidates(
    candidates,
    job_description
)


# Display leaderboard
print("\n========== HIRESMART AI ==========")

print("\nCANDIDATE RANKING")

for candidate in results:

    print("\nRank:", candidate["rank"])
    print("Name:", candidate["name"])

    print("Final Score:", candidate["score"], "%")

    print("Semantic Score:",
          candidate["semantic_score"], "%")

    print("Skill Score:",
          candidate["skill_score"], "%")

    print("Matched Skills:",
          candidate["matched_skills"])

    print("Missing Skills:",
          candidate["missing_skills"])

print("\n==================================")
