
from src.matcher import calculate_match

resume_text = """
I am an AI and ML student.
I have knowledge of Python, Java, SQL,
Machine Learning, Pandas and NumPy.
I have worked on data analysis projects.
"""

job_description = """
We are looking for an AI/ML developer.
Required skills include Python, Machine Learning,
Deep Learning, SQL, TensorFlow and Pandas.
The candidate should have experience in data analysis.
"""

result = calculate_match(resume_text, job_description)

print("\n========== HIRESMART AI ==========")

print("Semantic Score:", result["text_similarity"], "%")
print("Skill Match Score:", result["skill_overlap"], "%")
print("Final Match Score:", result["score"], "%")

print("\nMatched Skills:")
print(result["matched_skills"])

print("\nMissing Skills:")
print(result["missing_skills"])

print("\nRecommendations:")
for item in result["recommendations"]:
    print("-", item)

print("\n==================================")
