
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load pretrained semantic model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Sample job description and resume
job = "Python developer with machine learning and data analysis skills"

resume = "Developed predictive models using Python and performed data analytics"

# Convert text into embeddings
job_embedding = model.encode([job])
resume_embedding = model.encode([resume])

# Calculate semantic similarity
similarity = cosine_similarity(job_embedding, resume_embedding)[0][0]

print("Semantic Similarity:", round(float(similarity) * 100, 2), "%")
