"""HireSmart AI V3.5 - structured interview question generator.

Questions are selected from a transparent template/database and tailored to
resume/job skills. The application collects answers typed by the user.
This module does not generate or display model answers.
"""

import re

QUESTION_BANK = {
    "python": {
        "question": "What are the main features of Python, and why is it widely used?",
        "answer": "Python is a high-level, interpreted, general-purpose language. It has readable syntax, dynamic typing, automatic memory management, object-oriented support and a large standard-library and third-party ecosystem. It is widely used in automation, web development, data analysis and AI/ML.",
        "key_points": ["High-level and interpreted", "Dynamic typing", "Readable syntax", "Large ecosystem of libraries", "Supports multiple programming paradigms"],
        "explanation": "A strong answer should connect Python's language features to practical use cases rather than only listing advantages.",
    },
    "sql": {
        "question": "What is the difference between INNER JOIN and LEFT JOIN in SQL?",
        "answer": "INNER JOIN returns only rows with matching values in both tables. LEFT JOIN returns every row from the left table and matching rows from the right table; when there is no match, right-table columns contain NULL.",
        "key_points": ["INNER JOIN keeps matching rows only", "LEFT JOIN keeps all left-table rows", "Unmatched right-side values become NULL", "Join condition determines matching"],
        "explanation": "The candidate should ideally give a small example using two related tables.",
    },
    "machine learning": {
        "question": "What is the difference between supervised and unsupervised learning?",
        "answer": "Supervised learning trains on labelled examples, where the target is known, and is commonly used for classification and regression. Unsupervised learning uses data without target labels to discover structure, such as clusters or lower-dimensional representations.",
        "key_points": ["Supervised uses labelled data", "Unsupervised uses unlabelled data", "Classification and regression", "Clustering and dimensionality reduction"],
        "explanation": "Look for a correct example, such as spam classification versus customer clustering.",
    },
    "deep learning": {
        "question": "How do vanishing gradients affect deep neural networks?",
        "answer": "During backpropagation, gradients can become extremely small as they pass through many layers. Earlier layers then receive very small updates and learn slowly or stop learning effectively. ReLU-family activations, suitable initialization, normalization and residual connections can help reduce the problem.",
        "key_points": ["Occurs during backpropagation", "Gradients shrink across layers", "Early layers learn slowly", "ReLU, initialization, normalization and residual connections can help"],
        "explanation": "A good answer explains both the training impact and at least one mitigation technique.",
    },
    "tensorflow": {
        "question": "What is TensorFlow, and what is it commonly used for?",
        "answer": "TensorFlow is an open-source machine-learning framework used to build, train and deploy models. It provides tensor operations, automatic differentiation, neural-network APIs such as Keras, and deployment options for servers, browsers and mobile or edge devices.",
        "key_points": ["Open-source ML framework", "Tensor and automatic differentiation support", "Model building and training", "Keras API", "Deployment ecosystem"],
        "explanation": "The candidate should distinguish the framework from an individual machine-learning algorithm.",
    },
    "pandas": {
        "question": "What are Series and DataFrame objects in Pandas?",
        "answer": "A Series is a one-dimensional labelled array. A DataFrame is a two-dimensional labelled tabular structure with rows and columns; its columns can contain different data types. They are used for data cleaning, transformation and analysis.",
        "key_points": ["Series is one-dimensional", "DataFrame is two-dimensional", "Labelled axes", "Useful for data manipulation and analysis"],
        "explanation": "A practical answer may mention read_csv, filtering, groupby or handling missing values.",
    },
    "numpy": {
        "question": "Why is NumPy commonly used in scientific Python?",
        "answer": "NumPy provides efficient multidimensional arrays and vectorized operations. Its array operations are generally faster and more memory-efficient than equivalent Python loops for numerical workloads, and it provides tools for linear algebra, statistics and random-number generation.",
        "key_points": ["ndarray", "Vectorization", "Broadcasting", "Linear algebra and numerical routines", "Efficient numerical computation"],
        "explanation": "The candidate should explain arrays and vectorization, not simply say NumPy is a Python library.",
    },
    "nlp": {
        "question": "What are the typical stages of an NLP text-processing pipeline?",
        "answer": "A typical pipeline may include text collection, normalization and cleaning, sentence splitting, tokenization, stop-word handling where appropriate, stemming or lemmatization, feature representation such as TF-IDF or embeddings, and a downstream task such as classification or named-entity recognition. The exact steps depend on the task.",
        "key_points": ["Text cleaning and normalization", "Tokenization", "Optional stop-word handling", "Stemming or lemmatization", "Vectorization or embeddings", "Downstream NLP task"],
        "explanation": "Good candidates note that preprocessing choices depend on the task and language.",
    },
    "aws": {
        "question": "What is AWS, and name a few services used in application development.",
        "answer": "Amazon Web Services is a cloud-computing platform offering infrastructure and managed services. Examples include EC2 for virtual servers, S3 for object storage, RDS for managed relational databases, Lambda for serverless functions and IAM for access management.",
        "key_points": ["Cloud-computing platform", "EC2: compute", "S3: object storage", "RDS: managed databases", "Lambda: serverless", "IAM: identity and access management"],
        "explanation": "The candidate should match each service to its purpose and avoid treating AWS as a single product.",
    },
    "docker": {
        "question": "What is Docker, and why are containers useful?",
        "answer": "Docker is a platform for building and running containerized applications. A container packages an application with its dependencies while sharing the host operating-system kernel. Containers provide consistent environments, portability and faster, lighter-weight deployment than full virtual machines in many use cases.",
        "key_points": ["Packages application and dependencies", "Containers share host kernel", "Consistency across environments", "Portability", "Lightweight compared with full VMs"],
        "explanation": "A strong answer distinguishes a container from a virtual machine.",
    },
    "data analysis": {
        "question": "Describe the main steps in a data analysis workflow.",
        "answer": "A common workflow is to define the question, collect data, inspect and clean it, explore patterns with descriptive statistics and visualizations, analyze or model it, interpret findings in context, and communicate limitations and recommendations. The process is iterative.",
        "key_points": ["Define the problem", "Collect and inspect data", "Clean and prepare", "Explore and visualize", "Analyze and interpret", "Communicate findings and limitations"],
        "explanation": "Look for a logical workflow and awareness of data quality and limitations.",
    },
    "scikit-learn": {
        "question": "What is the usual workflow for training a model with Scikit-learn?",
        "answer": "A typical workflow is to prepare features and targets, split data into training and test sets, create an estimator, fit it on training data, predict on held-out data, evaluate with suitable metrics, and tune hyperparameters using cross-validation. Preprocessing should be fitted only on training folds, often using a Pipeline.",
        "key_points": ["Prepare X and y", "Train/test split", "Fit estimator", "Predict", "Evaluate with suitable metrics", "Cross-validation and pipelines"],
        "explanation": "The candidate should mention avoiding data leakage and selecting metrics appropriate to the task.",
    },
    "java": {
        "question": "What is the difference between a class and an object in Java?",
        "answer": "A class is a blueprint that defines fields and methods. An object is a runtime instance of that class with its own state. Objects are commonly created using the new operator, and their methods operate on their state.",
        "key_points": ["Class is a blueprint", "Object is an instance", "Fields represent state", "Methods define behaviour"],
        "explanation": "A concise real-world or code example makes the distinction clear.",
    },
    "git": {
        "question": "What is the difference between git commit and git push?",
        "answer": "git commit records staged changes in the local repository history. git push transfers local commits to a remote repository or branch so that they are available to others. A commit does not automatically upload changes.",
        "key_points": ["Commit records changes locally", "Push sends commits to a remote", "Changes are staged before committing", "Remote branch receives pushed commits"],
        "explanation": "The candidate should understand local versus remote repository operations.",
    },
    "streamlit": {
        "question": "What is Streamlit, and how can it be used in a machine-learning project?",
        "answer": "Streamlit is a Python framework for creating interactive data apps. In an ML project it can provide file uploads, user inputs, model inference, metrics, charts and downloadable reports without building a separate front end from scratch.",
        "key_points": ["Python data-app framework", "Interactive widgets", "Connects UI to model inference", "Displays metrics and charts", "Supports downloads"],
        "explanation": "The candidate should connect Streamlit features to an actual application workflow.",
    },
    "computer vision": {
        "question": "What is the purpose of image preprocessing in computer vision?",
        "answer": "Image preprocessing prepares images for a model by applying operations such as resizing, normalization, color conversion, denoising or augmentation. It can standardize inputs, improve training stability and help models generalize, but transformations must preserve information relevant to the task.",
        "key_points": ["Resize and standardize dimensions", "Normalize pixel values", "Denoise or convert colour spaces when needed", "Augmentation can improve generalization", "Preserve task-relevant information"],
        "explanation": "Look for task-aware preprocessing rather than applying every transformation indiscriminately.",
    },
    "generative ai": {
        "question": "What is Generative AI, and how is it different from traditional predictive AI?",
        "answer": "Generative AI models learn patterns in data and produce new content such as text, images, audio or code. Traditional predictive systems are often designed to estimate labels, classes or numeric values. The distinction is about the output task; both rely on learned statistical patterns.",
        "key_points": ["Generates new content", "Can produce text, images, audio or code", "Predictive AI estimates labels or values", "Both learn patterns from data", "Outputs require evaluation"],
        "explanation": "A strong answer gives a practical example of each and notes that generated output can be incorrect.",
    },
}

GENERIC_QUESTIONS = [
    {
        "category": "Experience", "difficulty": "Medium", "skill": "projects",
        "question": "Describe one project from your resume. What problem did it solve, what was your contribution, and what was the outcome?",
        "answer": "A strong response should explain the problem, the candidate's individual responsibility, the tools and methods used, a challenge and how it was resolved, and a measurable or clearly described outcome. The answer must be based on the candidate's real project.",
        "key_points": ["Problem and objective", "Individual contribution", "Technology and approach", "Challenge and solution", "Outcome or learning"],
        "evaluation_focus": "Checks ownership, technical understanding and ability to communicate project work.",
    },
    {
        "category": "HR", "difficulty": "Easy", "skill": "communication",
        "question": "Tell me about yourself and explain why you are interested in this role.",
        "answer": "A good response briefly connects the candidate's education or experience, relevant skills and one or two examples to the role. It should explain a genuine motivation and avoid repeating the entire resume.",
        "key_points": ["Concise introduction", "Relevant background", "Evidence of relevant skills", "Specific interest in the role"],
        "evaluation_focus": "Assesses clarity, relevance, confidence and motivation.",
    },
    {
        "category": "HR", "difficulty": "Medium", "skill": "problem solving",
        "question": "Describe a difficult problem you faced and how you solved it.",
        "answer": "The candidate should describe the situation, define the problem, explain the options considered, justify the action taken and share the result or lesson learned. A structured STAR-style response can help.",
        "key_points": ["Situation and task", "Reasoning and options", "Action taken", "Result and learning"],
        "evaluation_focus": "Assesses structured thinking, ownership and reflection.",
    },
]


def _normalise(value):
    return re.sub(r"\s+", " ", str(value or "").lower()).strip()


def _unique(items):
    seen, output = set(), []
    for item in items:
        key = _normalise(item)
        if key and key not in seen:
            seen.add(key)
            output.append(item)
    return output


def _get_skills(skill_gap_result, resume_text, job_description):
    result = []
    if isinstance(skill_gap_result, dict):
        result.extend(skill_gap_result.get("matched_skills", []) or [])
        result.extend(skill_gap_result.get("missing_skills", []) or [])
        result.extend(skill_gap_result.get("required_skills", []) or [])
    combined = _normalise(resume_text + " " + job_description)
    for skill in QUESTION_BANK:
        if re.search(r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])", combined):
            result.append(skill)
    return _unique([str(x).lower() for x in result if x])


def _experience_question(experience_result):
    entries = (experience_result or {}).get("experience", []) if isinstance(experience_result, dict) else []
    if entries:
        roles = [str(e.get("role", "")).strip() for e in entries if isinstance(e, dict) and e.get("role")]
        role_text = ", ".join(roles[:3]) if roles else "your previous experience"
        return {
            "category": "Experience", "difficulty": "Medium", "skill": "experience",
            "question": f"Your resume mentions {role_text}. What were your main responsibilities and one significant achievement?",
            "answer": "The candidate should describe their actual responsibilities, personal contribution, tools used and a specific result. The interviewer should verify details against the resume and ask follow-up questions about the work described.",
            "key_points": ["Specific responsibilities", "Personal contribution", "Tools or methods used", "Achievement or measurable result", "Accurate and consistent timeline"],
            "evaluation_focus": "Checks depth, ownership and consistency of the experience claimed.",
        }
    return GENERIC_QUESTIONS[0].copy()


def generate_interview_questions(resume_text, job_description, skill_gap_result=None,
                                 experience_result=None, num_questions=10):
    """Return tailored interview questions; the user supplies the answers."""
    try:
        limit = max(1, min(int(num_questions), 30))
    except (TypeError, ValueError):
        limit = 10

    matched = set(_normalise(x) for x in (skill_gap_result or {}).get("matched_skills", [])) if isinstance(skill_gap_result, dict) else set()
    missing = set(_normalise(x) for x in (skill_gap_result or {}).get("missing_skills", [])) if isinstance(skill_gap_result, dict) else set()
    skills = _get_skills(skill_gap_result, resume_text, job_description)
    questions = []

    # Prefer matched skills first, then missing requirements, then other detected skills.
    ordered_skills = sorted(skills, key=lambda s: (0 if _normalise(s) in matched else 1 if _normalise(s) in missing else 2, s))
    for skill in ordered_skills:
        item = QUESTION_BANK.get(_normalise(skill))
        if not item:
            continue
        is_missing = _normalise(skill) in missing
        questions.append({
            "category": "Technical",
            "difficulty": "Easy" if is_missing else ("Hard" if _normalise(skill) in matched else "Medium"),
            "skill": skill,
            "question": item["question"],
            "answer": item["answer"],
            "key_points": item["key_points"],
            "explanation": item["explanation"],
            "evaluation_focus": item["explanation"],
        })

    # Add one experience and HR question without duplicating the skill question content.
    questions.append(_experience_question(experience_result))
    questions.extend([q.copy() for q in GENERIC_QUESTIONS[1:]])

    # Deduplicate by question text and respect requested count.
    unique = []
    seen = set()
    for question in questions:
        key = _normalise(question.get("question"))
        if key and key not in seen:
            seen.add(key)
            unique.append(question)
        if len(unique) >= limit:
            break

    # If only a few relevant skills exist, fill with distinct general questions.
    for fallback in GENERIC_QUESTIONS:
        if len(unique) >= limit:
            break
        key = _normalise(fallback["question"])
        if key not in seen:
            unique.append(fallback.copy())
            seen.add(key)

    # Do not expose answer keys or sample answers: the interviewer/candidate
    # enters the response in the Streamlit answer workspace.
    answer_fields = {"answer", "key_points", "explanation"}
    public_questions = [
        {key: value for key, value in question.items() if key not in answer_fields}
        for question in unique
    ]

    return {
        "candidate_interview_questions": public_questions,
        "total_questions": len(public_questions),
        "technical_questions": sum(q["category"] == "Technical" for q in public_questions),
        "skill_gap_questions": sum(_normalise(q.get("skill")) in missing for q in public_questions),
        "experience_questions": sum(q["category"] == "Experience" for q in public_questions),
        "hr_questions": sum(q["category"] == "HR" for q in public_questions),
        "required_skills": skills,
        "note": "Questions are selected from a structured question bank. Type the candidate's responses in the Interview Answer Workspace. This version does not use a live generative LLM.",
    }
