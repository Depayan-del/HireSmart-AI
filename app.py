
import streamlit as st
import pandas as pd

from src.pdf_parser import extract_pdf_text
from src.ranker import rank_candidates
from src.exporter import export_rankings_to_csv
from src.category_predictor import predict_resume_category
from src.skill_extractor import extract_skills
from src.semantic_skill_analyzer import analyze_resume_skills
from src.resume_ner import analyze_resume_information
from src.experience_analyzer import analyze_experience
from src.skill_gap_analyzer import analyze_skill_gap
from src.interview_generator import generate_interview_questions


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="HireSmart AI",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def display_category_prediction(prediction_result):

    if not prediction_result:
        st.info("Resume category prediction is unavailable.")
        return

    st.success(
        f"Predicted Category: "
        f"{prediction_result.get('predicted_category', 'Unknown')}"
    )

    top_predictions = prediction_result.get("top_predictions", [])

    if top_predictions:

        prediction_df = pd.DataFrame(top_predictions)

        prediction_df.columns = [
            "Predicted Category",
            "Estimated Probability (%)"
        ]

        st.dataframe(
            prediction_df,
            width="stretch",
            hide_index=True
        )

    st.caption(
        "Model-estimated probabilities are not hiring suitability scores."
    )


def display_ner_information(info):

    fields = [
        ("Candidate Name", "name"),
        ("Email Addresses", "emails"),
        ("Phone Numbers", "phones"),
        ("Organizations", "organizations"),
        ("Locations", "locations"),
        ("Dates", "dates"),
        ("Education", "education"),
        ("Job Titles", "job_titles"),
        ("Other Entities", "other_entities")
    ]

    for label, key in fields:

        values = info.get(key, [])

        st.write(f"**{label}:**")

        if values:
            st.write(", ".join(values))
        else:
            st.write("Not detected")


def normalize_semantic_skills(skill_result):

    normalized = []

    for item in skill_result.get("skills", []):

        if isinstance(item, dict):

            normalized.append({
                "Skill": item.get(
                    "skill",
                    item.get("name", "Unknown")
                ),
                "Type": item.get("type", "Unknown"),
                "Verified Mention": item.get("verified", False),
                "Evidence": item.get("evidence", "")
            })

        else:

            normalized.append({
                "Skill": str(item),
                "Type": "Unknown",
                "Verified Mention": False,
                "Evidence": ""
            })

    return normalized


# ==========================================
# EXPERIENCE INTELLIGENCE DISPLAY
# ==========================================

def display_experience_analysis(experience_result):

    if not experience_result:
        st.info("Experience analysis is unavailable.")
        return

    total_months = experience_result.get(
        "total_experience_months", 0
    )

    total_years = experience_result.get(
        "total_experience_years", 0
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Experience",
        f"{total_years:.1f} Years"
    )

    col2.metric(
        "Experience in Months",
        f"{total_months} Months"
    )

    st.write("#### 💼 Work Experience")

    experience_entries = experience_result.get(
        "experience", []
    )

    if experience_entries:

        for index, entry in enumerate(experience_entries, start=1):

            role = entry.get("role", "Role not detected")
            company = entry.get("company", [])
            start_date = entry.get("start_date", "Unknown")
            end_date = entry.get("end_date", "Unknown")
            duration_months = entry.get("duration_months", 0)
            duration_years = entry.get("duration_years", 0)

            if isinstance(company, list):
                company_name = ", ".join(company)
            else:
                company_name = str(company)

            with st.container(border=True):

                st.write(f"**Experience {index}: {role}**")

                st.write(f"**Company:** {company_name or 'Not detected'}")

                st.write(
                    f"**Employment Period:** "
                    f"{start_date} - {end_date}"
                )

                st.write(
                    f"**Duration:** "
                    f"{duration_months} months "
                    f"({duration_years:.1f} years)"
                )

                evidence = entry.get("evidence", "")

                if evidence:

                    with st.expander("View extracted evidence"):
                        st.write(evidence)

    else:

        st.info("No work experience entries were detected.")

    st.divider()

    st.write("#### 🎓 Education Intelligence")

    education_details = experience_result.get(
        "education_details", []
    )

    if education_details:

        for education in education_details:

            degrees = education.get("degree", [])
            graduation_years = education.get(
                "graduation_years", []
            )
            study_period = education.get(
                "study_period", []
            )

            st.write(
                "**Degree:** "
                + (
                    ", ".join(degrees)
                    if isinstance(degrees, list)
                    else str(degrees)
                )
            )

            st.write(
                "**Study Period:** "
                + (
                    ", ".join(study_period)
                    if isinstance(study_period, list)
                    else str(study_period)
                )
            )

            st.write(
                "**Graduation Year:** "
                + (
                    ", ".join(graduation_years)
                    if isinstance(graduation_years, list)
                    else str(graduation_years)
                )
            )

            evidence = education.get("evidence", "")

            if evidence:
                st.caption(f"Evidence: {evidence}")

    else:

        st.info("No detailed education information was detected.")

    all_graduation_years = experience_result.get(
        "graduation_years", []
    )

    if all_graduation_years:

        st.write(
            "**Detected Graduation Years:** "
            + ", ".join(all_graduation_years)
        )

    st.caption(
        "Experience and education details are extracted from resume text "
        "and should be verified by a human reviewer."
    )


# ==========================================
# SKILL GAP ANALYSIS DISPLAY
# ==========================================

def display_skill_gap_analysis(skill_gap_result):

    if not skill_gap_result:
        st.info("Skill gap analysis is unavailable.")
        return

    summary = skill_gap_result.get("summary", {})

    coverage = skill_gap_result.get(
        "skill_coverage_percentage",
        skill_gap_result.get("skill_coverage", 0)
    )

    required_count = summary.get(
        "required",
        skill_gap_result.get("total_required_skills", 0)
    )

    matched_count = summary.get(
        "matched",
        skill_gap_result.get("total_matched_skills", 0)
    )

    missing_count = summary.get(
        "missing",
        skill_gap_result.get("total_missing_skills", 0)
    )

    st.write("#### 📊 Skill Coverage")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Required Skills", required_count)
    col2.metric("Matched Skills", matched_count)
    col3.metric("Missing Skills", missing_count)
    col4.metric("Skill Coverage", f"{coverage:.2f}%")

    st.progress(
        min(max(float(coverage) / 100.0, 0.0), 1.0)
    )

    st.divider()

    # Matched skills

    st.write("#### ✅ Matched Skills")

    matched_skills = skill_gap_result.get(
        "matched_skills", []
    )

    if matched_skills:
        st.success(", ".join(matched_skills))
    else:
        st.info("No exact matching skills were detected.")

    # Missing skills

    st.write("#### ❌ Missing Skills")

    missing_skills = skill_gap_result.get(
        "missing_skills", []
    )

    if missing_skills:
        st.warning(", ".join(missing_skills))
    else:
        st.success("No missing required skills were detected.")

    # Related skills

    st.write("#### 💡 Related Semantic Skills")

    related_skills = skill_gap_result.get(
        "related_skills", []
    )

    if related_skills:

        related_names = []

        for item in related_skills:

            if isinstance(item, dict):

                related_names.append(
                    item.get(
                        "skill",
                        item.get("name", str(item))
                    )
                )

            else:

                related_names.append(str(item))

        st.write(", ".join(related_names))

        st.caption(
            "Related skills are suggestions and are not counted "
            "as confirmed matches."
        )

    else:

        st.info("No additional related skills were identified.")

    # Recommendations

    st.divider()

    st.write("#### 🎯 Personalized Skill Improvement Recommendations")

    recommendations = skill_gap_result.get(
        "recommendations", []
    )

    if recommendations:

        for recommendation in recommendations:

            if isinstance(recommendation, dict):

                skill = recommendation.get(
                    "skill", "Skill"
                )

                category = recommendation.get(
                    "category", "General"
                )

                priority = recommendation.get(
                    "priority", "Medium"
                )

                description = recommendation.get(
                    "recommendation",
                    "Practise this skill and build a project."
                )

                st.write(f"**{skill}**")

                st.write(
                    f"Category: {category} | "
                    f"Priority: {priority}"
                )

                st.write(description)

            else:

                st.write(f"- {recommendation}")

    else:

        st.info("No skill improvement recommendations available.")

    note = skill_gap_result.get("note")

    if note:
        st.caption(note)


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("🤖 HireSmart AI")

st.subheader(
    "AI-Powered Resume Screening and Job Compatibility Analysis"
)

st.write(
    "Analyze candidate resumes using Artificial Intelligence, "
    "Natural Language Processing and Machine Learning."
)

st.divider()


# ==========================================
# ANALYSIS MODE
# ==========================================

st.header("⚙️ Select Analysis Mode")

analysis_mode = st.radio(
    "Choose how you want to analyze resumes:",
    [
        "Job-Based Screening",
        "Resume-Only Analysis"
    ],
    horizontal=True
)

job_description = ""

if analysis_mode == "Job-Based Screening":

    st.header("📄 Job Description")

    job_description = st.text_area(
        "Enter the job description:",
        height=200,
        placeholder=(
            "Example: We are looking for a Python Developer "
            "with knowledge of Machine Learning, SQL, NLP "
            "and Data Analysis."
        )
    )

else:

    st.header("📄 Resume-Only Analysis")

    st.info(
        "Upload resumes without entering a job description. "
        "HireSmart AI will predict resume categories, analyze "
        "skills, extract candidate information and estimate "
        "professional experience."
    )


# ==========================================
# RESUME UPLOAD
# ==========================================

st.header("📂 Upload Candidate Resumes")

uploaded_files = st.file_uploader(
    "Upload multiple PDF resumes",
    type=["pdf"],
    accept_multiple_files=True
)

st.caption(
    "You can upload multiple PDF resumes at the same time."
)


# ==========================================
# INTERVIEW ANSWER SESSION STORAGE
# ==========================================

if "interview_sessions" not in st.session_state:
    st.session_state["interview_sessions"] = {}


# ==========================================
# ANALYZE BUTTON
# ==========================================

if st.button("🚀 Analyze Candidates", type="primary"): 

    # --------------------------------------
    # VALIDATION
    # --------------------------------------

    if not uploaded_files:

        st.warning("Please upload at least one resume.")

    elif (
        analysis_mode == "Job-Based Screening"
        and not job_description.strip()
    ):

        st.warning("Please enter a job description.")

    else:

        # A new analysis starts a fresh interview-answer session.
        st.session_state["interview_sessions"] = {}
        for state_key in list(st.session_state.keys()):
            if str(state_key).startswith("candidate_answer_"):
                del st.session_state[state_key]

        candidates = []
        category_predictions = {}
        resume_skills = {}
        advanced_skills = {}
        resume_information = {}
        experience_analysis = {}
        skill_gap_results = {}

        # Keep the original resume text available
        # for the skill gap analysis.

        resume_text_by_name = {}

        st.header("📑 Resume Processing")

        progress_bar = st.progress(0.0)
        status_text = st.empty()

        total_files = len(uploaded_files)

        # ==================================
        # PROCESS RESUMES
        # ==================================

        for index, uploaded_file in enumerate(uploaded_files):

            candidate_name = uploaded_file.name

            status_text.write(
                f"Processing: {candidate_name}"
            )

            try:

                parsed = extract_pdf_text(
                    uploaded_file.getvalue()
                )

                resume_text = parsed.get("text", "")

                if not resume_text or not resume_text.strip():

                    st.warning(
                        f"No readable text found in {candidate_name}"
                    )

                else:

                    candidates.append({
                        "name": candidate_name,
                        "resume_text": resume_text
                    })

                    resume_text_by_name[candidate_name] = resume_text

                    # ------------------------------
                    # RANDOM FOREST CATEGORY MODEL
                    # ------------------------------

                    try:

                        category_predictions[candidate_name] = (
                            predict_resume_category(resume_text)
                        )

                    except Exception as error:

                        st.warning(
                            f"Category prediction failed for "
                            f"{candidate_name}: {error}"
                        )

                    # ------------------------------
                    # EXISTING RULE-BASED SKILLS
                    # ------------------------------

                    try:

                        resume_skills[candidate_name] = (
                            extract_skills(resume_text)
                        )

                    except Exception as error:

                        st.warning(
                            f"Basic skill extraction failed for "
                            f"{candidate_name}: {error}"
                        )

                    # ------------------------------
                    # ADVANCED SEMANTIC SKILL ANALYSIS
                    # ------------------------------

                    if analysis_mode == "Resume-Only Analysis":

                        try:

                            advanced_skills[candidate_name] = (
                                analyze_resume_skills(resume_text)
                            )

                        except Exception as error:

                            st.warning(
                                f"Advanced skill analysis failed for "
                                f"{candidate_name}: {error}"
                            )

                        # ------------------------------
                        # SPACY NER INFORMATION EXTRACTION
                        # ------------------------------

                        try:

                            resume_information[candidate_name] = (
                                analyze_resume_information(resume_text)
                            )

                        except Exception as error:

                            st.warning(
                                f"NER extraction failed for "
                                f"{candidate_name}: {error}"
                            )

                        # ------------------------------
                        # EXPERIENCE INTELLIGENCE
                        # ------------------------------

                        try:

                            experience_analysis[candidate_name] = (
                                analyze_experience(resume_text)
                            )

                        except Exception as error:

                            st.warning(
                                f"Experience analysis failed for "
                                f"{candidate_name}: {error}"
                            )

            except Exception as error:

                st.error(
                    f"Could not process {candidate_name}: {error}"
                )

            progress_bar.progress(
                float(index + 1) / float(total_files)
            )

        status_text.success("Resume processing completed!")

        # ==================================
        # CHECK PROCESSED RESUMES
        # ==================================

        if not candidates:

            st.error("No readable resumes were found.")

        else:

            st.success(
                f"Successfully processed {len(candidates)} resume(s)."
            )

            # ==========================================
            # MODE 1: RESUME-ONLY ANALYSIS
            # ==========================================

            if analysis_mode == "Resume-Only Analysis":

                st.divider()

                st.header("📊 Resume-Only Analysis Dashboard")

                total_candidates = len(candidates)

                total_basic_skills = sum(
                    len(
                        resume_skills.get(
                            candidate["name"], {}
                        ).get("skills", [])
                    )
                    for candidate in candidates
                )

                total_advanced_skills = sum(
                    result.get("total_skills", 0)
                    for result in advanced_skills.values()
                )

                predicted_count = len(category_predictions)

                experience_count = len(experience_analysis)

                col1, col2, col3, col4, col5 = st.columns(5)

                col1.metric(
                    "Total Resumes",
                    total_candidates
                )

                col2.metric(
                    "Categories Predicted",
                    predicted_count
                )

                col3.metric(
                    "Basic Skills Detected",
                    total_basic_skills
                )

                col4.metric(
                    "Advanced Skills Identified",
                    total_advanced_skills
                )

                col5.metric(
                    "Experience Profiles",
                    experience_count
                )

                st.divider()

                st.header("🔍 Individual Resume Analysis")

                # ==================================
                # INDIVIDUAL RESUME PROFILES
                # ==================================

                for candidate in candidates:

                    candidate_name = candidate["name"]

                    prediction_result = category_predictions.get(
                        candidate_name
                    )

                    basic_skill_result = resume_skills.get(
                        candidate_name,
                        {}
                    )

                    advanced_result = advanced_skills.get(
                        candidate_name,
                        {}
                    )

                    ner_result = resume_information.get(
                        candidate_name,
                        {}
                    )

                    experience_result = experience_analysis.get(
                        candidate_name,
                        {}
                    )

                    with st.container(border=True):

                        st.subheader(f"📄 {candidate_name}")

                        # ------------------------------
                        # CATEGORY PREDICTION
                        # ------------------------------

                        st.write("### 🤖 AI Resume Category Prediction")

                        display_category_prediction(
                            prediction_result
                        )

                        st.divider()

                        # ------------------------------
                        # ADVANCED SKILL ANALYSIS
                        # ------------------------------

                        st.write("### 🧠 Advanced AI Skill Analysis")

                        semantic_rows = normalize_semantic_skills(
                            advanced_result
                        )

                        if semantic_rows:

                            semantic_df = pd.DataFrame(semantic_rows)

                            st.metric(
                                "Total Skills Identified",
                                len(semantic_rows)
                            )

                            st.dataframe(
                                semantic_df,
                                width="stretch",
                                hide_index=True
                            )

                            st.caption(
                                "Exact matches indicate that a skill "
                                "was mentioned in the resume. Semantic "
                                "suggestions are model-generated and "
                                "require human verification. Neither "
                                "proves actual proficiency."
                            )

                        else:

                            st.info(
                                "No advanced skills were identified "
                                "or the analysis was unavailable."
                            )

                        st.divider()

                        # ------------------------------
                        # EXACT SKILLS
                        # ------------------------------

                        st.write("### ✅ Explicitly Mentioned Skills")

                        exact_skills = advanced_result.get(
                            "exact_skills", []
                        )

                        if exact_skills:

                            st.write(", ".join(exact_skills))

                        else:

                            st.info(
                                "No exact skills from the current "
                                "skill database were detected."
                            )

                        st.divider()

                        # ------------------------------
                        # SEMANTIC SUGGESTIONS
                        # ------------------------------

                        st.write("### 💡 AI Semantic Skill Suggestions")

                        suggested_skills = advanced_result.get(
                            "semantic_skills", []
                        )

                        if suggested_skills:

                            suggestion_names = []

                            for item in suggested_skills:

                                if isinstance(item, dict):

                                    suggestion_names.append(
                                        item.get(
                                            "skill",
                                            item.get("name", "Unknown")
                                        )
                                    )

                                else:

                                    suggestion_names.append(str(item))

                            st.write(
                                ", ".join(suggestion_names)
                            )

                            st.caption(
                                "These are possible semantic matches, "
                                "not confirmed candidate skills."
                            )

                        else:

                            st.info(
                                "No additional semantic suggestions "
                                "were generated."
                            )

                        st.divider()

                        # ------------------------------
                        # EXPERIENCE INTELLIGENCE
                        # ------------------------------

                        st.write("### 💼 AI Experience Intelligence")

                        display_experience_analysis(
                            experience_result
                        )

                        st.divider()

                        # ------------------------------
                        # BASIC SKILL GROUPS
                        # ------------------------------

                        with st.expander(
                            "📚 View Basic Skills Grouped by Category"
                        ):

                            by_category = basic_skill_result.get(
                                "by_category", {}
                            )

                            if by_category:

                                for category, skills in by_category.items():

                                    st.write(f"**{category}**")

                                    st.write(", ".join(skills))

                            else:

                                st.info(
                                    "No basic skill categories detected."
                                )

                            st.caption(
                                "These groups use the predefined "
                                "skill aliases in HireSmart AI."
                            )

                        st.divider()

                        # ------------------------------
                        # NER INFORMATION
                        # ------------------------------

                        st.write("### 👤 Candidate Information Extraction")

                        if ner_result:

                            display_ner_information(ner_result)

                        else:

                            st.info(
                                "Candidate information extraction "
                                "is unavailable."
                            )

                # ======================================
                # RESUME-ONLY CSV REPORT
                # ======================================

                st.divider()

                st.header("📥 Download Resume Analysis Report")

                report_data = []

                for candidate in candidates:

                    candidate_name = candidate["name"]

                    prediction = category_predictions.get(
                        candidate_name, {}
                    )

                    basic_result = resume_skills.get(
                        candidate_name, {}
                    )

                    advanced_result = advanced_skills.get(
                        candidate_name, {}
                    )

                    info = resume_information.get(
                        candidate_name, {}
                    )

                    experience_result = experience_analysis.get(
                        candidate_name, {}
                    )

                    semantic_rows = normalize_semantic_skills(
                        advanced_result
                    )

                    experience_entries = experience_result.get(
                        "experience", []
                    )

                    experience_roles = [
                        entry.get("role", "")
                        for entry in experience_entries
                    ]

                    experience_companies = []

                    for entry in experience_entries:

                        company = entry.get("company", [])

                        if isinstance(company, list):
                            experience_companies.extend(company)
                        elif company:
                            experience_companies.append(str(company))

                    report_data.append({

                        "Candidate": candidate_name,

                        "Predicted Category": prediction.get(
                            "predicted_category",
                            "Unavailable"
                        ),

                        "Name": ", ".join(info.get("name", [])),

                        "Email": ", ".join(info.get("emails", [])),

                        "Phone": ", ".join(info.get("phones", [])),

                        "Organizations": ", ".join(
                            info.get("organizations", [])
                        ),

                        "Locations": ", ".join(
                            info.get("locations", [])
                        ),

                        "Education": ", ".join(
                            info.get("education", [])
                        ),

                        "Job Titles": ", ".join(
                            info.get("job_titles", [])
                        ),

                        "Total Experience (Years)": experience_result.get(
                            "total_experience_years", 0
                        ),

                        "Total Experience (Months)": experience_result.get(
                            "total_experience_months", 0
                        ),

                        "Experience Roles": ", ".join(
                            experience_roles
                        ),

                        "Experience Companies": ", ".join(
                            experience_companies
                        ),

                        "Graduation Years": ", ".join(
                            experience_result.get(
                                "graduation_years", []
                            )
                        ),

                        "Basic Skills": ", ".join(
                            basic_result.get("skills", [])
                        ),

                        "Advanced Skills": ", ".join(
                            row["Skill"] for row in semantic_rows
                        ),

                        "Exact Skills": ", ".join(
                            advanced_result.get("exact_skills", [])
                        ),

                        "Semantic Suggestions": ", ".join(
                            str(item.get("skill", item.get("name", "")))
                            if isinstance(item, dict)
                            else str(item)
                            for item in advanced_result.get(
                                "semantic_skills", []
                            )
                        )

                    })

                report_df = pd.DataFrame(report_data)

                st.dataframe(
                    report_df,
                    width="stretch",
                    hide_index=True
                )

                csv_data = report_df.to_csv(
                    index=False
                ).encode("utf-8-sig")

                st.download_button(
                    label="📥 Download Complete Resume Analysis CSV",
                    data=csv_data,
                    file_name="HireSmart_AI_Advanced_Resume_Analysis.csv",
                    mime="text/csv"
                )

            # ==========================================
            # MODE 2: JOB-BASED SCREENING
            # ==========================================

            else:

                st.divider()

                st.header("🏆 Job-Based Candidate Screening")

                # ------------------------------
                # AI MATCHING AND RANKING
                # ------------------------------

                with st.spinner(
                    "AI is analyzing candidate compatibility..."
                ):

                    ranked_results = rank_candidates(
                        candidates,
                        job_description
                    )

                if not ranked_results:

                    st.warning(
                        "No candidates could be analyzed."
                    )

                else:

                    # ------------------------------
                    # SKILL GAP ANALYSIS
                    # ------------------------------

                    st.header("🧩 AI Skill Gap Analysis")

                    st.write(
                        "Compare each candidate's resume with the job "
                        "description to identify exact skill matches, "
                        "missing skills and improvement recommendations."
                    )

                    for candidate in ranked_results:

                        candidate_name = candidate["name"]

                        resume_text = resume_text_by_name.get(
                            candidate_name, ""
                        )

                        try:

                            skill_gap_results[candidate_name] = (
                                analyze_skill_gap(
                                    resume_text,
                                    job_description
                                )
                            )

                        except Exception as error:

                            st.warning(
                                f"Skill gap analysis failed for "
                                f"{candidate_name}: {error}"
                            )

                    for candidate in ranked_results:

                        candidate_name = candidate["name"]

                        with st.expander(
                            f"🧩 Skill Gap: {candidate_name}"
                        ):

                            display_skill_gap_analysis(
                                skill_gap_results.get(candidate_name, {})
                            )

                    # ------------------------------
                    # ANALYTICS DASHBOARD
                    # ------------------------------

                    st.header("📊 Candidate Analytics Dashboard")

                    total_candidates = len(ranked_results)

                    average_score = sum(
                        float(candidate["score"])
                        for candidate in ranked_results
                    ) / total_candidates

                    top_candidate = ranked_results[0]

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Candidates",
                        total_candidates
                    )

                    col2.metric(
                        "Average Match Score",
                        f"{average_score:.2f}%"
                    )

                    col3.metric(
                        "Top Candidate",
                        top_candidate["name"],
                        f"{float(top_candidate['score']):.2f}%"
                    )

                    # ------------------------------
                    # CANDIDATE COMPARISON
                    # ------------------------------

                    st.subheader("📋 Candidate Comparison")

                    dashboard_data = []

                    for candidate in ranked_results:

                        dashboard_data.append({

                            "Rank": candidate["rank"],

                            "Candidate": candidate["name"],

                            "Final Score": float(candidate["score"]),

                            "Semantic Score": float(
                                candidate["semantic_score"]
                            ),

                            "Skill Score": float(
                                candidate["skill_score"]
                            )

                        })

                    dashboard_df = pd.DataFrame(dashboard_data)

                    st.dataframe(
                        dashboard_df,
                        width="stretch",
                        hide_index=True
                    )

                    # ------------------------------
                    # CANDIDATE SCORE CHART
                    # ------------------------------

                    st.subheader("📈 Candidate Score Comparison")

                    chart_df = dashboard_df[
                        ["Candidate", "Final Score"]
                    ].set_index("Candidate")

                    st.bar_chart(chart_df)

                    st.divider()

                    # ------------------------------
                    # DETAILED CANDIDATE ANALYSIS
                    # ------------------------------

                    st.header("🏆 Detailed Candidate Analysis")

                    for candidate in ranked_results:

                        with st.container(border=True):

                            candidate_name = candidate["name"]

                            st.subheader(
                                f"Rank {candidate['rank']}: "
                                f"{candidate_name}"
                            )

                            # Overall match score

                            score = float(candidate["score"])

                            st.metric(
                                "Overall Match Score",
                                f"{score:.2f}%"
                            )

                            st.progress(
                                min(max(score / 100.0, 0.0), 1.0)
                            )

                            # Category prediction

                            st.divider()

                            st.write(
                                "### 🤖 AI Resume Category Prediction"
                            )

                            display_category_prediction(
                                category_predictions.get(candidate_name)
                            )

                            # Compatibility scores

                            st.divider()

                            st.write("### 📊 Compatibility Scores")

                            col1, col2 = st.columns(2)

                            col1.metric(
                                "Semantic Similarity",
                                f"{float(candidate['semantic_score']):.2f}%"
                            )

                            col2.metric(
                                "Skill Match",
                                f"{float(candidate['skill_score']):.2f}%"
                            )

                            # Matched skills

                            st.write("### ✅ Matched Skills")

                            matched_skills = candidate["matched_skills"]

                            if matched_skills:

                                st.success(", ".join(matched_skills))

                            else:

                                st.info(
                                    "No matching skills identified."
                                )

                            # Missing skills

                            st.write("### ❌ Missing Skills")

                            missing_skills = candidate["missing_skills"]

                            if missing_skills:

                                st.warning(", ".join(missing_skills))

                            else:

                                st.success(
                                    "No identified missing skills."
                                )

                            # Recommendations

                            st.write("### 💡 Recommendations")

                            for recommendation in candidate[
                                "recommendations"
                            ]:

                                st.write(f"- {recommendation}")

                            # ------------------------------
                            # AI INTERVIEW QUESTION GENERATOR
                            # ------------------------------

                            resume_text = resume_text_by_name.get(
                                candidate_name, ""
                            )

                            candidate_skill_gap = skill_gap_results.get(
                                candidate_name, {}
                            )

                            try:
                                candidate_experience = analyze_experience(
                                    resume_text
                                )

                                interview_result = generate_interview_questions(
                                    resume_text=resume_text,
                                    job_description=job_description,
                                    skill_gap_result=candidate_skill_gap,
                                    experience_result=candidate_experience,
                                    num_questions=10
                                )

                                questions = interview_result.get(
                                    "candidate_interview_questions", []
                                )

                                if questions:
                                    st.session_state["interview_sessions"][candidate_name] = {
                                        "questions": questions,
                                        "note": interview_result.get("note", "")
                                    }
                                    st.success(
                                        f"Generated {len(questions)} interview questions. "
                                        "Type the candidate's answers in the workspace below."
                                    )
                                else:
                                    st.info(
                                        "No interview questions could be generated "
                                        "for this candidate."
                                    )

                            except Exception as error:
                                st.warning(
                                    "Interview question generation failed for "
                                    f"{candidate_name}: {error}"
                                )

                    # ------------------------------
                    # RANKING CSV EXPORT
                    # ------------------------------

                    st.divider()

                    st.header("📥 Download Candidate Report")

                    csv_data = export_rankings_to_csv(
                        ranked_results
                    )

                    st.download_button(
                        label="Download Rankings as CSV",
                        data=csv_data,
                        file_name="HireSmart_AI_Candidate_Rankings.csv",
                        mime="text/csv"
                    )


# ==========================================
# INTERVIEW ANSWER INPUT WORKSPACE
# ==========================================

if st.session_state.get("interview_sessions"):
    st.divider()
    st.header("✍️ Interview Answer Workspace")
    st.write(
        "Read each generated question and type the candidate's answer in the "
        "text box. No expected or model answers are provided. Your typed responses "
        "remain available while this Streamlit session is open."
    )

    for candidate_name, session_data in st.session_state["interview_sessions"].items():
        questions = session_data.get("questions", [])
        with st.expander(
            f"🧑‍💼 {candidate_name} — {len(questions)} interview questions",
            expanded=True
        ):
            answer_report = [
                "HIRESMART AI - INTERVIEW QUESTIONS AND CANDIDATE ANSWERS",
                f"Candidate: {candidate_name}",
                "=" * 70,
                ""
            ]

            for question_index, question in enumerate(questions, start=1):
                question_text = question.get("question", "Question unavailable")
                category = question.get("category", "General")
                difficulty = question.get("difficulty", "Medium")
                skill = question.get("skill", "General")
                evaluation_focus = question.get(
                    "evaluation_focus",
                    question.get("explanation", "")
                )

                st.markdown(f"**Q{question_index}. {question_text}**")
                st.caption(f"{category} | {difficulty} | Skill: {skill}")
                if evaluation_focus:
                    st.caption(f"Interviewer focus: {evaluation_focus}")

                typed_answer = st.text_area(
                    f"Type answer for Q{question_index}",
                    key=f"candidate_answer_{candidate_name}_{question_index}",
                    height=120,
                    placeholder="Type the candidate's answer here..."
                )

                answer_report.extend([
                    f"Q{question_index}. {question_text}",
                    f"Category: {category} | Difficulty: {difficulty} | Skill: {skill}",
                    f"Interviewer focus: {evaluation_focus}",
                    "Candidate Answer:",
                    typed_answer.strip() if typed_answer.strip() else "[No answer entered]",
                    "",
                    "-" * 70,
                    ""
                ])

                if question_index < len(questions):
                    st.divider()

            st.download_button(
                label="📥 Download Questions and Candidate Answers",
                data="\n".join(answer_report).encode("utf-8"),
                file_name=f"{candidate_name.rsplit('.', 1)[0]}_Interview_Responses.txt",
                mime="text/plain",
                key=f"interview_responses_download_{candidate_name}"
            )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "HireSmart AI | AI-Powered Resume Screening "
    "and Job Compatibility Analysis System"
)

st.caption(
    "This system supports recruiter review. AI predictions, "
    "extracted information and scores should not be used as "
    "the sole basis for hiring decisions."
)
