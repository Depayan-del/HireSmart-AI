
import re
import calendar
from datetime import date

from src.resume_ner import (
    get_ner_model,
    JOB_TITLES,
    EDUCATION_KEYWORDS
)


# ==========================================
# DATE PATTERNS
# ==========================================

MONTH_PATTERN = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
    r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?"
)

DATE_POINT = (
    rf"(?:"
    rf"(?:{MONTH_PATTERN})\.?\s+\d{{4}}"
    rf"|"
    rf"\d{{1,2}}[/-]\d{{4}}"
    rf"|"
    rf"\d{{4}}"
    rf")"
)

DATE_RANGE_PATTERN = re.compile(
    rf"(?P<start>{DATE_POINT})\s*"
    rf"(?:-|–|—|to|till|until)\s*"
    rf"(?P<end>Present|Current|Now|{DATE_POINT})",
    re.IGNORECASE
)


# ==========================================
# SECTION HEADINGS
# ==========================================

EXPERIENCE_HEADINGS = {
    "experience",
    "work experience",
    "professional experience",
    "employment history",
    "work history",
    "career history",
    "internship experience"
}

EDUCATION_HEADINGS = {
    "education",
    "academic background",
    "educational background",
    "academic qualifications",
    "qualification",
    "qualifications"
}

SECTION_HEADINGS = EXPERIENCE_HEADINGS | EDUCATION_HEADINGS | {
    "skills",
    "technical skills",
    "projects",
    "certifications",
    "achievements",
    "summary",
    "objective",
    "personal details",
    "contact",
    "declaration",
    "languages",
    "interests",
    "references"
}


# ==========================================
# TEXT UTILITIES
# ==========================================

def normalize_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def get_lines(text):
    return [
        normalize_text(line)
        for line in (text or "").splitlines()
        if normalize_text(line)
    ]


def normalize_heading(line):
    line = re.sub(r"^[\W\d]+", "", line)
    line = re.sub(r"[:|]+$", "", line)
    return normalize_text(line).casefold()


def extract_sections(text):

    sections = {
        "experience": [],
        "education": []
    }

    current_section = None

    for line in get_lines(text):

        heading = normalize_heading(line)

        if heading in EXPERIENCE_HEADINGS:
            current_section = "experience"
            continue

        if heading in EDUCATION_HEADINGS:
            current_section = "education"
            continue

        if heading in SECTION_HEADINGS:
            current_section = None
            continue

        if current_section:
            sections[current_section].append(line)

    return {
        key: "\n".join(value)
        for key, value in sections.items()
    }


# ==========================================
# DATE PARSING
# ==========================================

def parse_date(value):

    value = normalize_text(value).replace(".", "")

    if value.casefold() in {"present", "current", "now"}:
        today = date.today()
        return today.year, today.month

    month_names = {
        name.casefold(): number
        for number, name in enumerate(calendar.month_name)
        if name
    }

    month_names.update({
        name.casefold(): number
        for number, name in enumerate(calendar.month_abbr)
        if name
    })

    match = re.fullmatch(
        rf"({MONTH_PATTERN})\s+(\d{{4}})",
        value,
        re.IGNORECASE
    )

    if match:
        month = match.group(1).casefold()
        month = month_names.get(month[:3], 1)
        year = int(match.group(2))
        return year, month

    match = re.fullmatch(r"(\d{1,2})[/-](\d{4})", value)

    if match:
        month = int(match.group(1))
        year = int(match.group(2))

        if 1 <= month <= 12:
            return year, month

    if re.fullmatch(r"\d{4}", value):
        return int(value), 1

    return None


def calculate_duration(start_date, end_date):

    start = parse_date(start_date)
    end = parse_date(end_date)

    if not start or not end:
        return None

    start_year, start_month = start
    end_year, end_month = end

    if (end_year, end_month) < (start_year, start_month):
        return None

    months = (
        (end_year - start_year) * 12
        + end_month - start_month
    )

    return months + 1


# ==========================================
# DATE RANGE EXTRACTION
# ==========================================

def extract_date_ranges(text):

    results = []

    if not text:
        return results

    for match in DATE_RANGE_PATTERN.finditer(text):

        start = match.group("start")
        end = match.group("end")

        duration = calculate_duration(start, end)

        if duration is None:
            continue

        results.append({
            "start_date": start,
            "end_date": end,
            "duration_months": duration,
            "duration_years": round(duration / 12, 2)
        })

    return results


# ==========================================
# JOB ROLE EXTRACTION
# ==========================================

def extract_role(text):

    if not text:
        return ""

    for title in sorted(JOB_TITLES, key=len, reverse=True):

        pattern = (
            r"(?<!\w)"
            + re.escape(title)
            + r"(?!\w)"
        )

        match = re.search(pattern, text, re.IGNORECASE)

        if match:
            return match.group(0)

    return ""


# ==========================================
# COMPANY EXTRACTION
# ==========================================

DESCRIPTION_STARTERS = {
    "worked", "developed", "created", "built",
    "designed", "managed", "implemented",
    "responsible", "performed", "analyzed",
    "assisted", "collaborated", "using",
    "working", "helped", "contributed",
    "improved", "maintained", "deployed"
}


def extract_company(text):

    if not text:
        return []

    companies = []

    lines = get_lines(text)

    for line in lines:

        # Remove date ranges if present on the same line.
        candidate = DATE_RANGE_PATTERN.sub("", line).strip()

        candidate = candidate.strip(" -–—|,:;")

        if not candidate:
            continue

        # Ignore lines containing a recognized job title.
        if extract_role(candidate):
            continue

        # Ignore descriptions and responsibility statements.
        first_word = candidate.split()[0].casefold().strip(".,:")

        if first_word in DESCRIPTION_STARTERS:
            continue

        # Ignore education-related lines.
        if any(
            re.search(
                r"(?<!\w)" + re.escape(keyword) + r"(?!\w)",
                candidate,
                re.IGNORECASE
            )
            for keyword in EDUCATION_KEYWORDS
        ):
            continue

        if len(candidate.split()) > 6:
            continue

        if len(candidate) > 60:
            continue

        # Ignore contact information and URLs.
        if "@" in candidate or "://" in candidate:
            continue

        # Reject generic headings.
        if normalize_heading(candidate) in SECTION_HEADINGS:
            continue

        # Extract organization entities from individual lines.
        # This prevents spaCy from merging a job title and company.
        nlp = get_ner_model()
        doc = nlp(candidate)

        org_entities = [
            entity.text.strip()
            for entity in doc.ents
            if entity.label_ == "ORG"
        ]

        if org_entities:
            for organization in org_entities:
                if organization.casefold() not in {
                    item.casefold() for item in companies
                }:
                    companies.append(organization)
        else:
            # A short standalone company line may not be
            # recognized by spaCy. Preserve it as a candidate.
            if candidate.casefold() not in {
                item.casefold() for item in companies
            }:
                companies.append(candidate)

    return companies


# ==========================================
# WORK EXPERIENCE EXTRACTION
# ==========================================

def extract_work_experience(text):

    if not text or not text.strip():
        return []

    lines = get_lines(text)

    experiences = []

    for index, line in enumerate(lines):

        date_matches = list(DATE_RANGE_PATTERN.finditer(line))

        if not date_matches:
            continue

        for match in date_matches:

            start_date = match.group("start")
            end_date = match.group("end")

            duration = calculate_duration(
                start_date,
                end_date
            )

            if duration is None:
                continue

            context_start = max(0, index - 2)
            context_end = min(len(lines), index + 3)

            context_lines = lines[context_start:context_end]

            # Preserve line boundaries so company extraction can distinguish
            # standalone company names from job titles and descriptions.
            context = "\n".join(context_lines)

            role = extract_role(context)
            companies = extract_company(context)

            experiences.append({
                "role": role or "Not identified",
                "company": companies,
                "start_date": start_date,
                "end_date": end_date,
                "duration_months": duration,
                "duration_years": round(duration / 12, 2),
                "evidence": context
            })

    # Remove duplicate records.
    unique = []
    seen = set()

    for item in experiences:

        key = (
            item["start_date"].casefold(),
            item["end_date"].casefold(),
            item["evidence"].casefold()
        )

        if key not in seen:
            seen.add(key)
            unique.append(item)

    return unique


# ==========================================
# TOTAL EXPERIENCE CALCULATION
# ==========================================

def calculate_total_experience(experiences):

    if not experiences:
        return {
            "total_months": 0,
            "total_years": 0.0
        }

    ranges = []

    for item in experiences:

        start = parse_date(item["start_date"])
        end = parse_date(item["end_date"])

        if start and end:
            ranges.append((start, end))

    if not ranges:
        return {
            "total_months": 0,
            "total_years": 0.0
        }

    ranges.sort()

    merged = []

    for start, end in ranges:

        if not merged:
            merged.append([start, end])
            continue

        previous_end = merged[-1][1]

        previous_end_index = (
            previous_end[0] * 12 + previous_end[1]
        )

        start_index = start[0] * 12 + start[1]

        if start_index <= previous_end_index + 1:

            if end > previous_end:
                merged[-1][1] = end

        else:
            merged.append([start, end])

    total_months = 0

    for start, end in merged:

        months = (
            (end[0] - start[0]) * 12
            + end[1] - start[1]
            + 1
        )

        total_months += months

    return {
        "total_months": total_months,
        "total_years": round(total_months / 12, 2)
    }


# ==========================================
# EDUCATION DETAILS EXTRACTION
# ==========================================

def extract_education_details(text):

    if not text or not text.strip():
        return []

    sections = extract_sections(text)

    education_text = sections["education"]

    if not education_text:
        education_text = text

    lines = get_lines(education_text)

    education_records = []

    for index, line in enumerate(lines):

        matched_degrees = []

        for keyword in EDUCATION_KEYWORDS:

            pattern = (
                r"(?<!\w)"
                + re.escape(keyword)
                + r"(?!\w)"
            )

            if re.search(pattern, line, re.IGNORECASE):
                matched_degrees.append(keyword)

        if not matched_degrees:
            continue

        # Capture the degree, institution and nearby date lines.
        context_start = max(0, index - 1)
        context_end = min(len(lines), index + 4)

        context_lines = lines[context_start:context_end]
        context = " ".join(context_lines)

        # Find academic year ranges.
        year_ranges = re.findall(
            r"\b((?:19|20)\d{2})\s*"
            r"(?:-|–|—|to)\s*"
            r"((?:19|20)\d{2})\b",
            context,
            re.IGNORECASE
        )

        graduation_years = []

        for start_year, end_year in year_ranges:
            graduation_years.append(end_year)

        # If there is no year range, accept a standalone
        # year as a possible graduation year.
        if not graduation_years:

            standalone_years = re.findall(
                r"\b(?:19|20)\d{2}\b",
                context
            )

            if standalone_years:
                graduation_years.extend(standalone_years)

        graduation_years = sorted(set(graduation_years))

        record = {
            "degree": matched_degrees,
            "graduation_years": graduation_years,
            "study_period": [
                f"{start} - {end}"
                for start, end in year_ranges
            ],
            "evidence": context
        }

        if record not in education_records:
            education_records.append(record)

    return education_records


# ==========================================
# COMPLETE EXPERIENCE ANALYSIS
# ==========================================

def analyze_experience(resume_text):

    empty_result = {
        "experience": [],
        "total_experience_months": 0,
        "total_experience_years": 0.0,
        "education_details": [],
        "graduation_years": []
    }

    if not resume_text or not resume_text.strip():
        return empty_result

    sections = extract_sections(resume_text)

    experience_text = sections["experience"]

    if not experience_text:
        experience_text = resume_text

    experiences = extract_work_experience(experience_text)

    total = calculate_total_experience(experiences)

    education_details = extract_education_details(resume_text)

    graduation_years = sorted(set(
        year
        for record in education_details
        for year in record["graduation_years"]
    ))

    return {
        "experience": experiences,
        "total_experience_months": total["total_months"],
        "total_experience_years": total["total_years"],
        "education_details": education_details,
        "graduation_years": graduation_years
    }

