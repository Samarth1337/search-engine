#!/usr/bin/env python3
"""Cascade retrieval: vector ANN -> structured filter -> LLM gate -> LLM rank."""

import json
import os
import time

import requests
import turbopuffer
import voyageai
from openai import OpenAI


TPUF_API_KEY = os.environ["TPUF_API_KEY"]
VOYAGE_API_KEY = os.environ["VOYAGE_API_KEY"]
OAI_KEY = os.environ["OPENAI_API_KEY"]

EVAL_ENDPOINT = os.environ.get("EVAL_ENDPOINT", "")
EVAL_AUTH = os.environ.get("EVAL_AUTH", "")

TPUF_NAMESPACE = os.environ.get("TPUF_NAMESPACE", "candidates-v1")
TPUF_REGION = os.environ.get("TPUF_REGION", "aws-us-west-2")
OVER_RETRIEVE_K = int(os.environ.get("OVER_RETRIEVE_K", "80"))
FINAL_K = int(os.environ.get("FINAL_K", "10"))

tpuf_client = turbopuffer.Turbopuffer(api_key=TPUF_API_KEY, region=TPUF_REGION)
ns = tpuf_client.namespace(TPUF_NAMESPACE)
voyage_client = voyageai.Client(api_key=VOYAGE_API_KEY)
oai_client = OpenAI(api_key=OAI_KEY)

INCLUDE_ATTRS = [
    "name", "country", "email", "rerankSummary",
    "degrees", "experience", "deg_degrees", "deg_schools",
    "deg_fos", "deg_start_years", "deg_end_years",
    "exp_titles", "exp_companies", "exp_years",
    "exp_start_years", "exp_end_years",
]


def embed_query(text: str) -> list:
    response = voyage_client.embed([text], model="voyage-3", input_type="query")
    return response.embeddings[0]


def search_tpuf(vector: list, filters=None, top_k: int = OVER_RETRIEVE_K) -> list:
    kwargs = {
        "rank_by": ("vector", "ANN", vector),
        "top_k": top_k,
        "include_attributes": INCLUDE_ATTRS,
    }
    if filters:
        kwargs["filters"] = filters
    return ns.query(**kwargs).rows


def submit_eval(config_path: str, object_ids: list) -> dict:
    if not EVAL_ENDPOINT:
        return {}
    headers = {"Content-Type": "application/json"}
    if EVAL_AUTH:
        headers["Authorization"] = EVAL_AUTH
    resp = requests.post(
        EVAL_ENDPOINT,
        headers=headers,
        json={"config_path": config_path, "object_ids": object_ids},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def row_to_dict(row) -> dict:
    d = {"_id": row.id}
    if hasattr(row, 'attributes') and row.attributes:
        d.update(row.attributes)
    else:
        for attr in INCLUDE_ATTRS:
            val = getattr(row, attr, None)
            if val is not None:
                d[attr] = val
    return d


def parse_degree(deg_str: str) -> dict:
    parts = deg_str.split("::")
    d = {}
    for p in parts:
        if p.startswith("school_"): d["school"] = p[7:]
        elif p.startswith("degree_"): d["degree"] = p[7:]
        elif p.startswith("fos_"): d["fos"] = p[4:]
        elif p.startswith("start_"): d["start"] = p[6:]
        elif p.startswith("end_"): d["end"] = p[4:]
        elif p.startswith("yrs_"): d["yrs"] = p[4:]
    return d


def parse_experience(exp_str: str) -> dict:
    parts = exp_str.split("::")
    d = {}
    for p in parts:
        if p.startswith("title_"): d["title"] = p[6:]
        elif p.startswith("company_"): d["company"] = p[8:]
        elif p.startswith("start_"): d["start"] = p[6:]
        elif p.startswith("end_"): d["end"] = p[4:]
        elif p.startswith("yrs_"): d["yrs"] = p[4:]
    return d


TOP_US_UNIVERSITIES = [
    "harvard", "stanford", "mit", "caltech", "princeton", "yale", "columbia",
    "uchicago", "university of chicago", "upenn", "university of pennsylvania", "penn",
    "duke", "johns hopkins", "northwestern", "cornell", "berkeley", "uc berkeley",
    "ucla", "ucsf", "michigan", "university of michigan", "nyu", "new york university",
    "carnegie mellon", "brown", "dartmouth", "rice", "vanderbilt", "washu",
    "washington university", "emory", "georgetown", "notre dame", "usc",
    "university of virginia", "unc", "university of north carolina",
    "university of wisconsin", "university of illinois", "purdue",
    "georgia tech", "ut austin", "university of texas",
    "ohio state", "penn state", "university of maryland",
    "university of minnesota", "indiana university", "university of florida",
    "university of washington", "boston university",
    "rutgers", "uc davis", "uc san diego", "ucsd", "uc irvine",
    "uc santa barbara", "ucsb", "uc santa cruz",
    "stony brook", "university at buffalo",
    "university of colorado", "colorado state",
    "university of arizona", "arizona state",
    "university of pittsburgh", "tufts", "brandeis", "rochester",
    "case western", "tulane", "wake forest", "lehigh",
    "university of iowa", "university of kansas", "university of oregon",
    "university of connecticut", "university of massachusetts",
    "university of missouri", "university of nebraska",
    "north carolina state", "virginia tech",
    "michigan state", "iowa state", "university of utah",
    "university of tennessee", "clemson", "baylor",
    "oregon state", "washington state",
]

TOP_US_MED_SCHOOLS = [
    "harvard medical", "harvard university", "johns hopkins", "stanford", "ucsf",
    "university of pennsylvania", "penn medicine", "perelman", "columbia",
    "vagelos", "duke", "yale",
    "nyu grossman", "nyu langone", "nyu school of medicine",
    "washu", "washington university in st",
    "northwestern feinberg", "northwestern university feinberg",
    "university of michigan", "michigan medicine",
    "ucla", "david geffen", "uc san francisco",
    "cornell weill", "weill cornell",
    "mayo clinic", "vanderbilt",
    "university of pittsburgh", "pitt school of medicine",
    "baylor college of medicine", "emory", "case western",
    "university of chicago", "pritzker",
    "mount sinai", "icahn",
    "university of north carolina", "unc school of medicine",
]

M7_SCHOOLS = [
    "harvard business", "stanford gsb", "stanford graduate school of business",
    "wharton", "booth", "university of chicago booth",
    "kellogg", "northwestern kellogg", "columbia business",
    "mit sloan", "sloan school",
]

# avoid bare "university of ..." -- too many foreign schools match that
US_UK_CA_KEYWORDS = [
    "state university", "polytechnic", "community college",
    "harvard", "stanford", "mit", "caltech", "princeton", "yale", "columbia",
    "duke", "rice", "emory", "vanderbilt", "tufts", "brandeis", "lehigh",
    "notre dame", "georgetown", "nyu", "cornell", "brown", "dartmouth",
    "carnegie mellon", "georgia tech", "purdue", "clemson", "baylor",
    "villanova", "fordham", "depaul", "gonzaga", "creighton", "tulane",
    "wake forest", "swarthmore", "amherst", "williams", "pomona",
    "bowdoin", "middlebury", "wellesley", "barnard", "colby",
    "uc ", "ucla", "usc", "rutgers", "drexel",
    "oxford", "cambridge", "imperial college", "ucl", "university college london",
    "lse", "london school of economics", "edinburgh", "manchester", "bristol",
    "warwick", "kings college", "king's college", "nottingham", "birmingham",
    "leeds", "sheffield", "southampton", "glasgow", "st andrews",
    "exeter", "york", "durham", "bath", "lancaster", "sussex", "surrey",
    "aberdeen", "dundee", "liverpool", "leicester", "reading",
    "toronto", "mcgill", "ubc", "university of british columbia",
    "waterloo", "mcmaster", "queens", "queen's", "ottawa", "dalhousie",
    "alberta", "calgary", "montreal", "laval", "western",
    "simon fraser", "carleton", "victoria", "guelph", "manitoba",
    "saskatchewan", "concordia", "ryerson",
]

US_STATES = [
    "alabama", "alaska", "arizona", "arkansas", "california",
    "colorado", "connecticut", "delaware", "florida", "georgia",
    "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas",
    "kentucky", "louisiana", "maine", "maryland", "massachusetts",
    "michigan", "minnesota", "mississippi", "missouri", "montana",
    "nebraska", "nevada", "new hampshire", "new jersey", "new mexico",
    "new york", "north carolina", "north dakota", "ohio", "oklahoma",
    "oregon", "pennsylvania", "rhode island", "south carolina",
    "south dakota", "tennessee", "texas", "utah", "vermont",
    "virginia", "washington", "west virginia", "wisconsin", "wyoming",
    "brooklyn", "boston", "chicago", "philadelphia", "san francisco",
    "los angeles", "seattle", "denver", "atlanta", "houston",
    "austin", "dallas", "san diego", "portland", "pittsburgh",
    "baltimore", "st. louis", "detroit", "minneapolis", "cincinnati",
]


def school_in_country_set(school_name: str, country_set: str = "us_uk_ca") -> bool:
    s = school_name.lower()
    if country_set != "us_uk_ca":
        return False
    if any(kw in s for kw in US_UK_CA_KEYWORDS):
        return True
    return any(state in s for state in US_STATES)


def school_is_top_us(school_name: str, school_list: list = None) -> bool:
    s = school_name.lower()
    return any(kw in s for kw in (school_list or TOP_US_UNIVERSITIES))


def python_post_filter(candidates: list[dict], query_name: str) -> list[dict]:
    filtered = []

    for c in candidates:
        degrees = [parse_degree(d) for d in c.get("degrees", [])]
        experiences = [parse_experience(e) for e in c.get("experience", [])]

        if query_name == "anthropology":
            has_recent_relevant_phd = False
            for d in degrees:
                deg_type = d.get("degree", "").lower()
                fos = d.get("fos", "").lower()
                start = d.get("start", "")
                end = d.get("end", "")
                is_phd = "doctor" in deg_type or deg_type == "doctorate" or "ph" in deg_type
                is_relevant = any(f in fos for f in ["anthropo", "sociol", "econom", "social", "cultural"])
                is_recent = start and start.isdigit() and int(start) >= 2023
                is_ongoing = not end or (end.isdigit() and int(end) >= 2025)
                if is_phd and is_relevant and is_recent and is_ongoing:
                    has_recent_relevant_phd = True
                    break
            if not has_recent_relevant_phd:
                continue

        elif query_name == "doctors_md":
            non_us_keywords = [
                "ethiopia", "india", "nigeria", "pakistan", "kenya", "ghana",
                "st. paul's hospital millennium", "addis ababa", "dhaka",
                "manila", "caribbean", "grenada", "dominica",
            ]
            has_top_md = False
            for d in degrees:
                deg_type = d.get("degree", "").lower()
                school = d.get("school", "")
                school_lower = school.lower()
                if any(nk in school_lower for nk in non_us_keywords):
                    continue
                is_med = "md" in deg_type or "doctor" in deg_type or "medicine" in d.get("fos", "").lower()
                if is_med and school_is_top_us(school, TOP_US_MED_SCHOOLS):
                    has_top_md = True
                    break
            if not has_top_md:
                continue
            gp_titles = [
                "general practitioner", "family medicine", "primary care",
                "family physician", "internal medicine", "gp",
                "attending physician", "resident", "physician",
                "fellow", "doctor", "clinician", "medical officer",
                "hospitalist", "internist", "practitioner",
            ]
            if not any(any(t in e.get("title", "").lower() for t in gp_titles) for e in experiences):
                continue

        elif query_name == "biology_expert":
            bio_fields = [
                "biolog", "biochem", "genetics", "cell", "molecular",
                "neurosci", "microbi", "ecology", "biomedic",
                "biophysi", "genomic", "immuno",
            ]
            has_bio_phd_top_us = False
            for d in degrees:
                deg_type = d.get("degree", "").lower()
                fos = d.get("fos", "").lower()
                school = d.get("school", "")
                is_phd = "doctor" in deg_type or deg_type == "doctorate"
                if is_phd and any(f in fos for f in bio_fields) and school_is_top_us(school):
                    has_bio_phd_top_us = True
                    break
            if not has_bio_phd_top_us:
                continue
            if not any(
                "bachelor" in d.get("degree", "").lower() and school_in_country_set(d.get("school", ""))
                for d in degrees
            ):
                continue

        elif query_name == "mathematics_phd":
            math_fields = [
                "mathematic", "statistic", "applied math", "probability",
                "computational math", "biostatistic", "math",
            ]
            has_math_phd_top_us = False
            for d in degrees:
                deg_type = d.get("degree", "").lower()
                fos = d.get("fos", "").lower()
                school = d.get("school", "")
                is_phd = "doctor" in deg_type or deg_type == "doctorate"
                if is_phd and any(f in fos for f in math_fields) and school_is_top_us(school):
                    has_math_phd_top_us = True
                    break
            if not has_math_phd_top_us:
                continue
            if not any(
                "bachelor" in d.get("degree", "").lower() and school_in_country_set(d.get("school", ""))
                for d in degrees
            ):
                continue

        elif query_name == "quantitative_finance":
            if not any(
                "MBA" in d.get("degree", "").upper() and school_is_top_us(d.get("school", ""), M7_SCHOOLS)
                for d in degrees
            ):
                continue

        elif query_name == "radiology":
            country = c.get("country", "").lower()
            in_target_country = "united states" in country or "india" in country or "usa" in country
            if not in_target_country:
                continue
            has_med_degree = False
            for d in degrees:
                deg_type = d.get("degree", "").lower()
                fos = d.get("fos", "").lower()
                if "md" in deg_type or "doctor" in deg_type or "mbbs" in deg_type or "medicine" in fos or "radiol" in fos:
                    has_med_degree = True
                    break
            if not has_med_degree:
                continue

        elif query_name == "bankers":
            uk_ca_only = [
                "london", "oxford", "cambridge", "manchester", "edinburgh",
                "glasgow", "bristol", "warwick", "leeds", "sheffield",
                "toronto", "mcgill", "ubc", "waterloo", "mcmaster",
                "queens", "ottawa", "alberta", "calgary", "montreal",
                "bayes", "cass", "insead", "imd", "said",
                "imperial", "lse", "judge",
            ]
            has_us_mba = False
            for d in degrees:
                deg_type = d.get("degree", "").upper()
                school = d.get("school", "").lower()
                if "MBA" in deg_type and school_in_country_set(school, "us_uk_ca"):
                    if not any(uk in school for uk in uk_ca_only):
                        has_us_mba = True
                        break
            if not has_us_mba:
                continue

        filtered.append(c)

    return filtered


def _format_candidates_block(batch: list[dict]) -> str:
    lines = []
    for j, c in enumerate(batch):
        summary = c.get("rerankSummary", "")
        if len(summary) > 1500:
            summary = summary[:1500] + "..."
        lines.append(
            f"\n--- Candidate {j+1} (ID: {c['_id']}) ---\n"
            f"Name: {c.get('name', 'N/A')}\n"
            f"Country: {c.get('country', 'N/A')}\n"
            f"Degrees: {c.get('degrees', [])}\n"
            f"Experience: {c.get('experience', [])}\n"
            f"Summary: {summary}\n"
        )
    return "".join(lines)


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    return text


def llm_hard_gate(candidates: list[dict], query_config: dict) -> list[dict]:
    """Binary PASS/FAIL on hard criteria via gpt-4o-mini, in batches of 5."""
    passed = []
    job_title = query_config["title"]
    criteria_text = "\n".join(f"{i+1}. {c}" for i, c in enumerate(query_config["hard_criteria"]))

    for batch_start in range(0, len(candidates), 5):
        batch = candidates[batch_start:batch_start + 5]
        prompt = f"""You are evaluating candidates for: {job_title}

Hard criteria (ALL must pass for a candidate to be accepted):
{criteria_text}

{_format_candidates_block(batch)}

For EACH candidate, evaluate ALL hard criteria. A candidate PASSES only if ALL criteria are met.
Be strict but fair -- infer from available evidence.

Return JSON array:
[
  {{"id": "candidate_id", "overall": "PASS" or "FAIL", "reasons": ["brief reason per criterion"]}}
]

Return ONLY valid JSON, no other text."""

        try:
            response = oai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=2000,
            )
            results = json.loads(_strip_code_fence(response.choices[0].message.content))
            for r in results:
                if r.get("overall", "").upper() == "PASS":
                    cid = r["id"]
                    for c in batch:
                        if c["_id"] == cid:
                            passed.append(c)
                            break
        except Exception as e:
            # network blip / JSON parse fail -- keep the batch rather than drop it
            print(f"  [WARN] Hard gate batch failed: {e}. Keeping all candidates in batch.")
            passed.extend(batch)

    print(f"  Hard gate: {len(passed)}/{len(candidates)} passed")
    return passed


def llm_soft_rank(candidates: list[dict], query_config: dict) -> list[dict]:
    """1-10 scoring per soft criterion via gpt-4o, sorted by total."""
    if not candidates:
        return []

    job_title = query_config["title"]
    criteria_text = "\n".join(f"{i+1}. {c}" for i, c in enumerate(query_config["soft_criteria"]))

    scored = []
    for batch_start in range(0, len(candidates), 10):
        batch = candidates[batch_start:batch_start + 10]
        prompt = f"""You are ranking candidates for: {job_title}

Soft criteria (score each 1-10, higher is better):
{criteria_text}

Scoring guide:
- 9-10: Exceptional -- explicit, strong evidence of deep expertise (named tools, years, publications, leadership)
- 7-8: Strong -- clear evidence of relevant experience
- 5-6: Moderate -- some relevant experience mentioned
- 3-4: Weak -- tangential or brief mention
- 1-2: Minimal -- no meaningful evidence

{_format_candidates_block(batch)}

For each candidate, carefully examine their Summary, Degrees, and Experience for ANY evidence relevant to each criterion. Score each criterion 1-10.
Compute total_score = sum of all scores.

Return JSON array sorted by total_score descending:
[
  {{"id": "candidate_id", "name": "name", "scores": [score1, score2, ...], "total_score": N}}
]

Return ONLY valid JSON, no other text."""

        try:
            response = oai_client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=3000,
            )
            results = json.loads(_strip_code_fence(response.choices[0].message.content))
            for r in results:
                cid = r["id"]
                for c in batch:
                    if c["_id"] == cid:
                        c["_soft_score"] = r.get("total_score", 0)
                        scored.append(c)
                        break
        except Exception as e:
            print(f"  [WARN] Soft scoring batch failed: {e}. Using vector similarity order.")
            for c in batch:
                c["_soft_score"] = 0
                scored.append(c)

    scored.sort(key=lambda x: x.get("_soft_score", 0), reverse=True)
    print(f"  Soft ranking: top scores = {[c.get('_soft_score', 0) for c in scored[:5]]}")
    return scored


QUERIES = {
    "tax_lawyer": {
        "yaml_file": "tax_lawyer.yml",
        "title": "Tax Lawyer",
        "query_text": (
            "Seasoned tax attorney with a Juris Doctor JD degree from a top accredited U.S. law school. "
            "Over three years of legal practice specializing in corporate tax structuring, tax compliance, "
            "IRS audits, federal tax code, tax advisory, legal opinions, tax disputes, regulatory inquiries. "
            "Experience advising clients on tax implications of corporate and financial transactions."
        ),
        "filters": ("And", [
            ("deg_degrees", "ContainsAny", ["JD", "Doctor of Law - JD", "Law Degree (JD equivalent) cum laude", "jurisprudentia doctor"]),
            ("exp_years", "ContainsAny", ["3", "5", "10"]),
        ]),
        "relaxed_filters": ("deg_degrees", "ContainsAny", ["JD", "Doctor of Law - JD", "Law Degree (JD equivalent) cum laude", "jurisprudentia doctor"]),
        "hard_criteria": [
            "Must have a JD (Juris Doctor) degree from an accredited U.S. law school",
            "Must have 3+ years of experience practicing law (not paralegal, not compliance-only -- actual legal practice)",
        ],
        "soft_criteria": [
            "Experience advising clients on tax implications of corporate or financial transactions",
            "Experience handling IRS audits, disputes, or regulatory inquiries",
            "Experience drafting legal opinions or filings related to federal and state tax compliance",
        ],
    },
    "junior_corporate_lawyer": {
        "yaml_file": "junior_corporate_lawyer.yml",
        "title": "Junior Corporate Lawyer",
        "query_text": (
            "Corporate lawyer with 2-4 years experience at a top-tier international law firm, "
            "specializing in M&A support, cross-border contract negotiations, mergers and acquisitions, "
            "due diligence, legal documentation, commercial agreements, international business law, "
            "regulatory compliance. Trained at a leading law school in USA, Europe, or Canada."
        ),
        "filters": ("And", [
            ("deg_degrees", "ContainsAny", ["JD", "Doctor of Law - JD", "LL.M.", "LLM", "LL.B. II LL.M.", "Law Degree (JD equivalent) cum laude", "Master's"]),
            ("exp_years", "ContainsAny", ["1", "3", "5"]),
        ]),
        "relaxed_filters": ("deg_degrees", "ContainsAny", ["JD", "Doctor of Law - JD", "LL.M.", "LLM", "LL.B. II LL.M.", "Law Degree (JD equivalent) cum laude", "Master's"]),
        "hard_criteria": [
            "Must have 2-4 years of experience as a Corporate Lawyer at a leading law firm in the USA, Europe, or Canada, or in-house at a major global organization",
            "Must be a graduate of a reputed law school in the USA, Europe, or Canada",
        ],
        "soft_criteria": [
            "Experience supporting Corporate M&A transactions, including due diligence and legal documentation",
            "Experience drafting and negotiating legal contracts or commercial agreements",
            "Familiarity with international business law or advising on regulatory requirements across jurisdictions",
        ],
    },
    "radiology": {
        "yaml_file": "radiology.yml",
        "title": "Radiologist",
        "query_text": (
            "Radiologist physician with an MD or MBBS degree from a medical school in the United States or India. "
            "Board certified in radiology ABR FRCR. Years of experience reading CT MRI X-ray ultrasound scans. "
            "Diagnostic workflows, radiology reporting, diagnostic protocols, differential diagnosis, "
            "AI-assisted image analysis, nuclear medicine, interventional radiology."
        ),
        "filters": ("deg_degrees", "ContainsAny", ["Doctorate", "MD"]),
        "relaxed_filters": None,
        "hard_criteria": [
            "Must have an MD (Doctor of Medicine) or MBBS degree from a medical school in the United States or India",
        ],
        "soft_criteria": [
            "Board certification in Radiology (ABR, FRCR, or equivalent) or comparable credential",
            "3+ years of experience interpreting X-ray, CT, MRI, ultrasound, or nuclear medicine studies",
            "Expertise in radiology reporting, diagnostic protocols, differential diagnosis, or AI applications in medical imaging",
        ],
    },
    "doctors_md": {
        "yaml_file": "doctors_md.yml",
        "title": "Doctor (MD) -- General Practitioner",
        "query_text": (
            "U.S.-trained physician MD from a top American medical school such as Harvard, Johns Hopkins, "
            "Stanford, UCSF, Penn, Columbia, Duke, Yale, NYU, WashU, Northwestern, Michigan, UCLA, "
            "Mount Sinai, Emory, Vanderbilt, Cornell, Baylor, UNC, Pittsburgh, Georgetown, Boston University. "
            "General practitioner GP family medicine internal medicine primary care physician "
            "with over two years clinical practice in the United States. Chronic care management, "
            "wellness screenings, outpatient diagnostics, telemedicine, patient education, EHR systems, "
            "patient triage, residency training."
        ),
        "filters": ("And", [
            ("deg_degrees", "ContainsAny", ["Doctorate", "MD"]),
            ("exp_years", "ContainsAny", ["1", "3", "5", "10"]),
        ]),
        "relaxed_filters": ("deg_degrees", "ContainsAny", ["Doctorate", "MD"]),
        "hard_criteria": [
            "Must have an MD degree from a TOP U.S. medical school. ONLY these schools count: Harvard, Johns Hopkins, Stanford, UCSF, University of Pennsylvania (Penn), Columbia, Duke, Yale, NYU (Grossman/Langone), Washington University (WashU), Northwestern (Feinberg), University of Michigan, UCLA, Mount Sinai (Icahn), Emory, Vanderbilt, Weill Cornell, Baylor College of Medicine, UNC, University of Pittsburgh, Mayo Clinic, Case Western, University of Chicago (Pritzker). If the candidate's medical school is NOT clearly one of these, they FAIL.",
            "Must have 2+ years of clinical practice experience in the United States",
            "Must have direct experience as a General Practitioner (GP), family medicine physician, internal medicine physician, or primary care physician. Residency in family medicine or internal medicine counts. Specialists (surgeons, dermatologists, radiologists, etc.) who have NEVER worked in primary care/general practice FAIL this criterion.",
        ],
        "soft_criteria": [
            "Familiarity with EHR systems and managing high patient volumes in outpatient or family medicine settings",
            "Comfort with telemedicine consultations, patient triage, and interdisciplinary coordination",
        ],
    },
    "biology_expert": {
        "yaml_file": "biology_expert.yml",
        "title": "Biology Expert (PhD)",
        "query_text": (
            "Biologist with a PhD from a top U.S. university specializing in molecular biology and gene expression. "
            "Undergraduate studies in the US, UK, or Canada. Research in genetics, cell biology, biochemistry, "
            "CRISPR, PCR, sequencing, experimental design, peer-reviewed publications, lab techniques, "
            "mentoring students, interdisciplinary research."
        ),
        "filters": ("deg_degrees", "ContainsAny", ["Doctorate"]),
        "relaxed_filters": None,
        "hard_criteria": [
            "Must have completed undergraduate studies (Bachelor's degree) in the U.S., U.K., or Canada",
            "Must have a PhD in Biology or a closely related biological science (molecular biology, genetics, cell biology, biochemistry, biomedical sciences, neuroscience, ecology, microbiology) from a top U.S. university (Ivy League, Stanford, MIT, Caltech, UC Berkeley, UCSF, UChicago, etc.)",
        ],
        "soft_criteria": [
            "Research experience in molecular biology, genetics, or cell biology, with publications in peer-reviewed journals",
            "Familiarity with experimental design, data analysis, and lab techniques such as CRISPR, PCR, or sequencing",
            "Experience mentoring students, teaching undergraduate biology courses, or collaborating on interdisciplinary research",
        ],
    },
    "anthropology": {
        "yaml_file": "anthropology.yml",
        "title": "Anthropology PhD Student",
        "query_text": (
            "PhD student in anthropology at a top U.S. university, focused on labor migration and cultural identity. "
            "Sociology, anthropology, economics, ethnographic methods, fieldwork, case study research, "
            "cultural social economic systems, published papers, conference presentations, "
            "migration, labor, technology, development."
        ),
        "filters": ("And", [
            ("deg_degrees", "ContainsAny", ["Doctorate"]),
            ("deg_start_years", "ContainsAny", ["2023", "2024", "2025", "2026"]),
        ]),
        "relaxed_filters": ("deg_degrees", "ContainsAny", ["Doctorate"]),
        "hard_criteria": [
            "Must have a PhD (in progress or completed) from a distinguished program in sociology, anthropology, or economics",
            "PhD program must have started within the last 3 years (2023 or later)",
        ],
        "soft_criteria": [
            "Demonstrated expertise in ethnographic methods, with substantial fieldwork or case study research involving cultural, social, or economic systems",
            "Strong academic output -- published papers, working papers, or conference presentations on anthropological or sociological topics",
            "Experience applying anthropological theory to real-world or interdisciplinary contexts (e.g., migration, labor, technology, development)",
        ],
    },
    "mathematics_phd": {
        "yaml_file": "mathematics_phd.yml",
        "title": "Mathematics PhD",
        "query_text": (
            "Mathematician with a PhD from a leading U.S. university specializing in statistical inference "
            "and stochastic processes. Published in theoretical and applied research. Undergraduate from US, UK, or Canada. "
            "Pure applied mathematics, statistics, probability, mathematical modeling, proof-based reasoning, "
            "algorithmic problem-solving, peer-reviewed publications."
        ),
        "filters": ("deg_degrees", "ContainsAny", ["Doctorate"]),
        "relaxed_filters": None,
        "hard_criteria": [
            "Must have completed undergraduate studies (Bachelor's degree) in the U.S., U.K., or Canada",
            "Must have a PhD in Mathematics or Statistics from a top U.S. university (Ivy League, Stanford, MIT, Caltech, UC Berkeley, UChicago, etc.)",
        ],
        "soft_criteria": [
            "Research expertise in pure or applied mathematics, statistics, or probability, with peer-reviewed publications or preprints",
            "Proficiency in mathematical modeling, proof-based reasoning, or algorithmic problem-solving",
        ],
    },
    "quantitative_finance": {
        "yaml_file": "quantitative_finance.yml",
        "title": "Quantitative Finance Professional",
        "query_text": (
            "MBA graduate from a top M7 U.S. business school (Harvard, Stanford, Wharton, Booth, Kellogg, Columbia, MIT Sloan). "
            "3+ years quantitative finance experience: risk modeling, algorithmic trading, financial engineering, "
            "portfolio optimization, derivatives pricing, Python, QuantLib, global investment firm, "
            "hedge fund, asset management."
        ),
        "filters": ("And", [
            ("deg_degrees", "ContainsAny", ["MBA"]),
            ("exp_years", "ContainsAny", ["3", "5", "10"]),
        ]),
        "relaxed_filters": ("deg_degrees", "ContainsAny", ["MBA"]),
        "hard_criteria": [
            "Must have an MBA from a Prestigious M7 U.S. business school: Harvard Business School, Stanford GSB, Wharton (UPenn), Booth (UChicago), Kellogg (Northwestern), Columbia Business School, or MIT Sloan",
            "Must have 3+ years of experience in quantitative finance, including roles such as risk modeling, algorithmic trading, or financial engineering",
        ],
        "soft_criteria": [
            "Experience applying financial modeling techniques to real-world problems like portfolio optimization or derivatives pricing",
            "Proficiency with Python for quantitative analysis and exposure to financial libraries (e.g., QuantLib or equivalent)",
            "Demonstrated ability to work in high-stakes environments such as global investment firms",
        ],
    },
    "bankers": {
        "yaml_file": "bankers.yml",
        "title": "Healthcare Investment Banker",
        "query_text": (
            "Healthcare investment banker with MBA from a U.S. university. 2+ years at a leading advisory firm "
            "focused on M&A for healthcare, multi-site provider groups, digital health, biotech, pharma services. "
            "Growth equity fund, investment strategy, diligence, recapitalizations, corporate finance, "
            "healthcare-specific metrics, regulatory frameworks, payer-provider integration, RCM optimization."
        ),
        "filters": ("And", [
            ("deg_degrees", "ContainsAny", ["MBA"]),
            ("exp_years", "ContainsAny", ["1", "3", "5", "10"]),
        ]),
        "relaxed_filters": ("deg_degrees", "ContainsAny", ["MBA"]),
        "hard_criteria": [
            "Must have an MBA from a U.S. university",
            "Must have 2+ years of prior work experience in investment banking, corporate finance, or M&A advisory",
        ],
        "soft_criteria": [
            "Specialized experience in healthcare-focused investment banking or private equity, including exposure to sub-verticals like biotech, pharma services, or provider networks",
            "Led or contributed to transactions involving healthcare M&A, recapitalizations, or growth equity investments",
            "Familiarity with healthcare-specific metrics, regulatory frameworks, and value creation strategies (e.g., payer-provider integration, RCM optimization)",
        ],
    },
    "mechanical_engineers": {
        "yaml_file": "mechanical_engineers.yml",
        "title": "Mechanical Engineer",
        "query_text": (
            "Mechanical engineer with a Master's or PhD in Mechanical Engineering from an accredited university. "
            "3+ years professional experience in product development, structural design, mechanical design, "
            "systems engineering. SolidWorks, AutoCAD, ANSYS, COMSOL. Thermal system simulations, "
            "prototyping, electromechanical components, fluid dynamics, structural analysis, mechatronics, "
            "manufacturing, product lifecycle."
        ),
        "filters": ("And", [
            ("deg_degrees", "ContainsAny", ["Master's", "Doctorate"]),
            ("exp_years", "ContainsAny", ["3", "5", "10"]),
        ]),
        "relaxed_filters": ("deg_degrees", "ContainsAny", ["Master's", "Doctorate"]),
        "hard_criteria": [
            "Must have a higher degree (Master's, M.S., M.Eng., or PhD/Doctorate) in Mechanical Engineering or a closely related field (aerospace, manufacturing, mechatronics)",
            "Must have 3+ years of professional experience in mechanical design, product development, or systems engineering",
        ],
        "soft_criteria": [
            "Experience with CAD tools (e.g., SolidWorks, AutoCAD) and mechanical simulation tools (e.g., ANSYS, COMSOL)",
            "Demonstrated involvement in end-to-end product lifecycle -- from concept through prototyping to manufacturing or testing",
            "Domain specialization in areas like thermal systems, fluid dynamics, structural analysis, or mechatronics",
        ],
    },
}


# These need a higher top_k because the structured filter eats most candidates
HARD_QUERIES = {
    "anthropology", "doctors_md", "biology_expert", "mathematics_phd",
    "quantitative_finance", "radiology", "bankers",
}


def run_query(query_name: str, query_config: dict) -> tuple[list[str], dict]:
    print(f"\n{'='*60}")
    print(f"Running: {query_name} -- {query_config['title']}")
    print(f"{'='*60}")

    retrieve_k = 300 if query_name == "doctors_md" else (150 if query_name in HARD_QUERIES else OVER_RETRIEVE_K)

    print("  Embedding query...")
    vector = embed_query(query_config["query_text"])

    print(f"  Searching TPUF with filters (top_k={retrieve_k})...")
    results = search_tpuf(vector, query_config["filters"], top_k=retrieve_k)
    print(f"  Got {len(results)} results with strict filters")

    if len(results) < 15 and query_config.get("relaxed_filters"):
        print("  Too few results -- relaxing filters...")
        results = search_tpuf(vector, query_config["relaxed_filters"], top_k=retrieve_k)
        print(f"  Got {len(results)} results with relaxed filters")

    if len(results) < 15:
        print("  Still too few -- trying vector-only search...")
        results = search_tpuf(vector, filters=None, top_k=retrieve_k)
        print(f"  Got {len(results)} results with no filters")

    candidates = [row_to_dict(r) for r in results]

    if query_name in HARD_QUERIES:
        print(f"  Running Python post-filter for {query_name}...")
        candidates = python_post_filter(candidates, query_name)
        print(f"  Post-filter: {len(candidates)} candidates remain")

        # too aggressive -- fall back to pre-filter pool
        if len(candidates) < 5:
            print("  [WARN] Post-filter too strict, reverting to pre-filter candidates")
            candidates = [row_to_dict(r) for r in results]

    print("  Running LLM hard criteria gate...")
    passed = llm_hard_gate(candidates, query_config)

    if passed:
        print("  Running LLM soft criteria scoring...")
        ranked = llm_soft_rank(passed, query_config)
    else:
        print("  [WARN] No candidates passed hard gate! Using top vector results.")
        ranked = candidates

    top_ids = [c["_id"] for c in ranked[:FINAL_K]]
    print(f"  Top {len(top_ids)} candidates: {[c.get('name', '?') for c in ranked[:FINAL_K]]}")

    print(f"  Submitting to eval endpoint ({query_config['yaml_file']})...")
    try:
        eval_result = submit_eval(query_config["yaml_file"], top_ids)
        score = eval_result.get("average_final_score", "N/A")
        print(f"  >>> SCORE: {score}")
        for h in eval_result.get("average_hard_scores", []):
            print(f"      Hard: {h['criteria_name']} -- pass_rate: {h['pass_rate']}")
        for s in eval_result.get("average_soft_scores", []):
            print(f"      Soft: {s['criteria_name']} -- avg_score: {s['average_score']}")
        return top_ids, eval_result
    except Exception as e:
        print(f"  [ERROR] Eval submission failed: {e}")
        return top_ids, {}


def main(only=None):
    targets = only or list(QUERIES.keys())
    all_results = {}
    for query_name in targets:
        top_ids, eval_result = run_query(query_name, QUERIES[query_name])
        all_results[query_name] = {
            "ids": top_ids,
            "score": eval_result.get("average_final_score", "N/A"),
        }
        time.sleep(1)

    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    for name, result in all_results.items():
        print(f"  {name}: score={result['score']}, candidates={len(result['ids'])}")


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] if len(sys.argv) > 1 else None
    main(only=targets)
