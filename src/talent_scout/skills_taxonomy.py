"""Deterministic skills taxonomy and regex-based extractor."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable


# Canonical skill -> list of regex patterns (matched case-insensitively).
# Special tokens (C++, C#, .NET, Node.js) use custom boundaries; ambiguous
# short tokens (R, C, Go) require programming context.
_TAXONOMY: dict[str, list[str]] = {
    # --- Software / Data / Cloud ---
    "Python": [r"\bpython\b"],
    "Java": [r"\bjava\b"],
    "JavaScript": [r"\bjavascript\b", r"\bjs\b"],
    "TypeScript": [r"\btypescript\b", r"\bts\b"],
    "C++": [r"(?:^|[\s,;/(\[])c\+\+(?=$|[\s,;/)\].:])"],
    "C#": [r"(?:^|[\s,;/(\[])c#(?=$|[\s,;/)\].:])"],
    ".NET": [r"(?:^|[\s,;/(\[])\.net(?=$|[\s,;/)\].:])", r"\bdotnet\b"],
    "Node.js": [r"\bnode\.?js\b"],
    "Go": [r"\bgolang\b", r"\bgo\s+(?:programming|language|developer|engineer|backend)\b"],
    "R": [r"\br\s+(?:programming|language|studio|shiny|script)\b", r"\b(?:python|sql|sas)\s*(?:,|/|and|or)\s*r\b"],
    "C": [r"\bc\s+(?:programming|language)\b"],
    "Rust": [r"\brust\b"],
    "Ruby": [r"\bruby\b"],
    "Ruby on Rails": [r"\bruby on rails\b", r"\brails\b"],
    "PHP": [r"\bphp\b"],
    "Laravel": [r"\blaravel\b"],
    "Swift": [r"\bswift\b"],
    "Kotlin": [r"\bkotlin\b"],
    "Scala": [r"\bscala\b"],
    "SQL": [r"\bsql\b"],
    "PostgreSQL": [r"\bpostgresql\b", r"\bpostgres\b"],
    "MySQL": [r"\bmysql\b"],
    "MongoDB": [r"\bmongodb\b"],
    "Redis": [r"\bredis\b"],
    "Elasticsearch": [r"\belasticsearch\b"],
    "Oracle": [r"\boracle\b"],
    "SQL Server": [r"\bsql server\b", r"\bmssql\b"],
    "SQLite": [r"\bsqlite\b"],
    "DynamoDB": [r"\bdynamodb\b"],
    "Cassandra": [r"\bcassandra\b"],
    "Docker": [r"\bdocker\b"],
    "Kubernetes": [r"\bkubernetes\b", r"\bk8s\b"],
    "AWS": [r"\baws\b", r"\bamazon web services\b"],
    "Azure": [r"\bazure\b"],
    "GCP": [r"\bgcp\b", r"\bgoogle cloud\b"],
    "Terraform": [r"\bterraform\b"],
    "Ansible": [r"\bansible\b"],
    "Jenkins": [r"\bjenkins\b"],
    "GitHub Actions": [r"\bgithub actions\b"],
    "CI/CD": [r"\bci/cd\b", r"\bcicd\b"],
    "React": [r"\breact(?:\.js|js)?\b"],
    "Angular": [r"\bangular\b"],
    "Vue.js": [r"\bvue(?:\.js|js)?\b"],
    "Next.js": [r"\bnext\.?js\b"],
    "Django": [r"\bdjango\b"],
    "Flask": [r"\bflask\b"],
    "FastAPI": [r"\bfastapi\b"],
    "Spring Boot": [r"\bspring boot\b", r"\bspringboot\b"],
    "GraphQL": [r"\bgraphql\b"],
    "REST API": [r"\brest(?:ful)?\s+apis?\b"],
    "gRPC": [r"\bgrpc\b"],
    "Microservices": [r"\bmicroservices?\b"],
    "Linux": [r"\blinux\b"],
    "Bash": [r"\bbash\b", r"\bshell scripting\b"],
    "Git": [r"\bgit\b"],
    "GitHub": [r"\bgithub\b"],
    "GitLab": [r"\bgitlab\b"],
    "Jira": [r"\bjira\b"],
    "Agile": [r"\bagile\b"],
    "Scrum": [r"\bscrum\b"],
    "Apache Spark": [r"\b(?:apache\s+)?spark\b", r"\bpyspark\b"],
    "Apache Kafka": [r"\b(?:apache\s+)?kafka\b"],
    "Apache Airflow": [r"\b(?:apache\s+)?airflow\b"],
    "dbt": [r"\bdbt\b"],
    "Snowflake": [r"\bsnowflake\b"],
    "Databricks": [r"\bdatabricks\b"],
    "BigQuery": [r"\bbigquery\b"],
    "Redshift": [r"\bredshift\b"],
    "ETL": [r"\betl\b"],
    "Data Warehousing": [r"\bdata warehous(?:e|ing)\b"],
    "Data Modeling": [r"\bdata model(?:ing|ling)\b"],
    "Data Visualization": [r"\bdata visuali[sz]ation\b"],
    "Power BI": [r"\bpower\s*bi\b"],
    "Tableau": [r"\btableau\b"],
    "Looker": [r"\blooker\b"],
    "Pandas": [r"\bpandas\b"],
    "NumPy": [r"\bnumpy\b"],
    "Scikit-learn": [r"\bscikit-learn\b", r"\bsklearn\b"],
    "PyTorch": [r"\bpytorch\b"],
    "TensorFlow": [r"\btensorflow\b"],
    "Machine Learning": [r"\bmachine learning\b"],
    "Deep Learning": [r"\bdeep learning\b"],
    "NLP": [r"\bnlp\b", r"\bnatural language processing\b"],
    "LLM": [r"\bllms?\b", r"\blarge language models?\b"],
    "LangChain": [r"\blangchain\b"],
    "RAG": [r"\brag\b", r"\bretrieval[- ]augmented generation\b"],
    "Statistics": [r"\bstatistics\b", r"\bstatistical analysis\b"],
    "A/B Testing": [r"\ba/b testing\b"],
    "Cybersecurity": [r"\bcyber\s*security\b"],
    "IAM": [r"\biam\b", r"\bidentity and access management\b"],
    "OAuth": [r"\boauth\b"],
    "Unit Testing": [r"\bunit testing\b"],
    "Pytest": [r"\bpytest\b"],
    "Selenium": [r"\bselenium\b"],
    "Playwright": [r"\bplaywright\b"],
    "Cypress": [r"\bcypress\b"],
    # --- Healthcare / Nursing ---
    "Registered Nurse": [r"\bregistered nurse\b", r"\brn\b"],
    "ICU": [r"\bicu\b", r"\bintensive care\b"],
    "Critical Care": [r"\bcritical care\b"],
    "Emergency Department": [r"\bemergency department\b", r"\bed\b", r"\ber\b"],
    "Telemetry": [r"\btelemetry\b"],
    "Medical Surgical": [r"\bmedical[- ]surgical\b", r"\bmed[- ]surg\b"],
    "Skilled Nursing": [r"\bskilled nursing\b"],
    "Wound Care": [r"\bwound care\b"],
    "Dialysis": [r"\bdialysis\b"],
    "Behavioral Health": [r"\bbehavioral health\b"],
    "Pediatrics": [r"\bpediatrics?\b"],
    "NICU": [r"\bnicu\b"],
    "PICU": [r"\bpicu\b"],
    "Oncology": [r"\boncology\b"],
    "Cardiology": [r"\bcardiology\b"],
    "Orthopedics": [r"\borthopedics?\b"],
    "Neurology": [r"\bneurology\b"],
    "Perioperative": [r"\bperioperative\b"],
    "PACU": [r"\bpacu\b"],
    "Labor and Delivery": [r"\blabor and delivery\b", r"\bl&d\b"],
    "Case Management": [r"\bcase management\b"],
    "Care Coordination": [r"\bcare coordination\b"],
    "Patient Education": [r"\bpatient education\b"],
    "Medication Administration": [r"\bmedication administration\b"],
    "IV Therapy": [r"\biv therapy\b"],
    "Phlebotomy": [r"\bphlebotomy\b"],
    "Vital Signs": [r"\bvital signs\b"],
    "EHR": [r"\behr\b", r"\belectronic health records?\b"],
    "Epic": [r"\bepic\b"],
    "Cerner": [r"\bcerner\b"],
    "Meditech": [r"\bmeditech\b"],
    "HIPAA": [r"\bhipaa\b"],
    "BLS": [r"\bbls\b", r"\bbasic life support\b"],
    "ACLS": [r"\bacls\b"],
    "PALS": [r"\bpals\b"],
    "CPR": [r"\bcpr\b"],
    "Triage": [r"\btriage\b"],
    "Infection Control": [r"\binfection control\b"],
    "Clinical Documentation": [r"\bclinical documentation\b"],
    "Nursing Process": [r"\bnursing process\b"],
    "Patient Care": [r"\bpatient care\b"],
    "Rehabilitation": [r"\brehabilitation\b"],
    "Home Health": [r"\bhome health\b"],
    "Hospice": [r"\bhospice\b"],
    # --- Finance / Accounting ---
    "Accounting": [r"\baccounting\b"],
    "General Ledger": [r"\bgeneral ledger\b"],
    "Accounts Payable": [r"\baccounts payable\b"],
    "Accounts Receivable": [r"\baccounts receivable\b"],
    "Bank Reconciliation": [r"\bbank reconciliation\b", r"\breconciliation\b"],
    "Financial Reporting": [r"\bfinancial reporting\b"],
    "Financial Analysis": [r"\bfinancial analysis\b"],
    "Budgeting": [r"\bbudgeting\b"],
    "Forecasting": [r"\bforecasting\b"],
    "Variance Analysis": [r"\bvariance analysis\b"],
    "Month-End Close": [r"\bmonth[- ]end close\b"],
    "Year-End Close": [r"\byear[- ]end close\b"],
    "Audit": [r"\baudit(?:ing)?\b"],
    "Internal Audit": [r"\binternal audit\b"],
    "Taxation": [r"\btax(?:ation)?\b"],
    "GST": [r"\bgst\b"],
    "TDS": [r"\btds\b"],
    "VAT": [r"\bvat\b"],
    "Income Tax": [r"\bincome tax\b"],
    "Payroll": [r"\bpayroll\b"],
    "Bookkeeping": [r"\bbookkeeping\b"],
    "Trial Balance": [r"\btrial balance\b"],
    "Balance Sheet": [r"\bbalance sheet\b"],
    "GAAP": [r"\bgaap\b", r"\bus gaap\b"],
    "IFRS": [r"\bifrs\b"],
    "Tally": [r"\btally\b"],
    "QuickBooks": [r"\bquickbooks\b"],
    "SAP": [r"\bsap\b"],
    "NetSuite": [r"\bnetsuite\b"],
    "Zoho Books": [r"\bzoho books\b"],
    "Microsoft Excel": [r"\bexcel\b", r"\bms excel\b"],
    "Financial Modeling": [r"\bfinancial model(?:ing|ling)\b"],
    "Risk Management": [r"\brisk management\b"],
    "Compliance": [r"\bcompliance\b"],
    "AML": [r"\baml\b", r"\banti[- ]money laundering\b"],
    "KYC": [r"\bkyc\b"],
    "Sanctions Screening": [r"\bsanctions screening\b"],
    "SOX": [r"\bsox\b", r"\bsarbanes[- ]oxley\b"],
    "Cost Accounting": [r"\bcost accounting\b"],
    "Invoicing": [r"\binvoicing\b"],
    "Billing": [r"\bbilling\b"],
    "CPA": [r"\bcpa\b"],
    "Chartered Accountant": [r"\bchartered accountant\b"],
    # --- Engineering ---
    "AutoCAD": [r"\bautocad\b"],
    "SolidWorks": [r"\bsolidworks\b"],
    "CATIA": [r"\bcatia\b"],
    "ANSYS": [r"\bansys\b"],
    "MATLAB": [r"\bmatlab\b"],
    "PLC": [r"\bplc\b"],
    "SCADA": [r"\bscada\b"],
    "MEP": [r"\bmep\b", r"\bmepf\b"],
    "HVAC": [r"\bhvac\b"],
    "BIM": [r"\bbim\b"],
    "Revit": [r"\brevit\b"],
    "FEA": [r"\bfea\b", r"\bfinite element analysis\b"],
    "QA/QC": [r"\bqa/qc\b"],
    "Six Sigma": [r"\bsix sigma\b"],
    "Lean Manufacturing": [r"\blean manufacturing\b"],
    "ISO 9001": [r"\biso\s*9001\b"],
    "EHS": [r"\behs\b", r"\bhse\b"],
    "Root Cause Analysis": [r"\broot cause analysis\b"],
    "FMEA": [r"\bfmea\b"],
    "GD&T": [r"\bgd&t\b"],
    "CNC": [r"\bcnc\b"],
    "PCB Design": [r"\bpcb design\b"],
    "Embedded Systems": [r"\bembedded systems?\b"],
    "FPGA": [r"\bfpga\b"],
    "RTOS": [r"\brtos\b"],
    "Control Systems": [r"\bcontrol systems?\b"],
    "Power Systems": [r"\bpower systems?\b"],
    "PMP": [r"\bpmp\b"],
    "Primavera": [r"\bprimavera\b"],
    # --- General Business / Analytics ---
    "Data Analysis": [r"\bdata analysis\b", r"\bdata analytics\b"],
    "Business Analysis": [r"\bbusiness analysis\b"],
    "Project Management": [r"\bproject management\b"],
    "Product Management": [r"\bproduct management\b"],
    "Stakeholder Management": [r"\bstakeholder management\b"],
    "Supply Chain": [r"\bsupply chain\b"],
    "Procurement": [r"\bprocurement\b"],
    "Vendor Management": [r"\bvendor management\b"],
    "CRM": [r"\bcrm\b"],
    "Salesforce": [r"\bsalesforce\b"],
    "Digital Marketing": [r"\bdigital marketing\b"],
    "SEO": [r"\bseo\b"],
    "Google Analytics": [r"\bgoogle analytics\b"],
    "Customer Service": [r"\bcustomer service\b"],
    "Contract Management": [r"\bcontract management\b"],
    "Operations Research": [r"\boperations research\b"],
    "Supply Chain Management": [r"\bsupply chain management\b"],
    "Strategic Planning": [r"\bstrategic planning\b"],
    "Negotiation": [r"\bnegotiation\b"],
    "MS Office": [r"\bms office\b", r"\bmicrosoft office\b"],
}

_COMPILED_TAXONOMY: dict[str, list[re.Pattern[str]]] = {
    skill: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    for skill, patterns in _TAXONOMY.items()
}

_GENERIC_EXCLUDE = {
    "experience",
    "team",
    "skills",
    "work",
    "role",
    "ability",
    "knowledge",
    "communication",
    "management",
}


def extract_skills_deterministic(
    postings: Iterable[dict],
    searched_role: str = "",
) -> dict[str, int]:
    """Count each canonical skill at most once per posting using word-boundary regex."""
    counts: Counter[str] = Counter()
    role_lower = searched_role.strip().lower()
    for posting in postings:
        text = str(posting.get("description") or "").strip()
        if not text:
            continue
        comp = posting.get("company")
        comp_lower = (
            comp.get("display_name", "") if isinstance(comp, dict) else str(comp or "")
        ).strip().lower()
        for skill, patterns in _COMPILED_TAXONOMY.items():
            skill_lower = skill.lower()
            if skill_lower in _GENERIC_EXCLUDE:
                continue
            if role_lower and skill_lower in role_lower:
                continue
            if comp_lower and skill_lower in comp_lower:
                continue
            if any(p.search(text) for p in patterns):
                counts[skill] += 1
    return dict(counts.most_common())


def explain_top_skills(
    postings: Iterable[dict],
    top_n: int = 5,
    examples_per_skill: int = 3,
) -> dict[str, list[tuple[str, str]]]:
    """Return example (id, title) pairs for the top N deterministically matched skills."""
    posting_list = list(postings)
    counts = extract_skills_deterministic(posting_list)
    top_skills = list(counts.keys())[:top_n]
    examples: dict[str, list[tuple[str, str]]] = {s: [] for s in top_skills}
    for posting in posting_list:
        text = str(posting.get("description") or "").strip()
        if not text:
            continue
        pid = str(posting.get("id", ""))
        title = str(posting.get("title", ""))
        for skill in top_skills:
            if len(examples[skill]) >= examples_per_skill:
                continue
            if any(p.search(text) for p in _COMPILED_TAXONOMY[skill]):
                examples[skill].append((pid, title))
    return examples


def validate_and_count_proposed_terms(
    postings: Iterable[dict],
    proposed_terms: Iterable[str],
    searched_role: str = "",
    min_postings: int = 2,
) -> dict[str, int]:
    """Keep LLM-proposed terms only if they appear (>= min_postings) in posting descriptions."""
    posting_list = list(postings)
    role_lower = searched_role.strip().lower()
    counts: dict[str, int] = {}
    for term in proposed_terms:
        clean = " ".join(str(term).split()).strip()
        if not clean:
            continue
        low = clean.lower()
        if low in _GENERIC_EXCLUDE or (role_lower and low in role_lower):
            continue
        pat = re.compile(rf"\b{re.escape(clean)}\b", re.IGNORECASE)
        matched = 0
        for posting in posting_list:
            text = str(posting.get("description") or "").strip()
            if not text:
                continue
            comp = posting.get("company")
            comp_lower = (
                comp.get("display_name", "") if isinstance(comp, dict) else str(comp or "")
            ).strip().lower()
            if comp_lower and low in comp_lower:
                continue
            if pat.search(text):
                matched += 1
        if matched >= min_postings:
            counts[clean] = matched
    return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))
