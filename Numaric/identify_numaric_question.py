"""
Question Classifier
====================
Reads a PDF and identifies whether each question is NUMERICAL or THEORETICAL.

LOGIC:
  1. If a question has NO subquestions:
       → classify by its own text content

  2. If a question HAS subquestions:
       → majority vote:
            more numerical subs   → NUMERICAL
            more theoretical subs → THEORETICAL
            tie                   → use question's own text to decide

  3. Theoretical detection:
       Questions that start with explain/describe/what/why/how/define/state/discuss
       are THEORETICAL even if they mention math terms in their text.

USAGE:
    Change pdf_path at the bottom, then run:
        python question_classifier.py

INSTALL:
    pip install pymupdf
"""

import re
# import json
import fitz  # pip install pymupdf


# =============================================================================
# STEP 1 — EXTRACT TEXT FROM PDF
# =============================================================================

def extract_text_from_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    all_text = ""
    for page_num, page in enumerate(doc, start=1):
        all_text += f"\n\n<<PAGE {page_num}>>\n"
        all_text += page.get_text("text")
    doc.close()
    return all_text


# =============================================================================
# STEP 2 — QUESTION MARKER PATTERNS (TOP-LEVEL ONLY)
# =============================================================================
#
#  STRONG patterns always open a new top-level question:
#    Q1  Q1.  Q1)  Q 1  Q.1
#    QA  QB.  Q.A  Q.B  Q(a)  Q(1)
#    Question 1   Question No. 1   QUESTION 1
#    Question A   Question B

STRONG_QUESTION_PATTERNS = [
    re.compile(r'^\s*(Question\s+(?:No\.?\s*)?\d+[a-zA-Z]?)[\.\)\-\s]', re.IGNORECASE),
    re.compile(r'^\s*(Question\s+[A-Z])[\.\)\-\s]',                      re.IGNORECASE),
    re.compile(r'^\s*(QUESTION\s+\d+[a-zA-Z]?)[\.\)\-\s]',              re.IGNORECASE),
    re.compile(r'^\s*(Q\.?\s*\d+[a-zA-Z]?)[\.\)\-\s]',                  re.IGNORECASE),
    re.compile(r'^\s*(Q\.?\s*[A-Z])[\.\)\-\s]',                         re.IGNORECASE),
    re.compile(r'^\s*(Q\s*\([a-zA-Z0-9]+\))[\.\)\s]',                   re.IGNORECASE),
]

# Weak patterns — only used when NO question block is open yet
WEAK_QUESTION_PATTERNS = [
    re.compile(r'^\s*([A-Z])[\.\)]\s(?!\s*\d)'),
    re.compile(r'^\s*(\d{1,2})[\.\)]\s'),
    re.compile(r'^\s*((?:I{1,3}|IV|VI{0,3}|IX|XI{0,2}|XII))[\.\)]\s'),
]


def match_strong_question(line: str):
    for pat in STRONG_QUESTION_PATTERNS:
        m = pat.match(line.strip())
        if m:
            return m.group(1).strip()
    return None


def match_weak_question(line: str):
    for pat in WEAK_QUESTION_PATTERNS:
        m = pat.match(line.strip())
        if m:
            return m.group(1).strip()
    return None


# =============================================================================
# STEP 3 — SUBQUESTION PATTERNS
# =============================================================================

SUBQUESTION_PATTERNS_NUMERIC = [
    re.compile(r'^\s*([a-z])[\.\)]\s'),
    re.compile(r'^\s*([A-Z])[\.\)]\s(?!\s*\d)'),
    re.compile(r'^\s*(\d+\.\d+)[\s\.\:]'),
    re.compile(r'^\s*\(([a-zA-Z])\)\s'),
    re.compile(r'^\s*\(([ivxlIVXL]+)\)\s'),
    re.compile(r'^\s*([ivxl]{1,5})[\.\)]\s', re.IGNORECASE),
    re.compile(r'^\s*(\d{1,2})[\.\:\)]\s'),      # 1. 2. 3. inside block = subquestion
]

SUBQUESTION_PATTERNS_ALPHA = [
    re.compile(r'^\s*([A-Z]\d+)[\.\)\s]'),
    re.compile(r'^\s*([A-Z])[\.\)]\s(?!\s*\d)'),
    re.compile(r'^\s*([a-z])[\.\)]\s'),
    re.compile(r'^\s*\(([a-zA-Z])\)\s'),
    re.compile(r'^\s*\(([ivxlIVXL]+)\)\s'),
    re.compile(r'^\s*([ivxl]{1,5})[\.\:\)]\s', re.IGNORECASE),
    re.compile(r'^\s*(\d{1,2})[\.\:\)]\s'),
]


def get_subquestion_patterns(parent_label: str):
    if re.search(r'\d', parent_label):
        return SUBQUESTION_PATTERNS_NUMERIC
    return SUBQUESTION_PATTERNS_ALPHA


# =============================================================================
# STEP 4 — NUMERICAL vs THEORETICAL CLASSIFICATION
# =============================================================================

# ── Theoretical trigger words ─────────────────────────────────────────────────
# If a question STARTS with one of these, it is THEORETICAL
# regardless of any math terms mentioned later in the text.

THEORETICAL_STARTERS = re.compile(
    r'^\s*(?:Q\.?\s*\d+[a-zA-Z]?|Q\.?\s*[A-Z]|Question\s+\S+|QUESTION\s+\S+)?\s*'  # skip label
    r'[\.\:\)\-\s]*'
    r'(what|why|how|explain|describe|define|state|discuss|compare|'
    r'differentiate|list|mention|write|outline|elaborate|illustrate|'
    r'justify|comment|review|analyze|analyse|summarize|summarise|'
    r'give\s+an?\s+example|give\s+reason|what\s+is|what\s+are|'
     r'who|where|when)',
    re.IGNORECASE
)

# ── Numerical keywords ────────────────────────────────────────────────────────
# These signal a computation/math task

NUMERICAL_KEYWORDS = [
    r'\bcalculate\b', r'\bcompute\b', r'\bsolve\b', r'\bevaluate\b',
    r'\bfind\b', r'\bdetermine\b', r'\bderive\b', r'\bprove\b',
    r'\bverify\b', r'\bshow\s+that\b', r'\bsimplify\b', r'\bexpand\b',
    r'\bfactori[sz]e\b', r'\bintegrate\b', r'\bdifferentiate\b',
    r'\bmeasure\b', r'\bestimate\b', r'\bconvert\b', r'\bperform\b',
    r'\bsum\b', r'\btotal\b', r'\bproduct\b',
    r'\bdivide\b', r'\bmultiply\b', r'\bpercentage\b', r'\bpercent\b',
    r'\bratio\b', r'\bproportion\b', r'\baverage\b', r'\bmean\b',
    r'\bmedian\b', r'\bmode\b', r'\bvariance\b', r'\bprobability\b',
    r'\bstandard\s+deviation\b', r'\bderivative\b', r'\bintegral\b',
    r'\bangle\b', r'\barea\b', r'\bvolume\b', r'\bperimeter\b',
    r'\bradius\b', r'\bdiameter\b', r'\bplot\b',
    r'\beigenvalue\b', r'\beigenvector\b', r'\bcovariance\b',
    r'\bdecomposition\b', r'\bsvd\b', r'\bsingular\s+value\b',
    r'\btransform\b', r'\bprojection\b',
    r'\bvelocity\b', r'\bacceleration\b', r'\bforce\b', r'\benergy\b',
    r'\bmomentum\b', r'\bfrequency\b', r'\bwavelength\b',
    r'\bpressure\b', r'\bdensity\b', r'\bcurrent\b', r'\bvoltage\b',
    r'\bresistance\b', r'\bpower\b',
    r'\binterest\b', r'\bprofit\b', r'\bloss\b', r'\bdiscount\b',
    r'\btax\b', r'\bcost\b', r'\bprice\b', r'\brate\b',
    r'\bregression\b', r'\bdistribution\b',
]

MATH_INLINE_PATTERNS = [
    r'\d+\s*[\+\-\×\÷\*/^]\s*\d+',
    r'=\s*[\d\-\[]',
    r'\b\d+(\.\d+)?\s*(kg|m|s|km|cm|ml|l|N|J|W|V|A|Hz|Pa|g)\b',
    r'\b\d+\s*%',
    r'[\$\u20b9\u20ac\u00a3]\s*\d+',
    r'\b[A-Za-z]\s*=\s*[\d\-\[]',
    r'\b(sin|cos|tan|log|ln|exp|sqrt)\s*[\(\d]',
    r'[α-ωΑ-Ω]',
    r'\^[\d\{T]',
    r'\b\d+/\d+\b',
    r'∫|∑|∏|√|∞|≠|≤|≥|±',
    r'\[\s*\d+',
]

COMPILED_NUM_KW   = [re.compile(p, re.IGNORECASE) for p in NUMERICAL_KEYWORDS]
COMPILED_MATH     = [re.compile(p) for p in MATH_INLINE_PATTERNS]


def get_question_body(text: str) -> str:
    """Strip the question label prefix and return only the question body."""
    # Remove leading label like "Q1." / "Question 2." / "QA." etc.
    body = re.sub(
        r'^(?:Question\s+\S+|QUESTION\s+\S+|Q\.?\s*[\dA-Z]+)\s*[\.\:\)\-]?\s*',
        '', text.strip(), flags=re.IGNORECASE
    )
    return body


def classify_text(text: str) -> tuple:
    """
    Returns ('NUMERICAL', reason) or ('THEORETICAL', reason).

    Rule:
      1. If the question body starts with a theoretical starter word → THEORETICAL
      2. Else if numerical keyword or math pattern found → NUMERICAL
      3. Else → THEORETICAL
    """
    body = get_question_body(text)
    first_line = body.splitlines()[0] if body.splitlines() else body

    # Rule 1: theoretical starter
    if THEORETICAL_STARTERS.match(first_line):
        starter = THEORETICAL_STARTERS.match(first_line).group(1)
        return "THEORETICAL", f"starts with: '{starter.lower()}'"

    # Rule 2: numerical evidence
    reasons = []
    for pat in COMPILED_NUM_KW:
        m = pat.search(body)
        if m:
            reasons.append(f"keyword: '{m.group().strip()}'")
            break
    for pat in COMPILED_MATH:
        m = pat.search(body)
        if m:
            reasons.append(f"math: '{m.group().strip()}'")
            break

    if reasons:
        return "NUMERICAL", " | ".join(reasons)

    return "THEORETICAL", "no numerical evidence found"


# =============================================================================
# STEP 5 — MAJORITY VOTE: final question type
# =============================================================================

def final_type(question_type: str, subquestions: list) -> tuple:
    """
    If subquestions exist, use majority vote to determine final type.
    Returns (final_type_str, vote_reason_str)
    """
    if not subquestions:
        return question_type, ""

    num_count = sum(1 for s in subquestions if s["type"] == "NUMERICAL")
    the_count = sum(1 for s in subquestions if s["type"] == "THEORETICAL")
    total     = len(subquestions)

    if num_count > the_count:
        reason = f"majority vote: {num_count}/{total} subquestions are Numerical"
        return "NUMERICAL", reason
    elif the_count > num_count:
        reason = f"majority vote: {the_count}/{total} subquestions are Theoretical"
        return "THEORETICAL", reason
    else:
        # Tie → fall back to the question's own text classification
        reason = f"tie ({num_count} NUM vs {the_count} THE) → decided by question text"
        return question_type, reason


# =============================================================================
# STEP 6 — SMART QUESTION SPLITTER
# =============================================================================

def split_questions(full_text: str) -> list:
    lines = full_text.splitlines()
    questions = []
    current = None
    current_page = 1

    for line in lines:
        page_match = re.match(r'<<PAGE (\d+)>>', line.strip())
        if page_match:
            current_page = int(page_match.group(1))
            continue

        stripped = line.strip()
        if not stripped:
            if current:
                current["text"] += "\n"
            continue

        # Strong match always opens a new question
        label = match_strong_question(stripped)

        # Weak match only if no question is open yet
        if label is None and current is None:
            label = match_weak_question(stripped)

        if label:
            if current:
                questions.append(current)
            current = {
                "label": label,
                "text":  stripped,
                "page":  current_page,
            }
        elif current:
            current["text"] += "\n" + stripped

    if current:
        questions.append(current)

    return questions


# =============================================================================
# STEP 7 — EXTRACT SUBQUESTIONS
# =============================================================================

def extract_subquestions(question_text: str, parent_label: str) -> list:
    patterns = get_subquestion_patterns(parent_label)
    lines = question_text.splitlines()
    subquestions = []
    current_sub = None
    first_line = True

    for line in lines:
        if first_line:
            first_line = False
            continue

        stripped = line.strip()
        if not stripped:
            continue

        matched = False
        for pat in patterns:
            m = pat.match(stripped)
            if m:
                if current_sub:
                    subquestions.append(current_sub)
                label = m.group(1).strip()
                qtype, reason = classify_text(stripped)
                current_sub = {
                    "label":  label,
                    "text":   stripped,
                    "type":   qtype,
                    "reason": reason,
                }
                matched = True
                break

        if not matched and current_sub:
            current_sub["text"] += " " + stripped

    if current_sub:
        subquestions.append(current_sub)

    return subquestions


# =============================================================================
# STEP 8 — MAIN PIPELINE
# =============================================================================

def classify_pdf(pdf_path: str) -> list:
    print(f"\n  Reading PDF : {pdf_path}")
    full_text = extract_text_from_pdf(pdf_path)

    print("  Detecting questions...")
    raw_questions = split_questions(full_text)
    print(f"  Found {len(raw_questions)} question(s)\n")

    results = []
    for rq in raw_questions:
        # Classify question by its own text
        own_type, own_reason = classify_text(rq["text"])

        # Extract subquestions
        subs = extract_subquestions(rq["text"], rq["label"])

        # Apply majority vote if subquestions exist
        voted_type, vote_reason = final_type(own_type, subs)

        sub_num = [s for s in subs if s["type"] == "NUMERICAL"]
        sub_the = [s for s in subs if s["type"] == "THEORETICAL"]

        # Determine role — if question has subquestions, main text is just context
        role = "CONTEXT" if len(subs) > 0 else "QUESTION"

        results.append({
    "label"           : rq["label"],
    "page"            : rq["page"],
    "role"            : role,           # ← ADD THIS
    "own_type"        : own_type,
    "own_reason"      : own_reason,
    "final_type"      : voted_type,
    "vote_reason"     : vote_reason,
    "text_preview"    : rq["text"][:300],
    "subquestions"    : subs,
    "sub_total"       : len(subs),
    "sub_numerical"   : len(sub_num),
    "sub_theoretical" : len(sub_the),
})
        
        

        # results.append({
        #     "label"           : rq["label"],
        #     "page"            : rq["page"],
        #     "own_type"        : own_type,
        #     "own_reason"      : own_reason,
        #     "final_type"      : voted_type,
        #     "vote_reason"     : vote_reason,
        #     "text_preview"    : rq["text"][:300],
        #     "subquestions"    : subs,
        #     "sub_total"       : len(subs),
        #     "sub_numerical"   : len(sub_num),
        #     "sub_theoretical" : len(sub_the),
        # })

    return results


# =============================================================================
# STEP 9 — PRINT REPORT
# =============================================================================

# def print_report(results: list):
#     LINE  = "=" * 72
#     DLINE = "-" * 68

#     print("\n" + LINE)
#     print("              QUESTION CLASSIFICATION REPORT")
#     print(LINE)

#     for idx, q in enumerate(results, start=1):
#         badge = "[ NUM ]" if q["final_type"] == "NUMERICAL" else "[ THE ]"
#         label = "NUMERICAL  " if q["final_type"] == "NUMERICAL" else "THEORETICAL"

#         print(f"\n  Q{idx:02d}. Label   : {q['label']:<14}  Page : {q['page']}")
#         print(f"       Type    : {badge} {label}")

#         # Show how type was decided
#         if q["vote_reason"]:
#             print(f"       Decided : {q['vote_reason']}")
#         elif q["own_reason"]:
#             print(f"       Reason  : {q['own_reason']}")

#         print(f"       Preview : {q['text_preview'].splitlines()[0][:110]}")

#         # Subquestions
#         if q["sub_total"] == 0:
#             print(f"       Subques : (none)")
#         else:
#             print(f"       Subques : {q['sub_total']} total  "
#                   f"| {q['sub_numerical']} Numerical  "
#                   f"| {q['sub_theoretical']} Theoretical")
#             print(f"       {DLINE}")
#             for sq in q["subquestions"]:
#                 sq_badge = "[ NUM ]" if sq["type"] == "NUMERICAL" else "[ THE ]"
#                 print(f"         ({sq['label']})  {sq_badge}  {sq['text'][:70]}")
#                 if sq["reason"]:
#                     print(f"                  Reason : {sq['reason']}")

#     # ── Overall summary ───────────────────────────────────────────────────────
#     total     = len(results)
#     q_num     = sum(1 for q in results if q["final_type"] == "NUMERICAL")
#     q_the     = total - q_num
#     all_subs  = sum(q["sub_total"]       for q in results)
#     all_s_num = sum(q["sub_numerical"]   for q in results)
#     all_s_the = sum(q["sub_theoretical"] for q in results)

#     print("\n" + LINE)
#     print("  OVERALL SUMMARY")
#     print(LINE)
#     print(f"  {'Category':<32} {'Count':>5}")
#     print(f"  {'-'*40}")
#     print(f"  {'Total Questions':<32} {total:>5}")
#     print(f"  {'  Numerical Questions':<32} {q_num:>5}")
#     print(f"  {'  Theoretical Questions':<32} {q_the:>5}")
#     print(f"  {'-'*40}")
#     print(f"  {'Total Subquestions':<32} {all_subs:>5}")
#     print(f"  {'  Numerical Subquestions':<32} {all_s_num:>5}")
#     print(f"  {'  Theoretical Subquestions':<32} {all_s_the:>5}")
#     print(LINE)

#     # ── Per-question breakdown table ──────────────────────────────────────────
#     print("\n  PER-QUESTION SUBQUESTION BREAKDOWN")
#     print(LINE)
#     print(f"  {'#':<4} {'Label':<14} {'Page':<5} {'Final Type':<14} {'Subs':>5} {'NUM':>5} {'THE':>5}")
#     print(f"  {DLINE}")
#     for idx, q in enumerate(results, start=1):
#         print(f"  {idx:<4} {q['label']:<14} {q['page']:<5} {q['final_type']:<14}"
#               f" {q['sub_total']:>5} {q['sub_numerical']:>5} {q['sub_theoretical']:>5}")
#     print(LINE + "\n")


# =============================================================================
#
#   ▼▼▼  CHANGE THIS PATH TO YOUR PDF FILE  ▼▼▼
#
# =============================================================================

if __name__ == "__main__":

    # pdf_path = "../question_numaricwithsubjective.txt"  
    #     # <--- PUT YOUR PDF PATH HERE
    
    pdf_path = "../test_exam.pdf"
    # Windows : pdf_path = r"C:\Users\YourName\Desktop\exam.pdf"
    # Linux   : pdf_path = "/home/yourname/documents/exam.pdf"
    # Mac     : pdf_path = "/Users/yourname/Desktop/exam.pdf"

    results = classify_pdf(pdf_path)


    #print single question. bank 
      
    q = results[10]   # <--- change index here
    print(f"\nQuestion : {q['label']}")
    print(f"Type     : {q['final_type']}")
    print(f"Subques  : {q['sub_total']} total")
    for sq in q['subquestions']:
        print(f"  ({sq['label']})  {sq['type']}  →  {sq['text']}")

    #print full report 
    # print_report(results)

    # Auto-save JSON next to your PDF
    # output_json = pdf_path.replace(".pdf", "_results.json")
    # with open(output_json, "w", encoding="utf-8") as f:
    #     json.dump(results, f, indent=2, ensure_ascii=False)
    # print(f"  Results saved to: {output_json}\n")
    