# main.py
from textExtraction import extract_pdf_text
from parse   import parse_answers
from score   import score_all

# ── STEP 1: Set your PDF paths ──────────────────────────
STUDENT_PDF = "../testcase/s1.pdf"
MODEL_PDF   = "..//testcase/model1_answer.pdf"
MARKS_PER_Q = 5   # change to a dict like {1: 5, 2: 10, 3: 5} for variable marks

# ── STEP 2: Extract text from both PDFs ─────────────────
print("Extracting text from PDFs...")
student_text = extract_pdf_text(STUDENT_PDF)
model_text   = extract_pdf_text(MODEL_PDF)

# ── STEP 3: Parse into Q&A lists ────────────────────────
print("Parsing answers...")
student_parsed = parse_answers(student_text["full_text"])
model_parsed   = parse_answers(model_text["full_text"])

print(f"  Found {len(student_parsed)} student answers")
print(f"  Found {len(model_parsed)} model answers")

# ── STEP 4: Pair student answers with model answers ──────
# Build lookup by question number
model_lookup = {item["q_num"]: item["answer"] for item in model_parsed}

# Pair them up
pairs = []
for s in student_parsed:
    q = s["q_num"]
    model_ans = model_lookup.get(q, None)
    
    if model_ans is None:
        print(f"Warning: Q{q} not found in model answer PDF.")
        continue
    
    pairs.append({
        "q_num":       q,
        "student_ans": s["answer"],
        "model_ans":   model_ans,
    })

print(f"  Matched {len(pairs)} pairs\n")

# ── STEP 5: Score every pair ─────────────────────────────
print("Scoring answers...")
report = score_all(pairs, marks_per_question=MARKS_PER_Q)

# ── STEP 6: Print the report ─────────────────────────────
print("\n" + "="*60)
print("EVALUATION REPORT")
print("="*60)

for q in report["questions"]:
    bonus_text = f" (+ {q['bonus']} bonus)" if q['bonus'] > 0 else ""
    print(f"\nQ{q['q_num']}  →  {q['marks']}/{q['max_marks']} marks{bonus_text}")
    print(f"  Scores  :  whole={q['whole']}  sentence={q['sentence']}"
          f"  keyword={q['keyword']}  penalty={q['negation_penalty']}"
          f"  final={q['final']}")
    print(f"  Student : {q['student_ans'][:80]}...")
    print(f"  Model   : {q['model_ans'][:80]}...")

print("\n" + "="*60)
print(f"TOTAL: {report['total_marks']} / {report['total_possible']}"
      f"  ({report['percentage']}%)")
print("="*60)