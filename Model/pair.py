from textExtraction import extract_pdf_text  # your Task 1 function
from parse import parse_answers        # the function above

def load_answer_scripts(student_pdf, model_pdf):
    """
    Loads and parses both PDFs.
    Returns a list of matched pairs ready for evaluation.
    """
    # Extract text
    student_data = extract_pdf_text(student_pdf)
    model_data   = extract_pdf_text(model_pdf)
    
    # Parse into Q&A lists
    student_answers = parse_answers(student_data["full_text"])
    model_answers   = parse_answers(model_data["full_text"])
    
    # Build lookup by question number
    model_lookup = {item["q_num"]: item["answer"] for item in model_answers}
    
    # Pair them up
    pairs = []
    for s in student_answers:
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
    
    return pairs


# Usage
# studentpdf = "../student_answer.pdf"
# modelpdf = "../model_answer.pdf"
# pairs = load_answer_scripts(studentpdf, modelpdf)
# print(pairs)

# for p in pairs:
#     print(f"\nQ{p['q_num']}")
#     print(f"  Student : {p['student_ans'][:60]}...")
#     print(f"  Model   : {p['model_ans'][:60]}...")