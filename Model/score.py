# scorer.py
from pair import load_answer_scripts
# from sentence_transformers import SentenceTransformer, util

# model = SentenceTransformer("all-MiniLM-L6-v2")


# def get_similarity(student_ans, model_ans):
#     if not student_ans.strip():
#         return 0.0   # blank answer
#     embeddings = model.encode([student_ans, model_ans])
#     score = util.cos_sim(embeddings[0], embeddings[1])
#     return float(score)

# def calculate_marks(similarity, max_marks):
#     if similarity >= 0.85: return max_marks
#     elif similarity >= 0.70: return round(max_marks * 0.75)
#     elif similarity >= 0.55: return round(max_marks * 0.50)
#     elif similarity >= 0.40: return round(max_marks * 0.25)
#     else: return 0

# def score_all(pairs, marks_per_question=5):
#     """
#     pairs: output from load_answer_scripts() in Task 2
#     marks_per_question: default 5, can be a dict {q_num: marks} for variable marks
#     """
#     results = []
#     total_scored = 0
#     total_possible = 0

#     for p in pairs:
#         q = p["q_num"]
#         max_m = marks_per_question if isinstance(marks_per_question, int) \
#                 else marks_per_question.get(q, 5)

#         sim   = get_similarity(p["student_ans"], p["model_ans"])
#         marks = calculate_marks(sim, max_m)

#         results.append({
#             "q_num":       q,
#             "similarity":  round(sim, 3),
#             "marks":       marks,
#             "max_marks":   max_m,
#             "student_ans": p["student_ans"],
#             "model_ans":   p["model_ans"],
#         })

#         total_scored    += marks
#         total_possible  += max_m

#     return {
#         "questions":       results,
#         "total_marks":     total_scored,
#         "total_possible":  total_possible,
#         "percentage":      round((total_scored / total_possible) * 100, 1)
#                            if total_possible else 0
#     }
#////////////////////////////////

# scorer.py
import re
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

# ─────────────────────────────────────────────
# STAGE 1 — Whole answer similarity (base)
# ─────────────────────────────────────────────
def whole_answer_similarity(student_ans, model_ans):
    if not student_ans.strip():
        return 0.0
    emb = model.encode([student_ans, model_ans])
    return float(util.cos_sim(emb[0], emb[1]))


# ─────────────────────────────────────────────
# STAGE 2 — Sentence-level similarity
# Splits model answer into sentences, finds the
# best matching student sentence for each, averages.
# Catches: student answered correctly but added
# unrelated padding that drags whole-answer score down.
# ─────────────────────────────────────────────
def sentence_level_similarity(student_ans, model_ans):
    def split_sentences(text):
        # Simple sentence splitter on . ! ?
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    model_sents   = split_sentences(model_ans)
    student_sents = split_sentences(student_ans)

    if not model_sents or not student_sents:
        return whole_answer_similarity(student_ans, model_ans)

    model_embs   = model.encode(model_sents)
    student_embs = model.encode(student_sents)

    scores = []
    for m_emb in model_embs:
        # Best matching student sentence for this model sentence
        sims = [float(util.cos_sim(m_emb, s_emb)) for s_emb in student_embs]
        scores.append(max(sims))

    return sum(scores) / len(scores)


# ─────────────────────────────────────────────
# STAGE 3 — Keyword coverage
# Extracts important nouns/terms from model answer.
# Checks what fraction appear in student answer.
# Catches: student writes fluent-sounding nonsense
# without any actual domain keywords.
# ─────────────────────────────────────────────
STOPWORDS = {
    "the","a","an","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","will","would","could",
    "should","may","might","shall","can","to","of","in","on",
    "at","by","for","with","about","as","into","through","and",
    "but","or","nor","so","yet","both","either","neither","not",
    "this","that","these","those","it","its","their","they","he",
    "she","we","you","i","my","your","our","his","her","which",
    "what","when","where","who","how","why","from","each","all"
}

def extract_keywords(text):
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    return [w for w in words if w not in STOPWORDS]

def keyword_coverage(student_ans, model_ans):
    model_keywords = extract_keywords(model_ans)
    if not model_keywords:
        return 1.0  # no keywords to check

    student_text = student_ans.lower()
    matched = sum(1 for kw in model_keywords if kw in student_text)
    return matched / len(model_keywords)


# ─────────────────────────────────────────────
# STAGE 4 — Negation penalty
# Detects if student answer contains negation of
# key concepts. High similarity + negation = wrong.
# Example: "Photosynthesis does NOT use sunlight"
# scores high on cosine but is completely wrong.
# ─────────────────────────────────────────────
NEGATION_WORDS = [
    "not", "never", "no", "neither", "nor", "nothing",
    "nobody", "nowhere", "doesn't", "don't", "didn't",
    "isn't", "aren't", "wasn't", "weren't", "cannot",
    "can't", "won't", "wouldn't", "incorrect", "false",
    "wrong", "opposite", "unlike", "without"
]

def negation_penalty(student_ans, model_ans):
    student_lower = student_ans.lower()
    model_keywords = extract_keywords(model_ans)

    penalty = 0.0
    for neg in NEGATION_WORDS:
        if neg in student_lower:
            # Check if a key concept appears near the negation
            neg_pos = student_lower.find(neg)
            window = student_lower[max(0, neg_pos-30):neg_pos+50]
            for kw in model_keywords:
                if kw in window:
                    penalty += 0.07  # each negated keyword penalises
                    break

    return min(penalty, 0.35)  # cap penalty at 0.5


# ─────────────────────────────────────────────
# COMBINE — Weighted multi-stage final score
# ─────────────────────────────────────────────
def compute_final_score(student_ans, model_ans):
    if not student_ans.strip():
        return {
            "final": 0.0,
            "whole": 0.0, "sentence": 0.0,
            "keyword": 0.0, "negation_penalty": 0.0
        }

    whole    = whole_answer_similarity(student_ans, model_ans)
    sentence = sentence_level_similarity(student_ans, model_ans)
    keyword  = keyword_coverage(student_ans, model_ans)
    penalty  = negation_penalty(student_ans, model_ans)

    # Weighted combination — tune these weights based on your subject
    # sentence_score gets higher weight because it's more precise
    raw = (
        0.50 * whole    +
        0.30 * sentence +
        0.20 * keyword
    )

    final = max(0.0, raw  * (1 - penalty))

    return {
        "final":            round(final, 3),
        "whole":            round(whole, 3),
        "sentence":         round(sentence, 3),
        "keyword":          round(keyword, 3),
        "negation_penalty": round(penalty, 3),
    }


# ─────────────────────────────────────────────
# MARKS — Map final score to marks
# ─────────────────────────────────────────────
def calculate_marks(final_score, max_marks):
    if final_score >= 0.80: return max_marks
    elif final_score >= 0.65: return round(max_marks * 0.75)
    elif final_score >= 0.50: return round(max_marks * 0.50)
    elif final_score >= 0.35: return round(max_marks * 0.25)
    else: return 0


# ─────────────────────────────────────────────
# MAIN — Score all pairs
# ─────────────────────────────────────────────
def score_all(pairs, marks_per_question=5):
    results = []
    total_scored = 0
    total_possible = 0

    for p in pairs:
        q      = p["q_num"]
        max_m  = marks_per_question if isinstance(marks_per_question, int) \
                 else marks_per_question.get(q, 5)

        scores = compute_final_score(p["student_ans"], p["model_ans"])
        marks  = calculate_marks(scores["final"], max_m)
        
        # Calculate bonus based on whole_similarity and penalty
        bonus = 0
        whole = scores["whole"]
        penalty = scores["negation_penalty"]
        
        # Base bonus: 0.5 if whole_similarity >= 0.85
        if whole > 0.90:
           bonus = 1
           if 0.14 < penalty <= 0.20:
              bonus = 0.5
           elif penalty > 0.20:
              bonus = 0

        elif 0.85 <= whole <= 0.90:
            bonus = 0.5
            if 0.14 < penalty <= 0.20:
              bonus = 0.25
            elif penalty > 0.20:
              bonus = 0
         
        
        marks = min(marks + bonus, max_m)  # Cap at max_marks

        results.append({
            "q_num":      q,
            "marks":      marks,
            "max_marks":  max_m,
            "bonus":      bonus,
            **scores,
            "student_ans": p["student_ans"],
            "model_ans":   p["model_ans"],
        })

        total_scored   += marks
        total_possible += max_m

    return {
        "questions":      results,
        "total_marks":    total_scored,
        "total_possible": total_possible,
        "percentage":     round((total_scored / total_possible) * 100, 1)
                          if total_possible else 0
    }

# ---- Test ----
# if __name__ == "__main__":
#     studentpdf = "../student_answer.pdf"
#     modelpdf = "../model_answer.pdf"
#     pairs = load_answer_scripts(studentpdf, modelpdf)
#     # Simulate pairs from Task 2
#     # pairs = [
#     #     {"q_num": 1,
#     #      "student_ans": "Plants use sunlight to make food through photosynthesis.",
#     #      "model_ans":   "Photosynthesis is the process where plants convert sunlight into glucose using CO2 and water."},
#     #     {"q_num": 2,
#     #      "student_ans": "Force is mass into acceleration.",
#     #      "model_ans":   "Newton's second law: F = ma. Force equals mass times acceleration."},
#     #     {"q_num": 3,
#     #      "student_ans": "I don't know the answer to this question.",
#     #      "model_ans":   "The water cycle includes evaporation, condensation, and precipitation."},
#     # ]

#     report = score_all(pairs, marks_per_question=5)

#     # for q in report["questions"]:
#     #     print(f"Q{q['q_num']}:  final_score={q['final']}  "
#     #           f"marks={q['marks']}/{q['max_marks']}")

#     # print(f"\nTotal: {report['total_marks']}/{report['total_possible']} "
#     #       f"({report['percentage']}%)")

#     for q in report["questions"]:
#         print(f"\nQ{q['q_num']}")
#         print("-" * 40)
        
#         print(f"Whole similarity     : {q['whole']}")
#         print(f"Sentence similarity  : {q['sentence']}")
#         print(f"Keyword coverage     : {q['keyword']}")
#         print(f"Negation penalty     : {q['negation_penalty']}")
        
#         print(f"Final score          : {q['final']}")
#         print(f"Marks                : {q['marks']}/{q['max_marks']}")


# Output:
# ```
# Q1:  similarity=0.784  marks=4/5
# Q2:  similarity=0.812  marks=4/5
# Q3:  similarity=0.142  marks=0/5

# Total: 8/15 (53.3%)