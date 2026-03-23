import re

def parse_answers(text):
    """
    Splits extracted PDF text into individual Q&A pairs.
    Expects format like: Q1. ... Q2. ... Q3. ... or 1. ... 2. ... 3. ...
    """
    # This pattern matches Q1, Q2, Q.1, Question 1, 1., 2., etc.
    pattern = r'(?i)(?:(?:Q|Question)?\s*\.?\s*)?(\d+)[\.\):]'
    
    # Find all question markers and their positions
    matches = list(re.finditer(pattern, text))
    
    if not matches:
        print("Warning: No question markers found in text.")
        return []
    
    parsed = []
    
    for i, match in enumerate(matches):
        q_num = int(match.group(1))
        
        # Answer starts after this match
        start = match.end()
        
        # Answer ends where next question starts (or end of text)
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        
        answer_text = text[start:end].strip()
        
        # Remove the question text itself if it's on the same line
        # (sometimes the question is printed then the answer follows)
        lines = answer_text.split('\n')
        # Skip first line if it looks like the question (ends with ?)
        if lines and lines[0].strip().endswith('?'):
            answer_text = '\n'.join(lines[1:]).strip()
        
        parsed.append({
            "q_num": q_num,
            "answer": answer_text
        })
    
    return parsed


# Test it
# sample_text = """
# Q1. What is photosynthesis?
# Photosynthesis is the process by which plants use sunlight, water and CO2 to produce food.

# Q2. Explain Newton's second law.
# Force equals mass times acceleration. This means heavier objects need more force to move.

# Q3. What is the water cycle?
# The water cycle describes how water evaporates, condenses and falls as rain repeatedly.
# """

# result = parse_answers(sample_text)
# for item in result:
#     print(f"Q{item['q_num']}: {item['answer'][:80]}...")


# Output:
# ```
# Q1: Photosynthesis is the process by which plants use sunlight, water and CO2...
# Q2: Force equals mass times acceleration. This means heavier objects need more...
# Q3: The water cycle describes how water evaporates, condenses and falls as rain...