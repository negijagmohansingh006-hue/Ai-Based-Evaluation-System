# !pip install PyMuPDF
import fitz
import os

# pdf_path = "../student_answer.pdf" 
 # path to your PDF


def extract_pdf_text(pdf_path):
    """
    Extract all text from a PDF.
    Returns a dict with page-wise text and a combined full_text string.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(pdf_path)

    #this is a object which contain all the detials related to pdf 
    result = {
        "file": pdf_path,
        "total_pages": len(doc),
        "pages": {},
        "full_text": ""
    }

    full_text_parts = []

    for i in range(len(doc)):
        page = doc[i]

        # "text" is the simplest mode — good for typed PDFs
        # Other modes: "blocks", "words", "html", "dict"
        text = page.get_text("text").strip()

        page_key = f"page_{i + 1}"
        result["pages"][page_key] = text

        if text:
            full_text_parts.append(text)

    result["full_text"] = "\n\n".join(full_text_parts)
    doc.close()

    return result


# ---- Test it ----
# if __name__ == "__main__":
#     data = extract_pdf_text(pdf_path)

#     print(f"Pages found: {data['total_pages']}")
#     print(f"Total characters: {len(data['full_text'])}")
#     print("\nFull text preview:")
#     # print(data['pages'])
#     print(data['full_text'])
