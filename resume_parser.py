import fitz  # PyMuPDF
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
import json

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def parse_resume(pdf_path):
    print(f"📄 Reading: {pdf_path}")
    raw_text = extract_text_from_pdf(pdf_path)
    
    prompt = f"""
    Extract the following from this resume and return ONLY valid JSON:
    {{
        "name": "",
        "email": "",
        "skills": [],
        "experience_years": 0,
        "education": "",
        "previous_roles": []
    }}
    
    Resume:
    {raw_text[:3000]}
    """
    
    response = llm.invoke(prompt)
    
    # Clean and parse JSON
    content = response.content.strip()
    if "```" in content:
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
    
    parsed = json.loads(content)
    return parsed


if __name__ == "__main__":
    result = parse_resume("index.pdf")
    print("\n✅ Parsed Resume:")
    print(json.dumps(result, indent=2))