from resume_parser import parse_resume
from job_parser import parse_job_description
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
import json

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

def calculate_match(resume_path, jd_text):
    # Dono parse karo
    resume = parse_resume(resume_path)
    jd = parse_job_description(jd_text)
    
    prompt = f"""
    Compare this candidate's resume with the job description.
    Return ONLY valid JSON:
    {{
        "match_score": 0,
        "matched_skills": [],
        "missing_skills": [],
        "verdict": "",
        "advice": ""
    }}
    
    Candidate Skills: {resume['skills']}
    Candidate Experience: {resume['experience_years']} years
    
    Required Skills: {jd['required_skills']}
    Preferred Skills: {jd['preferred_skills']}
    Experience Required: {jd['experience_required']} years
    """
    
    response = llm.invoke(prompt)
    content = response.content.strip()
    if "```" in content:
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
    
    result = json.loads(content)
    
    # Pretty print
    print("\n" + "="*50)
    print(f"🎯 MATCH SCORE: {result['match_score']}%")
    print("="*50)
    print(f"\n✅ Matched Skills: {', '.join(result['matched_skills'])}")
    print(f"\n❌ Missing Skills: {', '.join(result['missing_skills'])}")
    print(f"\n📊 Verdict: {result['verdict']}")
    print(f"\n💡 Advice: {result['advice']}")
    
    return result

if __name__ == "__main__":
    eightfold_jd = """
    AI Agents Engineer at Eightfold.ai
    Required: Machine Learning, Gen AI, LLMs, NLP, Python, 
    TensorFlow, PyTorch, AWS, Docker, Kubernetes
    Preferred: Agentic AI research, real-world AI agent deployment
    Experience: 1-3 years ML
    Education: Master's or PhD in CS or AI
    """
    
    calculate_match("index.pdf", eightfold_jd)