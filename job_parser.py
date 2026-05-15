from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
import json

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

def parse_job_description(jd_text):
    print("📋 Parsing Job Description...")
    
    prompt = f"""
    Extract the following from this job description and return ONLY valid JSON:
    {{
        "job_title": "",
        "company": "",
        "required_skills": [],
        "preferred_skills": [],
        "experience_required": 0,
        "education_required": ""
    }}
    
    Job Description:
    {jd_text}
    """
    
    response = llm.invoke(prompt)
    content = response.content.strip()
    if "```" in content:
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
    
    return json.loads(content)

# Eightfold ki job description test karte hain
if __name__ == "__main__":
    eightfold_jd = """
    AI Agents Engineer at Eightfold.ai
    
    Responsibilities:
    - Research, design, development of advanced AI agents and agentic systems
    - Architect multi-agent systems including planning, decision-making
    - Develop and integrate large language models (LLMs)
    - Build robust scalable infrastructure for AI agents
    - Contribute to Copilot GenAI Workflows
    
    Qualifications:
    - Knowledge in machine learning, Gen AI, LLMs, NLP
    - Experience with LLMs and Agentic AI
    - Python, TensorFlow or PyTorch
    - AWS and Docker, Kubernetes
    - Master's or PhD in CS or AI
    - 1-3 years ML experience
    
    Preferred:
    - Research experience in agentic AI
    - Experience building AI agents in real-world applications
    """
    
    result = parse_job_description(eightfold_jd)
    print("\n✅ Parsed JD:")
    print(json.dumps(result, indent=2))