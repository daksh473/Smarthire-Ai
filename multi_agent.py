from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from resume_parser import parse_resume
from job_parser import parse_job_description
from dotenv import load_dotenv
import os
import json

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

# ── State: teeno agents ka shared data ──
class AgentState(TypedDict):
    user_query: str
    job_description: str
    parsed_jd: dict
    candidates: List[dict]
    ranked_candidates: List[dict]
    final_response: str

# ── Agent 1: Planner ──
def planner_agent(state: AgentState) -> AgentState:
    print("\n🧠 Planner Agent: Kya karna hai samajh raha hoon...")
    
    prompt = f"""
    User ne yeh query ki hai: "{state['user_query']}"
    Job Description: "{state['job_description'][:500]}"
    
    Respond in ONE line: what should the system do next?
    """
    response = llm.invoke(prompt)
    print(f"   Plan: {response.content[:100]}...")
    return state

# ── Agent 2: Extractor ──
def extractor_agent(state: AgentState) -> AgentState:
    print("\n📄 Extractor Agent: Candidates ka data nikal raha hoon...")
    
    # Multiple resumes parse karo
    # (abhi ek hi hai, Phase 3 mein aur add karenge)
    resume_files = ["index.pdf"]  # apni CV
    
    candidates = []
    for resume_file in resume_files:
        try:
            parsed = parse_resume(resume_file)
            parsed["file"] = resume_file
            candidates.append(parsed)
            print(f"   ✅ Extracted: {parsed.get('name', 'Unknown')}")
        except Exception as e:
            print(f"   ❌ Error: {resume_file} — {e}")
    
    state["candidates"] = candidates
    state["parsed_jd"] = parse_job_description(state["job_description"])
    return state

# ── Agent 3: Ranker ──
def ranker_agent(state: AgentState) -> AgentState:
    print("\n🏆 Ranker Agent: Best candidates rank kar raha hoon...")
    
    jd_skills = state["parsed_jd"].get("required_skills", [])
    
    ranked = []
    for candidate in state["candidates"]:
        candidate_skills = candidate.get("skills", [])
        
        # Skill match count karo
        matched = [s for s in candidate_skills 
                   if any(s.lower() in req.lower() or req.lower() in s.lower() 
                          for req in jd_skills)]
        
        score = round((len(matched) / max(len(jd_skills), 1)) * 100, 1)
        
        ranked.append({
            "name": candidate.get("name", "Unknown"),
            "score": score,
            "matched_skills": matched,
            "missing_skills": [s for s in jd_skills if s not in matched]
        })
    
    # Score se sort karo
    ranked.sort(key=lambda x: x["score"], reverse=True)
    state["ranked_candidates"] = ranked
    
    # Final response banao
    response_lines = ["\n" + "="*50]
    response_lines.append("🎯 FINAL RANKING")
    response_lines.append("="*50)
    
    for i, c in enumerate(ranked, 1):
        response_lines.append(f"\n#{i} {c['name']} — {c['score']}% match")
        response_lines.append(f"   ✅ Matched: {', '.join(c['matched_skills']) or 'None'}")
        response_lines.append(f"   ❌ Missing: {', '.join(c['missing_skills']) or 'None'}")
    
    state["final_response"] = "\n".join(response_lines)
    return state

# ── LangGraph Pipeline banao ──
def build_agent_pipeline():
    graph = StateGraph(AgentState)
    
    # Nodes add karo
    graph.add_node("planner",   planner_agent)
    graph.add_node("extractor", extractor_agent)
    graph.add_node("ranker",    ranker_agent)
    
    # Flow define karo
    graph.set_entry_point("planner")
    graph.add_edge("planner",   "extractor")
    graph.add_edge("extractor", "ranker")
    graph.add_edge("ranker",    END)
    
    return graph.compile()

# ── Run karo ──
if __name__ == "__main__":
    pipeline = build_agent_pipeline()
    
    result = pipeline.invoke({
        "user_query": "Find best candidate for AI Engineer role at Eightfold",
        "job_description": """
            AI Agents Engineer at Eightfold.ai
            Required: Machine Learning, Gen AI, LLMs, NLP, 
            Python, TensorFlow, PyTorch, AWS, Docker, Kubernetes
            Experience: 1-3 years ML
        """,
        "parsed_jd": {},
        "candidates": [],
        "ranked_candidates": [],
        "final_response": ""
    })
    
    print(result["final_response"])