import streamlit as st
from multi_agent import build_agent_pipeline
import time

# Page config
st.set_page_config(
    page_title="SmartHire AI",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main { background-color: #0B0C10; }
    .stApp { background-color: #0B0C10; color: #E8E8F0; }
    .score-box {
        background: #12141A;
        border-radius: 10px;
        padding: 20px;
        border: 1px solid #1F2230;
        text-align: center;
    }
    .big-score {
        font-size: 48px;
        font-weight: bold;
        color: #7C6EFA;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.title("🤖 SmartHire AI Agent")
st.caption("Multi-agent system — Planner → Extractor → Ranker")

st.divider()

# Layout — 2 columns
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📋 Job Description")
    jd_text = st.text_area(
        "Job description paste karo:",
        height=200,
        value="""AI Agents Engineer at Eightfold.ai
Required: Machine Learning, Gen AI, LLMs, NLP, 
Python, TensorFlow, PyTorch, AWS, Docker, Kubernetes
Experience: 1-3 years ML
Education: Master's or PhD in CS or AI"""
    )
    
    st.subheader("📄 Resume Upload")
    uploaded_file = st.file_uploader(
        "Resume PDF upload karo",
        type=["pdf"]
    )
    
    # Save uploaded file
    if uploaded_file:
        with open("uploaded_resume.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"✅ {uploaded_file.name} uploaded!")

with col2:
    st.subheader("💬 Query")
    user_query = st.text_input(
        "Kya jaanna chahte ho?",
        value="Find best candidate for AI Engineer role at Eightfold"
    )
    
    analyze_btn = st.button(
        "🚀 Analyze with AI Agents",
        use_container_width=True,
        type="primary"
    )
    
    if analyze_btn:
        if not uploaded_file:
            st.error("❌ Pehle resume upload karo!")
        else:
            # 3 agents ka progress dikhao
            with st.status("🤖 AI Agents kaam kar rahe hain...", expanded=True) as status:
                st.write("🧠 Planner Agent: Plan bana raha hai...")
                time.sleep(1)
                st.write("📄 Extractor Agent: Resume padh raha hai...")
                time.sleep(1)
                st.write("🏆 Ranker Agent: Score calculate kar raha hai...")
                
                # Pipeline run karo
                pipeline = build_agent_pipeline()
                result = pipeline.invoke({
                    "user_query": user_query,
                    "job_description": jd_text,
                    "parsed_jd": {},
                    "candidates": [],
                    "ranked_candidates": [],
                    "final_response": ""
                })
                
                status.update(label="✅ Analysis Complete!", state="complete")
            
            # Results dikhao
            st.divider()
            
            if result["ranked_candidates"]:
                candidate = result["ranked_candidates"][0]
                
                # Score box
                score = candidate["score"]
                st.markdown(f"""
                <div class="score-box">
                    <div class="big-score">{score}%</div>
                    <div>Match Score</div>
                </div>
                """, unsafe_allow_html=True)
                
                st.divider()
                
                # Matched skills
                st.subheader(f"👤 {candidate['name']}")
                
                col_a, col_b = st.columns(2)
                
                with col_a:
                    st.markdown("**✅ Matched Skills**")
                    for skill in candidate["matched_skills"]:
                        st.success(skill)
                
                with col_b:
                    st.markdown("**❌ Missing Skills**")
                    for skill in candidate["missing_skills"]:
                        st.error(skill)
                
                # Progress bar
                st.divider()
                st.markdown("**📊 Overall Match**")
                st.progress(score / 100)
                
                if score >= 70:
                    st.balloons()
                    st.success("🎉 Strong match — Apply karo!")
                elif score >= 40:
                    st.warning("⚡ Partial match — Kuch skills seekhni hain!")
                else:
                    st.error("📚 Low match — Project complete karo pehle!")