import streamlit as st
import tempfile
import sys
import os

# Add current directory to path so relative imports work seamlessly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.document_processor import process_pdf
from utils.vector_store import create_vector_store
from services.llm_service import RAGService
from services.analytics_service import AnalyticsService
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

st.set_page_config(page_title="Contract Intelligence Dashboard", layout="wide")

# Custom CSS for styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    .metric-header {
        font-weight: 600;
        font-size: 1.2rem;
        color: #1f2937;
        margin-bottom: 10px;
        border-bottom: 2px solid #e5e7eb;
        padding-bottom: 5px;
    }
</style>
""", unsafe_allow_html=True)

st.title("Contract Intelligence Dashboard")
st.markdown("Instantly extract key clauses, risks, dates, and stakeholders from 500+ page contracts without hallucination.")

with st.sidebar:
    st.header("Document Upload")
    uploaded_file = st.file_uploader("Upload Legal Contract (PDF)", type="pdf")

if uploaded_file:
    # Save uploaded file to temp to use with PyPDFLoader
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
        
    if "vector_store" not in st.session_state or st.session_state.get('last_uploaded') != uploaded_file.name:
        with st.spinner("Analyzing document (Extracting text, Chunking, Generating Embeddings)..."):
            chunks, num_pages = process_pdf(tmp_path)
            vector_store = create_vector_store(chunks)
            
            st.session_state.vector_store = vector_store
            st.session_state.last_uploaded = uploaded_file.name
            st.session_state.num_pages = num_pages
            
        st.success(f"Successfully processed {st.session_state.num_pages} pages!")
        
    vector_store = st.session_state.vector_store
    rag_service = RAGService(vector_store)

    # Dashboard Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Executive Summary Dashboard", "Deep-Dive Q&A", "Advanced NLP Pipeline", "Visual Analytics"])
    
    with tab1:
        st.header("Automated Insights Extraction")
        st.markdown("Automatically retrieve the most critical clauses across the entire document.")
        
        if st.button("Generate Dashboard Insights", type="primary"):
            with st.spinner("Extracting Risks, Dates, and Stakeholders (this ensures citations)..."):
                
                # Fetching key insights via RAG
                risks_res = rag_service.query("What are the key legal, financial, or operational risks, liabilities, and penalties mentioned in the document? Provide a concise bulleted list.")
                dates_res = rag_service.query("What are the important dates, deadlines, termination conditions, and timelines mentioned in the document? Provide a concise bulleted list.")
                stakeholders_res = rag_service.query("Who are the key stakeholders, parties, entities, and individuals mentioned in the document? What are their roles? Provide a concise bulleted list.")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown('<div class="metric-card"><div class="metric-header">Key Risks & Liabilities</div>', unsafe_allow_html=True)
                    st.write(risks_res['answer'])
                    st.markdown('</div>', unsafe_allow_html=True)
                with col2:
                    st.markdown('<div class="metric-card"><div class="metric-header">Important Dates</div>', unsafe_allow_html=True)
                    st.write(dates_res['answer'])
                    st.markdown('</div>', unsafe_allow_html=True)
                with col3:
                    st.markdown('<div class="metric-card"><div class="metric-header">Stakeholders</div>', unsafe_allow_html=True)
                    st.write(stakeholders_res['answer'])
                    st.markdown('</div>', unsafe_allow_html=True)

    with tab2:
        st.header("Enterprise Q&A Deep-Dive")
        
        if "qa_history" not in st.session_state:
            st.session_state.qa_history = []
            
        qa_col1, qa_col2 = st.columns([1, 3])
        
        with qa_col1:
            st.subheader("Query History")
            for idx, item in enumerate(reversed(st.session_state.qa_history)):
                st.markdown(f"**Q:** {item['question']}")
                conf_color = "green" if item['confidence'] == "High" else "orange" if item['confidence'] == "Medium" else "red"
                st.markdown(f"<span style='font-size:12px; color:{conf_color}; font-weight:bold;'>{item['confidence']} Confidence</span>", unsafe_allow_html=True)
                st.divider()
                
        with qa_col2:
            user_question = st.text_input("Ask a complex legal question (e.g., 'Under what conditions can the contract be terminated?')")
            
            if user_question:
                with st.spinner("Synthesizing legal reasoning..."):
                    result = rag_service.query(user_question)
                    parsed = result.get('parsed', {})
                    
                    st.session_state.qa_history.append({
                        "question": user_question,
                        "confidence": parsed.get("confidence", "Unknown")
                    })
                    
                    conf = parsed.get("confidence", "Medium")
                    conf_color = "green" if conf == "High" else "orange" if conf == "Medium" else "red"
                    tags_html = "".join([f"<span style='background:#e2e8f0; color:#1e293b; padding:2px 8px; border-radius:12px; font-size:12px; margin-right:5px;'>{t}</span>" for t in parsed.get("tags", [])])
                    
                    st.markdown(f"<div style='margin-bottom:15px;'><span style='background:{conf_color}; color:white; padding:2px 8px; border-radius:12px; font-size:12px; font-weight:bold; margin-right:10px;'>{conf} Confidence</span>{tags_html}</div>", unsafe_allow_html=True)
                    
                    st.markdown(f"""
                    <div style='background-color: #f8fafc; border-left: 4px solid #3b82f6; padding: 15px; margin-bottom: 20px; border-radius: 0 8px 8px 0;'>
                        <h4 style='margin-top:0; color:#1e293b;'>Synthesized Answer</h4>
                        <p style='color:#334155; margin-bottom:0;'>{parsed.get("final_answer", result.get("answer"))}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    col_reason, col_source = st.columns(2)
                    with col_reason:
                        with st.expander("Legal Reasoning", expanded=True):
                            st.write(parsed.get("reasoning", "N/A"))
                    
                    with col_source:
                        with st.expander("Source Evidence", expanded=True):
                            for q in parsed.get("quotes", []):
                                st.markdown(f"<div style='border-left:2px solid #cbd5e1; padding-left:10px; margin-bottom:10px; font-style:italic; font-size:0.9em; color:#475569;'>\"{q}\"</div>", unsafe_allow_html=True)
                            
                            st.write("**References:**")
                            for p in parsed.get("pages", []):
                                st.markdown(f"<a href='#' style='text-decoration:none; color:#2563eb;'>Open PDF {p}</a>", unsafe_allow_html=True)
                                
                    st.divider()
                    st.subheader("Extracted Context (Side-by-Side)")
                    ctx_cols = st.columns(min(len(result['context']), 3))
                    for i, doc in enumerate(result['context'][:3]):
                        with ctx_cols[i]:
                            page_num = doc.metadata.get('page', 'Unknown')
                            st.caption(f"Page {page_num}")
                            st.markdown(f"<div style='background:#f1f5f9; padding:10px; border-radius:5px; font-size:0.8rem; height:200px; overflow-y:auto; color:#334155;'>{doc.page_content}</div>", unsafe_allow_html=True)

    with tab3:
        st.header("Advanced NLP Pipeline")
        st.markdown("**Architecture:** `PDF → Text Extraction → Chunking → Clause Detection → Semantic Classification → Canonical Clause Mapping → Risk Scoring → Structured JSON`")
        
        analysis_query = st.text_input("Enter a clause topic to analyze through the pipeline (e.g., 'Termination', 'Liability', 'Confidentiality')", value="Termination")
        if st.button("Run Full Pipeline", type="primary"):
            with st.spinner("Executing pipeline phases..."):
                from services.clause_analyzer import ClauseAnalyzer
                
                # Retrieve relevant chunks for the topic
                docs = vector_store.similarity_search(analysis_query, k=3)
                combined_text = "\n\n".join([d.page_content for d in docs])
                
                # Run advanced analysis
                analyzer = ClauseAnalyzer(rag_service.llm)
                results = analyzer.analyze_text(combined_text)
                
                if "error" in results:
                    st.error("Pipeline Error: Failed to generate structured JSON.")
                    st.write(results.get("raw"))
                else:
                    st.subheader("1. Structured JSON Output")
                    with st.expander("View Raw JSON"):
                        st.json(results)
                    
                    st.subheader("2. Clause Risk Dashboard")
                    for clause in results.get("clauses", []):
                        score = clause.get('risk_score', 'Unknown')
                        color = "red" if score == "High" else "orange" if score == "Medium" else "green"
                        
                        st.markdown(f"### {clause.get('classification')}")
                        st.markdown(f"**Detected Clause:** `{clause.get('detected_clause')}`")
                        st.markdown(f"**Canonical Mapping:** {clause.get('canonical_mapping')}")
                        st.markdown(f"**Risk Score:** :{color}[**{score}**] - {clause.get('risk_rationale')}")
                        st.divider()

    with tab4:
        st.header("Visual Analytics Dashboard")
        st.markdown("Macro-level visualization of contract risks, composition, and timelines.")
        
        if st.button("Generate Analytics Dashboard", type="primary"):
            with st.spinner("Compiling macro-analytics from document context..."):
                analytics_service = AnalyticsService(rag_service.llm, vector_store)
                data = analytics_service.generate_analytics()
                
                if not data or "error" in data:
                    st.error("Failed to generate analytics data.")
                else:
                    # 1. Risk Trend Score (Gauge)
                    st.subheader("Overall Risk Trend Score")
                    score = data.get("risk_trend_score", 0)
                    fig_gauge = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = score,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Contract Danger Level"},
                        gauge = {'axis': {'range': [None, 100]},
                                 'bar': {'color': "darkred" if score > 70 else "orange" if score > 40 else "green"}}
                    ))
                    st.plotly_chart(fig_gauge, use_container_width=True)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # 2. Risk Heatmap
                        st.subheader("Risk Heatmap")
                        heatmap_data = data.get("risk_heatmap", [])
                        if heatmap_data:
                            df_heat = pd.DataFrame(heatmap_data)
                            fig_heat = px.density_heatmap(df_heat, x="category", y="severity", 
                                                          title="High-risk concentration",
                                                          color_continuous_scale="Reds")
                            st.plotly_chart(fig_heat, use_container_width=True)
                            
                        # 4. Stakeholder Graph (Table representation for simplicity)
                        st.subheader("Stakeholder Graph")
                        st.markdown("*Relationship mapping*")
                        edges = data.get("stakeholders", {}).get("edges", [])
                        if edges:
                            df_edges = pd.DataFrame(edges)
                            st.dataframe(df_edges, use_container_width=True)
                            
                    with col2:
                        # 3. Clause Distribution
                        st.subheader("Clause Distribution")
                        clause_data = data.get("clause_distribution", {})
                        if clause_data:
                            fig_pie = px.pie(names=list(clause_data.keys()), values=list(clause_data.values()), 
                                             title="Contract composition")
                            st.plotly_chart(fig_pie, use_container_width=True)
                            
                        # 5. Timeline View
                        st.subheader("Timeline View")
                        st.markdown("*Obligations & deadlines*")
                        timeline_data = data.get("timeline", [])
                        if timeline_data:
                            df_time = pd.DataFrame(timeline_data)
                            st.dataframe(df_time, use_container_width=True)

elif not uploaded_file:
    st.info("Welcome! Please upload a PDF document in the sidebar to generate the intelligence dashboard.")
