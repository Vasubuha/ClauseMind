import json
from langchain_core.prompts import ChatPromptTemplate

class AnalyticsService:
    def __init__(self, llm, vector_store):
        self.llm = llm
        self.vector_store = vector_store
        
        self.prompt = ChatPromptTemplate.from_template("""You are a legal AI data analyst. 
Based on the provided contract excerpts, generate structured JSON data to power visual analytics dashboards.
Extract the following:
1. Risk Heatmap Data: List of risks with "category" (e.g., Financial, Legal, Operational, Compliance, Strategic) and "severity" (integer 1 to 10).
2. Clause Distribution: A mapping of clause types to their approximate count or significance weight in the text (e.g., {{"Termination": 2, "Payment": 5}}).
3. Timeline: List of events with "date" (can be relative like "Upon signing", "30 days post-termination") and "event".
4. Stakeholders: A list of relationships. "nodes" (parties) and "edges" (how they interact).
5. Overall Risk Score: A single integer from 0 to 100 representing overall danger or liability exposure.

Output EXACTLY as a valid JSON object. Do not include markdown code blocks (like ```json).
Structure:
{{
    "risk_heatmap": [{{"category": "Financial", "severity": 8, "risk_name": "Late Payment Penalty"}}, ...],
    "clause_distribution": {{"Termination": 2, "Payment": 5, "Confidentiality": 3, ...}},
    "timeline": [{{"date": "2024-01-01", "event": "Start"}}, ...],
    "stakeholders": {{
        "nodes": [{{"id": "Company A"}}, {{"id": "Company B"}}],
        "edges": [{{"source": "Company A", "target": "Company B", "label": "pays"}}]
    }},
    "risk_trend_score": 75
}}

Contract Excerpts:
{context}""")

    def generate_analytics(self):
        # Fetch a broad sample of the contract covering risks, dates, and parties
        docs = self.vector_store.similarity_search("risks liabilities termination dates deadlines parties stakeholders", k=8)
        context_text = "\n\n".join([d.page_content for d in docs])
        
        prompt_val = self.prompt.invoke({"context": context_text})
        response = self.llm.invoke(prompt_val)
        
        content = response.content.strip()
        if content.startswith("```json"): content = content[7:]
        if content.endswith("```"): content = content[:-3]
        
        try:
            return json.loads(content.strip())
        except json.JSONDecodeError as e:
            return {"error": "JSON parse error", "raw": content}
