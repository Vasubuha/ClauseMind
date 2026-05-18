import json
from langchain_core.prompts import ChatPromptTemplate

class ClauseAnalyzer:
    """
    Advanced NLP Pipeline for Contracts:
    Clause Detection -> Semantic Classification -> Canonical Mapping -> Risk Scoring -> JSON
    """
    def __init__(self, llm):
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_template("""You are an expert legal AI. Analyze the following contract text.
Perform the following pipeline steps on the text:
1. Clause Detection: Identify distinct legal or operational clauses.
2. Semantic Classification: Classify the clause type (e.g., Termination, Indemnification, Payment).
3. Canonical Mapping: What is the standard industry equivalent or intent of this clause?
4. Risk Scoring: Score the risk as Low, Medium, or High to the party accepting the terms, and explain why.

Output EXACTLY as a valid JSON object. Do not include markdown code blocks (like ```json). Just output the raw JSON object.
Structure:
{{
    "clauses": [
        {{
            "detected_clause": "Short snippet or summary of the text",
            "classification": "Category",
            "canonical_mapping": "Standard meaning",
            "risk_score": "Low/Medium/High",
            "risk_rationale": "Reasoning"
        }}
    ]
}}

Contract Text:
{text}""")

    def analyze_text(self, text: str):
        prompt_val = self.prompt.invoke({"text": text})
        response = self.llm.invoke(prompt_val)
        
        content = response.content
        
        # Clean up possible markdown
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {"clauses": [], "error": "Failed to parse JSON", "raw": content}
