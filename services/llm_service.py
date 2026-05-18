import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

class RAGService:
    """
    Service to handle LLM interactions, prompts, and retrieval augmented generation.
    """
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.llm = ChatGroq(
            groq_api_key=os.environ["GROQ_API_KEY"], 
            model="openai/gpt-oss-120b",
            temperature=0.1
        )
        
        # Enterprise JSON Prompt for Q&A
        self.prompt_template = ChatPromptTemplate.from_template("""You are an expert legal AI assistant.
        
CRITICAL INSTRUCTIONS:
1. ONLY use the provided context to answer the question.
2. Output EXACTLY as a valid JSON object. Do not include markdown code blocks (like ```json).
3. Structure your JSON exactly like this:
{{
    "confidence": "High" or "Medium" or "Low",
    "tags": ["Tag1", "Tag2"],
    "final_answer": "Clear, concise answer summarizing findings.",
    "reasoning": "Step-by-step legal interpretation and rationale.",
    "quotes": ["Exact string quote from the text", "Another exact quote"],
    "pages": ["Page X", "Page Y"]
}}

Context:
{context}

Question: {input}""")

    def query(self, query: str):
        """
        Executes a RAG query by searching the vector store and passing context to the LLM.
        """
        docs = self.vector_store.similarity_search(query, k=5)
        
        context_text = "\n\n".join([f"--- Page {d.metadata.get('page', 'Unknown')} ---\n{d.page_content}" for d in docs])
        
        prompt_val = self.prompt_template.invoke({"context": context_text, "input": query})
        response = self.llm.invoke(prompt_val)
        
        content = response.content.strip()
        if content.startswith("```json"): content = content[7:]
        if content.endswith("```"): content = content[:-3]
        
        import json
        try:
            parsed = json.loads(content.strip())
        except Exception:
            parsed = {"final_answer": content, "confidence": "Unknown", "tags": [], "reasoning": "Failed to parse structured JSON.", "quotes": [], "pages": []}
            
        # Keep backwards compatibility for tab1 which looks for 'answer'
        return {"answer": parsed.get("final_answer", content), "parsed": parsed, "context": docs}
