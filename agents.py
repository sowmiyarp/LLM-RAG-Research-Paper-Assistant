from google import genai
import os 
from dotenv import load_dotenv

load_dotenv()


client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def rewrite_question(history, current_question):
    prompt = f"""
You are a query rewriter.

Given the conversation history and the current question,
rewrite the question so it is self-contained and clear.

RULES:
- Keep it short
- Preserve original intent
- Do not answer, only rewrite

History:
{history}

Question:
{current_question}

Rewritten Question:
"""
    response = client.models.generate_content(
        model="models/gemini-3.1-flash-lite-preview",
        contents=prompt
    )

    return response.text.strip()
    
 


def answer_agent(context, question):
    prompt = f"""
You are an expert research paper assistant.

STRICT RULES:
- Answer ONLY using the given context
- Do NOT use outside knowledge
- Do NOT guess or hallucinate
- If answer is not clearly present, say: "Answer not found in document"
- Ensure technical definitions are accurate
- Add citations like [1], [2] using chunk number
- If question says "briefly", answer in 2–3 lines only

ANSWER STYLE:
- Be concise and exam-ready
- Maximum 4–5 bullet points OR short paragraph
- No unnecessary explanation
- No phrases like "based on the context"
- Focus exactly on what the question asks (objective, method, result, role, etc.)

PRECISION RULES:
- Do NOT expand abbreviations unless clearly defined in context
- Avoid generic textbook definitions
- Prefer paper-specific wording

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model="models/gemini-3.1-flash-lite-preview",
        contents=prompt
    )

    return response.text


def summary_agent(context):
    response = client.models.generate_content(
        model="models/gemini-3.1-flash-lite-preview",
        contents=f"Summarize clearly:\n{context}"
    )

    return response.text

def section_summary_agent(context):
    prompt = f"""
Identify which section this content belongs to:
(Objective / Method / Results / Conclusion)

Then give a short summary.

Context:
{context}

Output format:
Section:
Summary:
"""

    response = client.models.generate_content(
        model="models/gemini-3.1-flash-lite-preview",
        contents=prompt
    )

    return response.text
