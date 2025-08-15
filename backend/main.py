from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import fitz  # PyMuPDF for PDF text extraction
from sentence_transformers import SentenceTransformer, util
import os
import logging
from huggingface_hub import InferenceClient

logging.basicConfig(level=logging.INFO)
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_ID = os.getenv("MODEL_ID", "microsoft/Phi-3-mini-4k-instruct")
client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)
model = SentenceTransformer("all-MiniLM-L6-v2")

class JobInput(BaseModel):
    resume_text: str
    job_description: str

def generate_with_hf(resume: str, job_desc: str) -> tuple[str, str]:
    prompt = f"""
You are an expert resume writer and career coach.

Given the following resume and job description:
1) Tailor the resume to emphasize relevant skills and achievements.
2) Write a personalized cover letter.

Return in this EXACT format:

TAILORED RESUME:
[...your resume here...]

COVER LETTER:
[...your letter here...]

RESUME:
{resume[:3000]}

JOB DESCRIPTION:
{job_desc[:2000]}
""".strip()

    try:
        resp = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=900,
            temperature=0.3,
        )
        output = resp.choices[0].message.content.strip()

        tailored_resume = "Could not extract tailored resume."
        cover_letter = "Could not extract cover letter."

        if "COVER LETTER:" in output:
            resume_part, cover_letter = output.split("COVER LETTER:", 1)
            if "TAILORED RESUME:" in resume_part:
                tailored_resume = resume_part.split("TAILORED RESUME:", 1)[1].strip()
            else:
                tailored_resume = resume_part.strip()
            cover_letter = cover_letter.strip()
        else:
            tailored_resume = output

        return tailored_resume, cover_letter

    except Exception as e:
        logging.exception("HF generation failed")
        raise RuntimeError(f"AI generation failed: {e}")

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    try:
        doc = fitz.open(stream=contents, filetype="pdf")
        text = "\n\n".join(page.get_text().strip() for page in doc)
        if not text.strip():
            raise HTTPException(status_code=400, detail="No text found in PDF.")
        return {"extracted_text": text.strip()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to extract text: {e}")

@app.post("/analyze")
async def analyze(job: JobInput):
    try:
        resume_embedding = model.encode(job.resume_text)
        job_embedding = model.encode(job.job_description)
        similarity = util.cos_sim(resume_embedding, job_embedding).item()

        tailored_resume, cover_letter = generate_with_hf(
            job.resume_text, job.job_description
        )

        return {
            "match_score": round(similarity * 100, 2),
            "tailored_resume": tailored_resume,
            "cover_letter": cover_letter,
        }
    except Exception as e:
        logging.error(f"/analyze failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def root():
    return {"message": "Resume Buddy API is running"}

@app.get("/health")
def health():
    return {"ok": True}
