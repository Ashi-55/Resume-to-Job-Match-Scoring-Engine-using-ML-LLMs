import os
import argparse
from ml_engine import MLScoringEngine
from llm_engine import LLMReasoningEngine

def read_file(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Resume-to-Job Match Scoring Engine")
    parser.add_argument("--resume", default=os.path.join("data", "resume.txt"), help="Path to resume file")
    parser.add_argument("--job", default=os.path.join("data", "job_description.txt"), help="Path to job description file")
    args = parser.parse_args()

    print("=== Resume-to-Job Match Scoring Engine ===")
    
    # Paths
    resume_path = args.resume
    job_path = args.job
    
    # Read Data
    print(f"\nReading data from:\n- Resume: {resume_path}\n- Job: {job_path}")
    resume_text = read_file(resume_path)
    job_text = read_file(job_path)
    
    if not resume_text or not job_text:
        print("Aborting: Missing data files.")
        return

    # 1. ML Scoring
    print("\n[Step 1] Initializing ML Engine...")
    ml_engine = MLScoringEngine()
    print("Calculating Match Score...")
    score = ml_engine.calculate_score(resume_text, job_text)
    print(f"\n>>> MATCH SCORE: {score}%")
    
    # 2. LLM Reasoning
    print("\n[Step 2] Initializing LLM Engine...")
    llm_engine = LLMReasoningEngine()
    print("Generating AI Feedback...")
    feedback = llm_engine.generate_feedback(resume_text, job_text, score)
    
    print("\n=== ANALYSIS REPORT ===")
    print(feedback)
    print("=======================")

if __name__ == "__main__":
    main()
