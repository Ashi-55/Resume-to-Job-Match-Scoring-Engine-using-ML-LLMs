import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class LLMReasoningEngine:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.client = None
        if self.api_key:
            try:
                self.client = OpenAI(api_key=self.api_key)
                print("LLM Engine: API Key loaded.")
            except Exception as e:
                print(f"LLM Engine Error: {e}")
        else:
            print("LLM Engine Warning: No OpenAI API key found. Using mock mode.")

    def generate_feedback(self, resume_text, job_description_text, score):
        """
        Generates reasoning for the match score using an LLM.
        """
        prompt = f"""
        You are an expert HR and AI Resume Scorer.
        
        Job Description:
        {job_description_text}
        
        Candidate Resume:
        {resume_text}
        
        Match Score: {score}%
        
        Task:
        1. Explain why the candidate received this score.
        2. Highlight 3 key matching skills.
        3. Identify 3 missing keywords or skills from the resume that are in the job description.
        4. Provide a brief recommendation (Interview or Reject).
        
        Output Format:
        **Reasoning:** ...
        **Matching Skills:** ...
        **Missing Skills:** ...
        **Recommendation:** ...
        """
        
        if self.client:
            try:
                response = self.client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=500
                )
                return response.choices[0].message.content
            except Exception as e:
                print(f"Error calling LLM API: {e}")
                # Fallthrough to mock response if API fails
        
        # Mock Response for demonstration
        return f"""
        [MOCK RESPONSE - Configure OPENAI_API_KEY to get real AI reasoning]
        
        **Reasoning:**
        The candidate has a solid background in Machine Learning and Python, which aligns well with the core requirements. However, the score of {score}% reflects a gap in specific MLOps tools and advanced cloud platform experience required for the Senior role.
        
        **Matching Skills:**
        - Python & Machine Learning (Scikit-learn, TensorFlow)
        - AWS Experience
        - Data Pipeline Optimization
        
        **Missing Skills:**
        - PyTorch (Job requires both PyTorch and TF)
        - Kubernetes & MLflow (MLOps tools)
        - Large Language Models (LLMs) experience
        
        **Recommendation:**
        Interview. The candidate has strong fundamentals and could learn the missing tools quickly, though they might be better suited for a mid-level role than the Senior role described.
        """

if __name__ == "__main__":
    engine = LLMReasoningEngine()
    print(engine.generate_feedback("Resume...", "Job...", 75))
