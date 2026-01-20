# Resume-to-Job Match Scoring Engine (ML + LLM Hybrid)

A smart system that combines Machine Learning for objective scoring and Large Language Models (LLMs) for subjective reasoning.

## Architecture

1.  **ML Engine (`ml_engine.py`)**:
    *   **Goal**: Calculate a semantic similarity score (0-100%) between the resume and job description.
    *   **Technique**: Uses TF-IDF Vectorization and Cosine Similarity (lightweight and effective).
    *   **Future Upgrade**: Code structure supports switching to Deep Learning embeddings (e.g., `sentence-transformers`) for even better semantic understanding.

2.  **LLM Engine (`llm_engine.py`)**:
    *   **Goal**: Explain *why* the score is what it is.
    *   **Technique**: Constructs a prompt with the texts and the score, asking the LLM to provide feedback, missing skills, and a recommendation.
    *   **Provider**: OpenAI API (requires API Key).

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Configure API Key**:
    *   Rename `.env.example` to `.env`.
    *   Add your OpenAI API key: `OPENAI_API_KEY=sk-...`
    *   *Note: If no key is provided, the system will use a Mock response for demonstration.*

## Usage

**Run with default sample data:**
```bash
python main.py
```

**Run with custom files:**
```bash
python main.py --resume "path/to/my_resume.txt" --job "path/to/job.txt"
```

## Sample Data

Check the `data/` directory for `resume.txt` and `job_description.txt` to see the format.
