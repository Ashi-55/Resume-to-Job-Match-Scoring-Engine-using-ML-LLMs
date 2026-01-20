from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# from sentence_transformers import SentenceTransformer, util # Uncomment for Deep Learning approach

class MLScoringEngine:
    def __init__(self, use_embeddings=False):
        self.use_embeddings = use_embeddings
        if self.use_embeddings:
            try:
                # print("Loading ML model: all-MiniLM-L6-v2 (Embeddings)...")
                # self.model = SentenceTransformer('all-MiniLM-L6-v2')
                print("Embedding model loading is currently disabled. Using TF-IDF.")
                self.use_embeddings = False
                self._init_tfidf()
            except Exception as e:
                print(f"Error loading embedding model: {e}. Fallback to TF-IDF.")
                self.use_embeddings = False
                self._init_tfidf()
        else:
            self._init_tfidf()

    def _init_tfidf(self):
        print("Loading ML model: TF-IDF Vectorizer...")
        self.vectorizer = TfidfVectorizer(stop_words='english')
        print("Model loaded successfully.")

    def calculate_score(self, resume_text, job_description_text):
        """
        Calculates the similarity score between resume and job description.
        Returns a score between 0 and 100.
        """
        try:
            if self.use_embeddings:
                # return self._calculate_embedding_score(resume_text, job_description_text)
                pass # Fallback to TF-IDF logic below for now
            
            # TF-IDF Logic
            # Fit and transform the texts
            tfidf_matrix = self.vectorizer.fit_transform([resume_text, job_description_text])
            
            # Calculate cosine similarity
            similarity_score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
            
            # Convert to percentage
            score = similarity_score[0][0] * 100
            return round(score, 2)
            
        except Exception as e:
            print(f"Error calculating score: {e}")
            return 0.0

    # def _calculate_embedding_score(self, resume_text, job_description_text):
    #     resume_embedding = self.model.encode(resume_text, convert_to_tensor=True)
    #     job_embedding = self.model.encode(job_description_text, convert_to_tensor=True)
    #     similarity_score = util.cos_sim(resume_embedding, job_embedding)
    #     return round(similarity_score.item() * 100, 2)

if __name__ == "__main__":
    # Test the engine
    engine = MLScoringEngine()
    score = engine.calculate_score("I love coding in Python", "Python developer needed")
    print(f"Test Score: {score}")
