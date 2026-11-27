from pydantic import BaseModel
import requests
import numpy as np

EMBEDDING_URL = "http://localhost:7997/embeddings"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

class EmbeddingItem(BaseModel):
    embedding: list[float]
    index: int
    object: str = "embedding"


class EmbeddingResponse(BaseModel):
    data: list[EmbeddingItem]
    model: str
    object: str = "list"


def post_request(texts: list[str], embedding_url: str = EMBEDDING_URL, model: str = MODEL_NAME) -> requests.Response:
    return requests.post(
        url=embedding_url,    
        json={
            "model": model,
            "input": texts
        }
    )


def get_embeddings(texts):
    """Convert text to embedding vectors."""
    if isinstance(texts, str):
        texts = [texts]

    response = post_request(texts=texts)
    parsed_resp = EmbeddingResponse.model_validate_json(response.text)
    vectors = np.asarray([item.embedding for item in parsed_resp.data],  dtype=np.float32)
    return vectors


if __name__ == "__main__":
    from sklearn.metrics.pairwise import cosine_similarity
    sentences = [
        "The cat is sleeping on the couch",
        "A kitten is playing with a toy",
        "The dog is running in the park"
    ]
    embeddings = get_embeddings(sentences)
    cat_kitten = cosine_similarity(np.asarray([embeddings[0]]), np.asarray([embeddings[1]]))[0][0] 
    cat_dog = cosine_similarity(np.asarray([embeddings[0]]), np.asarray([embeddings[2]]))[0][0]
    print(f"Cat vs Kitten: {cat_kitten:.3f}") # Cat vs Kitten: 0.385
    print(f"Cat vs Dog: {cat_dog:.3f}") # Cat vs Dog: 0.200