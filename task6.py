import math
import numpy as np


def cosine_similarity_manual(v1: list, v2: list) -> float:
    """Computes cosine similarity using pure Python."""
    
    # Dot product
    dot_product = sum(a * b for a, b in zip(v1, v2))
    
    # Magnitudes
    mag_v1 = math.sqrt(sum(x**2 for x in v1))
    mag_v2 = math.sqrt(sum(x**2 for x in v2))
    
    # Avoid division by zero
    if mag_v1 == 0 or mag_v2 == 0:
        return 0.0
    
    return dot_product / (mag_v1 * mag_v2)


def cosine_similarity_numpy(v1: list, v2: list) -> float:
    """Computes cosine similarity using numpy."""
    
    v1 = np.array(v1)
    v2 = np.array(v2)
    
    if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
        return 0.0
    
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))


# Simple mock embedding function
def get_embedding(word: str) -> list:
    embeddings = {
        "dog": [1.0, 1.0, 0.0],
        "puppy": [0.9, 1.1, 0.1],
        "automobile": [0.0, 0.1, 1.0],
    }
    return embeddings[word]


def compare_word_pairs() -> dict:
    """
    Compare similarity between word pairs.
    """
    
    dog = get_embedding("dog")
    puppy = get_embedding("puppy")
    automobile = get_embedding("automobile")
    
    sim_dog_puppy = cosine_similarity_manual(dog, puppy)
    sim_dog_auto = cosine_similarity_manual(dog, automobile)
    
    if sim_dog_puppy > sim_dog_auto:
        more_similar = "dog_vs_puppy"
    else:
        more_similar = "dog_vs_automobile"
    
    return {
        "dog_vs_puppy": sim_dog_puppy,
        "dog_vs_automobile": sim_dog_auto,
        "more_similar_pair": more_similar
    }


# Test run
if __name__ == "__main__":
    result = compare_word_pairs()
    print(result)