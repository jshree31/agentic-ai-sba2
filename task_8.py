"""
TASK 8: Compare Two Embedding Models
--------------------------------------
Embed the same sentence using two different OpenAI models:
  Model A: text-embedding-3-small   (1536 dims)
  Model B: text-embedding-3-large   (3072 dims)

For the sentence:  "Vector databases power semantic search."

Return a dict:
  {
    "sentence"   : str,
    "model_a"    : {"model": str, "dims": int, "first_3": list[float]},
    "model_b"    : {"model": str, "dims": int, "first_3": list[float]},
    "dim_ratio"  : float   # model_b_dims / model_a_dims
  }

HINT:
  OpenAIEmbeddings(model="text-embedding-3-small")
  OpenAIEmbeddings(model="text-embedding-3-large")
  embeddings.embed_query(sentence) → single vector (list of floats)
"""

from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

def compare_embedding_models(sentence: str) -> dict:
    """Embeds a sentence with two models and compares their dimensions."""

    # Model A: text-embedding-3-small   (1536 dims)
    embedding_small = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_small = embedding_small.embed_query(sentence)
    dimens_small = len(vector_small)

    #Model B: text-embedding-3-large   (3072 dims)
    embedding_large = OpenAIEmbeddings(model="text-embedding-3-large")
    vector_large = embedding_large.embed_query(sentence)
    dimens_large = len(vector_large)

    return {
        "sentence"   : sentence,
        "model_a"    : 
        {
            "model": "text-embedding-3-small",
            "dims": dimens_small, 
            "first_3": vector_small[:3]
        },
        "model_b"    : 
        {
            "model": "text-embedding-3-large", 
            "dims": dimens_large, 
            "first_3": vector_large[:3]
        },
        "dim_ratio"  : dimens_large/dimens_small
    }

if __name__ == "__main__":
    model_cmp = compare_embedding_models("Vector databases power semantic search.")
    print(f"  Model A dims : {model_cmp.get('model_a', {}).get('dims')}")
    print(f"  Model B dims : {model_cmp.get('model_b', {}).get('dims')}")
    print(f"  Dim ratio    : {model_cmp.get('dim_ratio')}")


# Output:
#   Model A dims : 1536
#   Model B dims : 3072
#   Dim ratio    : 2.0