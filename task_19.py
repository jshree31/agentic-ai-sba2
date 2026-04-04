"""
TASK 19: Create a LangSmith Dataset and Add Examples
------------------------------------------------------
Use the LangSmith SDK to:
  1. Create a dataset named "rag-eval-dataset".
  2. Add 3 question-answer example pairs to it.
  3. Return the dataset id as a string.

Examples to add:
  Q: "What does RAG stand for?"
     A: "Retrieval-Augmented Generation"
  Q: "What PostgreSQL extension enables vector search?"
     A: "pgvector"
  Q: "What LangChain tool provides observability?"
     A: "LangSmith"

HINT:
  from langsmith import Client
  client = Client()

  dataset = client.create_dataset("rag-eval-dataset")
  client.create_examples(
      inputs=[{"question": q} for q in questions],
      outputs=[{"answer": a} for a in answers],
      dataset_id=dataset.id
  )
"""

from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

def create_langsmith_dataset() -> str:
    """Creates a LangSmith dataset with 3 examples. Returns dataset id."""

    client = Client()

    dataset = client.create_dataset(
        dataset_name="rag-eval-dataset",
        description="Evaluation dataset for RAG pipelines"
    )

    questions = [
        "What does RAG stand for?",
        "What PostgreSQL extension enables vector search?",
        "What LangChain tool provides observability?",
    ]

    answers = [
        "Retrieval-Augmented Generation",
        "pgvector",
        "LangSmith",
    ]

    client.create_examples(
        inputs=[{"question": q} for q in questions],
        outputs=[{"answer": a} for a in answers],
        dataset_id=dataset.id,
    )

    return dataset.id

if __name__ == "__main__":
    dataset_id = create_langsmith_dataset()
    print(f"  Dataset ID: {dataset_id}")

# Output:
#   Dataset ID: f328144d-af75-4432-a025-bacb5e1261b8