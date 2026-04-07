from langsmith.evaluation import evaluate
from langsmith.evaluation import evaluate
import os
from dotenv import load_dotenv

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")  


def run_langsmith_evaluation() -> dict:
    """Evaluates the RAG pipeline on the LangSmith dataset."""
    
    # 1. Target function (your RAG pipeline)
    def target(inputs: dict) -> dict:
        answer = basic_rag_pipeline(RAG_DOCUMENTS, inputs["question"])
        return {"answer": answer}
    
    # 2. Custom evaluator (simple match check)
    def simple_match_evaluator(run, example):
        predicted = run.outputs["answer"].lower()
        expected = example.outputs["answer"].lower()
        
        score = 1.0 if expected in predicted else 0.0
        
        return {
            "key": "contains_expected_answer",
            "score": score
        }
    
    # 3. Run evaluation
    results = evaluate(
        target,
        data="rag-eval-dataset",   # dataset name from Task 19
        evaluators=[simple_match_evaluator],
        experiment_prefix="rag-challenge-eval",
    )
    
    # 4. Compute summary
    scores = [r["evaluation_results"]["results"][0]["score"] for r in results]
    
    num_examples = len(scores)
    pass_rate = sum(scores) / num_examples if num_examples > 0 else 0.0
    
    return {
        "dataset": "rag-eval-dataset",
        "num_examples": num_examples,
        "pass_rate": pass_rate
    }

if __name__ == "__main__":
    result = run_langsmith_evaluation()
    print(result)