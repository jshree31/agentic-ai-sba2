"""
TASK 18: LangSmith Tracing
-----------------------------
Instrument a simple LCEL chain so every invocation is
traced in LangSmith.  Your function should:
  1. Set LANGCHAIN_TRACING_V2=true and LANGCHAIN_PROJECT.
  2. Build the same basic LCEL chain from Task 1.
  3. Add run_name and tags to the invocation config.
  4. Return the response AND the run_id of the trace.

Expected return:
  {"answer": str, "run_id": str}

HINT:
  from langchain_core.tracers.context import collect_runs

  with collect_runs() as cb:
      result = chain.invoke(
          {"topic": topic},
          config={"run_name": "task18_trace", "tags": ["challenge"]}
      )
  run_id = str(cb.traced_runs[0].id)
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tracers.context import collect_runs
from dotenv import load_dotenv

load_dotenv()

def traced_chain(topic: str) -> dict:
    """Runs a chain with LangSmith tracing. Returns answer and run_id."""

    prompt = ChatPromptTemplate.from_template(
        "Write a concise one-paragraph explanation about {topic}."
    )

    llm = ChatOpenAI(model="gpt-4o-mini")
    parser = StrOutputParser()

    chain = prompt | llm | parser

    with collect_runs() as cb:
        answer = chain.invoke(
            {"topic": topic},
            config={
                "run_name": "task18",
                "tags": ["challenge"],
            },
        )

    run_id = str(cb.traced_runs[0].id)

    return {
        "answer": answer,
        "run_id": run_id,
    }

if __name__ == "__main__":
    traced = traced_chain("embeddings")
    print(f"  Answer : {str(traced.get('answer', ''))[:80]}")
    print(f"  Run ID : {traced.get('run_id')}")

# Output:
#  Answer : Embeddings are a representation of objects in a continuous vector space, where s
#  Run ID : 019d5903-ab6d-74a1-bc8f-3030d0eda7a3