"""
Evaluation Pipeline Build Karo
Production me sabse important.

Question:
* Apne RAG system ke liye evaluation pipeline banao:
    * Context precision
    * Faithfulness
    * Answer relevancy
* LLM-as-a-judge implement karo
* Logging + experiment tracking karo
"""

import os
import json
import logging
from datetime import datetime
from dotenv import load_dotenv

# Optional: If you want to use MLflow for experiment tracking, uncomment MLflow lines.
# import mlflow 

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# 1. LOGGING CONFIGURATION
# ==========================================
# Production-grade logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("evaluation_pipeline.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("RAGEvaluator")

load_dotenv()

# ==========================================
# 2. LLM-AS-A-JUDGE STRUCTURED OUTPUT
# ==========================================
class EvalResult(BaseModel):
    score: float = Field(description="Score between 0.0 and 1.0")
    reasoning: str = Field(description="Detailed reasoning for the given score")

class LLMJudgeEvaluator:
    def __init__(self, model_name: str = "llama-3.3-70b-versatile"):
        self.llm = ChatGroq(model_name=model_name, temperature=0.0)
        self.structured_llm = self.llm.with_structured_output(EvalResult)
        
    def evaluate_context_precision(self, question: str, context: str) -> EvalResult:
        logger.info("Evaluating Context Precision...")
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert evaluator for RAG systems. Evaluate 'Context Precision': Does the provided context contain the highly relevant information needed to answer the question? Provide a score (0.0 to 1.0) and reasoning."),
            ("human", "Question: {question}\n\nContext: {context}")
        ])
        chain = prompt | self.structured_llm
        return chain.invoke({"question": question, "context": context})

    def evaluate_faithfulness(self, question: str, context: str, answer: str) -> EvalResult:
        logger.info("Evaluating Faithfulness...")
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert evaluator for RAG systems. Evaluate 'Faithfulness': Is the generated answer completely grounded in the provided context? It should not contain external hallucinations. Provide a score (0.0 to 1.0) and reasoning."),
            ("human", "Question: {question}\n\nContext: {context}\n\nAnswer: {answer}")
        ])
        chain = prompt | self.structured_llm
        return chain.invoke({"question": question, "context": context, "answer": answer})

    def evaluate_answer_relevancy(self, question: str, answer: str) -> EvalResult:
        logger.info("Evaluating Answer Relevancy...")
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert evaluator for RAG systems. Evaluate 'Answer Relevancy': Does the answer directly and concisely address the user's question without rambling? Provide a score (0.0 to 1.0) and reasoning."),
            ("human", "Question: {question}\n\nAnswer: {answer}")
        ])
        chain = prompt | self.structured_llm
        return chain.invoke({"question": question, "answer": answer})

# ==========================================
# 3. EXPERIMENT TRACKING
# ==========================================
class ExperimentTracker:
    def __init__(self, file_path: str = "experiments.jsonl"):
        self.file_path = file_path
        
    def log_experiment(self, experiment_name: str, inputs: dict, results: dict):
        # Local JSONL Tracking
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "experiment_name": experiment_name,
            "inputs": inputs,
            "results": results
        }
        with open(self.file_path, "a") as f:
            f.write(json.dumps(log_entry) + "\n")
        logger.info(f"Experiment '{experiment_name}' saved to local tracker ({self.file_path})")
        
        # Optional MLflow Tracking Example:
        # mlflow.set_experiment("RAG_Evaluations")
        # with mlflow.start_run(run_name=experiment_name):
        #     mlflow.log_params(inputs)
        #     mlflow.log_metrics({
        #         "context_precision": results["context_precision"]["score"],
        #         "faithfulness": results["faithfulness"]["score"],
        #         "answer_relevancy": results["answer_relevancy"]["score"],
        #         "average_score": results["average_score"]
        #     })


def run_evaluation_pipeline():
    # Sample Mock Data for Evaluation
    question = "What is the capital of France and what is its population?"
    context = "Paris is the capital and most populous city of France. As of 2023, the population of Paris is estimated to be around 2.1 million residents."
    generated_answer = "Paris is the capital of France, with a population of about 2.1 million people."
    
    logger.info("=== Starting RAG Evaluation Pipeline ===")
    
    try:
        judge = LLMJudgeEvaluator()
        tracker = ExperimentTracker()
        
        # Run Evaluations
        cp_result = judge.evaluate_context_precision(question, context)
        ff_result = judge.evaluate_faithfulness(question, context, generated_answer)
        ar_result = judge.evaluate_answer_relevancy(question, generated_answer)
        
        logger.info(f"Context Precision: Score={cp_result.score} | Reasoning: {cp_result.reasoning}")
        logger.info(f"Faithfulness: Score={ff_result.score} | Reasoning: {ff_result.reasoning}")
        logger.info(f"Answer Relevancy: Score={ar_result.score} | Reasoning: {ar_result.reasoning}")
        
        avg_score = (cp_result.score + ff_result.score + ar_result.score) / 3.0
        
        # Tracking Inputs and Outputs
        inputs = {
            "question": question,
            "context": context,
            "generated_answer": generated_answer
        }
        
        results = {
            "context_precision": {"score": cp_result.score, "reasoning": cp_result.reasoning},
            "faithfulness": {"score": ff_result.score, "reasoning": ff_result.reasoning},
            "answer_relevancy": {"score": ar_result.score, "reasoning": ar_result.reasoning},
            "average_score": avg_score
        }
        
        tracker.log_experiment("RAG_Eval_v1", inputs, results)
        logger.info(f"=== Pipeline Completed. Average Score: {avg_score:.2f} ===")
        
    except Exception as e:
        logger.error(f"Error during evaluation pipeline execution: {e}")

if __name__ == "__main__":
    if not os.environ.get("GROQ_API_KEY"):
        logger.warning("GROQ_API_KEY not found in environment. Please add it to your .env file.")
    
    run_evaluation_pipeline()
