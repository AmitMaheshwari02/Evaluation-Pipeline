# RAG Evaluation Pipeline

A robust evaluation pipeline for Retrieval-Augmented Generation (RAG) systems using **LLM-as-a-judge**. This project implements core evaluation metrics and experiment tracking to ensure high-quality production outputs.

## 🚀 Key Features

- **LLM-as-a-Judge**: Uses advanced LLMs (like Llama 3 via Groq) to evaluate responses.
- **Three Core Metrics**:
  - **Context Precision**: Evaluates if the retrieved context is relevant to the question.
  - **Faithfulness**: Checks if the answer is grounded in the context (no hallucinations).
  - **Answer Relevancy**: Measures how directly the answer addresses the user query.
- **Production Logging**: Comprehensive logging using Python's `logging` module.
- **Experiment Tracking**: Automatically logs every evaluation run to `experiments.jsonl` for historical analysis.

## 🛠️ Setup

1. **Clone the repository** (if applicable).
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure Environment**:
   Create a `.env` file in the root directory and add your Groq API Key:
   ```env
   GROQ_API_KEY=your_api_key_here
   ```

## 📈 Usage

Run the evaluation pipeline:
```bash
python main.py
```

Check the results in:
- **Terminal Output**: Real-time evaluation results.
- **`evaluation_pipeline.log`**: Detailed log history.
- **`experiments.jsonl`**: Structured data for tracking experiments.

## 📂 Project Structure

- `main.py`: Core logic for evaluation and structured LLM responses.
- `requirements.txt`: Project dependencies.
- `experiments.jsonl`: Local experiment tracking store.
- `evaluation_pipeline.log`: Production-grade logs.
