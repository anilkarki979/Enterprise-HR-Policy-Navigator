# AWS Cloud Knowledge Assistant (RAG + Amazon Bedrock)

## 1. Project Overview
This project implements an **Enterprise HR Policy Navigator** using **Generative AI** to answer employee questions about company policies in a **grounded, reliable, and explainable** manner.

The system leverages **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from a curated **Human Resources (HR) policy knowledge base** and uses **Amazon Bedrock** for language model inference.
The assistant strictly avoids hallucination by answering **only from retrieved context** and provides **explicit citations** for every response.

---

## 2. Problem Statement
Employee policies and handbooks are often scattered across dense PDF or markdown documents, making it difficult for employees to quickly find accurate answers regarding complex rules (leave, benefits, WFH rules). This leads to frequent, repetitive questions for the HR team and potential compliance risks due to misinformation.

**Goal:**
Build a safe, low-risk GenAI assistant that:
- Answers **HR policy questions** accurately.
- Grounds responses in **trusted internal policy documents**.
- Clearly shows sources for every answer.
- Prevents hallucinations through strict controls.

---

## 3. Solution Architecture
The solution follows a **Retrieval-Augmented Generation (RAG)** architecture:

1. AWS markdown documents are ingested and chunked
2. Text chunks are embedded using **Amazon Titan Embeddings (Bedrock)**
3. Embeddings are stored in a local **Chroma vector database**
4. User queries retrieve the most relevant chunks
5. A **Bedrock chat model** generates answers using only retrieved context
6. The UI displays answers with citations and confidence level

---

## 4. Key Technologies Used
- **Amazon Bedrock** – LLM inference and embeddings
- **LangChain** – Orchestration and RAG pipeline
- **ChromaDB** – Vector storage and similarity search
- **Streamlit** – Interactive web UI
- **LangSmith** – Tracing, observability, and evaluation
- **Python** – Core implementation

---

## 5. Prompt Engineering (PDO Compliance)
The system prompt follows **PDO Prompt Engineering Practices**:

- **P (Prompt rules):**
  - Use only provided context
  - Do not guess or use external knowledge
- **D (Developer constraints):**
  - Hard guard: if no documents are retrieved, return  
    *“Not found in provided documents.”*
- **O (Output control):**
  - Fixed structured output:
    - Answer
    - Sources
    - Confidence
    - Next steps

This ensures **safe, deterministic, and explainable** responses.

---

## 6. Project Structure

``` bash
  genai-cloud-assistant git:(master) tree
.
├── app.py
├── chroma_db
│   ├── 584ac6c5-7d69-4086-ba06-6ab905787bc1
│   │   ├── data_level0.bin
│   │   ├── header.bin
│   │   ├── length.bin
│   │   └── link_lists.bin
│   └── chroma.sqlite3
├── data
│   └── aws_knowledge_base
│       ├── 01_leave_policy.md
│       ├── 02_benefits_guide.md
│       ├── 03_wfh_policy.md
│       ├── 04_code_of_conduct.md
│       ├── 05_performance_mgmt.md
│       ├── 06_expense_reporting.md
│       └── 07_onboarding_offboarding.md
├── demo
│   ├── demo_video.mp4
│   └── evaluation_results.png
├── eval
│   ├── eval_langsmith.py
│   └── eval_questions.jsonl
├── images
│   └── architecute diagram.png
├── ingest.py
├── __pycache__
│   ├── ingest.cpython-310.pyc
│   └── rag.cpython-310.pyc
├── rag.py
├── README.md
├── requirements.txt
└── test_app.py
```

---


## 7. How to Run the Project

### 7.1 Prerequisites
- Python 3.9 or higher
- AWS account with access to **Amazon Bedrock**
- Valid AWS credentials (SSO or temporary session credentials)
- Internet access for Bedrock inference

---

### 7.2 Install Dependencies
From the project root directory:

```bash
pip install -r requirements.txt
```

---

### 7.3 Configure AWS Credentials

The project uses Amazon Bedrock and relies on AWS credentials configured on the local machine.

Verify credentials using:
```bash
aws sts get-caller-identity
```

A valid response confirms that Bedrock can be accessed.


---

### 7.4 Build the Vector Database (Ingestion)

Run the ingestion script to process documents and build the vector store:

``` bash
python ingest.py
```

This step:
- Loads AWS markdown documents
- Splits them into chunks
- Generates embeddings using Amazon Titan
- Stores embeddings in a local Chroma vector database

---

### 7.5 Run the Application

Launch the Streamlit user interface:

``` bash
streamlit run app.py
```

The application will open in a browser and allow users to query the AWS knowledge base.

---

## 8. Evaluation and Observability (LangSmith)
This project integrates LangSmith for tracing and evaluation.

Features:

- Full visibility into:
  - Retrieved documents
  - Prompt sent to the model
  - Model output
- Automated evaluation harness with pass/fail scoring
- Feedback attached directly to model runs

``` bash
python eval/eval_langsmith.py
```

The evaluation validates:
- Correct grounding
- Required keywords
- Expected source citations
- Proper “Not found” behavior

## 9. Example Queries

The assistant can answer questions such as:

- How much PTO do I accrue per year and when is it available?
- What is the company's 401(k) matching structure?
- When does my health insurance coverage begin?
- Who approves the WFH status and is a VPN mandatory?
- When is a doctor's note required for sick leave?

Each response includes citations, confidence level, and next-step guidance.

---

## 10. Safety, Reliability, and Controls

- Answers are generated only from retrieved documents
- If no relevant document is found, the system responds with: “Not found in provided documents.”
- Hallucinations are explicitly prevented through prompt constraints and retrieval guards
- Amazon Bedrock ensures enterprise-grade security
- All credentials and environment variables are excluded using .gitignore

---

## 11. Project Outcomes

This project demonstrates:

- Practical implementation of Retrieval-Augmented Generation (RAG)
- Effective orchestration using LangChain
- Secure and enterprise-grade inference using Amazon Bedrock
- Application of PDO prompt engineering principles
- A usable and explainable GenAI-powered HR policy assistance system

---

## 12. Conclusion

The Enterprise HR Policy Navigator showcases how Generative AI can be safely applied to solving real-world enterprise information retrieval problems. By combining RAG, strong prompt constraints, and Amazon Bedrock, the system delivers accurate, explainable, and production-aligned AI assistance.


---

## 13. Demo and Evidence

The `demo/` folder contains:
- Screen recording of the working application
- Screenshots of the Streamlit UI
- LangSmith traces and evaluation results

These artifacts demonstrate correct functionality, grounding, and observability.