# Resume RAG Assistant

A local, end-to-end Retrieval-Augmented Generation (RAG) project: upload a resume PDF, ask natural-language questions about it, and get grounded answers with the source chunks shown alongside.

Built as a portfolio project. Every stage of a real RAG pipeline is implemented explicitly, rather than being hidden behind a single library call, so the system is easy to understand and explain in an interview.

## Architecture

```text
Resume PDF
    │
    │ pypdf
    ▼
Raw text
    │
    │ split_into_sections()
    ▼
Sections
    │
    │ chunk_text()
    │ 500 chars, 100 overlap
    ▼
Text chunks
    │
    │ sentence-transformers
    │ all-MiniLM-L6-v2
    ▼
Embeddings
    │
    ├──────────────────────────► ChromaDB
    │                              │
    │                              │ chunks + embeddings
    │                              │ + section metadata
    │                              │
    │                              ▼
    │                       Similarity Search
    │                              ▲
    │                              │
User Question ──► Query Embedding -┘
                       │
                       ▼
                 Top-k chunks
                       │
                       │ question + retrieved context
                       ▼
                 Groq LLM
              openai/gpt-oss-20b
                       │
                       ▼
                 Grounded Answer
```

## RAG Pipeline

The core RAG logic is implemented in `rag_pipeline.py`.

The pipeline consists of six major stages:

### 1. Ingest

The uploaded resume PDF is read using `pypdf` and converted into raw text.

Line breaks are preserved where possible because the structure of a resume is useful for identifying sections and maintaining readable chunks.

```text
Resume PDF
    ↓
pypdf
    ↓
Raw resume text
```

### 2. Section Splitting

The raw text is divided into logical resume sections such as:

* Experience
* Education
* Skills
* Projects
* Certifications

The project detects common resume headings before performing normal chunking.

This is important because a resume has meaningful structure. For example, an Education section should not randomly get mixed with an unrelated Skills section.

```text
Raw text
    ↓
Section detection
    ↓
┌─────────────┐
│ Experience  │
├─────────────┤
│ Education   │
├─────────────┤
│ Skills      │
├─────────────┤
│ Projects    │
└─────────────┘
```

Text appearing before the first recognized heading, or text inside unusually long sections, can still be handled by the fallback chunking logic.

### 3. Chunking

Each section is divided into smaller overlapping pieces.

The current configuration uses:

* **Chunk size:** 500 characters
* **Overlap:** 100 characters

The overlap prevents important information from being lost when a sentence or piece of context falls near a chunk boundary.

For example:

```text
Chunk 1
[.........................500 chars.........................]
                              ↓
                        100 char overlap
                              ↓
                    Chunk 2
                    [.........................500 chars.........................]
```

Every chunk also keeps track of its original section.

So instead of storing only:

```text
"Built a real-time sales pipeline using Kafka and Spark..."
```

the system can associate it with metadata such as:

```text
section = "Projects"
```

This allows the application to show the user where retrieved information came from.

### 4. Embedding

The text chunks are converted into numerical vectors using:

**`all-MiniLM-L6-v2`**

through the `sentence-transformers` library.

An embedding represents the semantic meaning of a piece of text as a vector.

For example:

```text
"What programming languages does the candidate know?"
                         ↓
                  Query embedding
                         ↓
              [0.12, -0.43, 0.81, ...]
```

The resume chunks are embedded using the **same model**.

This allows the system to compare the meaning of the user's question with the meaning of the resume chunks rather than relying only on exact keyword matches.

`all-MiniLM-L6-v2` was chosen because it is relatively small, fast, and can run locally on CPU without an embedding API.

### 5. Vector Storage and Retrieval

The embeddings and their associated metadata are stored in **ChromaDB**, a local vector database.

For every user question:

```text
User question
     ↓
Query embedding
     ↓
ChromaDB similarity search
     ↓
Top-k most relevant chunks
```

The retrieved results contain:

* Chunk text
* Section name
* Similarity/distance information
* Other stored metadata

The most relevant chunks are then passed to the generation stage.

### 6. Generation

The retrieved chunks are combined with the user's question and sent to the LLM.

The current implementation uses:

**Groq → `openai/gpt-oss-20b`**

The LLM is instructed to answer using the retrieved resume context.

```text
User Question
      +
Retrieved Resume Chunks
      ↓
     LLM
      ↓
Grounded Answer
```

This is the **Generation** part of RAG.

The LLM itself does not need to know the contents of the user's resume beforehand. Instead, the relevant information is retrieved at query time and supplied as context.

### Retrieval-Only Fallback

The project can also operate without a Groq API key.

In that case, the retrieval portion still works and the application can display the retrieved chunks directly.

This means the project can demonstrate the core retrieval pipeline without requiring an LLM API.

## Why This Stack?

### `pypdf`

Lightweight PDF text extraction library.

It is sufficient for normal text-based resume PDFs without requiring an external PDF processing service.

### Section-Aware Chunking

Resumes naturally have semantic sections.

Splitting on headings before creating chunks helps preserve that structure and prevents unrelated sections from being unnecessarily mixed together.

### `sentence-transformers`

Provides the local embedding model used to convert both resume chunks and user questions into vectors.

`all-MiniLM-L6-v2` is small enough to run locally while providing useful semantic embeddings.

### ChromaDB

A local vector database used to store:

* Embeddings
* Text chunks
* Section metadata

It also performs the similarity search required during retrieval.

No separate vector database server is required.

### Groq

Used only for the final generation step.

The retrieved resume context is supplied to the LLM, which generates a natural-language answer from that context.

The exact model IDs available through Groq can vary. If `openai/gpt-oss-20b` is unavailable, available models can be checked with:

```python
client.models.list()
```

and the `LLM_MODEL_NAME` value in `rag_pipeline.py` can be updated.

---

## Evaluation

The project also includes a lightweight evaluation harness in `eval.py`.

This is useful because a RAG system has **two separate things that can go wrong**:

1. Retrieval can fail to find the correct information.
2. Retrieval can succeed, but the LLM can fail to use that information correctly.

The evaluation harness measures these separately.

### Why Keyword-Based Evaluation?

There is no public ground-truth dataset for a personal resume.

Instead, `eval_questions.json` contains test questions along with keywords that should appear in a correct result.

For example:

```json
{
  "question": "What programming languages does the candidate know?",
  "keywords": ["Python", "Java"]
}
```

The evaluation script then checks whether those expected keywords appear in:

1. The **retrieved chunks**
2. The **generated answer**

### 1. Retrieval Hit Rate

The first measurement evaluates the retrieval system independently from the LLM.

The script checks whether the expected keywords appear anywhere in the retrieved chunks.

```text
Question
   ↓
Embedding
   ↓
Vector Search
   ↓
Retrieved Chunks
   ↓
Expected keywords present?
```

If the answer is **yes**, retrieval successfully found relevant information.

This helps identify problems with:

* Chunking
* Section detection
* Embeddings
* Similarity search
* Top-k selection

### 2. Answer Hit Rate

The second measurement evaluates the complete RAG pipeline.

The generated answer is checked for the expected keywords.

```text
Question
   ↓
Retrieval
   ↓
Relevant Chunks
   ↓
LLM
   ↓
Generated Answer
   ↓
Expected keywords present?
```

This measures whether the final answer actually contains the information expected from the retrieved context.

### Why Separate the Two?

This separation makes debugging much easier.

Suppose we get:

```text
Retrieval hit rate: 90%
Answer hit rate:    60%
```

Retrieval is finding the relevant information, but the generated answers are frequently missing it.

That points toward the **generation/prompting stage**.

On the other hand:

```text
Retrieval hit rate: 50%
Answer hit rate:    40%
```

Now the retrieval system itself is struggling to find the necessary information.

The problem is more likely related to:

```text
PDF extraction
      ↓
Section splitting
      ↓
Chunking
      ↓
Embeddings
      ↓
Similarity search
```

This distinction is one of the most useful parts of the evaluation setup because it lets us determine **which part of the RAG pipeline is failing instead of treating the entire system as one black box.**

### Running the Evaluation

1. Place your resume at:

```text
data/resume.pdf
```

or update `RESUME_PATH` in `eval.py`.

2. Edit:

```text
eval_questions.json
```

and replace the example questions and keywords with information that actually exists in your resume.

3. Run:

```bash
python eval.py
```

4. The evaluation results are saved to:

```text
eval_results.json
```

The output reports:

* Retrieval hit rate
* Answer hit rate
* Per-question evaluation results

One test question is intentionally something the resume cannot answer, such as:

```text
"What is the candidate's favorite color?"
```

This tests another important RAG behavior: the system should recognize when the retrieved context does not contain an answer rather than confidently inventing one.

---

## Setup

### 1. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Groq

Groq is optional, but recommended for the full RAG experience.

Create a Groq API key from the Groq console.

Copy the environment template:

```bash
cp .env.example .env
```

Then add your API key to `.env`.

Without a Groq key, the application can still perform retrieval and display the relevant chunks.

### 4. Run the application

```bash
streamlit run app.py
```

Open the local URL Streamlit provides, usually:

```text
http://localhost:8501
```

Upload your resume, click **Build / Rebuild Index**, and start asking questions.

---

## Example Questions

Try questions such as:

* "What programming languages does this candidate know?"
* "Summarize this candidate's most recent project."
* "Does this person have any leadership experience?"
* "What is their educational background?"
* "What technologies were used in the candidate's projects?"

---

## Project Structure

```text
resume_rag/
│
├── app.py                 # Streamlit UI
├── rag_pipeline.py       # Core RAG pipeline
│                          # ingest → section split → chunk → embed
│                          # → store → retrieve → generate
│
├── eval.py                # Retrieval + answer evaluation
├── eval_questions.json    # Evaluation questions + expected keywords
├── eval_results.json      # Generated evaluation results
│
├── requirements.txt
├── .env.example
└── README.md
```

## End-to-End Flow

Putting everything together:

```text
                    OFFLINE / INDEXING
                    ==================

Resume PDF
    │
    ▼
PDF Text Extraction
    │
    ▼
Section Detection
    │
    ▼
Section-Aware Chunking
    │
    ▼
Embedding Model
(all-MiniLM-L6-v2)
    │
    ▼
ChromaDB
    │
    │
    │
    │              ONLINE / QUERY TIME
    │              ====================
    │
    │          User Question
    │               │
    │               ▼
    │        Query Embedding
    │               │
    │               ▼
    └──────► ChromaDB Similarity Search
                        │
                        ▼
                 Top-k Chunks
                        │
                        ▼
                 Groq LLM
                        │
                        ▼
                 Grounded Answer
```

The evaluation layer can then test both halves independently:

```text
                  Evaluation
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
   Retrieved Chunks         Generated Answer
          │                       │
          ▼                       ▼
 Retrieval Hit Rate         Answer Hit Rate
```

This makes the project more than just a chatbot over a PDF. It demonstrates the actual mechanics of a RAG system, including document ingestion, semantic chunking, embeddings, vector retrieval, grounded generation, metadata tracking, and retrieval/generation evaluation.
