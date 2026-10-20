# 🐥 DocChat: Agentic RAG over Your Documents

A document Q&A app built with a **multi-agent LangGraph workflow**. Upload PDFs, Word files, or text/markdown files, ask a question, and get an answer that has been **checked against the source material** before it reaches you.

> Built as a hands-on lab for the **Agentic AI and RAG Specialization** on Coursera. The README and structure here are my own write-up; the lab is course-provided work I completed and organized.

## How it works

1. **Parse**: [Docling](https://github.com/docling-project/docling) converts uploaded files to markdown (including OCR for scanned pages), which is split into chunks by heading.
2. **Index**: Chunks go into a **hybrid retriever** combining BM25 keyword search with vector search (Chroma + IBM watsonx embeddings).
3. **Agent workflow (LangGraph)**:
   - **Relevance checker** decides whether the documents can answer the question (`CAN_ANSWER` / `PARTIAL` / `NO_MATCH`).
   - **Research agent** drafts an answer from the retrieved chunks.
   - **Verification agent** checks the draft for unsupported claims and contradictions. If it fails, the workflow loops back to research.
4. **UI**: A Gradio app shows the answer and the verification report side by side.

```
Question → Relevance Check ──NO_MATCH──▶ End
                │
             relevant
                ▼
            Research ◀──── re-research ────┐
                │                          │
                ▼                          │
             Verify ───────────────────────┘
                │ passes
                ▼
               End
```

## Project structure

```
├── app.py                         # Gradio UI entry point
├── agents/
│   ├── workflow.py                # LangGraph state machine
│   ├── relevance_checker.py       # Relevance classification
│   ├── research_agent.py          # Draft answer generation
│   └── verification_agent.py      # Answer verification
├── document_processor/file_handler.py   # Docling parsing, chunking, caching
├── retriever/builder.py           # Hybrid BM25 + vector retriever
├── config/                        # Settings and constants
├── utils/logging.py
└── scripts/compare_parsers.py     # Docling vs PyPDFLoader comparison
```

## Setup

```bash
git clone https://github.com/<your-username>/docchat-agentic-rag.git
cd docchat-agentic-rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # add your credentials
python app.py
```

Then open http://127.0.0.1:5000.

**Note on credentials:** The lab runs on the Skills Network environment, which provides IBM watsonx access automatically. To run it elsewhere you'll need your own IBM watsonx API key and project ID.

## Example documents

Place sample PDFs in `examples/` (they aren't included in this repo) to use the built-in example loader.

## Tech stack

Python · LangGraph · LangChain · Docling · IBM watsonx.ai (Granite + Slate embeddings) · ChromaDB · BM25 · Gradio

## Possible improvements

- Add a retry counter to the research → verify loop so it stops after a few attempts instead of looping until LangGraph's recursion limit.
- Replace the `print` debugging with structured logging.
- Add tests for the verification-report parser.
- Make the model and credentials configurable through environment variables.

## Acknowledgements

Created as part of the Agentic AI and RAG Specialization on Coursera. Thanks to the course instructors and IBM Skills Network for the lab material.
