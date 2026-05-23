# RAGPRO Project Documentation
This project is a small PDF-based RAG prototype built with LangChain, Ollama, FAISS,
Hugging Face embeddings, and LangGraph. The main workflow loads `resper.pdf`, splits it
into chunks, embeds those chunks, stores them in a FAISS vector index, and exposes
retrieval through a LangGraph tool-calling chatbot.
## File Inventory
| Path | Type | Purpose |
| --- | --- | --- |
| `rag1.ipynb` | Jupyter notebook | Minimal environment and Ollama smoke test. It verifies
imports and checks whether a local Ollama model can answer a simple prompt. |
| `rag2.ipynb` | Jupyter notebook | Main RAG notebook. It loads the PDF, creates chunks,
builds embeddings and a FAISS vector store, defines a retrieval tool, and wires that tool into
a LangGraph chatbot. |
| `requirements.txt` | Dependency list | Lists the Python packages needed to run the
notebooks. |
| `resper.pdf` | Source document | PDF used as the knowledge base for the RAG workflow. |
| `~$resper.pdf` | Temporary lock file | Likely created by a PDF/editor application while
`resper.pdf` was opened. It is not part of the project logic. |
| `venv/` | Virtual environment | Local Python environment containing installed packages and
generated dependency files. This should normally be excluded from source control and not
manually edited. |
## `rag1.ipynb`
`rag1.ipynb` is a quick setup notebook. It contains four code cells.
### Cell 1: Import Check
Imports the core libraries used later in the project:
- `HuggingFaceEmbeddings` for sentence-transformer embeddings.
- `ChatOllama` for calling local Ollama chat models.
- `PyPDFLoader` for loading PDF content.
- `RecursiveCharacterTextSplitter` for splitting long documents into retrievable chunks.
- `FAISS` for vector search.
It prints `All imports successful` when these imports work.
### Cell 2: Basic Python Test
Prints `hello`. This is only a notebook/kernel sanity check.

### Cell 3: Ollama Model Test
Creates an Ollama chat model:
```python
llm = ChatOllama(model="llama3")
```
Then asks:
```text
who is the prime minister of india?
```
This verifies that Ollama is installed, running, and has the `llama3` model available locally.
### Cell 4: Empty Cell
No code.
## `rag2.ipynb`
`rag2.ipynb` is the main notebook. It contains the complete PDF RAG pipeline.
### Cell 1: Imports
Imports all dependencies for document loading, chunking, vector search, tool creation,
message handling, and graph execution.
Main imported components:
- `HuggingFaceEmbeddings`
- `ChatOllama`
- `PyPDFLoader`
- `RecursiveCharacterTextSplitter`
- `FAISS`
- `tool`
- LangChain message classes: `BaseMessage`, `HumanMessage`, `AIMessage`,
`ToolMessage`, `SystemMessage`
- LangGraph helpers: `StateGraph`, `START`, `END`, `ToolNode`, `tools_condition`,
`add_messages`
- Python typing helpers: `TypedDict`, `Annotated`

### Cell 2: LLM Setup
Creates a local Ollama chat model:
```python
llm = ChatOllama(model="qwen2.5:3b")
```
The notebook expects Ollama to be running and the `qwen2.5:3b` model to be installed
locally.
### Cell 3: PDF Loading
Loads the source PDF:
```python
loader = PyPDFLoader("resper.pdf")
docs = loader.load()
```

`docs` becomes a list of LangChain `Document` objects, usually one per page.
### Cells 4-7: PDF Inspection
These cells inspect the loaded document:
- `len(docs)` checks the number of loaded pages/documents.
- `docs[0]` displays the first document object.
- `docs[0].metadata` displays metadata for the first page.
- `docs[0].page_content` displays extracted text from the first page.
### Cell 8: Text Splitter Setup
Creates a recursive text splitter:
```python
splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=300)
```
This means each chunk targets about 1200 characters, with 300 characters repeated
between neighboring chunks to preserve context across chunk boundaries.

### Cell 9: Chunk Creation
Splits the PDF documents:
```python
chunks = splitter.split_documents(docs)
```
`chunks` is the list of smaller `Document` objects that will be embedded and searched.
### Cells 10-12: Chunk Inspection
These cells inspect chunk metadata, chunk text, and the total number of chunks:
- `chunks[0].metadata`
- `chunks[0].page_content`
- `len(chunks)`
### Cell 13: Embedding Model Setup
Loads the sentence-transformer embedding model:
```python
embeddings = HuggingFaceEmbeddings(
model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```
This model converts text chunks and user queries into vectors so similar text can be
retrieved.
### Cell 14: FAISS Vector Store
Builds an in-memory FAISS index from the PDF chunks:
```python
vector_store = FAISS.from_documents(
documents=chunks,
embedding=embeddings
)
```

This enables similarity search over the PDF content.
### Cell 15: Vector Store Inspection
Prints the `vector_store` object so you can confirm it was created.

### Cell 16: Retriever Setup
Creates a retriever from the FAISS vector store:
```python
retriever = vector_store.as_retriever(
search_type="similarity",
search_kwargs={"k": 5}
)
```

For each query, the retriever returns the 5 most similar chunks.
### Cell 17: RAG Tool
Defines `rag_tool(query: str)` using LangChain's `@tool` decorator.
The tool:
1. Receives a user query.
2. Runs similarity search through the retriever.
3. Extracts retrieved chunk text into `context`.
4. Extracts page/source metadata into `metadata`.
5. Returns a dictionary containing the query, context, and metadata.
This tool is designed to be called whenever the user asks about the PDF.
### Cell 18: Tool Binding
Registers the RAG tool and binds it to the LLM:
```python
tools = [rag_tool]
llm_with_tools = llm.bind_tools(tools)
```
This allows the model to request `rag_tool` during conversation.

### Cell 19: Chat State Definition
Defines the graph state:
```python
class ChatState(TypedDict):
messages: Annotated[list[BaseMessage], add_messages]
```

The state contains the conversation messages. `add_messages` tells LangGraph how to
append new messages as the graph runs.
### Cell 20: Chat Node
Defines the main LLM node:
```python
def chat_node(state: ChatState):
messages = state["messages"]
response = llm_with_tools.invoke(messages)
return {"messages": [response]}
```
This node sends the conversation to the tool-enabled LLM and returns the model response.
### Cell 21: Tool Node
Creates a LangGraph node that can execute registered tools:
```python
tool_node = ToolNode(tools)
```

### Cell 22: Graph Construction
Builds the chatbot graph:
1. Adds `chat_node`.
2. Adds `tools`.
3. Starts at `chat_node`.
4. Uses `tools_condition` to decide whether a tool call is needed.
5. Routes tool results back to `chat_node`.
6. Compiles the graph into `chatbot`.
This creates a loop where the LLM can call the retriever, receive PDF context, and then
answer.

### Cell 23: Graph Display
Displays the compiled `chatbot` object.
### Cell 24: Example Query
Runs the chatbot with:
```text
according to the pdf provided define simlaity metrics
```
The system message instructs the assistant to use `rag_tool` for PDF-related questions and
answer general questions from its own knowledge.
### Cells 25-26: Empty Cells
No code.
## `requirements.txt`
The project dependencies are:
```text
torch
torchvision
torchaudio
sentence-transformers
langchain
langchain-community
langchain-core
langchain-text-splitters
langchain-huggingface
langchain-ollama
langgraph
faiss-cpu
pypdf
jupyter
ipykernel
ipywidgets
```

### Dependency Roles
| Package | Role |
| --- | --- |
| `torch`, `torchvision`, `torchaudio` | PyTorch stack required by transformer/embedding
libraries. |
| `sentence-transformers` | Provides the embedding model used for PDF chunks and
queries. |
| `langchain`, `langchain-community`, `langchain-core` | Core LangChain abstractions and
integrations. |
| `langchain-text-splitters` | Provides `RecursiveCharacterTextSplitter`. |
| `langchain-huggingface` | Provides `HuggingFaceEmbeddings`. |
| `langchain-ollama` | Provides `ChatOllama` for local Ollama models. |
| `langgraph` | Provides graph-based orchestration for the chatbot. |
| `faiss-cpu` | Vector similarity search backend. |
| `pypdf` | PDF parsing dependency used by `PyPDFLoader`. |
| `jupyter`, `ipykernel`, `ipywidgets` | Notebook runtime and interactive display support. |
## `resper.pdf`
This is the document used as the RAG knowledge source.
Detected metadata:
- Title: `A SURVEY ON SIMILARITY MEASURES AND MACHINE LEARNING
ALGORITHMS FOR CLASSIFICATION AND PREDICTION`
- Page count: 8
- Producer: `iText 4.2.0 by 1T3XT`
- Created/modified: `2026-03-26`
The first page identifies the paper as an ACM research article by Sravan Kiran Vangipuram
and Rajesh Appusamy, published in DATA'21.
## `~$resper.pdf`
This is a small temporary file. Files beginning with `~$` are commonly created by office/PDF
tools to track an open document session. It is not used by the notebooks and can usually be
ignored.
## `venv/`
`venv/` is the project's local Python virtual environment. It contains installed third-party
packages, scripts, Jupyter assets, compiled Python files, and dependency metadata.
Important notes:
- Do not edit files inside `venv/` directly.
- Recreate it from `requirements.txt` when needed.
- If this project is moved into Git, `venv/` should normally be listed in `.gitignore`.

## End-to-End Workflow
The intended workflow is:
1. Install dependencies from `requirements.txt`.
2. Start Ollama locally.
3. Pull the required Ollama model, such as `qwen2.5:3b`.
4. Open `rag2.ipynb`.
5. Run cells in order.
6. Ask questions about `resper.pdf` through the compiled LangGraph chatbot.
## External Runtime Requirements
The notebooks require more than Python packages:
- Ollama must be installed.
- The Ollama server must be running.
- The model named in the notebook must exist locally:
- `rag1.ipynb` uses `llama3`.
- `rag2.ipynb` uses `qwen2.5:3b`.
Example Ollama setup commands:
```bash
ollama pull llama3
ollama pull qwen2.5:3b
```
## Current Limitations
- The FAISS index is created in memory only. It is not saved to disk.
- The PDF path is hard-coded as `resper.pdf`.
- The model names are hard-coded.
- The notebooks do not define reusable Python modules or tests.
- The example question has a typo: `simlaity metrics` should likely be `similarity metrics`.
- `END`, `AIMessage`, and `ToolMessage` are imported in `rag2.ipynb` but are not currently
used.
## Suggested Improvements
- Save and load the FAISS index to avoid rebuilding it every run.
- Move the RAG pipeline into a `.py` module for easier reuse.
- Add a `.gitignore` that excludes `venv/`, notebook checkpoints, and temporary files such as
`~$resper.pdf`.
- Add a small configuration section for the PDF path, embedding model, Ollama model,
chunk size, and retrieval `k`.
- Add basic error handling for missing PDFs, missing Ollama models, and empty PDF
extraction.