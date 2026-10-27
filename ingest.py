import os
import re
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core. documents import Document
from langchain_core.runnables import RunnableLambda
import config
# config path
# for loading pdf
PDF_PATHS=config.PDF_PATHS
# for storing vector embeddings in chroma db
PERSIST_DIR=config.PERSIST_DIR
# vector db name
COLLECTION_NAME=config.COLLECTION_NAME

# chunk 
chunk_size = config.CHUNK_SIZE
chunk_overlap = config.CHUNK_OVERLAP

# embedding model name
EMBEDDING_MODEL_NAME=config.EMBEDDING_MODEL_NAME

# load the pdf file
def load_pdfs(pdf_paths):
    if not pdf_paths:
        raise ValueError(f"No PDF files found in {config.DATA_DIR}")

    docs = []
    for pdf_path in pdf_paths:
        if not os.path.exists(pdf_path):
            raise ValueError(f"PDF file not found at {pdf_path}")
        docs.extend(PyPDFLoader(pdf_path).load())
    return docs

def clean_text(text):
    # individual line and strip whitespace
    lines = text.strip().split("\n")
    cleaned_lines = [line.strip() for line in lines]
    return "\n".join(cleaned_lines)

def clean_documents(docs):
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)
    return docs

# chunking
def chunk_documents(docs):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", " ", ""])
    chunks = text_splitter.split_documents(docs)
    return chunks

# embeddings (created once and used for all retrievers)
_embeddings = None
def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return _embeddings

# vector store
def build_vector_store(chunks, persist_directory=PERSIST_DIR, collection_name=COLLECTION_NAME):
    embeddings = get_embeddings()
    vector_store = Chroma(collection_name=collection_name, embedding_function=embeddings, persist_directory=persist_directory)
    if vector_store._collection.count() == 0:
        vector_store.add_documents(chunks)
    return vector_store

def select_top_k_from_multiple_sources(documents, top_k):
    results = []
    sources = set()
    for doc in documents:
        source = doc.metadata.get("source")
        if source not in sources:
            results.append(doc)
            sources.add(source)
        if len(sources) == 3 or len(results) == top_k:
            break
    results.extend(doc for doc in documents if doc not in results)
    return results[:top_k]

# retrievers
def build_hybrid_retriever(vector_store, chunks, top_k=config.RETRIEVAL_K, dense_weight=0.5, bm25_weight=0.5):
    # bm25 retriever
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = top_k * 3
    # semantic retriever
    dense_retriever = vector_store.as_retriever(search_kwargs={"k": top_k * 3})
    # hybrid them with 50% bm25 and 50% semantic retrieval
    hybrid_retriever = EnsembleRetriever(retrievers=[bm25_retriever, dense_retriever], weights=[bm25_weight, dense_weight])
    return RunnableLambda(
        lambda query: select_top_k_from_multiple_sources(hybrid_retriever.invoke(query), top_k)
    )

# test function to test hybrid retriever
def test_hybrid_retriever( retriever, query):
    
    result= retriever.invoke(query)
    for i , doc in enumerate(result, start=1):
        print(f"Document {i}:")
        print(doc.page_content)
        print("\n")


# preprocess function for bm25 retriever
def bm25_preprocess_text(text):
    text = text.lower()
    text= re.sub(r'[^\w\s]', '', text) #remove special characters
    return text

def rebuild_bm25_retriever(vector_store, top_k=config.RETRIEVAL_K):
    stored=vector_store.get(include=["documents","metadatas"])
    docs=[Document(page_content=text, metadata= meta or {}) for text, meta in zip(stored["documents"], stored["metadatas"])
    ]
    bm25_retriever = BM25Retriever.from_documents(docs, preprocess_func=bm25_preprocess_text)
    bm25_retriever.k = top_k
    return bm25_retriever

# build hybrid retriever
def build_hybrid_retriever_from_store(vector_store, top_k=config.RETRIEVAL_K ,dense_weight=config.DENSE_WEIGHT, bm25_weight=config.BM25_WEIGHT):
    # bm25 retriever
    bm25_retriever = rebuild_bm25_retriever(vector_store, top_k=top_k * 3)
    # semantic retriever
    dense_retriever = vector_store.as_retriever(search_kwargs={"k": top_k * 3})
    # hybrid them with 50% bm25 and 50% semantic retrieval
    hybrid_retriever = EnsembleRetriever(retrievers=[bm25_retriever, dense_retriever], weights=[bm25_weight, dense_weight])
    return RunnableLambda(
        lambda query: select_top_k_from_multiple_sources(hybrid_retriever.invoke(query), top_k)
    )

# run ingest pipeline
def run_ingest_pipeline(pdf_paths=PDF_PATHS, persist_dir=PERSIST_DIR):
    raw_docs = load_pdfs(pdf_paths)
    cleaned_docs = clean_documents(raw_docs)
    chunks = chunk_documents(cleaned_docs)
    vector_store = build_vector_store(chunks, persist_directory=persist_dir)
    hybrid_retriever = build_hybrid_retriever_from_store(vector_store)
    return vector_store, hybrid_retriever

if __name__ == "__main__":
    store, _ = run_ingest_pipeline()
    print(f"Indexed {store._collection.count()} chunks into {PERSIST_DIR}")