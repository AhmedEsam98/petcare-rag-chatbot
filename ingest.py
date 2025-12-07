from chunking import load_and_chunk_pdf
from embedding import get_embedding_model
from vector_store import create_and_save_store

def run_ingestion_pipeline():
    # Step 1: Chunking
    chunks = load_and_chunk_pdf()
    
    # Step 2: Load Embedding Model
    embeddings = get_embedding_model()
    
    # Step 3: Create Vector Store
    create_and_save_store(chunks, embeddings)

if __name__ == "__main__":
    run_ingestion_pipeline()