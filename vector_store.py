import config
from langchain_chroma import Chroma

def create_and_save_store(chunks, embedding_model):
    """
    Takes text chunks and an embedding model, creates a Chroma index, 
    and saves it to disk.
    """
    print(f"[Vector Store] Creating store at '{config.VECTOR_STORE_PATH}'...")
    
    # Create and persist the vector store
    vectorstore = Chroma.from_documents(
        documents=chunks, 
        embedding=embedding_model,
        collection_metadata={'hnsw:space': 'cosine'}, 
        persist_directory=config.VECTOR_STORE_PATH
    )
    
    print("[Vector Store] Database created and saved successfully.")
    return vectorstore