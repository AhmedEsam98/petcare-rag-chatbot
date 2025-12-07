import config
from langchain_chroma import Chroma
from embedding import get_embedding_model

def get_retriever():
    """
    Loads the persistent vector store and returns a retriever object.
    """
    # We need the embedding function to "read" the vector store
    embeddings = get_embedding_model()
    
    print(f"[Retriever] Loading vector store from '{config.VECTOR_STORE_PATH}'...")
    vector_store = Chroma(
        persist_directory=config.VECTOR_STORE_PATH, 
        embedding_function=embeddings
    )
    
    # Configure the retriever (e.g., k=1 means return top 1 result)
    retriever = vector_store.as_retriever(
        search_kwargs={'k': config.RETRIEVER_K}
    )
    
    return retriever