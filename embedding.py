import config
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

def get_embedding_model():
    """
    Initializes and returns the Embedding Model based on config.
    """
    print(f"[Embedding] Loading model '{config.EMBEDDING_MODEL_NAME}'")
    
    embeddings = HuggingFaceBgeEmbeddings(
        model_name=config.EMBEDDING_MODEL_NAME,
        model_kwargs={'device': config.DEVICE},
        encode_kwargs={'normalize_embeddings': config.NORMALIZE_EMBEDDINGS}
    )
    return embeddings