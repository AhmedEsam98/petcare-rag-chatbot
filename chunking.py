import config
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def load_and_chunk_pdf():
    """
    1. Loads the PDF from the path in config.
    2. Splits it into chunks based on config settings.
    Returns: A list of document chunks.
    """
    print(f"[Chunking] Loading PDF from {config.PDF_SOURCE_PATH}...")
    loader = PyPDFLoader(config.PDF_SOURCE_PATH)
    documents = loader.load()

    print(f"[Chunking] Splitting text (Size: {config.CHUNK_SIZE}, Overlap: {config.CHUNK_OVERLAP})...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, 
        chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = text_splitter.split_documents(documents)
    
    print(f"[Chunking] Generated {len(chunks)} text chunks.")
    return chunks

if __name__ == "__main__":
    # Test this module independently
    chunks = load_and_chunk_pdf()
    print(f"Test Sample: {chunks[0].page_content[:100]}...")