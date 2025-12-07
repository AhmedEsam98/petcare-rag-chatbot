import os

# --- PATH CONFIGURATION ---
# Get the absolute path of the current project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Update the path to look inside the 'docs' folder
PDF_SOURCE_PATH = os.path.join(BASE_DIR, 'docs', 'pet.pdf')

VECTOR_STORE_PATH = 'stores/pet_cosine'

# --- MODEL CONFIGURATION ---
EMBEDDING_MODEL_NAME = 'BAAI/bge-large-en'
LLM_MODEL_FILE = 'TheBloke/zephyr-7B-beta-pl-GGUF'
LLM_MODEL_TYPE = 'mistral'

# --- PARAMETERS ---
LLM_CONFIG = {
    'max_new_tokens': 1024,
    'repetition_penalty': 1.1,
    'temperature': 0.3,
    'top_k': 50,
    'top_p': 0.9,
    'stream': True,
    'gpu_layers': 20
}

DEVICE = 'cuda'
NORMALIZE_EMBEDDINGS = False
RETRIEVER_K = 1

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100