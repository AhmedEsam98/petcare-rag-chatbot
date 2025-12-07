import config
from langchain.prompts import PromptTemplate
from langchain_community.llms import CTransformers
from langchain.chains import RetrievalQA
from retriever import get_retriever

def load_llm():
    print(f"Loading LLM with {config.LLM_CONFIG['gpu_layers']} GPU layers...")
    return CTransformers(
        model=config.LLM_MODEL_FILE,
        model_type=config.LLM_MODEL_TYPE,
        **config.LLM_CONFIG
    )

def get_qa_chain():
    # 1. Get Components
    llm = load_llm()
    retriever = get_retriever()

    # 2. Define Prompt
    prompt_template = """Use the following pieces of information to answer the user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}
Question: {question}

Only return the helpful answer below and nothing else.
Helpful answer:
"""
    prompt = PromptTemplate(template=prompt_template, input_variables=['context', 'question'])
    chain_type_kwargs = {'prompt': prompt}

    # 3. Create Chain
    print("Building RetrievalQA Chain...")
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type='stuff',
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs=chain_type_kwargs,
        verbose=True
    )
    
    return qa_chain