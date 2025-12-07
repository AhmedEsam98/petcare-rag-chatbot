import gradio as gr
from rag_engine import get_qa_chain

# Initialize the chain once when the app starts
print("Initializing RAG Chain...")
qa_chain = get_qa_chain()

def get_response(query):    
    response = qa_chain.invoke({"query": query})
    return response['result']

sample_prompts = [
    "what is the fastest speed for a greyhound dog?", 
    "Why should we not feed chocolates to the dogs?",
    "Name two factors which might contribute to why some dogs might get scared?"
]

input_box = gr.Textbox(
    label="Prompt",
    show_label=False,
    max_lines=1,
    placeholder="Enter your query",
    container=False
)

iface = gr.Interface(
    fn=get_response,
    inputs=input_box,
    outputs="text",
    title="My Dog PetCare Bot",
    description="Ask questions about dogs, using context from a PDF document.",
    examples=sample_prompts
)

if __name__ == "__main__":
    iface.launch()