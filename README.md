# PetCare RAG Chatbot

A local Retrieval-Augmented Generation (RAG) chatbot that answers questions about pet care using a custom PDF knowledge base. It runs completely offline using the **Zephyr-7B** LLM and **ChromaDB**, with a **Gradio** user interface.

This project is optimized for NVIDIA GPUs (specifically tested on GTX 1650 Ti 4GB) using CUDA acceleration.

## 🚀 Features

* **RAG Pipeline**: Retrieves accurate answers from `pet.pdf` rather than relying solely on the model's training data.
* **Modular Design**: Clean separation of configuration, ingestion, and application logic.
* **GPU Accelerated**: Optimized to run on consumer hardware (4GB VRAM) by offloading specific layers to the GPU.
* **Interactive UI**: Simple web interface built with Gradio.
* **Local & Private**: No data is sent to the cloud; everything runs on your machine.

## 📂 Project Structure

```text
├── docs/
│   └── pet.pdf              # Your source PDF file
├── stores/
│   └── pet_cosine/          # The generated Vector Database (created by ingest.py)
├── app.py                   # Main application script (Run this to start the bot)
├── ingest.py                # Data ingestion script (Run this once to create the DB)
├── config.py                # Central configuration (paths, model settings, GPU layers)
├── rag_engine.py            # Connects the LLM and the Retriever
├── retriever.py             # Handles database loading and search logic
├── embedding_engine.py      # Handles the Embedding model loading
├── vector_store.py          # Handles database creation logic
├── text_processing.py       # Handles PDF loading and text chunking
└── requirements.txt         # Python dependencies