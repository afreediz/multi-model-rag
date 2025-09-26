from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.vector_stores import VectorStoreQuery
from llama_index.llms.ollama import Ollama
from llama_index.core.schema import ImageDocument
from pathlib import Path
from llama_index.core import Settings
from PIL import Image
import torch
import chromadb
import os
import clip
import numpy as np

Settings.llm = Ollama(model="llama3", request_timeout=120.0, temperature=0.1)
Settings.embed_model = "local:BAAI/bge-base-en-v1.5"

class Multimodel_RAG:
    def __init__(self):
        # Initialize ChromaDB client with persistent storage
        chroma_client = chromadb.PersistentClient(path="./chroma_db")
        
        # Create separate collections for text and images
        chroma_collection_text = chroma_client.get_or_create_collection("pdf_text")
        chroma_collection_image = chroma_client.get_or_create_collection("pdf_images")  # Fixed: different collection name
        
        # Create ChromaVectorStore
        self.text_vector_store = ChromaVectorStore(chroma_collection=chroma_collection_text)
        self.image_vector_store = ChromaVectorStore(chroma_collection=chroma_collection_image)

        self.storage_context_text = StorageContext.from_defaults(vector_store=self.text_vector_store)
        self.storage_context_image = StorageContext.from_defaults(vector_store=self.image_vector_store)

        # Load CLIP model
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        model, preprocess = clip.load("ViT-B/32", device=device)
        self.image_model = model
        self.image_preprocess = preprocess

    def load_data(self, data_dir):
        """Loads all data"""
        #---- TEXT LOADING -----#
        text_dir = f"{data_dir}/text"
        documents = SimpleDirectoryReader(text_dir).load_data()
        splitter = SentenceSplitter(
            chunk_size=512,   # max tokens per chunk
            chunk_overlap=50  # overlap to preserve context
        )
        texts = splitter.get_nodes_from_documents(documents)

        #---- IMAGE LOADING ----#
        image_dir = f"{data_dir}/images"
        dir_path = Path(image_dir).expanduser().resolve()
        images = [str(file) for file in dir_path.rglob("*") if file.is_file()]

        #---- VECTOR LOADING ----#
        vector_dir = f"{data_dir}/vectors"
        dir_path = Path(vector_dir).expanduser().resolve()
        images.extend([str(file) for file in dir_path.rglob("*") if file.is_file()]) # treating vectors as images

        return texts, images

    def vectorize_data(self, texts, images):
        """vectorizes data"""
        # Fixed: Use correct storage context for text
        text_index = VectorStoreIndex.from_documents(
            texts, storage_context=self.storage_context_text
        )
        text_query_engine = text_index.as_query_engine()

        # Process images and create embeddings
        image_emb_dict = {}
        with torch.no_grad():
            for img_file_path in images:
                if os.path.isfile(img_file_path):
                    try:
                        image = (
                            self.image_preprocess(Image.open(img_file_path))
                            .unsqueeze(0).to(self.device)
                        )
                        image_features = self.image_model.encode_image(image)
                        image_emb_dict[img_file_path] = image_features
                    except Exception as e:
                        print(f"Error processing image {img_file_path}: {e}")
                        continue

        # Create ImageDocument objects with proper embeddings
        img_documents = []
        for filepath, embedding in image_emb_dict.items():  # Fixed: use correct variable
            filename = os.path.basename(filepath)  # Fixed: use correct variable
            newImgDoc = ImageDocument(text=filename, metadata={"filepath": filepath})
            
            # Convert embedding to proper format
            newImgDoc.embedding = embedding.cpu().numpy().flatten().tolist()
            img_documents.append(newImgDoc)

        # Create image index if we have image documents
        image_query_engine = None
        if img_documents:
            image_index = VectorStoreIndex.from_documents(
                img_documents, storage_context=self.storage_context_image
            )
            image_query_engine = image_index.as_query_engine()

        return text_query_engine, image_query_engine  # Fixed: return correct variable
    
    def retrieve_results_from_image_index(self, query):
        """take a text query as input and return the most similar image from the vector store"""
        text = clip.tokenize(query).to(self.device)

        with torch.no_grad():
            query_embedding = self.image_model.encode_text(text).cpu().numpy().flatten().tolist()
        
        image_vector_store_query = VectorStoreQuery(
            query_embedding=query_embedding,
            similarity_top_k=1,  # returns 1 image
            mode="default",
        )

        image_retrieval_results = self.image_vector_store.query(image_vector_store_query)
        return image_retrieval_results
    
    def get_retrieval_engine(self):
        # Create index objects (no re-embedding!)
        text_index = VectorStoreIndex.from_vector_store(self.text_vector_store)
        image_index = VectorStoreIndex.from_vector_store(self.image_vector_store)

        # Create query engines
        text_query_engine = text_index.as_query_engine()
        image_query_engine = image_index.as_query_engine()

        return text_query_engine, image_query_engine

    
if __name__ == "__main__":
    multimodel = Multimodel_RAG()
    
    data_dir = "extracted_content"

    # texts, images = multimodel.load_data(data_dir)
    # text_query_engine, image_query_engine = multimodel.vectorize_data(texts, images)
    text_query_engine, image_query_engine = multimodel.get_retrieval_engine()


    # Test text query
    # query1 = "what Aston Zhang did"
    # text_retrieval_results = text_query_engine.query(query1)
    # print("Text retrieval results: \n" + str(text_retrieval_results))

    # Test image retrieval
    if image_query_engine:
        image_query = "robot chat ai or a diagram of flow"
        image_retrieval_results = multimodel.retrieve_results_from_image_index(image_query)
        print("\nImage retrieval results: \n" + str(image_retrieval_results))
    else:
        print("\nNo images were successfully processed for indexing.")