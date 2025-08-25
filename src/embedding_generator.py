import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List
import logging
from milvus_client import MilvusClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B", 
                 data_dir: str = "../../data", 
                 milvus_host: str = "localhost",
                 milvus_port: int = 19530):
        self.model_name = model_name
        self.milvus_client = MilvusClient(milvus_host, milvus_port)
        self.model = None
        
    def load_model(self):
        logger.info(f"Loading model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        logger.info("Model loaded successfully")

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        logger.info(f"Generating embeddings for {len(texts)} texts")
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_tensor=True)
        embeddings_list = embeddings.cpu().detach().tolist()
        return np.array(embeddings_list)
    
    