import pymilvus
import logging

logger = logging.getLogger(__name__)

class MilvusClient:
    def __init__(self, host: str = "localhost", port: int = 19530):
        self.host = host
        self.port = port
        self.client = None
        
    def connect(self):
        """Connect to Milvus instance"""
        if not self.client:
            self.client = pymilvus.connections.connect(
                alias="default",
                host=self.host,
                port=self.port
            )
        return self.client
    
    def get_or_create_collection(self, collection_name: str, schema_func, index_params=None):
        """Get existing collection or create new one"""
        try:
            collection = pymilvus.Collection(collection_name)
            logger.info(f"Using existing collection: {collection_name}")
            return collection
        except:
            logger.info(f"Creating new collection: {collection_name}")
            return self._create_collection(collection_name, schema_func, index_params)
    
    def drop_and_create_collection(self, collection_name: str, schema_func, index_params=None):
        """Drop existing collection and create new one"""
        try:
            pymilvus.utility.drop_collection(collection_name)
            logger.info(f"Deleted existing collection: {collection_name}")
        except:
            logger.info(f"No existing collection found: {collection_name}")
        
        return self._create_collection(collection_name, schema_func, index_params)
    
    def _create_collection(self, collection_name: str, schema_func, index_params=None):
        """Create collection with schema and index"""
        schema = schema_func()
        collection = pymilvus.Collection(name=collection_name, schema=schema)
        
        if index_params:
            collection.create_index(field_name="embedding", index_params=index_params)
            collection.load()
        
        return collection
