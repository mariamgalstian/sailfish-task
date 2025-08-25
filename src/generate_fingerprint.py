import openai
import json
import numpy as np
import logging
import pymilvus
import os
from datetime import datetime

from embedding_generator import EmbeddingGenerator
from milvus_client import MilvusClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

client = openai.OpenAI()

class FingerprintVectorizer:
    def __init__(self, milvus_host: str = "localhost", milvus_port: int = 19530):
        self.milvus_client = MilvusClient(milvus_host, milvus_port)
        self.collection = None
        self.embedding_generator = None
        self.collection_name = "fingerprints_embeddings"
        
    def setup_vector_db(self):
        logger.info("Setting up Milvus vector database for fingerprints")
        self.milvus_client.connect()
        
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 1024}
        }
        
        self.collection = self.milvus_client.drop_and_create_collection(
            self.collection_name,
            self._create_schema,
            index_params
        )
    
    def _create_schema(self):
        if not self.embedding_generator:
            self.setup_embedding_generator()
        
        dim = self.embedding_generator.model.get_sentence_embedding_dimension()
        
        fields = [
            pymilvus.FieldSchema(name="id", dtype=pymilvus.DataType.VARCHAR, max_length=200, is_primary=True),
            pymilvus.FieldSchema(name="text", dtype=pymilvus.DataType.VARCHAR, max_length=65535),
            pymilvus.FieldSchema(name="embedding", dtype=pymilvus.DataType.FLOAT_VECTOR, dim=dim),
            pymilvus.FieldSchema(name="device_uuid", dtype=pymilvus.DataType.VARCHAR, max_length=200),
            pymilvus.FieldSchema(name="user_id", dtype=pymilvus.DataType.VARCHAR, max_length=200),
            pymilvus.FieldSchema(name="type", dtype=pymilvus.DataType.VARCHAR, max_length=50)
        ]
        
        return pymilvus.CollectionSchema(fields=fields, description="User interaction fingerprint embeddings")
    
    def setup_embedding_generator(self):
        logger.info("Setting up embedding generator")
        self.embedding_generator = EmbeddingGenerator(
            model_name="Qwen/Qwen3-Embedding-0.6B",
            milvus_host=self.milvus_client.host,
            milvus_port=self.milvus_client.port
        )
        self.embedding_generator.load_model()
    
    def generate_embeddings(self, fingerprints: list) -> np.ndarray:
        logger.info(f"Generating embeddings for {len(fingerprints)} fingerprints")
        
        if not self.embedding_generator:
            self.setup_embedding_generator()
        
        texts = [fp['fingerprint'] for fp in fingerprints]
        embeddings = self.embedding_generator.generate_embeddings(texts)
        
        return embeddings
    
    def save_to_vector_db(self, fingerprints: list, embeddings: np.ndarray):
        logger.info("Saving fingerprint embeddings to Milvus vector database")
        
        ids = [fp['device_uuid'] for fp in fingerprints]
        texts = [fp['fingerprint'] for fp in fingerprints]
        device_uuids = [fp['device_uuid'] for fp in fingerprints]
        user_ids = [fp.get('user_id', 'unknown') for fp in fingerprints]
        types = ['fingerprint'] * len(fingerprints)
        
        embeddings_list = embeddings.tolist()
        
        data = [
            ids,
            texts,
            embeddings_list,
            device_uuids,
            user_ids,
            types
        ]
        
        self.collection.insert(data)
        self.collection.flush()
        
        logger.info(f"Saved {len(fingerprints)} fingerprint embeddings to Milvus vector database")
    
    def save_fingerprints_to_json(self, fingerprints: list):
        """Save fingerprints to JSON file with model name and timestamp"""
        model_name = self.embedding_generator.model_name.replace('/', '_')
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        output_dir = "data/output/fingerprints"
        os.makedirs(output_dir, exist_ok=True)
        
        filename = f"fingerprints_{model_name}_{timestamp}.json"
        filepath = os.path.join(output_dir, filename)
        
        fingerprints_dict = {fp['device_uuid']: fp['fingerprint'] for fp in fingerprints}
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(fingerprints_dict, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(fingerprints)} fingerprints to {filepath}")
        return filepath

def generate_fingerprint(trace_content_list):
    prompt = """Analyze this complete user interaction session and generate a human-readable fingerprint describing what the user did across all pages:

Rules:
- Write in chronological order
- Keep it in one paragraph, no headings or lists.
- Summarize pages visited (by order), the key actions (clicks, searches, form submits, navigations) and their likely intent.
- Collapse repetitive actions and continuous typing into one meaningful action.
- Include only notable errors/exceptions and where they occurred; ignore stack details unless they changed the outcome.
- Mention backend events only if they affected the user experience (e.g., save succeeded/failed, auth, long latency).
- Redact any PII or secrets (tokens, emails, phone numbers) and ignore noise/heartbeats.
- If data is missing or inconsistent, still summarize using what's available and say "some details unavailable."
- End with: "Overall: <one short clause of session intent>."


Complete Session Data:
"""
    
    for i, trace_content in enumerate(trace_content_list):
        page_url = trace_content.get("page_url", "")
        user_actions = trace_content.get("user_actions", [])
        exceptions = trace_content.get("exceptions", [])
        backend_events = trace_content.get("backend_events", [])
        
        prompt += f"\n--- Page {i+1}: {page_url} ---\n"
        
        if user_actions:
            prompt += "User Actions:\n"
            for action in user_actions:
                action_type = action.get("action_type", "")
                text_content = action.get("text_content", "")
                timestamp = action.get("timestamp", "")
                prompt += f"- {action_type}: '{text_content}' (at {timestamp})\n"
        
        if exceptions:
            prompt += "Exceptions:\n"
            for exc in exceptions:
                file = exc.get("file", "")
                function = exc.get("function", "")
                line = exc.get("line", "")
                message = exc.get("message", "")
                prompt += f"- Function '{function}' in '{file}' line {line}: {message}\n"
        
        if backend_events:
            prompt += "Backend Events:\n"
            for event in backend_events:
                event_type = event.get("event_type", "")
                data = event.get("data", "")
                prompt += f"- {event_type}: {data}\n"
    
    prompt += """
Generate a concise, human-readable summary of this complete user session. Focus on the following:
1. What pages they visited and in what order
2. What actions they performed (clicks, text input, navigation)
3. Any errors or exceptions that occurred
4. The backend events that occurred

Format the response in a clear and concise manner that describes the user's complete journey through the application.
Do not include any other information than the summary. The response should be in a paragraph format. No need to include any redundant titling or formatting."""

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are an expert at analyzing user interaction traces and creating clear, human-readable summaries of complete user sessions."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=1000
    )
    fingerprint_text = resp.choices[0].message.content.strip()
    print(fingerprint_text)
    return fingerprint_text

def load_combined_data():
    with open('data/combined.json', 'r') as f:
        return json.load(f)

def main():
    print("Loading combined data...")
    combined_data = load_combined_data()
    
    fingerprints_data = []
    
    for i, item in enumerate(combined_data):
        # if i>1:
        #     continue
        device_uuid = item['device_uuid']
        trace_content_list = item.get('trace_content', [])
        
        if not trace_content_list:
            print(f"Skipping {device_uuid} - no trace content")
            continue
            
        print(f"Processing {i+1}/{len(combined_data)}: {device_uuid}")
        
        try:
            fingerprint = generate_fingerprint(trace_content_list)
            
            fingerprints_data.append({
                "device_uuid": device_uuid,
                "user_id": item['user_id'],
                "fingerprint": fingerprint,
            })
            
            print(f"Generated fingerprint for {device_uuid}")
            
        except Exception as e:
            print(f"Error processing {device_uuid}: {e}")
            continue
    
    print(f"Generated fingerprints for {len(fingerprints_data)} devices")
    

    vectorizer = FingerprintVectorizer()

    vectorizer.setup_vector_db()
    
    embeddings = vectorizer.generate_embeddings(fingerprints_data)
    vectorizer.save_to_vector_db(fingerprints_data, embeddings)
    

    saved_file = vectorizer.save_fingerprints_to_json(fingerprints_data)
    print(f"Fingerprints saved to: {saved_file}")   
    
    
    print("Fingerprints tokenized and saved successfully")

if __name__ == "__main__":
    main()
