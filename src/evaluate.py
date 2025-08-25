import json
import logging
import pymilvus
from typing import List, Dict, Any
from milvus_client import MilvusClient
from embedding_generator import EmbeddingGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FingerprintEvaluator:
    def __init__(self, milvus_host: str = "localhost", milvus_port: int = 19530):
        self.milvus_client = MilvusClient(milvus_host, milvus_port)
        self.collection = None
        self.embedding_generator = None
        self.collection_name = "fingerprints_embeddings"
        
    def setup_connection(self):
        """Setup connection to Milvus and load collection"""
        logger.info("Setting up connection to Milvus")
        self.milvus_client.connect()
        
        try:
            self.collection = pymilvus.Collection(self.collection_name)
            self.collection.load()
            logger.info(f"Loaded collection: {self.collection_name}")
        except Exception as e:
            logger.error(f"Failed to load collection: {e}")
            raise
    
    def setup_embedding_generator(self):
        """Setup embedding generator for query fingerprint generation"""
        logger.info("Setting up embedding generator")
        self.embedding_generator = EmbeddingGenerator(
            model_name="Qwen/Qwen3-Embedding-0.6B",
            milvus_host=self.milvus_client.host,
            milvus_port=self.milvus_client.port
        )
        self.embedding_generator.load_model()
    
    def load_combined_data(self, file_path: str = "data/combined.json") -> List[Dict[str, Any]]:
        """Load combined.json data"""
        logger.info(f"Loading combined data from {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def get_fingerprint_for_device(self, device_uuid: str) -> dict:
        """Get fingerprint for a specific device UUID from Milvus"""
        try:
            expr = f'device_uuid == "{device_uuid}"'
            results = self.collection.query(
                expr=expr,
                output_fields=["text"]
            )
            
            if results:
                fingerprint_text = results[0]["text"]
                try:
                    return json.loads(fingerprint_text)
                except json.JSONDecodeError:
                    return {"raw_text": fingerprint_text}
            else:
                logger.warning(f"No fingerprint found for device_uuid: {device_uuid}")
                return None
        except Exception as e:
            logger.error(f"Error querying fingerprint for {device_uuid}: {e}")
            return None
    
    def search_similar_fingerprints(self, query_fingerprint: dict, top_k: int) -> List[Dict[str, Any]]:
        """Search for similar fingerprints using vector similarity"""
        try:
            if not self.embedding_generator:
                self.setup_embedding_generator()
            
            query_text = json.dumps(query_fingerprint, sort_keys=True)
            query_embedding = self.embedding_generator.generate_embeddings([query_text])
            
            search_params = {
                "metric_type": "COSINE",
                "params": {"nprobe": 10}
            }
            
            results = self.collection.search(
                data=query_embedding.tolist(),
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                output_fields=["device_uuid", "user_id", "text"]
            )
            
            similar_fingerprints = []
            for hits in results:
                for hit in hits:
                    fingerprint_text = hit.entity.get("text")
                    try:
                        fingerprint_json = json.loads(fingerprint_text)
                    except json.JSONDecodeError:
                        fingerprint_json = {"raw_text": fingerprint_text}
                    
                    similar_fingerprints.append({
                        "device_uuid": hit.entity.get("device_uuid"),
                        "user_id": hit.entity.get("user_id"),
                        "fingerprint": fingerprint_json,
                        "score": hit.score
                    })
            
            return similar_fingerprints
            
        except Exception as e:
            logger.error(f"Error searching similar fingerprints: {e}")
            return []
    
    def evaluate_similarity_search(self, combined_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate similarity search against ground truth"""
        logger.info("Starting evaluation of similarity search")
        
        total_queries = 0
        successful_queries = 0
        total_precision = 0
        total_recall = 0
        total_f1 = 0
        
        results = []
        
        for item in combined_data:
            device_uuid = item.get('device_uuid')
            similar_sessions = item.get('similar_sessions', [])
            
            if not device_uuid or not similar_sessions:
                continue
            
            total_queries += 1
            
            # Get fingerprint for current device
            query_fingerprint = self.get_fingerprint_for_device(device_uuid)
            if not query_fingerprint:
                logger.warning(f"No fingerprint found for {device_uuid}, skipping")
                continue
            
            # Search for similar fingerprints
            n = len(similar_sessions)
            similar_fingerprints = self.search_similar_fingerprints(query_fingerprint, n)
            
            if not similar_fingerprints:
                logger.warning(f"No similar fingerprints found for {device_uuid}")
                continue
            
            successful_queries += 1
            
            # Extract predicted device UUIDs
            predicted_uuids = [fp['device_uuid'] for fp in similar_fingerprints]
            
            # Calculate metrics
            ground_truth_set = set(similar_sessions)
            predicted_set = set(predicted_uuids)
            
            # Remove the query device from predictions (it should not be in results)
            predicted_set.discard(device_uuid)
            
            # Calculate precision, recall, F1
            if len(predicted_set) > 0:
                precision = len(ground_truth_set.intersection(predicted_set)) / len(predicted_set)
            else:
                precision = 0.0
                
            if len(ground_truth_set) > 0:
                recall = len(ground_truth_set.intersection(predicted_set)) / len(ground_truth_set)
            else:
                recall = 0.0
                
            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                f1 = 0.0
            
            total_precision += precision
            total_recall += recall
            total_f1 += f1
            
            # Store results
            result = {
                "query_device_uuid": device_uuid,
                "ground_truth": list(ground_truth_set),
                "predicted": list(predicted_set),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "similar_fingerprints": similar_fingerprints
            }
            results.append(result)
            
            logger.info(f"Query {total_queries}: {device_uuid} - Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")
        
        # Calculate overall metrics
        if successful_queries > 0:
            avg_precision = total_precision / successful_queries
            avg_recall = total_recall / successful_queries
            avg_f1 = total_f1 / successful_queries
        else:
            avg_precision = avg_recall = avg_f1 = 0.0
        
        evaluation_summary = {
            "total_queries": total_queries,
            "successful_queries": successful_queries,
            "average_precision": avg_precision,
            "average_recall": avg_recall,
            "average_f1": avg_f1,
            "results": results
        }
        
        logger.info("Evaluation completed:")
        logger.info(f"  Total queries: {total_queries}")
        logger.info(f"  Successful queries: {successful_queries}")
        logger.info(f"  Average Precision: {avg_precision:.3f}")
        logger.info(f"  Average Recall: {avg_recall:.3f}")
        logger.info(f"  Average F1: {avg_f1:.3f}")
        
        return evaluation_summary
    
    def save_evaluation_results(self, results: Dict[str, Any], output_file: str = None):
        """Save evaluation results to JSON file"""
        if output_file is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"data/output/results/evaluation_results_{timestamp}.json"
        
        import os
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Evaluation results saved to: {output_file}")
        return output_file

def main():
    """Main evaluation function"""
    logger.info("Starting fingerprint similarity evaluation")
    
    evaluator = FingerprintEvaluator()
    
    try:
        evaluator.setup_connection()
        combined_data = evaluator.load_combined_data()
        
        logger.info(f"Loaded {len(combined_data)} items from combined.json")
        
        evaluation_results = evaluator.evaluate_similarity_search(combined_data)
        
        output_file = evaluator.save_evaluation_results(evaluation_results)
        
        logger.info("Evaluation completed successfully")
        logger.info(f"Results saved to: {output_file}")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise

if __name__ == "__main__":
    main()
