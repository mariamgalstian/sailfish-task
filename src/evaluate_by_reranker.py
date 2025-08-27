import json
import logging
import pymilvus
from typing import List, Dict, Any
from milvus_client import MilvusClient
import openai

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RerankerEvaluator:
    def __init__(self, milvus_host: str = "localhost", milvus_port: int = 19530, openai_api_key: str = None):
        self.milvus_client = MilvusClient(milvus_host, milvus_port)
        self.collection = None
        self.collection_name = "fingerprints_embeddings"
        self.openai_client = openai.OpenAI(api_key=openai_api_key) if openai_api_key else None
        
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
    
    def get_embedding_for_device(self, device_uuid: str) -> List[float]:
        """Get embedding for a specific device UUID from Milvus"""
        try:
            expr = f'device_uuid == "{device_uuid}"'
            results = self.collection.query(
                expr=expr,
                output_fields=["embedding"]
            )
            
            if results:
                return results[0]["embedding"]
            else:
                logger.warning(f"No embedding found for device_uuid: {device_uuid}")
                return None
        except Exception as e:
            logger.error(f"Error querying embedding for {device_uuid}: {e}")
            return None
    
    def get_fingerprint_for_device(self, device_uuid: str) -> str:
        """Get fingerprint for a specific device UUID from Milvus"""
        try:
            expr = f'device_uuid == "{device_uuid}"'
            results = self.collection.query(
                expr=expr,
                output_fields=["text"]
            )
            
            if results:
                return results[0]["text"]
            else:
                logger.warning(f"No fingerprint found for device_uuid: {device_uuid}")
                return None
        except Exception as e:
            logger.error(f"Error querying fingerprint for {device_uuid}: {e}")
            return None
    
    def search_similar_fingerprints(self, query_device_uuid: str, top_k: int) -> List[Dict[str, Any]]:
        """Search for similar fingerprints using vector similarity"""
        try:
            # Get the existing embedding for the query device
            query_embedding = self.get_embedding_for_device(query_device_uuid)
            if query_embedding is None:
                logger.error(f"Could not retrieve embedding for device: {query_device_uuid}")
                return []
            
            search_params = {
                "metric_type": "COSINE",
                "params": {"nprobe": 10}
            }
            
            # Exclude the query device from search results
            expr = f'device_uuid != "{query_device_uuid}"'
            
            results = self.collection.search(
                data=[query_embedding],
                anns_field="embedding",
                param=search_params,
                expr=expr,
                limit=top_k,
                output_fields=["device_uuid", "user_id", "text"]
            )
            
            similar_fingerprints = []
            for hits in results:
                for hit in hits:
                    similar_fingerprints.append({
                        "device_uuid": hit.entity.get("device_uuid"),
                        "user_id": hit.entity.get("user_id"),
                        "fingerprint": hit.entity.get("text"),
                        "score": hit.score
                    })
            
            return similar_fingerprints
            
        except Exception as e:
            logger.error(f"Error searching similar fingerprints: {e}")
            return []
    
    def create_reranker_prompt(self, query_fingerprint: str, similar_fingerprints: List[Dict[str, Any]]) -> str:
        """Create prompt for OpenAI reranker"""
        prompt = f"""You are an expert at analyzing user behavior patterns and identifying similar user sessions based on their interaction fingerprints.

QUERY FINGERPRINT:
{query_fingerprint}

CANDIDATE SIMILAR FINGERPRINTS (ranked by vector similarity):
"""
        
        for i, fp in enumerate(similar_fingerprints, 1):
            prompt += f"""
{i}. Device ID: {fp['device_uuid']}
   Fingerprint: {fp['fingerprint']}
   Vector Similarity Score: {fp['score']:.4f}
"""
        
        prompt += """
TASK: Analyze the logical similarity between the query fingerprint and each candidate fingerprint. Consider:
- User behavior patterns and workflows
- Types of actions performed
- Navigation paths and feature usage
- Error patterns or exceptions
- Overall session goals and outcomes

Return ONLY a JSON array of device IDs in order of logical similarity (most similar first), like this:
["device_uuid_1", "device_uuid_2", "device_uuid_3", ...]

Focus on semantic similarity rather than just vector similarity scores. Do not include any explanations, just the JSON array."""
        
        return prompt
    
    def rerank_with_openai(self, query_fingerprint: str, similar_fingerprints: List[Dict[str, Any]]) -> List[str]:
        """Use OpenAI to rerank the similar fingerprints"""
        if not self.openai_client:
            logger.error("OpenAI client not initialized")
            return [fp['device_uuid'] for fp in similar_fingerprints]
        
        try:
            prompt = self.create_reranker_prompt(query_fingerprint, similar_fingerprints)
            
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert at analyzing user behavior patterns and identifying similar user sessions. Return only valid JSON arrays of device IDs."
                    },
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.1
            )
            
            # Parse the response to extract device UUIDs
            response_text = response.choices[0].message.content.strip()
            
            # Try to extract JSON array from response
            import re
            json_match = re.search(r'\[.*?\]', response_text)
            if json_match:
                try:
                    device_uuids = json.loads(json_match.group())
                    # Validate that all UUIDs are in the original list
                    original_uuids = {fp['device_uuid'] for fp in similar_fingerprints}
                    valid_uuids = [uuid for uuid in device_uuids if uuid in original_uuids]
                    
                    # Add any missing UUIDs from original list
                    for fp in similar_fingerprints:
                        if fp['device_uuid'] not in valid_uuids:
                            valid_uuids.append(fp['device_uuid'])
                    
                    return valid_uuids
                except json.JSONDecodeError:
                    logger.warning(f"Failed to parse JSON from OpenAI response: {response_text}")
            
            # Fallback to original order
            logger.warning(f"Using original ranking due to parsing error: {response_text}")
            return [fp['device_uuid'] for fp in similar_fingerprints]
            
        except Exception as e:
            logger.error(f"Error calling OpenAI: {e}")
            return [fp['device_uuid'] for fp in similar_fingerprints]
    
    def calculate_top_k_metrics(self, ground_truth_set: set, predicted_uuids: list, query_device_uuid: str, k: int) -> Dict[str, float]:
        """Calculate precision, recall, and F1 for top-k predictions"""
        # Take top-k predictions
        top_k_predicted = predicted_uuids[:k]
        predicted_set = set(top_k_predicted)
        
        true_positives = len(predicted_set.intersection(ground_truth_set))
        
        # Precision: of the k predictions, how many are correct?
        precision = true_positives / k if k > 0 else 0.0
        
        # Recall: of all ground truth items, how many did we find in top-k?
        recall = true_positives / len(ground_truth_set) if ground_truth_set else 0.0
        
        # F1: harmonic mean of precision and recall
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    
    def load_combined_data(self, file_path: str = "data/combined.json") -> List[Dict[str, Any]]:
        """Load combined.json data"""
        logger.info(f"Loading combined data from {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def evaluate_reranker(self, combined_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate reranker against ground truth"""
        logger.info("Starting reranker evaluation")
        
        total_queries = 0
        successful_queries = 0
        
        # Track metrics for different top-k values (1 to 10)
        top_k_metrics = {k: {"precision": 0, "recall": 0, "f1": 0} for k in range(1, 11)}
        
        results = []
        
        for item in combined_data:
            device_uuid = item.get('device_uuid')
            similar_sessions = item.get('similar_sessions', [])
            
            if not device_uuid or not similar_sessions:
                continue
            
            total_queries += 1
            
            # Get query fingerprint
            query_fingerprint = self.get_fingerprint_for_device(device_uuid)
            if not query_fingerprint:
                logger.warning(f"No fingerprint found for {device_uuid}, skipping")
                continue
            
            # Search for similar fingerprints (get top 10 for reranking)
            similar_fingerprints = self.search_similar_fingerprints(device_uuid, 10)
            
            if not similar_fingerprints:
                logger.warning(f"No similar fingerprints found for {device_uuid}")
                continue
            
            successful_queries += 1
            
            # Rerank with OpenAI
            reranked_uuids = self.rerank_with_openai(query_fingerprint, similar_fingerprints)
            
            # Calculate ground truth set
            ground_truth_set = set(similar_sessions)
            
            # Log small ground truth sets for analysis
            if len(ground_truth_set) < 5:
                logger.info(f"Small ground truth set for {device_uuid}: {len(ground_truth_set)} items")
            
            # Calculate top-k metrics for k=1 to 10
            k_metrics = {}
            for k in range(1, 11):
                k_metrics[k] = self.calculate_top_k_metrics(ground_truth_set, reranked_uuids, device_uuid, k)
            
            # Debug logging for first few queries
            if total_queries <= 3:
                logger.info(f"DEBUG Query {total_queries}:")
                logger.info(f"  Query device: {device_uuid}")
                logger.info(f"  Ground truth: {list(ground_truth_set)}")
                logger.info(f"  Top 3 reranked: {reranked_uuids[:3]}")
                logger.info(f"  Top1 correct: {reranked_uuids[0] in ground_truth_set if reranked_uuids else False}")
            
            # Accumulate top-k metrics
            for k in range(1, 11):
                top_k_metrics[k]["precision"] += k_metrics[k]["precision"]
                top_k_metrics[k]["recall"] += k_metrics[k]["recall"]
                top_k_metrics[k]["f1"] += k_metrics[k]["f1"]
            
            # Store results
            result = {
                "query_device_uuid": device_uuid,
                "ground_truth": list(ground_truth_set),
                "vector_ranked": [fp['device_uuid'] for fp in similar_fingerprints],
                "reranked": reranked_uuids,
                "k_metrics": k_metrics,
                "similar_fingerprints": similar_fingerprints
            }
            results.append(result)
            
            metric_str = ", ".join([f"Top{k} F1: {k_metrics[k]['f1']:.3f}" for k in range(1, 11)])
            logger.info(f"Query {total_queries}: {device_uuid} - {metric_str}")
        
        # Calculate average top-k metrics
        if successful_queries > 0:
            avg_top_k_metrics = {}
            for k in range(1, 11):
                avg_top_k_metrics[f"top{k}"] = {
                    "precision": top_k_metrics[k]["precision"] / successful_queries,
                    "recall": top_k_metrics[k]["recall"] / successful_queries,
                    "f1": top_k_metrics[k]["f1"] / successful_queries
                }
        else:
            avg_top_k_metrics = {f"top{k}": {"precision": 0.0, "recall": 0.0, "f1": 0.0} for k in range(1, 11)}
        
        evaluation_summary = {
            "total_queries": total_queries,
            "successful_queries": successful_queries,
            "top_k_metrics": avg_top_k_metrics,
            "results": results
        }
        
        logger.info("Reranker evaluation completed:")
        logger.info(f"  Total queries: {total_queries}")
        logger.info(f"  Successful queries: {successful_queries}")
        logger.info("Top-K Metrics:")
        for k in range(1, 11):
            metrics = avg_top_k_metrics[f"top{k}"]
            logger.info(f"    Top{k} - Precision: {metrics['precision']:.3f}, Recall: {metrics['recall']:.3f}, F1: {metrics['f1']:.3f}")
        
        return evaluation_summary
    
    def save_evaluation_results(self, results: Dict[str, Any], output_file: str = None):
        """Save evaluation results to JSON file"""
        if output_file is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"data/output/results/reranker_evaluation_results_{timestamp}.json"
        
        import os
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Reranker evaluation results saved to: {output_file}")
        return output_file

def main():
    """Main reranker evaluation function"""
    logger.info("Starting fingerprint reranker evaluation")
    
    # Get OpenAI API key from environment variable
    import os
    openai_api_key = os.getenv('OPENAI_API_KEY')
    
    if not openai_api_key:
        logger.error("OpenAI API key not found. Please set the OPENAI_API_KEY environment variable.")
        logger.info("You can set it with: export OPENAI_API_KEY='your-api-key-here'")
        return
    
    evaluator = RerankerEvaluator(openai_api_key=openai_api_key)
    
    try:
        evaluator.setup_connection()
        combined_data = evaluator.load_combined_data()
        
        logger.info(f"Loaded {len(combined_data)} items from combined.json")
        
        evaluation_results = evaluator.evaluate_reranker(combined_data)
        
        output_file = evaluator.save_evaluation_results(evaluation_results)
        
        logger.info("Reranker evaluation completed successfully")
        logger.info(f"Results saved to: {output_file}")
        
    except Exception as e:
        logger.error(f"Reranker evaluation failed: {e}")
        raise

if __name__ == "__main__":
    main()
