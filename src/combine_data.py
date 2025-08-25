import json

def load_json_file(file_path):
    with open(file_path, 'r') as f:
        return json.load(f)

def save_json_file(data, file_path):
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)

def get_trace_content_by_uuid(fingerprints_data, device_uuid):
    for item in fingerprints_data:
        if item.get('device_uuid') == device_uuid:
            return item.get('trace_content', [])
    return []

def process_data():
    v2_data = load_json_file('data/v2_1_2.json')
    fingerprints_data = load_json_file('data/fingerprints.json')
    
    device_uuid_map = {}
    similar_sessions_groups = []
    
    for item in v2_data:
        device_uuid = item['device_uuid']
        
        if device_uuid not in device_uuid_map:
            device_uuid_map[device_uuid] = {
                "user_id": item['user_id'],
                "device_uuid": device_uuid,
                "start_timestamp": item['start_timestamp'],
                "end_timestamp": item['end_timestamp'],
                "session_ids": item['session_ids'],
                "note": item['note'],
                "company_id": item['company_id'],
                "similar_sessions": [],
                "trace_content": get_trace_content_by_uuid(fingerprints_data, device_uuid)
            }
        
        if 'similar_sessions' in item:
            similar_group = {device_uuid}
            for similar in item['similar_sessions']:
                similar_uuid = similar['device_uuid']
                similar_group.add(similar_uuid)
                
                if similar_uuid not in device_uuid_map:
                    device_uuid_map[similar_uuid] = {
                        "user_id": similar['user_id'],
                        "device_uuid": similar_uuid,
                        "start_timestamp": similar['start_timestamp'],
                        "end_timestamp": similar['end_timestamp'],
                        "session_ids": similar['session_ids'],
                        "note": similar['note'],
                        "company_id": similar['company_id'],
                        "similar_sessions": [],
                        "trace_content": get_trace_content_by_uuid(fingerprints_data, similar_uuid)
                    }
            
            similar_sessions_groups.append(similar_group)
    
    for group in similar_sessions_groups:
        group_list = list(group)
        for device_uuid in group:
            if device_uuid in device_uuid_map:
                device_uuid_map[device_uuid]["similar_sessions"] = [uuid for uuid in group_list if uuid != device_uuid]
    
    result = list(device_uuid_map.values())
    save_json_file(result, 'data/combined.json')
    print(f"Processed {len(result)} unique device_uuid entries")
    print("Results saved to data/combined.json")

if __name__ == "__main__":
    process_data()
