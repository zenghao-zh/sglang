import requests
# CUDA_VISIBLE_DEVICES=0,1 python -m sglang.launch_server --model-path /ssd7/haozeng/models/Meta-Llama-3-8B --port 30000 --dtype bfloat16 --tp-size 2 --attention-backend flashinfer --sampling-backend flashinfer --compressed-model-path /ssd7/haozeng/SpinQuant/output/Meta-Llama-3-8B_w4a8kv16bit/rotation --compressed-model-method spin-quant
port = 30000

# Try chat completions first
chat_url = f"http://localhost:{port}/v1/chat/completions"
completion_url = f"http://localhost:{port}/v1/completions"

chat_data = {
    "model": "meta-llama/Meta-Llama-3-8B",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
}

completion_data = {
    "model": "meta-llama/Meta-Llama-3-8B", 
    "prompt": "What is the capital of France?",
    "max_tokens": 100,
}

def try_request(url, data, endpoint_name):
    try:
        print(f"\n--- Trying {endpoint_name} ---")
        response = requests.post(url, json=data)
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            print("✅ Success!")
            print("Response:")
            print(response.json())
            return True
        else:
            print("❌ Error response:")
            try:
                error_data = response.json()
                print(f"Error: {error_data.get('message', 'Unknown error')}")
            except:
                print(f"Raw response: '{response.text}'")
            return False
                
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to server at {url}")
        print("Make sure the SGLang server is running on the correct port")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

# Try chat completions first
if not try_request(chat_url, chat_data, "Chat Completions"):
    print("\nChat completions failed, trying regular completions...")
    try_request(completion_url, completion_data, "Completions")