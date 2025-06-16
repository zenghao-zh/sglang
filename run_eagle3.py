from sglang.test.test_utils import is_in_ci

from sglang.utils import launch_server_cmd

from sglang.utils import wait_for_server, print_highlight, terminate_process

import openai

port = 30005

client = openai.Client(base_url=f"http://127.0.0.1:{port}/v1", api_key="None")

server_process, port = launch_server_cmd(
    """
python3 -m sglang.launch_server --model /ssd3/haozeng/models/Qwen3-0.6B --speculative-algorithm NEAGLE3 \
    --speculative-draft-model-path /ssd3/haozeng/models/Qwen3-0.6B --speculative-num-steps 3 \
        --speculative-eagle-topk 4 --speculative-num-draft-tokens 8 --mem-fraction 0.2 --port 8000 \
        --cuda-graph-max-bs 2 --dtype float16 --max-running-requests 24 --tp-size 1 --reasoning-parser qwen3 --log-level debug \
        --attention-backend triton --disable-radix-cache --context-length 32768 --sampling-backend flashinfer  --disable-cuda-graph\
        --disable-cuda-graph-padding --disable-outlines-disk-cache --disable-custom-all-reduce --disable-overlap-schedule --enable-nan-detection \
        --enable-p2p-check
"""
)

wait_for_server(f"http://localhost:{port}")

response = client.chat.completions.create(
    model="meta-llama/Meta-Llama-3-8B-Instruct",
    messages=[
        {"role": "user", "content": "List 3 countries and their capitals."},
    ],
    temperature=0,
    max_tokens=64,
)

print_highlight(f"Response: {response}")