## launch server
CUDA_VISIBLE_DEVICES=6,7 python3 -m sglang.launch_server --model /ssd1/haozeng/models/meta-llama/Llama-3.1-8B-Instruct --speculative-algorithm NEAGLE3 \
    --speculative-draft-model-path /ssd1/haozeng/models/meta-llama/Llama-3.2-1B-Instruct --speculative-num-steps 3 \
        --speculative-eagle-topk 4 --speculative-num-draft-tokens 8 --mem-fraction 0.6 --port 38000 --dtype bfloat16 --max-running-requests 1 --tp-size 2 --reasoning-parser qwen3 --log-level debug \
        --attention-backend flashinfer --context-length 32768 --sampling-backend flashinfer \
        #  --disable-cuda-graph\
        # --disable-cuda-graph-padding --disable-outlines-disk-cache --disable-custom-all-reduce --disable-overlap-schedule --enable-nan-detection \
        # --enable-p2p-check
CUDA_VISIBLE_DEVICES=2,3,4,5 python3 -m sglang.launch_server --model /ssd3/haozeng/models/Qwen3-30B-A3B --mem-fraction 0.6 --port 38000 --dtype bfloat16 --max-running-requests 1 --tp-size 4 --ep-size 4 --reasoning-parser qwen3 --log-level debug \
        --attention-backend flashinfer --context-length 32768 --sampling-backend flashinfer --enable-ep-moe 

CUDA_VISIBLE_DEVICES=2,3 python3 -m sglang.launch_server --model /ssd1/haozeng/models/meta-llama/Llama-3.1-8B-Instruct --speculative-algorithm NEAGLE3 \
    --speculative-draft-model-path /ssd1/haozeng/models/meta-llama/Llama-3.2-1B-Instruct --speculative-num-steps 3 \
        --speculative-eagle-topk 4 --speculative-num-draft-tokens 8 --mem-fraction 0.6 --port 38000 --dtype bfloat16 --max-running-requests 1 --tp-size 2 --log-level debug \
        --attention-backend flashinfer --context-length 32768 --sampling-backend flashinfer

CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -m sglang.launch_server --model /ssd3/haozeng/models/Llama-3.3-70B-Instruct --mem-fraction 0.8 --port 38000 --dtype bfloat16 --max-running-requests 1 --tp-size 4 --reasoning-parser qwen3 --log-level debug \
        --attention-backend flashinfer --context-length 32768 --sampling-backend flashinfer --speculative-algorithm EAGLE3 \
    --speculative-draft-model-path /ssd3/haozeng/models/sglang-EAGLE3-LLaMA3.3-Instruct-70B --speculative-num-steps 3 \
        --speculative-eagle-topk 4 --speculative-num-draft-tokens 8

CUDA_VISIBLE_DEVICES=6,7 python3 -m sglang.launch_server --model /ssd3/haozeng/models/Qwen3-30B-A3B --mem-fraction 0.5 --port 42000 --dtype bfloat16         --max-running-requests 1 --tp-size 2 --reasoning-parser qwen3 --log-level debug \
        --attention-backend flashinfer --context-length 32768 --sampling-backend flashinfer

CUDA_VISIBLE_DEVICES=0 python3 -m sglang.launch_server --model /ssd3/haozeng/models/Qwen/Qwen3-4B --mem-fraction 0.5 --port 39000 --dtype bfloat16         --max-running-requests 1 --tp-size 1 --reasoning-parser qwen3 --log-level debug \
        --attention-backend flashinfer --context-length 32768 --sampling-backend flashinfer

CUDA_VISIBLE_DEVICES=1,2 python3 -m sglang.launch_server --model /ssd3/haozeng/models/Qwen/Qwen3-32B --mem-fraction 0.5 --port 43000 --dtype bfloat16         --max-running-requests 1 --tp-size 2 --reasoning-parser qwen3 --log-level debug \
        --attention-backend flashinfer --context-length 32768 --sampling-backend flashinfer --speculative-algorithm NEAGLE3 \
    --speculative-draft-model-path /ssd3/haozeng/models/Qwen3-0.6B --speculative-num-steps 5 \
        --speculative-eagle-topk 8 --speculative-num-draft-tokens 16


CUDA_VISIBLE_DEVICES=1 python3 -m sglang.launch_server --model /ssd3/haozeng/models/Qwen/Qwen3-4B --speculative-algorithm NEAGLE3 \
    --speculative-draft-model-path /ssd3/haozeng/models/Qwen3-0.6B --speculative-num-steps 3 \
        --speculative-eagle-topk 4 --speculative-num-draft-tokens 8 --mem-fraction 0.5 --port 41000 --dtype bfloat16         --max-running-requests 1 --tp-size 1 --reasoning-parser qwen3 --log-level debug \
        --attention-backend flashinfer --context-length 32768 --sampling-backend flashinfer

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m sglang.launch_server --model /ssd3/haozeng/models/Qwen/Qwen3-235B-A22B --mem-fraction 0.9 --port 38000 \
         --dtype bfloat16 --max-running-requests 4 --tp-size 8 --reasoning-parser qwen3 --log-level debug \
        --attention-backend flashinfer --context-length 16384 --sampling-backend flashinfer


CUDA_VISIBLE_DEVICES=0,1 python3 -m sglang.launch_server --model /ssd3/haozeng/models/Qwen3-0.6B  --mem-fraction 0.5 --port 38000 \
        --cuda-graph-max-bs 2 --dtype bfloat16 --max-running-requests 12 --tp-size 2 --reasoning-parser qwen3 --log-level debug \
        --attention-backend flashinfer --context-length 32768 --sampling-backend flashinfer \


CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -m sglang.launch_server --model /ssd3/haozeng/models/Qwen3-30B-A3B  --mem-fraction-static 0.5 --port 38000 \
        --cuda-graph-max-bs 4 --dtype bfloat16 --max-running-requests 12 --tp-size 4 --reasoning-parser qwen3 --log-level debug \
        --attention-backend flashinfer --context-length 32768 --sampling-backend flashinfer \

## test mt bench
python3 benchmark/mtbench/bench_sglang_eagle.py --question-file ./datasets/mt_bench/question.jsonl  --num-questions 80 --parallel 2 --answer-file ./output/test-eagle3-qwen3-32B.log --port 38000

python3 benchmark/mtbench/bench_sglang.py --question-file ./datasets/mt_bench/question.jsonl  --num-questions 80 --parallel 2 --answer-file ./output/test-qwen3-32B.log --port 43000