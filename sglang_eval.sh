export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

MODEL_BASE_PATH=/ssd7/haozeng/models/Meta-Llama-3-8B
COMPRESSED_MODEL_PATH=/ssd7/haozeng/SpinQuant/output/Meta-Llama-3-8B_w4a8kv16bit/rotation
BACKEND=sglang

CUDA_VISIBLE_DEVICES=5,6 lm_eval \
        --model ${BACKEND} \
        --model_args pretrained=${MODEL_BASE_PATH},tp_size=2,attention_backend=flashinfer,sampling_backend=flashinfer,mem_fraction_static=0.7,compressed_model_path=${COMPRESSED_MODEL_PATH},dtype=auto,compressed_model_method=spin-quant \
        --tasks hellaswag \
        --device cuda \
        --batch_size auto:2

# --tasks wikitext,lambada,hellaswag,piqa,winogrande,arc_easy,arc_challenge,openbookqa,gsm8k,mmlu,agieval,,compressed_model_path=${COMPRESSED_MODEL_PATH}