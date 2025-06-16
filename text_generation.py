import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# 设备,数据类型,模型路径
device = "cuda:0"
data_type = torch.bfloat16
model_path = "/ssd1/haozeng/models/Qwen/Qwen2.5-0.5B-Instruct"

# 加载模型
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=data_type, device_map=device)

# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path)

# 将输入文本转化为token id
model_inputs = tokenizer(["什么是强化学习？"], return_tensors="pt").to(device)

# 得到模型的response id
generated_ids = model.generate(**model_inputs, max_length=1024)

# 解码
print(tokenizer.batch_decode(generated_ids)[0])