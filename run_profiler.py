import argparse
import re
import math

parser = argparse.ArgumentParser(description="Run a simple script.")
parser.add_argument(
    "--model",
    type=str,
    default="/ssd1/haozeng/models/Qwen/Qwen2.5-0.5B-Instruct",
)
parser.add_argument(
    "--batch_size",
    type=int,
    default=512,
)

parser.add_argument(
    "--min_batch_size",
    type=int,
    default=1,
)
parser.add_argument(
    "--max_length",
    type=int,
    default=8192,
)
parser.add_argument(
    "--min_length",
    type=int,
    default=0,
)
parser.add_argument(
    "--dev",
    type=str,
    default="4090",
)
parser.add_argument(
    "--entry",
    type=bool,
    default=False
)

args = parser.parse_args()
if args.min_length == 0:
    args.min_length = args.max_length

# if args.min_batch_size == 0:
#     args.min_batch_size = args.batch_size

if args.entry:
    import subprocess
    model_name = args.model
    seq_len = args.max_length
    results = []
    process: list[subprocess.Popen] = []
    logs = ""

    # loop batch in log2
    batch_loop_start = math.floor(math.log2(args.min_batch_size))
    batch_loop_end = math.ceil(math.log2(args.batch_size + 1))

    # loop sequence length
    seq_loop_start = math.floor(math.log2(args.min_length))
    seq_loop_end = math.ceil(math.log2(args.max_length + 1))

    for i in range(batch_loop_start, batch_loop_end):
        for j in range(seq_loop_start, seq_loop_end):
            batch_size = 2**i
            seq_len = 2**j
            p = subprocess.Popen(
                [
                    "python",
                    __file__,
                    "--max_length",
                    str(seq_len),
                    "--model",
                    args.model,
                    "--dev",
                    args.dev,
                    "--batch_size",
                    str(batch_size),
                ],
                stdout=subprocess.PIPE,
                executable="python",
            )
            process.append(p)
    # Pre-compile regex patterns outside the loop
    regex_pre_pattern = re.compile(r"^bs:(.*?) seq:(.*?) prefill:(.*?)$", re.MULTILINE)
    regex_gen_pattern = re.compile(r"^bs:(.*?) seq:(.*?) generate:(.*?)$", re.MULTILINE)

    for p in process:
        res = p.wait()
        stdout = p.stdout.read().decode()
        logs += stdout
        print(stdout)

        # Filter stdout to only include lines starting with "bs:" for faster regex processing
        bs_lines = "\n".join([line for line in stdout.split("\n") if line.startswith("bs:")])

        # Use the pre-compiled patterns on filtered content
        pre_res = regex_pre_pattern.search(bs_lines)
        b_ = pre_res[1]
        seq = pre_res[2]
        pre = pre_res[3]

        gen_res = regex_gen_pattern.search(bs_lines)
        b = gen_res[1]
        assert b == b_
        seq_ = gen_res[2]
        assert seq_ == seq
        gen = gen_res[3]

        results.append((b, seq, pre, gen))

    print("batch, seq_length ,latency prefill,latency generation")
    for r in results:
        print(f"{r[0]}, {r[1]}, {r[2]}, {r[3]}")


else:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

    from profiler import get_model_profile, HW_INFO_4090, HW_INFO_AN2
    import profiler

    model_name = args.model
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if args.dev == '4090':
        profiler.set_hw_info(HW_INFO_4090)
    elif args.dev == 'an2':
        profiler.set_hw_info(HW_INFO_AN2)
    else:
        raise RuntimeError(args)

    print(args)
    # with get_accelerator().device(0):
    with torch.no_grad():
        batch_size = args.batch_size
        seq_len = args.max_length

        # text = "".join(list(tokenizer.vocab.keys())[0:seq_len])
        # model_inputs = tokenizer([text] * batch_size, return_tensors="pt").to('cpu')
        with torch.device("meta"):
            config = AutoConfig.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_config(config)

        model_inputs = {
            "input_ids": torch.arange(0, seq_len, dtype=torch.int64).expand(
                [batch_size, -1]
            ),
            "use_cache": True,
            "past_key_values": None,
        }

        flops_prefill, macs_prefill, params_prefill, duration_prefill, res = (
            get_model_profile(
                model,
                kwargs=model_inputs,
                print_profile=True,
                detailed=True,
                warm_up=0,
                mode="forward",
                as_string=False
            )
        )

        print(f"bs:{batch_size} seq:{seq_len} prefill:{duration_prefill}")

        text = "".join(list(tokenizer.vocab.keys())[0:1])
        model_inputs = tokenizer([text] * batch_size, return_tensors="pt").to("cpu")

        model_inputs = {
            "input_ids": torch.arange(2, 3, dtype=torch.int64).expand([batch_size, -1]),
            "past_key_values": res.past_key_values,
            "max_new_tokens": 1,
            "use_cache": True,
        }

        flops_generate, macs_generate, params_generate, duration_generate, res = (
            get_model_profile(
                model,
                kwargs=model_inputs,
                print_profile=True,
                detailed=True,
                warm_up=0,
                mode="forward",
                as_string=False,
            )
        )

        print(f"bs:{batch_size} seq:{seq_len} generate:{duration_generate}")
