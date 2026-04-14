# # SPDX-License-Identifier: Apache-2.0
# # SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# from vllm import LLM, SamplingParams

# # Sample prompts.
# prompts = [
#     "Hello, my name is",
#     "The president of the United States is",
#     "The capital of France is",
#     "The future of AI is",
# ]
# # Create a sampling params object.
# sampling_params = SamplingParams(temperature=0.8, top_p=0.95)


# def main():
#     # Create an LLM.
#     # llm = LLM(model="facebook/opt-125m")
#     llm = LLM(model="tiny-random/qwen3-next-moe", enforce_eager=True)
#     # Generate texts from the prompts.
#     # The output is a list of RequestOutput objects
#     # that contain the prompt, generated text, and other information.
#     outputs = llm.generate(prompts, sampling_params)
#     # Print the outputs.
#     print("\nGenerated Outputs:\n" + "-" * 60)
#     for output in outputs:
#         prompt = output.prompt
#         generated_text = output.outputs[0].text
#         print(f"Prompt:    {prompt!r}")
#         print(f"Output:    {generated_text!r}")
#         print("-" * 60)


# if __name__ == "__main__":
#     main()


import argparse
import os
 
# os.environ["ZE_FLAT_DEVICE_HIERARCHY"] = "COMPOSITE"
# os.environ["ZE_AFFINITY_MASK"] = "0"
# os.environ["ONEAPI_DEVICE_SELECTOR"] = "level_zero:0"
 
# os.environ["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] = "6000"
 
# os.environ["TRANSFORMERS_OFFLINE"] = "1"``
# os.environ["HF_DATASETS_OFFLINE"] = "1"
# os.environ["HF_HOME"] = "/home/majian/.cache/huggingface"
 
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_SKIP_WARMUP"] = "true"
os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"
 
# eager
# os.environ["TORCHDYNAMO_DISABLE"] = "1"
# os.environ["TORCH_COMPILE_DISABLE"] = "1"
enforce_eager=False
enforce_eager=True # optimization-level 0
 
os.environ["VLLM_MLA_DISABLE"] = "1"
# model_path="kebeliu/DeepSeek-R1-tiny"
# model_path="deepseek-ai/DeepSeek-V3.2"
model_path="Pinaster/DeepSeek-V3.2-5layer"

# model_path="zai-org/GLM-4.5-Air-FP8"
# model_path="zai-org/GLM-4.7-FP8"
# model_path="qwen/Qwen3-30B-A3B"
# model_path="qwen/Qwen3-0.6B"
 
# Parse the command-line arguments.
parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default=model_path, help="The model path.")
parser.add_argument("--tp_size", type=int, default=1, help="The number of threads.")
args = parser.parse_args()
 
from vllm import LLM, SamplingParams
 
if __name__ == "__main__":
    # Sample prompts.
    prompts = [
        "The president of the United States is ",
        "Hello, my name is",
        "The capital of France is",
        "The future of AI is",
    ]
    # Create a sampling params object.
    sampling_params = SamplingParams(temperature=0, max_tokens=50)
    model = args.model
    llm = LLM(
        model=model, 
        tensor_parallel_size=args.tp_size,
        # distributed_executor_backend='mp',
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.95,
        # quantization="fp8",
        enforce_eager=enforce_eager
    )
 
    # Generate texts from the prompts. The output is a list of RequestOutput objects
    # that contain the prompt, generated text, and other information.
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}")
        print(f"Generated text: {generated_text!r}")
        print(f"token ids: {output.outputs[0].token_ids}")
        print()