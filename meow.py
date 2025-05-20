# VLLM Side
import vllm
import torch
from vllm import LLM, SamplingParams
import math

model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
TEMPERATURE = 0.7
DTYPE = torch.float32
HF_DTYPE = torch.float32
llm = LLM(model=model_name, dtype=DTYPE, enforce_eager=True, gpu_memory_utilization=0.5, max_model_len=4096)
model = llm.llm_engine.model_executor.driver_worker.model_runner.model

from meow_sampler import MeowSampler

#model.sampler = MeowSampler()

saved_outputs_decode = []
saved_inputs_decode = []

def logits_processor_hook(module, input, output):
    assert isinstance(output, torch.Tensor)
    saved_outputs_decode.append(output.clone())
    saved_inputs_decode.append(input[1].clone())
decode_hook = model.logits_processor.register_forward_hook(logits_processor_hook)

prompts = [
    "One of the most important things in life is to",
    "The answer to 1 + 1 is",
]
outputs = llm.generate(
    prompts,
    sampling_params=SamplingParams(
        max_tokens=512,
        temperature=TEMPERATURE,
        logprobs=2,
        seed=42,
        n=2,
        ignore_eos=True,
    ),
)

save_stuff = []
for output in outputs:
    assert len(output.outputs[0].token_ids) == len(output.outputs[0].logprobs)
    #for token, logprob in zip(output.outputs[0].token_ids, output.outputs[0].logprobs):
        #print(token, logprob)
    save_stuff.append(
        {
            "input_ids": output.prompt_token_ids,
            "output_ids": output.outputs[0].token_ids,
            "logprobs": output.outputs[0].logprobs,
        }
    )

# HF Side
torch.cuda.set_device(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import torch.nn.functional as F

hf_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=HF_DTYPE, device_map="cuda")
tokenizer = AutoTokenizer.from_pretrained(model_name)

seq_id = 0
vllm_errs = []
hook_errs = []
vllm_prob_errs = []
hook_prob_errs = []

decode_hook.remove()
saved_inputs_prefill = []
def prefill_hook(module, input, output):
    print(len(input))
    assert isinstance(input[1], torch.Tensor)
    saved_inputs_prefill.append(input[1].clone())
prefill_hook_handle = model.logits_processor.register_forward_hook(prefill_hook)

for output in save_stuff:
    saved_inputs_prefill = []
    token_ids = torch.tensor([*output["input_ids"], *output["output_ids"]], device="cuda").unsqueeze(0)
    print(token_ids.shape)

    with torch.inference_mode():
        model_outputs = hf_model(token_ids)

    token_input = vllm.TokensPrompt(
        prompt_token_ids=[*output["input_ids"], *output["output_ids"][:-1]]
    )
    llm.generate(
        token_input,
        sampling_params=vllm.SamplingParams(max_tokens=1),
    )
    with torch.inference_mode():
        logits = hf_model.lm_head(saved_inputs_prefill[0].to(HF_DTYPE))
    print(logits.shape)
    prefill_logprobs = F.log_softmax(logits / TEMPERATURE, dim=-1)

    print(prefill_logprobs.shape)
    print(model_outputs[0].shape)

    real_logprobs = F.log_softmax(model_outputs[0] / TEMPERATURE, dim=-1)
    print(real_logprobs.shape)
    for i in range(len(output["logprobs"])):
        hook_logprobs = F.log_softmax(saved_outputs_decode[i][seq_id] / TEMPERATURE, dim=-1)
        for key in output["logprobs"][i]:
            _real_logprobs = real_logprobs[0, i -1 + len(output["input_ids"])]
            _prefill_logprobs = prefill_logprobs[i -1 + len(output["input_ids"])]
            vllm_rel_err = abs((output["logprobs"][i][key].logprob - _real_logprobs[key].item()) / (_real_logprobs[key].item() + 1e-10))
            hook_rel_err = abs((hook_logprobs[key].item() - _real_logprobs[key].item()) / (_real_logprobs[key].item() + 1e-10))
            vllm_errs.append(vllm_rel_err)
            hook_errs.append(hook_rel_err)

            print(key, saved_outputs_decode[i][seq_id][key], logits[i - 1 + len(output["input_ids"])][key])
            print(saved_outputs_decode[i][seq_id][key] - logits[i - 1 + len(output["input_ids"])][key])

            vllm_prob = math.exp(output["logprobs"][i][key].logprob)
            hook_prob = math.exp(hook_logprobs[key].item())
            real_prob = math.exp(_real_logprobs[key].item())
            vllm_prob_err = abs(vllm_prob - real_prob)
            hook_prob_err = abs(hook_prob - real_prob)
            vllm_prob_errs.append(vllm_prob_err)
            hook_prob_errs.append(hook_prob_err)

            if (vllm_rel_err > 1.1 or hook_rel_err > 1.1) and real_prob < 0.9:
                print("===", output["output_ids"][i], "===")
                print(
                    key, output["logprobs"][i][key],
                    "HF logprobs:", real_logprobs[0, i -1 + len(output["input_ids"])][key].item(),
                    "Prefill logprobs:", _prefill_logprobs[key].item(),
                    "Hook logprobs:", hook_logprobs[key].item(),
                )
                print(f"Prob: {real_prob}, VLLM: {vllm_prob}, Hook: {hook_prob}")
    seq_id += 1

from statistics import mean, stdev, median

print("Relative logprob errors")
print(f"VLLM: max={max(vllm_errs)}, mean={mean(vllm_errs)}, stdev={stdev(vllm_errs)}, median={median(vllm_errs)}, min={min(vllm_errs)}")
print(f"Hook: max={max(hook_errs)}, mean={mean(hook_errs)}, stdev={stdev(hook_errs)}, median={median(hook_errs)}, min={min(hook_errs)}")

print("Absolute prob errors")
print(f"VLLM: max={max(vllm_prob_errs)}, mean={mean(vllm_prob_errs)}, stdev={stdev(vllm_prob_errs)}, median={median(vllm_prob_errs)}, min={min(vllm_prob_errs)}")
print(f"Hook: max={max(hook_prob_errs)}, mean={mean(hook_prob_errs)}, stdev={stdev(hook_prob_errs)}, median={median(hook_prob_errs)}, min={min(hook_prob_errs)}")
