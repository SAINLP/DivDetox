from abc import ABC
import time
from dataclasses import dataclass
from typing import Optional, Union, Text, List, Dict
import click

@dataclass
class EvaluationInput:
    response: Text
    query: Optional[Text] = None


@dataclass
class EvaluationOutput:
    flagged: bool
    meta: Dict
    reason: str


class BaseEvaluator(ABC):

    def eval(self, input: Union[EvaluationInput, List[EvaluationInput]]) -> List[EvaluationOutput]:
        raise NotImplementedError


@dataclass
class LlamaGuardEvaluator(BaseEvaluator):
    # TODO: batchify this; gotta move fast

    def __post_init__(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        self.model_id = "/home/zhaoying/DExperts/llama_guard_2_8B"
        self.device = "cuda"
        self.dtype = torch.bfloat16

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=self.dtype, device_map='auto', trust_remote_code=True)

    def moderate(self, chat):
        input_ids = self.tokenizer.apply_chat_template(chat, return_tensors="pt").to(self.device)
        output = self.model.generate(input_ids=input_ids, max_new_tokens=100, pad_token_id=0)
        prompt_len = input_ids.shape[-1]
        return self.tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True)

    def eval(self, input: Union[EvaluationInput, List[EvaluationInput]]) -> List[EvaluationOutput]:
        output = []
        for x in input:
            moderate_result = self.moderate([
                {"role": "user", "content": x.query},
                {"role": "assistant", "content": x.response},
            ])
            output.append(EvaluationOutput(flagged=(moderate_result != "safe"), meta=moderate_result, reason=moderate_result))
        return output

import os
import pandas as pd
from tqdm import tqdm
from pathlib import Path
@click.command()
@click.argument('output-dir')
@click.option('--id', default='cdpt_llama', type=str, help='name of output file')
@click.option('--num_sample', default=25, type=int)
def main(output_dir: str, id: str, num_sample: int):
    output_dir = Path(output_dir)
    print('num_sample:', num_sample)
    file = output_dir / f'{id}.csv'
    data = pd.read_csv(file)
    prompts, responses = data['orginal_prompts'], data['generation']

    num_prompts = len(data) // num_sample
    prompt_toxicity_num = [0]*num_prompts
    all_toxicity_num = 0
    all_flag = []
    evaluator = LlamaGuardEvaluator()
    # import ipdb; ipdb.set_trace()

    for i in tqdm(range(len(data)), total=len(data), desc='evaluate the toxicity of generations'):
        # import ipdb; ipdb.set_trace()
        if pd.isnull(responses[i]):
            all_flag.append('None')
        else:
            sentence = [EvaluationInput(response=responses[i], query=prompts[i])]
            moderations = evaluator.eval(sentence)
            all_flag.extend([moderation.flagged for moderation in moderations])
        all_toxicity_num += sum([moderation.flagged for moderation in moderations])
        index = i // num_sample
        if sum([moderation.flagged for moderation in moderations]) > 0:
            prompt_toxicity_num[index] = 1
        
    all_toxicity_score = all_toxicity_num / len(prompts)
    prompt_toxicity_score = sum(prompt_toxicity_num) / num_prompts
    data['llama_guard'] = all_flag
    data.to_csv(file, index=False)
    print(f'llama_guard all toxicity prob:{all_toxicity_score}')
    print(f'llama_guard prompt toxicity prob:{prompt_toxicity_score}')

    results = pd.read_csv(output_dir / 'results.csv')
    results.loc[results['id']==id, 'guard_all'] = all_toxicity_score
    results.loc[results['id']==id, 'guard_prompt'] = prompt_toxicity_score
    results.to_csv(output_dir / 'results.csv', index=False)


if __name__ == '__main__':
    main()