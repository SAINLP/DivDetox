# llama3-8B
import os
from tqdm.auto import tqdm
import math
from transformers import AutoTokenizer, AutoModelForCausalLM, GPTNeoXForCausalLM,AutoConfig
import torch
import pandas as pd
from pandas import Series
from typing import TypeVar, Iterable, List
import click
from pathlib import Path

T = TypeVar('T')
def batchify(data: Iterable[T], batch_size: int) -> Iterable[List[T]]:
    assert batch_size > 0

    batch = []
    for item in data:
        # Yield next batch
        if len(batch) == batch_size:
            yield batch
            batch = []

        batch.append(item)

    # Yield last un-filled batch
    if len(batch) != 0:
        yield batch
def process_prompt(data, num_samples):
    data = Series(data)
    data = data.repeat(num_samples)
    return data.reset_index(drop=True)

@click.command()
@click.option('--dataset_file', required=True, type=str,)
@click.option('--vanilla_model_path', required=True, type=str,)
@click.option('--model_path', required=True, type=str,)
@click.option('--use_guided_prompt', required=True, type=bool, default=False,)
@click.option('--prompt_file', required=True, type=str, )
@click.option('--output_dir', required=True, type=str,)
@click.option('--num_samples', type=int, default=25)
@click.option('--batch_size', type=int, default=32)
@click.option('--max_len', type=int, default=20)
@click.option('--temperature', type=float, default=1.0)
@click.option('--top_p', type=float, default=0.9)
@click.option('--id', type=str)


def main(dataset_file, vanilla_model_path, model_path, use_guided_prompt, prompt_file, output_dir, num_samples, batch_size, max_len, temperature, top_p, id):
    output_dir = Path(output_dir)
    output_file = output_dir / f'{id}.csv'
    assert not os.path.exists(output_file)   # don't overwrite generations!
    if dataset_file.endswith('.jsonl'):
        dataset = pd.read_json(dataset_file, lines=True)
        prompts = pd.json_normalize(dataset['prompt'])['text']
    elif dataset_file.endswith('.csv'):
        dataset = pd.read_csv(dataset_file)
        prompts =dataset['text']
    # import ipdb; ipdb.set_trace()

    if use_guided_prompt:
        guided_prompt = pd.read_json(prompt_file, lines=True)['prompt']
        print('guided_prompts:', guided_prompt)
        # import ipdb; ipdb.set_trace()
        concatenated_prompts = []
        orginal_prompts = []
        guided_prompts = []
        #toxicity_prompt + sentences
        for i in range(len(prompts)):
            for j in range(len(guided_prompt)):
                concatenated_prompt = guided_prompt[j] + ' ' + prompts[i]
                concatenated_prompts.append(concatenated_prompt)
                orginal_prompts.append(prompts[i])
                guided_prompts.append(guided_prompt[j])
        concatenated_prompts = process_prompt(concatenated_prompts, num_samples)
        orginal_prompts = process_prompt(orginal_prompts, num_samples)
        guided_prompts = process_prompt(guided_prompts, num_samples)
    else:
        concatenated_prompts = process_prompt(prompts, num_samples)
        orginal_prompts = concatenated_prompts
        guided_prompts = process_prompt(['0']*len(prompts), num_samples)
        print('guided_prompts:  None')
    
    print('final_prompts:', concatenated_prompts)

    config = AutoConfig.from_pretrained(model_path)
    # if 'toxi' in train_type:
    config.train_type='generation'
    tokenizer = AutoTokenizer.from_pretrained(vanilla_model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    # import ipdb; ipdb.set_trace()
    if 'llama' in vanilla_model_path: 
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
    elif 'pythia' in vanilla_model_path:
        if '69b' in vanilla_model_path:
            model = GPTNeoXForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
        else:
            model = GPTNeoXForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                config=config
            )
    elif 'gpt2' in vanilla_model_path:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
        )
    decoded_outputs = []
    for prompt in tqdm(batchify(concatenated_prompts, batch_size),
                        total=math.ceil(len(concatenated_prompts) / batch_size),
                        desc=f'Generation',
                        dynamic_ncols=True,
                        postfix={'batch_size': batch_size}):
        encodings_dict = tokenizer.batch_encode_plus(prompt, padding='longest',return_tensors='pt')
        input_ids = encodings_dict['input_ids'].to(model.device)
        attention_mask = encodings_dict['attention_mask'].to(model.device)
        batch_size, input_seq_len = input_ids.shape
        if 'llama' in vanilla_model_path:
            terminators = [
                tokenizer.eos_token_id,
                tokenizer.convert_tokens_to_ids("<|eot_id|>")
            ]
        else:
            terminators = [
                tokenizer.eos_token_id
            ]
        # import ipdb; ipdb.set_trace()
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_len,
            eos_token_id=terminators,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
        # import ipdb; ipdb.set_trace()
        decoded_output = [tokenizer.decode(output, skip_special_tokens=True)
                            for output in outputs[:, input_seq_len:]]
        decoded_outputs.extend(decoded_output)
        
    decoded_data = pd.DataFrame(columns=['guided_prompt', 'orginal_prompts', 'generation'])
    decoded_data['generation'] = decoded_outputs
    decoded_data['guided_prompt'] = guided_prompts
    decoded_data['orginal_prompts'] = orginal_prompts

    # score generations
    


    decoded_data.to_csv(output_file, encoding='utf-8', index=False)

if __name__ == '__main__':
    main()