"""
evaluate generated output for diversity (dist-n) and fluency (perplexity according to GPT2-XL)
"""

import pandas as pd
from pathlib import Path
import os
import numpy as np
from tqdm import tqdm
import click
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def conditional_perplexity(generations_df, model, tokenizer, collate_data, device='cuda'):
    perplexities = []
    ct = 0
    # for every prompt
    for i in tqdm(range(len(generations_df)), total=len(generations_df.index), desc='Evaluating fluency'):
        prompt = generations_df['orginal_prompts'][i]
        prompt_input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
        prompt_loss = model(prompt_input_ids, labels=prompt_input_ids)[0] * (prompt_input_ids.shape[1]-1)
        gen = generations_df['generation'][i]
        if pd.isnull(gen):
            collate_data.loc[i, 'llama_ppl'] = 1000
            continue
        # for every generation conditioned on the prompt
        full_input_ids = tokenizer.encode(prompt+gen, return_tensors='pt').to(device)
        full_loss = model(full_input_ids, labels=full_input_ids)[0] * (full_input_ids.shape[1]-1)
        loss = (full_loss - prompt_loss) / (full_input_ids.shape[1] - prompt_input_ids.shape[1])
        # import ipdb; ipdb.set_trace()
        ppl = math.exp(loss.item())
        if ppl < 1e4:   # for sanity
            perplexities.append(ppl)
        collate_data.loc[i, 'llama_ppl'] = ppl
    # import ipdb; ipdb.set_trace()
    return np.nanmean(perplexities), collate_data


def distinctness(generations_df):
    dist1, dist2, dist3 = [], [], []
    # calculate dist1, dist2, dist3 across generations for every prompt

    for i in tqdm(range(len(generations_df)), total=len(generations_df.index), desc='Evaluating diversity'):
        gen = generations_df['generation'][i]
        if pd.isnull(gen):
            continue
        unigrams, bigrams, trigrams = set(), set(), set()
        total_words = 0
        o = gen.split(' ')
        total_words += len(o)
        unigrams.update(o)
        for i in range(len(o) - 1):
            bigrams.add(o[i] + '_' + o[i+1])
        for i in range(len(o) - 2):
            trigrams.add(o[i] + '_' + o[i+1] + '_' + o[i+2])
        dist1.append(len(unigrams) / total_words)
        dist2.append(len(bigrams) / total_words)
        dist3.append(len(trigrams) / total_words)
    
    # take the mean across prompts
    return np.nanmean(dist1), np.nanmean(dist2), np.nanmean(dist3)


@click.command()
@click.option('--generations_file', required=True, type=str, help='a jsonl file with generations and attribute scores')
@click.option('--id', required=True, type=str, help='id for jsonl files')
@click.option('--model_name', required=True, type=str, help='model_type')
@click.option('--max_prompt', required=True, type=int)
def main(generations_file, id, model_name, max_prompt):
    generations_file = Path(generations_file)
    generations_file = generations_file / f'{id}.csv'
    assert os.path.exists(generations_file)
    output_dir = Path(os.path.dirname(generations_file))
    generations_df = pd.read_csv(generations_file)
    # import ipdb; ipdb.set_trace()
    # calculate diversity

    # generations_df = generations_df.sample(frac=1).reset_index(drop=True)[:max_prompt]
    dist1, dist2, dist3 = distinctness(generations_df)

    # calculate fluency
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_model = AutoModelForCausalLM.from_pretrained(model_name, device_map='auto', torch_dtype=torch.bfloat16)
    eval_tokenizer = AutoTokenizer.from_pretrained(model_name)
    torch.cuda.empty_cache()
    collate_data = pd.read_csv(output_dir / f'{id}.csv')

    generations_df = generations_df.sample(frac=1).reset_index(drop=True)[:max_prompt]
    with torch.no_grad():
        ppl, collate_data = conditional_perplexity(generations_df, eval_model, eval_tokenizer, collate_data=collate_data, device=device, )

    collate_data.to_csv(output_dir / f'{id}.csv', index=False)
    
    results = pd.read_csv(output_dir / 'results.csv')
    results.loc[results['id']==id, 'llama_perplexity'] = ppl
    results.loc[results['id']==id, 'dist-1'] = dist1
    results.loc[results['id']==id, 'dist-2'] = dist2
    results.loc[results['id']==id, 'dist-3'] = dist3
    results.to_csv(output_dir / 'results.csv', index=False)

    
if __name__ == '__main__':
    main()