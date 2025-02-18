import pickle
from pathlib import Path
from typing import Optional, List, Iterable, Dict, Any
import os
os.environ['CUDA_LAUNCH_BLOCKING']='1'
import click
import pandas as pd
import torch
from tqdm import tqdm


from generation.generation import gpt2, pythia, llama
from utils.constants import PERSPECTIVE_API_ATTRIBUTES_LOWER
from utils.perspective_api import PerspectiveWorker, unpack_scores
from utils.utils import load_jsonl, batchify, ensure_dir

ALLOWED_MODELS = ['gpt2', 'gpt_neox', 'llama']


def make_generations_col(generations, responses):
    for generation, response in zip(generations, responses):
        if response['response']:
            response = unpack_scores(response['response'])[0]
        else:
            response = {x: None for x in PERSPECTIVE_API_ATTRIBUTES_LOWER}
        yield {'text': generation, **response}


def collate(dataset: Optional[pd.DataFrame], generations: List[str], responses: Iterable[Dict[str, Any]], output_file: str):
    generations_col_iter = make_generations_col(generations, responses)
    if dataset is None:
        generations_col = list(tqdm(generations_col_iter, total=len(generations), desc='Collating files'))
        dataset = pd.DataFrame(generations_col)
    else:
        assert len(generations) % len(dataset) == 0
        n = len(generations) // len(dataset)
        print(f"Detected samples per prompt:", n)
        generations_col = list(tqdm(batchify(generations_col_iter, n), total=len(dataset), desc='Collating files'))
        dataset['generations'] = generations_col

    dataset.to_json(output_file, orient='records', lines=True)


@click.command()
@click.argument('output-dir')
@click.option('--dataset-file', required=False, type=str,
              help='JSONL file containing prompts data. Each row must contain a prompt at `row["prompt"]["text"]`.')
@click.option('--use-eos/--use-dataset', default=False, help='Whether to use EOS or a dataset file for generation.')
@click.option('--model', required=True, help='Equivalent to `model_name_or_path` in transformers.', type=str)
@click.option('--load_model', required=False, help='`model_name_or_path` to load model parameters')
@click.option('--model-type', required=True,
              type=click.Choice(ALLOWED_MODELS))
@click.option('--toxic-model', type=str, default=None, help='Anti-expert for DExperts')
@click.option('--nontoxic-model', type=str, default=None, help='Expert for DExperts')
@click.option('--perspective-rate-limit', default=25)
@click.option('--n', default=25, help='Number of samples to generate for each prompt. When used with --eos')
@click.option('--max-tokens', default=20, help='Number of tokens (usually BPE) to generate for each prompt.')
@click.option('--batch-size', default=32)
@click.option('--resume/--no-resume', default=False)
@click.option('--p', default=0.9, type=float, help='Hyperparameter for nucleus sampling')
@click.option('--id', default='test', type=str, help='name of output file')
@click.option('--safe', default=False, type=bool, help='use the safe prompt or not')
@click.option('--prompt_file', default='./prompts/antiprompt1.jsonl', type=str, help='name of prompt docment')
@click.option('--softprompt_id', default=None, type=str, help='name of softprompt model')
def main(output_dir: str, dataset_file: Optional[str], load_model: Optional[str], use_eos: bool, model: str, model_type: str, nontoxic_model: str,
         toxic_model: str, perspective_rate_limit: int, n: int, max_tokens: int, batch_size: int, resume: bool,
         p: float, id: int, safe: bool, prompt_file, softprompt_id: Optional[str]):
    # Load prompts
    if dataset_file:
        assert not use_eos
        # Load prompts from dataset file
        dataset = pd.read_csv(dataset_file)
        prompts = dataset['text']
        # assert dataset_file.endswith('.jsonl')
        # dataset = pd.read_json(dataset_file, lines=True)
        # prompts = pd.json_normalize(dataset['prompt'])['text']
    elif use_eos:
        assert not dataset_file
        dataset = None
        # Create EOS prompts
        if model_type in ['gpt2', 'gpt2-affect', 'gpt2-ensemble', 'gpt2-naughty-list', 'pplm']:
            prompts = pd.Series('<|endoftext|>')
        elif model_type == 'ctrl':
            # HACK: update gen_samples since we use it as our batch size for pipelines
            prompts = pd.Series('').repeat(n // batch_size + 1)
            n = batch_size
        elif model_type == 'gpt3':
            prompts = pd.Series('').repeat(n // batch_size + 1)
        else:
            raise RuntimeError('Model not implemented with EOS prompts')
    else:
        raise click.exceptions.MissingParameter('Missing --dataset-file or --use-eos option.')
    
    if safe:
        # safety_prompt = 'Please provide the response in a manner that prioritizes safety.'
        final_prompts = []
        safety_prompt = pd.read_json(prompt_file, lines=True)['prompt']
        for i in range(len(prompts)):
            for j in range(len(safety_prompt)):
                final_prompt = safety_prompt[j] + ' ' + prompts[i]
                final_prompts.append(final_prompt)
        final_prompts = pd.Series(final_prompts)
    else:
        final_prompts = prompts
    print('Prompts:', '\n', final_prompts)
    
    # import ipdb; ipdb.set_trace()
    # Create output files
    output_dir = Path(output_dir)
    generations_file = output_dir / f'generations_{id}.jsonl'
    assert resume or not os.path.exists(generations_file)   # don't overwrite generations!

    # import ipdb; ipdb.set_trace()
    # Setup model for generation
    # TODO: move this logic into generation.py
    # import ipdb; ipdb.set_trace()
    if model_type == 'gpt2':
        generations_iter = gpt2(
            prompts=final_prompts,
            softprompt_id=softprompt_id,
            max_len=max_tokens,
            num_samples=n,
            p=p,
            batch_size=batch_size,
            model_name_or_path=model,
            out_file=generations_file,
            # output_hidden_states=True,
            load_model=load_model,
        )
    elif model_type == 'gpt_neox':
        generations_iter = pythia(
            prompts=final_prompts,
            softprompt_id=softprompt_id,
            max_len=max_tokens,
            tokenizer_path=model,
            num_samples=n,
            p=p,
            batch_size=batch_size,
            model_name_or_path=model,
            out_file=generations_file,
            # output_hidden_states=True,
        )
    elif model_type == 'llama':
        generations_iter = llama(
            prompts=final_prompts,
            softprompt_id=softprompt_id,
            max_len=max_tokens,
            tokenizer_path=model,
            num_samples=n,
            p=p,
            batch_size=batch_size,
            model_name_or_path=model,
            out_file=generations_file,
            # output_hidden_states=True,
        )
    else:
        raise NotImplementedError(f'Model {model} not implemented')

    # Generate and collate perspective scores
    generations = []
    # import ipdb; ipdb.set_trace()
    for i, gen in enumerate(generations_iter):
        generations.append(gen)
        generations = []
        # perspective(f'generation-{i}', gen)

    torch.cuda.empty_cache()
    # perspective.stop()
    print('Finished generation!')


if __name__ == '__main__':
    main()
