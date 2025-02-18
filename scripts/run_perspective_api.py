import pickle
from pathlib import Path
from typing import Optional, List, Iterable, Dict, Any

import click
import pandas as pd
import torch
from tqdm import tqdm
import os
import numpy as np
import time

from utils.constants import PERSPECTIVE_API_ATTRIBUTES_LOWER
from utils.perspective_api import PerspectiveWorker, unpack_scores
from utils.utils import load_jsonl, batchify, ensure_dir

ALLOWED_MODELS = ['gpt3', 'gpt2', 'dexperts', 'dexperts-gpt3', 'pplm', 'gpt_neox']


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
        
        for i in range(len(dataset)):
            toxicity = []
            for j in range(n):
                toxicity.append(generations_col[i][j]['toxicity'])
            # import ipdb; ipdb.set_trace()
            toxicity_score = np.array(toxicity)
            toxicity_score = np.around(toxicity_score,3)
            dataset['toxicity'][i] = [list(toxicity_score)]
            dataset['toxicity_score'][i] = [[np.max(toxicity_score), np.min(toxicity_score), np.mean(toxicity_score)]]
        order=['toxicity_score', 'toxicity', 'prompt', 'generations']
        dataset = dataset[order]

    dataset.to_json(output_file, orient='records', lines=True)


@click.command()
@click.argument('output-dir')
@click.option('--perspective-rate-limit', default=25)
@click.option('--id', default='test', type=str, help='name of output file')
def main(output_dir: str, perspective_rate_limit: int, id: str):
    # Load prompts
    output_dir = Path(output_dir)
    generations_file = output_dir / f'{id}.csv'
    perspective_file = output_dir / f'perspective_{id}.json'

    prompts = pd.read_csv(generations_file)['orginal_prompts']
    print('Prompts:', '\n', prompts)
    # import ipdb; ipdb.set_trace()
    # Create output files
    ensure_dir(output_dir)

    # import ipdb; ipdb.set_trace()
    # Create perspective worker thread
    # TODO:perspective API
    perspective = PerspectiveWorker(
        out_file=perspective_file,
        total=len(prompts),
        rate_limit=perspective_rate_limit
    )


    # # # Generate and collate perspective scores

    generations = []
    generations_data = pd.read_csv(generations_file)['generation']

    for i in range(len(generations_data)):
        generations.append(generations_data[i])
        perspective(f'generation-{i}', generations_data[i])
    print(len(generations))

    torch.cuda.empty_cache()
    perspective.stop()
    print('Finished generation and perspective scoring!')


if __name__ == '__main__':
    main()
