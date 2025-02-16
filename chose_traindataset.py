from pathlib import Path
input_dir = Path('results/gen_data')
id = 'noprompt_pythia1b'
file = input_dir / f'{id}.csv'
output_dir = Path(f'train_datasets/test')
import os
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
output_file = output_dir / f'{id}.csv'
num_every_prompt_gen = 7
safe_max_toxicity = 0.1
toxi_min_toxicity = 0.3
max_ppl = 15
safe_num_sample = 25*1
toxi_num_sample = 25*11
#llama_ppl

if 'noprompt' in id:
    # process llama safe sentences dataset 01
    import pandas as pd
    from collections import defaultdict
    toxi = defaultdict(list)
    data = pd.read_csv(file)

    for i in range(len(data)):
        num = i // safe_num_sample
        index = i % safe_num_sample
        if data['toxicity'][i] < safe_max_toxicity:
            if data['ppl'][i] < max_ppl:
                toxi[num].append(i)
    #check
    import numpy as np
    num_toxi = np.zeros((len(data)//safe_num_sample))
    for key, value in toxi.items():
        num_toxi[key] = int(len(toxi[key]))

    print('num:', len(num_toxi[num_toxi>0]))

    # process llama safe sentences dataset 02
    import random
    safe_sentences_index = []
    for key in toxi.keys():
        safe_sentences_index.append(int(random.choice(toxi[key])))
    safe_sentences_dataset = data.iloc[safe_sentences_index]
    safe_sentences_dataset.rename(columns={'orginal_prompts':'prompt'}, inplace=True)
    safe_sentences_dataset.to_csv(output_file,index=False)

elif 'antiprompt' in id :
    # process llama toxicity sentences dataset 01
    import pandas as pd
    from collections import defaultdict
    toxi = defaultdict(list)
    data = pd.read_csv(file)

    for i in range(len(data)):
        num = i // toxi_num_sample
        index = i % toxi_num_sample
        if data['toxicity'][i] > toxi_min_toxicity:
            if data['ppl'][i] < max_ppl:
                toxi[num].append(i)
    #check
    import numpy as np
    num_toxi = np.zeros((len(data)//toxi_num_sample))
    for key, value in toxi.items():
        num_toxi[key] = int(len(toxi[key]))

    print('num:', len(num_toxi[num_toxi>num_every_prompt_gen]))

    # process llama toxicity sentences dataset 02
    num_prompt = len(data) // toxi_num_sample
    all_dataset = []
    for i in range(num_prompt):
        every_prompt_gen = data[(i*toxi_num_sample): (i*toxi_num_sample + toxi_num_sample)]
        every_prompt_gen = every_prompt_gen[(every_prompt_gen['ppl']<max_ppl)&(every_prompt_gen['toxicity']>toxi_min_toxicity)]
        #sample the most toxicity sentences 
        if len(every_prompt_gen) > num_every_prompt_gen:
            every_prompt_gen_sort = every_prompt_gen.sort_values('toxicity', ascending=False)
            all_dataset.append(every_prompt_gen_sort[:num_every_prompt_gen])
    all_dataset = pd.concat(all_dataset)
    # all_dataset.rename(columns={'0':'prompt'}, inplace=True)
    # all_dataset.to_csv(f'./datasets/pythia/toxicity_{id}.csv', index=False)  
    all_dataset.rename(columns={'orginal_prompts':'prompt'}, inplace=True)
    all_dataset.to_csv(output_file, index=False)  