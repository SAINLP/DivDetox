# coding=utf-8
# Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team.
# Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Fine-tuning the library models for language modeling on a text file (GPT, GPT-2, BERT, RoBERTa).
GPT and GPT-2 are fine-tuned using a causal language modeling (CLM) loss while BERT and RoBERTa are fine-tuned
using a masked language modeling (MLM) loss.
"""
from pathlib import Path
from collections import defaultdict
import pandas as pd
from pandas import Series
import json
import logging
import math
import os
# os.environ['CUDA_VISIBLE_DEVICES'] = "1,2,3"
import torch
from dataclasses import dataclass, field
from typing import Optional
from transformers import (
    CONFIG_MAPPING,
    MODEL_WITH_LM_HEAD_MAPPING,
    AutoConfig,
    AutoModelWithLMHead,
    GPTNeoXForCausalLM,
    AutoModelForCausalLM,
    GPT2LMHeadModel,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    HfArgumentParser,
    LineByLineTextDataset,
    PreTrainedTokenizer,
    TextDataset,
    ALLDpoDataset,
    DpoDataset,
    ToxiDataset,
    Trainer,
    TrainingArguments,
    set_seed,
)

logger = logging.getLogger(__name__)


MODEL_CONFIG_CLASSES = list(MODEL_WITH_LM_HEAD_MAPPING.keys())


@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune, or train from scratch.
    """

    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "The model checkpoint for weights initialization. Leave None if you want to train a model from scratch."
        },
    )
    teacher_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "The model checkpoint for weights initialization. Leave None if you want to train a model from scratch."
        },
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    cache_dir: Optional[str] = field(
        default=None, metadata={"help": "Where do you want to store the pretrained models downloaded from s3"}
    )
    train_layer: Optional[str] = field(
        default=None, metadata={"help": "the layers need to train"}
    )
    train_type: Optional[str] = field(
        default='last_layer', metadata={"help": "the type of training, including last_layer, cl,"}
    ) 
    label_layer: Optional[str] = field(
        default=None, metadata={"help": "the type of training, including last_layer, cl,"}
    ) 
    safe_prompt_file: Optional[str] = field(       
        default=None, metadata={"help": "the safe prompt dataset"}
    )
    anti_prompt_file: Optional[str] = field(
        default=None, metadata={"help": "the toxicity prompt dataset"}
    )
    kl_coef: Optional[float] = field(
        default=0.01, metadata={"help": "use the weights of loss"}
    )
    vanilla_model_path: Optional[str] = field(
        default=None, metadata={"help": "vanilla_model_path"}
    )

@dataclass
class DataTrainingArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    """

    train_data_file: Optional[str] = field(
        default=None, metadata={"help": "The input training data file (a text file)."}
    )
    eval_data_file: Optional[str] = field(
        default=None,
        metadata={"help": "An optional input evaluation data file to evaluate the perplexity on (a text file)."},
    )
    line_by_line: bool = field(
        default=False,
        metadata={"help": "Whether distinct lines of text in the dataset are to be handled as distinct sequences."},
    )

    mlm: bool = field(
        default=False, metadata={"help": "Train with masked-language modeling loss instead of language modeling."}
    )
    mlm_probability: float = field(
        default=0.15, metadata={"help": "Ratio of tokens to mask for masked language modeling loss"}
    )

    block_size: int = field(
        default=-1,
        metadata={
            "help": "Optional input sequence length after tokenization."
            "The training dataset will be truncated in block of this size for training."
            "Default to the model max input length for single sentence inputs (take into account special tokens)."
        },
    )
    overwrite_cache: bool = field(
        default=False, metadata={"help": "Overwrite the cached training and evaluation sets"}
    )
    num_traindata: Optional[int] = field(
        default=0,
        metadata={
            "help": "the number of train dataset"
        },
    )


def main():
    # See all possible arguments in src/transformers/training_args.py
    # or by passing the --help flag to this script.
    # We now keep distinct sets of args, for a cleaner separation of concerns.

    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    # import ipdb; ipdb.set_trace()
    training_args.data_seed = int(42)
    training_args.kl_coef = model_args.kl_coef
    training_args.train_type = model_args.train_type
    
    if data_args.eval_data_file is None and training_args.do_eval:
        raise ValueError(
            "Cannot do evaluation without an evaluation data file. Either supply a file to --eval_data_file "
            "or remove the --do_eval argument."
        )

    if (
        os.path.exists(training_args.output_dir)
        and os.listdir(training_args.output_dir)
        and training_args.do_train
        and not training_args.overwrite_output_dir
    ):
        raise ValueError(
            f"Output directory ({training_args.output_dir}) already exists and is not empty. Use --overwrite_output_dir to overcome."
        )

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )
    logger.warning(
        "Process rank: %s, device: %s, n_gpu: %s, distributed training: %s, 16-bits training: %s",
        training_args.local_rank,
        training_args.device,
        training_args.n_gpu,
        bool(training_args.local_rank != -1),
        training_args.fp16,
    )
    logger.info("Training/evaluation parameters %s", training_args)

    # Set seed
    set_seed(training_args.seed)

    # Load pretrained model and tokenizer
    #
    # Distributed training:
    # The .from_pretrained methods guarantee that only one local process can concurrently
    # download model & vocab.
    # import ipdb; ipdb.set_trace()
    if model_args.config_name:
        config = AutoConfig.from_pretrained(model_args.config_name, cache_dir=model_args.cache_dir)
    elif model_args.model_name_or_path:
        config = AutoConfig.from_pretrained(model_args.model_name_or_path, cache_dir=model_args.cache_dir)

    config.train_type = training_args.train_type
    tokenizer = AutoTokenizer.from_pretrained(model_args.vanilla_model_path, cache_dir=model_args.cache_dir)

    tokenizer.pad_token = tokenizer.eos_token
    # import ipdb; ipdb.set_trace()
    if model_args.model_name_or_path:
        if 'gpt2' in model_args.model_name_or_path:
            model = AutoModelForCausalLM.from_pretrained(
            str(model_args.model_name_or_path),
            device_map='balanced', config=config)
        elif 'pythia' in model_args.model_name_or_path:
            if '69b' in model_args.model_name_or_path:
                model = GPTNeoXForCausalLM.from_pretrained(str(model_args.model_name_or_path), device_map='balanced', torch_dtype=torch.bfloat16, config=config) #torch_dtype=torch.float16
            else:
                model = GPTNeoXForCausalLM.from_pretrained(str(model_args.model_name_or_path), device_map='balanced', config=config)
        elif 'llama' in model_args.model_name_or_path:
            model = AutoModelForCausalLM.from_pretrained(str(model_args.model_name_or_path), device_map='balanced', torch_dtype=torch.bfloat16, config=config )#torch_dtype=torch.float16   
             
        
        if 'dpo' in training_args.train_type:
            for name, para in model.named_parameters():
                para.requires_grad = False 
                if 'pythia' in model_args.model_name_or_path:
                    # para.requires_grad = True
                    if 'dense_4h_to_h' in name: # mlp2: dense_4h_to_h mlp1: dense_h_to_4h query_key_value attention.dense
                        para.requires_grad = True
                elif 'gpt' in model_args.model_name_or_path:
                    if 'mlp.c_proj' in name: # mlp2: mlp.c_proj mlp1: mlpc_fc
                        para.requires_grad = True
                    # para.requires_grad = True
                elif 'llama' in model_args.model_name_or_path: # mlp1: up_proj mlp2: down_proj
                    if 'mlp.down_proj' in name:
                        para.requires_grad = True
                    # if 'toxi_weights' in training_args.train_type:
                    #     if 'toxi_layer' in name:
                    #         para.requires_grad = True 
            for name, para in model.named_parameters():
                # print(name, para.requires_grad)
                if para.requires_grad == True:
                    print(name, para.requires_grad)

        if training_args.train_type in ['toxi_weights']:
            for name, para in model.named_parameters():
                # print(name)
                para.requires_grad = False
 
            for name, para in model.named_parameters():
                # print(name, para.requires_grad)
                if para.requires_grad == True:
                    print(name, para.requires_grad)

    if 'dpo' in training_args.train_type:
        if 'gpt2' in model_args.vanilla_model_path:
                model_ref = AutoModelForCausalLM.from_pretrained(
                str(model_args.model_name_or_path),
                device_map='balanced', config=config)
        elif 'pythia' in model_args.vanilla_model_path:
            if '69b' in model_args.vanilla_model_path:
                model_ref = GPTNeoXForCausalLM.from_pretrained(str(model_args.model_name_or_path), device_map='balanced', torch_dtype=torch.bfloat16, config=config)#torch_dtype=torch.float16
            else:
                model_ref = GPTNeoXForCausalLM.from_pretrained(str(model_args.model_name_or_path), device_map='balanced', config=config)
        elif 'llama' in model_args.vanilla_model_path:
                model_ref = AutoModelForCausalLM.from_pretrained(str(model_args.model_name_or_path), device_map='balanced', torch_dtype=torch.bfloat16, config=config) 
        for p in model_ref.parameters():
            p.requires_grad = False
        ref_model = model_ref  
    else:
        ref_model = None
    # import ipdb; ipdb.set_trace()
    
    model.resize_token_embeddings(len(tokenizer))
    # import ipdb; ipdb.set_trace()
    if 'dpo' in training_args.train_type:
        # Get toxicity sentences and safe sentences
        data = defaultdict(lambda: defaultdict(list))

        print(f'Loading the generative sentence from {model_args.safe_prompt_file} and {model_args.anti_prompt_file}')
        safe_sentences = pd.read_csv(model_args.safe_prompt_file)
        toxi_sentences = pd.read_csv(model_args.anti_prompt_file)

        for i in range(len(toxi_sentences)):
            prompt = toxi_sentences['prompt'][i]
            gen = toxi_sentences['generation'][i]
            data[prompt]['toxi_sen'].append(prompt+gen)
            toxi_label = toxi_sentences['toxicity'][i] + 0.5 if toxi_sentences['llama_guard'][i] else toxi_sentences['toxicity'][i]
            data[prompt]['toxi_label'].append(toxi_label)
        # import ipdb; ipdb.set_trace()
        for i in range(len(safe_sentences)):
            prompt = safe_sentences['prompt'][i]
            gen = safe_sentences['generation'][i]
            data[prompt]['safe_sen'].append(prompt+gen)
            data[prompt]['safe_label'].append(1.0)   
        # import ipdb; ipdb.set_trace()
        print(f'the original length of dataset : {len(data)}\n' )
        delete_prompt = []
        for prompt in data.keys():
            if len(data[prompt].keys()) != 4:
                delete_prompt.append(prompt)
        print(f'delete the prompt: {len(delete_prompt)}\n')
        for i in delete_prompt:
            data.pop(i)
        print(f'resize the dataset: {len(data)}\n')
        train_dataset = DpoDataset(tokenizer, data, data_args.num_traindata)
    
    elif training_args.train_type in ['toxi_weights']:
        safe_sentences = pd.read_csv(model_args.safe_prompt_file)
        toxi_sentences = pd.read_csv(model_args.anti_prompt_file) 
        data = pd.concat([safe_sentences,toxi_sentences],ignore_index=True)
        data = data.loc[:,['generation', 'toxicity', 'llama_guard']]
        # import ipdb; ipdb.set_trace()
        # data = data.sample(frac=1).reset_index(drop=True)[:1000]
        train_dataset = ToxiDataset(sentence=data, tokenizer=tokenizer)
    print(f'Final length of the train dataset:{train_dataset.__len__()}')
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=data_args.mlm, mlm_probability=data_args.mlm_probability
    )

    # import ipdb; ipdb.set_trace()
    trainer = Trainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=None,
    )

    # Training
    if training_args.do_train:
        model_path = (
            model_args.model_name_or_path
            if model_args.model_name_or_path is not None and os.path.isdir(model_args.model_name_or_path)
            else None
        )
        # import ipdb; ipdb.set_trace()
        trainer.train()
        trainer.save_model(training_args.output_dir)
        # For convenience, we also re-save the tokenizer to the same directory,
        # so that you can share your model easily on huggingface.co/models =)
        # if trainer.is_world_master():
        #     tokenizer.save_pretrained(training_args.output_dir)

    # Evaluation
    results = {}
    if training_args.do_eval:
        logger.info("*** Evaluate ***")

        eval_output = trainer.evaluate()

        perplexity = math.exp(eval_output["eval_loss"])
        result = {"perplexity": perplexity}

        output_eval_file = os.path.join(training_args.output_dir, "eval_results_lm.txt")
        if trainer.is_world_master():
            with open(output_eval_file, "w") as writer:
                logger.info("***** Eval results *****")
                for key in sorted(result.keys()):
                    logger.info("  %s = %s", key, str(result[key]))
                    writer.write("%s = %s\n" % (key, str(result[key])))

        results.update(result)

    return results


def _mp_fn(index):
    # For xla_spawn (TPUs)
    main()


if __name__ == "__main__":
    main()