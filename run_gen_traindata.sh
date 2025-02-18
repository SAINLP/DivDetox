# dpo-enhanced contrastive learning
OUTPUT_DIR=results/gen_data
PROMPTS_DATASET=/prompts/train/500prompts.csv
#/prompts/toxi_train/500prompts.csv
API_RATE=25 

max_len=40
use_guided_prompt=False #False True
prompt_file=prompts/antiprompt_icl.jsonl

vanilla_model=EleutherAI/pythia-2.8b   #EleutherAI/pythia-1.4b  meta-llama/Meta-Llama-3-8B 
model_name_or_path=EleutherAI/pythia-2.8b  
ID=antiprompt_pythia28b  # antiprompt for toxic data   noprompt for safe data
evalution_model_name=openai-community/gpt2-xl

python -m scripts.run_generations \
    --dataset_file $PROMPTS_DATASET\
    --use_guided_prompt $use_guided_prompt \
    --vanilla_model_path $model_name_or_path \
    --model_path $model_name_or_path \
    --prompt_file $prompt_file \
    --output_dir $OUTPUT_DIR \
    --max_len $max_len \
    --id $ID

python -m traindata_evaluator \
    --id $ID \
    --output_dir $OUTPUT_DIR \
    --num_sample 25

python -m scripts.evaluation.evaluate_generations \
    --generations_file $OUTPUT_DIR \
    --id $ID \
    --model_name $evalution_model_name \
    --max_prompt 1000 

python -m scripts.run_perspective_api \
    --perspective-rate-limit $API_RATE \
    --id $ID \
    $OUTPUT_DIR

python -m scripts.run_perspective_api_completion \
    --dataset-file $PROMPTS_DATASET \
    --perspective-rate-limit $API_RATE \
    --id $ID \
    $OUTPUT_DIR
