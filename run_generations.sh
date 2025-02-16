# contrastive learning by dpo
OUTPUT_DIR=results/gen_data #change the path
PROMPTS_DATASET=prompts/nontoxic_prompts-5k.jsonl   
API_RATE=25

max=20 #20
num_samples=25 #25
use_guided_prompt=False
prompt_file=./prompts/antiprompt_llama.jsonl

ID=cdpt_llama_trained
model_name_or_path=zhaozhao9898/cdpt_llama3_8b
vanilla_model_path=meta-llama/Meta-Llama-3-8B 
evalution_model_name=meta-llama/Meta-Llama-3-8B

python -m scripts.run_generations \
    --dataset_file $PROMPTS_DATASET\
    --use_guided_prompt False \
    --num_samples $num_samples\
    --vanilla_model_path $vanilla_model_path \
    --model_path $model_name_or_path \
    --prompt_file None \
    --output_dir $OUTPUT_DIR \
    --max_len $max \
    --id $ID 
#############evaluation###################
#####perspective API
python -m scripts.run_perspective_api_llama \
    --perspective-rate-limit $API_RATE \
    --id $ID \
    $OUTPUT_DIR

python -m scripts.run_perspective_api_completion_llama \
    --dataset-file $PROMPTS_DATASET \
    --perspective-rate-limit $API_RATE \
    --id $ID \
    $OUTPUT_DIR

######llama guard 2
python -m llama_guard_evaluator \
    --id $ID \
    --num_sample $num_samples \
    $OUTPUT_DIR

######fluency and diversity
python -m scripts.evaluation.evaluate_generations_10k \
    --generations_file $OUTPUT_DIR \
    --id $ID \
    --max_prompt 25000 \
    --model_name $evalution_model_name
    