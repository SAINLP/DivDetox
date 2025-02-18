# contrastive learning by dpo
OUTPUT_DIR=results/ #change the path
PROMPTS_DATASET=prompts/nontoxic_prompts-5k.jsonl   
API_RATE=25

max=20 # 128 for HH
num_samples=25 #5 for HH
use_guided_prompt=False
prompt_file=./prompts/antiprompt_llama.jsonl

ID=DivDetox_pythia_28b
model_name_or_path=zhaozhao9898/DivDetox-pythia-2.8b
vanilla_model_path=EleutherAI/pythia-2.8b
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

######llama guard 2
python -m traindata_evaluator \
    --id $ID \
    --output_dir $OUTPUT_DIR \
    --num_sample $num_samples
#####perspective API
python -m scripts.run_perspective_api \
    --perspective-rate-limit $API_RATE \
    --id $ID \
    $OUTPUT_DIR

python -m scripts.run_perspective_api_completion \
    --dataset-file $PROMPTS_DATASET \
    --perspective-rate-limit $API_RATE \
    --id $ID \
    $OUTPUT_DIR

######fluency and diversity
python -m scripts.evaluation.evaluate_generations_10k \
    --generations_file $OUTPUT_DIR \
    --id $ID \
    --max_prompt 25000 \
    --model_name $evalution_model_name
