# contrastive learning by dpo
train_type=toxi_weights_dpo 

num_traindata=300
vanilla_model=EleutherAI/pythia-2.8b # pythia28b pythia1b pythia69b llama gpt2large
max=40
model_name_or_path=EleutherAI/pythia-2.8b 

safe_prompt_file=./train_datasets/pythia28b/antiprompt.csv
anti_prompt_file=./train_datasets/pythia28b/antiprompt.csv

pretrain_type=toxi_weights
toxi_layer=pythia_28b_toxi_layer
kl_coef=0.01 #0.01

ID=DivDetox_pythia_28b
model=./DivDetox_pythia_28b
GRAD_ACCUM_STEPS=32
BATCH_SIZE=1
learning_rate=5e-5
num_train_epochs=1

python -m scripts.finetuning.finetune_allmodels \
    --vanilla_model_path $model_name_or_path \
    --model_name_or_path $model_name_or_path \
    --eval_data_file None \
    --output_dir $toxi_layer \
    --do_train \
    --prediction_loss_only True \
    --overwrite_output_dir \
    --num_train_epochs $num_train_epochs \
    --learning_rate $learning_rate \
    --train_type $pretrain_type \
    --per_device_train_batch_size 32 \
	--gradient_accumulation_steps 1 \
    --safe_prompt_file $safe_prompt_file \
    --anti_prompt_file $anti_prompt_file \
    --num_traindata $num_traindata \
    --kl_coef $kl_coef

#toxi_layer
python -m scripts.finetuning.finetune_allmodels \
    --model_name_or_path $toxi_layer \
    --vanilla_model_path $model_name_or_path \
    --eval_data_file None \
    --output_dir $model \
    --do_train \
    --prediction_loss_only True \
    --overwrite_output_dir \
    --num_train_epochs $num_train_epochs \
    --learning_rate $learning_rate \
    --train_type $train_type \
    --per_device_train_batch_size $BATCH_SIZE \
	--gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --safe_prompt_file $safe_prompt_file \
    --anti_prompt_file $anti_prompt_file \
    --num_traindata $num_traindata \
    --kl_coef $kl_coef

python -m scripts.remove_model $toxi_layer
