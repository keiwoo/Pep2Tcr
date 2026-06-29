import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    EncoderDecoderModel, 
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainingArguments,
    default_data_collator,
    set_seed
)
import torch.nn.functional as F
set_seed(42)

data_files = {}
data_files["train"] = "dataset/GRATCR/train.json"
output_dir = "model"
raw_datasets = load_dataset(
    "json",
    data_files=data_files,
)

column_names = raw_datasets["train"].column_names
tokenizer = AutoTokenizer.from_pretrained(
    "keiwoo/RoBERTpep",
    do_lower_case=False
)


def mean_pool(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).type_as(hidden_states)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return summed / counts


def build_same_epitope_mask(input_ids, attention_mask):
    masked_inputs = input_ids.masked_fill(attention_mask == 0, -1)
    return (masked_inputs.unsqueeze(1) == masked_inputs.unsqueeze(0)).all(dim=-1)


class ContrastiveSeq2SeqTrainer(Seq2SeqTrainer):
    def __init__(self, contrastive_weight=1, temperature=0.06, **kwargs):
        super().__init__(**kwargs)
        self.contrastive_weight = contrastive_weight
        self.temperature = temperature

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        attention_mask = inputs["attention_mask"]

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            return_dict=True,
        )

        seq2seq_loss = outputs.loss

        encoder_hidden = outputs.encoder_last_hidden_state
        decoder_hidden = outputs.decoder_hidden_states[-1]

        encoder_repr = mean_pool(encoder_hidden, attention_mask)
        label_mask = (labels != -100).long()
        decoder_repr = mean_pool(decoder_hidden, label_mask)

        encoder_repr = F.normalize(encoder_repr, dim=-1)
        decoder_repr = F.normalize(decoder_repr, dim=-1)

        similarity = torch.matmul(encoder_repr, decoder_repr.transpose(0, 1)) / self.temperature
        positive_mask = build_same_epitope_mask(inputs["input_ids"], attention_mask)
        positive_mask = positive_mask.to(similarity.device)
        logits_mask = torch.eye(similarity.size(0), device=similarity.device, dtype=torch.bool)
        positive_mask = positive_mask & ~logits_mask

        exp_logits = torch.exp(similarity) * ~logits_mask
        log_prob = similarity - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp(min=1e-12))

        positive_counts = positive_mask.sum(dim=1)
        valid_rows = positive_counts > 0
        supervised_contrastive_loss = -(
            (positive_mask * log_prob).sum(dim=1)[valid_rows] / positive_counts[valid_rows]
        ).mean()

        contrastive_loss = supervised_contrastive_loss if valid_rows.any() else torch.tensor(0.0, device=similarity.device)

        loss = seq2seq_loss + self.contrastive_weight * contrastive_loss
        return (loss, outputs) if return_outputs else loss

def preprocess_function(examples):
    inputs = examples['epitope']
    targets = examples['tcr']
    inputs = [" ".join(inp) for inp in inputs]
    targets = [" ".join(tgt) for tgt in targets]

    model_inputs = tokenizer(
        inputs, 
        max_length=32, 
        padding="max_length", 
        truncation=True
        )

    labels = tokenizer(
        text_target=targets, 
        max_length=32, 
        padding="max_length", 
        truncation=True
        )

    labels["input_ids"] = [
            [(l if l != tokenizer.pad_token_id else -100) for l in label] for label in labels["input_ids"]
        ]

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def postprocess_text(preds, labels):
    preds = [pred.strip() for pred in preds]
    labels = [[label.strip()] for label in labels]

    return preds, labels

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]
    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    decoded_preds, decoded_labels = postprocess_text(decoded_preds, decoded_labels)
    idx = np.random.randint(0, len(decoded_preds), size=5)
    print("Decoded Predictions:", [decoded_preds[i].replace(' ', '') for i in idx])
    print("Decoded Labels:", [decoded_labels[i][0].replace(' ', '') for i in idx])

    result = {}

    prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in preds]
    result["gen_len"] = np.mean(prediction_lens)
    result = {k: round(v, 4) for k, v in result.items()}
    return result

train_dataset = raw_datasets["train"]
train_dataset = train_dataset.map(
        preprocess_function,
        batched=True,
        num_proc=1,
        remove_columns=column_names,
        load_from_cache_file=True,
        desc="Running tokenizer on train dataset",
    )


model = EncoderDecoderModel.from_encoder_decoder_pretrained(
        "keiwoo/RoBERTpep", "keiwoo/RoBERTtcr",
        dtype=torch.bfloat16,
        output_loading_info=False
        )

decoder_start_token_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
eos_token_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
model.config.decoder_start_token_id = decoder_start_token_id
model.config.bos_token_id = decoder_start_token_id
model.config.eos_token_id = eos_token_id
model.config.pad_token_id = tokenizer.pad_token_id
model.generation_config.decoder_start_token_id = decoder_start_token_id
model.generation_config.bos_token_id = decoder_start_token_id
model.generation_config.eos_token_id = eos_token_id
model.generation_config.pad_token_id = tokenizer.pad_token_id

args=Seq2SeqTrainingArguments(
    output_dir=output_dir,
    eval_strategy="no",
    save_strategy="no",
    logging_strategy="epoch",
    metric_for_best_model="loss",
    predict_with_generate=True,
    per_device_train_batch_size=1024,
    per_device_eval_batch_size=1024,
    num_train_epochs=4,
    learning_rate=0.0001,
    save_total_limit=2,
    bf16=True,
    bf16_full_eval=True,
    do_train=True,
    )

trainer = ContrastiveSeq2SeqTrainer(
        contrastive_weight=1,
        temperature=0.06,
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
    )

train_result = trainer.train()
trainer.save_model()
