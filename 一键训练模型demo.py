from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments, Trainer
from datasets import load_dataset
raw_dataset = load_dataset('data')

label_list = raw_dataset['train'].unique('category')

label2id = {l:i for i, l in enumerate(label_list)}

tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-chinese")

def dataset_process(examples):
    tokenized_exmaples = tokenizer(examples['product_name'], max_length=50, truncation=True)
    tokenized_exmaples['labels'] = [label2id[v] for v in examples['category']]
    return tokenized_exmaples

tokenized_dataset = raw_dataset.map(dataset_process, batched=True, remove_columns=raw_dataset['train'].column_names)

model = AutoModelForSequenceClassification.from_pretrained("google-bert/bert-base-chinese", num_labels = len(label_list))

from sklearn.metrics import accuracy_score

def eval_metric(output):
    pred, label = output
    pred = pred.argmax(axis=-1)
    acc = accuracy_score(label, pred)
    return {
        'accuracy':acc
    }

args = TrainingArguments(
    output_dir='checkpoint',
    per_device_eval_batch_size=64,
    per_device_train_batch_size=64,
    eval_strategy='epoch',
    learning_rate=5e-5,
    weight_decay=2e-2,
    num_train_epochs=3,
    logging_steps=10,
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='accuracy'
)

from transformers import DataCollatorWithPadding

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_dataset['train'],
    eval_dataset=tokenized_dataset['test'],
    compute_metrics=eval_metric,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer)
)

trainer.train()