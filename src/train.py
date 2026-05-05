from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import pandas as pd

# Dummy dataset
data = pd.DataFrame({
    "text": ["I love ML", "I hate bugs", "Transformers are great"],
    "label": [1, 0, 1]
})

dataset = Dataset.from_pandas(data)

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(example):
    return tokenizer(example["text"], truncation=True, padding="max_length")

dataset = dataset.map(tokenize, batched=True)

model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

training_args = TrainingArguments(
    output_dir="./models",
    per_device_train_batch_size=2,
    num_train_epochs=1,
    logging_dir="./logs"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

trainer.train()
model.save_pretrained("models/model")
tokenizer.save_pretrained("models/model")
print("Model trained and saved")
