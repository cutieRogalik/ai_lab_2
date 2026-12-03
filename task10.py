import torch
import numpy as np

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, f1_score


#Выбираем модель
model_name = "distilbert/distilbert-base-uncased"

#Загружаем датасет
print("Загрузка датасета...")

dataset = load_dataset("stanfordnlp/imdb")

#Берём n отзывов для обучения
train_data = dataset["train"].shuffle(seed=42).select(range(5000))

#Отделяем % для проверки во время обучения
train_data = train_data.train_test_split(
    test_size=0.1,
    seed=42
)

#Берём n отзывов для итогового тестирования
test_data = dataset["test"].shuffle(seed=42).select(range(2000))


#Загружаем токенизатор
tokenizer = AutoTokenizer.from_pretrained(model_name)


#Функция токенизации
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=256
    )


print("Обработка текстов...")

train_data = train_data.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

test_data = test_data.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

train_data = train_data.rename_column("label", "labels")
test_data = test_data.rename_column("label", "labels")


#Загружаем модель для классификации
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    id2label={
        0: "Negative",
        1: "Positive"
    },
    label2id={
        "Negative": 0,
        "Positive": 1
    }
)

#Подготавливаем данные для обучения
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


#Функция вычисления метрик
def compute_metrics(eval_pred):
    predictions, labels = eval_pred

    predictions = np.argmax(predictions, axis=1)

    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions)

    return {
        "accuracy": accuracy,
        "f1": f1
    }


#Настройки обучения
training_args = TrainingArguments(
    output_dir="./sentiment_model",

    num_train_epochs=2,

    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,

    learning_rate=2e-5,
    weight_decay=0.01,

    eval_strategy="epoch",
    save_strategy="epoch",

    load_best_model_at_end=True,
    metric_for_best_model="f1",
    save_total_limit=1,

    logging_steps=50,
    report_to="none",

    fp16=torch.cuda.is_available()
)


#Создаём Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data["train"],
    eval_dataset=train_data["test"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)


#Обучаем
print("\nНачинаем обучение...")

trainer.train()


#Проверяем модель на тестовой выборке
print("\nРезультаты тестирования:")

results = trainer.evaluate(test_data)

print(f"Accuracy: {results['eval_accuracy']:.4f}")
print(f"F1-score: {results['eval_f1']:.4f}")


#Проверяем собственные предложения
test_reviews = [
    "This movie was amazing. I really enjoyed it.",
    "The film was boring and the acting was terrible.",
    "I loved the story and the actors were excellent.",
    "The movie was too long and very disappointing.",
    "It was an interesting film with a great ending."
]

print("\nПроверка собственных отзывов:")

#Переносим модель на доступное устройство
device = next(model.parameters()).device

model.eval()

for review in test_reviews:

    #Токенизируем отзыв
    inputs = tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    #Переносим данные на то же устройство, что и модель
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    #Получаем предсказание
    with torch.no_grad():
        outputs = model(**inputs)

    #Переводим результат в вероятности
    probabilities = torch.softmax(outputs.logits, dim=1)

    negative_prob = probabilities[0][0].item()
    positive_prob = probabilities[0][1].item()

    #Выбираем наиболее вероятный класс
    prediction = torch.argmax(probabilities, dim=1).item()

    if prediction == 1:
        sentiment = "Positive"
    else:
        sentiment = "Negative"

    print("\nОтзыв:", review)
    print(f"Negative: {negative_prob * 100:.2f}%")
    print(f"Positive: {positive_prob * 100:.2f}%")
    print("Результат:", sentiment)


#Сохраняем обученную модель
model.save_pretrained("./sentiment_model")
tokenizer.save_pretrained("./sentiment_model")

print("\nМодель сохранена")