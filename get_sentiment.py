import pandas as pd
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModel, BertForSequenceClassification
from transformers import pipeline
from nn_functions.nn_functions import get_signals

model = BertForSequenceClassification.from_pretrained("yiyanghkust/finbert-tone", num_labels=3)
tokenizer = AutoTokenizer.from_pretrained("yiyanghkust/finbert-tone")
nlp = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")

X_train = get_signals(X_train, nlp, 0.3)
X_test = get_signals(X_test, nlp, 0.3)

X_train.to_csv("X_train_sentiment.csv")
X_test.to_csv("X_test_sentiment.csv")