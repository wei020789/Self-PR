import argparse
import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, AdamW
from tqdm import tqdm
from collections import Counter

class PromptDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=128):
        with open(data_path, 'r') as f:
            data = json.load(f)
        self.samples = [
            (question, good, bad)
            for question, prompts in data.items()
            for good in prompts['good_prompt']
            for bad in prompts['bad_prompt']
        ]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        question, good_prompt, bad_prompt = self.samples[idx]
        encoded_good = self.tokenizer(question + " " + good_prompt, padding='max_length', truncation=True, max_length=self.max_length, return_tensors='pt')
        encoded_bad = self.tokenizer(question + " " + bad_prompt, padding='max_length', truncation=True, max_length=self.max_length, return_tensors='pt')

        return (
            encoded_good['input_ids'].squeeze(0),
            encoded_good['attention_mask'].squeeze(0),
            encoded_bad['input_ids'].squeeze(0),
            encoded_bad['attention_mask'].squeeze(0),
        )

class EvaluatorModel(nn.Module):
    def __init__(self, base_model, hidden_dim):
        super().__init__()
        self.base_model = base_model
        self.evaluator_head = nn.Linear(hidden_dim, 1)

    def forward(self, input_ids, attention_mask=None):
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        last_hidden_state = outputs.hidden_states[-1][:, -1, :]
        return self.evaluator_head(last_hidden_state)

class PromptChecker:
    def __init__(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.lookup = {
            question: (set(prompts.get("good_prompt", [])), set(prompts.get("bad_prompt", [])))
            for question, prompts in self.data.items()
        }

    def check_prompt(self, question, prompt):
        if question not in self.lookup:
            return None
        good_set, bad_set = self.lookup[question]
        if prompt in good_set:
            return True
        elif prompt in bad_set:
            return False
        return None

def read_jsonl_file(filename):
    with open(filename, 'r') as f:
        return [json.loads(line) for line in f if line.strip()]

def select_best_prompt(question, candidate_prompts, model, tokenizer, device):
    best_prompt = None
    best_score = float('-inf')
    for prompt in candidate_prompts:
        inputs = tokenizer(question + " " + prompt, return_tensors="pt", padding=True, truncation=True).to(device)
        score = model(**inputs).item()
        if score > best_score:
            best_score = score
            best_prompt = prompt
    return best_prompt

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    synthetic_path = args.synthetic_path
    plan_db_path = args.plan_db_path
    save_path = args.save_path

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    base_model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    model = EvaluatorModel(base_model, base_model.config.hidden_size).to(device)

    dataset = PromptDataset(synthetic_path, tokenizer)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    checker = PromptChecker(synthetic_path)
    all_prompts = read_jsonl_file(plan_db_path)
    all_questions = list(checker.lookup.keys())
    epsilon = 1e-8

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            good_ids, good_mask, bad_ids, bad_mask = [x.to(device) for x in batch]
            optimizer.zero_grad()
            good_scores = model(input_ids=good_ids, attention_mask=good_mask).squeeze(-1)
            bad_scores = model(input_ids=bad_ids, attention_mask=bad_mask).squeeze(-1)
            loss = -torch.log(torch.sigmoid(good_scores - bad_scores) + epsilon).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1} Loss: {total_loss / len(dataloader):.4f}")

        if epoch % 5 == 0:
            model.eval()
            correct = wrong = none_count = 0
            selected = []
            for question in all_questions:
                best_prompt = select_best_prompt(question, all_prompts, model, tokenizer, device)
                result = checker.check_prompt(question, best_prompt)
                selected.append(best_prompt)
                if result is True:
                    correct += 1
                elif result is False:
                    wrong += 1
                else:
                    none_count += 1
            print(f"[Eval] Accuracy: {correct / (correct + wrong + 1e-6):.4f}, None: {none_count}")
            for prompt, count in Counter(selected).most_common():
                print(f"{prompt[:30]}...: {count}")

    model.base_model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    torch.save(model.evaluator_head.state_dict(), f"{save_path}/evaluator_head.pth")
    print(f"[Done] Saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a custom evaluator model.")
    parser.add_argument("--synthetic_path", type=str, required=True, help="Path to synthetic good/bad prompt training data (json)")
    parser.add_argument("--plan_db_path", type=str, required=True, help="Path to prompt database file (jsonl)")
    parser.add_argument("--save_path", type=str, required=True, help="Path to save trained model")
    parser.add_argument("--model_name", type=str, default="facebook/opt-125m", help="Base model name")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="Weight decay")

    args = parser.parse_args()
    train(args)
