from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import torch.nn as nn
import os
from utils.extact_code import read_jsonl_file

# os.environ["TOKENIZERS_PARALLELISM"] = "false"
# # 設定設備
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EvaluatorModel(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.base_model = AutoModelForCausalLM.from_pretrained(model_name)
        hidden_dim = self.base_model.config.hidden_size
        self.evaluator_head = nn.Linear(hidden_dim, 1)

    def forward(self, input_ids, attention_mask=None):
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden_states = outputs.hidden_states[-1]
        last_hidden_state = hidden_states[:, -1, :]
        score = self.evaluator_head(last_hidden_state)
        return score

def select_best_prompt(question, context, candidate_prompts, model, tokenizer, device):
    best_score = float('-inf')
    best_prompt = None
    for prompt in candidate_prompts:
        inputs = tokenizer(question + " " + prompt, return_tensors="pt", padding=True, truncation=True).to(device)
        score = model(**inputs).item()
        # print(f"Score: {score}\n")
        if score > best_score:
            best_score = score
            best_prompt = prompt
    return best_prompt


if __name__ == "__main__":

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # 設定設備
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    evaluator_path = "gpt-4o-mini/custom-opt-evaluator-model"
    prompt_database_path = os.path.join('dataset','prompt_database.jsonl')
    print("####################################")
    print(f"Device: {device}")
    print(f"prompt_database_path:{prompt_database_path}")
    print(f"evaluator load_path:{evaluator_path}")
    print("####################################")
    # Load prompt database
    all_prompts = read_jsonl_file(prompt_database_path)
    # Load Model 與 Tokenizer
    base_model = AutoModelForCausalLM.from_pretrained(evaluator_path).to(device)
    tokenizer = AutoTokenizer.from_pretrained(evaluator_path)
    hidden_dim = base_model.config.hidden_size
    evaluator_model = EvaluatorModel(base_model, hidden_dim).to(device)
    evaluator_model.evaluator_head.load_state_dict(torch.load(f"{evaluator_path}/evaluator_head.pth", map_location=device, weights_only=True))
    
    evaluator_model.eval()
    context = ""
    prompt_selections = [] 


