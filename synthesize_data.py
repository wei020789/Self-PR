import json
import os
import time
import sys
import argparse
from tqdm import tqdm
from dotenv import load_dotenv
from human_eval.data import write_jsonl, read_problems
from human_eval.evaluation import evaluate_functional_correctness
from utils.extact_code import process_jsonl
from groq import Groq
from openai import OpenAI

# Load API keys
load_dotenv()
OPEN_API_KEY = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client_openai = OpenAI(api_key=OPEN_API_KEY)
client_llama = Groq(api_key=GROQ_API_KEY)


def read_jsonl_file(filename):
    with open(filename, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def generate_one_completion(question, instruction, model_name):
    prompt = f"{instruction}\nQuestion:\n###\n{question}\n###"
    client = client_openai if "gpt" in model_name else client_llama

    while True:
        try:
            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
                model=model_name,
                temperature=0.0,
                top_p=1.0,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error: {e}, retrying in 5 seconds...")
            time.sleep(90 if "429" in str(object=e) else 5)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--output_dir", type=str, default="data")
    parser.add_argument("--plan_db_path", type=str, default="data/plan_database.jsonl")
    parser.add_argument("--num_samples", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Using model: {args.model}")
    print(f"Loading prompt file: {args.plan_db_path}")

    prompt_database = read_jsonl_file(args.plan_db_path)
    problems = read_problems()
    synthetic_good_bad_data = {}

    for prompt_idx, instruction in enumerate(prompt_database, start=1):
        samples = []
        for task_id in tqdm(problems, desc=f"Prompt {prompt_idx}"):
            for _ in range(args.num_samples):
                # completion = generate_one_completion(
                    # problems[task_id]["prompt"], instruction, args.model
                # )
                completion = "from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    \"\"\"\n    Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n\n    Args:\n        numbers (List[float]): A list of floating point numbers.\n        threshold (float): The maximum allowed difference between two numbers.\n\n    Returns:\n        bool: True if any two numbers in the list are closer to each other than the threshold, False otherwise.\n    \"\"\"\n    # First, sort the list of numbers in ascending order\n    numbers = sorted(numbers)\n    \n    # Iterate over the list of numbers, starting from the second number\n    for i in range(1, len(numbers)):\n        # Calculate the difference between the current number and the previous number\n        difference = numbers[i] - numbers[i - 1]\n        \n        # If the difference is less than or equal to the threshold, return True\n        if difference <= threshold:\n            return True\n    \n    # If no two numbers are closer to each other than the threshold, return False\n    return False"
                samples.append(dict(task_id=task_id, completion=completion, prompt=instruction))

        output_file = f"synthetic_data_{prompt_idx}.jsonl"
        output_path = os.path.join(args.output_dir, output_file)
        write_jsonl(output_path, samples)
        print(f"Saved: {output_path}")

        processed_file = process_jsonl(output_path, inplace=True, extract_mode="extract_best_code")

        while True:
            try:
                result = evaluate_functional_correctness(processed_file)
                print(f"Pass@1: {result['pass@1']:.4f}")
                break
            except Exception as e:
                print(f"Eval error: {e}")
                time.sleep(5)

    for i in range(len(prompt_database)):
        result_file = os.path.join(args.output_dir, f"synthetic_data_{i+1}.jsonl_results.jsonl")
        synthesis_data = read_jsonl_file(result_file)
        for data in synthesis_data:
            q = problems[data["task_id"]]["prompt"]
            p = data["prompt"]
            if q not in synthetic_good_bad_data:
                synthetic_good_bad_data[q] = {"good_prompt": [], "bad_prompt": []}
            synthetic_good_bad_data[q]["good_prompt" if data["passed"] else "bad_prompt"].append(p)

    summary_path = os.path.join(args.output_dir, "synthetic_good_bad_data.jsonl")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(synthetic_good_bad_data, f, ensure_ascii=False, indent=4)
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
