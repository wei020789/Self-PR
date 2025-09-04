import os
import time
import torch
import argparse
from tqdm import tqdm
from collections import Counter
from transformers import AutoTokenizer

# Internal imports
from human_eval.data import write_jsonl, read_problems
from utils.llm import generate_one_completion
from utils.check_completion_correctness import check_completion, calulate_pass_at_one, evaluate_samples
from utils.extact_code import read_jsonl_file, filter_jsonl
from utils.repair import repair_func
from utils.evaluator import EvaluatorModel, select_best_prompt

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def main(args):
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    result_dir = os.path.join(args.output_dir, "results")
    os.makedirs(result_dir, exist_ok=True)
    output_path = os.path.join(result_dir, args.output_file)

    # Load data
    problems = read_problems(args.problem_path)
    all_prompts = read_jsonl_file(args.plan_db_path)

    # Load selector model
    tokenizer = AutoTokenizer.from_pretrained(args.selector_path)
    evaluator_model = EvaluatorModel(args.selector_path).to(device)
    evaluator_model.evaluator_head.load_state_dict(torch.load(f"{args.selector_path}/evaluator_head.pth", map_location=device, weights_only=True))
    evaluator_model.eval()

    print("####################################")
    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"plan_db_path:{args.plan_db_path}")
    print(f"selector_path:{args.selector_path}")
    print(f"result path:{output_path}")
    print("####################################")

    samples = []
    prompt_selections = []

    for task_id in tqdm(problems, desc="Generating samples"):
        question = problems[task_id]["prompt"]
        best_prompt = select_best_prompt(question, "", all_prompts, evaluator_model, tokenizer, device)
        prompt_selections.append(best_prompt)

        for sample_idx in range(args.num_samples):
            completion = generate_one_completion(
                problems[task_id]["prompt"],
                best_prompt,
                args.model,
                temperature=0.7
            )
            samples.append(dict(task_id=task_id, completion=completion, prompt=best_prompt))

            result = check_completion(task_id, completion, problem_file=args.problem_path)
            if result["passed"]:
                break
            # else:
            #     print(f"task_id {task_id} incorrect, retry {sample_idx + 1}/{args.num_samples}...")

    # Prompt selection statistics
    mapping_prompt = {prompt: "prompt_" + str(idx) for idx, prompt in enumerate(all_prompts, start=1)}
    for prompt, count in Counter(prompt_selections).most_common():
        print(f"{mapping_prompt[prompt]}: {count}")

    # Save results
    write_jsonl(output_path, samples)
    print(f"{args.output_file} saved to {result_dir}")

    # Filter
    filtered_filename = filter_jsonl(output_path)

    # Repair
    repaired_filename = repair_func(
        filtered_filename,
        args.model,
        args.problem_path,
        args.max_repair_time,
        args.max_format_incorrect
    )
    print(f"{repaired_filename} saved to {result_dir}")

    # Evaluate
    result_file = evaluate_samples(repaired_filename, args.problem_path)
    pass_rate = calulate_pass_at_one(result_file)
    print(f"Pass@1: {pass_rate:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Self-PR Pipeline")

    parser.add_argument("--output_dir", type=str, default="./", help="Output directory")
    parser.add_argument("--output_file", type=str, default="gpt-4o-mini.jsonl", help="Output filename")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="LLM name to generate completions")
    parser.add_argument("--plan_db_path", type=str, default="../data/plan_database.jsonl", help="Path to plan database")
    parser.add_argument("--selector_path", type=str, default="../models/selector_model", help="Path to evaluator model")
    parser.add_argument("--problem_path", type=str, default="dataset/MBPP.jsonl", help="Path to problem set")
    parser.add_argument("--max_format_incorrect", type=int, default=20, help="Max retries if format is incorrect")
    parser.add_argument("--max_repair_time", type=int, default=6, help="Max time to repair per problem")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of samples per task")

    args = parser.parse_args()
    main(args)
