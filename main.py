import os
import time
import torch
import argparse
from tqdm import tqdm
from collections import Counter
from transformers import AutoTokenizer
from human_eval.data import write_jsonl, read_problems
from utils.llm import generate_one_completion, calulate_pass_at_one
from utils.check_completion_correctness import check_completion
from utils.extact_code import process_jsonl, extract_code_tag, read_jsonl_file, filter_jsonl
from utils.repair import repair_func
from utils.evaluator import EvaluatorModel, select_best_prompt


def main():
    parser = argparse.ArgumentParser(description="Self-PR Pipeline")

    parser.add_argument("--output_dir", type=str, default="./", help="Output directory")
    parser.add_argument("--output_file", type=str, default="gpt-4o-mini.jsonl", help="Output filename")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="LLM name to generate completions")
    parser.add_argument("--plan_db_path", type=str, default="data/plan_database.jsonl", help="Path to plan database")
    parser.add_argument("--selector_path", type=str, default="models/selector_model", help="Path to evaluator model")
    parser.add_argument("--max_format_incorrect", type=int, default=20, help="Max retries if format is incorrect")
    parser.add_argument("--max_repair_time", type=int, default=6, help="Max time to repair per problem")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of samples per task")
    args = parser.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    resultdir = os.path.join(args.output_dir, "results")
    os.makedirs(resultdir, exist_ok=True)
    output_path = os.path.join(resultdir, args.output_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_prompts = read_jsonl_file(args.plan_db_path)

    tokenizer = AutoTokenizer.from_pretrained(args.selector_path)
    evaluator_model = EvaluatorModel(args.selector_path).to(device)
    evaluator_model.evaluator_head.load_state_dict(torch.load(f"{args.selector_path}/evaluator_head.pth", map_location=device, weights_only=True))

    print("####################################")
    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"plan_db_path:{args.plan_db_path}")
    print(f"selector_path:{args.selector_path}")
    print(f"result path:{output_path}")
    print("####################################")

    problems = read_problems()
    samples = []
    prompt_selections = []

    evaluator_model.eval()
    context = ""

    for task_id in tqdm(problems, desc="Generating samples"):
        question = problems[task_id]["prompt"]
        best_prompt = select_best_prompt(question, context, all_prompts, evaluator_model, tokenizer, device)
        prompt_selections.append(best_prompt)

        for _ in range(args.num_samples):
            format_incorrect_cnt = 0

            while True:
                completion = generate_one_completion(problems[task_id]["prompt"], best_prompt, args.model, temperature=0.7)
                if "<code>" in completion and "</code>" in completion:
                    samples.append(dict(task_id=task_id, completion=completion, prompt=best_prompt))
                    break
                else:
                    format_incorrect_cnt += 1
                    # print(f"cannot find <code> and </code> pair, retrying...{format_incorrect_cnt}")
                    if format_incorrect_cnt == args.max_format_incorrect:
                        # print("Too many format errors, skipping this round.")
                        samples.append(dict(task_id=task_id, completion=completion, prompt=best_prompt))
                        break
            extract_completion = extract_code_tag(completion)
            completion_correctness = check_completion(task_id, extract_completion)
            if completion_correctness["passed"]:
                break

    mapping_prompt = {prompt: "prompt " + str(idx) for idx, prompt in enumerate(all_prompts, start=1)}
    prompt_selections = Counter(prompt_selections).most_common()
    for prompt, count in prompt_selections:
        print(f"{mapping_prompt[prompt]}: {count}")

    write_jsonl(output_path, samples)
    print(f"{args.output_file} has saved to {output_path}, number of data:{len(samples)}")

    processed_filename = process_jsonl(output_path, inplace=True, extract_mode="extract_code_tag")
    print(f"{processed_filename} has saved to {output_path}")

    filtered_filename = filter_jsonl(processed_filename)
    print(f"{filtered_filename} has saved to {output_path}")

    repaired_filename = repair_func(filtered_filename, args.model, args.max_repair_time, args.max_format_incorrect)
    print(f"{repaired_filename} has saved to {output_path}")

    calulate_pass_at_one(repaired_filename)


if __name__ == "__main__":
    main()
