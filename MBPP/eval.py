from utils.check_completion_correctness import  calulate_pass_at_one, evaluate_samples
import argparse

if __name__ == "__main__":
    problem_path = "dataset/MBPP.jsonl"

    parser = argparse.ArgumentParser()
    parser.add_argument("-I", "--input_file", type=str)
    args = parser.parse_args()
    input_file = args.input_file

    result_file = evaluate_samples(input_file, problem_path)
    pass_rate = calulate_pass_at_one(result_file)
    print(f"Pass rate: {pass_rate:.4f}")
