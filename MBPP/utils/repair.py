import json
from human_eval.data import  read_problems
from utils.extact_code import  extract_code_tag
from openai import OpenAI
from groq import Groq
from utils.check_completion_correctness import check_completion
from utils.llm import generate_feedback, generate_code_with_feedback
import os



dummy_feedback = """
                
                            The code for the `total_match` function has a logical error in the handling of the case where the total number of characters in both lists is equal. According to the prompt, if both lists have the same number of characters, the function should return the first list (`lst1`). However, the current implementation only checks if `total_chars_lst1` is less than `total_chars_lst2` and returns `lst1` in that case, while it defaults to returning `lst2` if `total_chars_lst1` is greater than or equal to `total_chars_lst2`.

                            ### Issues
                            1. **Missing Equality Check**: The function does not properly handle the case where the total number of characters in both lists is equal.
                            
                            ### Suggested Fix
                            You can fix the function by adding an additional check for equality. If the total characters are equal, return `lst1`. Here’s the corrected version of the function:

                            ```python
                            def total_match(lst1, lst2):
                                total_chars_lst1 = sum(len(s) for s in lst1)
                                total_chars_lst2 = sum(len(s) for s in lst2)

                                if total_chars_lst1 < total_chars_lst2:
                                    return lst1
                                else:  # This will cover both the case where lst1 is greater than or equal to lst2
                                    return lst2
                            ```

                            However, to clarify further, you actually need to explicitly check for equality in the conditional statement. Here’s how you should write it:

                            ```python
                            def total_match(lst1, lst2):
                                total_chars_lst1 = sum(len(s) for s in lst1)
                                total_chars_lst2 = sum(len(s) for s in lst2)

                                if total_chars_lst1 < total_chars_lst2:
                                    return lst1
                                elif total_chars_lst1 >= total_chars_lst2:  # This will handle both greater and equal cases
                                    return lst1  # Return lst1 in case of equality
                            ```

                            ### Final Corrected Function

                            ```python
                            def total_match(lst1, lst2):
                                total_chars_lst1 = sum(len(s) for s in lst1)
                                total_chars_lst2 = sum(len(s) for s in lst2)

                                if total_chars_lst1 < total_chars_lst2:
                                    return lst1
                                else:  # This will return lst1 when equal as well
                                    return lst2
                            ```

                            Now, the function should handle all the specified cases correctly based on the requirements from the prompt.

                """


def repair_func(input_path, respond_llm_name, problem_path, MAX_REPAIR_TIME=2, MAX_FORMAT_INCORRECT_CNT=20, output_path=None):
    if output_path is None:
        output_path = input_path.split(".jsonl")[0] + "_repair.jsonl"
    
    with open(input_path, "r", encoding="utf-8") as file:
        lines = file.readlines()
    
    problems = read_problems(problem_path)

    with open(output_path, "w", encoding="utf-8") as out_file:
        for line in lines:
            task = json.loads(line)
            id = task["task_id"]
            prompt = problems[id]["prompt"]
            code = task["completion"]

            check_completion_result = check_completion(id, code)
            error_msg, success = check_completion_result["result"], check_completion_result["passed"]
            
            if success:
                json.dump(task, out_file, ensure_ascii=False)
                out_file.write("\n")
            else:
                print(f"[{id}❌] Initial code failed. Generating feedback...")
                for _ in range(MAX_REPAIR_TIME):
                    format_incorrect_cnt = 0
                
                    # Step 1: Generate feedback
                    print("Step 1: Generate feedback...")
                    feedback = generate_feedback(prompt, code, error_msg, respond_llm_name)
                    # feedback = dummy_feedback
                    # Step 2: Repair code
                    print("Step 2: Repairing code...")
                    repaired_code = generate_code_with_feedback(prompt, code, error_msg, feedback, respond_llm_name)
                    # while True:
                    #     repaired_code = generate_code_with_feedback(prompt, code, error_msg, feedback, respond_llm_name)
                    #     # repaired_code = "pyt<code> \ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    \"\"\" Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)\n    False\n    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)\n    True\n    \"\"\"\n    # Sort the numbers to simplify the comparison of close elements\n    numbers.sort()\n    \n    # Check adjacent elements for closeness\n    for i in range(len(numbers) - 1):\n        if abs(numbers[i] - numbers[i + 1]) < threshold:\n            return True\n            \n    return False\n </code>"
                    #     if "<code>" in repaired_code and "</code>" in repaired_code:
                    #         break
                    #     else:
                    #         format_incorrect_cnt += 1
                    #         print(f"cannot find <code> and </code> pair, retrying...{format_incorrect_cnt}")
                    #         if format_incorrect_cnt == MAX_FORMAT_INCORRECT_CNT:
                    #             print("Too many format errors, skipping this round.")
                    #             break
                    # repaired_code = extract_code_tag(repaired_code)
                        
                    # Step 3. check completion correctness
                    check_completion_result = check_completion(id, repaired_code)
                    error_msg, success = check_completion_result["result"], check_completion_result["passed"]
                    if success:
                        print("✅ Repaired code passed!")
                        break
                    else:
                        print("❌ Repaired code failed.")
                task["feedback"] = feedback
                task["completion"] = repaired_code
                # task.pop("prompt", None) # 刪除 "feedback" 鍵，如果存在的話；如果不存在，什麼都不做（不報錯）；
                json.dump(task, out_file, ensure_ascii=False)
                out_file.write("\n")
    return output_path

        

if __name__ == "__main__":
    input_path = "multi-sample-5/gpt_egpt_multi_sample5_selection1.jsonl"
    basename = input_path.split(".jsonl")[0]
    output_path = basename + "_repair.jsonl"
    print(f"Output path: {output_path}\n\n")
    repair_func(input_path, "llama3-70b-8192", MAX_REPAIR_TIME=2, MAX_FORMAT_INCORRECT_CNT=20)

