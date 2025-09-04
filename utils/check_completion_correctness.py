from human_eval.data import HUMAN_EVAL, read_problems
from human_eval.execution import check_correctness

def check_completion(task_id: str, completion: str, timeout: float = 3.0, problem_file: str = HUMAN_EVAL):
    """
    Evaluates the functional correctness of a single task's completion.
    Returns result and passed status.

    :param task_id: Task ID of the problem being evaluated.
    :param completion: Generated completion code to be evaluated.
    :param timeout: Maximum time allowed for execution.
    :param problem_file: Path to the problem dataset.
    :return: A dictionary containing "result" and "passed".
    """
    
    # 讀取測試問題
    problems = read_problems(problem_file)
    
    if task_id not in problems:
        return {"result": "Error: Task ID not found in problem file.", "passed": False}

    # 執行測試
    result = check_correctness(problems[task_id], completion, timeout, completion_id=0)
    # {'task_id': 'HumanEval/0', 'passed': True, 'result': 'passed', 'completion_id': 0}
    # 返回結果
    return {"result": result["result"], "passed": result["passed"]}

# 使用範例
if __name__ == "__main__":
    task_id = "HumanEval/0"
    completion = "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n    \"\"\"\n    Check if in given list of numbers, are any two numbers closer to each other than given threshold.\n\n    Args:\n        numbers (List[float]): A list of floating point numbers.\n        threshold (float): The minimum distance between two numbers to be considered close.\n\n    Returns:\n        bool: True if there are two numbers closer to each other than the given threshold, False otherwise.\n    \"\"\"\n    # Sort the list of numbers\n    numbers.sort()\n    \n    # Iterate over the sorted list of numbers\n    for i in range(len(numbers) - 1):\n        # Calculate the distance between the current number and the next number\n        distance = numbers[i + 1] - numbers[i]\n        \n        # If the distance is less than or equal to the threshold, return True\n        if distance <= threshold:\n            return True\n    \n    # If no two numbers are closer than the threshold, return False\n    return False"
    evaluation = check_completion(task_id, completion)
    print(evaluation)
    task_id = "HumanEval/26"
    completion = "When answering questions that involve creating a function to process a given string, follow these steps:\n\n1. Read the problem description carefully and identify the conditions that need to be met.\n2. Break down the problem into smaller, manageable parts, and identify the key elements that need to be processed (e.g., words, characters, substrings).\n3. Determine the necessary operations to perform on the input string, such as splitting, iterating, or checking conditions.\n4. Write the function by implementing the necessary operations and conditional statements to meet the problem's requirements.\n5. Test the function with the provided examples to ensure it produces the correct output.\n6. Consider edge cases and handle them accordingly (e.g., empty strings, single characters).\n7. Simplify the code by combining conditions, using built-in functions, and optimizing the logic."
    evaluation = check_completion(task_id, completion)
    print(evaluation)

    task_id = "HumanEval/3"
    completion = "def below_zero(operations: List[int]) -> bool:\n    balance = 0\n    for operation in operations:\n        balance += operation\n        if balance < 0:\n            return True\n    return False"
    evaluation = check_completion(task_id, completion)
    print(evaluation)