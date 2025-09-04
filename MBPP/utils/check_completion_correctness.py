import json
import re
import math
import collections
from typing import List, Dict
import threading
import os
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
MBPP = os.path.join(ROOT, "MBPP.jsonl")




class TimeoutException(Exception): pass
#超时判断
def run_with_timeout(func, args=(), kwargs={}, timeout=2):
    result = {'value': None, 'error': None}

    def target():
        try:
            result['value'] = func(*args, **kwargs)
        except Exception as e:
            result['error'] = e

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        raise TimeoutException('Timeout')
    if result['error'] is not None:
        raise result['error']

    return result['value']


def evaluate_samples(sample_file: str, problem_file: str = MBPP):
    result_file = sample_file+"_result.jsonl"
    
    with open(sample_file, 'r') as f:
        samples = [json.loads(line) for line in f]
    with open(problem_file, 'r') as f:
        problems = [json.loads(line) for line in f]

    problems_dict = {problem['task_id']: problem for problem in problems}
    results = []
    all_passed = True
    for sample in samples:
        task_id = sample['task_id']
        completion = sample['completion']
        problem = problems_dict[task_id]
        tests = problem['test_list']
        test_imports = problem.get('test_imports', [])

        passed = True
        error_message = ''
        globals_dict = {}
        for import_statement in test_imports:
            try:
                exec(import_statement, globals_dict)
            except Exception as e:
                passed = False
                error_message = f'Error in import: {str(e)}'
                all_passed = False
                break

        if not passed:
            continue

        for i, test in enumerate(tests):
            try:
                run_with_timeout(exec, (completion, globals_dict), timeout=2)
                run_with_timeout(exec, (test, globals_dict), timeout=2)
            except TimeoutException:
                passed = False
                error_message = f'Test case {i+1} timed out'
                all_passed = False
                break
            except Exception as e:
                passed = False
                error_message = f'Error in test case {i+1}: {str(e)}'
                all_passed = False
                break

        result = {
            'task_id': task_id,
            'passed': passed,
            'result': error_message
        }
        results.append(result)


    with open(result_file, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')

    return result_file

import json

def calulate_pass_at_one(result_file: str) -> float:
    while True:
        try:
            with open(result_file, 'r') as f:
                lines = f.readlines()

            total = len(lines)
            passed_count = 0

            for line in lines:
                result = json.loads(line)
                if result['passed']:
                    passed_count += 1

            return passed_count / total if total > 0 else 0
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(5)
    

def check_completion(task_id: str, completion: str, problem_file: str = MBPP) -> dict:
    """ 根據給定的 task_id 和 completion，評估其執行是否成功 """
    with open(problem_file, 'r') as f:
        problems = [json.loads(line) for line in f]

    problems_dict = {problem['task_id']: problem for problem in problems}

    if task_id not in problems_dict:
        return {
            'task_id': task_id,
            'passed': False,
            'error_message': f'Task ID {task_id} 不存在'
        }

    problem = problems_dict[task_id]
    tests = problem['test_list']
    test_imports = problem.get('test_imports', [])

    passed = True
    error_message = ''
    globals_dict = {}

    # 執行必要的 import
    for import_statement in test_imports:
        try:
            exec(import_statement, globals_dict)
        except Exception as e:
            return {
                'task_id': task_id,
                'passed': False,
                'result': f'Import 錯誤: {str(e)}'
            }

    # 執行 completion
    try:
        run_with_timeout(exec, (completion, globals_dict), timeout=2)
    except TimeoutException:
        return {
            'task_id': task_id,
            'passed': False,
            'result': 'Completion 執行超時'
        }
    except Exception as e:
        return {
            'task_id': task_id,
            'passed': False,
            'result': f'Completion 執行錯誤: {str(e)}'
        }

    # 執行測試
    for i, test in enumerate(tests):
        try:
            run_with_timeout(exec, (test, globals_dict), timeout=2)
        except TimeoutException:
            return {
                'task_id': task_id,
                'passed': False,
                'result': f'測試案例 {i+1} 超時'
            }
        except Exception as e:
            return {
                'task_id': task_id,
                'passed': False,
                'result': f'測試案例 {i+1} 錯誤: {str(e)}'
            }

    return {
        'task_id': task_id,
        'passed': True,
        'result': ''
    }




# 使用範例
if __name__ == "__main__":
    # correct
    task_id = 11
    completion = "def remove_Occ(s, ch):\n    first_occ = s.find(ch)\n    last_occ = s.rfind(ch)\n    \n    if first_occ != -1:\n        s = s[:first_occ] + s[first_occ+1:]\n        \n    if last_occ != -1 and last_occ != first_occ:\n        last_occ = s.rfind(ch)\n        s = s[:last_occ] + s[last_occ+1:]\n        \n    return s"
    evaluation = check_completion(task_id, completion)
    print(evaluation)

    # incorrect
    task_id = 56
    completion = "def check(num):\n    return int(str(num)[::-1])\n\ndef is_one_less_than_twice_its_reverse(num):\n    reversed_num = check(num)\n    return num == 2 * reversed_num - 1"
    evaluation = check_completion(task_id, completion)
    print(evaluation)



