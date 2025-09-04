import os
from dotenv import load_dotenv
import time
from groq import Groq
from openai import OpenAI
import sys
from human_eval.evaluation import evaluate_functional_correctness


load_dotenv()
OPEN_API_KEY = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")



client_openai = OpenAI(
    api_key = OPEN_API_KEY,
)
client_llama = Groq(
    api_key = GROQ_API_KEY
)


def generate_one_completion(question, instruction, model_name, temperature=0.0):

    prompt = f"{instruction}\nQuestion:\n###\n{question}\n###"

    if "gpt" in model_name:
        client = client_openai
    elif "llama" in model_name:
        client = client_llama

    while True:
        try:
            # 發送請求
            response = client.chat.completions.create(
                messages=[
                    # {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "system", "content": "You are a senior Python engineer. Provide code solutions for the given problem. Wrap only the main code in <code> </code> tags, while auxiliary or unrelated code does not need wrapping."},
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                model = model_name,
                temperature=temperature,
                top_p=1.0,
            )
            # 如果沒有錯誤，返回結果
            return response.choices[0].message.content
        
        except Exception as e:
            print(f"Error: {e}, retrying in 5 seconds...")
            time.sleep(90)
            
            if "429" in str(e): # 切換到下一個 API key
                time.sleep(900)  # 暫停一下再切換
            elif "400" in str(e): #被鎖了
                print("blocked")
                sys.exit()


def generate_code_with_feedback(prompt, code, error_msg, feedback, model_name):
    repair_prompt = f"""Given the following task:

                    {prompt}

                    Here is the original code that failed:
                    {code}

                    It failed with the following error:
                    {error_msg}

                    A helpful feedback was:
                    {feedback}

                    Please generate a fixed version of the function."""
    
    if "gpt" in model_name:
        client = client_openai
    elif "llama" in model_name:
        client = client_llama
    
    while True:
        try:
            # 發送請求
            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are a senior Python engineer. Provide code solutions for the given problem. Wrap only the main code in <code> </code> tags, while auxiliary or unrelated code does not need wrapping."},
                    {
                        "role": "user",
                        "content": repair_prompt
                    }
                ],
                model = model_name,
                temperature=0.7,
                top_p=1.0,
            )
            # 如果沒有錯誤，返回結果
            return response.choices[0].message.content
        
        except Exception as e:
            print(f"Error: {e}, retrying in 5 seconds...")
            time.sleep(90)
            
            if "429" in str(e): # 切換到下一個 API key
                time.sleep(900)  # 暫停一下再切換
            elif "400" in str(e): #被鎖了
                print("blocked")
                sys.exit()


def generate_feedback(prompt, code, error_msg, model_name):
    feedback_prompt = f"""The following Python function generated from this prompt:

                        {prompt}

                        has failed some tests. The code is:

                        {code}

                        Here is the error message:

                        {error_msg}

                        Please explain what went wrong with the code and suggest how to fix it."""
    
    if "gpt" in model_name:
        client = client_openai
    elif "llama" in model_name:
        client = client_llama

    while True:
        try:
            # 發送請求
            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are a senior Python engineer"},
                    {
                        "role": "user",
                        "content": feedback_prompt
                    }
                ],
                model = model_name,
                temperature=0.7,
                top_p=1.0,
            )
            # 如果沒有錯誤，返回結果
            return response.choices[0].message.content
        
        except Exception as e:
            print(f"Error: {e}, retrying in 5 seconds...")
            time.sleep(90)
            
            if "429" in str(e): # 切換到下一個 API key
                time.sleep(900)  # 暫停一下再切換
            elif "400" in str(e): #被鎖了
                print("blocked")
                sys.exit()


def calulate_pass_at_one(fileanme):
    while True:
        try:
            results = evaluate_functional_correctness(fileanme)
            print(f"Pass@1: {results['pass@1']:.4f}")
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(5)