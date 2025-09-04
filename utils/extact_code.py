import json
import re
import os
import argparse


# original code


def extract_best_code(text):
    pattern = r"```(?:\s*python\s*)?\n?(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL | re.IGNORECASE)

    if not matches:
        return text.strip()

    if len(matches) == 1:
        return matches[0].strip()

    # Step 1: 選出包含 def 的程式碼區塊
    def_blocks = [code for code in matches if 'def ' in code]
    if len(def_blocks) == 1:
        return def_blocks[0].strip()

    # Step 2: 選出包含 def 和 return 的程式碼區塊
    def_return_blocks = [code for code in def_blocks if 'return' in code]
    if len(def_return_blocks) == 1:
        return def_return_blocks[0].strip()

    # Step 3: 選擇內容最長的程式碼區塊
    longest_block = max(matches, key=lambda x: len(x))
    return longest_block.strip()


def extract_code_tag(text: str) -> str:
    # 找到所有符合的 <code> 和 </code> 標籤內容
    matches = re.findall(r"<code>(.*?)</code>", text, re.DOTALL)
    if len(matches) == 1:
        return matches[0]
    else:
        return extract_best_code(text)



def read_jsonl_file(filename):
    """
    讀取 JSONL 格式的檔案，每行解析為一個 JSON 物件。

    Args:
        filename (str): JSONL 檔案名稱。

    Returns:
        list: 包含每行 JSON 資料的列表。
    """
    data = []
    with open(filename, 'r') as f:
        for line in f:
            if line.strip():  # 確保跳過空行
                data.append(json.loads(line))  # 將每行 JSON 字串解析為字典
    return data

def process_jsonl(input_path, inplace=True, extract_mode="extract_code_tag"):
    if not inplace:
        # output_path = "processed_" + str(input_path)
        dir_path = os.path.dirname(input_path)
        base_name = os.path.basename(input_path)
        output_path = os.path.join(dir_path, f"processed_{base_name}")
    else:
        output_path = input_path

    if extract_mode == "extract_code_tag":
        extract_code = extract_code_tag
    else:
        extract_code = extract_best_code
 


    """ 讀取 JSONL，提取程式碼，寫入新 JSONL 檔案 """
    with open(input_path, "r", encoding="utf-8") as file:
        lines = file.readlines()
    
    with open(output_path, "w", encoding="utf-8") as out_file:
        for line in lines:
            data = json.loads(line)
            extracted_code = extract_code(data["completion"])
            if extracted_code:
                data["completion"] = extracted_code  # 用提取的程式碼覆蓋原內容
            json.dump(data, out_file, ensure_ascii=False)
            out_file.write("\n")
    return output_path

def filter_jsonl(input_path):
    output_path = input_path

    """ 讀取 JSONL，提取程式碼，寫入新 JSONL 檔案 """
    with open(input_path, "r", encoding="utf-8") as file:
        lines = file.readlines()
    results = {}
    for line in lines:
        data = json.loads(line)
        results[data["task_id"]] = data

    with open(output_path, "w", encoding="utf-8") as out_file:
        for k, v in results.items():
            json.dump(v, out_file, ensure_ascii=False)
            out_file.write("\n")
    return output_path

if __name__ == "__main__":
    # 使用範例
    parser = argparse.ArgumentParser()
    parser.add_argument("-I", "--input_file", type=str)

    args = parser.parse_args()
    input_file = args.input_file
    # print(input_file)
    print(process_jsonl(input_file, inplace=False))
    print("Done!")