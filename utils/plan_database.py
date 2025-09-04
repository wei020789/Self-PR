import json
import os

def prompt_generation(meta_prompt, client):
    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": meta_prompt}
        ],
        model="llama3-70b-8192",
        max_tokens=1000,
        temperature=0.0,
        top_p=1.0,
    )
    return chat_completion.choices[0].message.content


def generate_plan_database(cluster_data, file_path, num_demonstrations=5, client=None, Debug=False):
    file_name = os.path.join(file_path, 'plan_database.jsonl')
    os.makedirs(os.path.dirname(file_name), exist_ok=True)

    example_pairs = "\n".join(
        [f"Qustion: {cd['question']}\nAnswer: {cd['answer']}" for cd in cluster_data[:num_demonstrations]]
    )
    prompts = []

    print(f" - Generating prompt 1...")
    meta_prompt_1 = (
        "Below are several examples of question-answer pairs. "
        "Your task is to analyze these examples and generate a single, generalized instruction. "
        "Focus on identifying patterns and extracting the core reasoning process needed. "
        "Reply with only the generated instruction.\n\n"
        f"'''\n{example_pairs}\n'''\n"
    )
    prompts.append(prompt_generation(meta_prompt_1, client))

    print(f" - Generating prompt 2...")
    meta_prompt_2 = (
        "Below are several examples of question-answer pairs. "
        "Your task is to generate an instruction that guides answering similar questions effectively. "
        "Reply with only the generated instruction.\n\n"
        f"'''\n{example_pairs}\n'''\n"
    )
    prompts.append(prompt_generation(meta_prompt_2, client))

    print(f" - Generating prompt 3...")
    meta_prompt_3 = (
        "Below are several examples of question-answer pairs. "
        "Generate a creative instruction to guide answering similar questions. "
        "Reply with only the generated instruction.\n\n"
        f"'''\n{example_pairs}\n'''\n"
    )
    prompts.append(prompt_generation(meta_prompt_3, client))

    if Debug:
        for p in prompts:
            print(p)
    else:
        with open(file_name, 'a') as f:
            for p in prompts:
                f.write(json.dumps(p) + '\n')

