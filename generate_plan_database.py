# mymethod/generate_prompts.py
import os
import json
import argparse
from dotenv import load_dotenv
from human_eval.data import read_problems
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer
from groq import Groq
from utils.plan_database import generate_plan_database


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="data")
    parser.add_argument("--num_clusters", type=int, default=3)
    parser.add_argument("--num_demonstrations", type=int, default=5)
    args = parser.parse_args()

    load_dotenv()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    problems = read_problems()

    dataset = [
        {"question": problems[eid]["prompt"], "context": "", "answer": problems[eid]["canonical_solution"]}
        for eid in problems
    ]

    print("Encoding questions and contexts...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    inputs = [f"{item['question']} {item['context']}" for item in dataset]
    embeddings = model.encode(inputs, convert_to_tensor=True)

    print("Clustering...")
    kmeans = KMeans(n_clusters=args.num_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(embeddings.cpu().numpy())
    distances = kmeans.transform(embeddings.cpu().numpy())

    clusters = {i: [] for i in range(args.num_clusters)}
    for idx, label in enumerate(cluster_labels):
        dataset[idx]["distance_to_center"] = float(distances[idx][label])
        clusters[label].append(dataset[idx])

    for cluster_id in clusters:
        clusters[cluster_id] = sorted(clusters[cluster_id], key=lambda x: x["distance_to_center"])
        print(f"Cluster {cluster_id} size: {len(clusters[cluster_id])}")

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "clusters.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(clusters, f, ensure_ascii=False, indent=4)

    print(f"Clusters saved to {output_path}")
    print("Generating prompts...")
    print("=====================================")
    for cid, data in clusters.items():
        print(f"Processing cluster {cid}...")
        generate_plan_database(data, args.output_dir, args.num_demonstrations, client=client, Debug=False)
    print("=====================================")
    print("Prompt generation done.")


if __name__ == "__main__":
    main()