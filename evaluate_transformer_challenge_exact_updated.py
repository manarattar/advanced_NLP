import json
from collections import defaultdict
from typing import Dict, Any, List

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification


DATASET_PATH = "srl_challenge_dataset.json"
MODEL_DIR = "srl_model"
BASE_MODEL = "distilbert-base-uncased"
PREDICTIONS_OUTPUT_PATH = "transformer_challenge_predictions.json"
EVALUATION_OUTPUT_PATH = "transformer_challenge_evaluation.json"
MAX_LENGTH = 256

PAIRWISE_TESTS = {
    "Active-Passive Alternation",
    "Dative Alternation",
}


def mark_predicate(tokens, predicate_index, start_token='[PRED]', end_token='[/PRED]'):
    marked_tokens, original_positions = [], []
    for i, tok in enumerate(tokens):
        if i == predicate_index:
            marked_tokens.extend([start_token, tok, end_token])
            original_positions.extend([None, i, None])
        else:
            marked_tokens.append(tok)
            original_positions.append(i)
    return marked_tokens, original_positions


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_grouped_dataset(flat_dataset: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Convert the flat JSON list into a grouped structure by test_name.

    For pairwise tests such as active-passive and dative alternation,
    assign pair_id automatically by grouping consecutive instances in pairs.
    """
    grouped = defaultdict(list)
    for instance in flat_dataset:
        grouped[instance["test_name"]].append(instance)

    dataset_by_test = {}
    for test_name, instances in grouped.items():
        processed_instances = []

        for idx, instance in enumerate(instances):
            instance_copy = dict(instance)

            if test_name in PAIRWISE_TESTS:
                # Pair consecutive instances: (0,1), (2,3), ...
                instance_copy["pair_id"] = idx // 2 + 1
            else:
                instance_copy["pair_id"] = None

            processed_instances.append(instance_copy)

        dataset_by_test[test_name] = {
            "instances": processed_instances
        }

    return dataset_by_test


def predict_srl_labels(sentence_tokens, predicate_index, model, tokenizer):
    marked_tokens, original_positions = mark_predicate(sentence_tokens, predicate_index)

    encoded = tokenizer(
        marked_tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors='pt'
    )

    if "token_type_ids" in encoded:
        encoded.pop("token_type_ids")

    encoded = {k: v.to(model.device) for k, v in encoded.items()}

    id_to_label = model.config.id2label

    model.eval()
    with torch.no_grad():
        outputs = model(**encoded)
        pred_ids = outputs.logits.argmax(dim=-1).squeeze(0).cpu().tolist()

    aligned = tokenizer(
        marked_tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=MAX_LENGTH
    )
    word_ids = aligned.word_ids()

    token_predictions = [None] * len(sentence_tokens)
    previous_word_id = None

    for pred_id, word_id in zip(pred_ids, word_ids):
        if word_id is None:
            previous_word_id = word_id
            continue

        original_token_idx = original_positions[word_id]
        if original_token_idx is None:
            previous_word_id = word_id
            continue

        if word_id != previous_word_id and token_predictions[original_token_idx] is None:
            token_predictions[original_token_idx] = id_to_label[int(pred_id)]
        previous_word_id = word_id

    return [lab if lab is not None else 'O' for lab in token_predictions]


def predict_instance(instance: Dict[str, Any], model, tokenizer) -> Dict[str, Any]:
    tokens = instance["sentence"]
    predicate_index = instance["predicate_index"]
    target_index = instance["target_index"]
    gold_label = instance["gold_label"]

    predicted_labels = predict_srl_labels(tokens, predicate_index, model, tokenizer)
    predicted_target_label = predicted_labels[target_index]

    return {
        "test_id": instance["test_id"],
        "test_name": instance["test_name"],
        "pair_id": instance.get("pair_id"),
        "sentence": tokens,
        "predicate_index": predicate_index,
        "predicate": instance["predicate"],
        "target_index": target_index,
        "target_text": instance["target_text"],
        "gold_label": gold_label,
        "predicted_label": predicted_target_label,
        "correct": predicted_target_label == gold_label,
        "predicted_labels_full": predicted_labels
    }


def run_predictions(dataset: Dict[str, Any], model, tokenizer) -> Dict[str, Any]:
    predictions = {}

    for test_name, test_data in dataset.items():
        predictions[test_name] = {
            "instances": []
        }

        for instance in test_data["instances"]:
            pred = predict_instance(instance, model, tokenizer)
            predictions[test_name]["instances"].append(pred)

    return predictions


def evaluate_predictions(predictions: Dict[str, Any]) -> Dict[str, Any]:
    evaluation = {"summary": {}, "tests": {}}

    total_instances = 0
    total_correct = 0

    for test_name, test_data in predictions.items():
        instances = test_data["instances"]
        n = len(instances)
        n_correct = sum(1 for x in instances if x["correct"])
        n_fail = n - n_correct
        acc = n_correct / n if n else 0.0
        failure_rate = n_fail / n if n else 0.0

        pair_level = None
        pair_ids = [x.get("pair_id") for x in instances if x.get("pair_id") is not None]
        if pair_ids:
            grouped = {}
            for x in instances:
                pid = x.get("pair_id")
                if pid is None:
                    continue
                grouped.setdefault(pid, []).append(x)

            pair_total = len(grouped)
            pair_correct = sum(1 for items in grouped.values() if all(y["correct"] for y in items))
            pair_fail = pair_total - pair_correct
            pair_level = {
                "pair_total": pair_total,
                "pair_correct": pair_correct,
                "pair_failure_rate": round(pair_fail / pair_total, 4) if pair_total else 0.0
            }

        evaluation["tests"][test_name] = {
            "total_instances": n,
            "correct_instances": n_correct,
            "failed_instances": n_fail,
            "accuracy": round(acc, 4),
            "failure_rate": round(failure_rate, 4),
            "pair_level": pair_level,
            "errors": [
                {
                    "test_id": x["test_id"],
                    "pair_id": x.get("pair_id"),
                    "target_text": x["target_text"],
                    "gold_label": x["gold_label"],
                    "predicted_label": x["predicted_label"]
                }
                for x in instances if not x["correct"]
            ]
        }

        total_instances += n
        total_correct += n_correct

    total_fail = total_instances - total_correct
    evaluation["summary"] = {
        "total_tests": len(predictions),
        "total_instances": total_instances,
        "total_correct": total_correct,
        "total_failed": total_fail,
        "overall_accuracy": round(total_correct / total_instances, 4) if total_instances else 0.0,
        "overall_failure_rate": round(total_fail / total_instances, 4) if total_instances else 0.0
    }

    return evaluation


def print_summary(evaluation: Dict[str, Any]) -> None:
    print("=== Transformer SRL Challenge Evaluation Summary ===")
    print(f"Total tests: {evaluation['summary']['total_tests']}")
    print(f"Total instances: {evaluation['summary']['total_instances']}")
    print(f"Total correct: {evaluation['summary']['total_correct']}")
    print(f"Total failed: {evaluation['summary']['total_failed']}")
    print(f"Overall accuracy: {evaluation['summary']['overall_accuracy']:.4f}")
    print(f"Overall failure rate: {evaluation['summary']['overall_failure_rate']:.4f}")
    print()

    for test_name, res in evaluation["tests"].items():
        print(test_name)
        print(f"  accuracy: {res['accuracy']:.4f}")
        print(f"  failure_rate: {res['failure_rate']:.4f}")
        print(f"  correct: {res['correct_instances']} / {res['total_instances']}")
        if res["pair_level"] is not None:
            print(f"  pair_failure_rate: {res['pair_level']['pair_failure_rate']:.4f}")
        print()


def main():
    print("Loading dataset and transformer model...")
    flat_dataset = load_json(DATASET_PATH)
    dataset = build_grouped_dataset(flat_dataset)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[PRED]", "[/PRED]"]})

    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)

    # Important in case the trained model expects the added special tokens
    model.resize_token_embeddings(len(tokenizer))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    print(f"Using device: {device}")
    print(f"Base tokenizer: {BASE_MODEL}")
    print("Running predictions...")
    predictions = run_predictions(dataset, model, tokenizer)

    print("Evaluating predictions...")
    evaluation = evaluate_predictions(predictions)

    with open(PREDICTIONS_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    with open(EVALUATION_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2, ensure_ascii=False)

    print_summary(evaluation)
    print(f"Saved predictions to {PREDICTIONS_OUTPUT_PATH}")
    print(f"Saved evaluation to {EVALUATION_OUTPUT_PATH}")


if __name__ == "__main__":
    main()