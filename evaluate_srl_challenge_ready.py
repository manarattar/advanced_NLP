import json
from collections import defaultdict
from typing import List, Dict, Any, Tuple

import joblib
import spacy
from spacy.tokens import Doc


# =========================================================
# Hardcoded paths: edit if needed
# =========================================================
DATASET_PATH = "srl_challenge_dataset.json"
MODEL_PACKAGE_PATH = "srl_model_package.joblib"
PREDICTIONS_OUTPUT_PATH = "logreg_challenge_predictions.json"
EVALUATION_OUTPUT_PATH = "logreg_challenge_evaluation.json"

PAIRWISE_TESTS = {
    "Active-Passive Alternation",
    "Dative Alternation",
}


# =========================================================
# Load SpaCy model
# =========================================================
nlp = spacy.load("en_core_web_sm")


# =========================================================
# Exact feature extraction from the notebook
# =========================================================
def spacy_parse_from_tokens(tokens: List[str]) -> Doc:
    doc = Doc(nlp.vocab, words=tokens)
    for _, component in nlp.pipeline:
        doc = component(doc)
    return doc


def dependency_path(doc: Doc, src_i: int, tgt_i: int) -> str:
    if src_i == tgt_i:
        return "SELF"

    def get_ancestors(index: int) -> List[int]:
        ancestors = [index]
        visited = {index}
        current = index
        while doc[current].head.i != current:
            current = doc[current].head.i
            if current in visited:
                break
            ancestors.append(current)
            visited.add(current)
        return ancestors

    src_ancestors = get_ancestors(src_i)
    tgt_ancestors = get_ancestors(tgt_i)
    tgt_set = set(tgt_ancestors)

    lca = None
    for node in src_ancestors:
        if node in tgt_set:
            lca = node
            break

    if lca is None:
        return "NO_PATH"

    up_parts = []
    current = src_i
    while current != lca:
        token = doc[current]
        up_parts.append(f"{token.dep_}↑")
        current = token.head.i

    down_nodes = []
    current = tgt_i
    while current != lca:
        down_nodes.append(current)
        current = doc[current].head.i
    down_nodes.reverse()

    down_parts = []
    for node in down_nodes:
        down_parts.append(f"{doc[node].dep_}↓")

    path = "".join(up_parts) + "".join(down_parts)
    if path.endswith(("↑", "↓")):
        path = path[:-1]
    if path == "":
        return "SELF"
    return path


def extract_features_for_example(ex: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
    tokens = ex["tokens"]
    predicate_index = ex["predicate_index"]
    labels = ex["labels"]

    doc = spacy_parse_from_tokens(tokens)
    predicate_lemma = doc[predicate_index].lemma_.lower()

    features = []
    for i, token in enumerate(doc):
        dep_path = dependency_path(doc, i, predicate_index)
        dep_feature = f"{dep_path}+predicate={predicate_lemma}"
        token_lemma = token.lemma_.lower()
        is_descendant = predicate_index in [ancestor.i for ancestor in token.ancestors]

        feature_dict = {
            "dep_path_predicate": dep_feature,
            "token_lemma": token_lemma,
            "is_descendant_of_predicate": is_descendant
        }
        features.append(feature_dict)

    return features, labels


def predict_srl_labels(tokens: List[str], predicate_index: int, model, vectorizer) -> List[str]:
    dummy_example = {
        "tokens": tokens,
        "predicate_index": predicate_index,
        "predicate_sense": "_",
        "labels": ["O"] * len(tokens)
    }

    X_dict, _ = extract_features_for_example(dummy_example)
    X = vectorizer.transform(X_dict)
    predictions = model.predict(X).tolist()
    return predictions


# =========================================================
# Challenge-set utilities
# =========================================================
def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_grouped_dataset(flat_dataset: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Convert the flat dataset list into a dict grouped by test_name.

    For paired tests, assign pair_id automatically by grouping
    consecutive items: (0,1), (2,3), ...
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
                instance_copy["pair_id"] = idx // 2 + 1
            else:
                instance_copy["pair_id"] = None
            processed_instances.append(instance_copy)

        dataset_by_test[test_name] = {"instances": processed_instances}

    return dataset_by_test


def predict_instance(instance: Dict[str, Any], model, vectorizer) -> Dict[str, Any]:
    tokens = instance["sentence"]
    predicate_index = instance["predicate_index"]
    target_index = instance["target_index"]
    gold_label = instance["gold_label"]

    predicted_labels = predict_srl_labels(tokens, predicate_index, model, vectorizer)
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


def run_predictions(dataset: Dict[str, Any], model, vectorizer) -> Dict[str, Any]:
    predictions = {}
    for test_name, test_data in dataset.items():
        predictions[test_name] = {
            "instances": []
        }

        for instance in test_data["instances"]:
            pred = predict_instance(instance, model, vectorizer)
            predictions[test_name]["instances"].append(pred)

    return predictions


def evaluate_predictions(predictions: Dict[str, Any]) -> Dict[str, Any]:
    evaluation = {
        "summary": {},
        "tests": {}
    }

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
    print("=== SRL Challenge Evaluation Summary ===")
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
    print("Loading dataset and model...")
    flat_dataset = load_json(DATASET_PATH)
    dataset = build_grouped_dataset(flat_dataset)

    package = joblib.load(MODEL_PACKAGE_PATH)
    model = package["model"]
    vectorizer = package["vectorizer"]

    print("Running predictions...")
    predictions = run_predictions(dataset, model, vectorizer)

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