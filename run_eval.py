import sys
sys.path.insert(0, '.')
 
from src.vector_store import CropRAGVectorStore
from src.evaluator import evaluate_retrieval
 
store = CropRAGVectorStore()
 
results = evaluate_retrieval(
    store,
    features_path="./data/processed/features.npy",
    labels_path="./data/processed/labels.npy",
    metadata_path="./data/processed/metadata.json",
    top_k=5,
)
 
print(f"Overall accuracy : {results['overall_accuracy']:.1%}")
print(f"Mean confidence  : {results['mean_confidence']:.1%}")
print()
print(f"{'Class':<38} {'Accuracy':>9}  {'Count':>6}")
print("-" * 58)
 
for cls in results["unique_classes"]:
    idx  = results["unique_classes"].index(cls)
    name = results["class_names"][idx]
    acc  = results["per_class_accuracy"][cls]
    cnt  = results["per_class_counts"][cls]
    print(f"{name:<38} {acc:>9.1%}  {cnt:>6}")