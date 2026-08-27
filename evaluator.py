import numpy as np


class RecommendationEvaluator:
    """Calculates Evaluation Metrics: Precision@K, Recall@K, and RMSE."""

    @staticmethod
    def calculate_rmse(actual_ratings, predicted_ratings):
        actual = np.array(actual_ratings)
        predicted = np.array(predicted_ratings)
        return round(float(np.sqrt(np.mean((actual - predicted) ** 2))), 3)

    @staticmethod
    def calculate_precision_recall_at_k(recommended_ids, relevant_ids, k=3):
        rec_k = recommended_ids[:k]
        relevant_set = set(relevant_ids)
        recommended_set = set(rec_k)

        hits = len(recommended_set.intersection(relevant_set))
        precision = round(hits / k, 3) if k > 0 else 0.0
        recall = round(hits / len(relevant_set), 3) if len(relevant_set) > 0 else 0.0

        return precision, recall