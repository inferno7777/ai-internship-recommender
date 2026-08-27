from recommender import InternshipRecommender
from evaluator import RecommendationEvaluator


def main():
    engine = InternshipRecommender()
    student_id = 'S001'

    print("==================================================")
    print("   AI INTERNSHIP RECOMMENDER (Task: AI-SS-002)   ")
    print("==================================================\n")

    print(f"🎯 Student Profile: {student_id}")

    print("\n1. Collaborative Filtering:")
    print(engine.collaborative_filtering(student_id))

    print("\n2. Content-Based Filtering:")
    print(engine.content_based_filtering(student_id))

    print("\n3. Hybrid Recommendation:")
    hybrid_recs = engine.hybrid_recommendation(student_id)
    print(hybrid_recs)

    # Evaluation Metrics calculation
    recommended_ids = [r['internship_id'] for r in hybrid_recs]
    relevant_ids = ['I001', 'I004']
    p, r = RecommendationEvaluator.calculate_precision_recall_at_k(recommended_ids, relevant_ids, k=3)
    rmse = RecommendationEvaluator.calculate_rmse([5.0, 4.0], [4.8, 4.2])

    print("\n📊 Model Evaluation:")
    print(f" Precision@3: {p}")
    print(f" Recall@3:    {r}")
    print(f" RMSE:        {rmse}")


if __name__ == "__main__":
    main()