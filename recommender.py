import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from data_loader import DataLoader


class InternshipRecommender:
    """Core Recommendation Engine implementing Collaborative, Content-Based, and Hybrid filtering."""

    def __init__(self):
        self.students_df = DataLoader.get_students_df()
        self.internships_df = DataLoader.get_internships_df()
        self.ratings_df = DataLoader.get_ratings_df()
        self.user_item_matrix = self._create_user_item_matrix()

    def _create_user_item_matrix(self):
        return self.ratings_df.pivot(
            index='student_id',
            columns='internship_id',
            values='rating'
        ).fillna(0)

    def collaborative_filtering(self, student_id, top_n=3):
        if student_id not in self.user_item_matrix.index:
            return []

        student_ratings = self.user_item_matrix.loc[student_id]
        similarities = cosine_similarity([student_ratings], self.user_item_matrix.values)[0]
        similar_students = np.argsort(similarities)[::-1][1:6]

        recommendations = {}
        for idx in similar_students:
            similar_student_id = self.user_item_matrix.index[idx]
            similar_ratings = self.user_item_matrix.loc[similar_student_id]

            for internship, rating in similar_ratings.items():
                if student_ratings[internship] == 0 and rating > 0:
                    recommendations.setdefault(internship, []).append(rating)

        avg_recommendations = {k: np.mean(v) for k, v in recommendations.items()}
        sorted_recs = sorted(avg_recommendations.items(), key=lambda x: x[1], reverse=True)[:top_n]

        result = []
        for internship_id, score in sorted_recs:
            internship = self.internships_df[self.internships_df['internship_id'] == internship_id].iloc[0]
            result.append({
                'internship_id': internship_id,
                'title': internship['title'],
                'domain': internship['domain'],
                'score': round(float(score), 2),
                'method': 'Collaborative'
            })
        return result

    def content_based_filtering(self, student_id, top_n=3):
        if student_id not in self.students_df['student_id'].values:
            return []

        student = self.students_df[self.students_df['student_id'] == student_id].iloc[0]

        internship_texts = [
            ' '.join(row['required_skills']) + ' ' + row['domain']
            for _, row in self.internships_df.iterrows()
        ]

        vectorizer = TfidfVectorizer()
        internship_vectors = vectorizer.fit_transform(internship_texts)

        student_skills = ' '.join(student['skills']) + ' ' + student['domain']
        student_vector = vectorizer.transform([student_skills])

        similarities = cosine_similarity(student_vector, internship_vectors)[0]
        top_indices = np.argsort(similarities)[::-1][:top_n]

        result = []
        for idx in top_indices:
            internship = self.internships_df.iloc[idx]
            result.append({
                'internship_id': internship['internship_id'],
                'title': internship['title'],
                'domain': internship['domain'],
                'score': round(float(similarities[idx]), 3),
                'method': 'Content-Based'
            })
        return result

    def hybrid_recommendation(self, student_id, top_n=3, weight_collab=0.6, weight_content=0.4):
        collab_recs = self.collaborative_filtering(student_id, top_n=top_n * 2)
        content_recs = self.content_based_filtering(student_id, top_n=top_n * 2)

        combined = {}
        for rec in collab_recs:
            combined[rec['internship_id']] = {
                'title': rec['title'],
                'domain': rec['domain'],
                'score': rec['score'] * weight_collab
            }

        for rec in content_recs:
            iid = rec['internship_id']
            if iid in combined:
                combined[iid]['score'] += rec['score'] * weight_content
            else:
                combined[iid] = {
                    'title': rec['title'],
                    'domain': rec['domain'],
                    'score': rec['score'] * weight_content
                }

        sorted_recs = sorted(combined.items(), key=lambda x: x[1]['score'], reverse=True)[:top_n]

        return [
            {
                'internship_id': iid,
                'title': data['title'],
                'domain': data['domain'],
                'score': round(data['score'], 3),
                'method': 'Hybrid'
            }
            for iid, data in sorted_recs
        ]
    