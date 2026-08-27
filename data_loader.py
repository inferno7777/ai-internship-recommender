import pandas as pd


class DataLoader:
    """Handles dataset creation and loading for students, internships, and ratings."""

    @staticmethod
    def get_students_df():
        data = {
            'student_id': ['S001', 'S002', 'S003', 'S004', 'S005'],
            'name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
            'skills': [
                ['python', 'machine learning', 'data science'],
                ['java', 'spring boot', 'sql'],
                ['python', 'django', 'javascript'],
                ['python', 'deep learning', 'computer vision'],
                ['java', 'android', 'kotlin']
            ],
            'domain': ['AI', 'Web', 'Web', 'AI', 'Mobile'],
            'experience_level': ['intermediate', 'beginner', 'intermediate', 'advanced', 'beginner']
        }
        return pd.DataFrame(data)

    @staticmethod
    def get_internships_df():
        data = {
            'internship_id': ['I001', 'I002', 'I003', 'I004', 'I005'],
            'title': [
                'AI Intern',
                'Java Developer',
                'Full Stack Developer',
                'Data Scientist',
                'Android Developer'
            ],
            'required_skills': [
                ['python', 'machine learning', 'tensorflow'],
                ['java', 'spring boot', 'sql'],
                ['python', 'django', 'javascript', 'react'],
                ['python', 'data science', 'pandas', 'scikit-learn'],
                ['java', 'android', 'kotlin']
            ],
            'domain': ['AI', 'Web', 'Web', 'AI', 'Mobile'],
            'duration': ['3 months', '6 months', '3 months', '6 months', '3 months']
        }
        return pd.DataFrame(data)

    @staticmethod
    def get_ratings_df():
        data = {
            'student_id': ['S001', 'S001', 'S002', 'S002', 'S003', 'S003', 'S004', 'S004', 'S005'],
            'internship_id': ['I001', 'I003', 'I002', 'I004', 'I001', 'I003', 'I001', 'I004', 'I002'],
            'rating': [5, 4, 5, 3, 4, 5, 5, 4, 3]
        }
        return pd.DataFrame(data)
    