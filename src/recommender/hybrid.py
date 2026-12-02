"""Collaborative filtering on synthetic users. Used by evaluator.py for offline comparison."""

import random
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class CollaborativeRecommender:
    """User-user collaborative filtering over synthetic interactions."""

    def __init__(self):
        csv_path = Path("data/processed/cleaned_courses.csv")
        self.courses_df = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()

    def generate_synthetic_users(self, n_users: int = 100, seed: int = 42) -> pd.DataFrame:
        """Create synthetic user-course interaction data for collaborative filtering."""
        random.seed(seed)
        np.random.seed(seed)

        if self.courses_df.empty:
            return pd.DataFrame()

        interactions = []
        categories = self.courses_df['category'].unique()

        for user_id in range(n_users):
            preferred_cats = random.sample(list(categories), min(random.randint(1, 2), len(categories)))
            n_courses = random.randint(3, 10)

            cat_courses = self.courses_df[self.courses_df['category'].isin(preferred_cats)]
            if len(cat_courses) < n_courses:
                other = self.courses_df[~self.courses_df['category'].isin(preferred_cats)]
                selected = pd.concat([cat_courses, other.sample(min(n_courses - len(cat_courses), len(other)))])
            else:
                selected = cat_courses.sample(n_courses)

            for _, course in selected.iterrows():
                mu = 4.2 if course['category'] in preferred_cats else 3.5
                rating = np.clip(np.random.normal(mu, 0.5 if mu == 4.2 else 0.8), 1, 5)
                interactions.append({
                    'user_id': f'user_{user_id}',
                    'course_name': course['course_name'],
                    'course_idx': course.name,
                    'category': course['category'],
                    'rating': round(rating, 1),
                    'interaction_type': random.choice(['enrolled', 'completed', 'completed']),
                })

        return pd.DataFrame(interactions)

    def build_user_item_matrix(self, interactions_df: pd.DataFrame) -> np.ndarray:
        """Pivot interactions into a user × course rating matrix."""
        pivot = interactions_df.pivot_table(
            index='user_id', columns='course_name', values='rating', aggfunc='mean'
        ).fillna(0)
        self._user_ids = pivot.index.tolist()
        self._course_names_cf = pivot.columns.tolist()
        return pivot.values

    def recommend_user_user(self, user_interactions: Dict[str, float],
                             interactions_df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
        """Recommend courses based on ratings from the most similar users."""
        matrix = self.build_user_item_matrix(interactions_df)

        user_vector = np.zeros(len(self._course_names_cf))
        for course, rating in user_interactions.items():
            if course in self._course_names_cf:
                user_vector[self._course_names_cf.index(course)] = rating

        if user_vector.sum() == 0:
            return pd.DataFrame()

        user_sims = cosine_similarity([user_vector], matrix)[0]
        top_users = np.argsort(user_sims)[::-1][:20]

        predicted = np.zeros(len(self._course_names_cf))
        sim_sum = np.zeros(len(self._course_names_cf))
        for uid in top_users:
            sim = user_sims[uid]
            if sim > 0:
                for cid in range(len(self._course_names_cf)):
                    if matrix[uid, cid] > 0:
                        predicted[cid] += sim * matrix[uid, cid]
                        sim_sum[cid] += sim

        mask = sim_sum > 0
        predicted[mask] /= sim_sum[mask]

        for course in user_interactions:
            if course in self._course_names_cf:
                predicted[self._course_names_cf.index(course)] = 0

        top_idxs = np.argsort(predicted)[::-1][:n]
        results = []
        for idx in top_idxs:
            if predicted[idx] > 0:
                name = self._course_names_cf[idx]
                match = self.courses_df[self.courses_df['course_name'] == name]
                if not match.empty:
                    row = match.iloc[0]
                    results.append({
                        'course_name': name,
                        'predicted_rating': round(predicted[idx], 2),
                        'difficulty_level': row.get('difficulty_level', 'Mixed'),
                        'category': row.get('category', ''),
                        'rating': row.get('course_rating', 0),
                        'university': row.get('university', ''),
                    })
        return pd.DataFrame(results)
