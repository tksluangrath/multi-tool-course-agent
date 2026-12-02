"""Content-based recommendations: semantic search, skill overlap, and beginner-to-advanced paths."""

import sys
import ast
import pandas as pd
from typing import List, Dict
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))
sys.path.insert(0, str(Path(__file__).parent))

from database import DatabaseManager
from embeddings import EmbeddingManager


class ContentBasedRecommender:
    """Content-based course recommendation engine."""

    DIFFICULTY_ORDER = {'Beginner': 0, 'Intermediate': 1, 'Advanced': 2, 'Mixed': 1}

    def __init__(self, db: DatabaseManager = None, em: EmbeddingManager = None):
        """Initialize recommender with database and embedding managers."""
        self.db = db or DatabaseManager()
        self.em = em or EmbeddingManager()

        # Load course data for skill-based recommendations
        csv_path = Path("data/processed/cleaned_courses.csv")
        if csv_path.exists():
            self.courses_df = pd.read_csv(csv_path)
            # Parse skills from string representation
            if 'extracted_skills' in self.courses_df.columns:
                self.courses_df['skills_list'] = self.courses_df['extracted_skills'].apply(
                    self._parse_skills
                )
            else:
                self.courses_df['skills_list'] = [[] for _ in range(len(self.courses_df))]
        else:
            self.courses_df = pd.DataFrame()

    @staticmethod
    def _parse_skills(skills_raw) -> List[str]:
        """Parse skills from various formats."""
        if pd.isna(skills_raw):
            return []
        if isinstance(skills_raw, list):
            return skills_raw
        try:
            return ast.literal_eval(str(skills_raw))
        except (ValueError, SyntaxError):
            return [s.strip() for s in str(skills_raw).split(',') if s.strip()]

    def recommend_similar(self, course_name: str, n: int = 10) -> pd.DataFrame:
        """Find courses similar to a given course using semantic search.

        Args:
            course_name: Name of the course to find similar ones for
            n: Number of recommendations

        Returns:
            DataFrame with recommended courses and similarity scores
        """
        results = self.em.search_courses(course_name, n_results=n + 1)

        # Remove the query course itself if it appears in results
        if not results.empty:
            results = results[results['course_name'].str.lower() != course_name.lower()]

        return results.head(n)

    def recommend_by_interests(self, interests: str, n: int = 10,
                                difficulty: str = None) -> pd.DataFrame:
        """Recommend courses based on free-text interests.

        Args:
            interests: Natural language description of what the user wants to learn
            n: Number of recommendations
            difficulty: Optional difficulty filter

        Returns:
            DataFrame with recommended courses
        """
        return self.em.search_courses(
            interests, n_results=n, difficulty=difficulty
        )

    def recommend_by_skills(self, target_skills: List[str], n: int = 10,
                             difficulty: str = None) -> pd.DataFrame:
        """Recommend courses that teach specific skills.

        Args:
            target_skills: List of skills the user wants to learn
            n: Number of recommendations
            difficulty: Optional difficulty filter

        Returns:
            DataFrame with recommended courses ranked by skill match
        """
        if self.courses_df.empty:
            # Fall back to semantic search
            query = ", ".join(target_skills)
            return self.em.search_courses(query, n_results=n, difficulty=difficulty)

        target_set = set(s.lower() for s in target_skills)

        # Score each course by how many target skills it covers
        scores = []
        for _, row in self.courses_df.iterrows():
            course_skills = set(s.lower() for s in row.get('skills_list', []))
            overlap = target_set & course_skills
            if overlap:
                scores.append({
                    'course_name': row['course_name'],
                    'difficulty_level': row.get('difficulty_level', 'Mixed'),
                    'category': row.get('category', ''),
                    'rating': row.get('course_rating', 0),
                    'university': row.get('university', ''),
                    'skill_match_count': len(overlap),
                    'matched_skills': list(overlap),
                    'total_skills': len(course_skills),
                    'skill_match_ratio': len(overlap) / len(target_set) if target_set else 0
                })

        if not scores:
            # Fall back to semantic search
            query = ", ".join(target_skills)
            return self.em.search_courses(query, n_results=n, difficulty=difficulty)

        result_df = pd.DataFrame(scores)

        # Filter by difficulty if specified
        if difficulty:
            result_df = result_df[result_df['difficulty_level'] == difficulty]

        # Sort by skill match ratio, then rating
        result_df = result_df.sort_values(
            ['skill_match_ratio', 'rating'],
            ascending=[False, False]
        )

        return result_df.head(n)

    def _attach_hours(self, df: pd.DataFrame) -> pd.DataFrame:
        """Attach estimated_hours and learning_product from the courses CSV."""
        df = df.copy()
        for col in ['estimated_hours', 'learning_product']:
            if not self.courses_df.empty and col in self.courses_df.columns:
                col_map = self.courses_df.set_index('course_name')[col].to_dict()
                df[col] = df['course_name'].map(col_map)
            elif col not in df.columns:
                df[col] = None
        return df

    def recommend_learning_path(self, goal: str, current_skills: List[str] = None,
                                 n_per_level: int = 3) -> Dict[str, pd.DataFrame]:
        """Generate an ordered learning path from beginner to advanced.

        Args:
            goal: What the user wants to achieve (e.g., "become a data scientist")
            current_skills: Skills the user already has
            n_per_level: Number of courses per difficulty level

        Returns:
            Dict with keys 'Beginner', 'Intermediate', 'Advanced', each containing a DataFrame
        """
        from path_graph import LearningPathGraph
        sequencer = LearningPathGraph()

        current_skills = current_skills or []
        current_set = set(s.lower() for s in current_skills)

        path = {}
        for level in ['Beginner', 'Intermediate', 'Advanced']:
            results = self.em.search_courses(
                goal, n_results=n_per_level * 3, difficulty=level
            )

            if results.empty:
                path[level] = pd.DataFrame()
                continue

            # If user has current skills, deprioritize courses covering only known skills
            if current_set and not self.courses_df.empty:
                novelty_scores = []
                for _, row in results.iterrows():
                    match = self.courses_df[
                        self.courses_df['course_name'] == row['course_name']
                    ]
                    if not match.empty:
                        course_skills = set(
                            s.lower() for s in match.iloc[0].get('skills_list', [])
                        )
                        new_skills = course_skills - current_set
                        novelty_scores.append(len(new_skills))
                    else:
                        novelty_scores.append(0)

                results['novelty'] = novelty_scores
                results = results.sort_values(
                    ['novelty', 'similarity_score'], ascending=[False, False]
                )

            level_df = results.head(n_per_level)
            # Attach estimated_hours and sequence within level
            level_df = self._attach_hours(level_df)
            level_df = sequencer.sequence_within_level(level_df)
            path[level] = level_df

        return path

    def _prioritize_skills(self, skills: List[str]) -> List[Dict]:
        """Sort skills foundational-first using difficulty distribution.

        A skill is "foundational" if it appears more often in Beginner courses.
        Returns list of {skill, level} dicts ordered from most foundational to most advanced.
        """
        if self.courses_df.empty or 'difficulty_level' not in self.courses_df.columns:
            return [{'skill': s, 'level': 'unknown'} for s in skills]

        skill_set = set(s.lower() for s in skills)
        skill_diff_score = {}

        DIFF_SCORE = {'Beginner': 0, 'Mixed': 1, 'Intermediate': 1, 'Advanced': 2}

        for _, row in self.courses_df.iterrows():
            course_skills = set(s.lower() for s in row.get('skills_list', []))
            diff_val = DIFF_SCORE.get(row.get('difficulty_level', 'Mixed'), 1)
            for sk in course_skills & skill_set:
                if sk not in skill_diff_score:
                    skill_diff_score[sk] = []
                skill_diff_score[sk].append(diff_val)

        result = []
        for sk in skills:
            sk_lower = sk.lower()
            scores = skill_diff_score.get(sk_lower, [1])
            avg = sum(scores) / len(scores)
            if avg < 0.5:
                level = 'foundational'
            elif avg < 1.5:
                level = 'intermediate'
            else:
                level = 'advanced'
            result.append({'skill': sk, 'level': level, '_score': avg})

        result.sort(key=lambda x: x['_score'])
        for r in result:
            del r['_score']
        return result

    def get_skill_gap(self, goal_skills: List[str],
                       current_skills: List[str]) -> Dict:
        """Analyze the gap between current and goal skills.

        Args:
            goal_skills: Skills needed for the goal
            current_skills: Skills the user already has

        Returns:
            Dict with gap analysis including priority-ordered missing skills
        """
        goal_set = set(s.lower() for s in goal_skills)
        current_set = set(s.lower() for s in current_skills)

        missing = goal_set - current_set
        covered = goal_set & current_set

        # Priority-order the missing skills (foundational first)
        priority_order = self._prioritize_skills(list(missing))

        # Find courses that teach missing skills
        recommendations = self.recommend_by_skills(list(missing), n=10)

        return {
            'goal_skills': list(goal_set),
            'current_skills': list(current_set),
            'missing_skills': list(missing),
            'priority_order': priority_order,
            'covered_skills': list(covered),
            'completion_pct': len(covered) / len(goal_set) * 100 if goal_set else 100,
            'recommended_courses': recommendations
        }

    def get_popular_skills(self, category: str = None, top_n: int = 20) -> List[Dict]:
        """Get the most popular skills across all courses.

        Args:
            category: Optional category filter
            top_n: Number of top skills to return

        Returns:
            List of dicts with skill name and count
        """
        if self.courses_df.empty:
            return []

        df = self.courses_df
        if category:
            df = df[df['category'] == category]

        all_skills = []
        for skills in df['skills_list']:
            if isinstance(skills, list):
                all_skills.extend(s.lower() for s in skills)

        counter = Counter(all_skills)
        return [{'skill': skill, 'count': count} for skill, count in counter.most_common(top_n)]
