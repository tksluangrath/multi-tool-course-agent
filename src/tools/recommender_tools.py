"""LangChain tools the agent calls. Each returns formatted text for the LLM."""

import math
import sys
from functools import cache
from pathlib import Path
from typing import Annotated
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState, InjectedStore
from langgraph.store.base import BaseStore

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))
sys.path.insert(0, str(Path(__file__).parent.parent / "recommender"))
sys.path.insert(0, str(Path(__file__).parent.parent / "agents"))

from database import DatabaseManager
from content_based import ContentBasedRecommender
from path_graph import LearningPathGraph
from state import CourseAdvisorState


# Shared, read-only instances, created on first use.
@cache
def _get_db():
    return DatabaseManager()


@cache
def _get_content_rec():
    return ContentBasedRecommender(_get_db())


@cache
def _get_path_graph():
    return LearningPathGraph(db=_get_db())


def _search(query, n=5, max_per_category=3):
    """Semantic search, capped at max_per_category courses per category for variety."""
    df = _get_content_rec().recommend_by_interests(query, n=n * 2)
    if df.empty or 'similarity_score' not in df.columns or 'category' not in df.columns:
        return df.head(n)
    df = df.sort_values('similarity_score', ascending=False)
    keep = df.groupby('category', dropna=False).cumcount() < max_per_category
    return df[keep].head(n)


def _learning_path(goal, current_skills=None, n_per_level=3):
    """Beginner/Intermediate/Advanced courses for a goal: pick from 2x candidates, keep the top n."""
    path = _get_content_rec().recommend_learning_path(goal, current_skills, n_per_level=n_per_level * 2)
    return {level: df.head(n_per_level) for level, df in path.items()}


def _split_goal_hours(text, state):
    """Parse 'goal | hours_per_week'. Hours default to the user's profile, then 10."""
    hours = (state or {}).get('hours_per_week', 10.0) or 10.0
    goal = text.strip()
    if "|" in text:
        goal, raw = (p.strip() for p in text.split("|", 1))
        try:
            hours = float(raw)
        except ValueError:
            pass
    return goal, hours


# Store namespace (user_id, RECOMMENDED_NS) holds courses already recommended to a user.
RECOMMENDED_NS = "recommended_courses"


def remember_courses(store, state, names):
    """Save recommended course names for this user. Keyed by name, so repeats dedupe."""
    user_id = (state or {}).get("user_id", "") if state else ""
    if store is None or not user_id or not names:
        return
    ns = (user_id, RECOMMENDED_NS)
    for name in names:
        if name:
            store.put(ns, str(name), {"name": name})


def recalled_courses(store, user_id, limit=30):
    """Return course names previously recommended to this user, newest-ish first."""
    if store is None or not user_id:
        return []
    items = store.search((user_id, RECOMMENDED_NS), limit=limit)
    return [it.value.get("name", it.key) for it in items]


def _names_from_df(df, max_courses=5):
    """Pull up to max_courses course names from a results DataFrame."""
    if df is None or getattr(df, "empty", True) or "course_name" not in df.columns:
        return []
    return [n for n in df["course_name"].head(max_courses).tolist() if n]


def _format_courses(df, max_courses=5):
    """Format a DataFrame of courses into readable text."""
    if df is None or df.empty:
        return "No courses found."

    lines = []
    for i, (_, row) in enumerate(df.head(max_courses).iterrows(), 1):
        name = row.get('course_name', 'Unknown')
        difficulty = row.get('difficulty_level', '')
        category = row.get('category', '')
        rating = row.get('rating', row.get('course_rating', ''))
        university = row.get('university', '')
        score = row.get('similarity_score', '')
        hours = row.get('estimated_hours')

        line = f"{i}. {name}"
        details = []
        if difficulty:
            details.append(f"Level: {difficulty}")
        if category:
            details.append(f"Category: {category}")
        if rating:
            details.append(f"Rating: {rating}")
        if university:
            details.append(f"By: {university}")
        if hours and isinstance(hours, (int, float)) and not math.isnan(hours):
            details.append(f"~{int(hours)} hrs")
        if score and isinstance(score, (int, float)):
            details.append(f"Match: {score:.2f}")

        if details:
            line += f"\n   {', '.join(details)}"
        lines.append(line)

    return "\n".join(lines)


@tool
def search_courses(
    query: str,
    state: Annotated[CourseAdvisorState, InjectedState] = None,
    store: Annotated[BaseStore, InjectedStore] = None,
) -> str:
    """Search for courses using a natural language query. Use this when the user asks
    to find courses on a topic, or wants recommendations based on their interests.

    Args:
        query: What the user wants to learn, e.g. 'machine learning', 'web development with React'
    """
    results = _search(query)
    remember_courses(store, state, _names_from_df(results))
    return _format_courses(results)


@tool
def find_similar_courses(course_name: str) -> str:
    """Find courses similar to a specific course. Use this when the user mentions
    a course they liked and wants to find more like it.

    Args:
        course_name: The name of the course to find similar ones for
    """
    rec = _get_content_rec()
    results = rec.recommend_similar(course_name, n=5)
    return _format_courses(results)


@tool
def recommend_by_skills(
    skills: str,
    state: Annotated[CourseAdvisorState, InjectedState] = None,
    store: Annotated[BaseStore, InjectedStore] = None,
) -> str:
    """Recommend courses based on specific skills the user wants to learn.
    Use this when the user lists skills they want to acquire.

    Args:
        skills: Comma-separated list of skills, e.g. 'Python, SQL, Data Analysis'
    """
    skill_list = [s.strip() for s in skills.split(",") if s.strip()]
    if not skill_list:
        return "Please provide at least one skill."

    rec = _get_content_rec()
    results = rec.recommend_by_skills(skill_list, n=5)

    if results.empty:
        return f"No courses found for skills: {', '.join(skill_list)}"

    remember_courses(store, state, _names_from_df(results))
    lines = []
    for i, (_, row) in enumerate(results.head(5).iterrows(), 1):
        matched = row.get('matched_skills', [])
        line = f"{i}. {row['course_name']}"
        details = []
        if row.get('difficulty_level'):
            details.append(f"Level: {row['difficulty_level']}")
        if matched:
            details.append(f"Teaches: {', '.join(matched)}")
        if row.get('skill_match_ratio'):
            details.append(f"Skill coverage: {row['skill_match_ratio']:.0%}")
        if details:
            line += f"\n   {', '.join(details)}"
        lines.append(line)

    return "\n".join(lines)


@tool
def create_learning_path(
    goal: str,
    current_skills: str = "",
    state: Annotated[CourseAdvisorState, InjectedState] = None,
    store: Annotated[BaseStore, InjectedStore] = None,
) -> str:
    """Create a structured learning path from beginner to advanced for a goal.
    Use this when the user wants a step-by-step learning plan.
    Optionally accepts 'goal | hours_per_week' format (e.g. 'machine learning | 8').

    Args:
        goal: The learning goal, e.g. 'become a data scientist' or 'machine learning | 10'
        current_skills: Optional comma-separated skills the user already has
    """
    goal, hours_per_week = _split_goal_hours(goal, state)

    skills = [s.strip() for s in current_skills.split(",") if s.strip()] if current_skills else None

    path = _learning_path(goal, skills)

    path_names = []
    for _level in ['Beginner', 'Intermediate', 'Advanced']:
        path_names += _names_from_df(path.get(_level), max_courses=3)
    remember_courses(store, state, path_names)

    lines = [f"Learning Path: {goal}\n"]
    for level in ['Beginner', 'Intermediate', 'Advanced']:
        courses = path.get(level)
        lines.append(f"--- {level} ---")
        if courses is not None and not courses.empty:
            for i, (_, row) in enumerate(courses.iterrows(), 1):
                name = row.get('course_name', 'Unknown')
                university = row.get('university', '')
                hours = row.get('estimated_hours')
                line = f"  {i}. {name}"
                if university:
                    line += f" (by {university})"
                if hours and isinstance(hours, (int, float)) and not math.isnan(hours):
                    line += f" — ~{int(hours)} hrs"
                lines.append(line)
        else:
            lines.append("  No courses found for this level.")
        lines.append("")

    # Add timeline block
    graph = _get_path_graph()
    timeline = graph.estimate_timeline(path, hours_per_week=hours_per_week)
    if timeline['total_hours'] > 0:
        lines.append(f"--- Timeline ({int(hours_per_week)} hrs/week) ---")
        lines.append(f"  Total: ~{timeline['total_hours']} hrs  (~{timeline['weeks']} weeks)")
        for sched in timeline.get('schedule', []):
            lvl_info = timeline['per_level'].get(sched['level'], {})
            lines.append(
                f"  Weeks {sched['weeks']}: {sched['level']} "
                f"({lvl_info.get('count', '?')} courses, ~{lvl_info.get('hours', '?')} hrs)"
            )

    return "\n".join(lines)


@tool
def analyze_skill_gap(
    goal_skills: str,
    current_skills: str,
    state: Annotated[CourseAdvisorState, InjectedState] = None,
    store: Annotated[BaseStore, InjectedStore] = None,
) -> str:
    """Analyze the gap between a user's current skills and their goal skills.
    Use this when the user wants to know what they need to learn to reach a goal.

    Args:
        goal_skills: Comma-separated skills needed for the goal
        current_skills: Comma-separated skills the user already has
    """
    goal_list = [s.strip() for s in goal_skills.split(",") if s.strip()]
    current_list = [s.strip() for s in current_skills.split(",") if s.strip()]

    if not goal_list:
        return "Please provide goal skills."

    rec = _get_content_rec()
    gap = rec.get_skill_gap(goal_list, current_list)

    lines = [
        "Skill Gap Analysis",
        f"  Completion: {gap['completion_pct']:.0f}%",
        f"  Skills you have: {', '.join(gap['covered_skills']) or 'None'}",
    ]

    # Show missing skills in priority order
    priority = gap.get('priority_order', [])
    if priority:
        lines.append("\n  Skills to learn (recommended order — foundational first):")
        for i, item in enumerate(priority, 1):
            sk = item['skill'] if isinstance(item, dict) else item
            lv = item.get('level', '') if isinstance(item, dict) else ''
            annotation = f" — {lv}" if lv and lv != 'unknown' else ''
            lines.append(f"    {i}. {sk}{annotation}")
    else:
        missing = gap.get('missing_skills', [])
        lines.append(f"  Skills to learn: {', '.join(missing) or 'All covered!'}")

    recs = gap.get('recommended_courses')
    if recs is not None and not recs.empty:
        remember_courses(store, state, _names_from_df(recs))
        lines.append("\nRecommended courses to fill the gap:")
        lines.append(_format_courses(recs, max_courses=5))

    return "\n".join(lines)


@tool
def get_course_info(course_name: str) -> str:
    """Get detailed information about a specific course.
    Use this when the user asks about a particular course.

    Args:
        course_name: The name of the course to look up
    """
    db = _get_db()
    courses = db.search_courses(query=course_name, limit=1)

    if not courses:
        return f"Course '{course_name}' not found."

    course = courses[0]
    lines = [
        f"Course: {course.course_name}",
        f"  University: {course.university or 'N/A'}",
        f"  Difficulty: {course.difficulty_level or 'N/A'}",
        f"  Rating: {course.course_rating or 'N/A'}",
        f"  Category: {course.category or 'N/A'}",
        f"  Type: {course.learning_product or 'N/A'}",
        f"  Est. Hours: {course.estimated_hours or 'N/A'}",
        f"  Reviews: {course.num_reviews or 'N/A'}",
    ]

    if course.skills:
        skill_names = [s.name for s in course.skills[:10]]
        lines.append(f"  Skills: {', '.join(skill_names)}")

    if course.course_url:
        lines.append(f"  URL: {course.course_url}")

    return "\n".join(lines)


@tool
def get_popular_skills(category: str = "") -> str:
    """Get the most popular/in-demand skills, optionally filtered by category.
    Use this when the user asks about trending skills or what skills are in demand.

    Args:
        category: Optional category filter, e.g. 'Data Science', 'Computer Science'
    """
    rec = _get_content_rec()
    cat = category.strip() if category.strip() else None
    skills = rec.get_popular_skills(category=cat, top_n=10)

    if not skills:
        return f"No skills data found{f' for category: {cat}' if cat else ''}."

    header = f"Top 10 Skills{f' in {cat}' if cat else ''}:"
    lines = [header]
    for i, s in enumerate(skills, 1):
        lines.append(f"  {i}. {s['skill']} ({s['count']} courses)")

    return "\n".join(lines)


@tool
def estimate_learning_timeline(
    goal_and_hours: str,
    state: Annotated[CourseAdvisorState, InjectedState] = None,
    store: Annotated[BaseStore, InjectedStore] = None,
) -> str:
    """Estimate how long a learning path will take given available study hours.
    Use this when the user asks how long it will take to learn something, or when
    they mention how many hours per week they can study.

    Args:
        goal_and_hours: Format 'goal | hours_per_week', e.g. 'machine learning | 8'
                        If no hours provided, defaults to 10 hrs/week.
    """
    goal, hours_per_week = _split_goal_hours(goal_and_hours, state)

    path = _learning_path(goal)

    graph = _get_path_graph()
    timeline = graph.estimate_timeline(path, hours_per_week=hours_per_week)

    if timeline['total_hours'] == 0:
        return f"No courses found for '{goal}'. Try a different search term."

    remember_courses(
        store,
        state,
        [c for s in timeline.get('schedule', []) for c in s.get('courses', [])],
    )

    lines = [
        f"Timeline Estimate: {goal}",
        f"  Studying {int(hours_per_week)} hours/week",
        f"  Total: ~{timeline['total_hours']} hours (~{timeline['weeks']} weeks)",
        "",
        "Week-by-week schedule:",
    ]
    for sched in timeline.get('schedule', []):
        lvl_info = timeline['per_level'].get(sched['level'], {})
        lines.append(
            f"  Weeks {sched['weeks']} — {sched['level']} "
            f"({lvl_info.get('count', '?')} courses, ~{lvl_info.get('hours', '?')} hrs)"
        )
        for c in sched.get('courses', []):
            lines.append(f"    • {c}")

    return "\n".join(lines)


@tool
def get_prerequisite_path(course_name: str) -> str:
    """Get the prerequisite chain for a specific course — what you need to learn first.
    Use this when the user asks what to take before a specific course, or wants
    to understand the full course dependency chain.

    Args:
        course_name: The name of the target course
    """
    graph = _get_path_graph()
    chain = graph.get_prerequisite_chain(course_name)

    if len(chain) <= 1:
        return (
            f"No prerequisites found for '{course_name}' in the database.\n"
            f"This may mean it's a standalone course or prerequisites haven't been mapped yet."
        )

    lines = [f"Prerequisite path for: {course_name}", ""]
    for i, course in enumerate(chain):
        if i == len(chain) - 1:
            lines.append(f"  {'  ' * i}→ {course} (your target)")
        else:
            lines.append(f"  {'  ' * i}{i + 1}. {course}")

    return "\n".join(lines)


def get_all_tools():
    """Return all available tools for the agent."""
    return [
        search_courses,
        find_similar_courses,
        recommend_by_skills,
        create_learning_path,
        analyze_skill_gap,
        get_course_info,
        get_popular_skills,
        estimate_learning_timeline,
        get_prerequisite_path,
    ]
