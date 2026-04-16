import json
import random
from datasets import load_dataset
from .config import NUM_QUESTIONS, CATEGORIES, DATA_PATH
import os

def load_simple_qa():
    """
    Load SimpleQA dataset from HuggingFace (basicv8vc/SimpleQA)
    Returns a list of question dictionaries
    """
    print("Loading SimpleQA dataset from HuggingFace...")
    
    dataset = load_dataset("basicv8vc/SimpleQA")
    data = dataset["test"]
    
    print(f"Total questions in SimpleQA: {len(data)}")
    return data

def parse_questions(data):
    """
    Parse raw dataset items into clean question dictionaries
    Reusable for any dataset that has metadata, problem, answer columns
    Returns a list of clean question dicts
    """
    import ast
    
    parsed = []
    
    for item in data:
        try:
            # Parse metadata string to dict
            metadata = ast.literal_eval(item["metadata"])
            topic = metadata.get("topic", "Unknown")
            
            parsed.append({
                "question": item["problem"],
                "correct_answer": item["answer"],
                "category": topic
            })
            
        except Exception as e:
            # Skip malformed items silently
            continue
    
    print(f"Successfully parsed {len(parsed)} questions")
    return parsed


def filter_and_sample(parsed_data, num_questions=NUM_QUESTIONS, categories=CATEGORIES):
    """
    Filter parsed questions by category and sample evenly
    Expects output from parse_questions()
    Reusable for any parsed dataset with 'category' field
    """
    questions_per_category = num_questions // len(categories)
    sampled_questions = []
    
    for category in categories:
        # Filter by category
        category_questions = [
            item for item in parsed_data
            if category.lower() in item["category"].lower()
        ]
        
        print(f"{category}: {len(category_questions)} questions found")
        
        # Sample evenly
        if len(category_questions) >= questions_per_category:
            sampled = random.sample(category_questions, questions_per_category)
        else:
            sampled = category_questions
            print(f"  ⚠️  Only {len(category_questions)} found, taking all")
        
        sampled_questions.extend(sampled)
    
    print(f"\nTotal sampled: {len(sampled_questions)} questions")
    return sampled_questions

def save_questions(questions, path=DATA_PATH):
    """
    Save sampled questions to local JSON file
    So we don't re-download every time
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    with open(path, "w") as f:
        json.dump(questions, f, indent=2)
    
    print(f"Saved {len(questions)} questions to {path}")

def load_questions(path=DATA_PATH):
    """
    Load questions from local JSON file
    """
    with open(path, "r") as f:
        questions = json.load(f)
    
    print(f"Loaded {len(questions)} questions from {path}")
    return questions

def prepare_dataset():
    """
    Main function - orchestrates full dataset preparation
    """
    # Check if already downloaded
    if os.path.exists(DATA_PATH):
        print("Dataset already exists locally, loading from file...")
        return load_questions()
    
    # Step 1 - Download
    raw_data = load_simple_qa()
    
    # Step 2 - Parse
    parsed = parse_questions(raw_data)
    
    # Step 3 - Filter and sample
    questions = filter_and_sample(parsed)
    
    # Step 4 - Save locally
    save_questions(questions)
    
    # Step 5 - Preview
    print("\n--- Sample Questions ---")
    for q in questions[:3]:
        print(f"Q: {q['question']}")
        print(f"A: {q['correct_answer']}")
        print(f"Category: {q['category']}")
        print("---")
    
    return questions


if __name__ == "__main__":
    questions = prepare_dataset()
    print(f"\nTotal questions ready: {len(questions)}")