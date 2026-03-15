import json
import os


def load_math_problems(split='validation', data_dir='data/MATH'):
    """
    Helper function to load MATH problems.
    
    Args:
        split: 'train' or 'validation'
        data_dir: Directory containing JSONL files
    
    Returns:
        List of problem dictionaries
    """
    filepath = os.path.join(data_dir, f'{split}.jsonl')
    problems = []
    with open(filepath, 'r') as f:
        for line in f:
            problems.append(json.loads(line))
    return problems