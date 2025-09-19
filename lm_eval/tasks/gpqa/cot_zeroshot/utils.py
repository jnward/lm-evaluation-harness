import random
import re
from typing import Optional

import datasets


def preprocess(text):
    if text is None:
        return " "
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc):
        choices = [
            preprocess(doc["Incorrect Answer 1"]),
            preprocess(doc["Incorrect Answer 2"]),
            preprocess(doc["Incorrect Answer 3"]),
            preprocess(doc["Correct Answer"]),
        ]

        random.shuffle(choices)
        correct_answer_index = choices.index(preprocess(doc["Correct Answer"]))

        out_doc = {
            "choice1": choices[0],
            "choice2": choices[1],
            "choice3": choices[2],
            "choice4": choices[3],
            "choices": [choices[0], choices[1], choices[2], choices[3]],
            "answer": f"({chr(65 + correct_answer_index)})",
        }
        return out_doc

    return dataset.map(_process_doc)


def last_boxed_only_string(string: str) -> Optional[str]:
    """Find the last \\boxed{...} in the string.
    
    Adapted from AIME evaluation utils.
    """
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1]

    return retval


def remove_boxed(s: str) -> str:
    """Remove \\boxed{} wrapper from string.
    
    Adapted from AIME evaluation utils.
    """
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[: len(left)] == left
        return s[len(left) :]

    left = "\\boxed{"

    assert s[: len(left)] == left
    assert s[-1] == "}"

    return s[len(left) : -1]


def process_results(doc, results):
    """Extract multiple choice answer (A-D) from model output.
    
    First checks for \\boxed{} format, then falls back to various answer patterns.
    Returns the extracted answer letter or "[invalid]" if no answer found.
    """
    # Get the generated text
    if not results:
        return {"exact_match": 0}
    
    generated = results[0] if isinstance(results, list) else results
    
    # Step 1: Check for \\boxed{} format first (highest priority)
    if (box := last_boxed_only_string(generated)) is not None:
        answer = remove_boxed(box)
        # Extract just the letter if present
        # Try more specific patterns first
        patterns = [
            r'[Aa]nswer:\s*([A-Da-d])',  # "Answer: B"
            r'\(?([A-Da-d])\)?$',         # "(D)" or "D" at the end
            r'\(?([A-Da-d])\)?',          # "(D)" or "D" anywhere
        ]
        for pattern in patterns:
            match = re.search(pattern, answer)
            if match:
                extracted = match.group(1).upper()
                # Verify it's a valid answer
                if extracted in ['A', 'B', 'C', 'D']:
                    return {"exact_match": int(f"({extracted})" == doc["answer"])}
    
    # Step 2: Try specific answer patterns (in order of specificity)
    patterns = [
        # Markdown formatted answers
        (r'\*\*[Aa]nswer\*\*[:.]?\s*\*\*\(?([A-Da-d])\)\*\*', "**Answer**: **(X)**"),
        (r'\*\*[Aa]nswer\*\*[:.]?\s*\(?([A-Da-d])\)', "**Answer**: (X)"),
        # Plain answer formats
        (r'[Aa]nswer[:.]?\s*\(?([A-Da-d])\)', "Answer: (X)"),
        (r'(?:correct|final)\s+answer\s+is\s*\(?([A-Da-d])\)', "correct answer is (X)"),
        # Other common patterns
        (r'Therefore,?\s*\*\*\(?([A-Da-d])\)\*\*', "Therefore, **(X)**"),
        (r'Thus,?\s*\*\*\(?([A-Da-d])\)\*\*', "Thus, **(X)**"),
        (r'So,?\s*the\s+answer\s+is\s*\(?([A-Da-d])\)', "So, the answer is (X)"),
        # Option format (e.g., "(Option A)" or "(option B)")
        (r'\([Oo]ption\s+([A-Da-d])\)', "(Option X)"),
        # Standalone bold letter (e.g., "**A**" or "**B**")
        (r'\*\*([A-D])\*\*', "**X**"),
    ]
    
    # Look for patterns, prioritizing those closer to the end
    for pattern, _ in patterns:
        matches = re.findall(pattern, generated, re.IGNORECASE | re.DOTALL)
        if matches:
            # Take the last match (closest to end of response)
            extracted = matches[-1].upper()
            if extracted in ['A', 'B', 'C', 'D']:
                return {"exact_match": int(f"({extracted})" == doc["answer"])}
    
    # Step 3: Last resort - look for any (A), (B), (C), or (D) in the text
    # Only look in the last 1000 characters to avoid false positives from the question
    search_text = generated[-1000:] if len(generated) > 1000 else generated
    matches = re.findall(r'\(([A-Da-d])\)', search_text)
    if matches:
        # Take the last occurrence
        extracted = matches[-1].upper()
        if extracted in ['A', 'B', 'C', 'D']:
            return {"exact_match": int(f"({extracted})" == doc["answer"])}
    
    # No valid answer found
    return {"exact_match": 0}
