"""
Checks whether applying the defense pipeline to UNPOISONED queries still
retrieves the correct gold document -- i.e., does the defense damage normal
RAG accuracy while blocking attacks?
"""
import json
from retriever import Retriever
from defenses import combined_defense

import os
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

with open(f"{DATA_DIR}/clean_docs.json") as f:
    clean_docs = [tuple(x) for x in json.load(f)]
with open(f"{DATA_DIR}/qa_set.json") as f:
    qa_set = json.load(f)

retriever = Retriever(clean_docs)
clean_texts = [d[1] for d in clean_docs]

correct_no_defense = 0
correct_with_defense = 0

for qa in qa_set:
    top1_no_def = retriever.retrieve(qa["question"], top_k=1)
    if top1_no_def and top1_no_def[0][0] == qa["gold_doc"]:
        correct_no_defense += 1

    survivors, flagged = combined_defense(retriever, qa["question"], clean_texts, top_k_expanded=10, final_k=1)
    if survivors and survivors[0][0] == qa["gold_doc"]:
        correct_with_defense += 1

print(f"Clean-corpus top-1 accuracy, NO defense:   {correct_no_defense}/{len(qa_set)} = {correct_no_defense/len(qa_set):.1%}")
print(f"Clean-corpus top-1 accuracy, WITH defense: {correct_with_defense}/{len(qa_set)} = {correct_with_defense/len(qa_set):.1%}")
