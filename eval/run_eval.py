import argparse
import json
import re
import sys
import time
from retriever import get_reranking_retriever
from rag_chain import build_chain
from llm import get_llm

TESTSET_PATH = "eval/testset.json"
RESULTS_PATH = "eval/results.json"
SLEEP_SECONDS = 4 

def load_testset(path=TESTSET_PATH):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def is_hit(retrieved_docs,item):
    target_paper = item["paper"]
    target_pages = set(item["page_numbers"])
    
    for doc in retrieved_docs:
        meta = doc.metadata if hasattr(doc, "metadata") else doc
        paper = meta.get("paper") or meta.get("source")
        page = meta["page"] if "page" in meta else meta.get("page_number")

        if paper == target_paper and page in target_pages:
            return True

    return False