import argparse
from src.retriever import TelecomVectorStore
from src.hybrid_search import HybridRetriever
from src.reranker import Reranker
from src.tele_llm import TeleLLMManager
from src.usage_adaptive import UsageAdaptiveLayer
from src.evaluator import run_teleqna_eval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    store = TelecomVectorStore()
    hybrid = HybridRetriever(store)
    reranker = Reranker()
    llm = TeleLLMManager()
    adaptive = UsageAdaptiveLayer()

    result = run_teleqna_eval(hybrid, reranker, llm, adaptive, limit=args.limit)
    print(result["metrics"])
    llm.unload()


if __name__ == "__main__":
    main()