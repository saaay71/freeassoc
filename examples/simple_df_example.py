"""Simple runnable example showing how to use freeassoc on a DataFrame.

This example will:
- create a small DataFrame with sample texts
- create or fake embeddings (random) for demonstration
- project embeddings to 2D
- cluster the projected points
- (optionally) run label inference using the chat API if CHAT_URL is configured

Run:
    python examples/simple_df_example.py

"""
from pprint import pprint
import sys
import pandas as pd
import numpy as np


from freeassoc.embeddings import create_embedding_dataframe, embed_dataframe, embed_texts
from freeassoc.projection import project_vectors
from freeassoc.clustering import cluster_vectors
from freeassoc.chat import infer_labels
from freeassoc.cache import SQLiteCache
import argparse
import os


def make_df():
    texts = [
        "apple banana orange",
        "dog cat pet",
        "happy joyful smile",
        "sad lonely blue",
        "computer code programming",
        "sun moon stars",
        "car bus train",
        "coffee tea milk",
        "summer winter spring",
        "river lake ocean",
        "phone laptop tablet",
        "tree forest jungle",
        "music song melody",
        "book story novel",
        "friend family love",
        "red green blue",
        "bread butter jam",
        "cloud rain thunder",
        "king queen castle",
        "pen pencil paper",
        "time clock watch",
        "sky bird plane",
        "mountain hill valley",
        "light dark shadow",
        "home house apartment",
        "earth wind fire",
        "city street road",
        "smile laugh joy",
        "run walk jump",
        "fast slow steady",
        "fish shark whale",
        "cat kitten purr",
        "dog puppy bark",
        "school teacher student",
        "work job office",
        "baby child kid",
        "love heart hug",
        "ball game sport",
        "chair table desk",
        "hot warm cold",
        "star planet galaxy",
        "sand beach sea",
        "moon night dream",
        "flower rose tulip",
        "glass cup mug",
        "bed sleep rest",
        "morning noon night",
        "peace calm quiet",
        "anger rage hate",
        "honey bee hive",
        "mountain climb peak",
        "fire flame smoke",
        "cake pie cookie",
        "salt sugar spice",
        "happy birthday cake",
        "rain snow hail",
        "river stream brook",
        "wind breeze gust",
        "island beach palm",
        "ship boat sail",
        "tree leaf branch",
        "light sun shine",
        "ice snow frost",
        "warm cozy blanket",
        "phone call text",
        "music dance sing",
        "drink water juice",
        "paint brush color",
        "draw sketch art",
        "dream sleep rest",
        "laugh giggle chuckle",
        "baby toddler kid",
        "robot machine tech",
        "video film movie",
        "cloud sky blue",
        "train track rail",
        "book page cover",
        "light lamp candle",
        "door key lock",
        "bird nest fly",
        "apple tree orchard",
        "coffee shop cafe",
        "green grass field",
        "friend chat talk",
        "game play win",
        "snow ice cold",
        "park garden flower",
        "food meal dinner",
        "paper pen note",
        "car tire engine",
        "road highway street",
        "forest path trail",
        "boat lake dock",
        "plane airport flight",
        "school class lesson",
        "music band concert",
        "art paint draw",
        "time hour minute",
        "love care share",
        "earth sun moon",
        "star night light",
        "wind storm cloud",
        "river fish boat",
        "city park tree",
        "fire camp night",
        "cat nap sleep",
        "dog bone play",
        "bike ride park",
        "train station stop",
        "bus travel commute",
        "phone video call",
        "fruit fresh juice",
        "dream hope wish",
    ]
    df = pd.DataFrame({"text": texts})
    return df


def main():
    df = make_df()

    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true", help="Call local embedding/chat endpoints instead of using offline demo data")
    parser.add_argument("--cache-path", default=os.environ.get("CACHE_PATH", "./.freeassoc_cache.db"), help="Path to sqlite cache file")
    args = parser.parse_args()

    # configure endpoints (allow overriding via env vars)
    EMBEDDING_URL = os.environ.get("EMBEDDING_URL", "http://localhost:1234/v1/embeddings")
    CHAT_URL = os.environ.get("CHAT_URL", "http://localhost:1234/v1/chat/completions")

    # initialize cache early so both embedding and chat can use it
    cache = SQLiteCache(path=args.cache_path)
    print(f"Using cache file: {args.cache_path}")

    if args.online:
        print("ONLINE mode: attempting to call local embedding endpoint:", EMBEDDING_URL)
        try:
            # create embeddings for the dataframe using embed_texts so we can pass cache
            texts = df["text"].astype(str).tolist()
            embeddings = embed_texts(texts, url=EMBEDDING_URL, cache=cache)
            emb_df = pd.DataFrame(embeddings, index=texts, columns=[f"e{i}" for i in range(len(embeddings[0]) if embeddings else 0)])
        except Exception as e:
            print("Online embedding failed, falling back to offline demo. Error:", e)
            args.online = False

    if not args.online:
        # Use random embeddings for the demo so this runs offline
        rng = np.random.default_rng(0)
        emb_dim = 16
        embeddings = [rng.normal(size=emb_dim) for _ in range(len(df))]

        # attach embeddings into a DataFrame expected shape: index=text -> vector
        emb_df = pd.DataFrame(np.vstack(embeddings), index=df["text"], columns=[f"e{i}" for i in range(emb_dim)])

        # persist these demo embeddings into the cache so future runs (including --online)
        # will reuse them and avoid network calls
        mapping = {t: emb.tolist() for t, emb in zip(df["text"].astype(str).tolist(), np.vstack(embeddings))}
        cache.set_many(mapping, table="embeddings")

    print("Embeddings shape:", emb_df.shape)

    # Project to 2D
    proj = project_vectors(emb_df, method="pacmap", k=2)
    print("Projected coordinates:")
    print(proj)

    # Cluster the 2D points
    clusters = cluster_vectors(proj, method="dbscan", eps=1.0)
    print("Clusters:")
    print(clusters)

    # Example of using infer_labels with a local cache (no network calls here)
    examples_list = [["apple", "banana"], ["dog", "pet"]]
    # If --online, try to call chat endpoint; otherwise seed the cache for offline demo
    if args.online:
        print("ONLINE mode: attempting to call local chat endpoint:", CHAT_URL)
        try:
            labels = infer_labels(examples_list, base_url=CHAT_URL, cache=cache)
        except Exception as e:
            print("Online chat failed, falling back to cached demo. Error:", e)
            cache.set_many({"apple|||banana": "fruit", "dog|||pet": "animal"}, table="labels")
            labels = infer_labels(examples_list, cache=cache)
    else:
        cache.set_many({"apple|||banana": "fruit", "dog|||pet": "animal"}, table="labels")
        labels = infer_labels(examples_list, cache=cache)
    print("Inferred (cached) labels:")
    pprint(labels)


if __name__ == "__main__":
    main()
