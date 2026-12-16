import argparse
import os
import subprocess
import tempfile
import urllib.request
import zipfile

GLOVE_TWITTER_URL = "https://nlp.stanford.edu/data/glove.twitter.27B.zip"


def fetch_dataset(dest_dir: str, git_clone=subprocess.run) -> None:
    git_clone(
        ["git", "clone", "--depth", "1", "https://github.com/yumoxu/stocknet-dataset.git", dest_dir]
    )


def fetch_glove(dest_dir: str, dim: int = 50, downloader=urllib.request.urlretrieve) -> None:
    member_name = f"glove.twitter.27B.{dim}d.txt"
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp_zip:
        tmp_zip_path = tmp_zip.name
    try:
        downloader(GLOVE_TWITTER_URL, tmp_zip_path)
        with zipfile.ZipFile(tmp_zip_path) as zf:
            with zf.open(member_name) as member, open(os.path.join(dest_dir, member_name), "wb") as out:
                out.write(member.read())
    finally:
        os.remove(tmp_zip_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default="data", help="Config's data_dir: receives price/ and tweet/ directly.")
    parser.add_argument("--res-dest", default="res", help="Config's res dir: receives the GloVe embeddings.")
    parser.add_argument("--dim", type=int, default=50)
    args = parser.parse_args()
    os.makedirs(args.dest, exist_ok=True)
    os.makedirs(args.res_dest, exist_ok=True)
    fetch_dataset(args.dest)
    fetch_glove(args.res_dest, dim=args.dim)
