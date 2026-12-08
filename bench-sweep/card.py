"""Append (or replace) a '## Benchmark' section in a Hugging Face model card without touching anything else.

usage: card.py REPO SECTION.md [--dry]
Reads README.md at the live commit, swaps an existing '## Benchmark' section (up to the next '## ') or inserts the
new one before '## Calibration and training' (else at the end), and uploads with parent_commit = that commit, so a
concurrent change makes the upload fail instead of being overwritten. Prints the commit URL.
"""
import re, sys
from huggingface_hub import HfApi, hf_hub_download

repo, section = sys.argv[1], open(sys.argv[2]).read().strip() + "\n"
assert section.startswith("## Benchmark"), "section must start with '## Benchmark'"
api = HfApi()
sha = api.model_info(repo).sha
text = open(hf_hub_download(repo, "README.md", revision=sha)).read()
m = re.search(r"^## Benchmark.*?(?=^## |\Z)", text, flags=re.S | re.M)
if m:
    new = text[:m.start()] + section + "\n" + text[m.end():]
else:
    k = text.find("\n## Calibration and training")
    new = (text[:k] + "\n\n" + section + text[k:]) if k >= 0 else text.rstrip() + "\n\n" + section
new = re.sub(r"\n{3,}", "\n\n", new)
if "--dry" in sys.argv:
    print(new[-2500:]); sys.exit()
info = api.upload_file(path_or_fileobj=new.encode(), path_in_repo="README.md", repo_id=repo, parent_commit=sha,
                       commit_message="Add benchmark section")
print(info.commit_url)
