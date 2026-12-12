import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import fetch
repo = sys.argv[1]; m = {}
for u in fetch.files(repo):
    h, _ = fetch.header(u)
    for k, v in h.items():
        if k != '__metadata__': m[k] = v['shape'] if len(v['shape']) == 2 else v['shape'][1:]
json.dump(m, open(os.environ.get('AMAF_CTX_DIR', os.path.expanduser('~/.cache/amaf-ctx')) + f"/data/meta_{repo.split('/')[1]}.json", 'w'))
