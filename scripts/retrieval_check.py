"""Model-free check: how often is a gold document among the 5 retrieved, with M0 vs M3? (dev split)

    python scripts/retrieval_check.py            # writes report/retrieval_check.json

This isolates error code E1 (right document not found) from the language model, so it needs no GPU.
It is NOT the competition score. Dev is the practice split; M3 was written looking at only the
published examples, not tuned on dev.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import collections, json
from agent.graph import LegalAgent
from agent.memory import get_memory
from harness.answer import Answer
from harness.backends import MockBackend
from harness.common import Corpus, load_config, read_jsonl
from harness.retriever import BM25Retriever
cfg=load_config(); corpus=Corpus(); ret=BM25Retriever(corpus,cfg)
sess=read_jsonl('harness/data/dev.jsonl')
out={}
for code in ("M0","M3"):
    ag=LegalAgent(get_memory(code),MockBackend(),cfg,corpus,ret)
    hit=collections.defaultdict(list); mem=collections.defaultdict(list)
    for s in sess:
        ag.reset(s['session_id'])
        for ti,t in enumerate(s['turns'],1):
            st={"session_id":s['session_id'],"turn":ti,"user_msg":t['user']}
            st.update(ag.memory_read(st)); st.update(ag.retrieve(st))
            g=t.get('gold')
            if g and g.get('citations'):
                ids={h.doc_id.split('#')[0].split('@')[0] for h in st['hits']}
                hit[s['type']].append(any(c in ids for c in g['citations']))
            gg=g or {"answer":"Noted.","citations":[]}
            ag.memory.write(s['session_id'],ti,t['user'],Answer(gg['answer'],gg.get('citations',[])),st)
    out[code]={k:(round(sum(v)/len(v),3),len(v)) for k,v in sorted(hit.items())}
Path('report').mkdir(exist_ok=True)
Path('report/retrieval_check.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out))
