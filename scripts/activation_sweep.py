import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
from pii.synth import make_docs
from pii.tagger import Tagger
from pii.detect import Detector
from pii.evaluate import score, score_by_type
train=make_docs(600,seed=1); seen=make_docs(400,seed=2); un=make_docs(400,seed=3,held_out=True)
print(f"{'model':22s} {'seen F1':>8s} {'unseen F1 (CI)':>24s} {'PERSON':>7s} {'fit s':>6s}")
for act in ("relu","logistic","tanh"):
    for h in (16,64,256):
        t0=time.time(); m=Tagger("mlp",hidden=h,activation=act).fit(train); fs=time.time()-t0
        d=Detector(m,"tagger"); T=["PERSON","ADDRESS"]
        a=score(d,seen,types=T,n_boot=200); b=score(d,un,types=T,n_boot=500); p=score_by_type(d,un,types=["PERSON"])["PERSON"]["f1"]
        lo,hi=b["ci"]["f1"]
        print(f"{act+'-'+str(h):22s} {a['f1']:8.3f} {b['f1']:8.3f} [{lo:.3f}-{hi:.3f}] {p:7.3f} {fs:6.1f}")
