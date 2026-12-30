import copy,sys,os,tempfile,json
sys.path.insert(0,sys.argv[1])
from meaning.core import *
from meaning.core import _canon
c=load_constitution(); fails=[]
def chk(name,cond):
    if not cond: fails.append(name)
p=encode("shariya gives muse today",c); chk("entities",p["entities"]==["muse","shariya"])
chk("roundtrip",p["status"]=="represented" and relation_set(encode(reconstruct(p),c))==relation_set(p))
chk("out-abstain",encode("why does shariya give muse?",c)["relations"]==[])
q=copy.deepcopy(p); q["evil"]="x"; q["packet_hash"]=sha256_text(_canon({k:v for k,v in q.items() if k!="packet_hash"})); chk("extra-field",validate_packet(q,c) is not None)
q=copy.deepcopy(p); q["relations"][0]["object"]="gate"; chk("tamper",validate_packet(q,c) is not None)
q=copy.deepcopy(p); q["relations"][0]["subject"]="gate"; q["entities"]=sorted({q["relations"][0]["subject"],q["relations"][0]["object"]}); q["packet_hash"]=sha256_text(_canon({k:v for k,v in q.items() if k!="packet_hash"}))
# forged+rehashed schema-valid: authenticity bound, expected ACCEPT (known-good lookalike for schema, bound documented)
chk("forged-schema-accept-bound",validate_packet(q,c) is None)
with tempfile.TemporaryDirectory() as d:
    s=PacketStore(os.path.join(d,"s.jsonl"),c); s.append(p); s.append(encode("muse helps shariya",c)); chk("store",len(s.load_all())==2)
    open(os.path.join(d,"s.jsonl"),"a").write('{"prev":"x","packet":{},"row_hash":"y"}\n')
    try: s.load_all(); chk("chain-break",False)
    except ValueError: pass
    bp=os.path.join(d,"b.txt"); burn(["abc"],bp)
    try: check_not_burned(["abc"],bp); chk("burned",False)
    except ValueError: pass
chk("surrogate",validate_packet({**p,"reason":"\ud800"},c) is not None)
chk("unknown-norel",encode("shariya teleports muse",c)["status"]=="UNKNOWN")
print("FAIL",fails) if fails else print("PASS props")
