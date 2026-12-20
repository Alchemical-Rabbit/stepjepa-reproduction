import torch, time, sys
sys.path.insert(0,'src')
from stepjepa.config import prontoqa_scratch
from stepjepa.model import StepJEPA
from stepjepa.losses import make_sigreg_constants
from stepjepa.objectives import stepjepa_loss
from stepjepa.data import common as C, prontoqa as PQ

cfg = prontoqa_scratch()
cfg.train.micro_batch=8; cfg.train.batch_size=8
dev='cuda'
splits = PQ.generate_dataset(1234, 64, 16, 16, cfg.data.depth)
for k,v in splits.items():
    print(k, len(v), 'ex prompt:', v[0].prompt[:120])
    print('   steps:', v[0].steps, 'ans:', v[0].answer)
sp = {k: C.tokenize_problems(v, cfg.stepjepa.L_s, cfg.stepjepa.L_a) for k,v in splits.items()}
print('prompt shape', sp['train'].prompt.shape, 'steps', sp['train'].steps.shape)
m = StepJEPA(cfg.backbone, cfg.stepjepa).to(dev)
print('non-emb M', m.backbone.n_non_embedding()/1e6, 'total M', sum(p.numel() for p in m.parameters())/1e6)
sig = make_sigreg_constants(cfg.backbone.d_model, cfg.stepjepa.sigreg_dirs, cfg.stepjepa.sigreg_grid, dev)
b = C.collate(sp['train'], list(range(8))).to(dev)
t0=time.time()
out = m.forward_train(b)
loss, terms = stepjepa_loss(m, b, out, cfg, sig, 1.0)
loss.backward()
torch.cuda.synchronize()
print('fwd+bwd s', round(time.time()-t0,3))
print({k: round(v,4) for k,v in terms.items()})
print('zhat shape', out['passes'][-1][0].shape, 'rec', out['rec_logits'].shape, 'ans', out['passes'][-1][4].shape)
t0=time.time()
ans, st, nfe = m.generate(b, t_max=8)
print('gen s', round(time.time()-t0,3), 'steps', st.tolist(), 'nfe', nfe)
print('mem GB', round(torch.cuda.max_memory_allocated()/1e9,2))
