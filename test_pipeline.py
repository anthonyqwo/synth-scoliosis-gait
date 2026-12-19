"""Small CPU-only tests. No real datasets, training, or CUDA required."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

from contextlib import contextmanager
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from pipeline import ROOT, select, report
from synthgait.body import make_toy_body
from synthgait.curves import sine_curve
from synthgait.geometry import deform, toy_walk, silhouettes, read_walk
from synthgait.metrics import score, CLASSES
from synthgait import prepare as prep


@contextmanager
def temp_root():
    old = Path.cwd()
    with TemporaryDirectory() as d:
        try:
            os.chdir(d)
            yield
        finally:
            os.chdir(old)


class PipelineTests(unittest.TestCase):
    def test_validation(self):
        with temp_root():
            Path('data').mkdir()
            labels = {str(i): CLASSES[(i//2)%3] for i in range(126)}
            Path('data/subjects.csv').write_text('id,subject\n'+''.join(
                f'{i},{int(i)//2}\n' for i in labels))
            train, val = prep.validation_split(list(labels), labels, 42)
            self.assertFalse({int(i)//2 for i in train} & {int(i)//2 for i in val})
            self.assertEqual(set(train+val), set(labels))

    def test_opengait(self):
        sys.path.insert(0, str(ROOT/'third_party/OpenGait/opengait'))
        import torch
        from synthgait.extensions import install, WeightedCE, RepeatSampler, SourceBalancedSampler
        from synthgait.metrics import install_evaluator
        from evaluation import evaluator
        from utils import get_msg_mgr
        install()
        loss, _ = WeightedCE([1.,2.,3.])(torch.zeros(3,3,16),torch.arange(3))
        self.assertAlmostEqual(loss.item(),np.log(3),places=5)
        dataset = SimpleNamespace(label_set=list(range(30)),types_list=list(CLASSES)*10,
                                  indices_dict={i:[i] for i in range(30)})
        with patch('torch.distributed.get_rank',return_value=0), patch('torch.distributed.get_world_size',return_value=1):
            batch = next(iter(RepeatSampler(dataset,[8,2],dict(negative=10,neutral=5,positive=5))))
        self.assertEqual(len(set(batch)),8)
        ids = [f'Scoliosis1K-{i}' for i in range(30)] + [f'Scoliosis1K-S_{i}' for i in range(30)]
        dataset = SimpleNamespace(label_set=ids, types_list=list(CLASSES)*20,
                                  indices_dict={pid:[i] for i,pid in enumerate(ids)})
        with patch('torch.distributed.get_rank',return_value=0), patch('torch.distributed.get_world_size',return_value=1):
            sampler = SourceBalancedSampler(dataset,[8,4],dict(negative=10,neutral=5,positive=5))
        batches = iter(sampler)
        for _ in range(100):
            batch = next(batches)
            self.assertEqual(len(set(batch)),8)
            self.assertEqual(sum(i >= 30 for i in batch),4)
            self.assertTrue(all(batch.count(i)==4 for i in set(batch)))
        with temp_root(), patch('torch.distributed.get_rank',return_value=0):
            get_msg_mgr().init_logger('.',False)
            install_evaluator(Path('eval'))
            evaluator.evaluate_scoliosis(dict(embeddings=np.eye(3)[:,:,None], types=CLASSES,
                                              labels=['1','2','3'],views=['000_180']*3),'Scoliosis1K')
            self.assertEqual(json.loads(Path('eval/metrics.json').read_text())['metrics']['accuracy'],1)
        # ScoNetMix on CPU: mixed samples reach only the softmax branch, eval matches ScoNet.
        from modeling import models
        cfg = yaml.safe_load((ROOT/'configs/sconet/e1_real_118.yaml').read_text(encoding='utf-8'))['model_cfg']
        cfg['feature_mix'] = 'max'
        net = object.__new__(models.ScoNetMix)
        torch.nn.Module.__init__(net)
        net.build_network(cfg)
        sils = torch.rand(8,6,64,44)
        pids = torch.tensor([0,0,1,1,2,2,3,3])
        labels = ['negative']*4 + ['positive']*4
        net.train()
        out = net(([sils], pids, labels, None, None))['training_feat']
        self.assertEqual(out['triplet']['embeddings'].shape[0],8)
        self.assertEqual(out['softmax']['logits'].shape[0],16)
        self.assertEqual(out['softmax']['labels'].tolist(),[0]*4+[2]*4+[0]*4+[2]*4)
        out['softmax']['logits'].sum().backward()
        self.assertTrue(all(p.grad is not None for p in net.Backbone.parameters()))
        plain = object.__new__(models.ScoNet)
        torch.nn.Module.__init__(plain)
        plain.build_network(cfg)
        plain.load_state_dict(net.state_dict())
        net.eval(); plain.eval()
        with torch.no_grad(), patch('torch.Tensor.cuda', lambda self, *a, **k: self):
            a = net(([sils], pids, labels, None, None))['inference_feat']['embeddings']
            b = plain(([sils], pids, labels, None, None))['inference_feat']['embeddings']
        self.assertTrue(torch.equal(a,b))
        self.assertFalse(torch.cuda.is_initialized())

    def test_mesh(self):
        body = make_toy_body()
        curve = sine_curve('S').scaled_to_cobb(25)
        self.assertAlmostEqual(curve.cobb(), 25)
        v, j = deform(body, None, curve.scaled(0))
        np.testing.assert_allclose(v, body.v_template)
        np.testing.assert_allclose(j, body.j_template)
        v, j = deform(body, None, curve, True)
        self.assertGreater(abs(v-body.v_template).max(), 0)
        p, t, _ = toy_walk(3)
        masks = silhouettes(body.pose(v,j,p,t),body.faces)
        self.assertEqual(masks.shape,(6,64,64))
        self.assertEqual(set(np.unique(masks)),{0,255})

    def test_scores(self):
        stats, cm, _ = score(list(CLASSES)*2, np.eye(3)[[0,1,2,2,0,1]][:,:,None])
        self.assertEqual(stats['specificity'],.75)
        self.assertEqual(stats['sensitivity'],.5)
        self.assertEqual(stats['accuracy'],.5)
        self.assertEqual(cm[0],[1,0,1])

    def test_walk_and_generation(self):
        with temp_root():
            clip = Path('walk.npz')
            poses, t, _ = toy_walk(40)
            poses[:,0,0] = np.pi/2
            t[:,1] = -np.arange(40)/30
            np.savez(clip,poses=poses.reshape(40,-1), trans=t,mocap_framerate=30)
            p, xyz, _ = read_walk(clip,30,np.random.default_rng(2))
            self.assertGreater(xyz[-1,2],0)
            np.testing.assert_allclose(p[:,0],0,atol=1e-6)
            body = make_toy_body()
            # Add dense torso vertices to test the mesh measurement.
            points = np.zeros((201,3))
            points[:,1] = np.linspace(.9,1.36,201)
            body.v_template = np.vstack([body.v_template,points])
            weights = np.zeros((len(points),55))
            weights[:,3] = 1
            body.weights = np.vstack([body.weights,weights])
            plan = dict(seed=42,frames_per_view=6,views=[0,180])
            seq, meta = prep.generate(body,[sine_curve()],[clip],plan,{},'positive',0,(64,64))
            self.assertEqual(seq.shape,(12,64,64))
            self.assertAlmostEqual(meta['target'],meta['mesh_angle'])
            json.dumps(meta)

    def test_feature_mix(self):
        import torch
        from synthgait.mixing import mix, partners
        labels = torch.tensor([0,0,0,0,1,1,2,2,2,2])
        pids = torch.tensor([0,0,1,1,2,2,3,3,4,4])
        g = torch.Generator().manual_seed(0)
        source, partner = partners(labels, pids, g)
        # Class 1 has a single identity in this batch, so it gets no partner.
        self.assertEqual(sorted(source.tolist()), [0,1,2,3,6,7,8,9])
        self.assertTrue((labels[source] == labels[partner]).all())
        self.assertTrue((pids[source] != pids[partner]).all())
        frames = torch.rand(10,7,3,4,4)                      # [n, frames, c, h, w]
        pooled = frames.max(1).values
        joined = torch.cat([frames[source], frames[partner]],1).max(1).values
        self.assertTrue(torch.equal(mix(pooled[source], pooled[partner], 'max'), joined))
        blend = mix(pooled[source], pooled[partner], 'lerp', g)
        low, high = torch.minimum(pooled[source],pooled[partner]), torch.maximum(pooled[source],pooled[partner])
        self.assertTrue(((blend >= low-1e-6) & (blend <= high+1e-6)).all())
        plan = yaml.safe_load((ROOT / 'configs/experiments.yaml').read_text(encoding='utf-8'))
        self.assertNotIn('E18', select(plan,['all']))
        self.assertEqual(plan['experiments']['E18']['feature_mix'],'max')

    def test_experiments(self):
        plan = yaml.safe_load((ROOT / 'configs/experiments.yaml').read_text(encoding='utf-8'))
        self.assertEqual(prep.targets({'negative':596},plan['experiments']['E4'])['neutral'],298)
        with temp_root():
            prep.BASE.parent.mkdir(parents=True)
            prep.BASE.write_bytes((ROOT/prep.BASE).read_bytes())
            config = yaml.safe_load(prep.BASE.read_text())
            orig = Path(config['data_cfg']['dataset_partition'])
            orig.parent.mkdir(parents=True)
            train = [f'{i:05d}' for i in range(36)]
            test = ['00100','00101','00102']
            arr = np.full((1,64,64),255,np.uint8)
            for i,sid in enumerate(train+test):
                label = CLASSES[i%3] if i>=24 else 'negative'
                dest = Path('data/Scoliosis1K-sil-pkl-v2')/sid/label/'000_180'
                dest.mkdir(parents=True)
                (dest/'000_180.pkl').write_bytes(pickle.dumps(arr))
            for ratio in ('112','114','118','1116'):
                prep.dump(orig.with_name(f'Scoliosis1K_{ratio}.json'),dict(TRAIN_SET=train,TEST_SET=test))
            Path('data/subjects.csv').write_text('id,subject\n'+''.join(f'{i},{i}\n' for i in train))
            with patch.object(prep,'inputs',return_value=(None,[],[])), \
                 patch.object(prep,'cache_dir',return_value=prep.OUT/'fixture'), \
                 patch.object(prep,'generate',return_value=(arr,{})), \
                 patch.object(prep,'tqdm',side_effect=lambda x,**kw:x):
                prep.prepare(plan,select(plan,['all']))
                prep.prepare(plan,['E4'])
                prep.prepare(plan,['E18'])
            mixed = yaml.safe_load((prep.OUT/'E18.yaml').read_text())
            self.assertEqual(mixed['model_cfg']['model'],'ScoNetMix')
            self.assertEqual(mixed['trainer_cfg']['sampler']['type'],'RepeatSampler')
            for key in select(plan,['all']):
                split = json.loads((prep.OUT/f'{key}.json').read_text())
                self.assertEqual(split['TEST_SET'],test)
                self.assertFalse(set(test).intersection(split['TRAIN_SET']))
                if key == 'E6':
                    self.assertTrue(all(i.startswith('S_') for i in split['TRAIN_SET']))
                if key == 'E4':
                    self.assertEqual(len(split['TRAIN_SET']),56)
            result = Path('output/Scoliosis1K/ScoNet/E1_seed0')
            (result/'eval_20000').mkdir(parents=True)
            prep.dump(result/'run.json',dict(key='E1',seed=0,total=20000))
            stats,_,_ = score(CLASSES,np.eye(3)[:,:,None])
            prep.dump(result/'eval_20000/metrics.json',dict(metrics=stats,n=3))
            report()
            self.assertTrue(Path('output/summary.csv').exists())


if __name__ == '__main__':
    unittest.main()
