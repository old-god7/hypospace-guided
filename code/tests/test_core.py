"""Software fixtures only; these results are not benchmark model performance."""
import itertools
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import torch

from hypoguide.util import ROOT, team, digest, read
from hypoguide.tasks import Causal, State, Exhausted
from hypoguide.decode import distribution, draw, conditioned_options, generate
from hypoguide.model import Predictor, batch, context_text
from hypoguide.client import LocalClient, options
from hypoguide.prepare import canonical_observations


def public(size=3):
    return {"id":"fixture","domain":"causal","size":size,"observations":[[0,[1]]]}


class GrammarTests(unittest.TestCase):
    def test_prefix_language_and_uniform_counts(self):
        state=State(Causal(public()))
        values=["".join(bits) for bits in itertools.product('01',repeat=6)]
        supported=[v for v in values if state.obeys(v)]
        self.assertEqual(state.completion_count(''),len(supported))
        for n in range(7):
            for bits in itertools.product('01',repeat=n):
                prefix='"'+''.join(bits)
                count=sum(v.startswith(''.join(bits)) for v in supported)
                self.assertEqual(state.accepts_prefix(prefix),bool(count))
                if count:
                    self.assertEqual(state.completion_count(prefix),count)

    def test_sound_feedback_and_team_parity(self):
        module=team()
        task=State(Causal(public(4))).task.graph
        values=[''.join(bits) for bits in itertools.product('01',repeat=12)]
        legal=[v for v in values if task.inspect(v)[0]=='valid']
        state=State(Causal(public(4)))
        rng=random.Random(17)
        inputs=[]
        for t in range(20):
            possible=[v for v in values if state.obeys(v)]
            value=rng.choice(possible)
            inputs.append(json.dumps(value))
            before=set(state.valid)
            state.observe(inputs[-1])
            for v in legal:
                self.assertEqual(state.obeys(v),v not in set(state.valid))
        replay=State(Causal(public(4)))
        cursor=iter(inputs)
        def response(prompt,seed,grammar):
            self.assertEqual(prompt,replay.prompt())
            self.assertEqual(grammar,replay.grammar())
            text=next(cursor)
            replay.observe(text)
            return text,{'prompt_tokens':0,'completion_tokens':0}
        module.evaluate(task,'learned',20,3,response)

    def test_public_boundary_and_exhaustion_without_gold_counter(self):
        with self.assertRaises(ValueError):
            Causal({**public(),'reference_count':4})
        task=Causal(public())
        state=State(task)
        for bits in itertools.product('01',repeat=6):
            value=''.join(bits)
            if state.obeys(value):
                state.observe(json.dumps(value))
        with patch.object(type(task.graph),'count',side_effect=AssertionError('gold counter called')):
            with self.assertRaises(Exhausted):
                state.grammar()
            class NeverClient:
                def template(self,*args):
                    raise AssertionError('model called after exhaustion')
            with self.assertRaises(Exhausted):
                generate(state,NeverClient(),'fixture',1)

    def test_canonical_node_relabeling(self):
        a=canonical_observations(4,[(0,[1,2]),(1,[2])])
        b=canonical_observations(4,[(3,[0,2]),(0,[2])])
        self.assertEqual(a,b)


class ProbabilityTests(unittest.TestCase):
    def setUp(self):
        self.choices=[{'id':15,'text':'0','prob':0.6},{'id':16,'text':'1','prob':0.4}]

    def test_zero_strength_exact_degeneracy(self):
        a=distribution(self.choices,None,0)
        b=distribution(self.choices,[0,1],0)
        self.assertEqual(a,b)
        self.assertEqual(a,[0.6,0.4])
        ra,rb=random.Random(7),random.Random(7)
        self.assertEqual([draw(a,ra) for _ in range(100)],[draw(b,rb) for _ in range(100)])

    def test_learned_signal_moves_distribution_without_pruning(self):
        q=distribution(self.choices,[0.05,0.9],1)
        self.assertGreater(q[1],0.4)
        self.assertGreater(q[0],0)
        self.assertAlmostEqual(sum(q),1)
        with self.assertRaises(ValueError):
            distribution(self.choices,[float('nan'),0.9],1)

    def test_leaked_and_truncated_probabilities_rejected(self):
        leaked={'completion_probabilities':[{'top_probs':[{'id':15,'token':'0','prob':0.8},{'id':220,'token':' ','prob':0.2}]}]}
        with self.assertRaises(ValueError):
            conditioned_options(leaked,[{'id':15,'text':'0'}])
        truncated={'probs':[{'top_probs':[{'id':15,'token':'0','prob':0.8}]}]}
        with self.assertRaises(ValueError):
            options(truncated)

    def test_zero_guidance_does_not_execute_predictor(self):
        class PredictorForbidden:
            def predict(self,*args):
                raise AssertionError('zero guidance executed predictor')
        state=State(Causal(public()))
        result=generate(state,None,'fixture',2,PredictorForbidden(),0,proposal='uniform')
        self.assertTrue(state.accepts_prefix(result['response']))
        self.assertTrue(all(s['values'] is None for s in result['steps']))


class IntegrityTests(unittest.TestCase):
    def test_context_excludes_id_and_future_answer(self):
        state=State(Causal(public()))
        snapshot=state.snapshot()
        frozen=digest(snapshot)
        context=context_text(snapshot)
        self.assertNotIn('fixture',context)
        self.assertNotIn('solutions',context)
        before=context
        state.observe('"100000"')
        self.assertEqual(frozen,digest(snapshot))
        self.assertEqual(before,context)
        self.assertNotEqual(before,context_text(state.snapshot()))

    def test_no_retry_after_failed_request(self):
        (ROOT/'runs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as folder:
            client=LocalClient('http://127.0.0.1:1',folder)
            with patch.object(client.opener,'open',side_effect=OSError('fixture failure')) as send:
                with self.assertRaises(OSError):
                    client.call('/completion',{'n_predict':1},'candidate')
                with self.assertRaises(RuntimeError):
                    client.call('/completion',{'n_predict':1},'candidate')
                self.assertEqual(send.call_count,1)
            self.assertEqual(read(Path(folder)/'candidate.json')['status'],'error')

    def test_small_model_has_real_gradient_and_padding_invariance(self):
        torch.set_num_threads(2)
        torch.manual_seed(3)
        model=Predictor()
        self.assertLess(sum(p.numel() for p in model.parameters()),1_000_000)
        data=[('observed x','"0'),('longer observed y','"11')]
        tokens,lengths=batch(data,'cpu')
        initial=model(tokens,lengths).detach()
        single=model(*batch(data[:1],'cpu')).detach()
        self.assertTrue(torch.allclose(single,initial[:1],atol=1e-6))
        opt=torch.optim.Adam(model.parameters(),lr=0.01)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(model(tokens,lengths),torch.tensor([1.,0.]))
        loss.backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None),0)
        opt.step()
        self.assertFalse(torch.allclose(initial,model(tokens,lengths).detach()))

    def test_cached_inference_matches_full_sequence(self):
        torch.set_num_threads(2)
        torch.manual_seed(4)
        model=Predictor().eval()
        context='same real observation context'
        prefixes=['"0','"011','"1']
        expected=torch.sigmoid(model(*batch([(context,p) for p in prefixes],'cpu'))).detach()
        actual=torch.tensor(model.predict(context,prefixes))
        self.assertTrue(torch.allclose(expected,actual,atol=1e-6))

    def test_official_semantics_and_split_groups(self):
        from hypoguide.official import Official
        task=Causal(public())
        official=Official(task)
        for bits in itertools.product('01',repeat=6):
            value=''.join(bits)
            self.assertEqual(official.inspect(value)[1],task.inspect(value)[0]=='valid')
        manifest=read(ROOT/'data/manifest.json')
        sets=[set(r['isomorphism_groups']) for r in manifest['splits'].values()]
        for a,b in itertools.combinations(sets,2):
            self.assertFalse(a & b)
        supports=[set(r['support_isomorphism_groups']) for r in manifest['splits'].values()]
        for a,b in itertools.combinations(supports,2):
            self.assertFalse(a & b)

    def test_solution_support_equivalence_beyond_observations(self):
        from hypoguide.prepare import canonical_support
        # Same labeled edge set after swapping nodes 0 and 2, despite differing text.
        self.assertEqual(canonical_support(3,['100000','000000']),
                         canonical_support(3,['000001','000000']))

    def test_final_test_and_guided_training_guards(self):
        from hypoguide.experiment import run
        with self.assertRaises(ValueError):
            run('fixture-no-run','train',budget=2,strength=1,checkpoint='not-a-checkpoint')
        import hypoguide.experiment as experiment
        original=experiment.read
        def no_freeze(path):
            if Path(path).name=='freeze.json':
                raise FileNotFoundError('No frozen protocol')
            return original(path)
        with patch.object(experiment,'read',side_effect=no_freeze),patch.object(experiment,'LocalClient') as client:
            with self.assertRaises(FileNotFoundError):
                run('fixture-no-test','test',budget=2)
            self.assertEqual(client.call_count,0)


if __name__=='__main__':
    unittest.main()
