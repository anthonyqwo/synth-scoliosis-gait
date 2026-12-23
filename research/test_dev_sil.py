import unittest

from research.dev_sil import check, derive


def config(targets, **sampler):
    return dict(data_cfg=dict(dataset_root='root', dataset_partition='official'), model_cfg=dict(model='ScoNet'),
                scheduler_cfg=dict(milestones=[10, 14, 18]), evaluator_cfg=dict(restore_hint=20, save_name='a'),
                trainer_cfg=dict(total_iter=20, save_name='a',
                                 sampler=dict(type='RepeatSampler', batch_size=[8, 4], targets=targets, **sampler)))


class DevSilhouetteTests(unittest.TestCase):
    def test_only_split_schedule_and_targets_change(self):
        base, dev = config(dict(negative=596)), config(dict(negative=477))
        dev['data_cfg'].update(dataset_root='pose', dataset_partition='dev')
        dev['scheduler_cfg']['milestones'] = [6, 9, 11]
        dev['trainer_cfg']['total_iter'] = 12
        out = derive(base, dev, 'b')
        self.assertEqual(out['data_cfg'], dict(dataset_root='root', dataset_partition='dev'))
        self.assertEqual((out['trainer_cfg']['total_iter'], out['evaluator_cfg']['restore_hint']), (12, 12))
        self.assertEqual(out['trainer_cfg']['sampler']['targets'], dict(negative=477))
        self.assertEqual(out['scheduler_cfg']['milestones'], [6, 9, 11])
        self.assertEqual(out['model_cfg'], base['model_cfg'])
        self.assertEqual(base['trainer_cfg']['total_iter'], 20)
        with self.assertRaises(ValueError):
            derive(base, config(dict(negative=477), synthetic_ids=1), 'b')

    def test_leaks_fail(self):
        official = dict(TRAIN_SET=['a', 'b', 'c'], TEST_SET=['t'])
        good = dict(TRAIN_SET=['a', 'b', 'S_1'], TEST_SET=['c'])
        self.assertEqual(check(good, official, lambda _: 'a'), 1)
        for split, source in ((good, 'c'), (dict(TRAIN_SET=['a', 'b'], TEST_SET=['t']), 'a'),
                              (dict(TRAIN_SET=['a', 'b'], TEST_SET=['b', 'c']), 'a'),
                              (dict(TRAIN_SET=['a'], TEST_SET=['c']), 'a')):
            with self.assertRaises(ValueError):
                check(split, official, lambda _: source)


if __name__ == '__main__':
    unittest.main()
