import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    return subprocess.run([sys.executable, '-BS', str(ROOT / 'scripts/infer.py'), *map(str, args)],
                          capture_output=True, text=True)


class InputTests(unittest.TestCase):
    def test_examples_need_no_ml_packages(self):
        names = cli('--list-examples').stdout.splitlines()
        self.assertCountEqual(names, json.loads((ROOT / 'examples/index.json').read_text()))
        for name in names:
            with self.subTest(example=name):
                expected = json.loads((ROOT / 'examples' / (name + '.json')).read_text(encoding='utf-8'))
                result = cli('--example', name, '--preview')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout),
                                 {key: expected[key] for key in ('messages', 'max_new_tokens')})

    def test_aligned_ocr_inputs_round_trip(self):
        args = ['--ocr-pair', '產品 A', '產品 A', '--ocr-pair', '編號 "01"', '編號 "O1"']
        result = cli(*args, '--preview', '--max-new-tokens', 54)
        payload = json.loads(result.stdout)
        self.assertEqual(payload['max_new_tokens'], 54)
        raw = payload['messages'][-1]['content']
        request = json.loads(raw.split('payload=', 1)[1][:-1])
        ref, hyp = request['inputs']
        self.assertEqual(len(ref['units']), 2)
        self.assertEqual(ref['units'][1], dict(id='ref:u02', text='編號 "01"'))
        self.assertEqual(hyp['units'][1], dict(id='hyp:u02', text='編號 "O1"'))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '測試.json'
            path.write_text(result.stdout, encoding='utf-8-sig')
            self.assertEqual(json.loads(cli('--messages', path, '--preview').stdout), payload)

    def test_ocr_review_and_hand_edited_ids(self):
        args = ['--ocr-pair', '甲', '甲', '--ocr-pair', '訂單 01', '訂單 O1']
        view = cli(*args, '--inspect-ocr')
        self.assertEqual(view.returncode, 0, view.stderr)
        self.assertIn('[1] same', view.stdout)
        self.assertIn('[2] changed', view.stdout)
        self.assertIn('hyp:u02', view.stdout)
        self.assertNotIn('BARBET_SFT_REQUEST', view.stdout)
        self.assertEqual(cli('--prompt', 'normal', '--inspect-ocr').returncode, 2)
        data = json.loads(cli(*args, '--preview').stdout)
        message = data['messages'][-1]
        request = json.loads(message['content'].split('payload=', 1)[1][:-1])
        hyp = request['inputs'][1]['units']
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'custom.json'
            for bad in ('hyp:u01', 'ref:u01', '', None):
                hyp[1]['id'] = bad
                message['content'] = 'BARBET_SFT_REQUEST_V3(payload=' + json.dumps(request) + ')'
                path.write_text(json.dumps(data))
                for mode in ['--preview', '--inspect-ocr']:
                    result = cli('--messages', path, mode)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, '')
                    self.assertNotIn('訂單', result.stderr)

    def test_bad_messages_are_actionable_and_no_output_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'input.json'
            for item in ('{}', '[null]', '[{"role":"user","content":""}]',
                         '{"messages":[{"role":"user","content":"hi"}],"max_new_tokens":true}', '{'):
                path.write_text(item)
                result = cli('--messages', path, '--preview')
                self.assertEqual(result.returncode, 2)
                self.assertNotIn('Traceback', result.stderr)
            self.assertEqual(cli('--preview', '--output', path).returncode, 2)
            self.assertEqual(path.read_text(), '{')
            self.assertEqual(cli('--preview', '--ocr-pair', 'A', 'A').returncode, 2)
            self.assertEqual(cli('--preview', '--example', 'index').returncode, 2)

    def test_check_ocr_output_is_offline_and_rejects_truncation_or_wrong_edits(self):
        example = json.loads((ROOT / 'examples/ocr_correction.json').read_text(encoding='utf-8'))
        prediction = json.loads(example['reference'])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'result.json'
            def check(text, done=True):
                path.write_text(json.dumps(dict(eos=done, limit_reached=not done, prediction=text)))
                return cli('--example', 'ocr_correction', '--check-ocr-result', path)
            self.assertEqual(check(example['reference']).returncode, 0)
            self.assertEqual(check(example['reference'], False).returncode, 1)
            self.assertEqual(check('{"truncated"').returncode, 1)
            prediction['target']['action']['arguments']['target'] = 'hyp:u01'
            self.assertEqual(check(json.dumps(prediction)).returncode, 1)
            self.assertEqual(cli('--example', 'asr_correction', '--check-ocr-result', path).returncode, 1)
