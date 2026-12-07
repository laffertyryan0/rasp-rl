import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import agent
import export
import publish
from run_nanobot import config


class Controls(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = agent.ROOT
        agent.ROOT = pathlib.Path(self.tmp.name)

    def tearDown(self):
        agent.ROOT = self.old
        self.tmp.cleanup()

    def apply(self, data):
        p = agent.ROOT / 'input.json'
        p.write_text(json.dumps(data))
        publish.publish(p)

    def test_paths(self):
        for p in ['../bad', '/etc/passwd', '.git/config', 'src/.env', 'src//a', 'src/./a', 'docs/workflow-proposals/evil.txt']:
            with self.subTest(p=p), self.assertRaises(ValueError):
                agent.path_for(p)

    def test_nanobot_config(self):
        c = config(agent.ROOT, 'https://example.com/v1', 'model', 'test-key')
        self.assertTrue(c['tools']['exec']['enable'])
        self.assertEqual(c['tools']['exec']['sandbox'], 'bwrap')
        self.assertEqual(c['agents']['defaults']['fallbackModels'], [])
        with self.assertRaises(ValueError):
            config(agent.ROOT, 'http://example.com', 'model', 'key')

    def test_active_and_inert(self):
        self.apply({'.github/workflows/dev.yml': 'danger', 'src/a.py': 'ok', 'automation/agent.py': 'proposal'})
        self.assertFalse((agent.ROOT / '.github/workflows/dev.yml').exists())
        self.assertFalse((agent.ROOT / 'automation/agent.py').exists())
        self.assertEqual((agent.ROOT / 'src/a.py').read_text(), 'ok')
        text = (agent.ROOT / publish.proposal_path('.github/workflows/dev.yml')).read_text()
        self.assertEqual(json.loads(text)['content'], 'danger')

    def test_symlink(self):
        (agent.ROOT / 'src').symlink_to('/tmp', target_is_directory=True)
        with self.assertRaises(ValueError):
            agent.path_for('src/a.py')

    def test_delete(self):
        self.apply({'src/a.py': 'ok', 'AGENTS.md': 'new'})
        (agent.ROOT / 'AGENTS.md').write_text('original')
        self.apply({'src/a.py': None, 'AGENTS.md': None})
        self.assertFalse((agent.ROOT / 'src/a.py').exists())
        self.assertEqual((agent.ROOT / 'AGENTS.md').read_text(), 'original')
        text = (agent.ROOT / publish.proposal_path('AGENTS.md')).read_text()
        self.assertEqual(json.loads(text)['operation'], 'delete')

    def test_conflicting_destinations(self):
        with self.assertRaises(ValueError):
            self.apply({'src/a': 'file', 'src/a/b': 'other'})
        self.assertFalse((agent.ROOT / 'src/a').exists())

    def test_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as baseline:
            b = pathlib.Path(baseline)
            subprocess.run(['git', 'init', '-q', baseline], check=True)
            (b / 'src').mkdir()
            (b / 'src/old.py').write_text('old')
            (b / 'src/unchanged.py').write_text('same')
            subprocess.run(['git', '-C', baseline, 'add', '.'], check=True)
            (agent.ROOT / 'src').mkdir()
            (agent.ROOT / 'src/new.py').write_text('new')
            (agent.ROOT / 'src/unchanged.py').write_text('same')
            out = b / 'out.json'
            export.export(out, b)
            self.assertEqual(json.loads(out.read_text()), {'src/new.py': 'new', 'src/old.py': None})

    def test_reject_binary_and_large(self):
        for content in ['\x00', 'x' * (agent.MAX_FILE + 1)]:
            with self.assertRaises(ValueError):
                self.apply({'src/a.py': content})


if __name__ == '__main__':
    unittest.main()
