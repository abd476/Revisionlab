import unittest
from importlib.util import find_spec

from src.local_model import LocalModel, parts


class Segments(unittest.TestCase):
    def test_preserves_lines(self):
        text = 'Hi.  Next!\r\nMeet at 3. Wait.\n'
        chunks = list(parts(text))
        self.assertEqual(''.join(chunks), text)
        self.assertIn('Meet at 3. Wait.', chunks)

    def test_protected(self):
        text = 'It may cost $25.'
        self.assertEqual(LocalModel.__new__(LocalModel).sentence(text), (text, 'protected'))


@unittest.skipUnless(find_spec('fastapi') and find_spec('httpx'), 'Install requirements-app.txt')
class Editor(unittest.TestCase):
    def test_local_api(self):
        from fastapi.testclient import TestClient
        from src.api import create_app

        class Engine:
            device = 'cpu'
            names = ['Replay']

            def revise(self, text, name):
                return [dict(original=text, revision='Edited.', status='suggestion')]

        with TestClient(create_app(Engine)) as client:
            self.assertIn('RevisionLab', client.get('/').text)
            self.assertEqual(client.get('/health').json()['models'], Engine.names)
            url = '/v1/revisions'
            data = dict(text='Original.', model='Replay')
            self.assertEqual(client.post(url, json=data).json()['revision'], 'Edited.')
            self.assertEqual(client.post(url, json=data, headers={'Origin':'https://example.org'}).status_code, 403)
            for text in [' ', 'x'*2001]:
                self.assertEqual(client.post(url, json=dict(data, text=text)).status_code, 422)
            self.assertEqual(client.post(url, json=dict(data, model='Other')).status_code, 422)
