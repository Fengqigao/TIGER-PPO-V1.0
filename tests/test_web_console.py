import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from unittest.mock import patch
from tiger_ppo.k8s_demo import Workload, make_job
from tiger_ppo.web_console import Console, handler_for, job_record, historical_results
from tiger_ppo.virtual_k8s import node_manifest, make_gpu_job, topology, GPU_RESOURCE


class FakeClient:
    def __init__(self):
        self.jobs = []
        self.created = []
        self.nodes = [node_manifest(i) for i in range(1, 57)]
        for node in self.nodes:
            node['status']['conditions'] = [{'type': 'Ready', 'status': 'True'}]
    def all_jobs(self):
        return self.jobs
    def create(self, jobs):
        self.created = jobs
        self.jobs = jobs
    def call(self, *args):
        if args[0] == 'logs':
            return 'completed'
        return json.dumps({'items': self.nodes if args[:2] == ('get', 'nodes') else []})


class WebConsoleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.client = FakeClient()
        self.console = Console(self.client, self.temp.name)

    def test_state_distinguishes_queued_pending_running_and_terminal(self):
        jobs = [make_job(Workload(n, 1, 1), i, 'run', 'tiger-ppo-demo') for i,n in enumerate(('a','b','c','d','e'))]
        for job in jobs[1:]:
            job['spec']['suspend'] = False
        jobs[3]['status'] = {'conditions':[{'type':'Complete','status':'True'}]}
        jobs[4]['status'] = {'conditions':[{'type':'Failed','status':'True'}]}
        pods = [{'metadata':{'name':'pod','labels':{'batch.kubernetes.io/job-name':'run-c'}},'spec':{'nodeName':'worker'},'status':{'phase':'Running'}}]
        self.assertEqual([job_record(j,pods)['state'] for j in jobs], ['Queued','Pending','Running','Complete','Failed'])
        self.client.jobs = jobs
        snapshot = self.console.snapshot()
        self.assertTrue(snapshot['connected'])
        self.assertEqual(snapshot['reserved'], 2)
        self.assertEqual(snapshot['capacity'], 448)
        self.assertFalse(snapshot['can_submit'])

    def test_simulated_node_allocations_release_capacity(self):
        a = make_gpu_job(Workload('a', 10, 1), 0, 'run', 'tiger-ppo-demo')
        self.assertEqual(a['spec']['parallelism'], 5)
        self.assertEqual(a['spec']['template']['spec']['containers'][0]['resources']['requests'][GPU_RESOURCE], '2')
        def pod(name, node, gpus):
            return {'metadata': {'name': name, 'labels': {'batch.kubernetes.io/job-name': name}},
                    'spec': {'nodeName': node, 'containers': [{'resources': {'requests': {GPU_RESOURCE: str(gpus)}}}]},
                    'status': {'phase': 'Running'}}
        pods = [pod('a', 'gpu-node-01', 8), pod('b', 'gpu-node-02', 6)]
        nodes, allocations = topology(self.client.nodes, pods)
        self.assertEqual(len(nodes), 56)
        self.assertEqual(sum(node['capacity'] for node in nodes), 448)
        self.assertEqual(sum(node['used'] for node in nodes), 14)
        pods[0]['status']['phase'] = 'Succeeded'
        nodes, allocations = topology(self.client.nodes, pods)
        self.assertEqual(nodes[0]['used'], 0)
        self.assertEqual(nodes[1]['used'], 6)
        self.assertEqual(allocations['b'], {'gpu-node-02': 6})

    def test_submission_validation_and_single_controller(self):
        with self.assertRaises(ValueError):
            self.console.submit({'policy':'joint','jobs':[]})
        with self.assertRaises(ValueError):
            self.console.submit({'policy':'fifo','jobs':[{'name':'oversized','slots':449,'seconds':1}]})
        with patch('tiger_ppo.web_console.threading.Thread') as worker:
            result = self.console.submit({'policy':'fifo','jobs':[{'name':'good','slots':448,'seconds':1}]})
            self.assertTrue(self.client.created[0]['spec']['suspend'])
            self.assertEqual(result['jobs'],1)
            worker.return_value.start.assert_called_once()
            with self.assertRaises(RuntimeError):
                self.console.submit({'policy':'fifo','jobs':[{'name':'second','slots':1,'seconds':1}]})
        self.assertIn('queued',Path(self.temp.name,'web-events.jsonl').read_text())

    def test_http_routes_and_token(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(self.console))
        runner=threading.Thread(target=server.serve_forever,daemon=True)
        runner.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base=f'http://127.0.0.1:{server.server_port}'
        with urlopen(base+'/api/state',timeout=5) as response:
            self.assertTrue(json.load(response)['connected'])
        with urlopen(base+'/',timeout=5) as response:
            self.assertIn('TIGER-PPO',response.read().decode('utf-8'))
        invalid=Request(base+'/api/runs',data=b'{}',headers={'Content-Type':'application/json'},method='POST')
        with self.assertRaises(HTTPError) as error:
            urlopen(invalid,timeout=5)
        self.assertEqual(error.exception.code,403)
        self.assertEqual(self.client.created,[])

    def test_logs_scope(self):
        with self.assertRaises(ValueError):
            self.console.logs('unrelated')
        self.client.jobs=[make_job(Workload('owned',1,1),0,'run','tiger-ppo-demo')]
        self.assertEqual(self.console.logs('run-owned'),'completed')

    def test_missing_research_data(self):
        self.assertFalse(historical_results(None)['available'])
        self.assertFalse(historical_results(Path(self.temp.name,'missing'))['available'])


if __name__ == '__main__':
    unittest.main()
