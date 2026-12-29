"""KWOK-backed GPU nodes and Kubernetes-native job resource requests."""
import argparse
import json
import math

from .k8s_demo import Kubectl, make_job

GPU_PER_NODE = 8
NODE_COUNT = 56
CAPACITY = NODE_COUNT * GPU_PER_NODE
NODE_LABEL = 'tiger-ppo/virtual-gpu-node'
GPU_RESOURCE = 'nvidia.com/gpu'
DURATION = 'tiger-ppo/duration'
KWOK_VERSION = 'v0.8.0'


def node_manifest(index):
    name = f'gpu-node-{index:02d}'
    resources = {'cpu': '32', 'memory': '256Gi', 'pods': '110', GPU_RESOURCE: str(GPU_PER_NODE)}
    return {'apiVersion': 'v1', 'kind': 'Node',
            'metadata': {'name': name, 'labels': {NODE_LABEL: 'true', 'kubernetes.io/hostname': name,
                         'kubernetes.io/arch': 'amd64', 'kubernetes.io/os': 'linux', 'node-role.kubernetes.io/worker': ''},
                         'annotations': {'kwok.x-k8s.io/node': 'fake', 'node.alpha.kubernetes.io/ttl': '0'}},
            'spec': {'taints': [{'key': 'kwok.x-k8s.io/node', 'value': 'fake', 'effect': 'NoSchedule'}]},
            'status': {'capacity': resources, 'allocatable': resources, 'phase': 'Running',
                       'nodeInfo': dict(architecture='amd64', bootID='', containerRuntimeVersion='kwok',
                           kernelVersion='', kubeProxyVersion='fake', kubeletVersion='fake', machineID='', operatingSystem='linux', osImage='KWOK', systemUUID='')}}


def make_gpu_job(workload, order, run, namespace):
    job = make_job(workload, order, run, namespace)
    # Equal-size shards preserve the exact aggregate request, including nonmultiples of eight.
    per_pod = math.gcd(workload.slots, GPU_PER_NODE)
    replicas = workload.slots // per_pod
    spec = job['spec']
    spec.update(parallelism=replicas, completions=replicas)
    template = spec['template']
    template['metadata']['annotations'] = {DURATION: f'{workload.seconds}s'}
    pod = template['spec']
    pod['nodeSelector'] = {NODE_LABEL: 'true'}
    pod['tolerations'] = [{'key': 'kwok.x-k8s.io/node', 'operator': 'Equal', 'value': 'fake', 'effect': 'NoSchedule'}]
    container = pod['containers'][0]
    for key in ('requests', 'limits'):
        container['resources'][key][GPU_RESOURCE] = str(per_pod)
    return job


def topology(nodes, pods):
    virtual = {node['metadata']['name']: node for node in nodes
               if node['metadata'].get('labels', {}).get(NODE_LABEL) == 'true'}
    allocations = {}
    by_node = {name: {} for name in virtual}
    for pod in pods:
        node = pod['spec'].get('nodeName')
        if node not in virtual or pod.get('status', {}).get('phase') in ('Succeeded', 'Failed'):
            continue
        request = sum(int(container.get('resources', {}).get('requests', {}).get(GPU_RESOURCE, '0'))
                      for container in pod['spec']['containers'])
        if not request:
            continue
        name = pod['metadata'].get('labels', {}).get('batch.kubernetes.io/job-name', pod['metadata']['name'])
        by_node[node][name] = by_node[node].get(name, 0) + request
        allocation = allocations.setdefault(name, {})
        allocation[node] = allocation.get(node, 0) + request
    result = []
    for name, node in sorted(virtual.items()):
        capacity = int(node.get('status', {}).get('allocatable', {}).get(GPU_RESOURCE, '0'))
        used = sum(by_node[name].values())
        ready = any(x['type'] == 'Ready' and x['status'] == 'True' for x in node.get('status', {}).get('conditions', []))
        result.append(dict(name=name, capacity=capacity, used=used, available=capacity-used, ready=ready,
                           jobs=[dict(name=job, gpus=count) for job, count in sorted(by_node[name].items())]))
    return result, allocations


def setup(client):
    base = f'https://github.com/kubernetes-sigs/kwok/releases/download/{KWOK_VERSION}'
    client.call('apply', '-f', base + '/kwok.yaml', timeout=180)
    client.call('apply', '-f', base + '/stage-fast.yaml', timeout=180)
    # Apply per-Pod simulation duration to the standard KWOK Job completion stage.
    patch = {'spec': {'delay': {'durationFrom': {'jq': {'expression': '.metadata.annotations["tiger-ppo/duration"] // "0s"'}}}}}
    client.call('patch', 'stage', 'pod-complete', '--type=merge', '-p', json.dumps(patch))
    client.call('rollout', 'status', 'deployment/kwok-controller', '--timeout=120s', timeout=150)
    nodes = [node_manifest(i) for i in range(1, NODE_COUNT + 1)]
    client.call('apply', '-f', '-', payload=json.dumps({'apiVersion': 'v1', 'kind': 'List', 'items': nodes}))
    client.call('wait', '--for=condition=Ready', 'node', '-l', NODE_LABEL+'=true', '--timeout=90s', timeout=120)
    result, _ = topology(json.loads(client.call('get', 'nodes', '-o', 'json'))['items'], [])
    if len(result) != NODE_COUNT or sum(n['capacity'] for n in result) != CAPACITY or not all(n['ready'] for n in result):
        raise RuntimeError('Virtual GPU pool did not become ready')
    print(f'{NODE_COUNT} Kubernetes virtual workers ready; {CAPACITY} allocatable GPUs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', default='kind-tiger-ppo')
    args = parser.parse_args()
    setup(Kubectl(args.context, 'kube-system'))


if __name__ == '__main__':
    main()
