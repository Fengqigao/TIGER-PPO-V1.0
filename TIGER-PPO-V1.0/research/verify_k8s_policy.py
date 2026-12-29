"""Exercise policy substitution and voluntary wait on the local CPU-only kind cluster."""
import json
import uuid
from tiger_ppo.k8s_demo import (
    Kubectl, Workload, make_job, first_feasible, dispatch, terminal, slots, ORDER,
)


def main():
    context, namespace = 'kind-tiger-ppo', 'tiger-ppo-demo'
    run = f'policy-{uuid.uuid4().hex[:8]}'
    capacity = 4
    client = Kubectl(context, namespace)
    if any(not terminal(job) for job in client.all_jobs()):
        raise RuntimeError('Another demo run has active Jobs')
    workloads = [Workload('first', 3, 2), Workload('second', 2, 2)]
    client.create([make_job(w, i, run, namespace) for i, w in enumerate(workloads)])
    events = []
    waits = 0

    def emit(line):
        print(line, flush=True)
        events.append(json.loads(line))

    def policy(jobs, capacity):
        nonlocal waits
        _, free = first_feasible(jobs, capacity)
        candidates = [job for job in jobs if not terminal(job)
                      and job['spec'].get('suspend', False) and slots(job) <= free]
        if waits < 2:
            assert all(job['spec'].get('suspend', False) for job in jobs)
            waits += 1
            emit(json.dumps({'event': 'voluntary_wait', 'run': run, 'free_slots': free}))
            return None, free
        if not candidates:
            return None, free
        job = max(candidates, key=lambda j: int(j['metadata']['annotations'][ORDER]))
        return job['metadata']['name'], free

    emit(json.dumps({'event': 'queued', 'run': run, 'jobs': len(workloads), 'capacity': capacity,
                     'mode': 'cpu-policy-interface-test'}))
    result = dispatch(client, run, capacity, len(workloads), timeout=300, emit=emit, policy=policy)
    releases = [event for event in events if event['event'] == 'released']
    assert result == 0 and waits == 2
    assert [event['job'] for event in releases] == [f'{run}-second', f'{run}-first']
    assert max(event['reserved_slots_after'] for event in releases) <= capacity
    assert all(terminal(job) == 'Complete' for job in client.list_jobs(run))
    emit(json.dumps({'event': 'policy_interface_verified', 'run': run, 'complete': 2,
                     'voluntary_waits': waits, 'max_reserved_slots': max(e['reserved_slots_after'] for e in releases)}))


if __name__ == '__main__':
    main()
