# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import xml.etree.ElementTree as ET

import pytest

from msccl.algorithm import Algorithm, Step
from msccl.collectives import allreduce
from msccl.instance import Instance
from msccl.ncclize import ncclize
from msccl.topologies import fully_connected


@pytest.mark.parametrize('instances', [1, 2])
def test_allreduce_exchange(instances):
    step = Step(1, [(0, 0, 1), (0, 1, 0)])
    algo = Algorithm.make_implementation(allreduce(2), fully_connected(2), Instance(1), [step])
    xml = ET.fromstring(ncclize(algo, instances=instances))
    for gpu in xml:
        assert int(gpu.get('s_chunks')) == instances
        copies = gpu.find("tb[@send='-1'][@recv='-1']")
        snapshot, output = copies.findall("step[@type='cpy']")
        assert snapshot.get('srcbuf') == 'i' and snapshot.get('dstbuf') == 's'
        assert int(snapshot.get('cnt')) == instances
        assert output.get('srcbuf') == 'i' and output.get('dstbuf') == 'o'

        # Both the send and the reduction must wait for the original input to be saved.
        sends = gpu.findall("tb/step[@type='s']")
        reductions = gpu.findall("tb/step[@type='rrc']")
        assert len(sends) == len(reductions) == instances
        assert all(op.get('srcbuf') == 's' for op in sends)
        assert all(op.get('dstbuf') == 'i' for op in reductions)
        for op in sends + reductions:
            assert op.get('depid') == copies.get('id')
            assert op.get('deps') == snapshot.get('s')


def test_allreduce_reuses_snapshot_after_send():
    steps = [Step(1, [(0, rank, rank ^ bit) for rank in range(4)]) for bit in (1, 2)]
    algo = Algorithm.make_implementation(allreduce(4), fully_connected(4), Instance(2), steps)
    for gpu in ET.fromstring(ncclize(algo)):
        assert gpu.get('s_chunks') == '1'
        copies = gpu.find("tb[@send='-1'][@recv='-1']")
        first, second, output = copies.findall("step[@type='cpy']")
        assert first.get('dstoff') == second.get('dstoff') == '0'
        assert output.get('dstbuf') == 'o'
        # The second copy needs both the old send and the new reduction.
        deps = {(op.get('depid'), op.get('deps')) for op in copies
                if int(first.get('s')) < int(op.get('s')) <= int(second.get('s'))}
        assert {gpu.find(f"tb[@id='{tb}']/step[@s='{s}']").get('type')
                for tb, s in deps} == {'s', 'rrc'}


@pytest.mark.parametrize('merge_contiguous', [True, False])
def test_contiguous_exchange_snapshots(merge_contiguous):
    chunks = 128
    step = Step(chunks, [(addr, rank, 1 - rank) for addr in range(chunks) for rank in range(2)])
    instance = Instance(1, chunks=chunks, extra_rounds=chunks - 1)
    algo = Algorithm.make_implementation(allreduce(2), fully_connected(2), instance, [step])
    for gpu in ET.fromstring(ncclize(algo, merge_contiguous=merge_contiguous)):
        copies = gpu.find("tb[@send='-1'][@recv='-1']")
        snapshots = copies.findall("step[@dstbuf='s']")
        assert len(snapshots) == (1 if merge_contiguous else chunks)
        assert sum(int(op.get('cnt')) for op in snapshots) == chunks
        if merge_contiguous:
            assert len(copies) == 2  # One snapshot and one final copy.
            for op in gpu.findall("tb/step[@type='s']") + gpu.findall("tb/step[@type='rrc']"):
                assert op.get('depid') == copies.get('id')
                assert op.get('deps') == snapshots[0].get('s')
