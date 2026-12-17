"""Compatibility helpers for bppy 1.0.2.

The paper experiments ran in a cluster env whose installed bppy had a hand-added
`BProgram.super_step` method (site-packages edit, 2025-01-21). PyPI bppy 1.0.2 has no such
method, so it is vendored here verbatim as a function.
"""


def super_step(bprog, external_event):
    """Enqueue an external event, then run selected events until none is selectable."""
    bprog.enqueue_external_event(external_event)
    event = bprog.next_event()
    interrupted = False
    while event is not None and not interrupted:
        if bprog.listener:
            interrupted = bprog.listener.event_selected(b_program=bprog, event=event)
        bprog.advance_bthreads(bprog.tickets, event)
        event = bprog.next_event()
