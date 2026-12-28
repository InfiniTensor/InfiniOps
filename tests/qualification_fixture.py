"""Synthetic linked identities for offline generator and projection unit tests."""


def verified_report(evidence):
    identity = dict(device=evidence["device"], torch=evidence["torch"],
                    library=evidence["library"], runner="d" * 64, transcript="b" * 64,
                    inputs=dict(providers="e" * 64, options="f" * 64,
                                packages=[evidence["package"]]))
    return dict(evidence, runs=[identity])
