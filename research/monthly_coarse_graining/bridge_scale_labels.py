"""Isolated C1 label subprocess, using all B15 five-arm checks."""

if __name__ == "__main__":
    import os

    import psutil

    from . import bridge_expand_labels as labels

    args = labels.options()
    os.environ.update(labels.ENV)
    psutil.Process().cpu_affinity([args.cpu])
    from . import bridge_scale_teacher

    with bridge_scale_teacher.binding():
        labels.worker(args)
