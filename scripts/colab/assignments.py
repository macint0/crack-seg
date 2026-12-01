"""Inspect / clean up Colab VM assignments with the Colab CLI's own client and login.

Must run under the CLI's Python (it imports colab_cli):
    ~/.local/share/uv/tools/google-colab-cli/bin/python scripts/colab/assignments.py list
    ... assignments.py unassign <endpoint>
    ... assignments.py cleanup [--keep <endpoint> ...]   # unassign every VM not in --keep (stops billing)

Why: if the CLI's local session record is lost while the VM lives on, `colab stop` can no longer
reach it and it keeps billing (seen 1 Dec: an orphaned L4 at 2.33 CU/h).
"""
import argparse
import json

from colab_cli.common import state


def listed():
    out = []
    for a in state.client.list_assignments():
        d = a.__dict__ if hasattr(a, "__dict__") else dict(a)
        out.append({"endpoint": d.get("endpoint"), "accelerator": str(d.get("accelerator"))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "unassign", "cleanup"])
    ap.add_argument("endpoint", nargs="?")
    ap.add_argument("--keep", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "list":
        print(json.dumps(listed()))
    elif a.cmd == "unassign":
        state.client.unassign(a.endpoint)
        print(json.dumps({"unassigned": [a.endpoint]}))
    else:
        gone = []
        for x in listed():
            if x["endpoint"] not in a.keep:
                state.client.unassign(x["endpoint"])
                gone.append(x["endpoint"])
        print(json.dumps({"unassigned": gone}))


if __name__ == "__main__":
    main()
