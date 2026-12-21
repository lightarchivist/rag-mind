"""Start the web app in Docker as the unprivileged `ragmind` user.

RagMind 3.0.9 and earlier ran as root, so the files in an existing data volume
belong to root. Started as root (Docker's default), this hands the data folder
to the ragmind user (only files that aren't theirs yet), gives up root and
starts uvicorn. Started as another user (docker run --user …), it just starts
uvicorn. Standard library only, so it works in any Python image.
"""
import os
import pwd
import sys

USER = "ragmind"
DEFAULT = ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]


def hand_over(folder: str, uid: int, gid: int) -> int:
    """Give every file and folder under `folder` to uid:gid. Returns how many changed."""
    changed = 0
    for root, dirs, files in os.walk(folder):
        for path in [root] + [os.path.join(root, n) for n in dirs + files]:
            st = os.lstat(path)
            if (st.st_uid, st.st_gid) != (uid, gid):
                os.lchown(path, uid, gid)          # a link itself, never what it points to
                changed += 1
    return changed


def main(argv: list[str]) -> None:
    cmd = argv or DEFAULT
    if os.getuid() == 0:
        user = pwd.getpwnam(USER)
        data = os.environ.get("DATA_DIR", "/data")
        os.makedirs(data, exist_ok=True)
        changed = hand_over(data, user.pw_uid, user.pw_gid)
        if changed:
            print(f"RagMind: {changed} files and folders in {data} now belong to the {USER} user", flush=True)
        os.setgroups([])
        os.setgid(user.pw_gid)
        os.setuid(user.pw_uid)
        os.environ["HOME"] = user.pw_dir
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main(sys.argv[1:])
