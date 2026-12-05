"""F8a: blob store and job queue adapters. Each contract test runs on the local adapter
and on the AWS adapter against moto (an in-process S3/SQS stand-in; real AWS is not
tested here)."""

import threading
import time
from collections.abc import Iterator

import pytest

from app.core.settings import Settings
from app.storage.blob import (
    BlobNotFound,
    BlobStore,
    LocalBlobStore,
    S3BlobStore,
    check_key,
    open_blob_store,
)
from app.storage.queue import JobQueue, MemoryQueue, SqsQueue, open_job_queue

moto = pytest.importorskip("moto")
boto3 = pytest.importorskip("boto3")
REGION = "eu-west-2"
WHERE = {"LocationConstraint": REGION}


@pytest.fixture
def aws(monkeypatch) -> Iterator[None]:
    for name, value in {"AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test",
                        "AWS_DEFAULT_REGION": REGION}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    with moto.mock_aws():
        yield


@pytest.fixture(params=["local", "s3"])
def blobs(request, tmp_path) -> BlobStore:
    if request.param == "local":
        return LocalBlobStore(tmp_path / "blobs")
    request.getfixturevalue("aws")
    client = boto3.client("s3", region_name=REGION)
    client.create_bucket(Bucket="vi-blobs", CreateBucketConfiguration=WHERE)
    return S3BlobStore("vi-blobs", "site-a", client=client)


@pytest.fixture(params=["memory", "sqs"])
def queue(request) -> JobQueue:
    if request.param == "memory":
        return MemoryQueue()
    request.getfixturevalue("aws")
    client = boto3.client("sqs", region_name=REGION)
    return SqsQueue(client.create_queue(QueueName="teach")["QueueUrl"], client=client)


# -- blobs -------------------------------------------------------------------

def test_blobs_put_get_list_delete(blobs):
    assert blobs.list() == [] and not blobs.exists("a/b.json")
    blobs.put("prototypes/set-1/index.json", b"{}")
    blobs.put("prototypes/set-1/vectors-1.npy", b"\x00\x01")
    blobs.put("deployments/r1.json", b"r1")
    blobs.put("deployments/r1.json", b"r1 again")  # replaces
    assert blobs.get("deployments/r1.json") == b"r1 again"
    assert blobs.exists("prototypes/set-1/index.json")
    assert blobs.list("prototypes/") == ["prototypes/set-1/index.json",
                                         "prototypes/set-1/vectors-1.npy"]
    assert blobs.list() == ["deployments/r1.json", *blobs.list("prototypes/")]
    blobs.delete("deployments/r1.json")
    blobs.delete("deployments/r1.json")  # missing is fine
    with pytest.raises(BlobNotFound):
        blobs.get("deployments/r1.json")
    with pytest.raises(BlobNotFound):
        blobs.get("prototypes")  # a folder is not a blob


@pytest.mark.parametrize("key", ["", "/abs", "a//b", "../x", "a/../b", ".hidden", "a/.tmp",
                                 "con", "a/nul.txt", "a\\b", "a b", "x/" + "y" * 600, "A",
                                 "a/Set", "a.", "a/b."])
def test_bad_keys_are_refused(blobs, key):
    with pytest.raises(ValueError):
        blobs.put(key, b"x")


def test_good_keys():
    for key in ["a", "a/b.c", "prototypes/my_set-2/vectors-0123abcd.npy", "x.tar.gz"]:
        assert check_key(key) == key


def test_local_blobs_do_not_follow_links_out(tmp_path):
    import os

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_bytes(b"x")
    root = tmp_path / "blobs"
    root.mkdir()
    try:
        os.symlink(outside, root / "link", target_is_directory=True)
    except OSError:
        try:  # Windows without symlink rights: a junction does the same
            import _winapi
            _winapi.CreateJunction(str(outside), str(root / "link"))
        except (ImportError, OSError):
            pytest.skip("this machine allows neither symlinks nor junctions")
    store = LocalBlobStore(root)
    with pytest.raises(ValueError, match="outside"):
        store.get("link/secret")
    with pytest.raises(ValueError, match="outside"):
        store.put("link/new", b"x")


def test_local_blobs_hide_temp_files(tmp_path):
    store = LocalBlobStore(tmp_path / "blobs")
    store.put("a/b", b"1")
    (tmp_path / "blobs" / "a" / ".b.123.tmp").write_bytes(b"partial")  # a write in progress
    assert store.list() == ["a/b"]
    assert LocalBlobStore(tmp_path / "none").list() == []


def test_s3_prefix_keeps_sites_apart(aws):
    client = boto3.client("s3", region_name=REGION)
    client.create_bucket(Bucket="vi-blobs", CreateBucketConfiguration=WHERE)
    a = S3BlobStore("vi-blobs", "site-a/", client=client)
    b = S3BlobStore("vi-blobs", "site-b", client=client)
    a.put("k", b"a")
    assert b.list() == [] and not b.exists("k") and a.list() == ["k"]
    assert client.list_objects_v2(Bucket="vi-blobs")["Contents"][0]["Key"] == "site-a/k"


def test_s3_needs_a_bucket():
    with pytest.raises(ValueError, match="bucket"):
        S3BlobStore("", client=object())


# -- queue -------------------------------------------------------------------

def test_queue_send_receive_ack(queue):
    assert queue.receive() is None
    sent = queue.send({"kind": "teach", "job": "j1"})
    m = queue.receive(visibility_s=30)
    assert m is not None and m.id == sent and m.body == {"kind": "teach", "job": "j1"}
    assert m.receives == 1
    assert queue.receive() is None  # hidden while it is being worked on
    queue.ack(m)
    assert queue.receive() is None


def test_an_unacked_message_comes_back_after_its_visibility(queue):
    queue.send({"job": "j1"})
    first = queue.receive(visibility_s=1)
    assert first is not None
    time.sleep(1.3)
    again = queue.receive(wait_s=3)
    assert again is not None and again.id == first.id and again.receives == 2
    queue.ack(again)
    assert queue.receive() is None


def test_release_shows_the_message_again_now(queue):
    queue.send({"job": "j1"})
    m = queue.receive(visibility_s=60)
    assert m is not None
    queue.release(m)
    again = queue.receive(wait_s=3)  # SQS may take a moment to show it again; a worker waits
    assert again is not None and again.id == m.id


def test_extend_keeps_a_long_job_hidden(queue):
    queue.send({"job": "j1"})
    m = queue.receive(visibility_s=1)
    assert m is not None
    queue.extend(m, 30)
    time.sleep(1.3)
    assert queue.receive() is None  # still ours
    queue.ack(m)


def test_queue_limits(queue):
    with pytest.raises(ValueError):
        queue.receive(wait_s=21)
    with pytest.raises(ValueError):
        queue.receive(visibility_s=0)


def test_memory_queue_wakes_a_waiting_worker_and_ignores_stale_receipts():
    q = MemoryQueue()
    got = []
    worker = threading.Thread(target=lambda: got.append(q.receive(wait_s=5)))
    worker.start()
    time.sleep(0.1)
    q.send({"job": "j1"})
    worker.join(2)
    assert got and got[0] is not None and got[0].body == {"job": "j1"}
    m = q.receive()
    assert m is None
    # A delivery that timed out and was taken by another worker cannot be acked twice.
    q.send({"job": "j2"})
    old = q.receive(visibility_s=0.05)
    assert old is not None
    time.sleep(0.1)
    new = q.receive(visibility_s=60)
    assert new is not None and new.id == old.id and new.receipt != old.receipt
    with pytest.raises(LookupError):
        q.extend(old, 60)
    q.ack(old)  # stale: does nothing
    q.release(new)
    assert q.receive() is not None


def test_memory_queue_waiters_wake_for_a_new_deadline():
    q = MemoryQueue()
    got: list = []

    def work() -> None:
        got.append(q.receive(wait_s=5, visibility_s=0.2))

    workers = [threading.Thread(target=work) for _ in range(2)]
    for w in workers:
        w.start()
    time.sleep(0.1)
    started = time.monotonic()
    q.send({"job": "j1"})  # one worker takes it and never acks; the other gets it again
    for w in workers:
        w.join(5)
    assert len(got) == 2 and all(m is not None for m in got)
    assert time.monotonic() - started < 1.0  # at about 0.2 s, not at the end of the wait


def test_memory_queue_sends_a_copy():
    q = MemoryQueue()
    body = {"job": ["a"]}
    q.send(body)
    body["job"].append("b")
    m = q.receive()
    assert m is not None and m.body == {"job": ["a"]}
    with pytest.raises(TypeError):
        q.send({"bad": object()})


# -- settings ----------------------------------------------------------------

def test_settings_pick_the_backends(tmp_path, aws):
    local = Settings(data_dir=tmp_path)
    store = open_blob_store(local)
    assert isinstance(store, LocalBlobStore) and store.root == tmp_path / "blobs"
    assert isinstance(open_job_queue(local), MemoryQueue)

    client = boto3.client("sqs", region_name=REGION)
    url = client.create_queue(QueueName="teach")["QueueUrl"]
    cloud = Settings(data_dir=tmp_path, blob_backend="s3", s3_bucket="vi-blobs",
                     queue_backend="sqs", sqs_queue_url=url, aws_region=REGION)
    assert isinstance(open_blob_store(cloud), S3BlobStore)
    sqs = open_job_queue(cloud)
    sqs.send({"job": "x"})
    m = sqs.receive()
    assert m is not None and m.body == {"job": "x"}
    with pytest.raises(ValueError, match="URL"):
        open_job_queue(Settings(data_dir=tmp_path, queue_backend="sqs"))


def test_sqs_extend_reports_an_expired_receipt_as_lost():
    from types import SimpleNamespace

    from botocore.exceptions import ClientError

    class Expired:
        exceptions = SimpleNamespace(ClientError=ClientError)  # the boto3 client shape

        def change_message_visibility(self, **kwargs):
            raise ClientError({"Error": {"Code": "InvalidParameterValue",
                                         "Message": "The receipt handle has expired."}},
                              "ChangeMessageVisibility")

    from app.storage.queue import Message

    with pytest.raises(LookupError):
        SqsQueue("https://sqs/q", client=Expired()).extend(Message("m", {}, "r", 1), 30)
