import os
import time
import math
import threading
import multiprocessing as mp

import numpy as np
import psutil
from dask.distributed import Client, LocalCluster


def generate_dataset(n_samples=10000, n_features=2, n_clusters=4, seed=42, return_labels=False):
    rng = np.random.default_rng(seed)
    points_per_cluster = n_samples // n_clusters
    remainder = n_samples % n_clusters
    centers = rng.uniform(-100, 100, size=(n_clusters, n_features))

    data_parts, label_parts = [], []
    for i in range(n_clusters):
        count = points_per_cluster + (1 if i < remainder else 0)
        data_parts.append(rng.normal(loc=centers[i], scale=10, size=(count, n_features)))
        label_parts.append(np.full(count, i))

    data = np.vstack(data_parts)
    true_labels = np.concatenate(label_parts)

    perm = rng.permutation(len(data))
    data, true_labels = data[perm], true_labels[perm]

    if return_labels:
        return data, centers, true_labels
    return data, centers


def initialize_centroids(data, n_clusters, seed=42):
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(data), size=n_clusters, replace=False)
    return data[indices].copy()


def assign_clusters(data, centroids):
    distances = np.sum((data[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    return np.argmin(distances, axis=1)


def partial_stats(chunk, centroids):
    t_start = time.time()
    t0 = time.perf_counter()
    labels = assign_clusters(chunk, centroids)
    k, f = centroids.shape
    counts = np.bincount(labels, minlength=k)
    sums = np.zeros((k, f))
    for j in range(f):
        sums[:, j] = np.bincount(labels, weights=chunk[:, j], minlength=k)
    return sums, counts, time.perf_counter() - t0, os.getpid(), t_start, time.time()


def update_centroids(centroids, total_sums, total_counts):
    new = centroids.copy()
    mask = total_counts > 0
    new[mask] = total_sums[mask] / total_counts[mask][:, None]
    return new


def final_inertia(data, centroids, block=100000):
    labels = np.concatenate([
        assign_clusters(data[i:i + block], centroids)
        for i in range(0, len(data), block)
    ])
    return labels, float(np.sum((data - centroids[labels]) ** 2))


def pack_result(labels, centroids, inertia, per_iter, walls, n_workers, compute_time, setup_time):
    task_times, worker_stats, comm, records = [], {}, 0.0, []
    for it, (res, wall) in enumerate(zip(per_iter, walls)):
        times = [r[2] for r in res]
        task_times.extend(times)
        for r in res:
            w = worker_stats.setdefault(str(r[3]), {"tasks": 0, "busy_time": 0.0})
            w["tasks"] += 1
            w["busy_time"] += r[2]
            records.append({"worker": str(r[3]), "iteration": it, "start": r[4], "end": r[5]})
        comm += max(wall - sum(times) / max(n_workers, 1), 0.0)
    return {
        "labels": labels, "centroids": centroids,
        "iterations": len(per_iter), "inertia": inertia,
        "task_times": task_times, "worker_stats": worker_stats, "task_records": records,
        "comm_overhead": comm, "completed": len(task_times), "failed": 0,
        "compute_time": compute_time, "setup_time": setup_time,
    }


class PeakMemory:
    """Measures peak memory of the main process plus all child processes (workers)."""

    def __enter__(self):
        self.peak = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def _loop(self):
        p = psutil.Process()
        while not self._stop.is_set():
            try:
                total = p.memory_info().rss
                for c in p.children(recursive=True):
                    try:
                        total += c.memory_info().rss
                    except psutil.Error:
                        pass
                self.peak = max(self.peak, total / 1024 ** 2)
            except psutil.Error:
                pass
            time.sleep(0.05)

    def __exit__(self, *args):
        self._stop.set()
        self._t.join()


def kmeans_sequential(data, n_clusters, max_iter=100, tolerance=1e-4, seed=42,
                      progress_callback=None, stop_event=None):
    centroids = initialize_centroids(data, n_clusters, seed)
    per_iter, walls = [], []
    t_start = time.perf_counter()

    for _ in range(max_iter):
        if stop_event is not None and stop_event.is_set():
            break
        t0 = time.perf_counter()
        res = partial_stats(data, centroids)
        walls.append(time.perf_counter() - t0)
        per_iter.append([res])

        new_centroids = update_centroids(centroids, res[0], res[1])
        movement = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids

        if progress_callback:
            progress_callback(len(per_iter), max_iter)
        if movement < tolerance:
            break

    labels, inertia = final_inertia(data, centroids)
    compute_time = time.perf_counter() - t_start
    return pack_result(labels, centroids, inertia, per_iter, walls, 1, compute_time, 0.0)


_MP_DATA = None


def _mp_init(data):
    global _MP_DATA
    _MP_DATA = data


def _mp_task(args):
    start, end, centroids = args
    return partial_stats(_MP_DATA[start:end], centroids)


def kmeans_multiprocessing(data, n_clusters, n_workers=2, chunk_size=1000, max_iter=100,
                           tolerance=1e-4, seed=42, scheduling="dynamic",
                           progress_callback=None, stop_event=None):
    centroids = initialize_centroids(data, n_clusters, seed)
    ranges = [(i, min(i + chunk_size, len(data))) for i in range(0, len(data), chunk_size)]
 
    cs = max(1, math.ceil(len(ranges) / n_workers)) if scheduling == "static" else 1

    t_setup = time.perf_counter()
    pool = mp.Pool(processes=n_workers, initializer=_mp_init, initargs=(data,))
    setup_time = time.perf_counter() - t_setup

    per_iter, walls = [], []
    try:
        t_start = time.perf_counter()
        for _ in range(max_iter):
            if stop_event is not None and stop_event.is_set():
                break
            t0 = time.perf_counter()
            results = pool.map(_mp_task, [(s, e, centroids) for s, e in ranges], chunksize=cs)
            walls.append(time.perf_counter() - t0)
            per_iter.append(results)

            total_sums = sum(r[0] for r in results)
            total_counts = sum(r[1] for r in results)
            new_centroids = update_centroids(centroids, total_sums, total_counts)
            movement = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids

            if progress_callback:
                progress_callback(len(per_iter), max_iter)
            if movement < tolerance:
                break

        labels, inertia = final_inertia(data, centroids)
        compute_time = time.perf_counter() - t_start
    finally:
        pool.close()
        pool.join()

    return pack_result(labels, centroids, inertia, per_iter, walls, n_workers, compute_time, setup_time)


def _dask_task(data, start, end, centroids):
    return partial_stats(data[start:end], centroids)


def kmeans_dask(data, n_clusters, n_workers=2, chunk_size=1000, max_iter=100,
                tolerance=1e-4, seed=42, scheduling="dynamic",
                progress_callback=None, stop_event=None, client=None):
    t_setup = time.perf_counter()
    own_client = client is None
    cluster = None
    if own_client:
        cluster = LocalCluster(n_workers=n_workers, threads_per_worker=1,
                               processes=True, dashboard_address=None)
        client = Client(cluster)
    setup_time = time.perf_counter() - t_setup

    data_fut, per_iter, walls = None, [], []
    try:
        t_start = time.perf_counter()
        centroids = initialize_centroids(data, n_clusters, seed)
        ranges = [(i, min(i + chunk_size, len(data))) for i in range(0, len(data), chunk_size)]

        data_fut = client.scatter(data, broadcast=True)
        addrs = list(client.scheduler_info().get("workers", {}))

        for _ in range(max_iter):
            if stop_event is not None and stop_event.is_set():
                break
            t0 = time.perf_counter()
            c_fut = client.scatter(centroids, broadcast=True)
            if scheduling == "static" and addrs:
                futs = [client.submit(_dask_task, data_fut, s, e, c_fut, pure=False,
                                      workers=[addrs[i % len(addrs)]], allow_other_workers=False)
                        for i, (s, e) in enumerate(ranges)]
            else:
                futs = [client.submit(_dask_task, data_fut, s, e, c_fut, pure=False, retries=2)
                        for s, e in ranges]
            results = client.gather(futs)
            walls.append(time.perf_counter() - t0)
            per_iter.append(results)

            total_sums = sum(r[0] for r in results)
            total_counts = sum(r[1] for r in results)
            new_centroids = update_centroids(centroids, total_sums, total_counts)
            movement = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids

            if progress_callback:
                progress_callback(len(per_iter), max_iter)
            if movement < tolerance:
                break

        labels, inertia = final_inertia(data, centroids)
        compute_time = time.perf_counter() - t_start
    finally:
        if own_client:
            client.close()
            cluster.close()
        elif data_fut is not None:
            client.cancel([data_fut])

    return pack_result(labels, centroids, inertia, per_iter, walls, n_workers, compute_time, setup_time)


def run(algorithm, mode, params):
    if algorithm != "kmeans":
        raise ValueError("Unsupported algorithm")

    data = params.get("data")
    if data is None:
        data, _ = generate_dataset(
            params.get("dataset_size", 10000), params.get("n_features", 2),
            params["n_clusters"], params.get("seed", 42))

    n_clusters = params["n_clusters"]
    kw = dict(max_iter=params.get("max_iter", 100), seed=params.get("seed", 42),
              progress_callback=params.get("progress_callback"),
              stop_event=params.get("stop_event"))
    n_workers = params.get("n_workers", 2)
    chunk_size = params.get("chunk_size", 1000)
    scheduling = params.get("scheduling", "dynamic")

    with PeakMemory() as mem:
        if mode == "sequential":
            output = kmeans_sequential(data, n_clusters, **kw)
        elif mode == "multiprocessing":
            output = kmeans_multiprocessing(data, n_clusters, n_workers=n_workers,
                                            chunk_size=chunk_size, scheduling=scheduling, **kw)
        elif mode == "distributed":
            output = kmeans_dask(data, n_clusters, n_workers=n_workers, chunk_size=chunk_size,
                                 scheduling=scheduling, client=params.get("client"), **kw)
        else:
            raise ValueError("Unsupported mode")

    out = {k: output[k] for k in ("centroids", "inertia", "iterations")}
    if params.get("keep_labels"):
        out["labels"] = output["labels"]

    return {
        "output": out,
        "total_time": output["compute_time"],     
        "task_times": output["task_times"],
        "worker_stats": output["worker_stats"],
        "task_records": output["task_records"],
        "completed": output["completed"],
        "failed": output["failed"],
        "memory_mb": mem.peak,
        "comm_overhead": output["comm_overhead"],
        "startup_time": output["setup_time"],
    }


if __name__ == "__main__":
    for mode in ("sequential", "multiprocessing", "distributed"):
        result = run("kmeans", mode, {"dataset_size": 20000, "n_clusters": 4,
                                      "n_workers": 2, "chunk_size": 2500, "seed": 42})
        print(mode, "| time:", result["total_time"], "| iterations:", result["output"]["iterations"])
